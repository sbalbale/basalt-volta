// basalt-volta lab harness: split_d_nvfp4_hmma_kernel (Volta m8n8k4) vs split_d_nvfp4_kernel (the upstream kernel,
// sm_80 MMAs emulated) vs an FP64 host reference of the upstream NVFP4-KV math (the same E2M1 x E4M3 dequant, the
// FWHT-rotated query rounded to FP16, softmax, inverse rotation).  Build (on the V100 host):
//   nvcc -O3 -std=c++17 -arch=sm_70 -DBASALT_VOLTA -I include -I src -I src/models/qwen4exp/kernels tests/volta/nv4_split_d_harness.cu
#include "volta/volta_compat.cuh"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/prefill/i8_rows.cuh"
#include "kernels/cuda/fp4_cvt.cuh"
#include "fwht256.cuh"
#include "qsa_prompt_union_nvfp4_hmma.cuh"

#include <algorithm>
#include <cmath>
#include <string>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::kernels;

static float e4m3_host(uint8_t b) {
    const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
    float v = e == 0 ? std::ldexp((float) m / 8.0f, -6) : std::ldexp(1.0f + m / 8.0f, e - 7);
    return s ? -v : v;
}
static float e2m1_host(int c) {
    static const float mag[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    return (c & 8) ? -mag[c & 7] : mag[c & 7];
}
static float h2f(uint16_t h) { return __half2float(__ushort_as_half(h)); }
static uint16_t f2h(float f) { return __half_as_ushort(__float2half_rn(f)); }
static void fwht(double* x) {   // normalized, 256
    for (int h = 1; h < 256; h <<= 1)
        for (int i = 0; i < 256; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const double a = x[j], b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
    for (int i = 0; i < 256; ++i) x[i] /= 16.0;
}

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s at %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

struct Case { int n_q, n_kv, cells, page, maxsel; bool prefix; unsigned seed; };

template <bool GATE>
static int run(const Case& c, bool timing) {
    std::mt19937 rng(c.seed);
    const int HD = 256, n_head = c.n_kv * 8, rowb = 144;
    const int pages = (c.cells + c.page - 1) / c.page;
    const size_t rows = (size_t) pages * c.n_kv * c.page;
    std::vector<uint8_t> kq(rows * rowb), vq(rows * rowb);
    std::uniform_int_distribution<int> code(0, 15), sexp(4, 9), smant(0, 7);
    for (auto* pool : {&kq, &vq})
        for (size_t r = 0; r < rows; ++r)
            for (int b = 0; b < 8; ++b) {
                uint8_t* blk = pool->data() + r * rowb + 18 * b;
                blk[0] = (uint8_t) ((sexp(rng) << 3) | smant(rng));   // positive E4M3 scales, 2^-3 .. 2^2
                blk[1] = (uint8_t) ((sexp(rng) << 3) | smant(rng));
                for (int j = 0; j < 16; ++j) blk[2 + j] = (uint8_t) (code(rng) | (code(rng) << 4));
            }
    // a shuffled page table
    std::vector<int> ptab(pages);
    for (int i = 0; i < pages; ++i) ptab[i] = i;
    std::shuffle(ptab.begin(), ptab.end(), rng);
    const int cap = c.maxsel;
    std::vector<int> ids((size_t) c.n_q * cap, 0), steps((size_t) c.n_q * kStepCount, 0);
    std::uniform_int_distribution<int> len(0, c.maxsel);
    for (int qi = 0; qi < c.n_q; ++qi) {
        int end = qi == 0 ? c.maxsel : qi == 1 ? 1 : qi == 2 ? 0 : qi == 3 ? 17 : qi == 4 ? 64 : len(rng);
        end = std::min(end, c.cells);
        std::vector<int> pick;
        if (c.prefix) {
            for (int k = 0; k < end; ++k) pick.push_back(k);
        } else {
            std::vector<int> all(c.cells);
            for (int k = 0; k < c.cells; ++k) all[k] = k;
            std::shuffle(all.begin(), all.end(), rng);
            pick.assign(all.begin(), all.begin() + end);
            std::sort(pick.begin(), pick.end());
        }
        for (int k = 0; k < end; ++k) ids[(size_t) qi * cap + k] = pick[k];
        steps[(size_t) qi * kStepCount + kStepWidth] = end;
    }
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> qbf((size_t) c.n_q * n_head * HD), qfull((size_t) c.n_q * n_head * 2 * HD);
    for (auto& x : qbf) { const float f = nd(rng) * 2.0f; uint32_t u; memcpy(&u, &f, 4); x = (uint16_t) (u >> 16); }
    for (auto& x : qfull) { const float f = nd(rng); uint32_t u; memcpy(&u, &f, 4); x = (uint16_t) (u >> 16); }

    uint8_t *dk, *dv; int *dp, *di, *ds; uint16_t *dq, *dqf, *o16a, *o16b; float *atta, *attb;
    CK(cudaMalloc(&dk, kq.size())); CK(cudaMalloc(&dv, vq.size()));
    CK(cudaMalloc(&dp, pages * 4)); CK(cudaMalloc(&di, ids.size() * 4)); CK(cudaMalloc(&ds, steps.size() * 4));
    CK(cudaMalloc(&dq, qbf.size() * 2)); CK(cudaMalloc(&dqf, qfull.size() * 2));
    const size_t no = (size_t) c.n_q * n_head * HD;
    CK(cudaMalloc(&o16a, no * 2)); CK(cudaMalloc(&o16b, no * 2)); CK(cudaMalloc(&atta, no * 4)); CK(cudaMalloc(&attb, no * 4));
    CK(cudaMemcpy(dk, kq.data(), kq.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(dv, vq.data(), vq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dp, ptab.data(), pages * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(di, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ds, steps.data(), steps.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dq, qbf.data(), qbf.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dqf, qfull.data(), qfull.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemset(o16a, 0xff, no * 2)); CK(cudaMemset(o16b, 0xff, no * 2)); CK(cudaMemset(atta, 0xff, no * 4)); CK(cudaMemset(attb, 0xff, no * 4));
    QsaAttnPools P{};
    P.k_q4 = dk; P.v_q4 = dv; P.page_table = dp; P.kv_fp4 = true;
    RowQ rq{nullptr, nullptr, nullptr, nullptr};
    const dim3 grid((unsigned) c.n_q, 1, (unsigned) c.n_kv);
    const int bytesA = (int) sizeof(SplitNv4Smem), bytesB = (int) sizeof(SplitNv4HmmaSmem);
    CK(cudaFuncSetAttribute(split_d_nvfp4_kernel<GATE, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytesA));
    CK(cudaFuncSetAttribute(split_d_nvfp4_hmma_kernel<GATE, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytesB));
    auto runA = [&] { split_d_nvfp4_kernel<GATE, true><<<grid, 256, bytesA>>>(dq, P, di, ds, cap, c.n_q, c.n_kv, c.page, atta, dqf, o16a, rq); };
    auto runB = [&] { split_d_nvfp4_hmma_kernel<GATE, true><<<grid, 256, bytesB>>>(dq, P, di, ds, cap, c.n_q, c.n_kv, c.page, attb, dqf, o16b, rq); };
    runA(); CK(cudaGetLastError()); runB(); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    std::vector<float> A(no), B(no); std::vector<uint16_t> A16(no), B16(no);
    CK(cudaMemcpy(A.data(), atta, no * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(B.data(), attb, no * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(A16.data(), o16a, no * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(B16.data(), o16b, no * 2, cudaMemcpyDeviceToHost));

    // FP64 reference (attention output before the gate; with GATE the gate applied in double, compared at FP16)
    double eA = 0, eB = 0, eAB = 0, ref2 = 0, maxref = 0; long long n16diff = 0, n16 = 0, bad = 0;
    double eA_abs = 0, eB_abs = 0;
    std::vector<double> q(HD), o(HD), sc;
    const int ref_q = std::min(c.n_q, 48);
    for (int qi = 0; qi < ref_q; ++qi) {
        const int end = steps[(size_t) qi * kStepCount + kStepWidth];
        for (int h = 0; h < n_head; ++h) {
            const int kvh = h / 8;
            for (int d = 0; d < HD; ++d) { const uint32_t u = (uint32_t) qbf[((size_t) qi * n_head + h) * HD + d] << 16; float f; memcpy(&f, &u, 4); q[d] = f; }
            fwht(q.data());
            for (int d = 0; d < HD; ++d) q[d] = h2f(f2h((float) q[d]));   // the kernels' FP16 query
            sc.assign(end, 0.0);
            double m = -1e300;
            for (int k = 0; k < end; ++k) {
                const int cell = ids[(size_t) qi * cap + k];
                const size_t r = ((size_t) ptab[cell / c.page] * c.n_kv + kvh) * c.page + cell % c.page;
                const uint8_t* row = kq.data() + r * rowb;
                double s = 0;
                for (int d = 0; d < HD; ++d) {
                    const uint8_t* blk = row + 18 * (d / 32);
                    const int j = d % 32, byte = blk[2 + (j & 15)];
                    const double kv = e2m1_host(j < 16 ? byte & 15 : byte >> 4) * e4m3_host(blk[j < 16 ? 0 : 1]);
                    s += kv * q[d];
                }
                sc[k] = s / 16.0;
                m = std::max(m, sc[k]);
            }
            double l = 0;
            for (int k = 0; k < end; ++k) { sc[k] = std::exp(sc[k] - m); l += sc[k]; }
            std::fill(o.begin(), o.end(), 0.0);
            for (int k = 0; k < end; ++k) {
                const int cell = ids[(size_t) qi * cap + k];
                const size_t r = ((size_t) ptab[cell / c.page] * c.n_kv + kvh) * c.page + cell % c.page;
                const uint8_t* row = vq.data() + r * rowb;
                for (int d = 0; d < HD; ++d) {
                    const uint8_t* blk = row + 18 * (d / 32);
                    const int j = d % 32, byte = blk[2 + (j & 15)];
                    o[d] += sc[k] / l * e2m1_host(j < 16 ? byte & 15 : byte >> 4) * e4m3_host(blk[j < 16 ? 0 : 1]);
                }
            }
            fwht(o.data());
            for (int d = 0; d < HD; ++d) {
                const size_t at = ((size_t) qi * n_head + h) * HD + d;
                if (end == 0) continue;   // never written by the kernels (the caller's rows)
                if (!GATE) {
                    const double a = A[at], b = B[at];
                    if (!std::isfinite(a) || !std::isfinite(b)) { ++bad; continue; }
                    eA = std::max(eA, std::fabs(a - o[d])); eB = std::max(eB, std::fabs(b - o[d]));
                    eAB = std::max(eAB, std::fabs(a - b));
                    eA_abs += std::fabs(a - o[d]); eB_abs += std::fabs(b - o[d]);
                    ref2 += o[d] * o[d]; maxref = std::max(maxref, std::fabs(o[d]));
                } else {
                    ++n16;
                    if (A16[at] != B16[at]) ++n16diff;
                    const uint32_t u = (uint32_t) qfull[((size_t) qi * n_head + h) * 2 * HD + HD + d] << 16; float g; memcpy(&g, &u, 4);
                    const double ref = o[d] / (1.0 + std::exp(-(double) g));
                    const double a = h2f(A16[at]), b = h2f(B16[at]);
                    if (!std::isfinite(a) || !std::isfinite(b)) { ++bad; continue; }
                    eA = std::max(eA, std::fabs(a - ref)); eB = std::max(eB, std::fabs(b - ref));
                    eAB = std::max(eAB, std::fabs(a - b));
                    eA_abs += std::fabs(a - ref); eB_abs += std::fabs(b - ref);
                    maxref = std::max(maxref, std::fabs(ref));
                }
            }
        }
    }
    const double nval = (double) ref_q * n_head * HD;
    printf("%s nq=%d nkv=%d cells=%d page=%d sel<=%d %s | max|ref|=%.3g  max err emu=%.3g hmma=%.3g |emu-hmma|max=%.3g  mean err emu=%.3g hmma=%.3g%s  nonfinite=%lld\n",
           GATE ? "GATE/f16" : "f32 attn", c.n_q, c.n_kv, c.cells, c.page, c.maxsel, c.prefix ? "prefix" : "random",
           maxref, eA, eB, eAB, eA_abs / nval, eB_abs / nval,
           GATE ? (std::string(" f16 differing ") + std::to_string(n16diff) + "/" + std::to_string(n16)).c_str() : "", bad);
    int fail = bad > 0 || eB > 2.0 * eA + 1e-4;
    if (timing) {
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        for (int w = 0; w < 2; ++w) { runA(); runB(); }
        float ta, tb;
        cudaEventRecord(e0); for (int i = 0; i < 5; ++i) runA(); cudaEventRecord(e1); cudaEventSynchronize(e1); cudaEventElapsedTime(&ta, e0, e1);
        cudaEventRecord(e0); for (int i = 0; i < 5; ++i) runB(); cudaEventRecord(e1); cudaEventSynchronize(e1); cudaEventElapsedTime(&tb, e0, e1);
        printf("   time per launch: emulated %.3f ms, hmma %.3f ms (%.2fx)\n", ta / 5, tb / 5, ta / tb);
    }
    cudaFree(dk); cudaFree(dv); cudaFree(dp); cudaFree(di); cudaFree(ds); cudaFree(dq); cudaFree(dqf);
    cudaFree(o16a); cudaFree(o16b); cudaFree(atta); cudaFree(attb);
    return fail;
}

int main() {
    int fail = 0;
    fail |= run<false>({64, 2, 3000, 64, 2052, false, 1}, false);
    fail |= run<false>({64, 2, 2052, 1, 2052, true, 2}, false);
    fail |= run<false>({40, 2, 700, 512, 700, false, 3}, false);
    fail |= run<true>({64, 2, 3000, 64, 2052, false, 4}, false);
    fail |= run<true>({48, 2, 5000, 4, 2052, true, 5}, false);
    // timing at prompt-chunk scale: 2048 queries x 2 KV heads, full 2052-cell selections
    fail |= run<true>({1024, 2, 8192, 64, 2052, false, 6}, true);
    printf(fail ? "FAIL\n" : "PASS\n");
    return fail;
}
