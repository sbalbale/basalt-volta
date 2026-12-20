// tests/models/qwen4exp/kernels/dense_sk_parity.cpp - dense_sk (the int8-row window projection dense_tc and dense_tc_pair
// call for kNativeI8Row weights) against its generic tiles, bitwise.
//
//     dense_sk_parity [--bench N] [--single]
//
// Random int8-row matrices (n_out rows of n_in int8 codes, then n_out float row scales) and random q8_1 windows (per
// 32-value block: half d, half sum, 32 int8 codes).  The reference is dense_sk_reference (a test hook in dense_sk.cu):
// dense_sk_kernel<8> over ncols / 8 tiles, then the 1..7 column remainder, whatever dense_sk's dispatch would pick.
// Every output of dense_sk (whichever of dense_sk_mma_kernel / dense_skv_kernel / dense_skg_kernel / dense_sk_kernel it
// takes) must carry the reference's bits.  Outputs are poisoned with NaN first, so a column a path skips is a mismatch.
//
// The dispatch reads BASALT_VOLTA_DSK_MMA (once), so the program runs its cases under the environment it was given,
// then, unless --single or the variable is already set, runs a second pass in-process with the Volta MMA override
// enabled (the tensor-core form past eight columns).  --bench N: also the mean time of N back-to-back calls of each,
// in microseconds (the matrices are larger than the L2 at the big shapes).  Exit: 0 all equal, 1 a mismatch, 77 no GPU.
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace basalt::kernels {
// dense_sk.cu's test hooks: the generic dense_sk_kernel tiles alone, and an in-process override for BASALT_VOLTA_DSK_MMA
void dense_sk_reference(const void* w0, float* y0, int n_out0, const void* w1, float* y1, int n_out1, const void* x_q8_1, int n_in,
                        int ncols, void* stream);
void dense_sk_set_volta_mma(int mode) noexcept;
}  // namespace basalt::kernels

namespace k = basalt::kernels;

namespace {

constexpr int kQ81B = 36;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

// an int8-row matrix: n_out rows of n_in codes (full int8 range), then n_out positive row scales
std::vector<uint8_t> make_matrix(std::mt19937& rng, int n_in, int n_out) {
    std::vector<uint8_t> m((size_t) n_out * n_in + (size_t) n_out * 4);
    for (size_t i = 0; i < (size_t) n_out * n_in; i += 4) {
        const uint32_t r = rng();
        std::memcpy(&m[i], &r, 4);
    }
    std::uniform_real_distribution<float> sd(1e-4f, 2e-2f);
    for (int r = 0; r < n_out; ++r) {
        const float v = sd(rng);
        std::memcpy(&m[(size_t) n_out * n_in + (size_t) r * 4], &v, 4);
    }
    return m;
}

// a q8_1 window: ncols tokens of n_in / 32 blocks (half d, half d * sum, 32 codes in -127..127)
std::vector<uint8_t> make_window(std::mt19937& rng, int n_in, int ncols) {
    const int nb = n_in / 32;
    std::vector<uint8_t> x((size_t) ncols * nb * kQ81B);
    std::uniform_real_distribution<float> dd(1e-3f, 5e-2f);
    std::uniform_int_distribution<int> cd(-127, 127);
    for (size_t b = 0; b < (size_t) ncols * nb; ++b) {
        uint8_t* blk = &x[b * kQ81B];
        int sum = 0;
        for (int i = 0; i < 32; ++i) {
            const int c = cd(rng);
            sum += c;
            blk[4 + i] = (uint8_t) (int8_t) c;
        }
        const float d = dd(rng);
        const __half hd = __float2half(d), hs = __float2half(d * (float) sum);
        std::memcpy(blk, &hd, 2);
        std::memcpy(blk + 2, &hs, 2);
    }
    return x;
}

// the distance between two floats in units in the last place (the ordered integer line); NaN against a number: huge
uint64_t ulp_diff(float a, float b) {
    if (std::isnan(a) != std::isnan(b)) return UINT64_MAX;
    int32_t ia, ib;
    std::memcpy(&ia, &a, 4);
    std::memcpy(&ib, &b, 4);
    const int64_t oa = ia < 0 ? (int64_t) INT32_MIN - ia : ia, ob = ib < 0 ? (int64_t) INT32_MIN - ib : ib;
    return (uint64_t) (oa > ob ? oa - ob : ob - oa);
}

struct Shape {
    int n_in, n0, n1;
};

}  // namespace

int main(int argc, char** argv) {
    int bench = 0;
    bool single = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--bench") && i + 1 < argc) bench = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--single")) single = true;
        else {
            std::fprintf(stderr, "usage: %s [--bench N] [--single]\n", argv[0]);
            return 2;
        }
    }
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("dense_sk_parity: no CUDA device, skipped\n");
        return 77;
    }
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "props");
    const char* env_mma = std::getenv("BASALT_VOLTA_DSK_MMA");
    std::printf("dense_sk_parity on %s (sm_%d%d), BASALT_VOLTA_DSK_MMA=%s\n", prop.name, prop.major, prop.minor,
                env_mma ? env_mma : "(unset)");

    const Shape shapes[] = {{2048, 8192, 4096}, {2048, 8192, 0}, {2048, 512, 512}, {4096, 2048, 0}};
    const int widths[] = {1, 2, 8, 9, 10, 12, 15, 16, 17, 24, 32, 33};
    constexpr int kMaxCols = 33;

    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");

    auto run_pass = [&](const char* mma_label) -> int {
        std::mt19937 rng(20261220);
        size_t total_bad = 0;

        std::printf("%5s %6s %6s %5s | %10s %9s %10s%s\n", "K", "n0", "n1", "ncols", "outputs", "mismatch", "max_ulp",
                    bench ? "   disp_us    ref_us" : "");
        for (const Shape& sh : shapes) {
            const std::vector<uint8_t> hw0 = make_matrix(rng, sh.n_in, sh.n0);
            const std::vector<uint8_t> hw1 = sh.n1 ? make_matrix(rng, sh.n_in, sh.n1) : std::vector<uint8_t>();
            const std::vector<uint8_t> hx = make_window(rng, sh.n_in, kMaxCols);
            void *w0 = nullptr, *w1 = nullptr, *x = nullptr;
            float *r0 = nullptr, *r1 = nullptr, *d0 = nullptr, *d1 = nullptr;
            ck(cudaMalloc(&w0, hw0.size()), "w0");
            ck(cudaMemcpy(w0, hw0.data(), hw0.size(), cudaMemcpyHostToDevice), "w0 up");
            if (sh.n1) {
                ck(cudaMalloc(&w1, hw1.size()), "w1");
                ck(cudaMemcpy(w1, hw1.data(), hw1.size(), cudaMemcpyHostToDevice), "w1 up");
            }
            ck(cudaMalloc(&x, hx.size()), "x");   // 256-byte aligned: every path may take it
            ck(cudaMemcpy(x, hx.data(), hx.size(), cudaMemcpyHostToDevice), "x up");
            const size_t ny0 = (size_t) kMaxCols * sh.n0, ny1 = (size_t) kMaxCols * sh.n1;
            ck(cudaMalloc(&r0, ny0 * 4), "r0");
            ck(cudaMalloc(&d0, ny0 * 4), "d0");
            if (sh.n1) {
                ck(cudaMalloc(&r1, ny1 * 4), "r1");
                ck(cudaMalloc(&d1, ny1 * 4), "d1");
            }
            for (const int nc : widths) {
                if (!k::dense_sk_supported(sh.n_in, nc, sh.n0, sh.n1, w0, w1, x)) {
                    std::printf("%5d %6d %6d %5d | dense_sk_supported() is false: FAIL\n", sh.n_in, sh.n0, sh.n1, nc);
                    ++total_bad;
                    continue;
                }
                ck(cudaMemsetAsync(r0, 0xff, ny0 * 4, s), "poison");   // NaN
                ck(cudaMemsetAsync(d0, 0xff, ny0 * 4, s), "poison");
                if (sh.n1) {
                    ck(cudaMemsetAsync(r1, 0xff, ny1 * 4, s), "poison");
                    ck(cudaMemsetAsync(d1, 0xff, ny1 * 4, s), "poison");
                }
                k::dense_sk_reference(w0, r0, sh.n0, w1, r1, sh.n1, x, sh.n_in, nc, s);
                ck(cudaGetLastError(), "reference launch");
                k::dense_sk(w0, d0, sh.n0, w1, d1, sh.n1, x, sh.n_in, nc, s);
                ck(cudaStreamSynchronize(s), "sync");
                size_t bad = 0, n = 0, ref_nan = 0;
                uint64_t worst = 0;
                auto cmp = [&](const float* rd, const float* dd, int n_out) {
                    std::vector<float> a((size_t) nc * n_out), b((size_t) nc * n_out);
                    ck(cudaMemcpy(a.data(), rd, a.size() * 4, cudaMemcpyDeviceToHost), "ref down");
                    ck(cudaMemcpy(b.data(), dd, b.size() * 4, cudaMemcpyDeviceToHost), "disp down");
                    for (size_t i = 0; i < a.size(); ++i) {
                        ref_nan += std::isnan(a[i]);
                        if (std::memcmp(&a[i], &b[i], 4) != 0) {
                            ++bad;
                            const uint64_t u = ulp_diff(a[i], b[i]);
                            if (u > worst) worst = u;
                        }
                    }
                    n += a.size();
                };
                cmp(r0, d0, sh.n0);
                if (sh.n1) cmp(r1, d1, sh.n1);
                if (ref_nan) {   // the reference itself left outputs unwritten: the harness, not the dispatch
                    std::printf("%5d %6d %6d %5d | reference left %zu outputs NaN: FAIL\n", sh.n_in, sh.n0, sh.n1, nc, ref_nan);
                    ++total_bad;
                    continue;
                }
                total_bad += bad;
                char ulp[24];
                if (worst == UINT64_MAX) std::snprintf(ulp, sizeof ulp, "NaN");
                else std::snprintf(ulp, sizeof ulp, "%llu", (unsigned long long) worst);
                std::printf("%5d %6d %6d %5d | %10zu %9zu %10s", sh.n_in, sh.n0, sh.n1, nc, n, bad, ulp);
                if (bench > 0) {
                    float ms_d = 0.f, ms_r = 0.f;
                    for (int pass = 0; pass < 2; ++pass) {
                        auto run = [&] {
                            if (pass == 0) k::dense_sk(w0, d0, sh.n0, w1, d1, sh.n1, x, sh.n_in, nc, s);
                            else k::dense_sk_reference(w0, r0, sh.n0, w1, r1, sh.n1, x, sh.n_in, nc, s);
                        };
                        run();   // warm (attributes, module load)
                        ck(cudaEventRecord(e0, s), "rec");
                        for (int it = 0; it < bench; ++it) run();
                        ck(cudaEventRecord(e1, s), "rec");
                        ck(cudaEventSynchronize(e1), "sync");
                        ck(cudaEventElapsedTime(pass == 0 ? &ms_d : &ms_r, e0, e1), "elapsed");
                    }
                    std::printf(" %9.1f %9.1f", 1000.f * ms_d / bench, 1000.f * ms_r / bench);
                }
                std::printf("%s\n", bad ? "  MISMATCH" : "");
            }
            cudaFree(w0);
            cudaFree(w1);
            cudaFree(x);
            cudaFree(r0);
            cudaFree(r1);
            cudaFree(d0);
            cudaFree(d1);
        }
        const int pass_rc = total_bad ? 1 : 0;
        std::printf("dense_sk_parity (BASALT_VOLTA_DSK_MMA=%s): %s\n", mma_label,
                    pass_rc ? "FAIL" : "all outputs bitwise equal");
        std::fflush(stdout);
        return pass_rc;
    };

    k::dense_sk_set_volta_mma(-1);
    int rc = run_pass(env_mma ? env_mma : "(unset)");

    if (!single && env_mma == nullptr) {   // the tensor-core form, in-process via the test hook
        std::printf("\n--- re-run with BASALT_VOLTA_DSK_MMA=1 ---\n");
        std::fflush(stdout);
        k::dense_sk_set_volta_mma(1);
        const int rc2 = run_pass("1");
        k::dense_sk_set_volta_mma(-1);
        if (rc2 != 0) rc = rc ? rc : rc2;
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaStreamDestroy(s);
    return rc;
}
