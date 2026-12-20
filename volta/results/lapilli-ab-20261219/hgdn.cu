// hgdn.cu: basalt-volta lab harness.  The GDN split kernels with the tree code (TREES true, the previous kernels) against
// their chain-only instances (TREES false) on chain windows: every output byte compared, then us per call.
// A3B shape: n_embd 2048, h_k 16, h_v 32, S 128.
#include "src/kernels/cuda/gdn_window.cu"
#include <cstring>
#include <random>
#include <vector>
using namespace basalt::kernels;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s at %d\n", cudaGetErrorString(e_), __LINE__); exit(1);} } while (0)
static std::mt19937 rng(11);
static std::normal_distribution<float> nd(0.f, 1.f);
template <class T> T* up(const std::vector<T>& h) { T* d; CK(cudaMalloc(&d, h.size() * sizeof(T))); CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }
static std::vector<float> randn(size_t n, float sd) { std::vector<float> v(n); for (auto& x : v) x = sd * nd(rng); return v; }
static std::vector<uint16_t> randbf(size_t n, float sd) { std::vector<uint16_t> v(n); for (auto& x : v) { float f = sd * nd(rng); uint32_t u; memcpy(&u, &f, 4); x = (uint16_t) (u >> 16); } return v; }
static void* fill(size_t bytes) { void* d; CK(cudaMalloc(&d, bytes)); CK(cudaMemset(d, 0xff, bytes)); return d; }
static size_t diff(const void* a, const void* b, size_t bytes) {
    std::vector<unsigned char> x(bytes), y(bytes);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(x.data(), a, bytes, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(y.data(), b, bytes, cudaMemcpyDeviceToHost));
    size_t d = 0; for (size_t i = 0; i < bytes; ++i) d += x[i] != y[i]; return d;
}
int main(int argc, char** argv) {
    const int iters = argc > 1 ? atoi(argv[1]) : 300;
    const int N = 2048, HK = 16, HV = 32, C = 2 * HK * S + HV * S, MT = 16;
    const size_t st_floats = (size_t) S * HV * S + (size_t) C * 3;
    // two sequences' states (segments), inputs for MT rows
    auto st_h = randn(2 * st_floats, 0.05f);
    float* state = up(st_h);
    float* qkv = up(randn((size_t) MT * C, 1.f));
    float* conv_w = up(randn((size_t) C * 4, 0.5f));
    float* x = up(randn((size_t) MT * N, 1.f));
    uint16_t* wa = up(randbf((size_t) HV * N, 0.02f));
    uint16_t* wb = up(randbf((size_t) HV * N, 0.02f));
    float* dt = up(randn(HV, 0.5f));
    std::vector<float> sa_h(HV); for (auto& v : sa_h) v = -std::exp(0.3f * nd(rng));
    float* ssa = up(sa_h);
    float* gamma = up(randn(S, 1.f));
    std::vector<float> gates_h((size_t) 2 * MT * HV);   // alpha (log decay, negative), then beta in (0, 1)
    for (int i = 0; i < MT * HV; ++i) { gates_h[i] = -std::fabs(0.3f * nd(rng)); gates_h[MT * HV + i] = 1.f / (1.f + std::exp(-nd(rng))); }
    float* gates = up(gates_h);
    struct Out { float *h, *gate, *beta, *o; };
    auto mk = [&]() { return Out{(float*) fill((size_t) MT * C * 4), (float*) fill((size_t) MT * HV * 4), (float*) fill((size_t) MT * HV * 4),
                                 (float*) fill((size_t) MT * HV * S * 4)}; };
    Out A = mk(), B = mk();
    auto args = [&](const Out& o) {
        DecRecArgs a;
        a.state = state; a.qkv = qkv; a.conv_w = conv_w; a.x = x; a.w_alpha = wa; a.w_beta = wb; a.dt = dt; a.ssm_a = ssa;
        a.gamma = gamma; a.h = o.h; a.gate = o.gate; a.beta = o.beta; a.o = o.o; a.yq = nullptr;
        a.C = C; a.n_embd = N; a.h_k = HK; a.h_v = HV; a.eps = 1e-6f; return a;
    };
    auto cmp = [&](const char* what, int T) {
        const size_t d = diff(A.h, B.h, (size_t) MT * C * 4) + diff(A.gate, B.gate, (size_t) MT * HV * 4) +
                         diff(A.beta, B.beta, (size_t) MT * HV * 4) + diff(A.o, B.o, (size_t) MT * HV * S * 4);
        printf("%s T=%d: %s (%zu bytes differ)\n", what, T, d ? "DIFFER" : "BITWISE_EQUAL", d);
    };
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    auto timeit = [&](auto&& f) { for (int i = 0; i < 20; ++i) f(); cudaEventRecord(e0); for (int i = 0; i < iters; ++i) f(); cudaEventRecord(e1);
                                  CK(cudaEventSynchronize(e1)); float ms; cudaEventElapsedTime(&ms, e0, e1); return 1000.f * ms / iters; };
    // ---- a lone chain window: rec_split_kernel (T 1..8; the engine runs T <= 4 on volta_rec_split_kernel)
    const dim3 grid(HV * 4), block(S);
    for (int T = 1; T <= 8; ++T) {
        const DecRecArgs aa = args(A), ab = args(B);
        auto kt = [&](const DecRecArgs& a, bool trees) {
            if (T <= 2) { if (trees) rec_split_kernel<2, 8, true><<<grid, block>>>(a, T); else rec_split_kernel<2, 8, false><<<grid, block>>>(a, T); }
            else if (T <= 4) { if (trees) rec_split_kernel<4, 8, true><<<grid, block>>>(a, T); else rec_split_kernel<4, 8, false><<<grid, block>>>(a, T); }
            else { if (trees) rec_split_kernel<8, 8, true><<<grid, block>>>(a, T); else rec_split_kernel<8, 8, false><<<grid, block>>>(a, T); }
        };
        kt(aa, true); kt(ab, false); CK(cudaGetLastError());
        cmp("rec_split", T);
        const float t1 = timeit([&] { kt(aa, true); }), t0 = timeit([&] { kt(ab, false); });
        printf("rec_split T=%d: trees %.2f us, chain %.2f us (%.1f%%)\n", T, t1, t0, 100.f * (t0 - t1) / t1);
    }
    // ---- a batch window: two segments (slots), seg_conv + rec_split_seg
    std::vector<SegRow> rows_h(MT);
    SegRow* rows = nullptr; CK(cudaMalloc(&rows, MT * sizeof(SegRow)));
    for (int n0 = 1; n0 <= 8; ++n0)
        for (int n1 : {n0, 1}) {
            if (n1 > n0) continue;
            const int n_tok = n0 + n1, max_n = n0;
            for (int t = 0; t < n_tok; ++t) {
                const bool s1 = t >= n0;
                SegRow& r = rows_h[t];
                r.gdn = state + (s1 ? st_floats : 0); r.row0 = s1 ? n0 : 0; r.j = s1 ? t - n0 : t; r.n = s1 ? n1 : n0;
                r.n_keep = r.n; r.slot = s1; r.pos = 100 + r.j; r.tree_parent = nullptr;
            }
            CK(cudaMemcpy(rows, rows_h.data(), n_tok * sizeof(SegRow), cudaMemcpyHostToDevice));
            auto run = [&](const Out& o, bool trees) {
                DecRecArgs a = args(o); a.single_in_place = false;
                const auto L = [&](auto conv, auto rec) {
                    conv<<<dim3(HK + HV, n_tok), dim3(S)>>>(a, rows, 0, nullptr, 0, 0, gates, n_tok);
                    rec<<<dim3(HV * 4, n_tok), dim3(S)>>>(a, rows, 0, nullptr, 0, 0, gates, n_tok);
                };
                if (trees) { if (max_n <= 2) L(seg_conv_kernel<2, true>, rec_split_seg_kernel<2, true>); else if (max_n <= 4) L(seg_conv_kernel<4, true>, rec_split_seg_kernel<4, true>); else L(seg_conv_kernel<8, true>, rec_split_seg_kernel<8, true>); }
                else { if (max_n <= 2) L(seg_conv_kernel<2, false>, rec_split_seg_kernel<2, false>); else if (max_n <= 4) L(seg_conv_kernel<4, false>, rec_split_seg_kernel<4, false>); else L(seg_conv_kernel<8, false>, rec_split_seg_kernel<8, false>); }
            };
            run(A, true); run(B, false); CK(cudaGetLastError());
            char w[64]; snprintf(w, sizeof w, "seg %d+%d", n0, n1); cmp(w, n_tok);
            const float t1 = timeit([&] { run(A, true); }), t0 = timeit([&] { run(B, false); });
            printf("%s: trees %.2f us, chain %.2f us (%.1f%%)  [conv+rec]\n", w, t1, t0, 100.f * (t0 - t1) / t1);
        }
    return 0;
}
