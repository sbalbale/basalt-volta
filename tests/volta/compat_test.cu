// compat_test.cu - standalone test of include/volta/volta_compat.cuh (basalt-volta) against CPU references written
// from the PTX ISA (version 8.7 / 9.0 text; sections named below), independent of the header's own code.
//
//   nvcc -O2 -std=c++17 -arch=sm_70 -DBASALT_VOLTA -I/opt/basalt-volta/include -o compat_test compat_test.cu
//   ./compat_test [group]      group: mma ldm cpasync cvt reduce mbar mbarpipe latent proposed  (default: all)
//
// PTX ISA sections used (titles; numbering per PTX ISA 8.7):
//  - 9.7.14.5.7  "Matrix Fragments for mma.m16n8k8"            (.tf32: a0..a3 row g/g+8, col t/t+4; b0,b1 row t/t+4)
//  - 9.7.14.5.8  "Matrix Fragments for mma.m16n8k16 with floating point type" (f16/bf16 A,B; f32 and f16 C/D)
//  - 9.7.14.5.9  "Matrix Fragments for mma.m16n8k16 with integer type"        (.s8: A 2 regs, B 1 reg)
//  - 9.7.14.5.10 "Matrix Fragments for mma.m16n8k32"           (.s8/.u8: A 4 regs, B 2 regs)
//  - 9.7.14.5.14 "Multiply-and-Accumulate Instruction: mma"    (D = A*B + C; integer forms wrap without .satfinite)
//  - 9.7.14.5.15 "Warp-level matrix load instruction: ldmatrix" (x1/x2/x4, .trans, thread-to-row address map)
//  - 9.7.9.25.3.1 "cp.async"                                    (cp-size 4/8/16, src-size < cp-size zero-fills)
//  - 9.7.9.21    "cvt"  (.e2m1x2/.e4m3x2 -> .f16x2/.bf16x2: low byte/nibble -> low half; cvt.rn.bf16x2.f32 d, a, b:
//                        a -> upper half; cvt.rn.satfinite.e2m1x2.f32 d, a, b: a -> upper nibble; .satfinite clamps to
//                        MAX_NORM; e2m1 has no NaN encoding - NaN -> +MAX_NORM as in CUDA's cuda_fp4.hpp reference)
//  - 5.2.5       "Alternate Floating-Point Data Formats" (e4m3: bias 7, NaN S.1111.111, no inf; e2m1: bias 1, no inf/NaN)
//  - 9.7.13.10   "redux.sync" (the instruction behind __reduce_*_sync)
//  - 9.7.13.15   "mbarrier" (init: pending = expected = count, tx = 0, phase 0; arrive / expect_tx / complete_tx;
//                 phase completes when pending arrivals == 0 and tx-count == 0; try_wait.parity p is true once the phase
//                 with parity p has completed), 9.7.9.25.4.1 "cp.async.bulk" (.mbarrier::complete_tx::bytes)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#ifdef VOLTA_HOST_SIM
// CPU run (no GPU context): g++ -std=c++20 -O1 -no-pie -DBASALT_VOLTA -DVOLTA_HOST_SIM -include host_sim.h -x c++ ...
#include <thread>
#define SIM_YIELD() std::this_thread::yield()
#else
#define LAUNCH(k, g, b, ...) k<<<(g), (b)>>>(__VA_ARGS__)
#define SIM_YIELD() ((void) 0)
#endif
#include "volta/volta_compat.cuh"

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            printf("CUDA error %s at %s:%d (%s)\n", cudaGetErrorString(e_), __FILE__, __LINE__, #x); \
            exit(2);                                                                             \
        }                                                                                        \
    } while (0)

static int g_fail = 0;
static std::mt19937_64 rng(0x5eedULL);
static uint32_t ru32() { return (uint32_t) rng(); }
static double runif() { return (rng() >> 11) * (1.0 / 9007199254740992.0); }

struct Report {
    const char* name;
    long checked = 0, bad = 0;
    int shown = 0;
    explicit Report(const char* n) : name(n) {}
    template <class... A> void fail(const char* fmt, A... a) {
        ++bad;
        if (shown++ < 6) {
            printf("  FAIL %s: ", name);
            printf(fmt, a...);
            printf("\n");
        }
    }
    void done() {
        printf("%-34s %s  (%ld checked, %ld bad)\n", name, bad ? "FAIL" : "ok  ", checked, bad);
        if (bad) ++g_fail;
    }
};

// ---------------------------------------------------------------- host number helpers
static float h2f(uint16_t b) {
    __half_raw r; r.x = b;
    return __half2float(__half(r));
}
static float bf2f(uint16_t b) { uint32_t u = (uint32_t) b << 16; float f; memcpy(&f, &u, 4); return f; }
static uint32_t fbits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float bitsf(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint16_t f2h_bits(float f) { __half h = __float2half_rn(f); __half_raw r = h; return r.x; }

// ------------------------------------------------------------------------------------------------------------------
// 1. mma forms
enum MmaMode { M_F16 = 0, M_BF16, M_F16ACC, M_TF32, M_S8K32, M_U8K32, M_S8K16, M_NMODES };
static const char* kMmaName[] = {"mma m16n8k16 f16 f32acc", "mma m16n8k16 bf16 f32acc", "mma m16n8k16 f16 f16acc",
                                 "mma m16n8k8 tf32", "mma m16n8k32 s8.s8", "mma m16n8k32 u8.s8", "mma m16n8k16 s8.s8"};
constexpr int WPL = 10;  // words per lane in: a0..a3 b0 b1 c0..c3

__device__ __forceinline__ int linear_lane() { return (threadIdx.y * blockDim.x + threadIdx.x) & 31; }

__global__ void k_mma(int mode, const uint32_t* in, uint32_t* out) {
    const int lane = linear_lane();
    const uint32_t* p = in + ((size_t) blockIdx.x * 32 + lane) * WPL;
    uint32_t* o = out + ((size_t) blockIdx.x * 32 + lane) * 4;
    const uint32_t a0 = p[0], a1 = p[1], a2 = p[2], a3 = p[3], b0 = p[4], b1 = p[5];
    switch (mode) {
    case M_F16:
    case M_BF16: {
        float d0, d1, d2, d3;
        if (mode == M_F16)
            volta::mma_16816_f32<false>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, __uint_as_float(p[6]), __uint_as_float(p[7]),
                                        __uint_as_float(p[8]), __uint_as_float(p[9]));
        else
            volta::mma_16816_f32<true>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, __uint_as_float(p[6]), __uint_as_float(p[7]),
                                       __uint_as_float(p[8]), __uint_as_float(p[9]));
        o[0] = __float_as_uint(d0); o[1] = __float_as_uint(d1); o[2] = __float_as_uint(d2); o[3] = __float_as_uint(d3);
        break;
    }
    case M_F16ACC: {
        uint32_t d0, d1;
        volta::mma_16816_f16acc(d0, d1, a0, a1, a2, a3, b0, b1, p[6], p[7]);
        o[0] = d0; o[1] = d1; o[2] = o[3] = 0;
        break;
    }
    case M_TF32: {
        float d0, d1, d2, d3;
        volta::mma_1688_tf32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, __uint_as_float(p[6]), __uint_as_float(p[7]),
                             __uint_as_float(p[8]), __uint_as_float(p[9]));
        o[0] = __float_as_uint(d0); o[1] = __float_as_uint(d1); o[2] = __float_as_uint(d2); o[3] = __float_as_uint(d3);
        break;
    }
    case M_S8K32:
    case M_U8K32: {
        int d0, d1, d2, d3;
        if (mode == M_S8K32)
            volta::mma_16832_s32<false>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, (int) p[6], (int) p[7], (int) p[8], (int) p[9]);
        else
            volta::mma_16832_s32<true>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, (int) p[6], (int) p[7], (int) p[8], (int) p[9]);
        o[0] = d0; o[1] = d1; o[2] = d2; o[3] = d3;
        break;
    }
    case M_S8K16: {
        int d0, d1, d2, d3;
        volta::mma_16816_s32(d0, d1, d2, d3, a0, a1, b0, (int) p[6], (int) p[7], (int) p[8], (int) p[9]);
        o[0] = d0; o[1] = d1; o[2] = d2; o[3] = d3;
        break;
    }
    }
}

// random element generators (bit patterns)
static uint16_t gen_f16() {
    const double r = runif();
    const uint16_t s = (ru32() & 1) << 15;
    if (r < 0.04) return s;                                       // +-0 (incl. -0)
    if (r < 0.14) return s | (uint16_t) (1 + ru32() % 1023);      // subnormal
    if (r < 0.17) return s | (uint16_t) ((29u + ru32() % 2) << 10 | (ru32() & 1023));  // large (up to 65504)
    return s | (uint16_t) ((10u + ru32() % 11) << 10 | (ru32() & 1023));             // 2^-5 .. 2^5
}
static uint16_t gen_bf16() {
    const double r = runif();
    const uint16_t s = (ru32() & 1) << 15;
    if (r < 0.04) return s;
    if (r < 0.10) return s | (uint16_t) (1 + ru32() % 127);       // subnormal
    return s | (uint16_t) ((107u + ru32() % 41) << 7 | (ru32() & 127));  // 2^-20 .. 2^20
}
static uint32_t gen_tf32() {
    const double r = runif();
    const uint32_t s = (ru32() & 1) << 31;
    if (r < 0.04) return s;
    if (r < 0.08) return s | ((1u + ru32() % 1023) << 13);  // fp32 subnormal, tf32-valued
    return s | ((107u + ru32() % 41) << 23) | (ru32() & 0x7fe000u);
}
static float gen_cf() {
    const double r = runif();
    if (r < 0.05) return (ru32() & 1) ? -0.0f : 0.0f;
    return (float) ((runif() * 2 - 1) * std::ldexp(1.0, (int) (ru32() % 20) - 10));
}

// PTX fragment maps (independent of the header)
struct Frag { int row, col, reg, sub; };
// m16n8k16 f16/bf16 A element i (0..7), B element i (0..3), C/D element i (0..3)
static Frag A16816f(int lane, int i) { int g = lane >> 2, t = lane & 3; return {(i < 2 || (i >= 4 && i < 6)) ? g : g + 8, t * 2 + (i & 1) + (i >= 4 ? 8 : 0), i / 2, i & 1}; }
static Frag B16816f(int lane, int i) { int g = lane >> 2, t = lane & 3; return {t * 2 + (i & 1) + (i >= 2 ? 8 : 0), g, i / 2, i & 1}; }
static Frag CD(int lane, int i) { int g = lane >> 2, t = lane & 3; return {i < 2 ? g : g + 8, t * 2 + (i & 1), i, 0}; }
static Frag A1688(int lane, int i) { int g = lane >> 2, t = lane & 3; return {(i == 0 || i == 2) ? g : g + 8, i < 2 ? t : t + 4, i, 0}; }
static Frag B1688(int lane, int i) { int g = lane >> 2, t = lane & 3; return {i == 0 ? t : t + 4, g, i, 0}; }
static Frag A16832(int lane, int i) { int g = lane >> 2, t = lane & 3; return {(i < 4 || (i >= 8 && i < 12)) ? g : g + 8, t * 4 + (i & 3) + (i >= 8 ? 16 : 0), i / 4, i & 3}; }
static Frag B16832(int lane, int i) { int g = lane >> 2, t = lane & 3; return {t * 4 + (i & 3) + (i >= 4 ? 16 : 0), g, i / 4, i & 3}; }
static Frag A16816i(int lane, int i) { int g = lane >> 2, t = lane & 3; return {i < 4 ? g : g + 8, t * 4 + (i & 3), i / 4, i & 3}; }
static Frag B16816i(int lane, int i) { int g = lane >> 2, t = lane & 3; return {t * 4 + i, g, 0, i}; }

static double ulp16(double x) {
    x = fabs(x);
    if (x < 6.103515625e-05) return 5.960464477539063e-08;
    return std::ldexp(1.0, (int) floor(log2(x)) - 10);
}

static void test_mma(int mode, int ncase, dim3 block, Report& R) {
    const int K = (mode == M_TF32) ? 8 : (mode == M_S8K32 || mode == M_U8K32) ? 32 : 16;
    std::vector<uint32_t> in((size_t) ncase * 32 * WPL, 0), out((size_t) ncase * 32 * 4);
    // matrices kept as bit patterns
    std::vector<uint32_t> Am((size_t) ncase * 16 * K), Bm((size_t) ncase * K * 8), Cm((size_t) ncase * 16 * 8);
    for (int cs = 0; cs < ncase; ++cs) {
        uint32_t* A = &Am[(size_t) cs * 16 * K];
        uint32_t* B = &Bm[(size_t) cs * K * 8];
        uint32_t* C = &Cm[(size_t) cs * 128];
        for (int i = 0; i < 16 * K; ++i) {
            switch (mode) {
            case M_F16: case M_F16ACC: A[i] = gen_f16(); break;
            case M_BF16: A[i] = gen_bf16(); break;
            case M_TF32: A[i] = gen_tf32(); break;
            case M_S8K32: case M_S8K16: { uint32_t r = ru32() % 8; A[i] = r == 0 ? 0x80 : r == 1 ? 0x7f : (ru32() & 0xff); break; }
            case M_U8K32: { uint32_t r = ru32() % 8; A[i] = r == 0 ? 0xff : r == 1 ? 0x80 : (ru32() & 0xff); break; }
            }
        }
        for (int i = 0; i < K * 8; ++i) {
            switch (mode) {
            case M_F16: case M_F16ACC: B[i] = gen_f16(); break;
            case M_BF16: B[i] = gen_bf16(); break;
            case M_TF32: B[i] = gen_tf32(); break;
            default: { uint32_t r = ru32() % 8; B[i] = r == 0 ? 0x80 : r == 1 ? 0x7f : (ru32() & 0xff); break; }
            }
        }
        // case 0: int extremes everywhere; case 1: float specials
        if (cs == 0 && mode >= M_S8K32) {
            for (int i = 0; i < 16 * K; ++i) A[i] = mode == M_U8K32 ? 0xff : 0x80;
            for (int i = 0; i < K * 8; ++i) B[i] = (i & 1) ? 0x80 : 0x7f;
        }
        for (int i = 0; i < 128; ++i) {
            if (mode >= M_S8K32) C[i] = (uint32_t) (int) ((int64_t) (ru32() % 2000001) - 1000000);
            else if (mode == M_F16ACC) C[i] = gen_f16();
            else C[i] = fbits(gen_cf());
        }
        if (cs == 0 && mode >= M_S8K32) { C[0] = 0x7fffffffu - 600000; C[1] = 0x80000000u + 600000; }
        if (cs == 1 && mode <= M_TF32) {
            const uint32_t inf = mode == M_TF32 ? 0x7f800000u : mode == M_BF16 ? 0x7f80u : 0x7c00u;
            const uint32_t nan = mode == M_TF32 ? 0x7fc00000u : mode == M_BF16 ? 0x7fc0u : 0x7e00u;
            A[0 * K + 0] = inf;      // row 0: inf * B[0][*]; B[0][1] = 0 -> NaN in D[0][1]
            B[0 * 8 + 1] = 0;
            A[3 * K + 5] = nan;      // row 3 all NaN
            A[9 * K + 2] = inf | (mode == M_TF32 ? 0x80000000u : mode == M_BF16 ? 0x8000u : 0x8000u);  // -inf
        }
        // pack per PTX layout
        for (int lane = 0; lane < 32; ++lane) {
            uint32_t* w = &in[((size_t) cs * 32 + lane) * WPL];
            auto putA = [&](Frag f, int bits, uint32_t v) { w[f.reg] |= (v & ((bits == 32) ? 0xffffffffu : ((1u << bits) - 1))) << (bits * f.sub); };
            auto putB = [&](Frag f, int bits, uint32_t v) { w[4 + f.reg] |= (v & ((bits == 32) ? 0xffffffffu : ((1u << bits) - 1))) << (bits * f.sub); };
            if (mode <= M_F16ACC) {
                for (int i = 0; i < 8; ++i) { Frag f = A16816f(lane, i); putA(f, 16, A[f.row * K + f.col]); }
                for (int i = 0; i < 4; ++i) { Frag f = B16816f(lane, i); putB(f, 16, B[f.row * 8 + f.col]); }
            } else if (mode == M_TF32) {
                for (int i = 0; i < 4; ++i) { Frag f = A1688(lane, i); putA(f, 32, A[f.row * K + f.col]); }
                for (int i = 0; i < 2; ++i) { Frag f = B1688(lane, i); putB(f, 32, B[f.row * 8 + f.col]); }
            } else if (mode == M_S8K16) {
                for (int i = 0; i < 8; ++i) { Frag f = A16816i(lane, i); putA(f, 8, A[f.row * K + f.col]); }
                for (int i = 0; i < 4; ++i) { Frag f = B16816i(lane, i); putB(f, 8, B[f.row * 8 + f.col]); }
            } else {
                for (int i = 0; i < 16; ++i) { Frag f = A16832(lane, i); putA(f, 8, A[f.row * K + f.col]); }
                for (int i = 0; i < 8; ++i) { Frag f = B16832(lane, i); putB(f, 8, B[f.row * 8 + f.col]); }
            }
            for (int i = 0; i < 4; ++i) {
                Frag f = CD(lane, i);
                if (mode == M_F16ACC) w[6 + i / 2] |= (C[f.row * 8 + f.col] & 0xffff) << (16 * (i & 1));
                else w[6 + i] = C[f.row * 8 + f.col];
            }
        }
    }
    uint32_t *din, *dout;
    CK(cudaMalloc(&din, in.size() * 4));
    CK(cudaMalloc(&dout, out.size() * 4));
    CK(cudaMemcpy(din, in.data(), in.size() * 4, cudaMemcpyHostToDevice));
    LAUNCH(k_mma, ncase, block, mode, din, dout);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaFree(din)); CK(cudaFree(dout));

    auto elt = [&](uint32_t v, bool isA) -> double {
        (void) isA;
        switch (mode) {
        case M_F16: case M_F16ACC: return h2f((uint16_t) v);
        case M_BF16: return bf2f((uint16_t) v);
        case M_TF32: return bitsf(v);
        case M_U8K32: return isA ? (double) (uint8_t) v : (double) (int8_t) v;
        default: return (double) (int8_t) v;
        }
    };
    for (int cs = 0; cs < ncase; ++cs) {
        const uint32_t* A = &Am[(size_t) cs * 16 * K];
        const uint32_t* B = &Bm[(size_t) cs * K * 8];
        const uint32_t* C = &Cm[(size_t) cs * 128];
        for (int lane = 0; lane < 32; ++lane) {
            const uint32_t* o = &out[((size_t) cs * 32 + lane) * 4];
            for (int i = 0; i < 4; ++i) {
                Frag f = CD(lane, i);
                const int r = f.row, c = f.col;
                ++R.checked;
                if (mode >= M_S8K32) {
                    int64_t s = (int32_t) C[r * 8 + c];
                    for (int k = 0; k < K; ++k) s += (int64_t) elt(A[r * K + k], true) * (int64_t) elt(B[k * 8 + c], false);
                    const int32_t ref = (int32_t) (uint32_t) (uint64_t) s;  // wraps mod 2^32
                    if ((int32_t) o[i] != ref) R.fail("case %d D[%d][%d] got %d expected %d", cs, r, c, (int32_t) o[i], ref);
                    continue;
                }
                double s = (mode == M_F16ACC) ? h2f((uint16_t) C[r * 8 + c]) : bitsf(C[r * 8 + c]), mag = fabs(s);
                for (int k = 0; k < K; ++k) {
                    const double p = elt(A[r * K + k], true) * elt(B[k * 8 + c], false);
                    s += p;
                    mag += fabs(p);
                }
                const double got = (mode == M_F16ACC) ? h2f((uint16_t) (o[i / 2] >> (16 * (i & 1)))) : bitsf(o[i]);
                if (std::isnan(s) || std::isinf(s) || std::isnan(mag)) {
                    const bool ok = std::isnan(s) ? std::isnan(got) : (got == s);
                    if (!ok) R.fail("case %d D[%d][%d] special: got %g expected %g", cs, r, c, got, s);
                    continue;
                }
                double tol = (K + 1) * 1.0000001 * std::ldexp(mag, -24) + (K + 1) * std::ldexp(1.0, -149);
                if (mode == M_F16ACC) {
                    if (fabs(s) > 65519.99) { if (!(std::isinf(got) && (got > 0) == (s > 0))) R.fail("case %d overflow got %g ref %g", cs, got, s); continue; }
                    tol += ulp16(s) * 0.5 + ulp16(s) * 0.5;  // one f16 rounding (+ the fp32 error crossing a half-ulp)
                }
                if (!(fabs(got - s) <= tol)) R.fail("case %d D[%d][%d] got %.9g expected %.12g (|err| %.3g > tol %.3g)", cs, r, c, got, s, fabs(got - s), tol);
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------------------------
// 2. ldmatrix
constexpr int LDM_ROWS = 64, LDM_STRIDE_H = 16;  // 64 rows of 8 halves padded to 16 halves (32 B)
__global__ void k_ldm(int x, int trans, int use_ptr, const uint16_t* src, const int* rowidx, uint32_t* out) {
    __shared__ __align__(16) uint16_t sm[LDM_ROWS * LDM_STRIDE_H];
    const int lane = linear_lane();
    for (int i = lane; i < LDM_ROWS * LDM_STRIDE_H; i += 32) sm[i] = src[i];
    __syncwarp();
    const int ri = rowidx[lane];
    // lanes that do not supply an address (x1: 8..31, x2: 16..31) give an address far outside shared memory
    const bool supplies = lane < 8 * x;
    const uint16_t* p = supplies ? &sm[ri * LDM_STRIDE_H] : (const uint16_t*) nullptr;
    const uint32_t a32 = supplies ? (uint32_t) __cvta_generic_to_shared(p) : 0xfffffff0u;
    uint32_t r[4] = {0xdeadbeef, 0xdeadbeef, 0xdeadbeef, 0xdeadbeef};
    if (x == 1) {
        if (trans) { if (use_ptr) volta::ldmatrix_x1<true>(r[0], (const void*) p); else volta::ldmatrix_x1<true>(r[0], a32); }
        else { if (use_ptr) volta::ldmatrix_x1<false>(r[0], (const void*) p); else volta::ldmatrix_x1<false>(r[0], a32); }
    } else if (x == 2) {
        if (trans) { if (use_ptr) volta::ldmatrix_x2<true>(r[0], r[1], (const void*) p); else volta::ldmatrix_x2<true>(r[0], r[1], a32); }
        else { if (use_ptr) volta::ldmatrix_x2<false>(r[0], r[1], (const void*) p); else volta::ldmatrix_x2<false>(r[0], r[1], a32); }
    } else {
        if (trans) { if (use_ptr) volta::ldmatrix_x4<true>(r[0], r[1], r[2], r[3], (const void*) p); else volta::ldmatrix_x4<true>(r[0], r[1], r[2], r[3], a32); }
        else { if (use_ptr) volta::ldmatrix_x4<false>(r[0], r[1], r[2], r[3], (const void*) p); else volta::ldmatrix_x4<false>(r[0], r[1], r[2], r[3], a32); }
    }
    for (int i = 0; i < 4; ++i) out[lane * 4 + i] = r[i];
}

static void test_ldm(dim3 block, Report& R, int only_x = 0) {
    std::vector<uint16_t> src(LDM_ROWS * LDM_STRIDE_H);
    for (size_t i = 0; i < src.size(); ++i) src[i] = (uint16_t) (i * 2654435761u >> 7);
    uint16_t* dsrc; int* didx; uint32_t* dout;
    CK(cudaMalloc(&dsrc, src.size() * 2)); CK(cudaMalloc(&didx, 32 * 4)); CK(cudaMalloc(&dout, 128 * 4));
    CK(cudaMemcpy(dsrc, src.data(), src.size() * 2, cudaMemcpyHostToDevice));
    for (int x : {1, 2, 4}) {
        if (only_x && x != only_x) continue;
        for (int trans = 0; trans < 2; ++trans)
            for (int use_ptr = 0; use_ptr < 2; ++use_ptr)
                for (int rep = 0; rep < 8; ++rep) {
                    int idx[32];
                    for (int l = 0; l < 32; ++l) idx[l] = ru32() % LDM_ROWS;  // random rows, duplicates allowed
                    CK(cudaMemcpy(didx, idx, sizeof idx, cudaMemcpyHostToDevice));
                    LAUNCH(k_ldm, 1, block, x, trans, use_ptr, dsrc, didx, dout);
                    CK(cudaGetLastError());
                    CK(cudaDeviceSynchronize());
                    uint32_t out[128];
                    CK(cudaMemcpy(out, dout, sizeof out, cudaMemcpyDeviceToHost));
                    for (int l = 0; l < 32; ++l)
                        for (int m = 0; m < x; ++m) {
                            // matrix m: row j at shared row idx[8m+j]; M[j][c] = src[idx[8m+j]*S + c]
                            auto M = [&](int j, int c) { return (uint32_t) src[idx[8 * m + j] * LDM_STRIDE_H + c]; };
                            uint32_t ref;
                            if (!trans) ref = M(l / 4, 2 * (l % 4)) | M(l / 4, 2 * (l % 4) + 1) << 16;
                            else ref = M(2 * (l % 4), l / 4) | M(2 * (l % 4) + 1, l / 4) << 16;
                            ++R.checked;
                            if (out[l * 4 + m] != ref)
                                R.fail("x%d trans=%d ptr=%d lane %d reg %d got %08x expected %08x", x, trans, use_ptr, l, m, out[l * 4 + m], ref);
                        }
                }
    }
    CK(cudaFree(dsrc)); CK(cudaFree(didx)); CK(cudaFree(dout));
}

// ------------------------------------------------------------------------------------------------------------------
// 3. cp.async (synchronous form) incl. src-size zero fill
struct CpCase { int bytes, src_bytes, form, off; };  // form 0: 4-arg, 1: 3-arg (no src-size)
__global__ void k_cpasync(const CpCase* cs, int n, const uint8_t* src, uint8_t* out) {
    __shared__ __align__(16) uint8_t sm[64 * 16];
    const int i = threadIdx.x;
    if (i >= n) return;
    for (int b = 0; b < 16; ++b) sm[i * 16 + b] = 0xAA;
    const CpCase c = cs[i];
    if (c.form == 0) volta::cp_async(&sm[i * 16], src + c.off, c.bytes, c.src_bytes);
    else volta::cp_async(&sm[i * 16], src + c.off, c.bytes);
    volta::cp_async_commit();
    volta::cp_async_wait();
    for (int b = 0; b < 16; ++b) out[i * 16 + b] = sm[i * 16 + b];
}
static void test_cpasync(Report& R) {
    std::vector<CpCase> cs;
    for (int bytes : {4, 8, 16}) {
        for (int z = 0; z <= bytes; ++z) cs.push_back({bytes, z, 0, (int) ((ru32() % 64) * 16 + (16 - bytes) * (ru32() & 1))});
        cs.push_back({bytes, bytes, 1, (int) ((ru32() % 64) * 16)});
    }
    const int n = (int) cs.size();
    std::vector<uint8_t> src(2048);
    for (auto& b : src) b = (uint8_t) ru32();
    CpCase* dcs; uint8_t *dsrc, *dout;
    CK(cudaMalloc(&dcs, n * sizeof(CpCase))); CK(cudaMalloc(&dsrc, src.size())); CK(cudaMalloc(&dout, n * 16));
    CK(cudaMemcpy(dcs, cs.data(), n * sizeof(CpCase), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dsrc, src.data(), src.size(), cudaMemcpyHostToDevice));
    LAUNCH(k_cpasync, 1, 64, dcs, n, dsrc, dout);
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        R.fail("kernel error: %s (the whole cp_async test kernel faulted)", cudaGetErrorString(e));
        R.done();
        exit(1);
    }
    std::vector<uint8_t> out(n * 16);
    CK(cudaMemcpy(out.data(), dout, out.size(), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) {
        const CpCase& c = cs[i];
        for (int b = 0; b < 16; ++b) {
            uint8_t ref = b >= c.bytes ? 0xAA : b < c.src_bytes ? src[c.off + b] : 0;
            ++R.checked;
            if (out[i * 16 + b] != ref)
                R.fail("cp-size %d src-size %d form %d: byte %d got %02x expected %02x", c.bytes, c.src_bytes, c.form, b, out[i * 16 + b], ref);
        }
    }
    CK(cudaFree(dcs)); CK(cudaFree(dsrc)); CK(cudaFree(dout));
}

// ------------------------------------------------------------------------------------------------------------------
// 4. conversions
__global__ void k_cvt_small(uint32_t* f16_e2m1, uint32_t* bf16_e2m1, uint32_t* f16_e4m3, uint32_t* bf16_e4m3) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;  // 0..65535
    if (i < 256) { f16_e2m1[i] = volta::cvt_f16x2_e2m1x2(i); bf16_e2m1[i] = volta::cvt_bf16x2_e2m1x2(i); }
    f16_e4m3[i] = volta::cvt_f16x2_e4m3x2(i);
    bf16_e4m3[i] = volta::cvt_bf16x2_e4m3x2(i);
}
__global__ void k_cvt_f32(const float2* in, int n, uint32_t* e2m1, uint32_t* bf, uint32_t* bf_bits_misuse) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float hi = in[i].x, lo = in[i].y;
    e2m1[i] = volta::cvt_e2m1x2_f32(hi, lo);
    bf[i] = volta::cvt_bf16x2_f32(hi, lo);
    // the call pattern src/kernels/cuda/gdn_prompt.cu:65 has after the rewrite (operands were "r"(__float_as_uint(.)))
    bf_bits_misuse[i] = volta::cvt_bf16x2_f32(__float_as_uint(hi), __float_as_uint(lo));
}

// references (from the format definitions, not from the header)
static double ref_e2m1(uint32_t n) {  // 1 sign, 2 exp (bias 1), 1 mantissa
    const uint32_t s = (n >> 3) & 1, e = (n >> 1) & 3, m = n & 1;
    const double v = e == 0 ? m * 0.5 : std::ldexp(1.0 + m * 0.5, (int) e - 1);
    return s ? -v : v;
}
static double ref_e4m3(uint32_t b) {  // 1 sign, 4 exp (bias 7), 3 mantissa; S.1111.111 = NaN
    const uint32_t s = (b >> 7) & 1, e = (b >> 3) & 15, m = b & 7;
    if (e == 15 && m == 7) return NAN;
    const double v = e == 0 ? std::ldexp((double) m / 8.0, -6) : std::ldexp(1.0 + m / 8.0, (int) e - 7);
    return s ? -v : v;
}
static uint16_t ref_to_f16(double v) {  // all inputs here are exact in f16 or NaN
    if (std::isnan(v)) return 0x7fff;
    return f2h_bits((float) v);
}
static uint16_t ref_to_bf16_exact(double v) {
    if (std::isnan(v)) return 0x7fff;
    return (uint16_t) (fbits((float) v) >> 16);  // exact: e2m1 / e4m3 values have <= 4 significant bits
}
static uint16_t ref_f32_to_bf16(float f) {  // RNE; NaN -> canonical (compared by NaN-ness)
    uint32_t u = fbits(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fff;
    const uint32_t lsb = (u >> 16) & 1;
    u += 0x7fffu + lsb;
    return (uint16_t) (u >> 16);
}
static uint32_t ref_f32_to_e2m1(float x) {  // RNE on the grid, ties to even code, satfinite, NaN -> +MAX_NORM
    if (std::isnan(x)) return 0x7;
    const uint32_t s = std::signbit(x) ? 8u : 0u;
    const double a = fabs((double) x);
    uint32_t best = 0;
    double bd = 1e300;
    for (uint32_t c = 0; c < 8; ++c) {
        const double d = fabs(a - ref_e2m1(c));
        if (d < bd || (d == bd && (c & 1) == 0)) { bd = d; best = c; }
    }
    if (a > 6.0) best = 7;
    return best | s;
}

static void test_cvt() {
    // 4a exhaustive e2m1x2 / e4m3x2 decodes
    {
        Report R1("cvt f16x2/bf16x2 <- e2m1x2"), R2("cvt f16x2/bf16x2 <- e4m3x2");
        Report R3("  (info) e4m3 NaN f16 bits vs cuda_fp8");
        uint32_t *a, *b, *c, *d;
        CK(cudaMalloc(&a, 256 * 4)); CK(cudaMalloc(&b, 256 * 4)); CK(cudaMalloc(&c, 65536 * 4)); CK(cudaMalloc(&d, 65536 * 4));
        LAUNCH(k_cvt_small, 256, 256, a, b, c, d);
        CK(cudaDeviceSynchronize());
        std::vector<uint32_t> A(256), B(256), C(65536), D(65536);
        CK(cudaMemcpy(A.data(), a, 1024, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(B.data(), b, 1024, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(C.data(), c, 262144, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(D.data(), d, 262144, cudaMemcpyDeviceToHost));
        for (uint32_t i = 0; i < 256; ++i) {
            const uint32_t rf = ref_to_f16(ref_e2m1(i & 15)) | (uint32_t) ref_to_f16(ref_e2m1(i >> 4)) << 16;
            const uint32_t rb = ref_to_bf16_exact(ref_e2m1(i & 15)) | (uint32_t) ref_to_bf16_exact(ref_e2m1(i >> 4)) << 16;
            const __half2_raw nv = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t) i, __NV_E2M1);
            const uint32_t rnv = nv.x | (uint32_t) nv.y << 16;
            R1.checked += 3;
            if (A[i] != rf) R1.fail("f16x2 input %02x got %08x expected %08x", i, A[i], rf);
            if (B[i] != rb) R1.fail("bf16x2 input %02x got %08x expected %08x", i, B[i], rb);
            if (rnv != rf) R1.fail("(reference cross-check) input %02x: PTX-derived %08x, cuda_fp4 %08x", i, rf, rnv);
        }
        for (uint32_t i = 0; i < 65536; ++i) {
            const double lo = ref_e4m3(i & 255), hi = ref_e4m3(i >> 8);
            const __half2_raw nv = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) i, __NV_E4M3);
            for (int h = 0; h < 2; ++h) {
                const double v = h ? hi : lo;
                const uint16_t gf = (uint16_t) (C[i] >> (16 * h)), gb = (uint16_t) (D[i] >> (16 * h));
                const uint16_t nvh = h ? nv.y : nv.x;
                R2.checked += 2;
                if (std::isnan(v)) {
                    if (!std::isnan(h2f(gf))) R2.fail("f16 input %04x half %d got %04x expected NaN", i, h, gf);
                    if (!std::isnan(bf2f(gb))) R2.fail("bf16 input %04x half %d got %04x expected NaN", i, h, gb);
                    ++R3.checked;
                    if (gf != nvh && R3.shown < 2) { ++R3.shown; printf("  info: e4m3 %02x -> f16 %04x (cuda_fp8 host reference gives %04x)\n", (i >> (8 * h)) & 255, gf, nvh); }
                    continue;
                }
                if (gf != ref_to_f16(v)) R2.fail("f16 input %04x half %d got %04x expected %04x", i, h, gf, ref_to_f16(v));
                if (gb != ref_to_bf16_exact(v)) R2.fail("bf16 input %04x half %d got %04x expected %04x", i, h, gb, ref_to_bf16_exact(v));
                if (nvh != ref_to_f16(v)) R2.fail("(reference cross-check) e4m3 %04x: PTX-derived %04x cuda_fp8 %04x", i, ref_to_f16(v), nvh);
            }
        }
        R1.done(); R2.done();
        CK(cudaFree(a)); CK(cudaFree(b)); CK(cudaFree(c)); CK(cudaFree(d));
    }
    // 4b f32 -> e2m1x2 (satfinite) and f32 -> bf16x2
    {
        Report Re("cvt.rn.satfinite.e2m1x2.f32"), Rb("cvt.rn.bf16x2.f32"), Rm("cvt_bf16x2_f32 with bit-pattern args");
        std::vector<float> vals;
        const float grid[] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
        for (int i = 0; i < 8; ++i) {
            vals.push_back(grid[i]); vals.push_back(-grid[i]);
            if (i) {
                const float mid = 0.5f * (grid[i - 1] + grid[i]);
                for (float v : {mid, std::nextafter(mid, 0.f), std::nextafter(mid, 100.f)}) { vals.push_back(v); vals.push_back(-v); }
            }
        }
        for (float v : {6.0001f, 7.f, 1e30f, INFINITY, -INFINITY, NAN, -NAN, 1e-40f, -1e-40f, 1.4e-45f, -1.4e-45f, 0.2499999f, 0.25f,
                        3.3895e38f, 3.4028235e38f, 1.00390625f, 1.01171875f, 1.0078125f, 1.0078126f, -1.0078125f, 65504.f,
                        bitsf(0x3f808000u), bitsf(0x3f818000u), bitsf(0x7f7fffffu), bitsf(0x00808000u), bitsf(0x00008000u), bitsf(0x7fc00001u)})
            vals.push_back(v);
        while (vals.size() < 4000) {
            const double r = runif();
            if (r < 0.5) vals.push_back((float) ((runif() * 2 - 1) * 8));
            else vals.push_back(bitsf(ru32()));
        }
        const int n = (int) vals.size() / 2;
        std::vector<float2> in(n);
        for (int i = 0; i < n; ++i) in[i] = make_float2(vals[2 * i], vals[2 * i + 1]);
        // also every value as hi and as lo
        float2* din; uint32_t *de, *db, *dm;
        CK(cudaMalloc(&din, n * sizeof(float2))); CK(cudaMalloc(&de, n * 4)); CK(cudaMalloc(&db, n * 4)); CK(cudaMalloc(&dm, n * 4));
        CK(cudaMemcpy(din, in.data(), n * sizeof(float2), cudaMemcpyHostToDevice));
        LAUNCH(k_cvt_f32, (n + 127) / 128, 128, din, n, de, db, dm);
        CK(cudaDeviceSynchronize());
        std::vector<uint32_t> E(n), Bv(n), Mv(n);
        CK(cudaMemcpy(E.data(), de, n * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(Bv.data(), db, n * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(Mv.data(), dm, n * 4, cudaMemcpyDeviceToHost));
        int xcheck_bad = 0;
        for (int i = 0; i < n; ++i) {
            const float hi = in[i].x, lo = in[i].y;
            const uint32_t re = ref_f32_to_e2m1(lo) | ref_f32_to_e2m1(hi) << 4;
            // CUDA's own software reference (cuda_fp4.hpp), .x -> low nibble
            const uint32_t nv = __nv_cvt_float2_to_fp4x2(make_float2(lo, hi), __NV_E2M1, cudaRoundNearest);
            if (nv != re && xcheck_bad++ < 3) printf("  info: e2m1 reference cross-check differs for (hi %a, lo %a): PTX-derived %02x cuda_fp4 %02x\n", hi, lo, re, nv);
            ++Re.checked;
            if (E[i] != re) Re.fail("(hi %a, lo %a) got %02x expected %02x", hi, lo, E[i], re);
            const uint16_t rbl = ref_f32_to_bf16(lo), rbh = ref_f32_to_bf16(hi);
            const uint16_t gbl = (uint16_t) Bv[i], gbh = (uint16_t) (Bv[i] >> 16);
            Rb.checked += 2;
            auto same = [](uint16_t g, uint16_t r) { return g == r || (std::isnan(bf2f(g)) && std::isnan(bf2f(r))); };
            if (!same(gbl, rbl)) Rb.fail("lo %a (%08x) got %04x expected %04x", lo, fbits(lo), gbl, rbl);
            if (!same(gbh, rbh)) Rb.fail("hi %a (%08x) got %04x expected %04x", hi, fbits(hi), gbh, rbh);
            ++Rm.checked;
            if (!same((uint16_t) Mv[i], rbl) || !same((uint16_t) (Mv[i] >> 16), rbh))
                Rm.fail("hi %g lo %g: got %08x expected %04x%04x", hi, lo, Mv[i], rbh, rbl);
        }
        Re.done(); Rb.done();
        printf("  (call-site pattern) ");
        Rm.done();
        CK(cudaFree(din)); CK(cudaFree(de)); CK(cudaFree(db)); CK(cudaFree(dm));
    }
}

// ------------------------------------------------------------------------------------------------------------------
// 5. __reduce_*_sync macros
__global__ void k_reduce(const uint32_t* in, uint32_t* out) {
    const int l = threadIdx.x;
    const unsigned u = in[l];
    const int s = (int) in[l];
    uint32_t* o = out + l * 8;
    o[0] = __reduce_add_sync(0xffffffffu, u);
    o[1] = (uint32_t) __reduce_add_sync(0xffffffffu, s);
    o[2] = __reduce_max_sync(0xffffffffu, u);
    o[3] = (uint32_t) __reduce_max_sync(0xffffffffu, s);
    o[4] = __reduce_min_sync(0xffffffffu, u);
    o[5] = (uint32_t) __reduce_min_sync(0xffffffffu, s);
    o[6] = __reduce_or_sync(0xffffffffu, u);
    o[7] = __reduce_and_sync(0xffffffffu, u);
}
static void test_reduce(Report& R) {
    uint32_t *din, *dout;
    CK(cudaMalloc(&din, 128)); CK(cudaMalloc(&dout, 32 * 8 * 4));
    for (int rep = 0; rep < 64; ++rep) {
        uint32_t v[32];
        for (int l = 0; l < 32; ++l) {
            const uint32_t r = ru32() % 10;
            v[l] = r == 0 ? 0x80000000u : r == 1 ? 0x7fffffffu : r == 2 ? 0xffffffffu : r == 3 ? 0u : ru32();
            if (rep & 1) v[l] |= 0x00010001u;  // keep AND non-trivial sometimes
        }
        CK(cudaMemcpy(din, v, 128, cudaMemcpyHostToDevice));
        LAUNCH(k_reduce, 1, 32, din, dout);
        CK(cudaDeviceSynchronize());
        uint32_t o[256];
        CK(cudaMemcpy(o, dout, sizeof o, cudaMemcpyDeviceToHost));
        uint32_t ref[8] = {0, 0, 0, (uint32_t) INT32_MIN, 0xffffffffu, (uint32_t) INT32_MAX, 0, 0xffffffffu};
        for (int l = 0; l < 32; ++l) {
            ref[0] += v[l]; ref[1] += v[l];
            ref[2] = std::max(ref[2], v[l]);
            ref[3] = (uint32_t) std::max((int32_t) ref[3], (int32_t) v[l]);
            ref[4] = std::min(ref[4], v[l]);
            ref[5] = (uint32_t) std::min((int32_t) ref[5], (int32_t) v[l]);
            ref[6] |= v[l]; ref[7] &= v[l];
        }
        static const char* nm[] = {"add u32", "add s32", "max u32", "max s32", "min u32", "min s32", "or", "and"};
        for (int l = 0; l < 32; ++l)
            for (int k = 0; k < 8; ++k) {
                ++R.checked;
                if (o[l * 8 + k] != ref[k]) R.fail("%s lane %d got %08x expected %08x", nm[k], l, o[l * 8 + k], ref[k]);
            }
    }
    CK(cudaFree(din)); CK(cudaFree(dout));
}

// ------------------------------------------------------------------------------------------------------------------
// 6. mbarrier: single-thread semantic script, then a multi-warp producer/consumer pipeline
__device__ __forceinline__ bool timed_wait(unsigned long long* bar, unsigned par, int* timeout) {
    const long long t0 = clock64();
    while (!volta::mbar_try_wait_parity(bar, par)) {
        SIM_YIELD();
        if (clock64() - t0 > 3000000000LL) { atomicExch(timeout, 1); return false; }  // ~2 s
    }
    return true;
}
__global__ void k_mbar_script(const uint4* src, uint32_t* res, uint4* data_out) {
    __shared__ __align__(8) unsigned long long bar;
    __shared__ __align__(16) uint4 buf[16];
    if (threadIdx.x != 0) return;
    int k = 0;
    auto rec = [&](unsigned v) { res[k++] = v; };
    volta::mbar_init(&bar, 2);
    rec(volta::mbar_try_wait_parity(&bar, 0u));  // 0: phase 0 not complete
    rec(volta::mbar_try_wait_parity(&bar, 1u));  // 1: "previous" phase (parity 1) counts as complete
    volta::mbar_arrive(&bar);
    rec(volta::mbar_try_wait_parity(&bar, 0u));  // 0: one arrival pending
    volta::mbar_expect_tx(&bar, 64);
    volta::mbar_arrive(&bar);
    rec(volta::mbar_try_wait_parity(&bar, 0u));  // 0: 64 tx bytes pending
    volta::bulk_g2s(&buf[0], src, 64, &bar);
    rec(volta::mbar_try_wait_parity(&bar, 0u));  // 1: phase 0 complete
    rec(volta::mbar_try_wait_parity(&bar, 1u));  // 0: phase 1 in progress
    // phase 1: copy completes before the expect_tx (tx count transiently "negative")
    volta::bulk_g2s(&buf[4], src + 4, 48, &bar);
    rec(volta::mbar_try_wait_parity(&bar, 1u));  // 0
    volta::mbar_arrive_expect_tx(&bar, 48);
    rec(volta::mbar_try_wait_parity(&bar, 1u));  // 0: one arrival still pending
    volta::mbar_arrive(&bar);
    rec(volta::mbar_try_wait_parity(&bar, 1u));  // 1
    // phase 2: two arrive_expect_tx, two copies
    volta::mbar_arrive_expect_tx(&bar, 32);
    volta::mbar_arrive_expect_tx(&bar, 32);
    rec(volta::mbar_try_wait_parity(&bar, 0u));  // 0
    volta::bulk_g2s(&buf[8], src + 8, 32, &bar);
    rec(volta::mbar_try_wait_parity(&bar, 0u));  // 0
    volta::bulk_g2s(&buf[10], src + 10, 32, &bar);
    rec(volta::mbar_try_wait_parity(&bar, 0u));  // 1
    rec((unsigned) (bar & 0xffffffffu));          // pending/expected re-armed: (2<<16)|2
    rec((unsigned) (bar >> 32));                  // phase 3 -> bit 63 = 1, tx 0 -> 0x80000000
    // arrive_expect_tx with a large tx count (above 2^16)
    volta::mbar_arrive_expect_tx(&bar, 1u << 20);
    volta::mbar_arrive(&bar);
    rec(volta::mbar_try_wait_parity(&bar, 1u));  // 0
    volta::mbar_expect_tx(&bar, 0u - 0u);
    for (int i = 0; i < 16; ++i) volta::mbar_update(volta::saddr(&bar), 0, -(1 << 16));
    rec(volta::mbar_try_wait_parity(&bar, 1u));  // 1
    res[31] = k;
    for (int i = 0; i < 12; ++i) data_out[i] = buf[i];
}
constexpr int PIPE_NBUF = 3, PIPE_NIT = 36, PIPE_CHUNK = 1024, PIPE_THREADS = 128;
__global__ void k_mbar_pipe(const uint32_t* src, int* errs, int* timeout, unsigned long long* sums) {
    __shared__ __align__(8) unsigned long long full[PIPE_NBUF], empty[PIPE_NBUF];
    __shared__ __align__(16) uint32_t buf[PIPE_NBUF][PIPE_CHUNK / 4];
    const int tid = threadIdx.x;
    if (tid == 0)
        for (int b = 0; b < PIPE_NBUF; ++b) { volta::mbar_init(&full[b], 1); volta::mbar_init(&empty[b], PIPE_THREADS - 1); }
    volta::fence_async();
    __syncthreads();
    if (tid == 0) {  // producer (its warp-mates are consumers: relies on Volta independent thread scheduling)
        for (int it = 0; it < PIPE_NIT; ++it) {
            const int b = it % PIPE_NBUF;
            if (it >= PIPE_NBUF && !timed_wait(&empty[b], (unsigned) ((it / PIPE_NBUF) - 1) & 1u, timeout)) return;
            const uint32_t* s = src + (size_t) it * (PIPE_CHUNK / 4);
            switch (it % 3) {
            case 0:
                volta::mbar_arrive_expect_tx(&full[b], PIPE_CHUNK);
                volta::bulk_g2s(&buf[b][0], s, PIPE_CHUNK / 2, &full[b]);
                volta::bulk_g2s(&buf[b][PIPE_CHUNK / 8], s + PIPE_CHUNK / 8, PIPE_CHUNK / 2, &full[b]);
                break;
            case 1:
                volta::mbar_expect_tx(&full[b], PIPE_CHUNK);
                volta::bulk_g2s(&buf[b][0], s, PIPE_CHUNK / 2, &full[b]);
                volta::bulk_g2s(&buf[b][PIPE_CHUNK / 8], s + PIPE_CHUNK / 8, PIPE_CHUNK / 2, &full[b]);
                volta::mbar_arrive(&full[b]);
                break;
            default:
                volta::bulk_g2s(&buf[b][0], s, PIPE_CHUNK / 2, &full[b]);
                volta::mbar_arrive_expect_tx(&full[b], PIPE_CHUNK);
                volta::bulk_g2s(&buf[b][PIPE_CHUNK / 8], s + PIPE_CHUNK / 8, PIPE_CHUNK / 2, &full[b]);
                break;
            }
        }
        return;
    }
    unsigned long long sum = 0;
    for (int it = 0; it < PIPE_NIT; ++it) {
        const int b = it % PIPE_NBUF;
        if (!timed_wait(&full[b], (unsigned) (it / PIPE_NBUF) & 1u, timeout)) return;
        const uint32_t* s = src + (size_t) it * (PIPE_CHUNK / 4);
        for (int w = tid % 64; w < PIPE_CHUNK / 4; w += 64) {  // each word read by ~2 threads
            const uint32_t v = buf[b][w];
            if (v != s[w]) atomicAdd(errs, 1);
            sum += v;
        }
        volta::mbar_arrive(&empty[b]);
    }
    sums[tid] = sum;
}
static void test_mbar() {
    {
        Report R("mbarrier script (1 thread)");
        std::vector<uint4> src(16);
        for (auto& v : src) v = make_uint4(ru32(), ru32(), ru32(), ru32());
        uint4 *dsrc, *dout; uint32_t* dres;
        CK(cudaMalloc(&dsrc, 256)); CK(cudaMalloc(&dout, 12 * 16)); CK(cudaMalloc(&dres, 128));
        CK(cudaMemcpy(dsrc, src.data(), 256, cudaMemcpyHostToDevice));
        CK(cudaMemset(dres, 0xff, 128));
        LAUNCH(k_mbar_script, 1, 32, dsrc, dres, dout);
        CK(cudaDeviceSynchronize());
        uint32_t res[32]; uint4 out[12];
        CK(cudaMemcpy(res, dres, 128, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(out, dout, sizeof out, cudaMemcpyDeviceToHost));
        const uint32_t exp[] = {0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, (2u << 16) | 2u, 0x80000000u, 0, 1};
        const int n = sizeof exp / 4;
        if ((int) res[31] != n) R.fail("recorded %u steps, expected %d", res[31], n);
        for (int i = 0; i < n; ++i) { ++R.checked; if (res[i] != exp[i]) R.fail("step %d got %08x expected %08x", i, res[i], exp[i]); }
        for (int i : {0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11}) {  // buf[7] is not written by the script
            ++R.checked;
            if (memcmp(&out[i], &src[i], 16)) R.fail("bulk data word %d differs", i);
        }
        R.done();
        CK(cudaFree(dsrc)); CK(cudaFree(dout)); CK(cudaFree(dres));
    }
    {
        Report R("mbarrier pipeline 3 bufs x 36 it");
        const int nw = PIPE_NIT * PIPE_CHUNK / 4;
        std::vector<uint32_t> src(nw);
        for (auto& v : src) v = ru32();
        uint32_t* dsrc; int *derr, *dto; unsigned long long* dsum;
        CK(cudaMalloc(&dsrc, nw * 4)); CK(cudaMalloc(&derr, 4)); CK(cudaMalloc(&dto, 4)); CK(cudaMalloc(&dsum, PIPE_THREADS * 8));
        CK(cudaMemcpy(dsrc, src.data(), nw * 4, cudaMemcpyHostToDevice));
        for (int rep = 0; rep < 20; ++rep) {
            CK(cudaMemset(derr, 0, 4)); CK(cudaMemset(dto, 0, 4)); CK(cudaMemset(dsum, 0, PIPE_THREADS * 8));
            LAUNCH(k_mbar_pipe, 1, PIPE_THREADS, dsrc, derr, dto, dsum);
            CK(cudaDeviceSynchronize());
            int err, to; unsigned long long sums[PIPE_THREADS];
            CK(cudaMemcpy(&err, derr, 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&to, dto, 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(sums, dsum, sizeof sums, cudaMemcpyDeviceToHost));
            for (int t = 1; t < PIPE_THREADS; ++t) {
                unsigned long long ref = 0;
                for (int it = 0; it < PIPE_NIT; ++it)
                    for (int w = t % 64; w < PIPE_CHUNK / 4; w += 64) ref += src[(size_t) it * (PIPE_CHUNK / 4) + w];
                ++R.checked;
                if (sums[t] != ref) R.fail("rep %d thread %d checksum %llx expected %llx", rep, t, sums[t], ref);
            }
            ++R.checked;
            if (err) R.fail("rep %d: %d stale/overwritten words seen", rep, err);
            if (to) R.fail("rep %d: a wait timed out (deadlock)", rep);
        }
        R.done();
        CK(cudaFree(dsrc)); CK(cudaFree(derr)); CK(cudaFree(dto)); CK(cudaFree(dsum));
    }
}

// ------------------------------------------------------------------------------------------------------------------
// 7. latent issues: lane id from threadIdx.x; saddr() of a 64-bit shared-window offset
__global__ void k_saddr(uint32_t* out) {
    __shared__ uint32_t x[4];
    x[threadIdx.x & 3] = 0;
    const size_t off = __cvta_generic_to_shared(&x[1]);  // size_t == unsigned long == uint64_t on LP64
    out[0] = (uint32_t) off;
    out[1] = volta::saddr(off);
}

// ------------------------------------------------------------------------------------------------------------------
// 8. proposed additions (not in the header yet): cvt.rna.tf32.f32 and movmatrix.m8n8.trans.b16
__device__ __forceinline__ uint32_t prop_cvt_rna_tf32(float x) {
    const uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fffffffu;  // NaN -> canonical NaN
    return (u + 0x1000u) & 0xffffe000u;                         // nearest, ties away from zero; overflow -> inf
}
__device__ __forceinline__ uint32_t prop_movmatrix_trans(uint32_t a) {
    const int l = linear_lane(), r = l >> 2, c = 2 * (l & 3);
    const uint32_t x0 = __shfl_sync(0xffffffffu, a, c * 4 + (r >> 1));
    const uint32_t x1 = __shfl_sync(0xffffffffu, a, (c + 1) * 4 + (r >> 1));
    const int sh = (r & 1) * 16;
    return ((x0 >> sh) & 0xffffu) | (((x1 >> sh) & 0xffffu) << 16);
}
__global__ void k_prop(const float* in, int n, uint32_t* tf, const uint32_t* mm_in, uint32_t* mm_out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) tf[i] = prop_cvt_rna_tf32(in[i]);
    if (blockIdx.x == 0 && threadIdx.x < 32) mm_out[threadIdx.x] = prop_movmatrix_trans(mm_in[threadIdx.x]);
}
static uint32_t ref_rna_tf32(float x) {
    if (std::isnan(x)) return 0x7fffffffu;
    if (std::isinf(x)) return fbits(x);
    const double a = fabs((double) x);
    if (a == 0) return fbits(x);
    // tf32: 10 explicit mantissa bits, fp32 exponent range (subnormals included, same quantum 2^-136 ... )
    int e; frexp(a, &e);                       // a = f * 2^e, f in [0.5,1)
    int q = std::max(e - 11, -149 + 13);       // quantum exponent: 11 significant bits, subnormal quantum 2^-136
    const double unit = std::ldexp(1.0, q);
    const double m = a / unit;
    double r = floor(m);
    if (m - r >= 0.5) r += 1;                  // ties away
    double v = r * unit;
    float f = (float) v;
    if (v > 3.4028234663852886e38) f = INFINITY;
    return fbits(std::signbit(x) ? -f : f);
}
static void test_proposed() {
    Report Rt("proposed cvt_rna_tf32"), Rm("proposed movmatrix_trans");
    std::vector<float> v;
    for (float f : {0.f, -0.f, 1.f, bitsf(0x3f801000u), bitsf(0x3f800fffu), bitsf(0x3f803000u), bitsf(0x7f7fffffu), bitsf(0x7f7fefffu),
                    bitsf(0x00001000u), bitsf(0x00000fffu), bitsf(0x807ff000u), INFINITY, -INFINITY, NAN})
        v.push_back(f);
    while (v.size() < 20000) v.push_back(bitsf(ru32()));
    const int n = (int) v.size();
    float* din; uint32_t *dtf, *dmi, *dmo;
    CK(cudaMalloc(&din, n * 4)); CK(cudaMalloc(&dtf, n * 4)); CK(cudaMalloc(&dmi, 128)); CK(cudaMalloc(&dmo, 128));
    uint32_t mi[32];
    for (int l = 0; l < 32; ++l) mi[l] = (uint32_t) ((l / 4) * 8 + 2 * (l % 4)) | (uint32_t) ((l / 4) * 8 + 2 * (l % 4) + 1) << 16;  // M[r][c] = 8r+c
    CK(cudaMemcpy(din, v.data(), n * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dmi, mi, 128, cudaMemcpyHostToDevice));
    LAUNCH(k_prop, (n + 255) / 256, 256, din, n, dtf, dmi, dmo);
    CK(cudaDeviceSynchronize());
    std::vector<uint32_t> tf(n); uint32_t mo[32];
    CK(cudaMemcpy(tf.data(), dtf, n * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(mo, dmo, 128, cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) {
        const uint32_t r = ref_rna_tf32(v[i]);
        ++Rt.checked;
        const bool ok = tf[i] == r || (std::isnan(v[i]) && std::isnan(bitsf(tf[i])));
        if (!ok) Rt.fail("%08x got %08x expected %08x", fbits(v[i]), tf[i], r);
    }
    for (int l = 0; l < 32; ++l) {  // transposed: lane l holds MT[l/4][2(l%4)..] = M[2(l%4)..][l/4]
        const uint32_t r = (uint32_t) (2 * (l % 4) * 8 + l / 4) | (uint32_t) ((2 * (l % 4) + 1) * 8 + l / 4) << 16;
        ++Rm.checked;
        if (mo[l] != r) Rm.fail("lane %d got %08x expected %08x", l, mo[l], r);
    }
    Rt.done(); Rm.done();
    CK(cudaFree(din)); CK(cudaFree(dtf)); CK(cudaFree(dmi)); CK(cudaFree(dmo));
}

int main(int argc, char** argv) {
    const std::string g = argc > 1 ? argv[1] : "all";
    // keep the context small: production owns ~15.6 GiB of this 16 GiB card
    {
        cudaError_t e = cudaFree(0);
        size_t fr = 0, tot = 0;
        cudaError_t e2 = cudaMemGetInfo(&fr, &tot);
        printf("context: %s / meminfo %s, free %zu MiB\n", cudaGetErrorString(e), cudaGetErrorString(e2), fr >> 20);
        CK(cudaDeviceSetLimit(cudaLimitStackSize, 256));
        CK(cudaDeviceSetLimit(cudaLimitPrintfFifoSize, 1 << 16));
        CK(cudaDeviceSetLimit(cudaLimitMallocHeapSize, 1 << 20));
        cudaMemGetInfo(&fr, &tot);
        printf("after limits: free %zu MiB\n", fr >> 20);
    }
    auto on = [&](const char* n) { return g == "all" || g == n; };
    if (on("mma"))
        for (int m = 0; m < M_NMODES; ++m) { Report R(kMmaName[m]); test_mma(m, 300, dim3(32), R); R.done(); }
    if (on("ldm")) { Report R("ldmatrix x1/x2/x4 (.trans)"); test_ldm(dim3(32), R); R.done(); }
    if (on("cpasync")) { Report R("cp.async 4/8/16 + zero-fill"); test_cpasync(R); R.done(); }
    if (on("cvt")) test_cvt();
    if (on("reduce")) { Report R("__reduce_*_sync"); test_reduce(R); R.done(); }
    if (on("mbar") || on("mbarpipe")) test_mbar();
    if (on("latent")) {
        { Report R("[latent] mma with blockDim (16,2)"); test_mma(M_F16, 20, dim3(16, 2), R); R.done(); }
        { Report R("[latent] ldmatrix x4 blockDim (16,2)"); test_ldm(dim3(16, 2), R, 4); R.done(); }
        {
            Report R("[latent] saddr(size_t shared offset)");
            uint32_t* d; CK(cudaMalloc(&d, 8)); LAUNCH(k_saddr, 1, 32, d); CK(cudaDeviceSynchronize());
            uint32_t o[2]; CK(cudaMemcpy(o, d, 8, cudaMemcpyDeviceToHost)); CK(cudaFree(d));
            ++R.checked;
            if (o[0] != o[1]) R.fail("shared offset %08x passed as size_t -> saddr() gives %08x", o[0], o[1]);
            R.done();
        }
    }
    if (on("proposed")) test_proposed();
    printf("%s: %d failing group(s)\n", g.c_str(), g_fail);
    return g_fail ? 1 : 0;
}
