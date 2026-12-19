// src/models/qwen4exp/prefill/bf16s_volta.cuh - basalt-volta: Y[T, N] = X[T, K] . W[N, K]^T for BF16 X and W on
// Volta's tensor cores (mma.sync m8n8k4, FP16 x FP16 -> FP32).  BF16 has no tensor-core form on sm_70 (cuBLAS runs
// such products as an FP32 SIMT emulation), but a BF16 value is an FP16 value after a power of two when it lands in
// FP16's range: every row of X (token) and of W (output) takes the power 2^s that puts its largest |value| in
// [2^15, 2^16), and a row is coded only when every one of its values times 2^s comes back exactly from its FP16 code
// (checked per value).  The products of codes are then exact, the tensor core adds them in FP32 (truncating inside
// its k4 dots, owner-approved for these products), and the sums are scaled back by 2^-(s_t + s_n), exact in FP32.  A row
// that does not fit (more than ~32 binades of spread, Inf, NaN) leaves its outputs to an FP32 FMA kernel.  A sum's
// order depends on K only: a token's bits do not depend on the launch's width, its tile shapes or its segments (#132).
#pragma once
#if defined(BASALT_VOLTA)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::prefill::bf16s {

constexpr int kBad = 127;     // a row's shift when its values have no exact FP16 codes
constexpr int kMaxSeg = 3;
constexpr int kCodedMaxN = 320;   // up to this many rows: W coded once into the workspace, a CTA takes every row

struct Seg {
    const uint16_t* W;
    float* Y;
    int64_t ldy;
    int N, row0;              // its rows, and its first row in the launch's concatenated rows
};
struct Args {
    const uint16_t* X;
    const uint16_t* codes;    // [Nv][K] FP16 codes of W (the coded configurations), else null
    Seg seg[kMaxSeg];
    const int* xs;            // [T] token shifts
    const int* ws;            // [Nv] row shifts
    int nseg, Nv, T, K, beta;
    int rtiles, ttiles, group;
};

__device__ __forceinline__ float pow2f(int e) { return __uint_as_float((unsigned) (127 + e) << 23); }   // |e| <= 126
// v * 2^-(a + b), exact while the result is a normal FP32 value
__device__ __forceinline__ float unscale(float v, int a, int b) {
    const int e = -(a + b);
    if (e >= -126 && e <= 127) return __fmul_rn(v, pow2f(e));
    return __fmul_rn(__fmul_rn(v, pow2f(-a)), pow2f(-b));
}
// two BF16 values (low, high half) times sc as an FP16 pair
__device__ __forceinline__ uint32_t code2(uint32_t w, float sc) {
    const __half2 h = __floats2half2_rn(__uint_as_float(w << 16) * sc, __uint_as_float(w & 0xffff0000u) * sc);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ uint4 code8(const uint4& v, float sc) {
    return make_uint4(code2(v.x, sc), code2(v.y, sc), code2(v.z, sc), code2(v.w, sc));
}
// the pair's codes give the values back
__device__ __forceinline__ bool exact2(uint32_t w, uint32_t c, float sc) {
    const __half2 h = *reinterpret_cast<const __half2*>(&c);
    return __low2float(h) == __uint_as_float(w << 16) * sc && __high2float(h) == __uint_as_float(w & 0xffff0000u) * sc;
}
__device__ __forceinline__ bool exact8(const uint4& v, const uint4& c, float sc) {
    return exact2(v.x, c.x, sc) && exact2(v.y, c.y, sc) && exact2(v.z, c.z, sc) && exact2(v.w, c.w, sc);
}
__device__ __forceinline__ unsigned max_abs2(uint32_t w) { return max(w & 0x7fffu, (w >> 16) & 0x7fffu); }
__device__ __forceinline__ unsigned max_abs8(const uint4& v) {
    return max(max(max_abs2(v.x), max_abs2(v.y)), max(max_abs2(v.z), max_abs2(v.w)));
}

// one warp a row: its shift (kBad when a value has no exact code) and, when bad, its index in list; with codes, the
// row's FP16 codes at codes[row_off + row]
constexpr int kShiftRegs = 8;   // 16-byte words a lane holds (K <= 2048 read once)
__global__ void __launch_bounds__(256) shift_kernel(const uint16_t* __restrict__ M, int rows, int K, int row_off,
                                                    int* __restrict__ shift, int* __restrict__ list,
                                                    int* __restrict__ count, uint16_t* __restrict__ codes) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= rows) return;
    const uint4* p = reinterpret_cast<const uint4*>(M + (int64_t) row * K);
    uint4* cd = codes != nullptr ? reinterpret_cast<uint4*>(codes + (int64_t) (row_off + row) * K) : nullptr;
    const int n8 = K / 8;
    uint4 v[kShiftRegs];
    unsigned mx = 0;
#pragma unroll
    for (int i = 0; i < kShiftRegs; ++i) {
        const int c = lane + 32 * i;
        v[i] = c < n8 ? __ldg(p + c) : make_uint4(0, 0, 0, 0);
        mx = max(mx, max_abs8(v[i]));
    }
    for (int c = lane + 32 * kShiftRegs; c < n8; c += 32) mx = max(mx, max_abs8(__ldg(p + c)));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = max(mx, (unsigned) __shfl_xor_sync(0xffffffffu, mx, o));
    const int e = (int) (mx >> 7) - 127;   // the largest |value|'s exponent (biased 0: subnormal, very small)
    const int s = mx == 0 ? 0 : min(100, max(-100, 15 - e));
    const float sc = pow2f(s);
    bool ok = mx < 0x7f80u;               // no Inf, no NaN
#pragma unroll
    for (int i = 0; i < kShiftRegs; ++i) {
        const int c = lane + 32 * i;
        const uint4 h = code8(v[i], sc);
        ok = ok && exact8(v[i], h, sc);
        if (cd != nullptr && c < n8) cd[c] = h;
    }
    for (int c = lane + 32 * kShiftRegs; c < n8; c += 32) {
        const uint4 u = __ldg(p + c), h = code8(u, sc);
        ok = ok && exact8(u, h, sc);
        if (cd != nullptr) cd[c] = h;
    }
    const bool bad = __any_sync(0xffffffffu, !ok);
    if (lane == 0) {
        shift[row_off + row] = bad ? kBad : s;
        if (bad) list[atomicAdd(count, 1)] = row_off + row;
    }
}

__device__ __forceinline__ void mma884(float (&c)[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
        "{%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
__device__ __forceinline__ int seg_of(const Args& p, int nv) {
    int s = 0;
    while (s + 1 < p.nseg && nv >= p.seg[s + 1].row0) ++s;
    return s;
}

// A CTA: RW x 64 rows by TW x 32 tokens, a warp 64 rows x 32 tokens, K in BK-value stages through two shared buffers,
// the next two stages' loads in registers (coded to FP16 on their way to shared memory; W's rows already coded when
// WC), as the int8 tensor-core kernel (src/prefill/i8_gemm.cu) runs its stages.
template <int RW_, int TW_, int BK_, bool WC_>
struct Cfg {
    static constexpr int RW = RW_, TW = TW_, BR = 64 * RW, BT = 32 * TW, BK = BK_;
    static constexpr bool WC = WC_;
    static constexpr int NT = RW * TW * 32;
    static constexpr int LDB = 2 * BK + 16;                 // bytes a row: a load phase's 8 rows on distinct banks
    static constexpr int STAGE = (BR + BT) * LDB;
    static constexpr int RQ = BK / 8;                       // 16-byte loads a row
    static constexpr int WU = (BR * RQ + NT - 1) / NT, AU = (BT * RQ + NT - 1) / NT;
    static constexpr int OLD = BR + 4;                      // the epilogue's FP32 tile [token][row]
    static constexpr int PT = 2 * STAGE >= BT * OLD * 4 ? BT : 2 * STAGE >= 64 * OLD * 4 ? 64 : 32;   // its tokens a pass
    static constexpr int SMEM = 2 * STAGE;
    static_assert(PT * OLD * 4 <= SMEM && BT % PT == 0, "");
};

template <class C>
__global__ void __launch_bounds__(C::NT) gemm_kernel(const __grid_constant__ Args p) {
    constexpr int BR = C::BR, BT = C::BT, BK = C::BK, NT = C::NT, LDB = C::LDB, RQ = C::RQ;
    extern __shared__ __align__(16) unsigned char sm[];
    __shared__ int s_x[BT], s_w[BR];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int id = blockIdx.x, span = p.group * p.rtiles, gr = id / span, in = id - gr * span;
    const int gn = min(p.group, p.ttiles - gr * p.group);
    const int row0 = (in / gn) * BR, tok0 = (gr * p.group + in % gn) * BT;
    const int K = p.K, nk = K / BK;
    for (int i = tid; i < BT; i += NT) s_x[i] = tok0 + i < p.T ? p.xs[tok0 + i] : 0;
    for (int i = tid; i < BR; i += NT) s_w[i] = row0 + i < p.Nv ? p.ws[row0 + i] : 0;
    __syncthreads();
    // a thread's rows: the same every stage
    const uint16_t* wp[C::WU];
    const uint16_t* ap[C::AU];
    float wsc[C::WU], asc[C::AU];
#pragma unroll
    for (int h = 0; h < C::WU; ++h) {
        const int it = tid + h * NT, r = it / RQ, c = (it % RQ) * 8, nv = row0 + r;
        wp[h] = nullptr;
        wsc[h] = 1.0f;
        if (it < BR * RQ && nv < p.Nv) {
            if constexpr (C::WC) {
                wp[h] = p.codes + (int64_t) nv * K + c;
            } else {
                const Seg& sg = p.seg[seg_of(p, nv)];
                wp[h] = sg.W + (int64_t) (nv - sg.row0) * K + c;
                wsc[h] = pow2f(s_w[r] == kBad ? 0 : s_w[r]);
            }
        }
    }
#pragma unroll
    for (int h = 0; h < C::AU; ++h) {
        const int it = tid + h * NT, r = it / RQ, c = (it % RQ) * 8, tk = tok0 + r;
        ap[h] = it < BT * RQ && tk < p.T ? p.X + (int64_t) tk * K + c : nullptr;
        asc[h] = it < BT * RQ ? pow2f(s_x[r] == kBad ? 0 : s_x[r]) : 1.0f;
    }
    const int qp = (lane >> 2) & 3, hf = lane >> 4, li = lane & 3;
    const int wr = warp % C::RW, wt = warp / C::RW;
    const int fa = (wr * 64 + hf * 8 + (qp & 1) * 4 + li) * LDB;
    const int fb = (BR + wt * 32 + hf * 8 + (qp >> 1) * 4 + li) * LDB;
    float acc[4][2][8];
#pragma unroll
    for (int g = 0; g < 4; ++g)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int x = 0; x < 8; ++x) acc[g][h][x] = 0.0f;
    struct Ld {
        uint4 w[C::WU], a[C::AU];
    };
    const auto load = [&](Ld& L, int kt) {
        const int k0 = kt * BK;
#pragma unroll
        for (int h = 0; h < C::WU; ++h)
            L.w[h] = wp[h] != nullptr ? __ldg(reinterpret_cast<const uint4*>(wp[h] + k0)) : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int h = 0; h < C::AU; ++h)
            L.a[h] = ap[h] != nullptr ? __ldg(reinterpret_cast<const uint4*>(ap[h] + k0)) : make_uint4(0, 0, 0, 0);
    };
    const auto store = [&](const Ld& L, unsigned char* sb) {
#pragma unroll
        for (int h = 0; h < C::WU; ++h) {
            const int it = tid + h * NT, r = it / RQ, c = (it % RQ) * 8;
            if (it < BR * RQ) *reinterpret_cast<uint4*>(sb + r * LDB + 2 * c) = C::WC ? L.w[h] : code8(L.w[h], wsc[h]);
        }
#pragma unroll
        for (int h = 0; h < C::AU; ++h) {
            const int it = tid + h * NT, r = it / RQ, c = (it % RQ) * 8;
            if (it < BT * RQ) *reinterpret_cast<uint4*>(sb + (BR + r) * LDB + 2 * c) = code8(L.a[h], asc[h]);
        }
    };
    const auto stage = [&](int kt, const Ld& next, Ld& spare) {
        if (kt + 2 < nk) load(spare, kt + 2);
        const unsigned char* sb = sm + (kt & 1) * C::STAGE;
#pragma unroll
        for (int kk = 0; kk < BK / 8; ++kk) {
            uint4 a[4], b[2];
#pragma unroll
            for (int g = 0; g < 4; ++g) a[g] = *reinterpret_cast<const uint4*>(sb + fa + g * 16 * LDB + 16 * kk);
#pragma unroll
            for (int h = 0; h < 2; ++h) b[h] = *reinterpret_cast<const uint4*>(sb + fb + h * 16 * LDB + 16 * kk);
#pragma unroll
            for (int g = 0; g < 4; ++g)
#pragma unroll
                for (int h = 0; h < 2; ++h) mma884(acc[g][h], a[g].x, a[g].y, b[h].x, b[h].y);
#pragma unroll
            for (int g = 0; g < 4; ++g)
#pragma unroll
                for (int h = 0; h < 2; ++h) mma884(acc[g][h], a[g].z, a[g].w, b[h].z, b[h].w);
        }
        if (kt + 1 < nk) store(next, sm + ((kt + 1) & 1) * C::STAGE);
        __syncthreads();
    };
    Ld L0, L1;
    load(L0, 0);
    if (nk > 1) load(L1, 1);
    store(L0, sm);
    __syncthreads();
    for (int kt = 0; kt < nk; kt += 2) {
        stage(kt, L1, L0);
        if (kt + 1 < nk) stage(kt + 1, L0, L1);
    }
    // the sums through shared memory [token][row] (PT tokens a pass), then stored a row run per token
    float* o32 = reinterpret_cast<float*>(sm);
#pragma unroll
    for (int p0 = 0; p0 < BT; p0 += C::PT) {
        if (p0 > 0) __syncthreads();
#pragma unroll
        for (int g = 0; g < 4; ++g)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int x = 0; x < 8; ++x) {
                    const int r = wr * 64 + g * 16 + hf * 8 + (qp & 1) * 4 + (lane & 1) + (x & 2);
                    const int t = wt * 32 + h * 16 + ((x >> 2) & 1) * 8 + (qp >> 1) * 4 + (lane & 2) + (x & 1) - p0;
                    if (t >= 0 && t < C::PT) o32[t * C::OLD + r] = acc[g][h][x];
                }
        __syncthreads();
        for (int i = tid; i < C::PT * BR; i += NT) {
            const int t = i / BR, r = i % BR, tk = tok0 + p0 + t, nv = row0 + r;
            if (tk >= p.T || nv >= p.Nv) continue;
            const int sx = s_x[p0 + t], sw = s_w[r];
            if (sx == kBad || sw == kBad) continue;   // the fallback's
            const Seg& sg = p.seg[seg_of(p, nv)];
            float* y = sg.Y + (int64_t) tk * sg.ldy + (nv - sg.row0);
            const float v = unscale(o32[t * C::OLD + r], sx, sw);
            *y = p.beta ? __fadd_rn(*y, v) : v;
        }
    }
}

// the outputs of the rows without codes: a warp an output, FP32 FMA over K (exact products), lanes' sums in a fixed tree
__global__ void __launch_bounds__(256) fallback_kernel(const __grid_constant__ Args p, const int* __restrict__ lx,
                                                       const int* __restrict__ lw, const int* __restrict__ counts) {
    const int64_t cx = counts[0], cw = counts[1], total = cx * p.Nv + cw * p.T;
    const int lane = threadIdx.x & 31;
    const int64_t nw = (int64_t) gridDim.x * 8;
    for (int64_t it = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5); it < total; it += nw) {
        int tk, nv;
        if (it < cx * p.Nv) {
            tk = lx[it / p.Nv];
            nv = (int) (it % p.Nv);
        } else {
            const int64_t j = it - cx * p.Nv;
            nv = lw[j / p.T];
            tk = (int) (j % p.T);
            if (p.xs[tk] == kBad) continue;   // that token's item covers it
        }
        const Seg& sg = p.seg[seg_of(p, nv)];
        const uint4* xr = reinterpret_cast<const uint4*>(p.X + (int64_t) tk * p.K);
        const uint4* wr = reinterpret_cast<const uint4*>(sg.W + (int64_t) (nv - sg.row0) * p.K);
        float s = 0.0f;
        for (int c = lane; c < p.K / 8; c += 32) {
            const uint4 a = __ldg(xr + c), b = __ldg(wr + c);
            const uint32_t av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                s = fmaf(__uint_as_float(av[q] << 16), __uint_as_float(bv[q] << 16), s);
                s = fmaf(__uint_as_float(av[q] & 0xffff0000u), __uint_as_float(bv[q] & 0xffff0000u), s);
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) {
            float* y = sg.Y + (int64_t) tk * sg.ldy + (nv - sg.row0);
            *y = p.beta ? __fadd_rn(*y, s) : s;
        }
    }
}

// ---- host side
// the workspace: counts, the shifts and lists of the tokens and rows, then (coded) W's codes
inline size_t meta_bytes(int64_t T, int64_t Nv) { return ((256 + (size_t) (2 * T + 2 * Nv) * sizeof(int)) + 255) & ~(size_t) 255; }
inline bool coded(int64_t Nv) { return Nv <= kCodedMaxN; }
inline size_t ws_bytes(int64_t T, int64_t Nv, int64_t K) {
    return meta_bytes(T, Nv) + (coded(Nv) ? (size_t) Nv * K * sizeof(uint16_t) : 0);
}

template <class C>
inline void launch_cfg(Args& p, cudaStream_t st) {
    static bool raised[64] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (C::SMEM > 48 * 1024 && dev >= 0 && dev < 64 && !raised[dev]) {
        cudaFuncSetAttribute(gemm_kernel<C>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
        raised[dev] = true;
    }
    p.rtiles = (p.Nv + C::BR - 1) / C::BR;
    p.ttiles = (p.T + C::BT - 1) / C::BT;
    p.group = p.ttiles < 8 ? p.ttiles : 8;
    gemm_kernel<C><<<(unsigned) (p.rtiles * p.ttiles), C::NT, C::SMEM, st>>>(p);
}

// The products this path takes: K a whole number of 32-value stages, 16-byte aligned rows, beta 0 or 1, room for the
// shifts (and the codes).  Any width T (the result of a token does not depend on it).
inline bool fits(const uint16_t* X, const Seg* segs, int n, int64_t T, int64_t K, float beta, size_t ws) {
    if (n < 1 || n > kMaxSeg || K % 32 != 0 || K <= 0 || T <= 0 || T > (1 << 30) || ((uintptr_t) X & 15) != 0) return false;
    if (beta != 0.0f && beta != 1.0f) return false;
    int64_t Nv = 0;
    for (int i = 0; i < n; ++i) {
        if (((uintptr_t) segs[i].W & 15) != 0 || segs[i].N <= 0) return false;
        Nv += segs[i].N;
    }
    return Nv < (1 << 30) && ws_bytes(T, Nv, K) <= ws;
}

// segs[i].row0 is filled here.  ws: device scratch of ws_bytes(T, Nv, K), free for the launch's duration on st.
inline void run(const uint16_t* X, Seg* segs, int n, int64_t T, int64_t K, float beta, void* ws, cudaStream_t st) {
    Args p{};
    p.X = X;
    int Nv = 0;
    for (int i = 0; i < n; ++i) {
        segs[i].row0 = Nv;
        p.seg[i] = segs[i];
        Nv += segs[i].N;
    }
    p.nseg = n;
    p.Nv = Nv;
    p.T = (int) T;
    p.K = (int) K;
    p.beta = beta != 0.0f;
    int* counts = static_cast<int*>(ws);
    int* xs = counts + 64;
    int* wsh = xs + T;
    int* lx = wsh + Nv;
    int* lw = lx + T;
    uint16_t* codes = coded(Nv) ? reinterpret_cast<uint16_t*>(static_cast<unsigned char*>(ws) + meta_bytes(T, Nv)) : nullptr;
    p.xs = xs;
    p.ws = wsh;
    p.codes = codes;
    cudaMemsetAsync(counts, 0, 2 * sizeof(int), st);
    shift_kernel<<<(unsigned) ((T + 7) / 8), 256, 0, st>>>(X, (int) T, (int) K, 0, xs, lx, counts, nullptr);
    for (int i = 0; i < n; ++i)
        shift_kernel<<<(unsigned) ((segs[i].N + 7) / 8), 256, 0, st>>>(segs[i].W, segs[i].N, (int) K, segs[i].row0, wsh, lw,
                                                                         counts + 1, codes);
    if (codes != nullptr) {   // a CTA takes every row: X read and coded once
        switch ((Nv + 63) / 64) {
            case 1: launch_cfg<Cfg<1, 4, 32, true>>(p, st); break;
            case 2: launch_cfg<Cfg<2, 4, 32, true>>(p, st); break;
            case 3: launch_cfg<Cfg<3, 2, 32, true>>(p, st); break;
            case 4: launch_cfg<Cfg<4, 2, 32, true>>(p, st); break;
            default: launch_cfg<Cfg<5, 2, 32, true>>(p, st); break;
        }
    } else {
        launch_cfg<Cfg<2, 4, 32, false>>(p, st);
    }
    fallback_kernel<<<160, 256, 0, st>>>(p, lx, lw, counts);
}

}  // namespace basalt::prefill::bf16s
#endif
