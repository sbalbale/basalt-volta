// src/kernels/cuda/gdn_prompt.cu - the prompt path's GDN (include/basalt/kernels/gdn_prompt.hpp): gates, conv, and the
// gated delta rule in chunks of 16 tokens on the tensor cores.
// Per chunk and key head, gdn_prepare_kernel convolves q/k and builds the L2-normalized BF16 q/k packet, and per value
// head the within-chunk solve (I + L)^-1 diag(beta), the decayed q.k products and the cumulative decays;
// gdn_chunk_kernel then convolves the values and carries the FP32 state across the chunks: prediction K S and history
// Q S (TF32 / BF16 MMA), the residual through the solve, the output, and S = decay S + K^T diag(suffix) Delta.
// Adapted from Infernix (Ian Ranson and contributors), src/ops/linear_attention/gated_delta_net/chunked/,
// Apache-2.0: see THIRD_PARTY_LICENSES.
#include "basalt/kernels/gdn_prompt.hpp"
#include "volta/volta_compat.cuh"  // basalt-volta
#include "basalt/prefill/i8_rows.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <type_traits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

constexpr int S = 128;
// the (key-head, value-head) counts this file runs, and the qkv channels they give
template <int HK, int HV> __host__ __device__ constexpr int conv_channels() { return 2 * HK * S + HV * S; }
constexpr int CK = 16;     // tokens per chunk
constexpr int NTH = 256;   // threads of the prepare kernel
constexpr float kLog2E = 1.4426950408889634f;

// q/k of one key head and chunk; shared by the key head's value heads
struct alignas(256) QkChunk {
    __nv_bfloat16 q[CK * S];
    __nv_bfloat16 k[CK * S];
};
// With G_i = sum_{t<=i} g_t and L_ij = beta_i exp(G_i - G_j) k_i.k_j (j < i):
// solve = (I + L)^-1 diag(beta), mqk_ij = exp(G_i - G_j) q_i.k_j (j <= i).
struct alignas(128) Control {
    float solve[CK * CK];
    float mqk[CK * CK];
    float prefix[CK];   // exp(G_i)
    float suffix[CK];   // exp(G_last - G_i)
#ifdef BASALT_VOLTA
    // basalt-volta: flags[0] != 0 when the key head's q/k packet of this chunk holds FP16 codes of q, k times 2^14 (every
    // BF16 value exactly representable, checked); 0 when it holds the BF16 values (the emulated path reads them)
    uint32_t flags[4];
#endif
};
#ifdef BASALT_VOLTA
static_assert(sizeof(QkChunk) == 8192 && sizeof(Control) == 2304, "packet sizes");
#else
static_assert(sizeof(QkChunk) == 8192 && sizeof(Control) == 2176, "packet sizes");
#endif

__host__ __device__ constexpr int vector_index(int row, int col) { return row * S + (col ^ (row * 8)); }
// a 16 x 16 matrix in TF32 MMA A-fragment order: lane (row % 8, col % 8 / 2) holds, per 8 columns, (row, even col),
// (row + 8, even col), (row, odd col), (row + 8, odd col) as one 16-byte word (ninfer's control_fragment_index)
__host__ __device__ constexpr int fragment_index(int row, int col) {
    return (col / 8 * 32 + (row % 8) * 4 + (col % 8) / 2) * 4 + (col % 2) * 2 + row / 8;
}

__device__ __forceinline__ unsigned smem_addr(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    uint32_t out;
    (out) = ::volta::cvt_bf16x2_f32((__float_as_uint(hi)), (__float_as_uint(lo)));
    return out;
}
__device__ __forceinline__ void ldsm_x2(unsigned& r0, unsigned& r1, unsigned a) {
    ::volta::ldmatrix_x2<false>((r0), (r1), (a));
}
__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
    ::volta::ldmatrix_x4<false>((r0), (r1), (r2), (r3), (a));
}
__device__ __forceinline__ void ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
    ::volta::ldmatrix_x4<true>((r0), (r1), (r2), (r3), (a));
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
    ::volta::mma_16816_f32<true>((c[0]), (c[1]), (c[2]), (c[3]), (uint32_t) (a0), (uint32_t) (a1), (uint32_t) (a2), (uint32_t) (a3), (uint32_t) (b0), (uint32_t) (b1), (c[0]), (c[1]), (c[2]), (c[3]));
}
__device__ __forceinline__ void mma_tf32(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
    ::volta::mma_1688_tf32((c[0]), (c[1]), (c[2]), (c[3]), (uint32_t) (a0), (uint32_t) (a1), (uint32_t) (a2), (uint32_t) (a3), (uint32_t) (b0), (uint32_t) (b1), (c[0]), (c[1]), (c[2]), (c[3]));
}
__device__ __forceinline__ void cp16(void* dst, const void* src, int bytes) {
    ::volta::cp_async((smem_addr(dst)), (const void*) (src), 16, (bytes));
}
// FP32 or BF16 activations (a dense prompt chunk passes BF16 rows, a caller on the FP32 path FP32)
__device__ __forceinline__ float ld1(const float* p) { return *p; }
__device__ __forceinline__ float ld1(const __nv_bfloat16* p) { return __bfloat162float(*p); }

// The 4-tap causal conv + SiLU of one channel at token t from its inputs t-3 .. t (the history before the call's first
// token), rounded as the activations are stored: the conv runs inside the kernels that read its output.
__device__ __forceinline__ float round_as(float v, const float*) { return v; }
__device__ __forceinline__ float round_as(float v, const __nv_bfloat16*) { return __bfloat162float(__float2bfloat16_rn(v)); }
template <class In>
__device__ __forceinline__ float conv_silu(float v0, float v1, float v2, float x, const float (&w)[4]) {
    const float s = __fmaf_rn(x, w[3], __fmaf_rn(v2, w[2], __fmaf_rn(v1, w[1], __fmul_rn(v0, w[0]))));
    return round_as(s / (1.0f + __expf(-s)), (const In*) nullptr);
}

template <int G> struct PrepareShared {
    QkChunk qk;
    Control control[G];
    float gram[2][CK * CK];   // K K^T and Q K^T before the decays
    float prefix[G][CK];
    float beta[G][CK];
    float lower[G][CK * CK];
    float sumsq[NTH / 32][CK];   // the q (warps 0 .. 3) and k (4 .. 7) rows' squares, per warp
#ifdef BASALT_VOLTA
    // basalt-volta: the FP16 codes of q, k times 2^14 (the packet the recurrence reads when every one is exact), in qk's
    // layout: the Gram products take them straight to the tensor cores
    alignas(16) __half hq[CK * S];
    __half hk[CK * S];
#endif
};

// Block (chunk, key head): a thread per q/k channel of the head for the conv and norm.  The q/k conv, norm and Gram
// products once per key head, then the control of each of its value heads (qh, qh + 16, ...).
template <class In, int HK, int HV>
__global__ void __launch_bounds__(NTH, 2) gdn_prepare_kernel(const float* __restrict__ hist, const In* __restrict__ qkv,
                                                             const float* __restrict__ conv_w,
                                                             const float* __restrict__ gate,
                                                             const float* __restrict__ beta, float eps, int t0, int slice_T,
                                                             QkChunk* __restrict__ qk_out, Control* __restrict__ ctl_out) {
    constexpr int C = conv_channels<HK, HV>(), G = HV / HK;
    static_assert(CK * G <= 64, "gdn_prepare_kernel warp phases assume at most 64 decay lanes");
    __shared__ PrepareShared<G> sm;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int qh = blockIdx.x % HK, chunk = blockIdx.x / HK;
    const int start = t0 + chunk * CK, length = min(CK, t0 + slice_T - start);
#ifdef BASALT_VOLTA
    bool inexact = false;
#endif
    // the conv: thread = channel (q for warps 0 .. 3, k for 4 .. 7), sliding down the chunk's rows
    const int col = tid & (S - 1), ch = (tid < S ? 0 : HK * S) + qh * S + col;
    const float4 wv = *reinterpret_cast<const float4*>(conv_w + ch * 4);
    const float w[4] = {wv.x, wv.y, wv.z, wv.w};
    const auto input = [&](int t) { return t >= 0 ? ld1(qkv + (int64_t) t * C + ch) : hist[ch * 3 + t + 3]; };
    float x0 = input(start - 3), x1 = input(start - 2), x2 = input(start - 1), v[CK];
#pragma unroll
    for (int r = 0; r < CK; ++r) {
        const float x = r < length ? ld1(qkv + (int64_t) (start + r) * C + ch) : 0.0f;
        v[r] = r < length ? conv_silu<In>(x0, x1, x2, x, w) : 0.0f;
        x0 = x1; x1 = x2; x2 = x;
    }
    // each row's L2 norm over the head's 128 channels: warp sums, then the four warps of q (k)
#pragma unroll
    for (int r = 0; r < CK; ++r) {
        float sq = v[r] * v[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if (lane == 0) sm.sumsq[warp][r] = sq;
    }
    __syncthreads();
    {
        const int w0 = tid < S ? 0 : 4, i = lane % CK;
        const float norm = rsqrtf(sm.sumsq[w0][i] + sm.sumsq[w0 + 1][i] + sm.sumsq[w0 + 2][i] +
                                  sm.sumsq[w0 + 3][i] + eps);
        __nv_bfloat16* dst = tid < S ? sm.qk.q : sm.qk.k;
#pragma unroll
        for (int r = 0; r < CK; ++r) {
            const float inv = __shfl_sync(0xffffffffu, norm, r);
            const __nv_bfloat16 b = __float2bfloat16_rn(v[r] * inv);
            dst[vector_index(r, col)] = b;
#ifdef BASALT_VOLTA
            // exact as FP16 after the power-of-two prescale 2^14 (x * 2^14 is exact in FP32; the FP16 code must give it back)
            const float xs = __bfloat162float(b) * 16384.0f;
            const __half hc = __float2half_rn(xs);
            inexact |= __half2float(hc) != xs;
            (tid < S ? sm.hq : sm.hk)[vector_index(r, col)] = hc;
#endif
        }
    }
#ifdef BASALT_VOLTA
    const bool f16_packet = __syncthreads_or(inexact) == 0;
    if (tid < G * 4) sm.control[tid / 4].flags[tid % 4] = (tid % 4 == 0 && f16_packet) ? 1u : 0u;
#else
    __syncthreads();
#endif
    // Run three independent phases concurrently after sm.qk is ready:
    //   warps 0..1: K K^T and Q K^T into sm.gram
    //   warps 2..3 (first CK*G lanes): gate/beta loads and cumulative decays
    //   warps 4..7: stream sm.qk to qk_out
    const int chunks = (slice_T + CK - 1) / CK;
#ifdef BASALT_VOLTA
    // basalt-volta: K K^T and Q K^T from the exact FP16 codes on the tensor cores (m8n8k4: products exact, FP32 sums
    // truncating as the owner approved), the sums times 2^-28 (exact); the emulated BF16 products below when a code is
    // not exact.  Quad pair qp of lane (hf, qp, li) takes rows hf * 8 + (qp & 1) * 4 + li of A and of K a k4 step
    // (src/prefill/i8_gemm.cu's map).
    if (f16_packet && tid < 64) {
        const __half* a = tid < 32 ? sm.hk : sm.hq;
        const int qp = (lane >> 2) & 3, hf = lane >> 4, li = lane & 3;
        const int ra = hf * 8 + (qp & 1) * 4 + li, rb = hf * 8 + (qp >> 1) * 4 + li;
        float acc[8] = {};
#pragma unroll
        for (int k0 = 0; k0 < S; k0 += 4) {
            const uint2 x = *reinterpret_cast<const uint2*>(a + vector_index(ra, k0));
            const uint2 y = *reinterpret_cast<const uint2*>(sm.hk + vector_index(rb, k0));
            ::volta_hmma::hmma884(acc, x.x, x.y, y.x, y.y);
        }
#pragma unroll
        for (int x = 0; x < 8; ++x) {
            const int r = hf * 8 + (qp & 1) * 4 + (lane & 1) + (x & 2), c = ((x >> 2) & 1) * 8 + (qp >> 1) * 4 + (lane & 2) + (x & 1);
            sm.gram[warp][r * CK + c] = acc[x] * (1.0f / 268435456.0f);
        }
    } else
#endif
    if (tid < 64) {
        const __nv_bfloat16* a = tid < 32 ? sm.qk.k : sm.qk.q;
        float acc[2][4] = {};
#pragma unroll
        for (int off = 0; off < S; off += 16) {
            unsigned af[4];
            ldsm_x4(af[0], af[1], af[2], af[3],
                    smem_addr(a + vector_index((lane & 7) + ((lane >> 3) & 1) * 8, off + (lane >> 4) * 8)));
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                unsigned b[2];
                ldsm_x2(b[0], b[1], smem_addr(sm.qk.k + vector_index(n * 8 + (lane & 7), off + ((lane >> 3) & 1) * 8)));
                mma_bf16(acc[n], af[0], af[1], af[2], af[3], b[0], b[1]);
            }
        }
#pragma unroll
        for (int n = 0; n < 2; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = lane / 4 + (i / 2) * 8, c = n * 8 + (lane & 3) * 2 + (i & 1);
                sm.gram[warp][r * CK + c] = acc[n][i];
            }
    } else if (tid < 64 + CK * G) {
        const int dtid = tid - 64, dwarp = dtid >> 5;
        const int j = dtid / CK, i = dtid % CK, head = qh + j * HK;
        const int live = min(32, CK * G - 32 * dwarp);
        const unsigned mask = live == 32 ? 0xffffffffu : (1u << live) - 1u;
        const int64_t off = (int64_t) (start + i) * HV + head;
        float g = i < length ? gate[off] : 0.0f;
        sm.beta[j][i] = i < length ? beta[off] : 0.0f;
#pragma unroll
        for (int o = 1; o < CK; o <<= 1) {
            const float prev = __shfl_up_sync(mask, g, o, CK);
            if (i >= o) g += prev;
        }
        sm.prefix[j][i] = g;
        sm.control[j].prefix[i] = ex2(g * kLog2E);
        const float last = __shfl_sync(mask, g, CK - 1, CK);
        sm.control[j].suffix[i] = ex2((last - g) * kLog2E);
    } else if (tid >= 128) {
        uint4* qd = reinterpret_cast<uint4*>(qk_out + (int64_t) qh * chunks + chunk);
        const uint4* qs4 = reinterpret_cast<const uint4*>(&sm.qk);
#ifdef BASALT_VOLTA
        if (f16_packet) {   // the codes the norm stored (hq then hk: the packet's q then k)
            static_assert(sizeof(sm.hq) + sizeof(sm.hk) == sizeof(QkChunk), "");
            const uint4* hq4 = reinterpret_cast<const uint4*>(sm.hq);
            const uint4* hk4 = reinterpret_cast<const uint4*>(sm.hk);
            constexpr int NQ = (int) (sizeof(sm.hq) / 16);
            for (int i = tid - 128; i < (int) (sizeof(QkChunk) / 16); i += 128) qd[i] = i < NQ ? hq4[i] : hk4[i - NQ];
        } else {
            for (int i = tid - 128; i < (int) (sizeof(QkChunk) / 16); i += 128) qd[i] = qs4[i];
        }
#else
#pragma unroll
        for (int i = tid - 128; i < (int) (sizeof(QkChunk) / 16); i += 128) qd[i] = qs4[i];
#endif
    }
    __syncthreads();
    for (int e = tid; e < G * CK * CK; e += NTH) {
        const int j = e / (CK * CK), r = (e / CK) % CK, c = e % CK;
        // no exponential above the diagonal: the gate sums can be large negatives
        const float decay = r >= c ? ex2((sm.prefix[j][r] - sm.prefix[j][c]) * kLog2E) : 0.0f;
        const float kk = r >= c ? sm.gram[0][r * CK + c] * decay : 0.0f;
        sm.lower[j][r * CK + c] = r > c ? sm.beta[j][r] * kk : 0.0f;
        sm.control[j].mqk[fragment_index(r, c)] = r >= c ? sm.gram[1][r * CK + c] * decay : 0.0f;
    }
    __syncthreads();
    // Each column of (I + L)^-1 depends only on its own earlier rows; warps 2..7 stream the already-finished
    // mqk/prefix/suffix tail of Control while warps 0..1 run the triangular solve.
    constexpr int CW = (int) (sizeof(Control) / 16);
    constexpr int SW = (int) (sizeof(sm.control[0].solve) / 16);
    constexpr int TW = CW - SW;
    if (tid < G * CK) {
        const int head = tid / CK, c = tid % CK;
        const float* lower = sm.lower[head];
        const float scale = sm.beta[head][c];
        float column[CK];
#pragma unroll
        for (int r = 0; r < CK; ++r) {
            float v = r == c ? 1.0f : 0.0f;
#pragma unroll
            for (int j = 0; j < r; ++j) v = fmaf(-lower[r * CK + j], column[j], v);
            column[r] = v;
            sm.control[head].solve[fragment_index(r, c)] = v * scale;
        }
    } else if (tid >= 64) {
        for (int e = tid - 64; e < G * TW; e += NTH - 64) {
            const int j = e / TW, w = SW + (e % TW);
            reinterpret_cast<uint4*>(ctl_out + (int64_t) (qh + j * HK) * chunks + chunk)[w] =
                reinterpret_cast<const uint4*>(&sm.control[j])[w];
        }
    }
    __syncthreads();
    for (int e = tid; e < G * SW; e += NTH) {
        const int j = e / SW, w = e % SW;
        reinterpret_cast<uint4*>(ctl_out + (int64_t) (qh + j * HK) * chunks + chunk)[w] =
            reinterpret_cast<const uint4*>(&sm.control[j])[w];
    }
}

// ---------------------------------------------------------------- the recurrence
// Block (value head, DV-column stripe): DV / 8 consumer warps, warp w owning value columns 8 w .. 8 w + 7 of the
// stripe and all 128 key rows of the state in its MMA accumulators, and one producer warp that streams the chunks
// through a ring of stages (the q/k and control packets by cp.async, the values through the conv).  A consumer never
// waits on another: the state goes from accumulator to MMA operand by movmatrix transposes and the 16 x 16 products
// gather their operand rows by shuffles, so a chunk has no block barrier.  The stripe width comes from a cost model
// of the 5090 (pick_stripe).  Pipeline, warp-local state and stripe cost model adapted from ninfer (Neroued and
// contributors), src/ops/linear_attention/gated_delta_net/recurrence/rtx5090/chunk_recurrence.cuh and
// recurrence/rtx5090/plan.cpp, Apache-2.0: see THIRD_PARTY_LICENSES.
constexpr int ST = 4;   // ring stages
struct alignas(16) QkTile {
    __nv_bfloat16 q[CK * S];
    __nv_bfloat16 k[CK * S];
};
struct alignas(16) ControlTile {   // Control without its padding
    float solve[CK * CK];
    float mqk[CK * CK];
    float prefix[CK];
    float suffix[CK];
#ifdef BASALT_VOLTA
    uint32_t flags[4];
#endif
};
#ifdef BASALT_VOLTA
static_assert(sizeof(QkTile) == sizeof(QkChunk) && sizeof(ControlTile) == 2192, "tile sizes");
#else
static_assert(sizeof(QkTile) == sizeof(QkChunk) && sizeof(ControlTile) == 2176, "tile sizes");
#endif
template <class In, int DV> struct alignas(16) Stage {
    QkTile qk;
    ControlTile control;
    In value[CK * DV];   // the stripe's conv inputs, [token][column] swizzled by value_index
};
template <class In, int DV> struct ChunkShared {
    Stage<In, DV> stage[ST];
    uint64_t full[ST], empty[ST];
};
// a warp's float2 reads of 8 rows x its 8 columns spread over the banks
template <int DV> __device__ __forceinline__ int value_index(int row, int col) {
    if constexpr (DV >= 32) return row * DV + (col ^ ((row & 3) * 8));
    else if constexpr (DV == 16) return row * DV + (col ^ (((row >> 1) & 1) * 8));
    else return row * DV + col;
}

__device__ __forceinline__ void mbar_init(uint64_t* b, unsigned count) {
    ::volta::mbar_init((smem_addr(b)), (count));
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, unsigned parity) {
    ::volta::mbar_wait_parity((smem_addr(b)), (parity));
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    ::volta::mbar_arrive((smem_addr(b)));
}
__device__ __forceinline__ void mbar_arrive_cp_async(uint64_t* b) {
    ::volta::mbar_arrive((smem_addr(b)));
}
__device__ __forceinline__ unsigned movmatrix_t(unsigned pair) {
    unsigned v;
    v = ::volta::movmatrix_trans(pair);  // basalt-volta
    return v;
}
// The 8 x 8 transpose of an accumulator pair, FP32 kept: the two 16-bit halves move separately.  Lane (g, t) holding
// X[g][2t], X[g][2t+1] gets X[2t][g] (lo) and X[2t+1][g] (hi).
__device__ __forceinline__ void transpose_fp32(float x, float y, float& lo, float& hi) {
    const unsigned a = __float_as_uint(x), b = __float_as_uint(y);
    const unsigned low = movmatrix_t(__byte_perm(a, b, 0x5410)), high = movmatrix_t(__byte_perm(a, b, 0x7632));
    lo = __uint_as_float(__byte_perm(low, high, 0x5410));
    hi = __uint_as_float(__byte_perm(low, high, 0x7632));
}

__device__ __forceinline__ void load_bf16_a(const __nv_bfloat16* p, int k, int lane, unsigned (&a)[4]) {
    ldsm_x4(a[0], a[1], a[2], a[3], smem_addr(p + vector_index((lane & 7) + ((lane >> 3) & 1) * 8, k + (lane >> 4) * 8)));
}
__device__ __forceinline__ void load_bf16_at(const __nv_bfloat16* p, int key, int lane, unsigned (&a)[4]) {
    ldsm_x4_t(a[0], a[1], a[2], a[3], smem_addr(p + vector_index((lane & 7) + (lane >> 4) * 8, key + ((lane >> 3) & 1) * 8)));
}
// acc += M[16 x 16] x X[16 x 8], X in accumulator layout (lane (g, t): rows g and g + 8, columns 2t and 2t + 1),
// M in TF32 A-fragment order (fragment_index).  The B operand is X transposed with FP32 kept, the inner coordinate in
// the order 2t, 2t + 1 that M's fragments follow.
__device__ __forceinline__ void matrix_x(float (&acc)[4], const float* m, const float (&x)[4], int lane) {
#ifdef BASALT_VOLTA
    // basalt-volta: on the CUDA cores, the emulated TF32 MMA's arithmetic bit for bit (TF32 operands, FP32 fmaf in the
    // order of M's columns 0 .. 15), without the transposes and the MMA emulation's shuffles: lane (g, t) gathers
    // X[j][2t], X[j][2t + 1] for all 16 rows j and reads rows g, g + 8 of M as 16-byte fragment words.
    const int g = lane >> 2, t = lane & 3;
    float xs[CK][2];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int src = j * 4 + t;
        xs[j][0] = ::volta::tf32(__float_as_uint(__shfl_sync(0xffffffffu, x[0], src)));
        xs[j][1] = ::volta::tf32(__float_as_uint(__shfl_sync(0xffffffffu, x[1], src)));
        xs[j + 8][0] = ::volta::tf32(__float_as_uint(__shfl_sync(0xffffffffu, x[2], src)));
        xs[j + 8][1] = ::volta::tf32(__float_as_uint(__shfl_sync(0xffffffffu, x[3], src)));
    }
#pragma unroll
    for (int cb = 0; cb < 2; ++cb)
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float4 f = *reinterpret_cast<const float4*>(m + (cb * 32 + g * 4 + p) * 4);
            const int j = cb * 8 + 2 * p;
            const float r0 = ::volta::tf32(__float_as_uint(f.x)), r8 = ::volta::tf32(__float_as_uint(f.y));
            const float s0 = ::volta::tf32(__float_as_uint(f.z)), s8 = ::volta::tf32(__float_as_uint(f.w));
            acc[0] = fmaf(r0, xs[j][0], acc[0]); acc[1] = fmaf(r0, xs[j][1], acc[1]);
            acc[2] = fmaf(r8, xs[j][0], acc[2]); acc[3] = fmaf(r8, xs[j][1], acc[3]);
            acc[0] = fmaf(s0, xs[j + 1][0], acc[0]); acc[1] = fmaf(s0, xs[j + 1][1], acc[1]);
            acc[2] = fmaf(s8, xs[j + 1][0], acc[2]); acc[3] = fmaf(s8, xs[j + 1][1], acc[3]);
        }
#else
    float lo0, hi0, lo1, hi1;
    transpose_fp32(x[0], x[1], lo0, hi0);
    transpose_fp32(x[2], x[3], lo1, hi1);
    const uint4 a0 = *reinterpret_cast<const uint4*>(m + lane * 4), a1 = *reinterpret_cast<const uint4*>(m + (32 + lane) * 4);
    mma_tf32(acc, a0.x, a0.y, a0.z, a0.w, __float_as_uint(lo0), __float_as_uint(hi0));
    mma_tf32(acc, a1.x, a1.y, a1.z, a1.w, __float_as_uint(lo1), __float_as_uint(hi1));
#endif
}

#ifdef BASALT_VOLTA
// ---- basalt-volta: the consumer's BF16 products on Volta's tensor cores (mma.sync.m8n8k4, HMMA.884).
// Exactness: every operand is a BF16 value (8 significant bits) times a power of two, coded in FP16 (11 bits), so the
// codes are the values exactly when they fall in FP16's range: q/k carry 2^14 (checked per chunk in the prepare kernel,
// the packet's flags[0]), the state and Delta a power of two per value column from the column's largest |value| (checked
// per element: the FP16 code times the inverse power must give the BF16 value back).  The tensor core multiplies codes
// exactly and adds in FP32 (truncating, owner-approved); the sums are scaled back by the inverse powers, exact in FP32.
// A warp whose column does not fit (more than ~32 binades of spread, NaN/Inf) takes the emulated BF16 products for that
// product of that chunk, with the same operand values (the FP16 q/k codes decode back to the BF16 values exactly).
__device__ __forceinline__ float pow2f(int e) { return __uint_as_float((unsigned) (127 + e) << 23); }   // |e| <= 126
// the column's power of two: its largest |BF16 value| (bits of the largest |FP32| before rounding) lands in [2^15, 2^16)
__device__ __forceinline__ int col_shift(unsigned max_abs_bits) {
    const unsigned b = (unsigned) __bfloat16_as_ushort(__float2bfloat16_rn(__uint_as_float(max_abs_bits))) << 16;
    if (b == 0) return 0;
    const int eb = (int) (b >> 23);
    if (eb == 0) return 100;
    return min(100, max(-100, 15 - (eb - 127)));
}
__device__ __forceinline__ unsigned abs_bits(float x) { return __float_as_uint(x) & 0x7fffffffu; }
// x0, x1 rounded to BF16 as pack_bf16x2 does, times the column powers, as an FP16 pair; bad when not exact
__device__ __forceinline__ unsigned pack_f16s(float x0, float x1, float sc0, float sc1, float inv0, float inv1, bool& bad) {
    const float b0 = __bfloat162float(__float2bfloat16_rn(x0)), b1 = __bfloat162float(__float2bfloat16_rn(x1));
    const __half2 h = __floats2half2_rn(b0 * sc0, b1 * sc1);
    bad |= (__low2float(h) * inv0 != b0) | (__high2float(h) * inv1 != b1);
    return *reinterpret_cast<const unsigned*>(&h);
}
// an FP16 q/k code pair back to the BF16 pair it codes (exact)
__device__ __forceinline__ unsigned f16q_to_bf16(unsigned u) {
    const __half2 h = *reinterpret_cast<const __half2*>(&u);
    const float lo = __low2float(h) * (1.0f / 16384.0f), hi = __high2float(h) * (1.0f / 16384.0f);
    return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u);
}
__device__ __forceinline__ void f16q_to_bf16(unsigned (&a)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) a[i] = f16q_to_bf16(a[i]);
}
// K S and Q S of one 16-key tile, A straight from the FP16 packet: lane (g, t) is the m8n8k4 A row of token
// g + 8 (t / 2) and reads its 16 codes as two 16-byte words; instruction s takes k = 2s, 2s + 1 (word s of the first)
// and 2 (s ^ 1) + 8, + 9 (word s ^ 1 of the second), as volta_hmma's m16n8k16 form does.  The B shuffles serve both.
__device__ __forceinline__ unsigned word(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ void hmma_dual(float (&c1)[4], float (&c2)[4], const uint4& k_lo, const uint4& k_hi,
                                          const uint4& q_lo, const uint4& q_hi, unsigned b0, unsigned b1, int lane) {
    const int t = lane & 3, h = lane >> 4;
    const uint32_t odd = t & 1;
    const int nb = ((t & 1) + 4 * (t >> 1) + 2 * h) * 4;
    float x[8] = {c1[0], c1[1], c1[2], c1[3], c1[0], c1[1], c1[2], c1[3]};
    float y[8] = {c2[0], c2[1], c2[2], c2[3], c2[0], c2[1], c2[2], c2[3]};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t y0 = __shfl_sync(0xffffffffu, b0, nb + s), y1 = __shfl_sync(0xffffffffu, b1, nb + (s ^ 1));
        ::volta_hmma::hmma884(x, word(k_lo, s), word(k_hi, s ^ 1), y0, y1);
        ::volta_hmma::hmma884(y, word(q_lo, s), word(q_hi, s ^ 1), y0, y1);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        c1[i] = ::volta_hmma::self(odd, x[4 + i], x[i]);
        c2[i] = ::volta_hmma::self(odd, y[4 + i], y[i]);
    }
}
// K^T Delta of one 16-key tile into u (zeroed): lane (g, t) is the A row of key key0 + g + 8 (t / 2), its 16 token codes
// read as halves down the packet's column and paired; k order as hmma_dual's.
__device__ __forceinline__ void hmma_kt(float (&u)[4], const __half* k, int key, unsigned b0, unsigned b1, int lane) {
    const int t = lane & 3, h = lane >> 4;
    const uint32_t odd = t & 1;
    const int nb = ((t & 1) + 4 * (t >> 1) + 2 * h) * 4;
    const unsigned short* kk = reinterpret_cast<const unsigned short*>(k);
    unsigned a[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
        a[i] = (unsigned) kk[vector_index(2 * i, key)] | ((unsigned) kk[vector_index(2 * i + 1, key)] << 16);
    float x[8] = {};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t y0 = __shfl_sync(0xffffffffu, b0, nb + s), y1 = __shfl_sync(0xffffffffu, b1, nb + (s ^ 1));
        ::volta_hmma::hmma884(x, a[s], a[4 + (s ^ 1)], y0, y1);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) u[i] = ::volta_hmma::self(odd, x[4 + i], x[i]);
}
// the column maxima of a lane's columns 2t, 2t + 1 over the warp's rows (lanes g = 0 .. 7)
__device__ __forceinline__ void col_max(unsigned& m0, unsigned& m1) {
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) {
        m0 = max(m0, (unsigned) __shfl_xor_sync(0xffffffffu, m0, o));
        m1 = max(m1, (unsigned) __shfl_xor_sync(0xffffffffu, m1, o));
    }
}
#endif

// The producer only copies: the q/k and control packets and the stripe's raw value rows (zero past T).
template <class In, int HK, int HV, int DV>
__device__ __forceinline__ void produce(ChunkShared<In, DV>& sm, const In* __restrict__ qkv, const QkChunk* __restrict__ qk,
                                        const Control* __restrict__ ctl, int head, int vstart, int chunks, int t0, int slice_T,
                                        int lane) {
    constexpr int C = conv_channels<HK, HV>();
    constexpr int PER_ROW = DV * (int) sizeof(In) / 16, EL = 16 / (int) sizeof(In);   // 16-byte pieces a row, values a piece
    const QkChunk* qsrc = qk + (int64_t) (head % HK) * chunks;
    const Control* csrc = ctl + (int64_t) head * chunks;
    const In* vsrc = qkv + 2 * HK * S + head * S + vstart;
    const int t_end = t0 + slice_T;
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk % ST;
        if (chunk >= ST) mbar_wait(&sm.empty[slot], ((chunk / ST) - 1) & 1);
        Stage<In, DV>& st = sm.stage[slot];
        const uint4* qs = reinterpret_cast<const uint4*>(qsrc + chunk);
        uint4* qd = reinterpret_cast<uint4*>(&st.qk);
#pragma unroll
        for (int i = lane; i < (int) (sizeof(QkTile) / 16); i += 32) cp16(qd + i, qs + i, 16);
        const uint4* cs = reinterpret_cast<const uint4*>(csrc + chunk);
        uint4* cd = reinterpret_cast<uint4*>(&st.control);
#pragma unroll
        for (int i = lane; i < (int) (sizeof(ControlTile) / 16); i += 32) cp16(cd + i, cs + i, 16);
#pragma unroll
        for (int i = lane; i < CK * PER_ROW; i += 32) {
            const int row = i / PER_ROW, col = (i % PER_ROW) * EL, t = t0 + chunk * CK + row;
            cp16(st.value + value_index<DV>(row, col), vsrc + (int64_t) (t < t_end ? t : 0) * C + col, t < t_end ? 16 : 0);
        }
        mbar_arrive_cp_async(&sm.full[slot]);
    }
}
#ifdef BASALT_VOLTA
// basalt-volta: the producer without cp.async.  The emulated cp.async is a load then a shared store behind a memory
// clobber, so the loads of a chunk ran one global latency after another; here each lane issues a batch of 16-byte
// loads before storing any, and the lanes' 32 arrivals on the full barrier are one update after a warp sync.
template <class In, int HK, int HV, int DV>
__device__ __forceinline__ void produce_volta(ChunkShared<In, DV>& sm, const In* __restrict__ qkv, const QkChunk* __restrict__ qk,
                                              const Control* __restrict__ ctl, int head, int vstart, int chunks, int t0, int slice_T,
                                              int lane) {
    constexpr int C = conv_channels<HK, HV>();
    const int t_end = t0 + slice_T;
    constexpr int PER_ROW = DV * (int) sizeof(In) / 16, EL = 16 / (int) sizeof(In);
    constexpr int NQ = (int) (sizeof(QkTile) / 16), NC = (int) (sizeof(ControlTile) / 16), NV = CK * PER_ROW;
    constexpr int N = NQ + NC + NV, PER = (N + 31) / 32, B = 8;
    const QkChunk* qsrc = qk + (int64_t) (head % HK) * chunks;
    const Control* csrc = ctl + (int64_t) head * chunks;
    const In* vsrc = qkv + 2 * HK * S + head * S + vstart;
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk % ST;
        if (chunk >= ST) mbar_wait(&sm.empty[slot], ((chunk / ST) - 1) & 1);
        Stage<In, DV>& st = sm.stage[slot];
        const uint4* qs = reinterpret_cast<const uint4*>(qsrc + chunk);
        const uint4* cs = reinterpret_cast<const uint4*>(csrc + chunk);
        uint4* qd = reinterpret_cast<uint4*>(&st.qk);
        uint4* cd = reinterpret_cast<uint4*>(&st.control);
#pragma unroll
        for (int b0 = 0; b0 < PER; b0 += B) {
            uint4 v[B];
#pragma unroll
            for (int j = 0; j < B; ++j) {
                const int i = lane + 32 * (b0 + j);
                v[j] = make_uint4(0, 0, 0, 0);
                if (b0 + j < PER && i < N) {
                    if (i < NQ) v[j] = __ldg(qs + i);
                    else if (i < NQ + NC) v[j] = __ldg(cs + (i - NQ));
                    else {
                        const int k = i - NQ - NC, row = k / PER_ROW, col = (k % PER_ROW) * EL, t = t0 + chunk * CK + row;
                        if (t < t_end) v[j] = __ldg(reinterpret_cast<const uint4*>(vsrc + (int64_t) t * C + col));
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < B; ++j) {
                const int i = lane + 32 * (b0 + j);
                if (b0 + j < PER && i < N) {
                    if (i < NQ) qd[i] = v[j];
                    else if (i < NQ + NC) cd[i - NQ] = v[j];
                    else {
                        const int k = i - NQ - NC, row = k / PER_ROW, col = (k % PER_ROW) * EL;
                        *reinterpret_cast<uint4*>(st.value + value_index<DV>(row, col)) = v[j];
                    }
                }
            }
        }
        __threadfence_block();
        __syncwarp();
        if (lane == 0) ::volta::mbar_update(smem_addr(&sm.full[slot]), 32, 0);
    }
}
#endif

__device__ __forceinline__ float2 ld2(const float* p) { return *reinterpret_cast<const float2*>(p); }
__device__ __forceinline__ float2 ld2(const __nv_bfloat16* p) { return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p)); }

// The consumers convolve their own values: lane (g, t) the rows g and g + 8 of its columns 2t, 2t + 1, from the rows
// g - 3 .. g and g + 5 .. g + 8; the rows before the chunk are the previous chunk's 13 .. 15 (lanes g = 5 .. 7 keep
// their row g + 8), or the history before the first.
template <class In, int HK, int HV, int DV>
__device__ __forceinline__ void consume(ChunkShared<In, DV>& sm, float* __restrict__ state, const float* __restrict__ hist,
                                        const In* __restrict__ qkv, const float* __restrict__ conv_w,
                                        __nv_bfloat16* __restrict__ y, int head, int vstart, int chunks, int t0,
                                        int slice_T, int warp, int lane) {
    constexpr int C = conv_channels<HK, HV>();
    constexpr int MT = S / 16;   // key tiles
    const int g = lane / 4, t = lane & 3;
    const size_t rs = (size_t) HV * S;   // state row stride: state[key][value head][value]
    const float scale = rsqrtf((float) S);
    const int col = warp * 8 + t * 2;
    float st[MT][4];   // S[key][value] tiles as MMA accumulators
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const int key = m * 16 + g, v = head * S + vstart + col;
        const float2 a = *reinterpret_cast<const float2*>(state + key * rs + v);
        const float2 b = *reinterpret_cast<const float2*>(state + (key + 8) * rs + v);
        st[m][0] = a.x; st[m][1] = a.y; st[m][2] = b.x; st[m][3] = b.y;
    }
    const int ch = 2 * HK * S + head * S + vstart + col;
    float w0[4], w1[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { w0[i] = conv_w[ch * 4 + i]; w1[i] = conv_w[(ch + 1) * 4 + i]; }
    float2 last = make_float2(0.0f, 0.0f);
    if (g >= 5) {
        if (t0 > 0) last = ld2(qkv + (int64_t) (t0 + g - 8) * C + ch);
        else last = make_float2(hist[ch * 3 + g - 5], hist[(ch + 1) * 3 + g - 5]);
    }
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk % ST;
        float2 prev[3];
#pragma unroll
        for (int i = 0; i < 3; ++i)
            prev[i] = make_float2(__shfl_sync(0xffffffffu, last.x, (5 + i) * 4 + t), __shfl_sync(0xffffffffu, last.y, (5 + i) * 4 + t));
        mbar_wait(&sm.full[slot], (chunk / ST) & 1);
        const Stage<In, DV>& sg = sm.stage[slot];
        const ControlTile& p = sg.control;
        float hist_acc[4] = {}, pred[4] = {};
        // pred = K S and hist = Q S (BF16 MMA, the state rounded to BF16 as their shared B operand)
#ifdef BASALT_VOLTA
        const bool f16_packet = p.flags[0] != 0;
        bool emulate = !f16_packet;
        if (f16_packet) {
            unsigned m0 = 0, m1 = 0;
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                m0 = max(m0, max(abs_bits(st[m][0]), abs_bits(st[m][2])));
                m1 = max(m1, max(abs_bits(st[m][1]), abs_bits(st[m][3])));
            }
            col_max(m0, m1);
            const int e0 = col_shift(m0), e1 = col_shift(m1);
            const float sc0 = pow2f(e0), sc1 = pow2f(e1), inv0 = pow2f(-e0), inv1 = pow2f(-e1);
            bool bad = false;
            const int arow = g + 8 * (t >> 1);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const uint4 k_lo = *reinterpret_cast<const uint4*>(sg.qk.k + vector_index(arow, m * 16));
                const uint4 k_hi = *reinterpret_cast<const uint4*>(sg.qk.k + vector_index(arow, m * 16 + 8));
                const uint4 q_lo = *reinterpret_cast<const uint4*>(sg.qk.q + vector_index(arow, m * 16));
                const uint4 q_hi = *reinterpret_cast<const uint4*>(sg.qk.q + vector_index(arow, m * 16 + 8));
                const unsigned b0 = movmatrix_t(pack_f16s(st[m][0], st[m][1], sc0, sc1, inv0, inv1, bad));
                const unsigned b1 = movmatrix_t(pack_f16s(st[m][2], st[m][3], sc0, sc1, inv0, inv1, bad));
                hmma_dual(pred, hist_acc, k_lo, k_hi, q_lo, q_hi, b0, b1, lane);
            }
            emulate = __any_sync(0xffffffffu, bad);
            if (!emulate) {
                const float u0 = pow2f(-14 - e0), u1 = pow2f(-14 - e1);
                pred[0] *= u0; pred[1] *= u1; pred[2] *= u0; pred[3] *= u1;
                hist_acc[0] *= u0; hist_acc[1] *= u1; hist_acc[2] *= u0; hist_acc[3] *= u1;
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) pred[i] = hist_acc[i] = 0.0f;
            }
        }
        if (emulate)
#endif
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            unsigned ka[4], qa[4];
            load_bf16_a(sg.qk.k, m * 16, lane, ka);
            load_bf16_a(sg.qk.q, m * 16, lane, qa);
#ifdef BASALT_VOLTA
            if (f16_packet) { f16q_to_bf16(ka); f16q_to_bf16(qa); }
#endif
            const unsigned b0 = movmatrix_t(pack_bf16x2(st[m][0], st[m][1]));
            const unsigned b1 = movmatrix_t(pack_bf16x2(st[m][2], st[m][3]));
            mma_bf16(pred, ka[0], ka[1], ka[2], ka[3], b0, b1);
            mma_bf16(hist_acc, qa[0], qa[1], qa[2], qa[3], b0, b1);
        }
        // the values: the conv of rows g and g + 8
        float2 x[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = g - 3 + i;
            x[i] = row >= 0 ? ld2(sg.value + value_index<DV>(row, col)) : row == -3 ? prev[0] : row == -2 ? prev[1] : prev[2];
            x[4 + i] = ld2(sg.value + value_index<DV>(g + 5 + i, col));
        }
        last = x[7];
        const bool live0 = chunk * CK + g < slice_T, live1 = chunk * CK + g + 8 < slice_T;
        const float v00 = live0 ? conv_silu<In>(x[0].x, x[1].x, x[2].x, x[3].x, w0) : 0.0f;
        const float v01 = live0 ? conv_silu<In>(x[0].y, x[1].y, x[2].y, x[3].y, w1) : 0.0f;
        const float v10 = live1 ? conv_silu<In>(x[4].x, x[5].x, x[6].x, x[7].x, w0) : 0.0f;
        const float v11 = live1 ? conv_silu<In>(x[4].y, x[5].y, x[6].y, x[7].y, w1) : 0.0f;
        // residual R = V - diag(prefix) K S
        const float r[4] = {v00 - p.prefix[g] * pred[0], v01 - p.prefix[g] * pred[1],
                            v10 - p.prefix[g + 8] * pred[2], v11 - p.prefix[g + 8] * pred[3]};
        // Delta = solve R
        float d[4] = {};
        matrix_x(d, p.solve, r, lane);
        // out = diag(prefix) Q S + mqk Delta
        hist_acc[0] *= p.prefix[g]; hist_acc[1] *= p.prefix[g];
        hist_acc[2] *= p.prefix[g + 8]; hist_acc[3] *= p.prefix[g + 8];
        matrix_x(hist_acc, p.mqk, d, lane);
        {
            const int t_rel = chunk * CK + g;
            __nv_bfloat16* o = y + ((int64_t) t_rel * HV + head) * S + vstart + col;
            if (live0) *reinterpret_cast<__nv_bfloat162*>(o) = __floats2bfloat162_rn(hist_acc[0] * scale, hist_acc[1] * scale);
            if (live1)
                *reinterpret_cast<__nv_bfloat162*>(o + (int64_t) 8 * HV * S) = __floats2bfloat162_rn(hist_acc[2] * scale, hist_acc[3] * scale);
        }
        // S = decay S + K^T diag(suffix) Delta; the state stays FP32, Delta goes to BF16 for this product only
#ifdef BASALT_VOLTA
        bool emulate_s = !f16_packet;
        if (f16_packet) {
            const float x0 = d[0] * p.suffix[g], x1 = d[1] * p.suffix[g], x2 = d[2] * p.suffix[g + 8], x3 = d[3] * p.suffix[g + 8];
            unsigned m0 = max(abs_bits(x0), abs_bits(x2)), m1 = max(abs_bits(x1), abs_bits(x3));
            col_max(m0, m1);
            const int e0 = col_shift(m0), e1 = col_shift(m1);
            const float sc0 = pow2f(e0), sc1 = pow2f(e1), inv0 = pow2f(-e0), inv1 = pow2f(-e1);
            bool bad = false;
            const unsigned hb0 = movmatrix_t(pack_f16s(x0, x1, sc0, sc1, inv0, inv1, bad));
            const unsigned hb1 = movmatrix_t(pack_f16s(x2, x3, sc0, sc1, inv0, inv1, bad));
            emulate_s = __any_sync(0xffffffffu, bad);
            if (!emulate_s) {
                const float u0 = pow2f(-14 - e0), u1 = pow2f(-14 - e1), decay = p.prefix[CK - 1];
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    float u[4];
                    hmma_kt(u, reinterpret_cast<const __half*>(sg.qk.k), m * 16 + g + 8 * (t >> 1), hb0, hb1, lane);
                    st[m][0] = fmaf(u[0], u0, st[m][0] * decay); st[m][1] = fmaf(u[1], u1, st[m][1] * decay);
                    st[m][2] = fmaf(u[2], u0, st[m][2] * decay); st[m][3] = fmaf(u[3], u1, st[m][3] * decay);
                }
            }
        }
        if (emulate_s) {
#endif
        const unsigned db0 = movmatrix_t(pack_bf16x2(d[0] * p.suffix[g], d[1] * p.suffix[g]));
        const unsigned db1 = movmatrix_t(pack_bf16x2(d[2] * p.suffix[g + 8], d[3] * p.suffix[g + 8]));
        const float decay = p.prefix[CK - 1];
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            st[m][0] *= decay; st[m][1] *= decay; st[m][2] *= decay; st[m][3] *= decay;
            unsigned af[4];
            load_bf16_at(sg.qk.k, m * 16, lane, af);
#ifdef BASALT_VOLTA
            if (f16_packet) f16q_to_bf16(af);
#endif
            mma_bf16(st[m], af[0], af[1], af[2], af[3], db0, db1);
        }
#ifdef BASALT_VOLTA
        }
#endif
        __syncwarp();
        if (lane == 0) mbar_arrive(&sm.empty[slot]);
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const int key = m * 16 + g, v = head * S + vstart + col;
        *reinterpret_cast<float2*>(state + key * rs + v) = make_float2(st[m][0], st[m][1]);
        *reinterpret_cast<float2*>(state + (key + 8) * rs + v) = make_float2(st[m][2], st[m][3]);
    }
}

template <class In, int HK, int HV, int DV>
__global__ void __launch_bounds__((DV / 8 + 1) * 32) gdn_chunk_kernel(float* __restrict__ state, const float* __restrict__ hist,
                                                                     const In* __restrict__ qkv,
                                                                     const float* __restrict__ conv_w,
                                                                     const QkChunk* __restrict__ qk,
                                                                     const Control* __restrict__ ctl,
                                                                     __nv_bfloat16* __restrict__ y, int t0, int slice_T) {
    constexpr int NC = DV / 8;   // consumer warps
    extern __shared__ __align__(16) unsigned char backing[];
    auto& sm = *reinterpret_cast<ChunkShared<In, DV>*>(backing);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head = blockIdx.x / (S / DV), vstart = (blockIdx.x % (S / DV)) * DV;
    const int chunks = (slice_T + CK - 1) / CK;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int i = 0; i < ST; ++i) {
            mbar_init(&sm.full[i], 32);   // the producer's cp.async arrivals
            mbar_init(&sm.empty[i], NC);
        }
        ::volta::fence_async();
    }
    __syncthreads();
#ifdef BASALT_VOLTA
    if (warp == NC) produce_volta<In, HK, HV, DV>(sm, qkv, qk, ctl, head, vstart, chunks, t0, slice_T, lane);
#else
    if (warp == NC) produce<In, HK, HV, DV>(sm, qkv, qk, ctl, head, vstart, chunks, t0, slice_T, lane);
#endif
    else consume<In, HK, HV, DV>(sm, state, hist, qkv, conv_w, y, head, vstart, chunks, t0, slice_T, warp, lane);
}

__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }

// The output norm rmsnorm(o) * gamma * act(z) over each head's 128 columns, a block per token over all its heads, for
// the out projection.  A warp takes a head at a time, lane l holding columns l, l + 32, l + 64 and l + 96; the sum of
// squares adds the four 32-column warp sums in order.  E4M3: rounded straight to E4M3, scale amax / 448 per token, codes
// v * (448 / amax) rounded to nearest even and saturated (prefill::fp8::quantize's rows, bitwise).  Bf16: rounded to
// BF16 (yn16) with the token's largest |value| as stored (rowmax, for prefill::fp4_dense::quantize_amax).  Half: into
// the FP16 copy (y16) and the FP32 rows (yn), either may be null.  I8: the token's row of an i8_gemm plane
// (prefill/i8_rows.cuh), the codes at codes + t * HV * S and the scale at scales[t].
enum class NormOut { E4M3, I8, Bf16, Half };
constexpr int kNormWarps = 16;
template <class In, NormOut Out, int HV>
__global__ void __launch_bounds__(kNormWarps * 32) gdn_out_norm_token_kernel(const In* __restrict__ z,
                                                                            const float* __restrict__ gamma, float eps,
                                                                            const __nv_bfloat16* __restrict__ y,
                                                                            uint8_t* __restrict__ codes,
                                                                            float* __restrict__ scales,
                                                                            __nv_bfloat16* __restrict__ yn16,
                                                                            float* __restrict__ rowmax, uint16_t* __restrict__ y16,
                                                                            float* __restrict__ yn, GdnGate act,
                                                                            float* __restrict__ amax_out = nullptr,
                                                                            const float* __restrict__ amax_in = nullptr) {
    constexpr bool Keep = Out == NormOut::E4M3 || Out == NormOut::I8;   // the values kept for a rounding by the token amax
    __shared__ float red[kNormWarps];
    constexpr int kNormHeads = (HV + kNormWarps - 1) / kNormWarps;
    const int64_t t = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float v[kNormHeads][4];
    float m = 0.0f;
#pragma unroll
    for (int i = 0; i < kNormHeads; ++i) {
        const int head = warp + i * kNormWarps;
        if (head >= HV) break;
        const size_t base = (size_t) t * HV * S + (size_t) head * S;
        float oc[4], w[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            oc[k] = __bfloat162float(y[base + lane + 32 * k]);
            float sp = oc[k] * oc[k];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sp += __shfl_xor_sync(0xffffffffu, sp, o);
            w[k] = sp;
        }
        const float ss = w[0] + w[1] + w[2] + w[3];
        const float inv = rsqrtf(ss / (float) S + eps);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int col = lane + 32 * k;
            const float zv = ld1(z + base + col);
            const float val = oc[k] * inv * gamma[col] * (act == GdnGate::Silu ? zv * sigm(zv) : sigm(zv));
            if constexpr (Out == NormOut::Half) {
                if (y16) {
                    float f = val;
                    if constexpr (std::is_same_v<In, __nv_bfloat16>) {
                        // The native projection consumes the BF16 norm row converted to finite FP16.
                        // Keep the intermediate rounding and the old conversion's NaN handling.
                        f = __bfloat162float(__float2bfloat16_rn(val));
                        if (!isnan(f)) f = fminf(fmaxf(f, -65504.0f), 65504.0f);
                    }
                    y16[base + col] = __half_as_ushort(__float2half_rn(f));
                }
                if (yn) yn[base + col] = val;
            } else if constexpr (Keep) {
                v[i][k] = Out == NormOut::I8 ? prefill::i8::round_f16(val) : val;   // I8: the FP16 rows' rounding
                m = fmaxf(m, fabsf(v[i][k]));
            } else {
                const __nv_bfloat16 bv = __float2bfloat16_rn(val);
                yn16[base + col] = bv;
                m = fmaxf(m, fabsf(__bfloat162float(bv)));
            }
        }
    }
    if constexpr (Out != NormOut::Half) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) red[warp] = m;
        __syncthreads();
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < kNormWarps; ++i) amax = fmaxf(amax, red[i]);
        if (amax_out != nullptr) {   // the TP pass: this rank's amax only
            if (threadIdx.x == 0) amax_out[t] = amax;
            return;
        }
        if (amax_in != nullptr) amax = fmaxf(amax_in[t], amax_in[gridDim.x + t]);   // both ranks' heads: the full row's
        if constexpr (Out == NormOut::I8) {
            if (threadIdx.x == 0) scales[t] = prefill::i8::row_scale(amax);
            const float q = prefill::i8::row_inv(amax);
#pragma unroll
            for (int i = 0; i < kNormHeads; ++i) {
                const int head = warp + i * kNormWarps;
                if (head >= HV) break;
                int8_t* row = reinterpret_cast<int8_t*>(codes) + (size_t) t * HV * S + (size_t) head * S;
#pragma unroll
                for (int k = 0; k < 4; ++k) row[lane + 32 * k] = prefill::i8::code(v[i][k], q);
            }
        } else if constexpr (Out == NormOut::E4M3) {
            if (threadIdx.x == 0) scales[t] = amax / 448.0f;
            const float q = amax > 0.0f ? 448.0f / amax : 0.0f;
#pragma unroll
            for (int i = 0; i < kNormHeads; ++i) {
                const int head = warp + i * kNormWarps;
                if (head >= HV) break;
                uint8_t* row = codes + (size_t) t * HV * S + (size_t) head * S;
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    row[lane + 32 * k] = (uint8_t) __nv_cvt_float_to_fp8(v[i][k] * q, __NV_SATFINITE, __NV_E4M3);
            }
        } else {
            if (threadIdx.x == 0 && rowmax) rowmax[t] = amax;
        }
    }
}

// ---------------------------------------------------------------- gates and conv
template <int HV>
__global__ void gdn_gates_kernel(const float* __restrict__ ab, const float* __restrict__ dt,
                                 const float* __restrict__ ssm_a, float* __restrict__ gate, float* __restrict__ beta,
                                 int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * HV) return;
    const int64_t t = i / HV, h = i % HV;
    const float v = ab[t * 2 * HV + h] + dt[h];
    gate[i] = (v > 20.0f ? v : log1pf(__expf(v))) * ssm_a[h];
    beta[i] = 1.0f / (1.0f + __expf(-ab[t * 2 * HV + HV + h]));
}
// the history after the chunk: its last three inputs (the older history where the chunk is shorter than 3)
template <class In, int HK, int HV>
__global__ void gdn_conv_hist_kernel(float* __restrict__ hist, const In* __restrict__ qkv, int64_t T) {
    constexpr int C = conv_channels<HK, HV>();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v[3];
    for (int k = 0; k < 3; ++k) {
        const int64_t t = T - 3 + k;
        v[k] = t >= 0 ? ld1(qkv + t * C + c) : hist[c * 3 + (int) (t + 3)];
    }
    hist[c * 3] = v[0]; hist[c * 3 + 1] = v[1]; hist[c * 3 + 2] = v[2];
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

// The recurrence's stripe width: the fewest estimated nanoseconds over the chunks.  Per width the blocks an SM holds
// (shared memory) and the time per 16-token chunk with one block on an SM and with two (they compete), measured on
// the 5090; blocks past what the SMs hold run in further waves.  The model is ninfer's (recurrence/rtx5090/plan.cpp).
struct StripeCost {
    int width, resident;
    double one_ns, full_ns;
};
constexpr StripeCost kStripes[] = {{8, 2, 463, 621}, {16, 2, 486, 812}, {32, 2, 530, 912}, {64, 1, 884, 884}};
#if BASALT_VOLTA   // basalt-volta: see gdn_work_bytes and pick_stripe
constexpr bool kSliceL2 = false, kStripeRow = false;
#else
constexpr bool kSliceL2 = true, kStripeRow = true;
#endif
int pick_stripe(int v_heads, int sms, bool bf16) {
    // For 32 BF16 value heads, prefer one 64-column block per SM to a partial second
    // row of 32-column blocks. The paired blocks set the finish time of the whole wave,
    // which the linear interpolation below underestimates.
    // basalt-volta: not on Volta: 64 blocks leave 16 of the V100's 80 SMs idle, and the cost model's pick is 1.5%
    // faster over a 17k prefill
    if (kStripeRow && bf16 && v_heads == 32 && v_heads * (S / 64) <= sms && sms < v_heads * (S / 32)) return 64;
    int best = 64;
    double lowest = 1e300;
    for (const StripeCost& c : kStripes) {
        const int64_t blocks = (int64_t) v_heads * (S / c.width), capacity = (int64_t) sms * c.resident;
        const int64_t waves = blocks / capacity, rest = blocks % capacity;
        double ns = (double) waves * c.full_ns;
        if (rest) {
            ns += c.one_ns;
            if (rest > sms) ns += (double) (rest - sms) / sms * (c.full_ns - c.one_ns);
        }
        if (ns < lowest) { lowest = ns; best = c.width; }
    }
    return best;
}

// the shared-memory opt-in is per device (a layer split runs this on several, from different threads)
template <class In, int HK, int HV, int DV> void launch_chunk(float* state, const float* hist, const In* qkv, const float* conv_w,
                                                              const QkChunk* qk, const Control* ctl, __nv_bfloat16* y, int t0,
                                                              int slice_T, int dev, cudaStream_t s) {
    static std::atomic<bool> attr[64];
    if (!attr[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(gdn_chunk_kernel<In, HK, HV, DV>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int) sizeof(ChunkShared<In, DV>)) != cudaSuccess) {
            basalt::log::error("basalt", "gdn_recurrence: shared-memory opt-in failed");
            std::abort();
        }
        attr[dev].store(true, std::memory_order_release);
    }
    gdn_chunk_kernel<In, HK, HV, DV><<<HV * (S / DV), (DV / 8 + 1) * 32, sizeof(ChunkShared<In, DV>), s>>>(
        state, hist, qkv, conv_w, qk, ctl, y, t0, slice_T);
}

}  // namespace

bool gdn_prompt_supported(int state, int k_heads, int v_heads, int conv_taps) {
    return state == S && ((k_heads == 16 && (v_heads == 48 || v_heads == 32)) || (k_heads == 8 && v_heads == 16)) && conv_taps == 4;
}

template <int HV> void gates_impl(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T, void* stream) {
    if (T > 0) gdn_gates_kernel<HV><<<(unsigned) ((T * HV + 255) / 256), 256, 0, (cudaStream_t) stream>>>(ab, dt, ssm_a, gate, beta, T);
    check("gdn_gates");
}
void gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T, void* stream, int v_heads) {
    if (v_heads == 16) gates_impl<16>(ab, dt, ssm_a, gate, beta, T, stream);
    else if (v_heads == 32) gates_impl<32>(ab, dt, ssm_a, gate, beta, T, stream);
    else gates_impl<48>(ab, dt, ssm_a, gate, beta, T, stream);
}

constexpr int64_t kMaxSliceChunks = 128;

// basalt-volta: Volta's 6 MB L2 holds under the 8-chunk floor of the L2 slicing below, so the slices come out at
// 128 tokens: 136 launches of each GDN kernel per layer at 17k, each one reloading the recurrent state over short
// waves (prefill -4.8% against the unsliced recurrence). The Volta build runs the whole chunk as one slice, as
// before the slicing, and sizes the work for it.

uint64_t gdn_work_bytes(int64_t T, int v_heads) {
    int64_t chunks = (T + CK - 1) / CK;
    if (kSliceL2 && chunks > kMaxSliceChunks) chunks = kMaxSliceChunks;
    const uint64_t kh = (v_heads == 16) ? 8u : 16u;
    return (uint64_t) chunks * (kh * sizeof(QkChunk) + (uint64_t) v_heads * sizeof(Control));
}

thread_local const GdnRowAmaxHook* g_amax_hook = nullptr;
void gdn_row_amax_hook(const GdnRowAmaxHook* h) { g_amax_hook = h; }

namespace {
template <class In, int HK, int HV>
void recurrence_impl(float* state, float* history, const In* qkv, const float* conv_w, const float* gate,
                     const float* beta, const In* z, const float* gamma, float eps, void* work, __nv_bfloat16* y, uint16_t* y16,
                     int64_t T, void* stream, GdnGate act, float* yn, uint8_t* y8, float* y8_scale,
                     uint16_t* yn16 = nullptr, float* rowmax = nullptr, int8_t* yq = nullptr, float* yq_scale = nullptr) {
    if (T > 0) {
        constexpr int C = conv_channels<HK, HV>();
        constexpr unsigned NT = kNormWarps * 32;
        const cudaStream_t s = (cudaStream_t) stream;
        static std::atomic<int> sms[64];
        static std::atomic<int> l2_bytes[64];
        int dev = 0;
        cudaGetDevice(&dev);
        if (dev < 0 || dev >= 64) { basalt::log::error("basalt", "gdn_recurrence: device %d out of range", dev); std::abort(); }
        int n = sms[dev].load(std::memory_order_relaxed);
        int l2 = l2_bytes[dev].load(std::memory_order_relaxed);
        if (!n) {
            cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
            cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev);
            sms[dev].store(n, std::memory_order_relaxed);
            l2_bytes[dev].store(l2, std::memory_order_relaxed);
        }
        // Slice T into L2-sized super-chunks (multiple of CK) so qk, ctl, and y stay resident in L2 between
        // prepare -> chunk -> out_norm instead of round-tripping through DRAM.  Snap down to a full wave of
        // gdn_prepare_kernel (4 blocks/SM) when within range so no partial tail wave stalls prepare.
        const int64_t bytes_per_chunk =
            (int64_t) HK * sizeof(QkChunk) + (int64_t) HV * sizeof(Control) + (int64_t) CK * HV * S * sizeof(__nv_bfloat16);
        int64_t slice_chunks = l2 > 0 ? ((int64_t) l2 * 3 / 10) / bytes_per_chunk : 24;
        const int64_t prep_wave = (int64_t) 4 * n / HK;
        if (prep_wave > 0 && slice_chunks >= prep_wave)
            slice_chunks = (slice_chunks / prep_wave) * prep_wave;
        if (slice_chunks < 8) slice_chunks = 8;
        if (slice_chunks > kMaxSliceChunks) slice_chunks = kMaxSliceChunks;
        const int64_t slice_step = kSliceL2 ? slice_chunks * CK : T;   // basalt-volta: one slice (gdn_work_bytes)
        const int stripe = pick_stripe(HV, n, sizeof(In) == 2);
        const bool tp_norm = yq && g_amax_hook != nullptr;
        // On the BF16 entry point without a TP hook, callers consume only the closing norm output (y8/yq/yn16/yh), not
        // raw y; reusing y[0..slice_T) across slices keeps the intermediate y tile in L2 and avoids DRAM writebacks.
        const bool reuse_y = std::is_same_v<In, __nv_bfloat16> && !tp_norm && (yq || y8 || yn16 || y16);
        for (int64_t t0 = 0; t0 < T;) {
            int64_t slice_T_64 = T - t0 < slice_step ? T - t0 : slice_step;
            const int64_t rem = T - (t0 + slice_T_64);
            if (rem > 0 && rem <= slice_step / 4 && (slice_T_64 + rem + CK - 1) / CK <= kMaxSliceChunks)
                slice_T_64 += rem;
            const int slice_T = (int) slice_T_64;
            const int chunks = (slice_T + CK - 1) / CK;
            const int64_t tok_off = t0 * HV * S;
            __nv_bfloat16* y_slice = reuse_y ? y : y + tok_off;
            QkChunk* qk = static_cast<QkChunk*>(work);
            Control* ctl = reinterpret_cast<Control*>(qk + (int64_t) HK * chunks);
            gdn_prepare_kernel<In, HK, HV><<<(unsigned) (HK * chunks), NTH, 0, s>>>(
                history, qkv, conv_w, gate, beta, eps, (int) t0, slice_T, qk, ctl);
            switch (stripe) {
            case 8: launch_chunk<In, HK, HV, 8>(state, history, qkv, conv_w, qk, ctl, y_slice, (int) t0, slice_T, dev, s); break;
            case 16: launch_chunk<In, HK, HV, 16>(state, history, qkv, conv_w, qk, ctl, y_slice, (int) t0, slice_T, dev, s); break;
            case 32: launch_chunk<In, HK, HV, 32>(state, history, qkv, conv_w, qk, ctl, y_slice, (int) t0, slice_T, dev, s); break;
            default: launch_chunk<In, HK, HV, 64>(state, history, qkv, conv_w, qk, ctl, y_slice, (int) t0, slice_T, dev, s); break;
            }
            if (!tp_norm) {
                if (yq)
                    gdn_out_norm_token_kernel<In, NormOut::I8, HV><<<(unsigned) slice_T, NT, 0, s>>>(
                        z + tok_off, gamma, eps, y_slice, reinterpret_cast<uint8_t*>(yq + tok_off), yq_scale + t0,
                        nullptr, nullptr, nullptr, nullptr, act);
                else if (y8)
                    gdn_out_norm_token_kernel<In, NormOut::E4M3, HV><<<(unsigned) slice_T, NT, 0, s>>>(
                        z + tok_off, gamma, eps, y_slice, y8 + tok_off, y8_scale + t0, nullptr, nullptr, nullptr,
                        nullptr, act);
                else if (yn16)
                    gdn_out_norm_token_kernel<In, NormOut::Bf16, HV><<<(unsigned) slice_T, NT, 0, s>>>(
                        z + tok_off, gamma, eps, y_slice, nullptr, nullptr,
                        reinterpret_cast<__nv_bfloat16*>(yn16 + tok_off), rowmax ? rowmax + t0 : nullptr, nullptr,
                        nullptr, act);
                else if (y16 || yn)
                    gdn_out_norm_token_kernel<In, NormOut::Half, HV><<<(unsigned) slice_T, NT, 0, s>>>(
                        z + tok_off, gamma, eps, y_slice, nullptr, nullptr, nullptr, nullptr,
                        y16 ? y16 + tok_off : nullptr, yn ? yn + tok_off : nullptr, act);
            }
            t0 += slice_T;
        }
        // the history after the chunk, once all slices have read the one before it
        gdn_conv_hist_kernel<In, HK, HV><<<C / 128, 128, 0, s>>>(history, qkv, T);
        if (tp_norm) {
            const GdnRowAmaxHook& h = *g_amax_hook;
            cudaMemsetAsync(h.buf, 0, (size_t) 2 * T * sizeof(float), s);
            gdn_out_norm_token_kernel<In, NormOut::I8, HV><<<(unsigned) T, NT, 0, s>>>(
                z, gamma, eps, y, reinterpret_cast<uint8_t*>(yq), yq_scale, nullptr, nullptr, nullptr, nullptr, act,
                h.buf + (size_t) h.rank * T, nullptr);
            h.exchange(h.user, h.buf, 2 * T, s);
            gdn_out_norm_token_kernel<In, NormOut::I8, HV><<<(unsigned) T, NT, 0, s>>>(
                z, gamma, eps, y, reinterpret_cast<uint8_t*>(yq), yq_scale, nullptr, nullptr, nullptr, nullptr, act,
                nullptr, h.buf);
        }
    }
    check("gdn_recurrence");
}

}  // namespace

void gdn_recurrence(float* state, float* history, const float* qkv, const float* conv_w, const float* gate,
                    const float* beta, const float* z, const float* gamma, float eps, void* work, void* y, uint16_t* y16,
                    int64_t T, void* stream, GdnGate act, float* yn, uint8_t* y8, float* y8_scale, int v_heads, int8_t* yq,
                    float* yq_scale) {
    if (v_heads == 16)
        recurrence_impl<float, 8, 16>(state, history, qkv, conv_w, gate, beta, z, gamma, eps, work, static_cast<__nv_bfloat16*>(y), y16, T, stream, act, yn, y8,
                                      y8_scale, nullptr, nullptr, yq, yq_scale);
    else if (v_heads == 32)
        recurrence_impl<float, 16, 32>(state, history, qkv, conv_w, gate, beta, z, gamma, eps, work, static_cast<__nv_bfloat16*>(y), y16, T, stream, act, yn, y8,
                                       y8_scale, nullptr, nullptr, yq, yq_scale);
    else
        recurrence_impl<float, 16, 48>(state, history, qkv, conv_w, gate, beta, z, gamma, eps, work, static_cast<__nv_bfloat16*>(y), y16, T, stream, act, yn, y8,
                                       y8_scale, nullptr, nullptr, yq, yq_scale);
}
void gdn_recurrence_bf16(float* state, float* history, const uint16_t* qkv, const float* conv_w, const float* gate,
                         const float* beta, const uint16_t* z, const float* gamma, float eps, void* work, void* y, int64_t T,
                         void* stream, GdnGate act, uint8_t* y8, float* y8_scale, uint16_t* yn16, float* rowmax, int v_heads,
                         int8_t* yq, float* yq_scale, uint16_t* yh) {
    const auto* qb = reinterpret_cast<const __nv_bfloat16*>(qkv);
    const auto* zb = reinterpret_cast<const __nv_bfloat16*>(z);
    if (v_heads == 16)
        recurrence_impl<__nv_bfloat16, 8, 16>(state, history, qb, conv_w, gate, beta, zb, gamma, eps, work, static_cast<__nv_bfloat16*>(y), yh, T, stream, act,
                                              nullptr, y8, y8_scale, yn16, rowmax, yq, yq_scale);
    else if (v_heads == 32)
        recurrence_impl<__nv_bfloat16, 16, 32>(state, history, qb, conv_w, gate, beta, zb, gamma, eps, work, static_cast<__nv_bfloat16*>(y), yh, T, stream, act,
                                               nullptr, y8, y8_scale, yn16, rowmax, yq, yq_scale);
    else
        recurrence_impl<__nv_bfloat16, 16, 48>(state, history, qb, conv_w, gate, beta, zb, gamma, eps, work, static_cast<__nv_bfloat16*>(y), yh, T, stream, act,
                                               nullptr, y8, y8_scale, yn16, rowmax, yq, yq_scale);
}

void gdn_prompt_warm() {
    cudaFuncAttributes a;
    (void) cudaFuncGetAttributes(&a, gdn_gates_kernel<32>);
    (void) cudaGetLastError();
}
}  // namespace basalt::kernels
