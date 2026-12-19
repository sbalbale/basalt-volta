// src/models/qwen4exp/kernels/qsa_select_volta.cuh - basalt-volta: the prompt path's FP32 block scorer as a
// register-tiled SIMT kernel (sm_70 runs neither the TF32 nor the BF16 MMA scorer, so a prompt call took
// block_scores_kernel: one warp per (query, block), every query re-reading every key row from L2).
//
// BIT-EXACT with block_scores_kernel: per head, a lane l of that kernel forms
//   d_l = fma(k.w, q.w, fma(k.z, q.z, fma(k.x, q.x, k.y * q.y)))   over dims 4l .. 4l + 3
// (nvcc's contraction of its k.x*q.x + k.y*q.y + k.z*q.z + k.w*q.w at -O3 for sm_70: FMUL y, FFMA x, z, w; read
// from the engine object's SASS)
// and the xor butterfly (16, 8, 4, 2, 1) sums the 32 d_l in one fixed binary tree: ((d0 + d16) + (d8 + d24)) + ...
// Its leaves in order are the lanes in 5-bit bit-reversed order, so a thread here walks the 32 four-dim chunks in
// that order and folds them with a stack of five partial sums: the same additions on the same operands.  The head
// sum is ((0 + relu h0) + relu h1) + ... as there.  Identical scores, so identical top-k ids.
// A CTA is SV_QT queries x SV_BT blocks: the key tile stays in shared memory for the four heads, each head's query
// rows are staged in turn; warp w holds queries 4w .. 4w + 3 (broadcast reads), lane l blocks l + 32j (a padded
// row stride: conflict-free 16-byte reads).  Blocks < n_bid only; the tail block (n_bid, the `dead` key) is
// sv_tail_kernel's, block_scores_kernel's own code for that block.
#pragma once

#include "qsa_select_common.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {
namespace {

constexpr int SV_QT = 32, SV_BT = 128, SV_THREADS = 256, SV_KS = IDX_DIM + 4;
constexpr int SV_SMEM = (SV_BT * SV_KS + SV_QT * IDX_DIM) * (int) sizeof(float);
static_assert(IDX_DIM == 128 && SV_THREADS / 32 * 4 == SV_QT && SV_BT == 4 * 32, "sv tile geometry");

__device__ __forceinline__ float sv_chunk(const float4 k, const float4 q) {
    return __fmaf_rn(k.w, q.w, __fmaf_rn(k.z, q.z, __fmaf_rn(k.x, q.x, __fmul_rn(k.y, q.y))));
}

__global__ void __launch_bounds__(SV_THREADS, 1) sv_scores_kernel(const float* __restrict__ pooled, int64_t ps,
                                                                  const float* __restrict__ q_idx,
                                                                  const int32_t* __restrict__ steps, int64_t nq,
                                                                  int64_t max_blocks, float* __restrict__ out) {
    extern __shared__ __align__(16) float sv_smem[];
    float* sK = sv_smem;                    // [SV_BT][SV_KS]
    float* sQ = sv_smem + SV_BT * SV_KS;    // [SV_QT][IDX_DIM], one head
    __shared__ int s_nbid[SV_QT];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int64_t q0 = (int64_t) blockIdx.y * SV_QT, b0 = (int64_t) blockIdx.x * SV_BT;
    if (t < SV_QT) s_nbid[t] = q0 + t < nq ? steps[(q0 + t) * kStepCount + kStepNBid] : 0;
    __syncthreads();
    int hi = 0;
#pragma unroll 8
    for (int i = 0; i < SV_QT; ++i) hi = max(hi, s_nbid[i]);
    if (b0 >= hi) return;                   // every block of the tile is a tail or past it (the whole CTA leaves)
    for (int i = t; i < SV_BT * (IDX_DIM / 4); i += SV_THREADS) {
        const int r = i / (IDX_DIM / 4), c = i % (IDX_DIM / 4);
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (b0 + r < hi) v = __ldg(reinterpret_cast<const float4*>(pooled + (b0 + r) * ps) + c);
        *reinterpret_cast<float4*>(sK + r * SV_KS + c * 4) = v;
    }
    float score[4][4];
#pragma unroll
    for (int a = 0; a < 4; ++a)
#pragma unroll
        for (int j = 0; j < 4; ++j) score[a][j] = 0.0f;
    for (int h = 0; h < IDX_HEADS; ++h) {
        __syncthreads();                    // the previous head's sQ reads are done (and, at h = 0, sK is written)
        for (int i = t; i < SV_QT * (IDX_DIM / 4); i += SV_THREADS) {
            const int r = i / (IDX_DIM / 4), c = i % (IDX_DIM / 4);
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (q0 + r < nq) v = __ldg(reinterpret_cast<const float4*>(q_idx + (q0 + r) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM) + c);
            *reinterpret_cast<float4*>(sQ + r * IDX_DIM + c * 4) = v;
        }
        __syncthreads();
        float st[5][4][4];                  // the tree's pending left subtrees, by level
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const int c = ((i & 1) << 4) | ((i & 2) << 2) | (i & 4) | ((i & 8) >> 2) | ((i & 16) >> 4);   // bitrev5
            float4 kv[4], qv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) kv[j] = *reinterpret_cast<const float4*>(sK + (lane + 32 * j) * SV_KS + 4 * c);
#pragma unroll
            for (int a = 0; a < 4; ++a) qv[a] = *reinterpret_cast<const float4*>(sQ + (warp * 4 + a) * IDX_DIM + 4 * c);
#pragma unroll
            for (int a = 0; a < 4; ++a)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float v = sv_chunk(kv[j], qv[a]);
                    int lvl = 0;
#pragma unroll
                    for (; lvl < 5; ++lvl) {
                        if (!((i >> lvl) & 1)) break;
                        v = st[lvl][a][j] + v;
                    }
                    if (lvl < 5) st[lvl][a][j] = v;
                    else score[a][j] += v > 0.0f ? v : 0.0f;   // i = 31: the whole tree
                }
        }
    }
#pragma unroll
    for (int a = 0; a < 4; ++a) {
        const int r = warp * 4 + a;
        const int64_t qi = q0 + r;
        if (qi >= nq) continue;
        const int nb = s_nbid[r];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int64_t b = b0 + lane + 32 * j;
            if (b < nb && b < max_blocks) out[qi * max_blocks + b] = score[a][j];
        }
    }
}

// block_scores_kernel's code for block n_bid only (the `dead` key, the partial block's bonus): one warp a query
__global__ void __launch_bounds__(32) sv_tail_kernel(const float* __restrict__ dead, const float* __restrict__ q_idx,
                                                     const int32_t* __restrict__ steps, int64_t max_blocks,
                                                     float* __restrict__ out) {
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], b = st[kStepNBid];
    if (b >= max_blocks) return;
    const int lane = threadIdx.x & 31;
    const float4 k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
    const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
        float d = sv_chunk(k4, q4);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        score += d > 0.0f ? d : 0.0f;
    }
    if (lane == 0) {
        if (n_kv % R != 0) score += 1e9f;
        out[qi * max_blocks + b] = score;
    }
}

// The launch: false when the geometry is not the kernel's (the caller keeps block_scores_kernel).
inline bool sv_scores_launch(const float* pooled, int64_t pooled_stride, const float* dead, const float* q_idx,
                             const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t reach, float* scores,
                             cudaStream_t stream) {
    if (nq <= 0) return true;
    if (pooled_stride < IDX_DIM || (pooled_stride & 3) != 0 || nq > 65535LL * SV_QT ||
        (reinterpret_cast<uintptr_t>(pooled) & 15u) != 0 || (reinterpret_cast<uintptr_t>(q_idx) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(dead) & 15u) != 0)
        return false;
    static int opted[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (!opted[dev]) {
        if (cudaFuncSetAttribute(sv_scores_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SV_SMEM) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        opted[dev] = 1;
    }
    const dim3 grid((unsigned) ((reach + SV_BT - 1) / SV_BT), (unsigned) ((nq + SV_QT - 1) / SV_QT));
    sv_scores_kernel<<<grid, SV_THREADS, SV_SMEM, stream>>>(pooled, pooled_stride, q_idx, steps, nq, max_blocks, scores);
    sv_tail_kernel<<<(unsigned) nq, 32, 0, stream>>>(dead, q_idx, steps, max_blocks, scores);
    return true;
}

}  // namespace
}  // namespace basalt::kernels
