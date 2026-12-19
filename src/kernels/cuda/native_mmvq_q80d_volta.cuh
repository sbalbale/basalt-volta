// src/kernels/cuda/native_mmvq_q80d_volta.cuh - basalt-volta: Q8_0 decode projections of a verify window on sm_70, one to
// three matrices of one q8_1 input in one launch (the GDN qkv + z pair), 1..16 columns, n_in a multiple of 256 up to
// 4096. Every output has the bits of native_mmvq(8, ...) on its own matrix (the exact layout: native_small_q80_kernel /
// native_mmvq_multi_kernel at NW = 4, native_q80_mma_wide_kernel past 8 columns, all bitwise a one-column call).
//
// That layout has, for a row and a column, thread tid = 32 y + L (y = 0..3) add in ascending kbx the terms
// d_w * d_x * float(sumi) of the blocks kbx = tid / 4 (mod 32) at the 8 values 8 (tid % 4).., then warp 0 adds warps
// 1, 2, 3 in order, then warp_sum's butterfly (a thread with no block adds nothing: its 0 folds in exactly). Here one
// warp owns a row for all columns: lane L runs the four chains tid = L, 32 + L, 64 + L, 96 + L with the same expression
// in the same order, folds them y = 0..3 and replays the butterfly (volta_q80_mmvq_kernel's scheme). A row is staged
// through the warp's shared memory with coalesced 16-byte loads, the next row's loads in registers over the current
// row's dots; persistent warps take rows of all the matrices in turn. The window's activations sit in shared memory
// once a block (codes and fp32 scales as planes); past 8 columns the staged row serves a second tile of columns.
#pragma once

#include "native_mmvq_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace basalt::kernels {
namespace {

struct Q80dMats {
    const Q80Block* w[3];
    float* y[3];
    int n_out[3];
    int end[3];   // cumulative rows; end[2] the total
};

// |sumi| <= 8 * 128 * 128 < 2^22: the int32 as fp32 exactly (float(sumi)), without the quarter-rate I2F
__device__ __forceinline__ float q80d_i2f(int c) { return __int_as_float(c + 0x4B400000) - 12582912.0f; }

// one tile of NC columns (c0..c0 + NC) of the staged row
template<int NC>
__device__ __forceinline__ void q80d_cols(const unsigned* __restrict__ wsw, const Q80Block* __restrict__ wsb,
                                          const int* __restrict__ xq, const float* __restrict__ xd, int nb, int c0,
                                          int q, int kb0, int lane, float* __restrict__ yb, int no, int lr) {
    float tmp[NC][4];
#pragma unroll
    for (int j = 0; j < NC; ++j)
#pragma unroll
        for (int t = 0; t < 4; ++t) tmp[j][t] = 0.0f;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        for (int kbx = kb0 + 8 * t; kbx < nb; kbx += 32) {
            // the block's code words 2q, 2q + 1 at byte 34 kbx + 2 + 8 q (2-byte aligned): three aligned words
            const int o = 34 * kbx + 2 + 8 * q;
            const int wi = o >> 2, sh = (o & 3) * 8;
            const unsigned a0 = wsw[wi], a1 = wsw[wi + 1], a2 = wsw[wi + 2];
            const int v0 = (int) __funnelshift_r(a0, a1, sh), v1 = (int) __funnelshift_r(a1, a2, sh);
            const float d0 = __half2float(wsb[kbx].d);
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const int2 u = *reinterpret_cast<const int2*>(xq + ((c0 + j) * nb + kbx) * 8 + 2 * q);
                const float d1 = xd[(c0 + j) * nb + kbx];
                int sumi = 0;
                sumi = DP4A(v0, u.x, sumi);
                sumi = DP4A(v1, u.y, sumi);
                tmp[j][t] += d0 * d1 * q80d_i2f(sumi);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        float s = tmp[j][0];
#pragma unroll
        for (int t = 1; t < 4; ++t) s += tmp[j][t];
        s = warp_sum(s);
        if (lane == 0) yb[std::size_t(c0 + j) * no + lr] = s;
    }
}

// NCA columns, then NCB more (0: none)
template<int NCA, int NCB, int NU, int NWARP>
__launch_bounds__(NWARP * WARP, 1)
__global__ void q80d_kernel(Q80dMats m, const Q81Block* __restrict__ x, int n_in) {
    constexpr int NCOLS = NCA + NCB;
    extern __shared__ __align__(16) unsigned char q80d_sm[];
    const int nb = n_in / 32;
    const int row_words = nb * 34 / 16;   // nb % 8 == 0: a row is a whole number of 16-byte words
    const int n_total = m.end[2];
    int* xq = reinterpret_cast<int*>(q80d_sm);
    float* xd = reinterpret_cast<float*>(xq + NCOLS * nb * 8);
    const int lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5;
    uint4* ws = reinterpret_cast<uint4*>(xd + NCOLS * nb) + warp * row_words;
    const int nwarps = int(gridDim.x) * NWARP;
    const int row_first = int(blockIdx.x) * NWARP + warp;
    const auto locate = [&](int r, int& mi, int& lr) {
        mi = r < m.end[0] ? 0 : r < m.end[1] ? 1 : 2;
        lr = r - (mi == 0 ? 0 : mi == 1 ? m.end[0] : m.end[1]);
    };
    const auto fetch = [&](int r, uint4 (&reg)[NU]) {
        int mi, lr;
        locate(r, mi, lr);
        const Q80Block* wb = mi == 0 ? m.w[0] : mi == 1 ? m.w[1] : m.w[2];
        const uint4* src = reinterpret_cast<const uint4*>(wb + std::size_t(lr) * nb);
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int i = lane + 32 * u;
            if (i < row_words) reg[u] = __ldcs(src + i);
        }
    };
    uint4 reg[NU];
    if (row_first < n_total) fetch(row_first, reg);   // weights are constant: before the grid dependency wait

    pdl_launch_dependents();
    pdl_wait();
    {
        const int* xg = reinterpret_cast<const int*>(x);   // 36-byte blocks: ds, then 8 code words
        for (int i = int(threadIdx.x); i < NCOLS * nb * 8; i += NWARP * WARP) xq[i] = xg[(i >> 3) * 9 + 1 + (i & 7)];
        for (int i = int(threadIdx.x); i < NCOLS * nb; i += NWARP * WARP) xd[i] = __low2float(x[i].ds);
    }
    __syncthreads();
    const unsigned* wsw = reinterpret_cast<const unsigned*>(ws);
    const Q80Block* wsb = reinterpret_cast<const Q80Block*>(ws);
    const int q = lane & 3, kb0 = lane >> 2;
    for (int r = row_first; r < n_total; r += nwarps) {
        __syncwarp();
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int i = lane + 32 * u;
            if (i < row_words) ws[i] = reg[u];
        }
        __syncwarp();
        if (r + nwarps < n_total) fetch(r + nwarps, reg);
        int mi, lr;
        locate(r, mi, lr);
        float* yb = mi == 0 ? m.y[0] : mi == 1 ? m.y[1] : m.y[2];
        const int no = mi == 0 ? m.n_out[0] : mi == 1 ? m.n_out[1] : m.n_out[2];
        q80d_cols<NCA>(wsw, wsb, xq, xd, nb, 0, q, kb0, lane, yb, no, lr);
        if constexpr (NCB > 0) q80d_cols<NCB>(wsw, wsb, xq, xd, nb, NCA, q, kb0, lane, yb, no, lr);
    }
}

int q80d_sms() {
    static std::atomic<int> sms[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return 80; }
    int v = sms[dev].load(std::memory_order_acquire);
    if (v == 0) {
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
        if (v <= 0) v = 80;
        sms[dev].store(v, std::memory_order_release);
    }
    return v;
}

constexpr int kQ80dSmem = 96 * 1024;

std::size_t q80d_smem(int ncols, int n_in, int nwarp) {
    const int nb = n_in / 32;
    return std::size_t(ncols) * nb * 36 + std::size_t(nwarp) * nb * 34 + 16;   // +16: the last row's third word read past its end (unused)
}

template<int NCA, int NCB, int NU, int NWARP>
void q80d_launch(const Q80dMats& m, const Q81Block* x, int n_in, cudaStream_t s) {
    const std::size_t smem = q80d_smem(NCA + NCB, n_in, NWARP);
    static std::atomic<bool> big[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (smem > 48 * 1024 && dev >= 0 && dev < 64 && !big[dev].load(std::memory_order_acquire)) {
        cudaFuncSetAttribute(q80d_kernel<NCA, NCB, NU, NWARP>, cudaFuncAttributeMaxDynamicSharedMemorySize, kQ80dSmem);
        big[dev].store(true, std::memory_order_release);
    }
    // persistent warps, at most two blocks an SM
    const int per_sm = smem * 2 <= kQ80dSmem ? 2 : 1;
    const int want = (m.end[2] + NWARP - 1) / NWARP, cap = per_sm * q80d_sms();
    const unsigned blocks = unsigned(want < cap ? want : cap);
    launch_pdl(q80d_kernel<NCA, NCB, NU, NWARP>, dim3(blocks), dim3(NWARP * WARP), smem, s, m, x, n_in);
}

template<int NCA, int NCB>
void q80d_launch_k(const Q80dMats& m, const Q81Block* x, int n_in, cudaStream_t s) {
    const int words = (n_in / 32) * 34 / 16;
    // eight warps where their rows and the window fit two blocks an SM or one; else four
    const bool w8 = q80d_smem(NCA + NCB, n_in, 8) <= kQ80dSmem;
    if (words <= 32 * 3) w8 ? q80d_launch<NCA, NCB, 3, 8>(m, x, n_in, s) : q80d_launch<NCA, NCB, 3, 4>(m, x, n_in, s);
    else if (words <= 32 * 5) w8 ? q80d_launch<NCA, NCB, 5, 8>(m, x, n_in, s) : q80d_launch<NCA, NCB, 5, 4>(m, x, n_in, s);
    else w8 ? q80d_launch<NCA, NCB, 9, 8>(m, x, n_in, s) : q80d_launch<NCA, NCB, 9, 4>(m, x, n_in, s);
}

bool q80d_ok(int n_in, int ncols, const void* x) {
    return n_in > 0 && n_in % 256 == 0 && n_in <= 4096 && ncols >= 1 && ncols <= 16 &&
           (reinterpret_cast<std::uintptr_t>(x) & 15) == 0 && q80d_smem(ncols, n_in, 4) <= kQ80dSmem;
}

// mats[0..n) (n 1..3), each 16-byte aligned with n_out >= 1; q80d_ok(n_in, ncols, x)
void q80d_run(const Q80dMats& m, const Q81Block* x, int n_in, int ncols, cudaStream_t s) {
    switch (ncols) {
    case 1: q80d_launch_k<1, 0>(m, x, n_in, s); break;
    case 2: q80d_launch_k<2, 0>(m, x, n_in, s); break;
    case 3: q80d_launch_k<3, 0>(m, x, n_in, s); break;
    case 4: q80d_launch_k<4, 0>(m, x, n_in, s); break;
    case 5: q80d_launch_k<5, 0>(m, x, n_in, s); break;
    case 6: q80d_launch_k<6, 0>(m, x, n_in, s); break;
    case 7: q80d_launch_k<7, 0>(m, x, n_in, s); break;
    case 8: q80d_launch_k<8, 0>(m, x, n_in, s); break;
    case 9: q80d_launch_k<8, 1>(m, x, n_in, s); break;
    case 10: q80d_launch_k<8, 2>(m, x, n_in, s); break;
    case 11: q80d_launch_k<8, 3>(m, x, n_in, s); break;
    case 12: q80d_launch_k<8, 4>(m, x, n_in, s); break;
    case 13: q80d_launch_k<8, 5>(m, x, n_in, s); break;
    case 14: q80d_launch_k<8, 6>(m, x, n_in, s); break;
    case 15: q80d_launch_k<8, 7>(m, x, n_in, s); break;
    default: q80d_launch_k<8, 8>(m, x, n_in, s); break;
    }
}

Q80dMats q80d_mats(const void* const* w, float* const* y, const int* n_out, int n) {
    Q80dMats m{};
    int end = 0;
    for (int i = 0; i < 3; ++i) {
        const int k = i < n ? i : n - 1;
        m.w[i] = static_cast<const Q80Block*>(w[k]);
        m.y[i] = y[k];
        m.n_out[i] = n_out[k];
        if (i < n) end += n_out[k];
        m.end[i] = end;
    }
    return m;
}

}  // namespace
}  // namespace basalt::kernels
