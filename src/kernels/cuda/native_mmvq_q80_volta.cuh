// src/kernels/cuda/native_mmvq_q80_volta.cuh - basalt-volta: native_mmvq's Q8_0 columns (3..8 of wide products) on sm_70, bitwise the
// exact layout's (native_small_q80_kernel / native_mmvq_multi_kernel at NW = 4, which are bitwise a one-column call).
//
// That layout has, for a row and a column, thread tid = 32 y + L (y = 0..3) add in ascending kbx the terms
// d_w * d_x * float(sumi) of the blocks kbx = tid / 4 (mod 32) at the 8 values 8 (tid % 4).., then warp 0 adds warps
// 1, 2, 3 in order, then warp_sum's butterfly. Here one warp owns a row for all columns: lane L runs the four chains
// tid = L, 32 + L, 64 + L, 96 + L with the same expression in the same order, folds them y = 0..3, and replays the
// butterfly, so every output has the reference's bits. The activations of all columns sit in shared memory once a
// block; a warp's weight row is staged through shared memory with coalesced 16-byte loads, the next row's loads in
// registers over the current row's dots (the reference reads every word with two 2-byte loads, one row a block).
#pragma once

#include "native_mmvq_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace basalt::kernels {
namespace {

constexpr int V80_WARPS = 8;
constexpr int V80_MAXU = 9;   // 16-byte words a lane of a row, up to n_in = 4096 (nb 128: 272 words)

// |sumi| <= 8 * 128 * 128 < 2^22: the int32 as fp32 exactly (the value float(sumi) has), without the quarter-rate I2F
__device__ __forceinline__ float v80_i2f(int c) { return __int_as_float(c + 0x4B400000) - 12582912.0f; }

template<int NCOLS, int NU>
__launch_bounds__(V80_WARPS * WARP, 2)
__global__ void volta_q80_mmvq_kernel(const Q80Block* __restrict__ w, const Q81Block* __restrict__ x,
                                      float* __restrict__ y, int n_in, int n_out) {
    extern __shared__ __align__(16) unsigned char v80_sm[];
    const int nb = n_in / 32;
    const int row_words = nb * 34 / 16;   // nb % 8 == 0: a row is a whole number of 16-byte words
    // activations as planes: the codes [NCOLS][nb][8 words], then the scales widened to fp32 [NCOLS][nb]
    int* xq = reinterpret_cast<int*>(v80_sm);
    float* xd = reinterpret_cast<float*>(xq + NCOLS * nb * 8);
    const int lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5;
    uint4* ws = reinterpret_cast<uint4*>(xd + NCOLS * nb) + warp * row_words;
    const int nwarps = int(gridDim.x) * V80_WARPS;
    const int row_first = int(blockIdx.x) * V80_WARPS + warp;

    const auto fetch = [&](int r, uint4 (&reg)[NU]) {
        const uint4* src = reinterpret_cast<const uint4*>(w + std::size_t(r) * nb);
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int i = lane + 32 * u;
            if (i < row_words) reg[u] = __ldcs(src + i);
        }
    };
    uint4 reg[NU];
    if (row_first < n_out) fetch(row_first, reg);

    pdl_launch_dependents();
    pdl_wait();
    {
        const int* xg = reinterpret_cast<const int*>(x);   // 36-byte blocks: ds, then 8 code words
        for (int i = int(threadIdx.x); i < NCOLS * nb * 8; i += V80_WARPS * WARP) xq[i] = xg[(i >> 3) * 9 + 1 + (i & 7)];
        for (int i = int(threadIdx.x); i < NCOLS * nb; i += V80_WARPS * WARP) xd[i] = __low2float(x[i].ds);
    }
    __syncthreads();
    const unsigned* wsw = reinterpret_cast<const unsigned*>(ws);
    const int q = lane & 3, kb0 = lane >> 2;

    for (int r = row_first; r < n_out; r += nwarps) {
        __syncwarp();
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int i = lane + 32 * u;
            if (i < row_words) ws[i] = reg[u];
        }
        __syncwarp();
        if (r + nwarps < n_out) fetch(r + nwarps, reg);
        float tmp[NCOLS][4];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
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
                const float d0 = __half2float(reinterpret_cast<const Q80Block*>(ws)[kbx].d);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    const int2 u = *reinterpret_cast<const int2*>(xq + (j * nb + kbx) * 8 + 2 * q);
                    const float d1 = xd[j * nb + kbx];
                    int sumi = 0;
                    sumi = DP4A(v0, u.x, sumi);
                    sumi = DP4A(v1, u.y, sumi);
                    tmp[j][t] += d0 * d1 * v80_i2f(sumi);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            float s = tmp[j][0];
#pragma unroll
            for (int t = 1; t < 4; ++t) s += tmp[j][t];
            s = warp_sum(s);
            if (lane == 0) y[std::size_t(j) * n_out + r] = s;
        }
    }
}

int v80_sms() {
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

template<int NCOLS, int NU>
void volta_q80_launch(const Q80Block* w, const Q81Block* x, float* y, int n_in, int n_out, cudaStream_t s) {
    const int nb = n_in / 32;
    const size_t smem = size_t(NCOLS) * nb * 36 + size_t(V80_WARPS) * nb * 34 + 16;   // +16: the last row's third word read past its end (unused)
    static std::atomic<bool> big[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (smem > 48 * 1024 && dev >= 0 && dev < 64 && !big[dev].load(std::memory_order_acquire)) {
        cudaFuncSetAttribute(volta_q80_mmvq_kernel<NCOLS, NU>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        big[dev].store(true, std::memory_order_release);
    }
    // persistent warps: at most two blocks an SM, a warp's rows V80_WARPS * blocks apart
    const int per_sm = smem * 2 <= 96 * 1024 ? 2 : 1;
    const int want = (n_out + V80_WARPS - 1) / V80_WARPS, cap = per_sm * v80_sms();
    const unsigned blocks = unsigned(want < cap ? want : cap);
    launch_pdl(volta_q80_mmvq_kernel<NCOLS, NU>, dim3(blocks), dim3(V80_WARPS * WARP), smem, s, w, x, y, n_in, n_out);
}

template<int NCOLS>
void volta_q80_launch_n(const Q80Block* w, const Q81Block* x, float* y, int n_in, int n_out, cudaStream_t s) {
    const int words = (n_in / 32) * 34 / 16;
    if (words <= 32 * 3) volta_q80_launch<NCOLS, 3>(w, x, y, n_in, n_out, s);
    else if (words <= 32 * 5) volta_q80_launch<NCOLS, 5>(w, x, y, n_in, n_out, s);
    else volta_q80_launch<NCOLS, V80_MAXU>(w, x, y, n_in, n_out, s);
}

// true when it ran. It runs where it measured faster than the exact layout on a V100 (bitwise the same either way):
// n_in % 256 == 0 up to 2048, n_out >= 8192, 3..8 columns (1.1-1.35x; 1-2 columns, narrower or K = 4096 products are
// as fast or faster on the reference kernels), 16-byte aligned weights and activations
bool volta_q80_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (n_in <= 0 || n_in % 256 != 0 || n_in > 2048 || n_out < 8192 || ncols < 3 || ncols > 8 ||
        (reinterpret_cast<std::uintptr_t>(weights) & 15) != 0 || (reinterpret_cast<std::uintptr_t>(x_q8_1) & 15) != 0)
        return false;
    const auto* w = static_cast<const Q80Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ncols) {
    case 1: volta_q80_launch_n<1>(w, x, y, n_in, n_out, s); break;
    case 2: volta_q80_launch_n<2>(w, x, y, n_in, n_out, s); break;
    case 3: volta_q80_launch_n<3>(w, x, y, n_in, n_out, s); break;
    case 4: volta_q80_launch_n<4>(w, x, y, n_in, n_out, s); break;
    case 5: volta_q80_launch_n<5>(w, x, y, n_in, n_out, s); break;
    case 6: volta_q80_launch_n<6>(w, x, y, n_in, n_out, s); break;
    case 7: volta_q80_launch_n<7>(w, x, y, n_in, n_out, s); break;
    default: volta_q80_launch_n<8>(w, x, y, n_in, n_out, s); break;
    }
    return true;
}

}  // namespace
}  // namespace basalt::kernels
