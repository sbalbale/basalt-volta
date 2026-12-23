// src/models/qwen4exp/kernels/dense_sk.cu - int8-row projections of a decode window of any width: tiles of 1 to 8 tokens
// in one pass over the weights, and windows past 8 tokens in dense_sk_mma_kernel, the same arithmetic on tensor cores.
// In the tile kernel a warp owns a weight row and every lane holds a contiguous run of it in registers before the
// activations arrive (the loads are in flight beside the previous kernel's tail); the window's q8_1 rows are staged in shared memory
// once per CTA.  The shape follows NInfer's sliced-K projection kernels (Apache-2.0).
//
// A row's float arithmetic is dense_tc's int8 path, term for term, so a window's rows carry the bits of the tensor-core
// kernels (and of the mid chain, which shares them) at any window size: exact int32 dots of the 32-value blocks, each
// logical warp's blocks added in order (acc = fmaf(d_x, dot, acc)), the logical warps' sums in dense_tc's order, the row
// scale last.  Logical warp w = 4 q + h owns blocks 16 c + 4 h .. + 3 of the 512-value chunks c = q, q + Q, .. (Q = 2
// at K = 2048, the pair kernel; 6 at K = 4096, the one-matrix kernel's 24 logical warps).
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "volta/volta_compat.cuh"  // basalt-volta
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int kRowsPerCta = 8;   // a warp a row
constexpr int kQ81B = 36;        // q8_1 block: half2 (d, sum), 32 codes

// A row's chunks of 512 bytes (16 blocks): Q logical-warp chains per quarter h (Q = 2 at K = 2048, 6 at K = 4096).
// After coalesced 512-byte-chunk loads and an in-warp shared transpose, lane L holds NBL = CH / 2 contiguous blocks.
template <int CH>
struct Chain {
    static constexpr int K = CH * 512, NB = K / 32, NBL = CH / 2, Q = CH == 8 ? 6 : 2, NC = K / 512;
    static constexpr int kSteps = CH == 8 ? 2 : 4;
    __device__ static int step(int L) { return CH == 8 ? (L >> 2 >= Q ? 1 : 0) : ((L >> 3) >> 1) * 2 + (L & 1); }
    __device__ static int pred(int L) { return CH == 8 ? L - 4 * Q : ((L & 1) ? L - 1 : L - 15); }
    __device__ static int last(int q, int h) {
        const int c = q + (NC - 1 - q) / Q * Q;
        return CH == 8 ? 4 * c + h : 2 * (4 * c + h) + 1;
    }
    // Bijection on 16-byte chunk index [0 .. 32*CH - 1] so both coalesced writes (c*32 + lane) and strided reads
    // (lane*CH + j) hit distinct shared-memory bank groups.
    __device__ static int swz(int idx) { return CH == 8 ? (idx ^ ((idx >> 3) & 7)) : (idx ^ ((idx >> 2) & 7)); }
#ifdef BASALT_VOLTA
    // basalt-volta: the 16-byte piece j of lane L's column chunk in the Volta tiles' shared q8 rows (their own layout)
    __device__ static int chunk_off(int L, int j) { return L * CH * 16 + 16 * (j ^ (CH == 8 ? (L & 7) : ((L >> 1) & 3))); }
#endif
};
static_assert(Chain<4>::K == 2048 && Chain<8>::K == 4096, "chain shapes");

template <int T, int CH>
__global__ void __launch_bounds__(kRowsPerCta * 32) dense_sk_kernel(const uint8_t* __restrict__ w0, float* __restrict__ y0, int n0,
                                                                    const uint8_t* __restrict__ w1, float* __restrict__ y1, int n1,
                                                                    const uint8_t* __restrict__ x) {
    static_assert(T >= 1 && T <= 8, "a tile of one to eight columns");
    using C = Chain<CH>;
    constexpr int K = C::K, NB = C::NB, NBL = C::NBL;
    __shared__ __align__(16) union {
        uint4 wtmp[kRowsPerCta][32 * CH];
        uint4 codes[T][32 * CH];
    } sm;
    __shared__ __align__(16) float dsc[T][NB];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    // blockIdx.y: the window's tile of T columns (a column's dots and sums are its own: its bits do not depend on the tile)
    x += (size_t) blockIdx.y * T * NB * kQ81B;
    const int g = blockIdx.x * kRowsPerCta + warp;
    const bool second = g >= n0;
    const int row = second ? g - n0 : g, n_out = second ? n1 : n0;
    const uint8_t* wm = second ? w1 : w0;
    // Load each 512-byte chunk coalesced across the warp (16 bytes per lane, contiguous across lanes 0..31).
    uint4 wv[CH];
    if (g < n0 + n1) {
        const uint8_t* wr = wm + (size_t) row * K + (size_t) lane * 16;
#pragma unroll
        for (int c = 0; c < CH; ++c) wv[c] = __ldg(reinterpret_cast<const uint4*>(wr + (size_t) c * 512));
    }
    const float rscale = g < n0 + n1 ? __ldg(reinterpret_cast<const float*>(wm + (size_t) n_out * K) + row) : 0.0f;
    pdl_wait();
    pdl_launch_dependents();
    // Transpose the warp's coalesced chunks into contiguous per-lane runs (NBL blocks a lane) in the shared union
    // before staging x into the same memory.
    if (g < n0 + n1) {
#pragma unroll
        for (int c = 0; c < CH; ++c) sm.wtmp[warp][C::swz(c * 32 + lane)] = wv[c];
        __syncwarp();
#pragma unroll
        for (int j = 0; j < CH; ++j) wv[j] = sm.wtmp[warp][C::swz(lane * CH + j)];
    }
    __syncthreads();
    float* y = (second ? y1 : y0) + (size_t) blockIdx.y * T * n_out;   // the output pointers only after the wait (pdl_order)
    // stage the window: block b of token t -> its 32 codes and its scale
    for (int u = tid; u < T * NB; u += kRowsPerCta * 32) {
        const int t = u / NB, b = u - t * NB;
        const uint8_t* blk = x + ((size_t) t * NB + b) * kQ81B;
        dsc[t][b] = __half2float(*reinterpret_cast<const __half*>(blk));
        const uint32_t* q = reinterpret_cast<const uint32_t*>(blk + 4);
        uint4 a0, a1;
        a0.x = q[0]; a0.y = q[1]; a0.z = q[2]; a0.w = q[3];
        a1.x = q[4]; a1.y = q[5]; a1.z = q[6]; a1.w = q[7];
        sm.codes[t][C::swz(b * 2)] = a0;
        sm.codes[t][C::swz(b * 2 + 1)] = a1;
    }
    __syncthreads();
    if (g >= n0 + n1) return;
    const int my_step = C::step(lane), pred = C::pred(lane) & 31, h_me = lane & 3;
    const int src_q0 = C::last(0, h_me);
#pragma unroll
    for (int t = 0; t < T; ++t) {
        int dot[NBL];
#pragma unroll
        for (int k = 0; k < NBL; ++k) {
            const uint4 a0 = sm.codes[t][C::swz(lane * CH + 2 * k)];
            const uint4 a1 = sm.codes[t][C::swz(lane * CH + 2 * k + 1)];
            const uint4 b0 = wv[2 * k], b1 = wv[2 * k + 1];
            int s = __dp4a((int) b0.x, (int) a0.x, 0);
            s = __dp4a((int) b0.y, (int) a0.y, s);
            s = __dp4a((int) b0.z, (int) a0.z, s);
            s = __dp4a((int) b0.w, (int) a0.w, s);
            s = __dp4a((int) b1.x, (int) a1.x, s);
            s = __dp4a((int) b1.y, (int) a1.y, s);
            s = __dp4a((int) b1.z, (int) a1.z, s);
            s = __dp4a((int) b1.w, (int) a1.w, s);
            dot[k] = s;
        }
        float acc = 0.0f;
#pragma unroll
        for (int st = 0; st < C::kSteps; ++st) {
            const float in = st == 0 ? 0.0f : __shfl_sync(0xffffffffu, acc, pred);
            if (my_step == st) {
                float a = in;
#pragma unroll
                for (int k = 0; k < NBL; ++k) a = fmaf(dsc[t][lane * NBL + k], (float) dot[k], a);
                acc = a;
            }
        }
        // Sum each quarter h = chain(0, h) + chain(1, h) + .. in lanes 0..3, then ((h0 + h1) + (h2 + h3)) * rscale.
        float v = __shfl_sync(0xffffffffu, acc, src_q0);
#pragma unroll
        for (int q = 1; q < C::Q; ++q) v += __shfl_sync(0xffffffffu, acc, C::last(q, h_me));
        const float h01 = v + __shfl_down_sync(0xffffffffu, v, 1);
        const float tot = h01 + __shfl_down_sync(0xffffffffu, h01, 2);
        if (lane == 0) y[(size_t) t * n_out + row] = __fmul_rn(tot, rscale);
    }
}

// The tensor-core form of dense_sk_kernel for wide windows: the same arithmetic, so a column's bits are the ones the
// dp4a form gives it.  A block's int32 dot is exact either way (m16n8k32 over the block's 32 codes); the float side
// replays dense_sk_kernel's order exactly: logical warp (q, h)'s chain takes the blocks of chunks c = q, q + Q, ..
// (blocks 4 (4 c + h) .. + 3) in order, each fmaf(block scale, dot, a) from a = 0; h = chain(0, h) + chain(1, h) + ..;
// then ((h0 + h1) + (h2 + h3)) * row scale.  The chains are independent, so a CTA walks K chain after chain (h, then q,
// then the chain's chunks): one running chain per output, its h sum, and the finished pair (h0 + h1) and h2.
//
// A CTA takes BM rows by BN tokens (blockIdx.y the token tile) in four warps of (BM / 2) x (BN / 2); each step stages a
// chain's 128-byte piece of K (four blocks) for the rows and the tokens in shared memory (cp.async, kStages deep), and
// each block is one m16n8k32 per fragment.  The dot leaves the MMA biased by 1.5 * 2^23 (its accumulator input), so the
// float it is in is one subtraction away and exact (|dot| <= 32 * 127 * 127 < 2^22).
__device__ __forceinline__ void mma_s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    ::volta::mma_16832_s32<false>((c[0]), (c[1]), (c[2]), (c[3]), (uint32_t) (a[0]), (uint32_t) (a[1]), (uint32_t) (a[2]), (uint32_t) (a[3]), (uint32_t) (b0), (uint32_t) (b1), (c[0]), (c[1]), (c[2]), (c[3]));
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    ::volta::ldmatrix_x4<false>((r[0]), (r[1]), (r[2]), (r[3]), (a));
}
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    ::volta::cp_async(((unsigned) __cvta_generic_to_shared(dst)), (const void*) (src), 16);
}
__device__ __forceinline__ void cp16z(void* dst, const void* src, bool valid) {   // zero-filled when !valid
    ::volta::cp_async(((unsigned) __cvta_generic_to_shared(dst)), (const void*) (src), 16, (valid ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { ::volta::cp_async_commit(); }
template <int N> __device__ __forceinline__ void cp_wait() { ::volta::cp_async_wait(); }

constexpr int kMmaWideFrom = 8;   // windows of more columns take the tensor-core form
constexpr int kMmaBias = 0x4B400000;   // 1.5 * 2^23 as a float's bits
// the shared offset of 16-byte piece j (0..7) of row r of a 128-byte-row tile: swizzled so ldmatrix's eight rows hit
// distinct banks
__device__ __forceinline__ int sw(int r, int j) { return r * 128 + ((j ^ (r & 7)) << 4); }

// the step order: step i (0 .. 4 NC - 1) is chain piece (h, c); first / last: the chain's first and last chunk
template <int CH>
struct Steps {
    using C = Chain<CH>;
    static constexpr int N = 4 * C::NC;
    __host__ __device__ static constexpr int h(int i) { return i / C::NC; }
    __host__ __device__ static constexpr int c(int i) {   // the j-th chunk of an h: chain q = 0's chunks, then q = 1's, ..
        int j = i % C::NC;
        for (int q = 0; q < C::Q; ++q) {
            const int len = (C::NC - 1 - q) / C::Q + 1;
            if (j < len) return q + j * C::Q;
            j -= len;
        }
        return 0;
    }
};

template <int CH, int BM, int BN, int WM, int WN, int ST>
__global__ void __launch_bounds__(32 * WM * WN) dense_sk_mma_kernel(const uint8_t* __restrict__ w0, float* __restrict__ y0, int n0,
                                                           const uint8_t* __restrict__ w1, float* __restrict__ y1, int n1,
                                                           const uint8_t* __restrict__ x, int ncols) {
    using C = Chain<CH>;
    using S = Steps<CH>;
    constexpr int NT = 32 * WM * WN, K = C::K, NB = C::NB, Q = C::Q, TM = BM / WM, TN = BN / WN, MI = TM / 16, NI = TN / 8;
    constexpr int SPAN = 4 * kQ81B;   // a token's four q8_1 blocks of a step, 16-byte aligned (NB and the step's first block are multiples of 4)
    static_assert(TM % 16 == 0 && TN % 8 == 0, "warp tiles of 16 rows by 8 tokens");
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* const sa = smem;                       // [ST][BM][128], swizzled
    uint8_t* const sb = smem + ST * BM * 128;       // [ST][BN][SPAN], the q8_1 blocks as they are
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q4 = lane & 3;
    const int wr = warp / WN, wc = warp % WN;
    const int r0 = blockIdx.x * BM;   // over both matrices (each a multiple of BM rows)
    const bool second = r0 >= n0;
    const int row0 = second ? r0 - n0 : r0, n_out = second ? n1 : n0;
    const uint8_t* wm = second ? w1 : w0;
    const int tok0 = blockIdx.y * BN;
    const uint8_t* wrow = wm + (size_t) row0 * K;
    const int nvalid = min(BN, ncols - tok0);

    auto load_a = [&](int st, int i) {
        const int off = S::c(i) * 512 + S::h(i) * 128;
        uint8_t* d = sa + st * BM * 128;
#pragma unroll
        for (int u = 0; u < BM * 8 / NT; ++u) {
            const int e = tid + u * NT, r = e >> 3, j = e & 7;
            cp16(d + sw(r, j), wrow + (size_t) r * K + off + j * 16);
        }
    };
    auto load_b = [&](int st, int i) {
        const uint8_t* src = x + ((size_t) tok0 * NB + 4 * (4 * S::c(i) + S::h(i))) * kQ81B;
        uint8_t* d = sb + st * BN * SPAN;
        for (int e = tid; e < BN * (SPAN / 16); e += NT) {
            const int n = e / (SPAN / 16), j = e - n * (SPAN / 16);
            cp16z(d + n * SPAN + j * 16, src + (size_t) (n < nvalid ? n : 0) * NB * kQ81B + j * 16, n < nvalid);
        }
    };
    // weights first: they do not depend on the kernel before
#pragma unroll
    for (int st = 0; st < ST - 1; ++st) load_a(st, st);
    pdl_wait();
    pdl_launch_dependents();
#pragma unroll
    for (int st = 0; st < ST - 1; ++st) {
        load_b(st, st);
        cp_commit();
    }

    float acc[MI][NI][4], vh[MI][NI][4], pa[MI][NI][4], pb[MI][NI][4];
    const float bias = __int_as_float(kMmaBias);
#pragma unroll 1
    for (int i = 0; i < S::N; ++i) {
        cp_wait<ST - 2>();
        __syncthreads();
        {   // the next stage's loads go out before this one's products
            const int nx = i + ST - 1;
            if (nx < S::N) {
                load_a(nx % ST, nx);
                load_b(nx % ST, nx);
            }
            cp_commit();
        }
        const int st = i % ST, c = S::c(i), h = S::h(i);
        if (c < Q) {   // a chain's first chunk
#pragma unroll
            for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                for (int ni = 0; ni < NI; ++ni)
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc[mi][ni][e] = 0.0f;
        }
        const uint8_t* A = sa + st * BM * 128;
        const uint8_t* B = sb + st * BN * SPAN + (wc * TN + g) * SPAN;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t a[MI][4];
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {   // rows +0..7 / +8..15 by k 0..15 / 16..31
                const int r = wr * TM + mi * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                ldsm_x4(a[mi], A + sw(r, 2 * k + (lane >> 4)));
            }
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                const uint8_t* bt = B + ni * 8 * SPAN + k * kQ81B;   // token g of the fragment: its block k
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(bt + 4 + 4 * q4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(bt + 20 + 4 * q4);
                const uint8_t* bs = B + (ni * 8 + 2 * q4 - g) * SPAN + k * kQ81B;   // the scales of tokens 2 q4, 2 q4 + 1
                const float s0 = __half2float(*reinterpret_cast<const __half*>(bs));
                const float s1 = __half2float(*reinterpret_cast<const __half*>(bs + SPAN));
#pragma unroll
                for (int mi = 0; mi < MI; ++mi) {
                    int d[4] = {kMmaBias, kMmaBias, kMmaBias, kMmaBias};
                    mma_s8(d, a[mi], b0, b1);
                    acc[mi][ni][0] = fmaf(s0, __int_as_float(d[0]) - bias, acc[mi][ni][0]);   // row g, column 2 q4
                    acc[mi][ni][1] = fmaf(s1, __int_as_float(d[1]) - bias, acc[mi][ni][1]);   // row g, column 2 q4 + 1
                    acc[mi][ni][2] = fmaf(s0, __int_as_float(d[2]) - bias, acc[mi][ni][2]);   // row g + 8
                    acc[mi][ni][3] = fmaf(s1, __int_as_float(d[3]) - bias, acc[mi][ni][3]);
                }
            }
        }
        if (c + Q >= C::NC) {   // a chain's last chunk: into its h's sum
            const bool q0 = c % Q == 0, hl = c % Q == Q - 1;   // hl: the h's last chain
#pragma unroll
            for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                for (int ni = 0; ni < NI; ++ni)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float v = q0 ? acc[mi][ni][e] : vh[mi][ni][e] + acc[mi][ni][e];
                        vh[mi][ni][e] = v;
                        if (hl) {
                            if (h == 0) pa[mi][ni][e] = v;
                            else if (h == 1) pa[mi][ni][e] = pa[mi][ni][e] + v;
                            else if (h == 2) pb[mi][ni][e] = v;
                            else pa[mi][ni][e] = pa[mi][ni][e] + (pb[mi][ni][e] + v);
                        }
                    }
        }
    }
    cp_wait<0>();
    float* y = second ? y1 : y0;
    const float* rs = reinterpret_cast<const float*>(wm + (size_t) n_out * K);
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
        const int r = row0 + wr * TM + mi * 16 + g;
        const float rs0 = __ldg(rs + r), rs1 = __ldg(rs + r + 8);
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
            const int t = tok0 + wc * TN + ni * 8 + 2 * q4;
            if (t < ncols) {
                y[(size_t) t * n_out + r] = __fmul_rn(pa[mi][ni][0], rs0);
                y[(size_t) t * n_out + r + 8] = __fmul_rn(pa[mi][ni][2], rs1);
            }
            if (t + 1 < ncols) {
                y[(size_t) (t + 1) * n_out + r] = __fmul_rn(pa[mi][ni][1], rs0);
                y[(size_t) (t + 1) * n_out + r + 8] = __fmul_rn(pa[mi][ni][3], rs1);
            }
        }
    }
}

template <int CH, int BM, int BN, int WM, int WN, int ST>
void launch_mma(int ncols, const void* w0, float* y0, int n0, const void* w1, float* y1, int n1, const void* x, cudaStream_t s) {
    constexpr int bytes = ST * (BM * 128 + BN * 4 * kQ81B);
    static_assert(bytes <= 99 * 1024, "the stages fit a CTA's shared memory");
    constexpr int kMaxDevices = 16;   // the attribute belongs to the device's copy of the kernel: once a device
    static std::atomic<bool> done[kMaxDevices];
    int dev = 0;
    (void) cudaGetDevice(&dev);
    if (bytes > 48 * 1024 && (dev < 0 || dev >= kMaxDevices || !done[dev].load(std::memory_order_acquire))) {
        (void) cudaFuncSetAttribute(dense_sk_mma_kernel<CH, BM, BN, WM, WN, ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        if (dev >= 0 && dev < kMaxDevices) done[dev].store(true, std::memory_order_release);
    }
    launch_pdl(dense_sk_mma_kernel<CH, BM, BN, WM, WN, ST>, dim3((unsigned) ((n0 + n1) / BM), (unsigned) ((ncols + BN - 1) / BN)),
               dim3(32 * WM * WN), (size_t) bytes, s, (const uint8_t*) w0, y0, n0, (const uint8_t*) w1, y1, n1, (const uint8_t*) x, ncols);
}

#ifdef BASALT_VOLTA
// basalt-volta: dense_sk_kernel's tile with the float side transposed.  The weights, the staging and the exact int32
// block dots are dense_sk_kernel's; the dots then go to shared memory and lane 4 t + h runs the chains (q, h) of token t
// itself, in dense_sk_kernel's order (blocks 4 h .. + 3 of chunks q, q + Q, .. by fmaf from 0), h = chain(0, h) + chain(1,
// h) + .., then (h0 + h1) + (h2 + h3) and the row scale, so the bits are dense_sk_kernel's.  dense_sk_kernel walks each chain
// lane after lane with every lane issuing every step (T * kSteps shuffle-and-fmaf rounds): on sm_70, without the
// overlap of programmatic dependent launch, that tail dominated the tile at wider windows.
#ifndef SKV_TP
#define SKV_TP(T) ((T) <= 6 ? (T) : ((T) + 1) / 2)   // T = 7, 8 in two passes: three CTAs an SM
#endif
template <int CH>
struct SkvSmem {   // dense_skv_kernel's shared memory: within the 48 KB static limit
    static constexpr int NB = Chain<CH>::NB, DS = NB + 16;
};
template <int T, int CH>
__global__ void __launch_bounds__(kRowsPerCta * 32) dense_skv_kernel(const uint8_t* __restrict__ w0, float* __restrict__ y0, int n0,
                                                                    const uint8_t* __restrict__ w1, float* __restrict__ y1, int n1,
                                                                    const uint8_t* __restrict__ x) {
    static_assert(T >= 1 && T <= 8, "a tile of one to eight columns");
    using C = Chain<CH>;
    constexpr int K = C::K, NB = C::NB, NBL = C::NBL, Q = C::Q, NC = C::NC;
    constexpr int DS = SkvSmem<CH>::DS;   // a token's row of block scales / dots, padded: tokens t, t + 1 in other banks
    constexpr int TP = SKV_TP(T);         // tokens a pass
    __shared__ __align__(16) int8_t codes[T][K];
    __shared__ __align__(16) float dsc[T][DS];
    __shared__ __align__(16) float dts[kRowsPerCta][TP][DS];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    // blockIdx.y: the window's tile of T columns, as in dense_sk_kernel (a column's bits do not depend on its tile)
    x += (size_t) blockIdx.y * T * NB * kQ81B;
    const int g = blockIdx.x * kRowsPerCta + warp;
    const bool second = g >= n0;
    const int row = second ? g - n0 : g, n_out = second ? n1 : n0;
    const uint8_t* wm = second ? w1 : w0;
    uint4 wv[CH];
    if (g < n0 + n1) {
        const uint8_t* wr = wm + (size_t) row * K + (size_t) lane * CH * 16;
#pragma unroll
        for (int i = 0; i < CH; ++i) wv[i] = __ldg(reinterpret_cast<const uint4*>(wr) + i);
    }
    const float rscale = g < n0 + n1 ? __ldg(reinterpret_cast<const float*>(wm + (size_t) n_out * K) + row) : 0.0f;
    float* y = (second ? y1 : y0) + (size_t) blockIdx.y * T * n_out;
    for (int u = tid; u < T * NB; u += kRowsPerCta * 32) {
        const int t = u / NB, b = u - t * NB;
        const uint8_t* blk = x + ((size_t) t * NB + b) * kQ81B;
        dsc[t][b] = __half2float(*reinterpret_cast<const __half*>(blk));
        const uint32_t* q = reinterpret_cast<const uint32_t*>(blk + 4);
        uint4 a0, a1;
        a0.x = q[0]; a0.y = q[1]; a0.z = q[2]; a0.w = q[3];
        a1.x = q[4]; a1.y = q[5]; a1.z = q[6]; a1.w = q[7];
        *reinterpret_cast<uint4*>(&codes[t][C::chunk_off(b / NBL, 2 * (b % NBL))]) = a0;
        *reinterpret_cast<uint4*>(&codes[t][C::chunk_off(b / NBL, 2 * (b % NBL) + 1)]) = a1;
    }
    __syncthreads();
    if (g >= n0 + n1) return;
    // in passes of TP tokens (the dots' shared memory): the exact dots of the lane's blocks lane * NBL .. + NBL - 1, as
    // floats (|dot| < 2^22: exact), then lane 4 t + h runs token t's chains (q, h), q = 0 .. Q - 1, and sums them in q order
#pragma unroll
    for (int t0 = 0; t0 < T; t0 += TP) {
#pragma unroll
        for (int tt = 0; tt < TP; ++tt) {
            const int t = t0 + tt;
            if (t < T) {
                float dv[NBL];
#pragma unroll
                for (int k = 0; k < NBL; ++k) {
                    const uint4 a0 = *reinterpret_cast<const uint4*>(&codes[t][C::chunk_off(lane, 2 * k)]);
                    const uint4 a1 = *reinterpret_cast<const uint4*>(&codes[t][C::chunk_off(lane, 2 * k + 1)]);
                    const uint4 b0 = wv[2 * k], b1 = wv[2 * k + 1];
                    int s = __dp4a((int) b0.x, (int) a0.x, 0);
                    s = __dp4a((int) b0.y, (int) a0.y, s);
                    s = __dp4a((int) b0.z, (int) a0.z, s);
                    s = __dp4a((int) b0.w, (int) a0.w, s);
                    s = __dp4a((int) b1.x, (int) a1.x, s);
                    s = __dp4a((int) b1.y, (int) a1.y, s);
                    s = __dp4a((int) b1.z, (int) a1.z, s);
                    s = __dp4a((int) b1.w, (int) a1.w, s);
                    dv[k] = (float) s;
                }
                if constexpr (NBL == 2) *reinterpret_cast<float2*>(&dts[warp][tt][lane * 2]) = make_float2(dv[0], dv[1]);
                else *reinterpret_cast<float4*>(&dts[warp][tt][lane * 4]) = make_float4(dv[0], dv[1], dv[2], dv[3]);
            }
        }
        __syncwarp();
        const int tt = lane >> 2, h = lane & 3, t = t0 + tt;
        float hv = 0.0f;
        if (tt < TP && t < T) {
            const float* dr = dts[warp][tt];
            const float* sr = dsc[t];
#pragma unroll
            for (int q = 0; q < Q; ++q) {
                float a = 0.0f;
#pragma unroll
                for (int c = q; c < NC; c += Q) {
                    const float4 d = *reinterpret_cast<const float4*>(dr + 16 * c + 4 * h);
                    const float4 sc = *reinterpret_cast<const float4*>(sr + 16 * c + 4 * h);
                    a = fmaf(sc.x, d.x, a);
                    a = fmaf(sc.y, d.y, a);
                    a = fmaf(sc.z, d.z, a);
                    a = fmaf(sc.w, d.w, a);
                }
                hv = q == 0 ? a : hv + a;
            }
        }
        const float p = hv + __shfl_xor_sync(0xffffffffu, hv, 1);   // h0 + h1 at h = 0, h2 + h3 at h = 2
        const float v = p + __shfl_xor_sync(0xffffffffu, p, 2);     // (h0 + h1) + (h2 + h3) at h = 0
        if (tt < TP && t < T && h == 0) y[(size_t) t * n_out + row] = __fmul_rn(v, rscale);
        __syncwarp();
    }
}
template <int T, int CH>
void launch_skv(const void* w0, float* y0, int n0, const void* w1, float* y1, int n1, const void* x, cudaStream_t s, int tiles = 1) {
    dense_skv_kernel<T, CH><<<dim3((unsigned) ((n0 + n1) / kRowsPerCta), (unsigned) tiles), dim3(kRowsPerCta * 32), 0, s>>>(
        (const uint8_t*) w0, y0, n0, (const uint8_t*) w1, y1, n1, (const uint8_t*) x);
}
#endif  // BASALT_VOLTA

#ifdef BASALT_VOLTA
// basalt-volta: dense_sk_kernel at K = 4096 (CH = 8) for windows of one to eight tokens, rows in groups of four over
// four warps.  Warp role p of a group holds two of a row's eight 512-value chunks (p = 0: chunks 0, 6; 1: 1, 7; 2: 2, 3;
// 3: 4, 5) for the group's four rows: lane 4 (4 s + h) + r the 128 bytes of chunk slot s, quarter h of row r (a lane of
// dense_sk_kernel's tile).  A quarter warp's lanes read two pieces of the staged activations (the four rows' lanes of a
// piece adjacent: half the shared-memory cycles of a 16-byte read).  The window is staged with coalesced 16-byte copies
// of the q8_1 rows, rearranged in place; the weight rows come in whole 32-byte sectors (lanes h, h ^ 1 swap halves).
// The arithmetic is dense_sk_kernel's, in its order: each block's exact int32 dot, logical warp (q, h)'s chain
// fmaf(d_x, dot, a) from 0 over blocks 4 h .. + 3 of chunks q, q + 6 (chunk 6 / 7's lanes go on from chunk 0 / 1's
// lane), h = chain(0, h) + chain(1, h) + .. + chain(5, h), then (h0 + h1) + (h2 + h3) and the row scale: the same bits.
namespace skg {
constexpr int kTS = 4608;   // a token's staged bytes: its q8_1 row, then in place its codes (4096) and block scales (512)
// piece (chunk c, quarter h) -> warp role, slot
__host__ __device__ constexpr int role_of(int c) { return c == 6 ? 0 : c == 7 ? 1 : c < 2 ? c : c < 4 ? 2 : 3; }
__host__ __device__ constexpr int slot_of(int c) { return (c >= 6 || c == 3 || c == 5) ? 1 : 0; }
__host__ __device__ constexpr int chunk_of(int p, int s) { return p < 2 ? p + 6 * s : 2 * p - 2 + s; }
// piece P = 8 role + 4 slot + h holds its 128 codes at P * 128, 16-byte unit i at (i ^ (P & 7)): a warp's eight pieces
// (P & 7 = 4 s + h) in distinct banks
__device__ __forceinline__ int unit_off(int P, int i) { return P * 128 + ((i ^ (P & 7)) << 4); }
}  // namespace skg

#ifndef SKG_MINB
#define SKG_MINB(G) ((G) > 4 ? 1 : (G) == 4 ? 2 : 4)
#endif
template <int T, int G>
__global__ void __launch_bounds__(128 * G, SKG_MINB(G)) dense_skg_kernel(const uint8_t* __restrict__ w0, float* __restrict__ y0, int n0,
                                                                     const uint8_t* __restrict__ w1, float* __restrict__ y1, int n1,
                                                                     const uint8_t* __restrict__ x) {
    static_assert(T >= 1 && T <= 8 && G >= 1 && G <= 8, "a tile of one to eight columns");
    constexpr int K = 4096, NT = 128 * G, TS = skg::kTS;
    extern __shared__ __align__(16) uint8_t skg_smem[];
    // blockIdx.y: the window's tile of T columns, as in dense_sk_kernel (a token's q8_1 row is TS bytes: the tile's
    // rows keep x's 16-byte alignment)
    x += (size_t) blockIdx.y * T * TS;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int grp = warp >> 2, role = warp & 3;
    const int pp = lane >> 2, r = lane & 3, s = pp >> 2, h = pp & 3;
    const int P = role * 8 + pp;
    const int c = skg::chunk_of(role, s);
    const int nrows = n0 + n1;
    const int g = (blockIdx.x * G + grp) * 4 + r;   // the lane's row over both matrices
    const bool live = g < nrows;
    const int gl = live ? g : nrows - 1;
    const bool second = gl >= n0;
    const int row = second ? gl - n0 : gl, n_out = second ? n1 : n0;
    const uint8_t* wm = second ? w1 : w0;
    // The weights come in waves of warps, at most SKG_INF of the SKG_W waves in flight: wave k + SKG_INF issues once wave
    // k's rows are in.  A request waits behind every request queued before it, so with the whole matrix requested at
    // once every warp's rows (and the window's L2 hits) come at the end of the stream, all the dots after it; in waves
    // the early waves' dots run while the later waves stream, and the window comes early.  Waves 0 .. SKG_INF - 1 issue
    // at once; the other warps stage the window meanwhile.
#ifndef SKG_W
#define SKG_W 14
#endif
#ifndef SKG_INF
#define SKG_INF 3
#endif
    constexpr int W = SKG_W, INF = SKG_INF, NW = 4 * G;
    static_assert(W >= 2 && INF >= 1 && INF < W && W <= NW && W - INF <= 14, "waves of warps; a named barrier each (1: the stagers)");
    constexpr int S0 = 32 * ((INF * NW + W - 1) / W), NS = NT - S0;   // the first waves' threads; the stagers
    static_assert(NS >= 128, "a token a pass at least");
    const int wave = warp * W / NW;
    // warps in wave k: ceil((k + 1) NW / W) - ceil(k NW / W)
    auto wave_n = [](int k) { return ((k + 1) * NW + W - 1) / W - (k * NW + W - 1) / W; };
    // the weights: lanes h, h ^ 1 (lanes l, l ^ 4) load the sectors of their two pieces whole, then swap halves
    const int odd = h & 1;
    const uint4* pe = reinterpret_cast<const uint4*>(wm + (size_t) row * K + c * 512 + (h & 2) * 128);
    uint4 la[4], lb[4];
    if (wave < INF) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            la[j] = __ldg(pe + 2 * j + odd);       // sector j of the even lane's piece
            lb[j] = __ldg(pe + 8 + 2 * j + odd);   // sector j of the odd lane's piece
        }
    } else {
        // stage the window: the q8_1 rows as they are, then block b of token t -> its codes at its piece, its scale
        const int u = tid - S0;
        if (u == 0) *reinterpret_cast<int*>(skg_smem + T * TS) = 0;
        if ((reinterpret_cast<uintptr_t>(x) & 15) == 0) {
            constexpr int XN = (T * TS / 16 + NS - 1) / NS;
            uint4 xr[XN];
#pragma unroll
            for (int k = 0; k < XN; ++k)
                if (u + k * NS < T * TS / 16) xr[k] = __ldg(reinterpret_cast<const uint4*>(x) + u + k * NS);
#pragma unroll
            for (int k = 0; k < XN; ++k)
                if (u + k * NS < T * TS / 16) reinterpret_cast<uint4*>(skg_smem)[u + k * NS] = xr[k];
        } else {
            for (int i = u; i < T * TS / 4; i += NS)
                reinterpret_cast<uint32_t*>(skg_smem)[i] = __ldg(reinterpret_cast<const uint32_t*>(x) + i);
        }
        asm volatile("bar.sync 1, %0;" ::"r"(NS) : "memory");
#pragma unroll
        for (int t0 = 0; t0 < T; t0 += NS / 128) {   // whole tokens a pass: each is read before it is rewritten
            const int t = t0 + (u >> 7), b = u & 127;
            uint8_t* const st = skg_smem + t * TS;
            const bool on = u < NS / 128 * 128 && t < T;
            uint32_t wd[9];
            if (on) {
#pragma unroll
                for (int j = 0; j < 9; ++j) wd[j] = *reinterpret_cast<const uint32_t*>(st + 36 * b + 4 * j);
            }
            asm volatile("bar.sync 1, %0;" ::"r"(NS) : "memory");
            if (on) {
                const int cb = b >> 4, hb = (b >> 2) & 3, kb = b & 3;
                const int Pb = skg::role_of(cb) * 8 + skg::slot_of(cb) * 4 + hb;
                *reinterpret_cast<float*>(st + 4096 + (Pb * 4 + kb) * 4) = __half2float(__ushort_as_half((unsigned short) (wd[0] & 0xffffu)));
                *reinterpret_cast<uint4*>(st + skg::unit_off(Pb, 2 * kb)) = make_uint4(wd[1], wd[2], wd[3], wd[4]);
                *reinterpret_cast<uint4*>(st + skg::unit_off(Pb, 2 * kb + 1)) = make_uint4(wd[5], wd[6], wd[7], wd[8]);
            }
            if (t0 + NS / 128 < T) asm volatile("bar.sync 1, %0;" ::"r"(NS) : "memory");
        }
    }
    __syncthreads();   // the window is staged
    if (wave >= INF) {   // the later waves: after wave - INF's rows are in (their addresses wait on a shared zero read
                         // after the barrier, so the compiler keeps the loads there)
        asm volatile("bar.sync %0, %1;" ::"r"(2 + wave - INF), "r"(32 * (wave_n(wave - INF) + wave_n(wave))) : "memory");
        pe += *reinterpret_cast<volatile int*>(skg_smem + T * TS);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            la[j] = __ldg(pe + 2 * j + odd);
            lb[j] = __ldg(pe + 8 + 2 * j + odd);
        }
    }
    const float rscale = __ldg(reinterpret_cast<const float*>(wm + (size_t) n_out * K) + row);
    uint4 wv[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint4 send = odd ? la[j] : lb[j];
        uint4 got;
        got.x = __shfl_xor_sync(0xffffffffu, send.x, 4);
        got.y = __shfl_xor_sync(0xffffffffu, send.y, 4);
        got.z = __shfl_xor_sync(0xffffffffu, send.z, 4);
        got.w = __shfl_xor_sync(0xffffffffu, send.w, 4);
        wv[2 * j] = odd ? got : la[j];
        wv[2 * j + 1] = odd ? lb[j] : got;
    }
    if (wave + INF < W) {   // this wave's rows are in: the wave INF on may go
        const unsigned dep = wv[0].x ^ wv[1].y ^ wv[2].z ^ wv[3].w ^ wv[4].x ^ wv[5].y ^ wv[6].z ^ wv[7].w;
        asm volatile("bar.arrive %0, %1;" ::"r"(2 + wave), "r"(32 * (wave_n(wave) + wave_n(wave + INF))), "r"(dep) : "memory");
    }
    const bool cont = role < 2 && s == 1;   // chunks 6, 7: chains q = 0, 1 go on from chunk 0, 1's lane
    // the chains' sums, [group][r][t][q * 4 + h], past the window: a lane's chain is final but at chunks 0, 1
    float* const fin = reinterpret_cast<float*>(skg_smem + T * TS + 16);
    const bool fin_lane = role >= 2 || s == 1;
    float* const fr = fin + (grp * 4 + r) * T * 24 + (role < 2 ? role : 2 * role - 2 + s) * 4 + h;
#pragma unroll 1
    for (int t = 0; t < T; ++t) {   // a token at a time (the registers: the weights are 32 of them)
        const uint8_t* st = skg_smem + t * TS;
        float dv[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint4 a0 = *reinterpret_cast<const uint4*>(st + skg::unit_off(P, 2 * k));
            const uint4 a1 = *reinterpret_cast<const uint4*>(st + skg::unit_off(P, 2 * k + 1));
            const uint4 b0 = wv[2 * k], b1 = wv[2 * k + 1];
            int sd = __dp4a((int) b0.x, (int) a0.x, 0);
            sd = __dp4a((int) b0.y, (int) a0.y, sd);
            sd = __dp4a((int) b0.z, (int) a0.z, sd);
            sd = __dp4a((int) b0.w, (int) a0.w, sd);
            sd = __dp4a((int) b1.x, (int) a1.x, sd);
            sd = __dp4a((int) b1.y, (int) a1.y, sd);
            sd = __dp4a((int) b1.z, (int) a1.z, sd);
            sd = __dp4a((int) b1.w, (int) a1.w, sd);
            dv[k] = (float) sd;
        }
        const float4 sc = *reinterpret_cast<const float4*>(st + 4096 + P * 16);
        float a = fmaf(sc.x, dv[0], 0.0f);
        a = fmaf(sc.y, dv[1], a);
        a = fmaf(sc.z, dv[2], a);
        a = fmaf(sc.w, dv[3], a);
        const float in = __shfl_up_sync(0xffffffffu, a, 16);
        if (cont) {
            a = fmaf(sc.x, dv[0], in);
            a = fmaf(sc.y, dv[1], a);
            a = fmaf(sc.z, dv[2], a);
            a = fmaf(sc.w, dv[3], a);
        }
        if (fin_lane) fr[t * 24] = a;
    }
    __syncthreads();   // the chains' sums are in
    // role 0's lane 4 t + r: row r, token t: h = chain(0, h) + .. + chain(5, h), then (h0 + h1) + (h2 + h3), the row scale
    const int t = lane >> 2;
    if (role == 0 && t < T && live) {
        const float* pw = fin + ((grp * 4 + r) * T + t) * 24;
        float hv[4];
#pragma unroll
        for (int hb = 0; hb < 4; ++hb) {
            float v = pw[hb];
#pragma unroll
            for (int qq = 1; qq < 6; ++qq) v += pw[qq * 4 + hb];
            hv[hb] = v;
        }
        float* y = (second ? y1 : y0) + (size_t) blockIdx.y * T * n_out;
        y[(size_t) t * n_out + row] = __fmul_rn((hv[0] + hv[1]) + (hv[2] + hv[3]), rscale);
    }
}
#ifndef SKG_G
#define SKG_G(T) 7
#endif
template <int T>
void launch_skg(const void* w0, float* y0, int n0, const void* w1, float* y1, int n1, const void* x, cudaStream_t s, int tiles = 1) {
    constexpr int G = SKG_G(T);
    constexpr int bytes = T * skg::kTS + 16 + G * 4 * T * 24 * 4;
    static_assert(bytes <= 96 * 1024, "the window and the chains' sums fit a CTA's shared memory");
    constexpr int kMaxDevices = 16;   // the attributes belong to the device's copy of the kernel
    static std::atomic<bool> done[kMaxDevices];
    int dev = 0;
    (void) cudaGetDevice(&dev);
    if (dev < 0 || dev >= kMaxDevices || !done[dev].load(std::memory_order_acquire)) {
        if (bytes > 48 * 1024) (void) cudaFuncSetAttribute(dense_skg_kernel<T, G>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        if (dev >= 0 && dev < kMaxDevices) done[dev].store(true, std::memory_order_release);
    }
    const int groups = (n0 + n1) / 4;
    dense_skg_kernel<T, G><<<dim3((unsigned) ((groups + G - 1) / G), (unsigned) tiles), dim3(128 * G), (size_t) bytes, s>>>(
        (const uint8_t*) w0, y0, n0, (const uint8_t*) w1, y1, n1, (const uint8_t*) x);
}
#endif  // BASALT_VOLTA

template <int T, int CH>
void launch_sk(int tiles, const void* w0, float* y0, int n0, const void* w1, float* y1, int n1, const void* x, cudaStream_t s) {
    launch_pdl(dense_sk_kernel<T, CH>, dim3((unsigned) ((n0 + n1) / kRowsPerCta), (unsigned) tiles), dim3(kRowsPerCta * 32), (size_t) 0,
               s, (const uint8_t*) w0, y0, n0, (const uint8_t*) w1, y1, n1, (const uint8_t*) x);
}

#ifdef BASALT_VOLTA
std::atomic<int> g_volta_mma_override{-1};   // -1: read BASALT_VOLTA_DSK_MMA env; 0/1: test override

bool volta_use_mma() noexcept {
    const int ov = g_volta_mma_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool from_env = [] { const char* e = std::getenv("BASALT_VOLTA_DSK_MMA"); return e && std::atoi(e) != 0; }();
    return from_env;
}
#endif

// tiles of eight columns in one launch, then the last tile of fewer (its own launch)
template <int CH>
void launch_ch(int ncols, const void* w0, float* y0, int n0, const void* w1, float* y1, int n1, const void* x, cudaStream_t s) {
    constexpr int NB = Chain<CH>::NB;
    // the tensor-core form past eight columns, the same bits; a projection of few rows keeps the tiles of eight up to 32
    // columns (its weights read in more CTAs).  The tile shapes are the fastest measured on the RTX 5090 at each width.
    const int rows = n0 + n1;
    const bool by128 = n0 % 128 == 0 && n1 % 128 == 0;
#ifdef BASALT_VOLTA
    // basalt-volta: sm_70 has no m16n8k32 / ldmatrix / cp.async, so dense_sk_mma_kernel runs on volta_compat's warp-shuffle
    // emulation there.  Verify windows of up to kVoltaTileMax columns (2 and 3 streams with MTP: 9 .. 24) take the tiles
    // of eight below in dense_skv_kernel / dense_skg_kernel instead, the same bits.  BASALT_VOLTA_DSK_MMA=1: the MMA form.
    constexpr int kVoltaTileMax = 32;
    const bool mma_ok = volta_use_mma() || ncols > kVoltaTileMax;
#else
    constexpr bool mma_ok = true;
#endif
    // The MMA path copies q8_1 blocks with cp16z. The smaller tiles need only four-byte alignment.
    if (mma_ok && ncols > kMmaWideFrom &&((uintptr_t) x & 15) == 0 && n0 % 64 == 0 && n1 % 64 == 0 && (rows > 2048 || ncols > 32)) {
        if (rows >= 4096 && by128) {
            if (ncols <= 32) launch_mma<CH, 128, 32, 4, 1, 4>(ncols, w0, y0, n0, w1, y1, n1, x, s);
            else launch_mma<CH, 128, 64, 4, 2, 2>(ncols, w0, y0, n0, w1, y1, n1, x, s);
        } else if (ncols <= 128) {
            launch_mma<CH, 32, 32, 2, 2, 4>(ncols, w0, y0, n0, w1, y1, n1, x, s);
        } else if (rows >= 2048 && by128) {
            launch_mma<CH, 128, 32, 4, 1, 4>(ncols, w0, y0, n0, w1, y1, n1, x, s);
        } else {
            launch_mma<CH, 64, 32, 2, 2, 4>(ncols, w0, y0, n0, w1, y1, n1, x, s);
        }
        return;
    }
#ifdef BASALT_VOLTA
    if constexpr (CH == 4) {   // basalt-volta: K = 2048 windows of three to eight columns in dense_skv_kernel, the same bits
        switch (ncols) {
            case 3: launch_skv<3, CH>(w0, y0, n0, w1, y1, n1, x, s); return;
            case 4: launch_skv<4, CH>(w0, y0, n0, w1, y1, n1, x, s); return;
            case 5: launch_skv<5, CH>(w0, y0, n0, w1, y1, n1, x, s); return;
            case 6: launch_skv<6, CH>(w0, y0, n0, w1, y1, n1, x, s); return;
            case 7: launch_skv<7, CH>(w0, y0, n0, w1, y1, n1, x, s); return;
            case 8: launch_skv<8, CH>(w0, y0, n0, w1, y1, n1, x, s); return;
            default: break;
        }
    }
    if constexpr (CH == 8) {   // basalt-volta: K = 4096 windows of one to eight columns in dense_skg_kernel, the same bits
        // (a projection of few rows fills few of its CTAs: the tile kernel there)
        if (rows >= 1024) switch (ncols) {
            case 1: launch_skg<1>(w0, y0, n0, w1, y1, n1, x, s); return;
            case 2: launch_skg<2>(w0, y0, n0, w1, y1, n1, x, s); return;
            case 3: launch_skg<3>(w0, y0, n0, w1, y1, n1, x, s); return;
            case 4: launch_skg<4>(w0, y0, n0, w1, y1, n1, x, s); return;
            case 5: launch_skg<5>(w0, y0, n0, w1, y1, n1, x, s); return;
            case 6: launch_skg<6>(w0, y0, n0, w1, y1, n1, x, s); return;
            case 7: launch_skg<7>(w0, y0, n0, w1, y1, n1, x, s); return;
            case 8: launch_skg<8>(w0, y0, n0, w1, y1, n1, x, s); return;
            default: break;
        }
    }
    if (ncols > 8) {   // basalt-volta: wider windows in tiles of eight (blockIdx.y), then the last tile of fewer
        const int full = ncols / 8, rest = ncols % 8;
        const size_t c0 = (size_t) full * 8;
        const void* xr = (const uint8_t*) x + c0 * NB * kQ81B;
        float* y0r = y0 + c0 * n0;
        float* y1r = y1 != nullptr ? y1 + c0 * n1 : nullptr;
        if constexpr (CH == 4) {
            launch_skv<8, CH>(w0, y0, n0, w1, y1, n1, x, s, full);
            switch (rest) {
                case 0: break;
                case 1: launch_sk<1, CH>(1, w0, y0r, n0, w1, y1r, n1, xr, s); break;
                case 2: launch_sk<2, CH>(1, w0, y0r, n0, w1, y1r, n1, xr, s); break;
                case 3: launch_skv<3, CH>(w0, y0r, n0, w1, y1r, n1, xr, s); break;
                case 4: launch_skv<4, CH>(w0, y0r, n0, w1, y1r, n1, xr, s); break;
                case 5: launch_skv<5, CH>(w0, y0r, n0, w1, y1r, n1, xr, s); break;
                case 6: launch_skv<6, CH>(w0, y0r, n0, w1, y1r, n1, xr, s); break;
                default: launch_skv<7, CH>(w0, y0r, n0, w1, y1r, n1, xr, s); break;
            }
            return;
        }
        if constexpr (CH == 8) {
            if (rows >= 1024) {
                launch_skg<8>(w0, y0, n0, w1, y1, n1, x, s, full);
                switch (rest) {
                    case 0: break;
                    case 1: launch_skg<1>(w0, y0r, n0, w1, y1r, n1, xr, s); break;
                    case 2: launch_skg<2>(w0, y0r, n0, w1, y1r, n1, xr, s); break;
                    case 3: launch_skg<3>(w0, y0r, n0, w1, y1r, n1, xr, s); break;
                    case 4: launch_skg<4>(w0, y0r, n0, w1, y1r, n1, xr, s); break;
                    case 5: launch_skg<5>(w0, y0r, n0, w1, y1r, n1, xr, s); break;
                    case 6: launch_skg<6>(w0, y0r, n0, w1, y1r, n1, xr, s); break;
                    default: launch_skg<7>(w0, y0r, n0, w1, y1r, n1, xr, s); break;
                }
                return;
            }
        }
    }
#endif
    const int full = ncols / 8, rest = ncols % 8;
    if (full > 0) launch_sk<8, CH>(full, w0, y0, n0, w1, y1, n1, x, s);
    if (rest == 0) return;
    const size_t c0 = (size_t) full * 8;
    const void* xr = (const uint8_t*) x + c0 * NB * kQ81B;
    float* y0r = y0 + c0 * n0;
    float* y1r = y1 != nullptr ? y1 + c0 * n1 : nullptr;
    switch (rest) {
        case 1: launch_sk<1, CH>(1, w0, y0r, n0, w1, y1r, n1, xr, s); break;
        case 2: launch_sk<2, CH>(1, w0, y0r, n0, w1, y1r, n1, xr, s); break;
        case 3: launch_sk<3, CH>(1, w0, y0r, n0, w1, y1r, n1, xr, s); break;
        case 4: launch_sk<4, CH>(1, w0, y0r, n0, w1, y1r, n1, xr, s); break;
        case 5: launch_sk<5, CH>(1, w0, y0r, n0, w1, y1r, n1, xr, s); break;
        case 6: launch_sk<6, CH>(1, w0, y0r, n0, w1, y1r, n1, xr, s); break;
        default: launch_sk<7, CH>(1, w0, y0r, n0, w1, y1r, n1, xr, s); break;
    }
}

}  // namespace

bool dense_sk_supported(int n_in, int ncols, int n_out0, int n_out1, const void* w0, const void* w1, const void* x) noexcept {
    return (n_in == 2048 || n_in == 4096) && ncols >= 1 && ncols <= 8 * 65535 && n_out0 % kRowsPerCta == 0 && (w1 == nullptr || n_out1 % kRowsPerCta == 0) &&
           ((uintptr_t) w0 & 15) == 0 && (w1 == nullptr || ((uintptr_t) w1 & 15) == 0) && ((uintptr_t) x & 3) == 0;
}

void dense_sk(const void* w0, float* y0, int n_out0, const void* w1, float* y1, int n_out1, const void* x_q8_1, int n_in, int ncols,
              void* stream) {
    const auto s = (cudaStream_t) stream;
    if (n_in == 2048) launch_ch<4>(ncols, w0, y0, n_out0, w1, y1, w1 ? n_out1 : 0, x_q8_1, s);
    else launch_ch<8>(ncols, w0, y0, n_out0, w1, y1, w1 ? n_out1 : 0, x_q8_1, s);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "dense_sk: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

// Test hook for tests/models/qwen4exp/kernels/dense_sk_parity.cpp (declared there, not in the header; no caller in the
// engine): the generic tile path alone, whatever launch_ch picks - dense_sk_kernel<8> over ncols / 8 tiles of eight
// (blockIdx.y), then one launch of the remaining 1..7 columns.  Every dispatch of dense_sk must match it bit for bit.
namespace {
template <int CH>
void launch_sk_reference(int ncols, const void* w0, float* y0, int n0, const void* w1, float* y1, int n1, const void* x, cudaStream_t s) {
    constexpr int NB = Chain<CH>::NB;
    const int full = ncols / 8, rest = ncols % 8;
    if (full > 0) launch_sk<8, CH>(full, w0, y0, n0, w1, y1, n1, x, s);
    if (rest == 0) return;
    const size_t c0 = (size_t) full * 8;
    const void* xr = (const uint8_t*) x + c0 * NB * kQ81B;
    float* y0r = y0 + c0 * n0;
    float* y1r = y1 != nullptr ? y1 + c0 * n1 : nullptr;
    switch (rest) {
        case 1: launch_sk<1, CH>(1, w0, y0r, n0, w1, y1r, n1, xr, s); break;
        case 2: launch_sk<2, CH>(1, w0, y0r, n0, w1, y1r, n1, xr, s); break;
        case 3: launch_sk<3, CH>(1, w0, y0r, n0, w1, y1r, n1, xr, s); break;
        case 4: launch_sk<4, CH>(1, w0, y0r, n0, w1, y1r, n1, xr, s); break;
        case 5: launch_sk<5, CH>(1, w0, y0r, n0, w1, y1r, n1, xr, s); break;
        case 6: launch_sk<6, CH>(1, w0, y0r, n0, w1, y1r, n1, xr, s); break;
        default: launch_sk<7, CH>(1, w0, y0r, n0, w1, y1r, n1, xr, s); break;
    }
}
}  // namespace

void dense_sk_reference(const void* w0, float* y0, int n_out0, const void* w1, float* y1, int n_out1, const void* x_q8_1, int n_in,
                        int ncols, void* stream) {
    const auto s = (cudaStream_t) stream;
    if (n_in == 2048) launch_sk_reference<4>(ncols, w0, y0, n_out0, w1, y1, w1 ? n_out1 : 0, x_q8_1, s);
    else launch_sk_reference<8>(ncols, w0, y0, n_out0, w1, y1, w1 ? n_out1 : 0, x_q8_1, s);
}

void dense_sk_set_volta_mma(int mode) noexcept {
#ifdef BASALT_VOLTA
    g_volta_mma_override.store(mode, std::memory_order_relaxed);
#else
    (void) mode;
#endif
}

}  // namespace basalt::kernels
