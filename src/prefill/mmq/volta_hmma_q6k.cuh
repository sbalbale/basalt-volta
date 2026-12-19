#pragma once
#ifdef BASALT_VOLTA
// basalt-volta: the Q6_K expert product of a prompt chunk on Volta's tensor cores (mma.sync.m8n8k4, f16 in, f32
// accumulate), bit for bit the dp4a MMQ (ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_dp4a_volta with
// ggml_cuda_mmq_load_tiles_q6_K).  The weights' codes minus 32 (-32..31) and the activations' q8_1 int8 values are
// exact in f16 and so are their products (|p| <= 4064); a 16-value group's sum (|C| < 2^16 at every partial sum) is an
// integer fp32 holds exactly whatever the tensor core's order or rounding, so each group's tensor-core sum is the
// MMQ's int32 C.  Each 32-value q8_1 block then folds as the compiled MMQ does: t = C1*dA1, u = fma(C0, dA0, t),
// sum = fma(dB, u, sum), with dA = float(d) * sub-scale (the tile loader's) and the blocks in K order from 0 - the MMQ's
// bits whenever it does not split a tile's K between blocks (stream-k fixup: the dispatch keeps the MMQ then).
//
// Tile: kBM weight rows x kBN activation rows, K steps of 64 (a quarter of a Q6_K block, two q8_1 blocks), warps of
// (16 kMI) x (16 kNI).  Shared memory keeps K-chunks of 8 f16 values as 16-byte words, [chunk][row] (as
// volta_hmma_nvfp4.cuh).  A weight row's step is two threads, each 32 codes (32 bytes of ql and of qh at 2-byte
// alignment: nine words funnel-shifted) and two sub-scales, loaded a step ahead in registers.  A q8_1 block is done
// 16 rows (mi) at a time, its two groups in separate accumulators, the activation fragments of the block in registers.

#include <cstdint>

namespace volta_hmma_q6k {

#ifndef VHQ_WARPS_M
#define VHQ_WARPS_M 2
#endif
#ifndef VHQ_WARPS
#define VHQ_WARPS 8
#endif
#ifndef VHQ_MI
#define VHQ_MI 4
#endif
#ifndef VHQ_NI
#define VHQ_NI 2
#endif

constexpr int kWarps = VHQ_WARPS, kWarpsM = VHQ_WARPS_M, kWarpsN = kWarps / kWarpsM, kMI = VHQ_MI, kNI = VHQ_NI;
constexpr int kBM = 16 * kMI * kWarpsM, kBN = 16 * kNI * kWarpsN, kBK = 64, kThreads = 32 * kWarps;
constexpr int kAPT = (kBN * 4 + kThreads - 1) / kThreads;   // activation staging: 16-value pieces a thread
constexpr int kQ6Bytes = 210;                                // block_q6_K
static_assert(2 * kBM == kThreads, "two threads a weight row");
static_assert(kAPT >= 1 && kBN % 16 == 0, "activation staging split");
constexpr int kChunks = kBK / 8;

// shared memory, in 16-byte words
constexpr int kAWords  = kChunks * kBM;   // f16 codes [chunk][row]
constexpr int kBWords  = kChunks * kBN;   // f16 activations [chunk][row]
constexpr int kSAWords = 4 * kBM / 4;     // float dA [group][row]
constexpr int kSBWords = 2 * kBN / 4;     // float dB [32-block][row]
constexpr int kStageWords = kAWords + kBWords + kSAWords + kSBWords;
constexpr int kIdsWords = kBN / 4;
constexpr int kSmemBytes = 16 * (2 * kStageWords + kIdsWords);

static __device__ __forceinline__ int perm(const int r) { return (r & ~12) | ((r & 4) << 1) | ((r & 8) >> 1); }

static __device__ __forceinline__ void mma884(float (&c)[8], const uint32_t a0, const uint32_t a1, const uint32_t b0,
                                              const uint32_t b1) {
    asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
        "{%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
static __device__ __forceinline__ void mma884_0(float (&c)[8], const uint32_t a0, const uint32_t a1, const uint32_t b0,
                                                const uint32_t b1) {
    const float z = 0.0f;
    asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
        "{%12,%12,%12,%12,%12,%12,%12,%12};"
        : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3]), "=f"(c[4]), "=f"(c[5]), "=f"(c[6]), "=f"(c[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1), "f"(z));
}

// 4 int8 -> two f16x2 of the same integers: 1024 + (x + 128) from the bits, less 1152
static __device__ __forceinline__ uint2 i8_to_f16(const uint32_t w) {
    const uint32_t u = w ^ 0x80808080u;
    uint32_t lo = __byte_perm(u, 0x64646464u, 0x4140), hi = __byte_perm(u, 0x64646464u, 0x4342);
    const half2 off = __halves2half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));   // 1152
    half2 l = __hsub2(*(half2 *) &lo, off), h = __hsub2(*(half2 *) &hi, off);
    return make_uint2(*(uint32_t *) &l, *(uint32_t *) &h);
}
// 4 6-bit codes 0..63 -> two f16x2 of code - 32: 1024 + code from the bits, less 1056
static __device__ __forceinline__ uint2 c6_to_f16(const uint32_t c) {
    uint32_t lo = __byte_perm(c, 0x64646464u, 0x4140), hi = __byte_perm(c, 0x64646464u, 0x4342);
    const half2 off = __halves2half2(__ushort_as_half(0x6420), __ushort_as_half(0x6420));   // 1056
    half2 l = __hsub2(*(half2 *) &lo, off), h = __hsub2(*(half2 *) &hi, off);
    return make_uint2(*(uint32_t *) &l, *(uint32_t *) &h);
}

// grid: x = kBM-row weight tile, y = slot (expert, kBN-row activation tile) as mul_mat_q's compact grid
template <bool has_x_ptrs>
__launch_bounds__(kThreads, 1)
static __global__ void kernel(const char * __restrict__ x, const int * __restrict__ y, const int32_t * __restrict__ ids_dst,
                              const int32_t * __restrict__ expert_bounds, float * __restrict__ dst, const int n_experts,
                              const int bpr, const int ncols_y, const int stride_col_dst, const int64_t stride_channel_x) {
    extern __shared__ uint4 smem[];
#define VHQ_AS(st) (smem + (st) * kStageWords)
#define VHQ_BS(st) (smem + (st) * kStageWords + kAWords)
#define VHQ_SA(st) ((float *) (smem + (st) * kStageWords + kAWords + kBWords))
#define VHQ_SB(st) ((float *) (smem + (st) * kStageWords + kAWords + kBWords + kSAWords))
    int * ids = (int *) (smem + 2 * kStageWords);

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    const int slot = blockIdx.y;
    const int endb = lane < n_experts ? expert_bounds[lane + 1] : 0;
    const int expert = __popc(__ballot_sync(0xffffffff, lane < n_experts && slot > lane + endb / kBN));
    if (expert >= n_experts) return;
    const int first = expert_bounds[expert];
    const int jt = slot - expert - first / kBN;
    const int count = expert_bounds[expert + 1] - first - jt * kBN;
    if (jt < 0 || count <= 0) return;
    const int row0 = first + jt * kBN;
    const int it = blockIdx.x;

    for (int j = tid; j < kBN && j < count; j += kThreads) ids[j] = ids_dst[row0 + j];

    const char * xe;
    if constexpr (has_x_ptrs) {
        xe = reinterpret_cast<const char * const *>(x)[expert];
    } else {
        xe = x + (size_t) expert * stride_channel_x * kQ6Bytes;
    }
    const int nk = bpr * 4;   // K steps: four a Q6_K block

    // weight roles: row wr, half wh of the step (values 32 wh .. 32 wh + 31: quarter q = 2 (s & 1) + wh of half
    // (s & 3) / 2 of block s / 4)
    const int wr = tid >> 1, wh = tid & 1;
    const char * xrow = xe + (size_t) (it * kBM + wr) * bpr * kQ6Bytes;
    uint32_t rl[9], rh[9];   // ql and qh words (2-byte aligned regions read as nine words)
    uint32_t rsc;            // the two sub-scales (low 16 bits), d (high 16 bits)
    uint32_t rsel;           // byte_perm selector for the region's alignment
    auto load_w = [&](const int s) {
        const char * b = xrow + (size_t) (s >> 2) * kQ6Bytes;
        const int n = (s >> 1) & 1, q = 2 * (s & 1) + wh;
        const uintptr_t pl = (uintptr_t) (b + 64 * n + 32 * wh), ph = (uintptr_t) (b + 128 + 32 * n);
        const uint32_t * wl = (const uint32_t *) (pl & ~(uintptr_t) 3), * whp = (const uint32_t *) (ph & ~(uintptr_t) 3);
#pragma unroll
        for (int i = 0; i < 9; ++i) { rl[i] = __ldg(wl + i); rh[i] = __ldg(whp + i); }
        rsel = (pl & 2) ? 0x5432 : 0x3210;   // ql and qh regions share the block's alignment
        const uint16_t sc = __ldg((const uint16_t *) (b + 192 + 8 * n + 2 * q));
        const uint16_t d = __ldg((const uint16_t *) (b + 208));
        rsc = (uint32_t) sc | ((uint32_t) d << 16);
    };
    auto conv_w = [&](const int st, const int s) {
        const int q = 2 * (s & 1) + wh;
        uint4 * As = VHQ_AS(st);
#pragma unroll
        for (int c = 0; c < 4; ++c) {   // chunk 4 wh + c: values 8c .. 8c + 7 of the thread's 32
            uint32_t v[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int i = 2 * c + h;
                const uint32_t l = __byte_perm(rl[i], rl[i + 1], rsel), hh = __byte_perm(rh[i], rh[i + 1], rsel);
                const uint32_t lq = (s & 1) ? (l >> 4) & 0x0F0F0F0F : l & 0x0F0F0F0F;
                v[h] = lq | (((hh >> (2 * q)) << 4) & 0x30303030);
            }
            const uint2 a = c6_to_f16(v[0]), b = c6_to_f16(v[1]);
            As[(4 * wh + c) * kBM + perm(wr)] = make_uint4(a.x, a.y, b.x, b.y);
        }
        const float d = __half2float(__ushort_as_half((unsigned short) (rsc >> 16)));
        float * sA = VHQ_SA(st);
        sA[(2 * wh + 0) * kBM + wr] = d * (float) (int8_t) (rsc & 0xFF);
        sA[(2 * wh + 1) * kBM + wr] = d * (float) (int8_t) ((rsc >> 8) & 0xFF);
    };

    // activations (as volta_hmma_nvfp4.cuh): row (tid + v kThreads)/4, values 16 aq ..
    const uint8_t * ab = (const uint8_t *) y + (size_t) row0 * sizeof(block_q8_1_mmq);
    int aoff[kAPT];
#pragma unroll
    for (int v = 0; v < kAPT; ++v) aoff[v] = min((tid + v * kThreads) >> 2, count - 1) * (int) sizeof(block_q8_1_mmq);
    const int aq = tid & 3;
    const size_t a_kb_stride = (size_t) ncols_y * sizeof(block_q8_1_mmq);
    uint4 ra[kAPT] = {};
    float rs[kAPT] = {};
    auto store_a = [&](const int st, const int v) {
        if (kBN * 4 % kThreads != 0 && tid + v * kThreads >= kBN * 4) return;
        uint4 * Bs = VHQ_BS(st); float * sB = VHQ_SB(st);
        const int ar = (tid + v * kThreads) >> 2;
        const uint2 a0 = i8_to_f16(ra[v].x), a1 = i8_to_f16(ra[v].y), a2 = i8_to_f16(ra[v].z), a3 = i8_to_f16(ra[v].w);
        Bs[(2 * aq + 0) * kBN + perm(ar)] = make_uint4(a0.x, a0.y, a1.x, a1.y);
        Bs[(2 * aq + 1) * kBN + perm(ar)] = make_uint4(a2.x, a2.y, a3.x, a3.y);
        if (aq < 2) sB[aq * kBN + ar] = rs[v];
    };
    auto load_a = [&](const int s, const int v) {
        if (kBN * 4 % kThreads != 0 && tid + v * kThreads >= kBN * 4) return;
        const uint8_t * a = ab + aoff[v] + (size_t) (s >> 1) * a_kb_stride;
        ra[v] = __ldg((const uint4 *) (a + 16 + 64 * (s & 1) + 16 * aq));
        if (aq < 2) rs[v] = __ldg((const float *) a + 2 * (s & 1) + aq);
    };

    // mma roles (as volta_hmma_nvfp4.cuh)
    const int wm = warp % kWarpsM, wn = warp / kWarpsM;
    const int qp = (lane >> 2) & 3, hi = (lane >> 4) & 1, pos = (lane & 3) + 4 * hi;
    const int qm = qp & 1, qn = qp >> 1;
    const int fa_row = perm(wm * 16 * kMI + qm * 8 + pos);        // + 16 mi (perm keeps bits 0, 1, 4+)
    const int fb_row = perm(wn * 16 * kNI + qn * 8 + pos);        // + 16 ni
    const int c_row = wm * 16 * kMI + qm * 8 + (lane & 1) + 4 * hi;    // + 16 mi + (e & 2)
    const int c_col = wn * 16 * kNI + qn * 8 + 2 * ((lane >> 1) & 1);  // + 16 ni + (e & 1) + 4 (e >> 2)
    const bool active = wn * 16 * kNI < count;

    float sum[kMI][kNI][8];
#pragma unroll
    for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
        for (int ni = 0; ni < kNI; ++ni)
#pragma unroll
            for (int e = 0; e < 8; ++e) sum[mi][ni][e] = 0.0f;

    // q8_1 block b of the stage: 16 rows at a time, group 0 (chunks 4b, 4b+1) and group 1 (4b+2, 4b+3) apart
    auto block = [&](const uint4 * As, const uint4 * Bs, const float * sA, const float * sB, const int b) {
        uint4 fb[4][kNI];
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
            for (int ni = 0; ni < kNI; ++ni) fb[c][ni] = Bs[(4 * b + c) * kBN + fb_row + 16 * ni];
        float2 dB[kNI][2];
#pragma unroll
        for (int ni = 0; ni < kNI; ++ni)
#pragma unroll
            for (int cc = 0; cc < 2; ++cc) dB[ni][cc] = *(const float2 *) (sB + b * kBN + c_col + 16 * ni + 4 * cc);
#pragma unroll
        for (int mi = 0; mi < kMI; ++mi) {
            float acc[2][kNI][8];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint4 fa = As[(4 * b + c) * kBM + fa_row + 16 * mi];
#pragma unroll
                for (int ni = 0; ni < kNI; ++ni) {
                    if (c % 2 == 0) mma884_0(acc[c >> 1][ni], fa.x, fa.y, fb[c][ni].x, fb[c][ni].y);
                    else mma884(acc[c >> 1][ni], fa.x, fa.y, fb[c][ni].x, fb[c][ni].y);
                    mma884(acc[c >> 1][ni], fa.z, fa.w, fb[c][ni].z, fb[c][ni].w);
                }
            }
            const int r = c_row + 16 * mi;
            const float a00 = sA[(2 * b) * kBM + r], a01 = sA[(2 * b) * kBM + r + 2];
            const float a10 = sA[(2 * b + 1) * kBM + r], a11 = sA[(2 * b + 1) * kBM + r + 2];
#pragma unroll
            for (int ni = 0; ni < kNI; ++ni)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float dA0 = (e & 2) ? a01 : a00, dA1 = (e & 2) ? a11 : a10;
                    const float2 db = dB[ni][e >> 2];
                    const float t = __fmul_rn(acc[1][ni][e], dA1);
                    const float u = __fmaf_rn(acc[0][ni][e], dA0, t);
                    sum[mi][ni][e] = __fmaf_rn((e & 1) ? db.y : db.x, u, sum[mi][ni][e]);
                }
        }
    };

    // prologue: stage 0 from step 0's loads; step 1's in registers
    load_w(0);
#pragma unroll
    for (int v = 0; v < kAPT; ++v) load_a(0, v);
    conv_w(0, 0);
#pragma unroll
    for (int v = 0; v < kAPT; ++v) store_a(0, v);
    if (nk > 1) {
        load_w(1);
#pragma unroll
        for (int v = 0; v < kAPT; ++v) load_a(1, v);
    }
    __syncthreads();

    for (int s = 0; s < nk; ++s) {
        const int st = s & 1;
        const uint4 * As = VHQ_AS(st); const uint4 * Bs = VHQ_BS(st);
        if (active) block(As, Bs, VHQ_SA(st), VHQ_SB(st), 0);
        if (s + 1 < nk) {   // stage s+1 from the registers, then step s+2's loads
            conv_w(st ^ 1, s + 1);
#pragma unroll
            for (int v = 0; v < kAPT; ++v) store_a(st ^ 1, v);
            if (s + 2 < nk) {
                load_w(s + 2);
#pragma unroll
                for (int v = 0; v < kAPT; ++v) load_a(s + 2, v);
            }
        }
        if (active) block(As, Bs, VHQ_SA(st), VHQ_SB(st), 1);
        __syncthreads();
    }
#undef VHQ_AS
#undef VHQ_BS
#undef VHQ_SA
#undef VHQ_SB

    const int ncnt = min(count, kBN);
    float * d = dst + it * kBM;
#pragma unroll
    for (int ni = 0; ni < kNI; ++ni)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int c = c_col + 16 * ni + (e & 1) + 4 * (e >> 2);
            if (c < ncnt) {
                const int64_t o = (int64_t) ids[c] * stride_col_dst;
#pragma unroll
                for (int mi = 0; mi < kMI; ++mi) d[o + c_row + 16 * mi + (e & 2)] = sum[mi][ni][e];
            }
        }
}

// Whether `kernel` covers the product: whole kBM-row weight tiles, whole Q6_K blocks, per-expert activation rows (ids)
// and at most 32 experts (the slot search is one warp's ballot).
static inline bool covers(const int64_t nrows_x, const int64_t ncols_x, const int n_experts, const bool has_ids) {
    return has_ids && nrows_x % kBM == 0 && ncols_x % 256 == 0 && n_experts >= 1 && n_experts <= 32;
}

static inline int num_sms() {
    static const int nsm = [] { int dev = 0, v = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev); return v; }();
    return nsm;
}

// Whether the kernel beats the MMQ (as volta_hmma_nvfp4::worthwhile)
static inline bool worthwhile(const int64_t nrows_x, const int64_t total_rows, const int n_experts) {
    const int64_t blocks = nrows_x / kBM * (total_rows / kBN + n_experts / 2);
    return 2 * blocks >= num_sms() && total_rows >= 32 * (int64_t) n_experts;
}

static inline void launch(const char * x, const char * const * x_ptrs, const int * y, const int32_t * ids_dst,
                          const int32_t * expert_bounds, float * dst, const int64_t nrows_x, const int64_t ncols_x,
                          const int n_experts, const int64_t ncols_y, const int64_t stride_col_dst,
                          const int64_t stride_channel_x, cudaStream_t stream) {
    static bool raised[2] = {false, false};
    const int bpr = (int) (ncols_x / 256);
    const int64_t slots = ncols_y / kBN + n_experts;
    const dim3 grid((unsigned) (nrows_x / kBM), (unsigned) slots, 1);
    auto go = [&](auto k, const int i, const char * xa) {
        if (!raised[i]) { cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes); raised[i] = true; }
        k<<<grid, kThreads, kSmemBytes, stream>>>(xa, y, ids_dst, expert_bounds, dst, n_experts, bpr, (int) ncols_y,
                                                  (int) stride_col_dst, stride_channel_x);
    };
    if (x_ptrs != nullptr) go(kernel<true>, 0, (const char *) x_ptrs);
    else go(kernel<false>, 1, x);
}

}  // namespace volta_hmma_q6k
#endif  // BASALT_VOLTA
