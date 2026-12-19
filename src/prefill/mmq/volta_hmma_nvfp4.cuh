#pragma once
#ifdef BASALT_VOLTA
// basalt-volta: the NVFP4 expert product of a prompt chunk on Volta's tensor cores (mma.sync.m8n8k4, f16 in, f32
// accumulate), with the weights pre-scaled: each E2M1 value (ggml's doubled integer, |w| <= 12) times its 16-value
// group's UE4M3 scale dA (as basalt's ggml_cuda_mmq_nvfp4_scale: half the UE4M3 value, 2^-10..224) is exact in f16
// (<= 6 significant bits, 2^-10..2688), and the activations are their q8_1 int8 values.  Every product is exact, so a
// q8_1 block (32 K values = two 16-value groups) accumulates in the tensor core and is folded once:
// sum = fma(dB, acc, sum).
//
// Exact mode: the dp4a MMQ (ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_dp4a_volta) folds a block as t = C0*dA0 (exact: a
// 15-bit integer times a 4-bit scale), u = fma(C1, dA1, t), sum = fma(dB, u, sum).  The tensor core's sum of the
// block's 32 pre-scaled products is t + C1*dA1 exactly - hence u - when every partial sum is a multiple of the smaller
// scale's unit 2^Emin below 2^24 units: products of group g are multiples of 2^Eg with |C_g dA_g| <= 16*12*128 M_g 2^Eg
// (dA_g = M_g 2^Eg, M_g < 16), so block_ok() checks 24576 (M0 2^(E0-Emin) + M1 2^(E1-Emin)) < 2^24 (scales within 5
// binades of each other always pass; all but <1e-6 of the Qwen4-35B-A3B checkpoint's expert blocks do).  A warp whose rows have a
// failing block computes that block's two groups in separate accumulators (each exact, < 2^19 units) and folds
// u = t + C1*dA1 rounded once - the same bits.  So every output has the bits of the MMQ kernel's whenever that kernel
// does not split a tile's K between blocks (stream-k fixup: mmq_splits; the dispatch keeps the MMQ then).
//
// Scaled mode (the default): no check - a failing block's sum is the tensor core's truncating accumulation of its exact
// products, and no stream-k fallback.  Where no block fails (nearly all) it has the exact mode's bits.
//
// Tile: kBM weight rows x kBN activation rows, K steps of 64 (one NVFP4 block a row, half a q8_1_mmq block), warps of
// (16 kMI) x (16 kNI).  Shared memory keeps K-chunks of 8 f16 values as 16-byte words, [chunk][row], so a fragment is
// one conflict-free LDS.128.  The weights' 36-byte blocks come in as coalesced words through a raw buffer two steps
// ahead; each step's staging of the next stage is spread between its mma.

#include <climits>
#include <cstdint>

namespace volta_hmma_nvfp4 {

#ifndef VHN_WARPS_M
#define VHN_WARPS_M 2
#endif
#ifndef VHN_WARPS
#define VHN_WARPS 8
#endif
#ifndef VHN_MI
#define VHN_MI 4
#endif
#ifndef VHN_NI
#define VHN_NI 2
#endif
#ifndef VHN_SKIP
#define VHN_SKIP 1
#endif
#ifndef VHN_LIM
#define VHN_LIM 682   // 24576 * 682 < 2^24
#endif
#ifndef VHN_SCALED_DEFAULT
#define VHN_SCALED_DEFAULT 1   // scaled mode is ~8% faster; on real weights both have the MMQ's bits (see the top)
#endif

constexpr bool kScaledDefault = VHN_SCALED_DEFAULT;
constexpr int kWarps = VHN_WARPS, kWarpsM = VHN_WARPS_M, kWarpsN = kWarps / kWarpsM, kMI = VHN_MI, kNI = VHN_NI;
constexpr int kBM = 16 * kMI * kWarpsM, kBN = 16 * kNI * kWarpsN, kBK = 64, kThreads = 32 * kWarps;
constexpr int kTPR = kThreads / kBM, kSPT = 4 / kTPR;   // weight conversion: threads a row, sub-blocks a thread
constexpr int kAPT = (kBN * 4 + kThreads - 1) / kThreads;   // activation staging: 16-value pieces a thread
constexpr int kRawWords = kBM * 9;                      // a step's weight blocks, 9 words a row
constexpr int kRPT = (kRawWords + kThreads - 1) / kThreads;
static_assert(kTPR >= 1 && kTPR * kBM == kThreads && kSPT * kTPR == 4 && kMI >= 2, "weight staging split");
static_assert(kAPT >= 1 && kBN % 16 == 0, "activation staging split");
constexpr int kChunks = kBK / 8;   // 16-byte K chunks a row per step

// shared memory, in 16-byte words
constexpr int kAWords  = kChunks * kBM;   // f16 pre-scaled weights [chunk][row]
constexpr int kBWords  = kChunks * kBN;   // f16 activations [chunk][row]
constexpr int kSFWords = kBM / 4;         // int: a row's failing blocks (bit b)
constexpr int kSBWords = 2 * kBN / 4;     // float dB [32-block][row]
constexpr int kStageWords = kAWords + kBWords + kSFWords + kSBWords;
constexpr int kRawBufWords = (kRawWords + 3) / 4;
constexpr int kIdsWords = kBN / 4;
constexpr int kSmemBytes = 16 * (2 * kStageWords + 2 * kRawBufWords + kIdsWords);

// a tile row's place in its chunk: bits 2 and 3 swapped, so neither the 16-byte stores nor a quarter-warp's fragment
// loads put two rows on one bank group (volta-revival's rs_perm)
static __device__ __forceinline__ int perm(const int r) { return (r & ~12) | ((r & 4) << 1) | ((r & 8) >> 1); }

static __device__ __forceinline__ void mma884(float (&c)[8], const uint32_t a0, const uint32_t a1, const uint32_t b0,
                                              const uint32_t b1) {
    asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
        "{%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// 8 E2M1 codes (byte j: value j low, value j+8 high) -> f16 high bytes: .x values j = 0..3, .y values j+8
static __device__ __forceinline__ uint2 hi_bytes(const uint32_t q4, const uint32_t t0, const uint32_t t1,
                                                 const uint32_t t2, const uint32_t t3) {
    const uint32_t sel = 0x32103210 | ((q4 & 0x88888888) >> 1);
    uint32_t tmp[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t lo = __byte_perm(t0, t1, q4 >> (16 * i));
        const uint32_t hi = __byte_perm(t2, t3, q4 >> (16 * i));
        tmp[i] = __byte_perm(lo, hi, sel >> (16 * i));
    }
    return make_uint2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}

// 4 f16 high bytes (values a..d) -> two f16x2 words {a,b}, {c,d}, each times the scale s (exact)
static __device__ __forceinline__ uint2 spread_scaled(const uint32_t h, const half2 s) {
    uint32_t lo = __byte_perm(h, 0, 0x1404), hi = __byte_perm(h, 0, 0x3424);
    half2 l = __hmul2(*(half2 *) &lo, s), u = __hmul2(*(half2 *) &hi, s);
    return make_uint2(*(uint32_t *) &l, *(uint32_t *) &u);
}

// 4 int8 -> two f16x2 of the same integers: 1024 + (x + 128) from the bits, less 1152
static __device__ __forceinline__ uint2 i8_to_f16(const uint32_t w) {
    const uint32_t u = w ^ 0x80808080u;
    uint32_t lo = __byte_perm(u, 0x64646464u, 0x4140), hi = __byte_perm(u, 0x64646464u, 0x4342);
    const half2 off = __halves2half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));   // 1152
    half2 l = __hsub2(*(half2 *) &lo, off), h = __hsub2(*(half2 *) &hi, off);
    return make_uint2(*(uint32_t *) &l, *(uint32_t *) &h);
}

// ggml_cuda_mmq_nvfp4_scale(x) as f16 (exact: 2^-10 .. 224, 4 significant bits)
static __device__ __forceinline__ half scale_f16(const uint32_t x) {
    const uint32_t v = x & 0x7F;
    if (v == 0 || v == 0x7F) return __ushort_as_half(0);
    const uint32_t e = v >> 3, m = v & 7;
    if (e == 0) return __float2half_rn((float) m * (1.0f / 1024.0f));
    return __ushort_as_half((unsigned short) (((e + 7) << 10) | (m << 7)));
}

// whether the tensor core sums a block of groups with scale bytes x0, x1 exactly (see the top)
static __host__ __device__ __forceinline__ bool block_ok(const uint32_t x0, const uint32_t x1) {
    const int v0 = x0 & 0x7F, v1 = x1 & 0x7F;
    if (v0 == 0 || v0 == 0x7F || v1 == 0 || v1 == 0x7F) return true;
    const int M0 = (v0 >= 8 ? 8 : 0) + (v0 & 7), E0 = v0 >> 3 > 1 ? v0 >> 3 : 1;
    const int M1 = (v1 >= 8 ? 8 : 0) + (v1 & 7), E1 = v1 >> 3 > 1 ? v1 >> 3 : 1;
    const int X = E0 >= E1 ? (M0 << (E0 - E1)) + M1 : (M1 << (E1 - E0)) + M0;
    return X <= VHN_LIM;
}

// grid: x = kBM-row weight tile, y = slot (expert, kBN-row activation tile) as mul_mat_q's compact grid
template <bool has_x_ptrs, bool exact>
__launch_bounds__(kThreads, 1)
static __global__ void kernel(const char * __restrict__ x, const int * __restrict__ y, const int32_t * __restrict__ ids_dst,
                              const int32_t * __restrict__ expert_bounds, float * __restrict__ dst, const int n_experts,
                              const int bpr, const int ncols_y, const int stride_col_dst, const int64_t stride_channel_x) {
    extern __shared__ uint4 smem[];
#define VHN_AS(st) (smem + (st) * kStageWords)
#define VHN_BS(st) (smem + (st) * kStageWords + kAWords)
#define VHN_SF(st) ((int *) (smem + (st) * kStageWords + kAWords + kBWords))
#define VHN_SB(st) ((float *) (smem + (st) * kStageWords + kAWords + kBWords + kSFWords))
#define VHN_RAW(b) ((uint32_t *) (smem + 2 * kStageWords + (b) * kRawBufWords))
    int * ids = (int *) (smem + 2 * kStageWords + 2 * kRawBufWords);

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    // the slot's expert and activation tile (mul_mat_q's compact grid: expert e starts at slot e + bounds[e]/kBN)
    const int slot = blockIdx.y;
    const int endb = lane < n_experts ? expert_bounds[lane + 1] : 0;
    const int expert = __popc(__ballot_sync(0xffffffff, lane < n_experts && slot > lane + endb / kBN));
    if (expert >= n_experts) return;
    const int first = expert_bounds[expert];
    const int jt = slot - expert - first / kBN;
    const int count = expert_bounds[expert + 1] - first - jt * kBN;   // activation rows in this tile (may exceed kBN)
    if (jt < 0 || count <= 0) return;
    const int row0 = first + jt * kBN;
    const int it = blockIdx.x;

    for (int j = tid; j < kBN && j < count; j += kThreads) ids[j] = ids_dst[row0 + j];

    const char * xe;
    if constexpr (has_x_ptrs) {
        xe = reinterpret_cast<const char * const *>(x)[expert];
    } else {
        xe = x + (size_t) expert * stride_channel_x * sizeof(block_nvfp4);
    }
    const int nk = bpr;   // K steps of one NVFP4 block

    // raw weight words: word q = tid + p kThreads of the step is word q % 9 of tile row q / 9
    const uint32_t * xw = (const uint32_t *) xe + (size_t) it * kBM * bpr * 9;
    uint32_t rr[kRPT];
    auto load_raw = [&](const int s) {
#pragma unroll
        for (int p = 0; p < kRPT; ++p)
            if (kRawWords % kThreads == 0 || p + 1 < kRPT || tid + p * kThreads < kRawWords) {
                const int q = tid + p * kThreads;   // recomputed: registers are short
                rr[p] = __ldg(xw + (q / 9) * bpr * 9 + q % 9 + s * 9);
            }
    };
    auto store_raw = [&](const int b) {
        uint32_t * r = VHN_RAW(b);
#pragma unroll
        for (int p = 0; p < kRPT; ++p)
            if (kRawWords % kThreads == 0 || p + 1 < kRPT || tid + p * kThreads < kRawWords) r[tid + p * kThreads] = rr[p];
    };

    // conversion roles: weights - row tid/kTPR, sub-blocks kSPT*wh ..; activations - row (tid + v kThreads)/4, values 16q..
    const int wr = tid / kTPR, wh = tid % kTPR;
    const uint8_t * ab = (const uint8_t *) y + (size_t) row0 * sizeof(block_q8_1_mmq);
    int aoff[kAPT];   // byte offsets from ab (int: registers are short)
#pragma unroll
    for (int v = 0; v < kAPT; ++v) aoff[v] = min((tid + v * kThreads) >> 2, count - 1) * (int) sizeof(block_q8_1_mmq);
    const int aq = tid & 3;
    const size_t a_kb_stride = (size_t) ncols_y * sizeof(block_q8_1_mmq);

    // the f16 high bytes of ggml's doubled E2M1 values (0 1 2 3 4 6 8 12 and negatives), four a word
    constexpr uint32_t t0 = 0x42403C00u, t1 = 0x4A484644u, t2 = 0xC2C0BC80u, t3 = 0xCAC8C6C4u;

    uint4 ra[kAPT] = {};   // raw activations: 16 int8
    float rs[kAPT] = {};   // activation scale (aq < 2)

    // weight sub-block kSPT*wh + u of the step in raw buffer rb -> stage st (and the row's flags, u == 0)
    auto conv_w = [&](const int st, const int rb, const int u) {
        const uint32_t * r = VHN_RAW(rb) + wr * 9;
        const int g = kSPT * wh + u;
        const uint32_t rd = r[0];
        const half sh = scale_f16((rd >> (8 * g)) & 0xFF);
        const half2 s2 = __halves2half2(sh, sh);
        const uint2 h0 = hi_bytes(r[1 + 2 * g], t0, t1, t2, t3), h1 = hi_bytes(r[2 + 2 * g], t0, t1, t2, t3);
        const uint2 a = spread_scaled(h0.x, s2), b = spread_scaled(h1.x, s2), c = spread_scaled(h0.y, s2),
                    d = spread_scaled(h1.y, s2);
        uint4 * As = VHN_AS(st);
        As[(2 * g + 0) * kBM + perm(wr)] = make_uint4(a.x, a.y, b.x, b.y);   // values 0..7
        As[(2 * g + 1) * kBM + perm(wr)] = make_uint4(c.x, c.y, d.x, d.y);   // values 8..15
        if constexpr (exact) {
            if (u == 0 && wh == 0) VHN_SF(st)[wr] = (block_ok(rd & 0xFF, (rd >> 8) & 0xFF) ? 0 : 1) |
                                                    (block_ok((rd >> 16) & 0xFF, rd >> 24) ? 0 : 2);
        }
    };
    auto store_a = [&](const int st, const int v) {
        if (kBN * 4 % kThreads != 0 && tid + v * kThreads >= kBN * 4) return;
        uint4 * Bs = VHN_BS(st); float * sB = VHN_SB(st);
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
    // half h of step s's staging: stage s+1 from raw buffer (s+1)&1 and the activation registers; then the next loads
    auto stage_half = [&](const int s, const int h) {
        const int st1 = (s + 1) & 1;
#pragma unroll
        for (int u = 0; u < kSPT; ++u)
            if ((kSPT == 1 ? 0 : u * 2 / kSPT) == h && s + 1 < nk) conv_w(st1, st1, u);
#pragma unroll
        for (int v = 0; v < kAPT; ++v)
            if ((kAPT == 1 ? 0 : v * 2 / kAPT) == h) {
                if (s + 1 < nk) store_a(st1, v);
                if (s + 2 < nk) load_a(s + 2, v);
            }
        if (h == 1) {
            if (s + 2 < nk) store_raw(s & 1);   // step s+2's words, loaded a step ago
            if (s + 3 < nk) load_raw(s + 3);
        }
    };

    // mma roles: warp tile (16 kMI) x (16 kNI); quad-pair qp computes the 8x8 blocks (16 mi + 8 qm, 16 ni + 8 qn)
    const int wm = warp % kWarpsM, wn = warp / kWarpsM;
    const int qp = (lane >> 2) & 3, hi = (lane >> 4) & 1, pos = (lane & 3) + 4 * hi;
    const int qm = qp & 1, qn = qp >> 1;
    const int a_row = wm * 16 * kMI + qm * 8 + pos;   // + 16 mi
    const int fa_row = perm(a_row);
    const int fb_row = perm(wn * 16 * kNI + qn * 8 + pos);   // + 16 ni
    const int c_row = wm * 16 * kMI + qm * 8 + (lane & 1) + 4 * hi;    // + 16 mi + (e & 2)
    const int c_col = wn * 16 * kNI + qn * 8 + 2 * ((lane >> 1) & 1);  // + 16 ni + (e & 1) + 4 (e >> 2)
    // a warp whose activation columns all lie past the tile's rows (an expert's last tile) skips the mma
    const bool active = !VHN_SKIP || wn * 16 * kNI < count;

    float sum[kMI][kNI][8];
#pragma unroll
    for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
        for (int ni = 0; ni < kNI; ++ni)
#pragma unroll
            for (int e = 0; e < 8; ++e) sum[mi][ni][e] = 0.0f;
    float acc[kMI][kNI][8];

    // the 32 values of block b
    auto mma_block = [&](const uint4 * As, const uint4 * Bs, const int b) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int kc = 4 * b + c;
            uint4 fa[kMI], fb[kNI];
#pragma unroll
            for (int i = 0; i < kMI; ++i) fa[i] = As[kc * kBM + fa_row + 16 * i];
#pragma unroll
            for (int i = 0; i < kNI; ++i) fb[i] = Bs[kc * kBN + fb_row + 16 * i];
#pragma unroll
            for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
                for (int ni = 0; ni < kNI; ++ni) {
                    if (c == 0) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) acc[mi][ni][e] = 0.0f;
                    }
                    mma884(acc[mi][ni], fa[mi].x, fa[mi].y, fb[ni].x, fb[ni].y);
                    mma884(acc[mi][ni], fa[mi].z, fa[mi].w, fb[ni].z, fb[ni].w);
                }
        }
    };
    // sum = fma(dB, u, sum)
    auto fold = [&](const float * sB, const int b) {
#pragma unroll
        for (int ni = 0; ni < kNI; ++ni)
#pragma unroll
            for (int cc = 0; cc < 2; ++cc) {
                const float2 dB = *(const float2 *) (sB + b * kBN + c_col + 16 * ni + 4 * cc);
#pragma unroll
                for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
                    for (int r2 = 0; r2 < 2; ++r2)
#pragma unroll
                        for (int c1 = 0; c1 < 2; ++c1) {
                            const int e = 4 * cc + 2 * r2 + c1;
                            sum[mi][ni][e] = __fmaf_rn(c1 ? dB.y : dB.x, acc[mi][ni][e], sum[mi][ni][e]);
                        }
            }
    };
    // block b group by group (each sum exact, in acc[0] and acc[1]), u = t + C1*dA1 rounded once: the bits of
    // fma(C1, dA1, t)
    auto split_block = [&](const uint4 * As, const uint4 * Bs, const float * sB, const int b) {
#pragma unroll 1
        for (int mi = 0; mi < kMI; ++mi) {
#pragma unroll
            for (int r = 0; r < 2; ++r)
#pragma unroll
                for (int ni = 0; ni < kNI; ++ni)
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc[r][ni][e] = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int kc = 4 * b + c;
                const uint4 fa = As[kc * kBM + fa_row + 16 * mi];
#pragma unroll
                for (int ni = 0; ni < kNI; ++ni) {
                    const uint4 fb = Bs[kc * kBN + fb_row + 16 * ni];
                    mma884(acc[c >> 1][ni], fa.x, fa.y, fb.x, fb.y);
                    mma884(acc[c >> 1][ni], fa.z, fa.w, fb.z, fb.w);
                }
            }
#pragma unroll
            for (int ni = 0; ni < kNI; ++ni)
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    const float2 dB = *(const float2 *) (sB + b * kBN + c_col + 16 * ni + 4 * cc);
#pragma unroll
                    for (int r2 = 0; r2 < 2; ++r2)
#pragma unroll
                        for (int c1 = 0; c1 < 2; ++c1) {
                            const int e = 4 * cc + 2 * r2 + c1;
                            const float u = __fadd_rn(acc[0][ni][e], acc[1][ni][e]);
#pragma unroll
                            for (int m2 = 0; m2 < kMI; ++m2)
                                if (m2 == mi) sum[m2][ni][e] = __fmaf_rn(c1 ? dB.y : dB.x, u, sum[m2][ni][e]);
                        }
                }
        }
    };
    auto fails = [&](const int st) -> int {   // bit b: a row of the warp's tile fails block b
        if constexpr (!exact) return 0;
        const int * sF = VHN_SF(st);
        int f = 0;
#pragma unroll
        for (int mi = 0; mi < kMI; ++mi) f |= sF[a_row + 16 * mi];
        return (__any_sync(0xffffffff, f & 1) ? 1 : 0) | (__any_sync(0xffffffff, f & 2) ? 2 : 0);
    };

    // prologue: raw(0) -> buffer 0, raw(1) in registers; stage 0; raw(1) -> buffer 1, raw(2) and act(1) in registers
    load_raw(0);
#pragma unroll
    for (int v = 0; v < kAPT; ++v) load_a(0, v);
    store_raw(0);
    if (nk > 1) load_raw(1);
    __syncthreads();
#pragma unroll
    for (int u = 0; u < kSPT; ++u) conv_w(0, 0, u);
#pragma unroll
    for (int v = 0; v < kAPT; ++v) {
        store_a(0, v);
        if (nk > 1) load_a(1, v);
    }
    if (nk > 1) store_raw(1);
    if (nk > 2) load_raw(2);
    __syncthreads();

    for (int s = 0; s < nk; ++s) {
        const int st = s & 1;
        const uint4 * As = VHN_AS(st); const uint4 * Bs = VHN_BS(st);
        const int fl = active ? fails(st) : 0;
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            if (fl & (1 << b)) {
                split_block(As, Bs, VHN_SB(st), b);
                stage_half(s, b);
            } else {
                if (active) mma_block(As, Bs, b);
                stage_half(s, b);   // while the tensor cores finish
                if (active) fold(VHN_SB(st), b);
            }
        }
        __syncthreads();
    }
#undef VHN_AS
#undef VHN_BS
#undef VHN_SF
#undef VHN_SB
#undef VHN_RAW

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

// Whether `kernel` covers the product: whole kBM-row weight tiles, whole NVFP4 blocks, per-expert activation rows (ids)
// and at most 32 experts (the slot search is one warp's ballot).
static inline bool covers(const int64_t nrows_x, const int64_t ncols_x, const int n_experts, const bool has_ids) {
    return has_ids && nrows_x % kBM == 0 && ncols_x % kBK == 0 && n_experts >= 1 && n_experts <= 32;
}

static inline int num_sms() {
    static const int nsm = [] { int dev = 0, v = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev); return v; }();
    return nsm;
}

// Whether the kernel beats the MMQ: its kBM x kBN tiles leave a small product's SMs idle (about half the SMs' worth
// of blocks and 32 activation rows an expert on average or more; below that the MMQ's 64-row tiles and stream-k win)
static inline bool worthwhile(const int64_t nrows_x, const int64_t total_rows, const int n_experts) {
    const int64_t blocks = nrows_x / kBM * (total_rows / kBN + n_experts / 2);
    return 2 * blocks >= num_sms() && total_rows >= 32 * (int64_t) n_experts;
}

// Whether mul_mat_q_case<NVFP4> splits a tile's K between blocks (stream-k with the fixup kernel), mirroring
// mul_mat_q_switch_J and launch_mul_mat_q_impl for basalt-volta's NVFP4 configs (nrows_x % 128 == 0: I = 64,
// J = 8 16 24 32 40 48 64).  Its sums then differ from the unsplit K order the exact kernel reproduces.
static inline bool mmq_splits(const int64_t nrows_x, const int64_t ncols_max, const int64_t ncols_opt, const int n_experts) {
    const int nsm = num_sms();
    if (nrows_x % 128 != 0) return true;   // the fallback configs: not mirrored
    static const int kJ[] = {8, 16, 24, 32, 40, 48, 64};
    int J = 0;
    int64_t best = INT64_MAX;
    for (const int j : kJ) {
        if (best <= 1) break;
        const int64_t nt = (ncols_opt + j - 1) / j;
        if (nt < best) { best = nt; J = j; }
    }
    const int64_t ntx = (ncols_max + J - 1) / J, nty = (nrows_x + 63) / 64;
    const int64_t ntiles = ntx * nty * n_experts, waves = (ntiles + nsm - 1) / nsm;
    const bool whole = 100 * ntiles / (nsm * waves) >= 90;
    return !whole && ntiles % nsm != 0;
}

static inline void launch(const char * x, const char * const * x_ptrs, const int * y, const int32_t * ids_dst,
                          const int32_t * expert_bounds, float * dst, const int64_t nrows_x, const int64_t ncols_x,
                          const int n_experts, const int64_t ncols_y, const int64_t stride_col_dst,
                          const int64_t stride_channel_x, const bool exact, cudaStream_t stream) {
    static bool raised[4] = {false, false, false, false};
    const int bpr = (int) (ncols_x / QK_NVFP4);
    const int64_t slots = ncols_y / kBN + n_experts;
    const dim3 grid((unsigned) (nrows_x / kBM), (unsigned) slots, 1);
    auto go = [&](auto k, const int i, const char * xa) {
        if (!raised[i]) { cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes); raised[i] = true; }
        k<<<grid, kThreads, kSmemBytes, stream>>>(xa, y, ids_dst, expert_bounds, dst, n_experts, bpr, (int) ncols_y,
                                                  (int) stride_col_dst, stride_channel_x);
    };
    if (x_ptrs != nullptr) {
        if (exact) go(kernel<true, true>, 0, (const char *) x_ptrs); else go(kernel<true, false>, 1, (const char *) x_ptrs);
    } else {
        if (exact) go(kernel<false, true>, 2, x); else go(kernel<false, false>, 3, x);
    }
}

}  // namespace volta_hmma_nvfp4
#endif  // BASALT_VOLTA
