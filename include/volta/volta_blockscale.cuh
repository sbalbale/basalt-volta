// volta_blockscale.cuh - basalt-volta: Blackwell (sm_120) block-scaled tensor-core MMA on Tesla V100 (sm_70).
//
// Emulates, warp-synchronously (all 32 lanes must be converged, as for the real mma.sync):
//   mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3   (NVFP4)
//   mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0   (MXFP4;
//       same math as kind::mxf4, scale_vec::2X)
//   mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.{e4m3,e5m2,e2m1}x{...}.f32.ue8m0
//
// Derived work / attribution
// --------------------------
// The method and several bit tricks are derived from volta-forever (https://github.com/nbald/volta-forever,
// Copyright 2026 Nicolas BALDECK, Apache License 2.0; see its LICENSE and NOTICE), docs/emulations.md sections 2, 6,
// 7, 8 and crates/vf-ptx/src/lower/scaled.rs:
//   * e2m1x8_halves(): the PRMT/LOP3 E2M1 -> f16x2 decode (LUT constants 0x3E3C3800 / 0x46444240, unpack selectors
//     0x1404 / 0x3424, sign selectors 0xC080 / 0xD090 / 0xE0A0 / 0xF0B0) is a direct transcription of
//     e2m1_all_halves().
//   * The numerics: exact f16 halves of every operand, per-block products on Volta's mma.m8n8k4 into zeroed f32
//     accumulators (exact for E2M1 block sums), scale_A * scale_B per block, wide (f64) accumulation, final f32
//     conversion with truncation toward zero for scale_vec::4X and round-to-nearest-even for 2X / 1X, 0x7fffffff for
//     a NaN scale; scale thread/byte selector semantics; UE4M3 / UE8M0 decode rules (byte 0 of UE8M0 = 2^-127, 0xff
//     NaN; UE4M3 ignores bit 7, 0x7f NaN).
// The lane mapping (which quad-pair computes which 8x8 block tile, the rotated operand fetch that needs one shuffle
// per register, the reduce-scatter and the 4-shuffle D / C permutation) and all CUDA C++ code here are new
// (basalt-volta, MIT). When this file ships in the MIT fork, keep this notice and add volta-forever's NOTICE text
// to THIRD_PARTY_LICENSES.
//
// Fragment layouts (PTX ISA), g = lane / 4, t = lane % 4:
//   k64 E2M1: a0 (row g,   k 8t..8t+7)  a1 (row g+8, same k)  a2 (row g, k 32+8t..)  a3 (row g+8, k 32+8t..)
//             b0 (col g, k 8t..8t+7)    b1 (col g, k 32+8t..);  nibble j of a register is k + j (low nibble first)
//   k32 8-bit: as k64 with 4t / 16+4t and bytes in place of nibbles.
//   C/D: c0, c1 (row g, cols 2t, 2t+1), c2, c3 (row g+8, cols 2t, 2t+1).
//   scale_A for row r: lane 4 * (r % 8) + 2 * thread_id_a + r / 8.  scale_B for col c: lane 4 * c + thread_id_b.
//   Scale bytes: 4X block b (k 16b..) -> byte b; 2X block b (k 32b..) -> byte byte_id + b; 1X -> byte byte_id.
//
// Volta mma.m8n8k4 (f32 accumulators): quad-pair q = lanes {4q..4q+3, 4q+16..4q+19} computes its own 8x8x4 product.
// A row / B column of a lane = (lane & 3) + 4 * (lane >> 4); accumulator i of a lane is
// (row (lane & 1) + (i & 2) + 4 * (lane >> 4), col (i & 4) + (lane & 2) + (i & 1)).
#pragma once
#if defined(BASALT_VOLTA) && defined(__CUDACC__)
#include <stdint.h>

#include "volta/volta_compat.cuh"

namespace volta {
namespace bs {

// ---- primitives ---------------------------------------------------------------------------------------------------
// cond ? a : b as one SEL. Opaque to the optimizer on purpose: a plain ?: on a lane-dependent condition next to a
// __shfl_sync gets turned into a divergent branch, and every shuffle then runs its slow WARPSYNC path.
__device__ __forceinline__ uint32_t vsel(int cond, uint32_t a, uint32_t b) {
    uint32_t r;
    asm("{\n\t.reg .pred p;\n\tsetp.ne.s32 p, %1, 0;\n\tselp.b32 %0, %2, %3, p;\n\t}" : "=r"(r) : "r"(cond), "r"(a), "r"(b));
    return r;
}
__device__ __forceinline__ float vself(int cond, float a, float b) {
    return __uint_as_float(vsel(cond, __float_as_uint(a), __float_as_uint(b)));
}
__device__ __forceinline__ void hmma884(float (&x)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(x[0]), "+f"(x[1]), "+f"(x[2]), "+f"(x[3]), "+f"(x[4]), "+f"(x[5]), "+f"(x[6]), "+f"(x[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// Eight E2M1 nibbles -> four exact f16x2: h[m] holds nibbles 2m (low half) and 2m+1.  [volta-forever]
__device__ __forceinline__ void e2m1x8_halves(uint32_t w, uint32_t (&h)[4]) {
    const uint32_t mag = w & 0x77777777u;
    const uint32_t m0 = __byte_perm(0x3E3C3800u, 0x46444240u, mag);
    const uint32_t m1 = __byte_perm(0x3E3C3800u, 0x46444240u, mag >> 16);
    const uint32_t se = w << 4;
    h[0] = __byte_perm(m0, 0, 0x1404) | (__byte_perm(se, w, 0xC080) & 0x80008000u);
    h[1] = __byte_perm(m0, 0, 0x3424) | (__byte_perm(se, w, 0xD090) & 0x80008000u);
    h[2] = __byte_perm(m1, 0, 0x1404) | (__byte_perm(se, w, 0xE0A0) & 0x80008000u);
    h[3] = __byte_perm(m1, 0, 0x3424) | (__byte_perm(se, w, 0xF0B0) & 0x80008000u);
}

// Operand types of kind::mxf8f6f4 (8-bit containers).
enum class F8 { E4M3, E5M2, E2M1 /* code in bits 5..2 of the byte */ };

// Two bytes (in bits 7:0 and 23:16 of `lo`, other bits zero) of E4M3 -> exact f16x2 (NaN 0x7f/0xff -> NaN).
__device__ __forceinline__ uint32_t e4m3x2_spread_halves(uint32_t lo) {
    // sign to bit 15, the seven magnitude bits to 13:7 (value / 256), then * 256 (exact: results are >= 2^-9).
    const uint32_t h = ((lo << 7) & 0x3f803f80u) | ((lo << 8) & 0x80008000u);
    uint32_t r;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(h), "r"(0x5c005c00u));
    const uint32_t nan = ((lo & 0x007f007fu) + 0x00010001u) & 0x00800080u;   // bit 7 / 23 iff magnitude 0x7f
    return r | (nan * 0xFCu);                                                 // exponent all ones, mantissa != 0
}
template <F8 T>
__device__ __forceinline__ void f8x4_halves(uint32_t w, uint32_t& lo, uint32_t& hi) {
    if constexpr (T == F8::E4M3) {
        lo = e4m3x2_spread_halves(__byte_perm(w, 0, 0x4140));
        hi = e4m3x2_spread_halves(__byte_perm(w, 0, 0x4342));
    } else if constexpr (T == F8::E5M2) {
        lo = __byte_perm(w, 0, 0x1404);
        hi = __byte_perm(w, 0, 0x3424);
    } else {
        const uint32_t n = (w >> 2) & 0x0F0F0F0Fu;
        const uint32_t u = n | (n >> 4);
        uint32_t h[4];
        e2m1x8_halves(__byte_perm(u, 0, 0x4420), h);
        lo = h[0];
        hi = h[1];
    }
}

// Two UE4M3 bytes (bits 6:0 and 22:16 of `lo`; bit 7 ignored) -> exact f16x2 (0x7f -> NaN).
__device__ __forceinline__ uint32_t ue4m3x2_halves(uint32_t lo) {
    const uint32_t m = lo & 0x007f007fu;
    uint32_t r;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(m << 7), "r"(0x5c005c00u));
    return r | (((m + 0x00010001u) & 0x00800080u) * 0xFCu);
}
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
// UE4M3 byte -> exact f32 (bit 7 ignored, 0x7f NaN).
__device__ __forceinline__ float ue4m3_f32(uint32_t byte) {
    const uint32_t m = byte & 0x7f;
    const float v = __half2float(__ushort_as_half((unsigned short) (m << 7))) * 256.0f;
    return m == 0x7f ? __int_as_float(0x7fffffff) : v;
}
// UE8M0 byte -> f64 2^(e-127) (byte 0 = 2^-127, 0xff NaN).
__device__ __forceinline__ double ue8m0_f64(uint32_t byte) {
    return byte == 0xff ? __longlong_as_double(0x7ff8000000000000ll)
                        : __longlong_as_double((long long) (byte + 896u) << 52);
}
// 2^(ea-127) * 2^(eb-127) as an f64 (exact; NaN if either byte is 0xff).
__device__ __forceinline__ double ue8m0x2_f64(uint32_t ea, uint32_t eb) {
    return (ea == 0xff || eb == 0xff) ? __longlong_as_double(0x7ff8000000000000ll)
                                      : __longlong_as_double((long long) (ea + eb + 769u) << 52);
}
__device__ __forceinline__ uint32_t byte_of(uint32_t w, int b) { return (w >> (8 * b)) & 0xff; }

// C (D layout) -> the reduced layout: lane holds (row (l&1) + 2*i1 + 4*(l>>4) + 8*((l>>3)&1), col 4*((l>>2)&1) +
// 2*((l>>1)&1) + i0) at index 2*i1 + i0.
__device__ __forceinline__ void c_to_red(int l, float c0, float c1, float c2, float c3, float (&cv)[4]) {
    const int L0 = l & 1, L1 = (l >> 1) & 1, L2 = (l >> 2) & 1, L3 = (l >> 3) & 1, L4 = l >> 4;
    const int t = 2 * L2 + L1;
    float r[2][2];
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
        const int src = 4 * (L0 + 2 * (L3 ^ kh) + 4 * L4) + t;
        const bool up = (L3 ^ kh) != 0;   // as a source: the reader's h
        r[kh][0] = __shfl_sync(kFull, vself(up, c2, c0), src);
        r[kh][1] = __shfl_sync(kFull, vself(up, c3, c1), src);
    }
    // r[kh] holds i1 = L3 ^ kh
    cv[0] = vself(L3, r[1][0], r[0][0]);
    cv[1] = vself(L3, r[1][1], r[0][1]);
    cv[2] = vself(L3, r[0][0], r[1][0]);
    cv[3] = vself(L3, r[0][1], r[1][1]);
}
// reduced layout (4 f32 bit patterns) -> D layout
__device__ __forceinline__ void red_to_d(int l, const uint32_t (&v)[4], float& d0, float& d1, float& d2, float& d3) {
    const int L3 = (l >> 3) & 1, g = l >> 2, t = l & 3;
    uint32_t x[2][2];
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
        const int h = kh ^ L3;   // as a reader: the tile row half this shuffle brings
        const int src = (g & 1) | ((t & 1) << 1) | ((t >> 1) << 2) | (h << 3) | ((g >> 2) << 4);
        const int i1 = L3 ^ kh;   // as a source
        x[kh][0] = __shfl_sync(kFull, vsel(i1, v[2], v[0]), src);
        x[kh][1] = __shfl_sync(kFull, vsel(i1, v[3], v[1]), src);
    }
    d0 = __uint_as_float(vsel(L3, x[1][0], x[0][0]));
    d1 = __uint_as_float(vsel(L3, x[1][1], x[0][1]));
    d2 = __uint_as_float(vsel(L3, x[0][0], x[1][0]));
    d3 = __uint_as_float(vsel(L3, x[0][1], x[1][1]));
}

// ---- NVFP4 (kind::mxf4nvf4, scale_vec::4X) split API ----------------------------------------------------------------
// For GEMM inner loops: decode + scale an A or B fragment once and reuse it for every MMA of the warp tile that shares
// it, and keep the accumulators in this file's "reduced" layout for the whole k loop (acc_to_d once at the end). The
// numerics are identical to mma_nvf4_4x (same per-instruction RZ rounding of C + the product), bit for bit.
// Reduced layout: acc[2*i1 + i0] is (row (l&1) + 2*i1 + 4*(l>>4) + 8*((l>>3)&1), col 4*((l>>2)&1) + 2*((l>>1)&1) + i0).
struct Fp4Frag {
    uint32_t h[2][2][4];   // [chain c][pass p][4 f16x2]: decoded E2M1 values times their UE4M3 scale
};
template <bool IS_A, int TID>
__device__ __forceinline__ void nvf4_prep(Fp4Frag& f, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3,
                                          uint32_t sf) {
    const int l = lane_id();
    const int L2 = (l >> 2) & 1, L3 = (l >> 3) & 1;
    const int rho = (l & 3) | ((l >> 4) << 2), t = l & 3;
    // A: row rho + 8*L3 (scale lane 4*rho + 2*tid + L3), B: col rho (scale lane 4*rho + tid)
    const uint32_t s = __shfl_sync(kFull, sf, IS_A ? 4 * rho + 2 * TID + L3 : 4 * rho + TID);
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        const uint32_t hs = ue4m3x2_halves(__byte_perm(s, 0, 0x4040u + (uint32_t) (2 * c + L2) * 0x101u));
        // A: (a0, a1) / (a2, a3) are rows g / g+8 of chain c; B: b0 / b1 (r0 / r1) is chain c
        const uint32_t lo = IS_A ? (c ? r2 : r0) : (c ? r1 : r0), hi = IS_A ? (c ? r3 : r1) : 0u;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const uint32_t send = IS_A ? vsel(p ^ (t & 1), hi, lo) : lo;
            const uint32_t w = __shfl_sync(kFull, send, 4 * rho + 2 * L2 + (p ^ L3));
            e2m1x8_halves(w, f.h[c][p]);
#pragma unroll
            for (int m = 0; m < 4; ++m) f.h[c][p][m] = hmul2(f.h[c][p][m], hs);
        }
    }
}
template <int TIDA = 0>
__device__ __forceinline__ void nvf4_prep_a(Fp4Frag& f, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t sfa) {
    nvf4_prep<true, TIDA>(f, a0, a1, a2, a3, sfa);
}
template <int TIDB = 0>
__device__ __forceinline__ void nvf4_prep_b(Fp4Frag& f, uint32_t b0, uint32_t b1, uint32_t sfb) {
    nvf4_prep<false, TIDB>(f, b0, b1, 0, 0, sfb);
}
// acc (reduced layout) = RZ(acc + A * B), NaN -> 0x7fffffff
__device__ __forceinline__ void nvf4_mma_red(float (&acc)[4], const Fp4Frag& A, const Fp4Frag& B) {
    const int L2 = (lane_id() >> 2) & 1;
    float x[2][8];
#pragma unroll
    for (int c = 0; c < 2; ++c) {
#pragma unroll
        for (int i = 0; i < 8; ++i) x[c][i] = 0.f;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            hmma884(x[c], A.h[c][p][0], A.h[c][p][1], B.h[c][p][0], B.h[c][p][1]);
            hmma884(x[c], A.h[c][p][2], A.h[c][p][3], B.h[c][p][2], B.h[c][p][3]);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float o0 = vself(L2, x[0][4 + i], x[0][i]), o1 = vself(L2, x[1][4 + i], x[1][i]);
        const float t0 = __shfl_xor_sync(kFull, vself(L2, x[0][i], x[0][4 + i]), 4);
        const float t1 = __shfl_xor_sync(kFull, vself(L2, x[1][i], x[1][4 + i]), 4);
        // four exact scaled block sums (multiples of 2^-20 below 2^29) add exactly in f64; then C, once
        const double s = (double) acc[i] + (((double) o0 + (double) t0) + ((double) o1 + (double) t1));
        acc[i] = (s != s) ? __uint_as_float(0x7fffffffu) : __double2float_rz(s);
    }
}
__device__ __forceinline__ void acc_from_d(float (&acc)[4], float c0, float c1, float c2, float c3) {
    c_to_red(lane_id(), c0, c1, c2, c3, acc);
}
__device__ __forceinline__ void acc_to_d(const float (&acc)[4], float& d0, float& d1, float& d2, float& d3) {
    const uint32_t v[4] = {__float_as_uint(acc[0]), __float_as_uint(acc[1]), __float_as_uint(acc[2]),
                           __float_as_uint(acc[3])};
    red_to_d(lane_id(), v, d0, d1, d2, d3);
}

// ---- kind::mxf4nvf4 / kind::mxf4, m16n8k64 ------------------------------------------------------------------------
// VEC = 4: scale_vec::4X, UE4M3 scales, truncation toward zero.  VEC = 2: scale_vec::2X, UE8M0 scales, RNE.
template <int VEC, int BIDA = 0, int TIDA = 0, int BIDB = 0, int TIDB = 0>
__device__ __forceinline__ void mma_fp4_bs(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1,
                                           uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, float c0, float c1,
                                           float c2, float c3, uint32_t sfa, uint32_t sfb) {
    static_assert(VEC == 4 || VEC == 2, "scale_vec::4X or ::2X");
    static_assert(TIDA >= 0 && TIDA <= 1 && TIDB >= 0 && TIDB <= 3, "thread_id selector");
    static_assert(VEC == 4 ? (BIDA == 0 && BIDB == 0) : ((BIDA == 0 || BIDA == 2) && (BIDB == 0 || BIDB == 2)),
                  "byte_id selector");
    const int l = lane_id();
    const int L0 = l & 1, L1 = (l >> 1) & 1, L2 = (l >> 2) & 1, L3 = (l >> 3) & 1, L4 = l >> 4;
    const int rho = (l & 3) | (L4 << 2);   // this lane's A row / B column in its quad-pair's 8x8 tile
    const int t = l & 3;

    // Quad-pair (h = L3, bb = L2): rows 8h.., k block 2c + bb of chain c (4X) / half bb of block c (2X).
    // 4X: each decoded operand is multiplied (exactly, in f16) by its UE4M3 scale -- e2m1 * ue4m3 has at most 6
    // significant bits and lies in [2^-10, 2688] -- so a quad-pair's block sum comes out of the tensor core already
    // times scale_A * scale_B and still exact (every term a multiple of sa*sb/4, fewer than 2^12 of those in all).
    uint32_t hsa[2] = {0, 0}, hsb[2] = {0, 0};
    if constexpr (VEC == 4) {
        const uint32_t sa = __shfl_sync(kFull, sfa, 4 * rho + 2 * TIDA + L3);   // row rho + 8*L3
        const uint32_t sb = __shfl_sync(kFull, sfb, 4 * rho + TIDB);            // col rho
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const uint32_t sel = 0x4040u + (uint32_t) (2 * c + L2) * 0x101u;   // byte 2c+L2 into bytes 0 and 2
            hsa[c] = ue4m3x2_halves(__byte_perm(sa, 0, sel));
            hsb[c] = ue4m3x2_halves(__byte_perm(sb, 0, sel));
        }
    }
    float x[2][8];
#pragma unroll
    for (int c = 0; c < 2; ++c) {
#pragma unroll
        for (int i = 0; i < 8; ++i) x[c][i] = 0.f;
        const uint32_t au = c ? a2 : a0, al = c ? a3 : a1, bw_src = c ? b1 : b0;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            // quad-pair h fetches its k-word pair p ^ h: every source lane then serves one register per shuffle
            const uint32_t send = vsel(p ^ (t & 1), al, au);
            const int src = 4 * rho + 2 * L2 + (p ^ L3);
            const uint32_t aw = __shfl_sync(kFull, send, src);
            const uint32_t bw = __shfl_sync(kFull, bw_src, src);
            uint32_t ah[4], bh[4];
            e2m1x8_halves(aw, ah);
            e2m1x8_halves(bw, bh);
            if constexpr (VEC == 4) {
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    ah[m] = hmul2(ah[m], hsa[c]);
                    bh[m] = hmul2(bh[m], hsb[c]);
                }
            }
            hmma884(x[c], ah[0], ah[1], bh[0], bh[1]);
            hmma884(x[c], ah[2], ah[3], bh[2], bh[3]);
        }
    }

    // Reduce-scatter with the other quad-pair of the same rows (lane ^ 4): keep cols 4*L2 + 2*L1 + {0,1}.
    float own[2][4], oth[2][4];
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            own[c][i] = vself(L2, x[c][4 + i], x[c][i]);
            oth[c][i] = __shfl_xor_sync(kFull, vself(L2, x[c][i], x[c][4 + i]), 4);
        }

    float cv[4];
    c_to_red(l, c0, c1, c2, c3, cv);

    uint32_t res[4];
    if constexpr (VEC == 4) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#ifdef VOLTA_BS_F32_TAIL
            // opt-in: f32 sums (RN) and a last add toward zero: not bit-exact (a few ulp on cancelling sums)
            const float s = __fadd_rz(cv[i], (own[0][i] + oth[0][i]) + (own[1][i] + oth[1][i]));
            res[i] = (s != s) ? 0x7fffffffu : __float_as_uint(s);
#else
            // four exact scaled block sums (multiples of 2^-20 below 2^29) add exactly in f64; then C, once
            const double blocks = ((double) own[0][i] + (double) oth[0][i]) + ((double) own[1][i] + (double) oth[1][i]);
            const double s = (double) cv[i] + blocks;
            res[i] = (s != s) ? 0x7fffffffu : __float_as_uint(__double2float_rz(s));
#endif
        }
    } else {
        // Scales: rows R(i1) = L0 + 2*i1 + 4*L4 + 8*L3, kept cols 4*L2 + 2*L1 + i0.
        const int r0 = L0 + 4 * L4;
        const uint32_t sa0 = __shfl_sync(kFull, sfa, 4 * r0 + 2 * TIDA + L3);
        const uint32_t sa1 = __shfl_sync(kFull, sfa, 4 * (r0 + 2) + 2 * TIDA + L3);
        const int col0 = 4 * L2 + 2 * L1;
        const uint32_t sb0 = __shfl_sync(kFull, sfb, 4 * col0 + TIDB);
        const uint32_t sb1 = __shfl_sync(kFull, sfb, 4 * (col0 + 1) + TIDB);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t sa = (i >> 1) ? sa1 : sa0, sb = (i & 1) ? sb1 : sb0;
            // both quad-pairs of chain c hold halves of block c: add them (exact), scale in f64 (exact)
            const double blocks =
                (double) (own[0][i] + oth[0][i]) * ue8m0x2_f64(byte_of(sa, BIDA), byte_of(sb, BIDB)) +
                (double) (own[1][i] + oth[1][i]) * ue8m0x2_f64(byte_of(sa, BIDA + 1), byte_of(sb, BIDB + 1));
            const double s = (double) cv[i] + blocks;
            res[i] = (s != s) ? 0x7fffffffu : __float_as_uint(__double2float_rn(s));
        }
    }
    red_to_d(l, res, d0, d1, d2, d3);
}

// ---- kind::mxf8f6f4, scale_vec::1X, m16n8k32, UE8M0 ---------------------------------------------------------------
// UNIT: both scales are the constant 0x7f (2^0) -- skips the scale shuffles (fp8_gemm.cu, sdsa.cu, fp8_tma).
// The E4M3/E5M2 sums are Volta's f32 tensor-core sums (not the sm_120 wide accumulator): see the parity report.
template <F8 TA, F8 TB, int BIDA = 0, int TIDA = 0, int BIDB = 0, int TIDB = 0, bool UNIT = false>
__device__ __forceinline__ void mma_fp8_bs(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1,
                                           uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, float c0, float c1,
                                           float c2, float c3, uint32_t sfa, uint32_t sfb) {
    static_assert(BIDA >= 0 && BIDA <= 3 && BIDB >= 0 && BIDB <= 3 && TIDA >= 0 && TIDA <= 1 && TIDB >= 0 &&
                      TIDB <= 3,
                  "selector");
    const int l = lane_id();
    const int L0 = l & 1, L1 = (l >> 1) & 1, L2 = (l >> 2) & 1, L3 = (l >> 3) & 1, L4 = l >> 4;
    const int rho = (l & 3) | (L4 << 2);
    const int q = (l >> 2) & 3, t = l & 3;

    // Quad-pair q: h = q >> 1 (rows 8h..), kh = q & 1 (k 16kh..); step s takes k-word t = (s + q) & 3, so a source
    // lane is read by one quad-pair per shuffle and sends it the one register it needs.
    float x[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = 0.f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int rq = (t - s) & 3;   // as a source: the reading quad-pair
        const uint32_t send_a = vsel(rq & 1, vsel(rq >> 1, a3, a2), vsel(rq >> 1, a1, a0));
        const uint32_t send_b = vsel(rq & 1, b1, b0);
        const int src = 4 * rho + ((s + q) & 3);
        const uint32_t aw = __shfl_sync(kFull, send_a, src);
        const uint32_t bw = __shfl_sync(kFull, send_b, src);
        uint32_t alo, ahi, blo, bhi;
        f8x4_halves<TA>(aw, alo, ahi);
        f8x4_halves<TB>(bw, blo, bhi);
        hmma884(x, alo, ahi, blo, bhi);
    }

    float cv[4];
    c_to_red(l, c0, c1, c2, c3, cv);

    uint32_t sa0 = 0, sa1 = 0, sb0 = 0, sb1 = 0;
    if constexpr (!UNIT) {
        const int r0 = L0 + 4 * L4, col0 = 4 * L2 + 2 * L1;
        sa0 = __shfl_sync(kFull, sfa, 4 * r0 + 2 * TIDA + L3);
        sa1 = __shfl_sync(kFull, sfa, 4 * (r0 + 2) + 2 * TIDA + L3);
        sb0 = __shfl_sync(kFull, sfb, 4 * col0 + TIDB);
        sb1 = __shfl_sync(kFull, sfb, 4 * (col0 + 1) + TIDB);
    }
    uint32_t res[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float mine = vself(L2, x[4 + i], x[i]);
        const float other = __shfl_xor_sync(kFull, vself(L2, x[i], x[4 + i]), 4);
        double s = (double) mine + (double) other;
        if constexpr (!UNIT)
            s *= ue8m0x2_f64(byte_of((i >> 1) ? sa1 : sa0, BIDA), byte_of((i & 1) ? sb1 : sb0, BIDB));
        s += (double) cv[i];
        const float f = __double2float_rn(s);
        res[i] = (s != s) ? 0x7fffffffu : __float_as_uint(f);
    }
    red_to_d(l, res, d0, d1, d2, d3);
}

}  // namespace bs

// ---- drop-in forms for the rewriter (Basalt's operand order: c in/out, a[4], b0, b1, sfa, sfb) ----------------------
// mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3
template <int BIDA = 0, int TIDA = 0, int BIDB = 0, int TIDB = 0>
__device__ __forceinline__ void mma_nvf4_4x(float& c0, float& c1, float& c2, float& c3, uint32_t a0, uint32_t a1,
                                            uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, uint32_t sfa,
                                            uint32_t sfb) {
    static_assert(BIDA == 0 && BIDB == 0, "scale_vec::4X has byte_id 0 only");
    bs::Fp4Frag A, B;
    bs::nvf4_prep_a<TIDA>(A, a0, a1, a2, a3, sfa);
    bs::nvf4_prep_b<TIDB>(B, b0, b1, sfb);
    float acc[4];
    bs::acc_from_d(acc, c0, c1, c2, c3);
    bs::nvf4_mma_red(acc, A, B);
    bs::acc_to_d(acc, c0, c1, c2, c3);
}
// mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 (= kind::mxf4)
template <int BIDA = 0, int TIDA = 0, int BIDB = 0, int TIDB = 0>
__device__ __forceinline__ void mma_mxf4_2x(float& c0, float& c1, float& c2, float& c3, uint32_t a0, uint32_t a1,
                                            uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, uint32_t sfa,
                                            uint32_t sfb) {
    bs::mma_fp4_bs<2, BIDA, TIDA, BIDB, TIDB>(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, sfa, sfb);
}
// mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.<TA>.<TB>.f32.ue8m0
template <bs::F8 TA, bs::F8 TB, int BIDA = 0, int TIDA = 0, int BIDB = 0, int TIDB = 0>
__device__ __forceinline__ void mma_mxf8_1x(float& c0, float& c1, float& c2, float& c3, uint32_t a0, uint32_t a1,
                                            uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, uint32_t sfa,
                                            uint32_t sfb) {
    bs::mma_fp8_bs<TA, TB, BIDA, TIDA, BIDB, TIDB, false>(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, sfa,
                                                          sfb);
}
// the same with both scales the constant 0x7f (UE8M0 2^0): no scale shuffles
template <bs::F8 TA, bs::F8 TB>
__device__ __forceinline__ void mma_mxf8_1x_unit(float& c0, float& c1, float& c2, float& c3, uint32_t a0, uint32_t a1,
                                                 uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    bs::mma_fp8_bs<TA, TB, 0, 0, 0, 0, true>(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, 0x7f, 0x7f);
}

}  // namespace volta
#endif
