// volta_hmma.cuh - basalt-volta: native Volta tensor-core (HMMA.884, mma.sync.m8n8k4) forms of the sm_80 mma
// shapes that volta_compat.cuh emulates with shuffles + scalar FMA. Same signatures as volta_compat.cuh (namespace
// volta_hmma here so both can be tested side by side; to swap in, replace the bodies in volta::).
//
// Requires volta_compat.cuh first (for volta::lane_id and the bf16 fallback).
//
// Mapping (one m16n8k16 = four m8n8k4 instructions; each of the 4 quad-pairs computes an 8x8 tile, half of it redundant):
//   lane L = (g, t), g = L/4, t = L%4, h = L/16. Quad-pair p = g%4.
//   m8n8k4 A row position r = t + 4h  -> real A row  g + 8*(t/2)           (the lane's own rows: no row shuffle needed)
//   m8n8k4 B col position r = t + 4h  -> real B col  (t&1) + 4*(t/2) + 2h
//   m8n8k4 f32 D: lane holds rows {X, X+2} (X = (t&1)+4h) x cols {2(t/2)+0/1, 2(t/2)+4+0/1}; with the row/col maps above,
//   d0..d3 (t even) or d4..d7 (t odd) are exactly the m16n8k16 C/D fragment (g,2t),(g,2t+1),(g+8,2t),(g+8,2t+1).
//   So C goes in as the accumulator directly and D comes out with 4 selects; no output shuffles.
//   Instruction s (0..3) uses k = {2s, 2s+1, 2(s^1)+8, 2(s^1)+9}: per instruction 2 shuffles for A, 2 for B.
// Numerics: f16 x f16 products are exact; the sum is done by the tensor core in f32 (Volta aligns/truncates inside the
// k4 dot, so results can differ from the FMA emulation by a few f32 ulps of sum|a*b|, same class as Ampere's HMMA).
#pragma once
#if defined(BASALT_VOLTA) && defined(__CUDACC__)
#include <cuda_fp16.h>
#include <stdint.h>

namespace volta_hmma {

constexpr unsigned kFull = 0xffffffffu;

__device__ __forceinline__ int lane_id() {
    unsigned l;
    asm("mov.u32 %0, %%laneid;" : "=r"(l));
    return (int) l;
}

// lane-dependent select as one PTX selp. A C ?: on a lane bit lets the compiler split the whole function into two
// branches on that bit, and mma.sync in divergent branches deadlocks the warp (seen: the first version hung).
__device__ __forceinline__ uint32_t sel(uint32_t c, uint32_t a, uint32_t b) {  // c ? a : b
    uint32_t r;
    asm("{.reg .pred p; setp.ne.u32 p, %3, 0; selp.b32 %0, %1, %2, p;}" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
__device__ __forceinline__ float self(uint32_t c, float a, float b) {
    return __uint_as_float(sel(c, __float_as_uint(a), __float_as_uint(b)));
}

// one m8n8k4 f32-accumulate HMMA (four independent 8x8x4 products, one per quad-pair)
__device__ __forceinline__ void hmma884(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
        "{%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// ---- mma.m16n8k16 f16 x f16 -> f32 ---------------------------------------------------------------------------------
__device__ __forceinline__ void mma_16816_f16_hmma(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1,
                                                   uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, float c0,
                                                   float c1, float c2, float c3) {
    const int l = lane_id(), t = l & 3, h = l >> 4;
    const uint32_t odd = t & 1, hi = t >> 1;
    const int qb = l & ~3;                                     // lane (g, 0)
    const int nb = ((t & 1) + 4 * (t >> 1) + 2 * h) * 4;       // lane (n, 0), n = this lane's B column
    // source side: in instruction s, lane (g,s) gives a0 then a1 and lane (g,s^1) gives a3 then a2
    const uint32_t P = sel(odd, a3, a0), Q = sel(odd, a0, a3), R = sel(odd, a2, a1), S = sel(odd, a1, a2);
    float acc[8] = {c0, c1, c2, c3, c0, c1, c2, c3};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int sp = s ^ 1;
        const uint32_t x1 = __shfl_sync(kFull, (s & 1) ? Q : P, qb + (s ^ (int) hi));
        const uint32_t x2 = __shfl_sync(kFull, (s & 1) ? S : R, qb + (sp ^ (int) hi));
        const uint32_t y0 = __shfl_sync(kFull, b0, nb + s);
        const uint32_t y1 = __shfl_sync(kFull, b1, nb + sp);
        hmma884(acc, sel(hi, x2, x1), sel(hi, x1, x2), y0, y1);
    }
    d0 = self(odd, acc[4], acc[0]);
    d1 = self(odd, acc[5], acc[1]);
    d2 = self(odd, acc[6], acc[2]);
    d3 = self(odd, acc[7], acc[3]);
}

template <bool BF16>
__device__ __forceinline__ void mma_16816_f32(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, float c0, float c1,
                                              float c2, float c3) {
    if constexpr (BF16) {
        // bf16 has no exact f16 HMMA form (see report): keep the FMA emulation
        ::volta::mma_16816_f32_emu<true>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
    } else {
        mma_16816_f16_hmma(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
    }
}

// f16 accumulators: computed with an f32 accumulator and rounded once, as the emulation does
template <class R>
__device__ __forceinline__ void mma_16816_f16acc(R& d0, R& d1, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1, uint32_t c0, uint32_t c1) {
    const __half2 hc0 = *(const __half2*) &c0, hc1 = *(const __half2*) &c1;
    const float2 f0 = __half22float2(hc0), f1 = __half22float2(hc1);
    float e0, e1, e2, e3;
    mma_16816_f16_hmma(e0, e1, e2, e3, a0, a1, a2, a3, b0, b1, f0.x, f0.y, f1.x, f1.y);
    const __half2 x = __floats2half2_rn(e0, e1), y = __floats2half2_rn(e2, e3);
    d0 = *(const uint32_t*) &x;
    d1 = *(const uint32_t*) &y;
}

// ---- E4M3 -> f16 (exact): bytes 2j, 2j+1 of v to the low/high half. The E4M3 bit pattern shifted into f16's field
// positions is the value / 256 for normals and subnormals alike (both formats have the implicit-bit rule at exponent 0),
// so one HMUL2 by 256 (exact) rebiases. NaN (S.1111.111) -> f16 NaN; it becomes +-1.875/256 before the OR.
template <int J>
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t v) {
    const uint32_t u = __byte_perm(v, 0u, J == 0 ? 0x1404 : 0x3424);  // byte 2J -> bits 8..15, byte 2J+1 -> 24..31
    const uint32_t m = (u >> 1) & 0x3f803f80u;                         // exponent+mantissa at f16 positions
    const uint32_t nan = (m + 0x00800080u) & 0x40004000u;              // set iff the 7 bits were all ones
    const uint32_t r = (u & 0x80008000u) | m | nan;
    const __half2 x = __hmul2(*(const __half2*) &r, __half2(__ushort_as_half(0x5c00), __ushort_as_half(0x5c00)));
    return *(const uint32_t*) &x;
}

// ---- mma.m16n8k32 E4M3 x E4M3 -> f32 (layout: a0 (g,4t..), a1 (g+8,4t..), a2 (g,4t+16..), a3 (g+8,4t+16..);
// b0 (k 4t.., col g), b1 (k 4t+16.., col g)). Eight m8n8k4: each source register is one k-chunk of 4.
__device__ __forceinline__ void mma_16832_e4m3_f32(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1,
                                                   uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, float c0,
                                                   float c1, float c2, float c3) {
    const int l = lane_id(), t = l & 3, h = l >> 4;
    const uint32_t odd = t & 1, hi = t >> 1;
    const int qb = l & ~3;
    const int nb = ((t & 1) + 4 * (t >> 1) + 2 * h) * 4;
    // chunk pair (u0 even, u1 = u0+1): shuffle X gives a(lo row) from even lanes / a(hi row) from odd, Y the reverse
    const uint32_t X0 = sel(odd, a1, a0), Y0 = sel(odd, a0, a1), X1 = sel(odd, a3, a2), Y1 = sel(odd, a2, a3);
    float acc[8] = {c0, c1, c2, c3, c0, c1, c2, c3};
#pragma unroll
    for (int grp = 0; grp < 2; ++grp) {
#pragma unroll
        for (int u0 = 0; u0 < 4; u0 += 2) {
            const int u1 = u0 + 1;
            const uint32_t x = __shfl_sync(kFull, grp ? X1 : X0, qb + (u0 ^ (int) hi));
            const uint32_t y = __shfl_sync(kFull, grp ? Y1 : Y0, qb + (u1 ^ (int) hi));
            const uint32_t bb0 = __shfl_sync(kFull, grp ? b1 : b0, nb + u0);
            const uint32_t bb1 = __shfl_sync(kFull, grp ? b1 : b0, nb + u1);
            const uint32_t A0 = sel(hi, y, x), A1 = sel(hi, x, y);  // chunk u0, chunk u1
            hmma884(acc, e4m3x2_to_f16x2<0>(A0), e4m3x2_to_f16x2<1>(A0), e4m3x2_to_f16x2<0>(bb0), e4m3x2_to_f16x2<1>(bb0));
            hmma884(acc, e4m3x2_to_f16x2<0>(A1), e4m3x2_to_f16x2<1>(A1), e4m3x2_to_f16x2<0>(bb1), e4m3x2_to_f16x2<1>(bb1));
        }
    }
    d0 = self(odd, acc[4], acc[0]);
    d1 = self(odd, acc[5], acc[1]);
    d2 = self(odd, acc[6], acc[2]);
    d3 = self(odd, acc[7], acc[3]);
}

}  // namespace volta_hmma
#endif
