// volta/fp8_stage_volta.cuh - basalt-volta (sm_70) form of fp8_mma_compute_stage<Schedule>: SIMT fp32 with exact E4M3
// decode, falling back to the rolled HMMA path where the SIMT partials would not fit the kernel's register budget.
// Included by basalt/kernels/fp8_tma/fp8_gemm.cuh under BASALT_VOLTA, after fp8_mma_shared_byte (also uses common.cuh's
// ldmatrix_x4/x2, smem_addr and mma_fp8_e4m3 for the fallback).
//
// SIMT mapping, per warp and per 16-token MMA tile, lane = (g, q), g = lane/4, q = lane%4:
//   lane (g, q) accumulates the tile's tokens x rows {mr*8 + 2q, mr*8 + 2q + 1} over the K slice it owns (16-byte
//   logical segments g, g+8, ...), plain ld.shared through the stage swizzle; then a reduce-scatter over the three g
//   lane bits leaves lane (g, q) with tokens {g, g+8}: exactly the m16n8 C fragment, added into the accumulators.
// Numerics: each E4M3 value becomes an exact f32 (times 2^-8 via the f16 route; the 2^-16 product scale is removed
//   with one exact multiply at the end), so every product is the exact E4M3 x E4M3 product and every sum is an fp32
//   fma/add (non-ftz PTX). Only the add order differs from the tensor core's. E4M3 NaN codes (0x7f/0xff) decode as
//   +-480 (SATFINITE-quantized operands never hold them).
// Zero tokens: per tile, a warp-uniform ballot finds n = 1 + the last token with a nonzero byte in this stage and only
//   tokens 0..n-1 (rounded up to 1/2/4/8/16) are computed; the skipped products are all +-0, so results are unchanged.
//   Decode (1-2 real tokens of a 16-token tile) costs ~1/8 of the dense work.
#pragma once
#include <cstdint>
#include <cuda_fp16.h>

namespace basalt::kernels::fp8_tma::volta_fp8 {

__device__ __forceinline__ uint4 lds128(std::uint32_t a) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
    return v;
}
__device__ __forceinline__ std::uint32_t lds32(std::uint32_t a) {
    std::uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
    return v;
}
__device__ __forceinline__ float fma_rn(float a, float b, float c) {
    float d;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
    return d;
}
__device__ __forceinline__ float mul_rn(float a, float b) {
    float d;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}
__device__ __forceinline__ float add_rn(float a, float b) {
    float d;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}
// byte I of w as f32 bits: sign -> 31, exponent+mantissa (7 bits) -> 26..20.  Value = e4m3 value * 2^-120 (exact for
// normals and subnormals: E4M3 exponent field 0 lands on f32 exponent field 0, both without the implicit bit).
template <int I>
__device__ __forceinline__ float e4m3_raw(std::uint32_t w) {
    const std::uint32_t t = I == 3 ? w : (w << (24 - 8 * I));
    return __uint_as_float(static_cast<std::uint32_t>(static_cast<int>(t) >> 4) & 0x87f00000u);
}
template <int I>
__device__ __forceinline__ float e4m3_f32(std::uint32_t w) {  // the exact value (raw * 2^120)
    return mul_rn(e4m3_raw<I>(w), __uint_as_float(0x7b800000u));
}

#ifndef VOLTA_FP8_F16_DECODE
#define VOLTA_FP8_F16_DECODE 1
#endif
// The four E4M3 bytes of w as f32, each times kDecodeScale (exact). F16 route: E4M3's bits shifted into f16's fields
// are the value / 256 (normals and subnormals alike, NaN -> finite), and HADD2.F32 widens f16 to f32 exactly.
#if VOLTA_FP8_F16_DECODE
constexpr float kDecodeScale = 1.f / 256.f;
__device__ __forceinline__ void e4m3x4(std::uint32_t w, float (&f)[4]) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const std::uint32_t u = __byte_perm(w, 0u, j == 0 ? 0x1404 : 0x3424);  // bytes 2j, 2j+1 -> bits 8.., 24..
        const std::uint32_t r = (u & 0x80008000u) | ((u >> 1) & 0x3f803f80u);
        const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&r));
        f[2 * j] = v.x;
        f[2 * j + 1] = v.y;
    }
}
#else
constexpr float kDecodeScale = 1.f;
__device__ __forceinline__ void e4m3x4(std::uint32_t w, float (&f)[4]) {
    f[0] = e4m3_f32<0>(w);
    f[1] = e4m3_f32<1>(w);
    f[2] = e4m3_f32<2>(w);
    f[3] = e4m3_f32<3>(w);
}
#endif
constexpr float kUnscale = 1.f / (kDecodeScale * kDecodeScale);

// The current path (emulated ldmatrix + HMMA.884 mma_fp8_e4m3) with the k-step loop kept rolled: same instructions
// and add order per MMA as the original Serial pipeline, a fraction of the code size.
template <class Schedule>
__device__ __forceinline__ void compute_stage_hmma_rolled(const std::uint8_t* activation_stage,
                                                          const std::uint8_t* weight_stage,
                                                          float (&accumulators)[Schedule::kMmaTokens][Schedule::kMmaRows][4],
                                                          int warp, int lane) {
    constexpr int BK = Schedule::kBlockK;
    const int warp_token = warp / Schedule::kWarpsRows;
    const int warp_row = warp % Schedule::kWarpsRows;
    const int a_matrix = lane >> 3;
    const int a_row_offset = (lane & 7) + ((a_matrix & 1) << 3);
    const int a_column_byte = (a_matrix >> 1) * 16;
    const int b_row_offset = lane & 7;
    const int b_column_byte = ((lane >> 3) & 1) * 16;
#pragma unroll 1
    for (int k_step = 0; k_step < Schedule::kMmaK; ++k_step) {
        unsigned a_fragments[Schedule::kMmaTokens][4];
        unsigned b_fragments[Schedule::kMmaRows][2];
#pragma unroll
        for (int mma_token = 0; mma_token < Schedule::kMmaTokens; ++mma_token) {
            const int row = warp_token * Schedule::kWarpTokens + mma_token * 16 + a_row_offset;
            const int physical_byte = fp8_mma_shared_byte<Schedule>(row, k_step * 32 + a_column_byte);
            ldmatrix_x4(a_fragments[mma_token][0], a_fragments[mma_token][1], a_fragments[mma_token][2],
                        a_fragments[mma_token][3], smem_addr(activation_stage + row * BK + physical_byte));
        }
#pragma unroll
        for (int mma_row = 0; mma_row < Schedule::kMmaRows; ++mma_row) {
            const int row = warp_row * Schedule::kWarpRows + mma_row * 8 + b_row_offset;
            const int physical_byte = fp8_mma_shared_byte<Schedule>(row, k_step * 32 + b_column_byte);
            ldmatrix_x2(b_fragments[mma_row][0], b_fragments[mma_row][1], smem_addr(weight_stage + row * BK + physical_byte));
        }
#pragma unroll
        for (int mma_token = 0; mma_token < Schedule::kMmaTokens; ++mma_token)
#pragma unroll
            for (int mma_row = 0; mma_row < Schedule::kMmaRows; ++mma_row)
                mma_fp8_e4m3(accumulators[mma_token][mma_row][0], accumulators[mma_token][mma_row][1],
                             accumulators[mma_token][mma_row][2], accumulators[mma_token][mma_row][3],
                             a_fragments[mma_token][0], a_fragments[mma_token][1], a_fragments[mma_token][2],
                             a_fragments[mma_token][3], b_fragments[mma_row][0], b_fragments[mma_row][1]);
    }
}


// ---- SIMT stage ----------------------------------------------------------------------------------------------------
// Register budget of the kernel's launch bounds (Schedule::kThreads includes a TMA producer warp when present).
template <class Schedule>
inline constexpr int kRegisterBudget = [] {
    const int r = 65536 / (Schedule::kThreads * Schedule::kMinBlocksPerSm);
    return r > 255 ? 255 : r;
}();
// SIMT when K splits into 16-byte segments over the 8 g-lanes and the 16 x (2 * kMmaRows) partials fit (~48 / MMA row
// pair measured: 72 registers at kMmaRows 1, 205 at 4).
template <class Schedule>
inline constexpr bool kSimtStage =
    (Schedule::kBlockK % 128) == 0 && kRegisterBudget<Schedule> >= 48 * Schedule::kMmaRows + 48;

// One 16-token MMA tile (tokens token0 .. token0+15 of the stage); only its first N tokens can be nonzero.
template <class Schedule, int N>
__device__ __forceinline__ void simt_tile(std::uint32_t a_rows, std::uint32_t b_base, int token0, int row0, int g, int q,
                                          int lane, float (&accumulators)[Schedule::kMmaRows][4]) {
    constexpr int K = Schedule::kBlockK, MR = Schedule::kMmaRows;
    constexpr int SPL = K / 128;  // 16-byte K segments per lane: g, g+8, g+16, ...
    float part[N][2 * MR];
#pragma unroll
    for (int t = 0; t < N; ++t)
#pragma unroll
        for (int r = 0; r < 2 * MR; ++r) part[t][r] = 0.f;

    // Short bodies (N * kMmaRows <= 4, the decode case) take a whole 16-byte segment per iteration: one ld.shared.v4
    // per B row (the 4 B rows a warp instruction touches share banks, so 4 x ld.shared.u32 would cost 4 conflicted
    // wavefronts each). Longer bodies roll over 4-byte words: the fully unrolled stage is tens of KiB of SASS and
    // sm_70 runs it instruction-fetch bound.
    constexpr int WPI = N * MR <= 4 ? 4 : 1;  // K words per iteration
#pragma unroll (N * MR <= 2 ? 2 : 1)
    for (int it = 0; it < SPL * 4 / WPI; ++it) {
        const int lbyte = WPI == 4 ? (g + 8 * it) * 16 : (g + 8 * (it >> 2)) * 16 + 4 * (it & 3);
        std::uint32_t bw[2 * MR][WPI], aw[N][WPI];
#pragma unroll
        for (int r = 0; r < 2 * MR; ++r) {
            const int row = row0 + (r >> 1) * 8 + 2 * q + (r & 1);
            const std::uint32_t at = b_base + row * K + fp8_mma_shared_byte<Schedule>(row, lbyte);
            if constexpr (WPI == 4) {
                const uint4 v = lds128(at);
                bw[r][0] = v.x, bw[r][WPI > 1 ? 1 : 0] = v.y, bw[r][WPI > 2 ? 2 : 0] = v.z, bw[r][WPI - 1] = v.w;
            } else {
                bw[r][0] = lds32(at);
            }
        }
#pragma unroll
        for (int t = 0; t < N; ++t) {
            const std::uint32_t at = a_rows + t * K + fp8_mma_shared_byte<Schedule>(token0 + t, lbyte);
            if constexpr (WPI == 4) {
                const uint4 v = lds128(at);
                aw[t][0] = v.x, aw[t][WPI > 1 ? 1 : 0] = v.y, aw[t][WPI > 2 ? 2 : 0] = v.z, aw[t][WPI - 1] = v.w;
            } else {
                aw[t][0] = lds32(at);
            }
        }
#pragma unroll
        for (int w = 0; w < WPI; ++w) {
            float bf[2 * MR][4];
#pragma unroll
            for (int r = 0; r < 2 * MR; ++r) e4m3x4(bw[r][w], bf[r]);
#pragma unroll
            for (int t = 0; t < N; ++t) {
                float af[4];
                e4m3x4(aw[t][w], af);
#pragma unroll
                for (int r = 0; r < 2 * MR; ++r) {
                    float s = part[t][r];
                    s = fma_rn(af[0], bf[r][0], s);
                    s = fma_rn(af[1], bf[r][1], s);
                    s = fma_rn(af[2], bf[r][2], s);
                    s = fma_rn(af[3], bf[r][3], s);
                    part[t][r] = s;
                }
            }
        }
    }

    // Reduce-scatter over the g lane bits (lane bit 4 <-> token bit 2, bit 3 <-> bit 1, bit 2 <-> bit 0): slot 0 / 8 of
    // lane (g, q) ends with token g / g+8, the m16n8 C fragment. Slots >= N are zero and skipped at compile time.
#pragma unroll
    for (int level = 2; level >= 0; --level) {
        const bool hi = (lane >> (2 + level)) & 1;
#pragma unroll
        for (int lo = 0; lo < N; ++lo) {
            if (((lo & 7) >> level) != 0) continue;  // slot already retired
            constexpr int dummy = 0;
            const int hs = lo + (1 << level);
#pragma unroll
            for (int r = 0; r < 2 * MR; ++r) {
                const float vlo = part[lo][r];
                const float vhi = hs < N ? part[hs < N ? hs : dummy][r] : 0.f;
                part[lo][r] = add_rn(hi ? vhi : vlo, __shfl_xor_sync(0xffffffffu, hi ? vlo : vhi, 4 << level));
            }
        }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        if (8 * h >= N) continue;
#pragma unroll
        for (int mr = 0; mr < MR; ++mr) {
            accumulators[mr][2 * h] = fma_rn(part[8 * h][2 * mr], kUnscale, accumulators[mr][2 * h]);
            accumulators[mr][2 * h + 1] = fma_rn(part[8 * h][2 * mr + 1], kUnscale, accumulators[mr][2 * h + 1]);
        }
    }
}

// Drop-in for fp8_mma_compute_stage<Schedule>: same arguments, same accumulator (C fragment) layout.
// token_limit (optional, warp-uniform): the stage's activation rows >= token_limit are known to be zero (e.g. the
// caller's real token count); it replaces the zero test, which reads the whole activation tile. -1: test.
template <class Schedule>
__device__ __forceinline__ void compute_stage(const std::uint8_t* activation_stage, const std::uint8_t* weight_stage,
                                              float (&accumulators)[Schedule::kMmaTokens][Schedule::kMmaRows][4],
                                              int warp, int lane, int token_limit = -1) {
    if constexpr (!kSimtStage<Schedule>) {
        compute_stage_hmma_rolled<Schedule>(activation_stage, weight_stage, accumulators, warp, lane);
    } else {
        constexpr int K = Schedule::kBlockK;
        constexpr int TEST_SEGS = K / 32;  // two lanes per token test 16-byte segments
        const int warp_row = warp % Schedule::kWarpsRows;
        const int g = lane >> 2, q = lane & 3;
        const int row0 = warp_row * Schedule::kWarpRows;
        const std::uint32_t a_base = static_cast<std::uint32_t>(__cvta_generic_to_shared(activation_stage));
        const std::uint32_t b_base = static_cast<std::uint32_t>(__cvta_generic_to_shared(weight_stage));
#pragma unroll
        for (int mt = 0; mt < Schedule::kMmaTokens; ++mt) {
            const int token0 = warp / Schedule::kWarpsRows * Schedule::kWarpTokens + mt * 16;
            const std::uint32_t a_rows = a_base + token0 * K;
            int n;  // warp-uniform: tokens token0 .. token0 + n - 1 may be nonzero
            if (token_limit >= 0) {
                n = min(max(token_limit - token0, 0), 16);
            } else {  // 1 + the last token of this tile with a nonzero (not +-0) byte in this stage
                const int t = lane >> 1, piece = lane & 1;
                std::uint32_t o = 0;
#pragma unroll
                for (int s = 0; s < TEST_SEGS; ++s) {
                    const uint4 v =
                        lds128(a_rows + t * K + fp8_mma_shared_byte<Schedule>(token0 + t, (piece * TEST_SEGS + s) * 16));
                    o |= v.x | v.y | v.z | v.w;
                }
                const std::uint32_t live = __ballot_sync(0xffffffffu, (o & 0x7f7f7f7fu) != 0);
                n = (33 - __clz(live)) >> 1;  // live == 0 -> 0
            }
            float (&acc)[Schedule::kMmaRows][4] = accumulators[mt];
            if (n > 8)
                simt_tile<Schedule, 16>(a_rows, b_base, token0, row0, g, q, lane, acc);
            else if (n > 4)
                simt_tile<Schedule, 8>(a_rows, b_base, token0, row0, g, q, lane, acc);
            else if (n > 2)
                simt_tile<Schedule, 4>(a_rows, b_base, token0, row0, g, q, lane, acc);
            else if (n > 1)
                simt_tile<Schedule, 2>(a_rows, b_base, token0, row0, g, q, lane, acc);
            else if (n == 1)
                simt_tile<Schedule, 1>(a_rows, b_base, token0, row0, g, q, lane, acc);
            // n == 0: every product of this tile is +-0
        }
    }
}

}  // namespace basalt::kernels::fp8_tma::volta_fp8
