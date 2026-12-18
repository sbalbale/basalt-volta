// src/volta/volta_compat.cuh - basalt-volta: software forms of the sm_75+/sm_80+ warp instructions Basalt's kernels
// write as inline PTX, for Tesla V100 (sm_70). tools/volta/rewrite_asm.py replaces each such asm statement with a call
// here. These forms are for correctness first: each one gives the instruction's result (integer forms exactly, the
// f16/bf16/tf32 products with FP32 sums in a fixed order), and the hot kernels get hand-written Volta versions later.
//
// Fragment layouts follow the PTX ISA (mma.m16n8k16 / m16n8k32 / m16n8k8, ldmatrix.m8n8): g = lane / 4, t = lane % 4.
#pragma once
#if defined(BASALT_VOLTA) && defined(__CUDACC__)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <cstdio>

namespace volta {

constexpr unsigned kFull = 0xffffffffu;

// the lane within the warp (threadIdx.x & 31 is wrong when blockDim.x is not a multiple of 32, e.g. dim3(16, 8))
__device__ __forceinline__ int lane_id() {
    unsigned l;
    asm("mov.u32 %0, %%laneid;" : "=r"(l));
    return (int) l;
}

// an instruction with no Volta form yet: stop the kernel with the place to port
static __device__ __noinline__ void unported(const char* file, int line) {
    printf("basalt-volta: unported instruction at %s:%d\n", file, line);
    __trap();
}

// ---- shared-memory access by 32-bit shared address ----------------------------------------------------------------
__device__ __forceinline__ uint32_t lds32(uint32_t a) {
    uint32_t v;
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(a));
    return v;
}
__device__ __forceinline__ uint16_t lds16(uint32_t a) {
    uint16_t v;
    asm volatile("ld.shared.b16 %0, [%1];" : "=h"(v) : "r"(a));
    return v;
}
__device__ __forceinline__ uint32_t saddr(uint32_t a) { return a; }
// a 64-bit value is a generic address unless it is already a shared-window offset (a size_t from __cvta_generic_to_shared)
__device__ __forceinline__ uint32_t saddr(uint64_t a) {
    return __isShared((const void*) a) ? (uint32_t) __cvta_generic_to_shared((const void*) a) : (uint32_t) a;
}
__device__ __forceinline__ uint32_t saddr(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }

// ---- cp.async: a synchronous copy. commit/wait are no-ops: the data is in shared memory when the call returns, and the
// kernels' own __syncthreads after the wait still orders it for the other threads.
__device__ __forceinline__ void cp_async(uint32_t dst, const void* src, int bytes, int src_bytes) {
    // dst and src are aligned to `bytes` by the instruction's own contract
    if (bytes == 16) {
        uint4 v = make_uint4(0, 0, 0, 0);
        if (src_bytes >= 16) {
            v = *(const uint4*) src;
        } else if (src_bytes > 0) {
            const uint8_t* s = (const uint8_t*) src;
            alignas(16) uint8_t b[16] = {};
            for (int i = 0; i < src_bytes; ++i) b[i] = s[i];
            v = *(const uint4*) b;
        }
        asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
    } else if (bytes == 8) {
        uint2 v = make_uint2(0, 0);
        if (src_bytes >= 8) {
            v = *(const uint2*) src;
        } else if (src_bytes > 0) {
            const uint8_t* s = (const uint8_t*) src;
            alignas(8) uint8_t b[8] = {};
            for (int i = 0; i < src_bytes; ++i) b[i] = s[i];
            v = *(const uint2*) b;
        }
        asm volatile("st.shared.v2.u32 [%0], {%1,%2};" ::"r"(dst), "r"(v.x), "r"(v.y) : "memory");
    } else {
        uint32_t v = 0;
        if (src_bytes >= 4) {
            v = *(const uint32_t*) src;
        } else if (src_bytes > 0) {
            const uint8_t* s = (const uint8_t*) src;
            for (int i = 0; i < src_bytes; ++i) v |= (uint32_t) s[i] << (8 * i);
        }
        asm volatile("st.shared.u32 [%0], %1;" ::"r"(dst), "r"(v) : "memory");
    }
}
template <class D, class S>
__device__ __forceinline__ void cp_async(D dst, S src, int bytes) {
    cp_async(saddr(dst), (const void*) src, bytes, bytes);
}
template <class D, class S, class Z>
__device__ __forceinline__ void cp_async(D dst, S src, int bytes, Z src_bytes) {
    cp_async(saddr(dst), (const void*) src, bytes, (int) src_bytes);
}
__device__ __forceinline__ void cp_async_commit() {}
__device__ __forceinline__ void cp_async_wait() { __threadfence_block(); }

// ---- ldmatrix.m8n8.b16: lanes 8m..8m+7 give the row addresses of matrix m. Plain form: lane l receives row l/4,
// columns 2(l%4), 2(l%4)+1 of each matrix. Transposed: elements (2(l%4), l/4) and (2(l%4)+1, l/4).
template <bool TRANS>
__device__ __forceinline__ uint32_t ldm_one(uint32_t my_addr, int m) {
    const int l = lane_id();
    if (!TRANS) {
        const uint32_t row = __shfl_sync(kFull, my_addr, m * 8 + l / 4);
        return lds32(row + 4 * (l % 4));
    }
    const uint32_t r0 = __shfl_sync(kFull, my_addr, m * 8 + 2 * (l % 4));
    const uint32_t r1 = __shfl_sync(kFull, my_addr, m * 8 + 2 * (l % 4) + 1);
    const uint32_t lo = lds16(r0 + 2 * (l / 4));
    const uint32_t hi = lds16(r1 + 2 * (l / 4));
    return lo | (hi << 16);
}
template <bool TRANS, class R, class A>
__device__ __forceinline__ void ldmatrix_x1(R& r0, A a) {
    const uint32_t s = saddr(a);
    r0 = ldm_one<TRANS>(s, 0);
}
template <bool TRANS, class R, class A>
__device__ __forceinline__ void ldmatrix_x2(R& r0, R& r1, A a) {
    const uint32_t s = saddr(a);
    r0 = ldm_one<TRANS>(s, 0);
    r1 = ldm_one<TRANS>(s, 1);
}
template <bool TRANS, class R, class A>
__device__ __forceinline__ void ldmatrix_x4(R& r0, R& r1, R& r2, R& r3, A a) {
    const uint32_t s = saddr(a);
    r0 = ldm_one<TRANS>(s, 0);
    r1 = ldm_one<TRANS>(s, 1);
    r2 = ldm_one<TRANS>(s, 2);
    r3 = ldm_one<TRANS>(s, 3);
}

// ---- element decoders --------------------------------------------------------------------------------------------
__device__ __forceinline__ float lo_f16(uint32_t v) { return __half2float(__ushort_as_half((unsigned short) (v & 0xffff))); }
__device__ __forceinline__ float hi_f16(uint32_t v) { return __half2float(__ushort_as_half((unsigned short) (v >> 16))); }
__device__ __forceinline__ float lo_bf16(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float hi_bf16(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
__device__ __forceinline__ int s8_at(uint32_t v, int i) { return (int) (int8_t) (v >> (8 * i)); }

// ---- mma.m16n8k16, f16/bf16 inputs, f32 accumulators: D = A(16x16) B(16x8) + C ------------------------------------
// A: a0 (g, 2t..), a1 (g+8, 2t..), a2 (g, 2t+8..), a3 (g+8, 2t+8..). B: b0 (k 2t.., col g), b1 (k 2t+8.., col g).
// C/D: c0,c1 (g, 2t, 2t+1), c2,c3 (g+8, 2t, 2t+1).
template <bool BF16>
__device__ __forceinline__ void mma_16816_f32_emu(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, float c0, float c1,
                                              float c2, float c3) {
    const int l = lane_id(), g = l >> 2, t = l & 3;
    float s0 = c0, s1 = c1, s2 = c2, s3 = c3;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int la = g * 4 + q, lb0 = (2 * t) * 4 + q, lb1 = (2 * t + 1) * 4 + q;
        const uint32_t A0 = __shfl_sync(kFull, a0, la), A1 = __shfl_sync(kFull, a1, la);
        const uint32_t A2 = __shfl_sync(kFull, a2, la), A3 = __shfl_sync(kFull, a3, la);
        const uint32_t B00 = __shfl_sync(kFull, b0, lb0), B01 = __shfl_sync(kFull, b1, lb0);
        const uint32_t B10 = __shfl_sync(kFull, b0, lb1), B11 = __shfl_sync(kFull, b1, lb1);
        // k = 2q, 2q+1 (from a0/a1, b0) and k = 2q+8, 2q+9 (from a2/a3, b1)
#define VOLTA_LO(x) (BF16 ? lo_bf16(x) : lo_f16(x))
#define VOLTA_HI(x) (BF16 ? hi_bf16(x) : hi_f16(x))
        s0 = fmaf(VOLTA_LO(A0), VOLTA_LO(B00), s0); s0 = fmaf(VOLTA_HI(A0), VOLTA_HI(B00), s0);
        s1 = fmaf(VOLTA_LO(A0), VOLTA_LO(B10), s1); s1 = fmaf(VOLTA_HI(A0), VOLTA_HI(B10), s1);
        s2 = fmaf(VOLTA_LO(A1), VOLTA_LO(B00), s2); s2 = fmaf(VOLTA_HI(A1), VOLTA_HI(B00), s2);
        s3 = fmaf(VOLTA_LO(A1), VOLTA_LO(B10), s3); s3 = fmaf(VOLTA_HI(A1), VOLTA_HI(B10), s3);
        s0 = fmaf(VOLTA_LO(A2), VOLTA_LO(B01), s0); s0 = fmaf(VOLTA_HI(A2), VOLTA_HI(B01), s0);
        s1 = fmaf(VOLTA_LO(A2), VOLTA_LO(B11), s1); s1 = fmaf(VOLTA_HI(A2), VOLTA_HI(B11), s1);
        s2 = fmaf(VOLTA_LO(A3), VOLTA_LO(B01), s2); s2 = fmaf(VOLTA_HI(A3), VOLTA_HI(B01), s2);
        s3 = fmaf(VOLTA_LO(A3), VOLTA_LO(B11), s3); s3 = fmaf(VOLTA_HI(A3), VOLTA_HI(B11), s3);
#undef VOLTA_LO
#undef VOLTA_HI
    }
    d0 = s0; d1 = s1; d2 = s2; d3 = s3;
}
// f16 accumulators (packed pairs): computed in FP32 and rounded once, as the instruction's result is
template <class R>
__device__ __forceinline__ void mma_16816_f16acc_emu(R& d0, R& d1, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1, uint32_t c0, uint32_t c1) {
    float e0, e1, e2, e3;
    mma_16816_f32_emu<false>(e0, e1, e2, e3, a0, a1, a2, a3, b0, b1, lo_f16(c0), hi_f16(c0), lo_f16(c1), hi_f16(c1));
    const __half2 x = __floats2half2_rn(e0, e1), y = __floats2half2_rn(e2, e3);
    d0 = *(const uint32_t*) &x;
    d1 = *(const uint32_t*) &y;
}

// ---- mma.m16n8k8 tf32 (f32 registers): a0 (g, t), a1 (g+8, t), a2 (g, t+4), a3 (g+8, t+4); b0 (k t, col g), b1 (k t+4)
__device__ __forceinline__ float tf32(uint32_t v) { return __uint_as_float(v & 0xffffe000u); }
__device__ __forceinline__ void mma_1688_tf32(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, float c0, float c1,
                                              float c2, float c3) {
    const int l = lane_id(), g = l >> 2, t = l & 3;
    float s0 = c0, s1 = c1, s2 = c2, s3 = c3;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int la = g * 4 + q, lb0 = (2 * t) * 4 + q, lb1 = (2 * t + 1) * 4 + q;
        const float A0 = tf32(__shfl_sync(kFull, a0, la)), A1 = tf32(__shfl_sync(kFull, a1, la));
        const float A2 = tf32(__shfl_sync(kFull, a2, la)), A3 = tf32(__shfl_sync(kFull, a3, la));
        const float B00 = tf32(__shfl_sync(kFull, b0, lb0)), B01 = tf32(__shfl_sync(kFull, b1, lb0));
        const float B10 = tf32(__shfl_sync(kFull, b0, lb1)), B11 = tf32(__shfl_sync(kFull, b1, lb1));
        s0 = fmaf(A0, B00, s0); s1 = fmaf(A0, B10, s1); s2 = fmaf(A1, B00, s2); s3 = fmaf(A1, B10, s3);
        s0 = fmaf(A2, B01, s0); s1 = fmaf(A2, B11, s1); s2 = fmaf(A3, B01, s2); s3 = fmaf(A3, B11, s3);
    }
    d0 = s0; d1 = s1; d2 = s2; d3 = s3;
}

// ---- integer mma, exact: m16n8k32 s8/u8 (a0 (g, 4t..), a1 (g+8, 4t..), a2 (g, 4t+16..), a3 (g+8, 4t+16..);
// b0 (k 4t.., col g), b1 (k 4t+16..)), and m16n8k16 s8 (a0 (g, 4t..), a1 (g+8, 4t..); b0 (k 4t.., col g)).
template <bool AU8>
__device__ __forceinline__ int dot4(uint32_t a, uint32_t b, int c) {
    int d;
    if (AU8) asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    else asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
template <bool AU8, class S>
__device__ __forceinline__ void mma_16832_s32(S& d0, S& d1, S& d2, S& d3, uint32_t a0, uint32_t a1, uint32_t a2,
                                              uint32_t a3, uint32_t b0, uint32_t b1, int c0, int c1, int c2, int c3) {
    const int l = lane_id(), g = l >> 2, t = l & 3;
    int s0 = c0, s1 = c1, s2 = c2, s3 = c3;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int la = g * 4 + q, lb0 = (2 * t) * 4 + q, lb1 = (2 * t + 1) * 4 + q;
        const uint32_t A0 = __shfl_sync(kFull, a0, la), A1 = __shfl_sync(kFull, a1, la);
        const uint32_t A2 = __shfl_sync(kFull, a2, la), A3 = __shfl_sync(kFull, a3, la);
        const uint32_t B00 = __shfl_sync(kFull, b0, lb0), B01 = __shfl_sync(kFull, b1, lb0);
        const uint32_t B10 = __shfl_sync(kFull, b0, lb1), B11 = __shfl_sync(kFull, b1, lb1);
        s0 = dot4<AU8>(A0, B00, s0); s1 = dot4<AU8>(A0, B10, s1); s2 = dot4<AU8>(A1, B00, s2); s3 = dot4<AU8>(A1, B10, s3);
        s0 = dot4<AU8>(A2, B01, s0); s1 = dot4<AU8>(A2, B11, s1); s2 = dot4<AU8>(A3, B01, s2); s3 = dot4<AU8>(A3, B11, s3);
    }
    d0 = s0; d1 = s1; d2 = s2; d3 = s3;
}
template <class S>
__device__ __forceinline__ void mma_16816_s32(S& d0, S& d1, S& d2, S& d3, uint32_t a0, uint32_t a1, uint32_t b0,
                                              int c0, int c1, int c2, int c3) {
    const int l = lane_id(), g = l >> 2, t = l & 3;
    int s0 = c0, s1 = c1, s2 = c2, s3 = c3;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int la = g * 4 + q, lb0 = (2 * t) * 4 + q, lb1 = (2 * t + 1) * 4 + q;
        const uint32_t A0 = __shfl_sync(kFull, a0, la), A1 = __shfl_sync(kFull, a1, la);
        const uint32_t B0 = __shfl_sync(kFull, b0, lb0), B1 = __shfl_sync(kFull, b0, lb1);
        s0 = __dp4a((int) A0, (int) B0, s0); s1 = __dp4a((int) A0, (int) B1, s1);
        s2 = __dp4a((int) A1, (int) B0, s2); s3 = __dp4a((int) A1, (int) B1, s3);
    }
    d0 = s0; d1 = s1; d2 = s2; d3 = s3;
}

// ---- conversions --------------------------------------------------------------------------------------------------
// E2M1s sign, exponent and mantissa bits placed in f16s fields are the value / 2^14 (the subnormal 0.5 included):
// exact, and no table (a runtime-indexed table lives in local memory)
__device__ __forceinline__ uint32_t e2m1_f16bits(uint32_t n) { return ((n & 7u) << 9) | ((n & 8u) << 12); }
__device__ __forceinline__ float e2m1_val(uint32_t n) {  // n: 4-bit code
    return __half2float(__ushort_as_half((unsigned short) e2m1_f16bits(n))) * 16384.0f;
}
__device__ __forceinline__ float e4m3_val(uint32_t b) {  // b: 8-bit code, OCP E4M3 (NaN 0x7f/0xff); exact via f16
    // E4M3's bits shifted into f16's fields are the value / 256 (normals and subnormals alike); NaN kept as NaN
    const uint32_t u = (b & 0xffu) << 8;
    const uint32_t m = (u >> 1) & 0x3f80u, nan = (m + 0x0080u) & 0x4000u;
    const unsigned short r = (unsigned short) ((u & 0x8000u) | m | nan);
    return __half2float(__ushort_as_half(r)) * 256.0f;
}

// m16n8k32 E4M3 x E4M3 -> f32 (same fragment layout as the s8 form). Each product of two E4M3 values is exact in
// f32; the sum is f32, as on the tensor core (whose internal add order is unspecified).
__device__ __forceinline__ float dot4_e4m3(uint32_t a, uint32_t b, float acc) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc = fmaf(e4m3_val((a >> (8 * i)) & 0xff), e4m3_val((b >> (8 * i)) & 0xff), acc);
    return acc;
}
__device__ __forceinline__ void mma_16832_e4m3_f32_emu(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1,
                                                   uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, float c0,
                                                   float c1, float c2, float c3) {
    const int l = lane_id(), g = l >> 2, t = l & 3;
    float s0 = c0, s1 = c1, s2 = c2, s3 = c3;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int la = g * 4 + q, lb0 = (2 * t) * 4 + q, lb1 = (2 * t + 1) * 4 + q;
        const uint32_t A0 = __shfl_sync(kFull, a0, la), A1 = __shfl_sync(kFull, a1, la);
        const uint32_t A2 = __shfl_sync(kFull, a2, la), A3 = __shfl_sync(kFull, a3, la);
        const uint32_t B00 = __shfl_sync(kFull, b0, lb0), B01 = __shfl_sync(kFull, b1, lb0);
        const uint32_t B10 = __shfl_sync(kFull, b0, lb1), B11 = __shfl_sync(kFull, b1, lb1);
        s0 = dot4_e4m3(A0, B00, s0); s1 = dot4_e4m3(A0, B10, s1); s2 = dot4_e4m3(A1, B00, s2); s3 = dot4_e4m3(A1, B10, s3);
        s0 = dot4_e4m3(A2, B01, s0); s1 = dot4_e4m3(A2, B11, s1); s2 = dot4_e4m3(A3, B01, s2); s3 = dot4_e4m3(A3, B11, s3);
    }
    d0 = s0; d1 = s1; d2 = s2; d3 = s3;
}
// cvt.rn.f16x2.e2m1x2 d, b8: the low nibble to the low half
__device__ __forceinline__ uint32_t cvt_f16x2_e2m1x2(uint32_t b) {
    const uint32_t bits = e2m1_f16bits(b & 0xfu) | (e2m1_f16bits((b >> 4) & 0xfu) << 16);
    const __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&bits), __float2half2_rn(16384.0f));
    return *(const uint32_t*) &h;
}
__device__ __forceinline__ uint32_t cvt_bf16x2_e2m1x2(uint32_t b) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(e2m1_val(b & 0xf), e2m1_val((b >> 4) & 0xf));
    return *(const uint32_t*) &h;
}
__device__ __forceinline__ uint32_t cvt_f16x2_e4m3x2(uint32_t b) {
    const __half2 h = __floats2half2_rn(e4m3_val(b & 0xff), e4m3_val((b >> 8) & 0xff));
    return *(const uint32_t*) &h;
}
__device__ __forceinline__ uint32_t cvt_bf16x2_e4m3x2(uint32_t b) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(e4m3_val(b & 0xff), e4m3_val((b >> 8) & 0xff));
    return *(const uint32_t*) &h;
}
// NVFP4's UE4M3 scale as |e4m3(low byte)| in both f16 halves, NaN (0x7f) as 0 (expert_tile.cuh's ue4m3_f16x2)
__device__ __forceinline__ uint32_t ue4m3_f16x2(uint32_t x) {
    float v = fabsf(e4m3_val(x & 0xff));
    if (!(v == v)) v = 0.f;
    const __half2 h = __floats2half2_rn(v, v);
    return *(const uint32_t*) &h;
}
// bf16x2 product, rounded once to bf16 (bf16 x bf16 is exact in f32, so this matches mul.rn.bf16x2)
__device__ __forceinline__ uint32_t mul_bf16x2(uint32_t a, uint32_t b) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(lo_bf16(a) * lo_bf16(b), hi_bf16(a) * hi_bf16(b));
    return *(const uint32_t*) &h;
}
// cvt.rn.bf16x2.f32 d, hi, lo
__device__ __forceinline__ uint32_t cvt_bf16x2_f32(float hi, float lo) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
    return *(const uint32_t*) &h;
}
// the same with the operands as bit patterns (asm "r" operands: cvt.rn.bf16x2.f32 d, %r_hi, %r_lo)
__device__ __forceinline__ uint32_t cvt_bf16x2_f32(uint32_t hi, uint32_t lo) {
    return cvt_bf16x2_f32(__uint_as_float(hi), __uint_as_float(lo));
}
// cvt.rna.tf32.f32 d, a (sm_80): nearest, ties away from zero, low 13 bits zero; NaN -> canonical NaN
__device__ __forceinline__ uint32_t cvt_rna_tf32_f32(float x) {
    const uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fffffffu;
    return (u + 0x1000u) & 0xffffe000u;
}
// movmatrix.sync.aligned.m8n8.trans.b16 d, a (sm_75): lane l holds row l/4, columns 2(l%4).. of the transpose
__device__ __forceinline__ uint32_t movmatrix_trans(uint32_t a) {
    const int l = lane_id(), r = l >> 2, c = 2 * (l & 3);
    const uint32_t x0 = __shfl_sync(kFull, a, c * 4 + (r >> 1));
    const uint32_t x1 = __shfl_sync(kFull, a, (c + 1) * 4 + (r >> 1));
    const int sh = (r & 1) * 16;
    return ((x0 >> sh) & 0xffffu) | (((x1 >> sh) & 0xffffu) << 16);
}
// cvt.rn.satfinite.e2m1x2.f32 d(b8), hi, lo: round to nearest even on the e2m1 grid, saturate to +-6
__device__ __forceinline__ uint32_t f32_to_e2m1(float x) {
    const uint32_t s = (x < 0.f || (x == 0.f && signbit(x))) ? 8u : 0u;
    float a = fabsf(x);
    if (!(a == a)) return 0x7u | s;  // NaN saturates to max (satfinite)
    const float grid[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    uint32_t best = 7;
    if (a < 6.f) {
        best = 0;
        for (uint32_t i = 1; i < 8; ++i) {
            const float mid = 0.5f * (grid[i - 1] + grid[i]);
            if (a > mid || (a == mid && (i & 1) == 0)) best = i;
        }
    }
    return best | s;
}
__device__ __forceinline__ uint32_t cvt_e2m1x2_f32(float hi, float lo) { return f32_to_e2m1(lo) | (f32_to_e2m1(hi) << 4); }

// ---- __reduce_*_sync (sm_80): butterfly reductions over the mask's lanes (full warps in Basalt's callers) -----------
__device__ __forceinline__ unsigned reduce_add(unsigned mask, unsigned v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(mask, v, o);
    return v;
}
__device__ __forceinline__ int reduce_add(unsigned mask, int v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(mask, v, o);
    return v;
}
__device__ __forceinline__ unsigned reduce_max(unsigned mask, unsigned v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = max(v, (unsigned) __shfl_xor_sync(mask, v, o));
    return v;
}
__device__ __forceinline__ int reduce_max(unsigned mask, int v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = max(v, __shfl_xor_sync(mask, v, o));
    return v;
}
__device__ __forceinline__ unsigned reduce_min(unsigned mask, unsigned v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = min(v, (unsigned) __shfl_xor_sync(mask, v, o));
    return v;
}
__device__ __forceinline__ int reduce_min(unsigned mask, int v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = min(v, __shfl_xor_sync(mask, v, o));
    return v;
}
__device__ __forceinline__ unsigned reduce_or(unsigned mask, unsigned v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v |= __shfl_xor_sync(mask, v, o);
    return v;
}
__device__ __forceinline__ unsigned reduce_and(unsigned mask, unsigned v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v &= __shfl_xor_sync(mask, v, o);
    return v;
}


// ---- mbarrier and bulk copies, in software. The 8-byte barrier word: bits 0-15 arrivals still expected this phase,
// 16-31 the count it was made with, 32-62 transaction bytes outstanding (mod 2^31), 63 the current phase. A bulk copy
// is done by the thread that issues it, synchronously, and then completes its bytes on the barrier.
__device__ __forceinline__ unsigned long long* mbar_ptr(uint32_t a) {
    return (unsigned long long*) __cvta_shared_to_generic((size_t) a);
}
template <class A>
__device__ __forceinline__ void mbar_init(A bar, unsigned count) {
    volatile unsigned long long* p = mbar_ptr(saddr(bar));
    *p = (unsigned long long) (count & 0xffff) | ((unsigned long long) (count & 0xffff) << 16);
}
__device__ __forceinline__ void mbar_update(uint32_t bar, unsigned arrivals, int tx_delta) {
    unsigned long long* p = mbar_ptr(bar);
    __threadfence_block();
    unsigned long long old = *(volatile unsigned long long*) p, nw;
    do {
        const unsigned pend = (unsigned) (old & 0xffff) - arrivals;
        const unsigned init = (unsigned) ((old >> 16) & 0xffff);
        const unsigned tx = ((unsigned) ((old >> 32) & 0x7fffffff) + (unsigned) tx_delta) & 0x7fffffff;
        const unsigned long long ph = old >> 63;
        if ((pend & 0xffff) == 0 && tx == 0)
            nw = ((ph ^ 1ull) << 63) | ((unsigned long long) init << 16) | init;
        else
            nw = (ph << 63) | ((unsigned long long) tx << 32) | ((unsigned long long) init << 16) | (pend & 0xffff);
        const unsigned long long seen = atomicCAS(p, old, nw);
        if (seen == old) break;
        old = seen;
    } while (true);
}
template <class A> __device__ __forceinline__ void mbar_arrive(A bar) { mbar_update(saddr(bar), 1, 0); }
template <class A, class N> __device__ __forceinline__ void mbar_arrive_expect_tx(A bar, N bytes) {
    mbar_update(saddr(bar), 1, (int) bytes);
}
template <class A, class N> __device__ __forceinline__ void mbar_expect_tx(A bar, N bytes) {
    mbar_update(saddr(bar), 0, (int) bytes);
}
// true once the phase of parity `par` has completed (the barrier has moved on to the other parity)
template <class A, class P> __device__ __forceinline__ unsigned mbar_try_wait_parity(A bar, P par) {
    const unsigned long long v = *(volatile unsigned long long*) mbar_ptr(saddr(bar));
    const unsigned done = (unsigned) (v >> 63) != ((unsigned) par & 1u);
    if (done) __threadfence_block();
    return done;
}
template <class A, class P> __device__ __forceinline__ void mbar_wait_parity(A bar, P par) {
    while (!mbar_try_wait_parity(bar, par)) {}
}
template <class D, class S, class N, class B>
__device__ __forceinline__ void bulk_g2s(D dst, S src, N bytes, B bar) {
    const uint32_t d = saddr(dst);
    const char* s = (const char*) src;
    const unsigned n = (unsigned) bytes;
    unsigned i = 0;
    for (; i + 16 <= n; i += 16) {
        const uint4 v = *(const uint4*) (s + i);
        asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(d + i), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
    }
    for (; i < n; i += 4) {
        const uint32_t v = *(const uint32_t*) (s + i);
        asm volatile("st.shared.u32 [%0], %1;" ::"r"(d + i), "r"(v) : "memory");
    }
    mbar_update(saddr(bar), 0, -(int) n);
}
__device__ __forceinline__ void fence_async() { __threadfence_block(); }

}  // namespace volta

// ---- dispatch: native HMMA.884 forms (volta_hmma.cuh) unless BASALT_VOLTA_EMU_MMA=1 (debug: shuffle+FMA emulation)
#include "volta/volta_hmma.cuh"
namespace volta {
#if defined(BASALT_VOLTA_EMU_MMA) && BASALT_VOLTA_EMU_MMA
template <bool BF16, class... A> __device__ __forceinline__ void mma_16816_f32(A&&... a) { mma_16816_f32_emu<BF16>(a...); }
template <class R, class... A> __device__ __forceinline__ void mma_16816_f16acc(R& d0, R& d1, A&&... a) { mma_16816_f16acc_emu(d0, d1, a...); }
template <class... A> __device__ __forceinline__ void mma_16832_e4m3_f32(A&&... a) { mma_16832_e4m3_f32_emu(a...); }
#else
template <bool BF16, class... A> __device__ __forceinline__ void mma_16816_f32(A&&... a) { ::volta_hmma::mma_16816_f32<BF16>(a...); }
template <class R, class... A> __device__ __forceinline__ void mma_16816_f16acc(R& d0, R& d1, A&&... a) { ::volta_hmma::mma_16816_f16acc(d0, d1, a...); }
template <class... A> __device__ __forceinline__ void mma_16832_e4m3_f32(A&&... a) { ::volta_hmma::mma_16832_e4m3_f32(a...); }
#endif
}  // namespace volta

#if __CUDA_ARCH__ < 800 || !defined(__CUDA_ARCH__)
#define __reduce_add_sync(m, v) ::volta::reduce_add((m), (v))
#define __reduce_max_sync(m, v) ::volta::reduce_max((m), (v))
#define __reduce_min_sync(m, v) ::volta::reduce_min((m), (v))
#define __reduce_or_sync(m, v) ::volta::reduce_or((m), (v))
#define __reduce_and_sync(m, v) ::volta::reduce_and((m), (v))
#endif

#endif  // BASALT_VOLTA && __CUDACC__
