// include/basalt/kernels/narrow_bf16.cuh - FP8 E4M3 and FP4 E2M1 codes as bf16x2 for a kernel's mma operands.  Device
// code only (no kernel): include from a .cu.
//
// Every E4M3 and E2M1 value is exact in bf16.  `cvt.rn.bf16x2.e4m3x2` and `cvt.rn.bf16x2.e2m1x2` (one instruction
// each) need PTX ISA 9.2, CUDA 13.2: the ptxas of CUDA 13.0 and 13.1 rejects them.  There the codes go to f16x2
// (`cvt.rn.f16x2.*`, also exact) and each half widens through f32 to bf16, which gives the same bits, NaNs included.
// tests/kernels/narrow_bf16_parity.cu compares the two ways on every input.
#pragma once

#include <cuda_runtime.h>
#include "volta/volta_compat.cuh"  // basalt-volta

#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
#define BASALT_CVT_BF16X2_NARROW 1
#else
#define BASALT_CVT_BF16X2_NARROW 0
#endif

namespace basalt::kernels {

/// f16x2 as bf16x2, for values bf16 holds exactly (each half through f32)
__device__ __forceinline__ unsigned f16x2_bf16x2(unsigned f) {
    // basalt-volta: each half through f32 to bf16, as the PTX block did
    const float a = __half2float(__ushort_as_half((unsigned short) (f & 0xffff)));
    const float b = __half2float(__ushort_as_half((unsigned short) (f >> 16)));
    return ::volta::cvt_bf16x2_f32(b, a);
}

/// two E4M3 bytes (the low 16 bits of x, the low byte the lower half) as bf16x2 through f16x2
__device__ __forceinline__ unsigned e4m3x2_bf16x2_via_f16(unsigned x) {
    unsigned f;
    const unsigned short v = (unsigned short) x;
    (f) = ::volta::cvt_f16x2_e4m3x2((uint32_t) (v));
    return f16x2_bf16x2(f);
}

/// the four bytes of w, each two E2M1 codes (the low nibble the lower half), as bf16x2 through f16x2
__device__ __forceinline__ void e2m1x8_bf16x2_via_f16(unsigned w, unsigned (&h)[4]) {
    unsigned f[4];
    (f[0]) = ::volta::cvt_f16x2_e2m1x2(((uint32_t) (w) >> 0) & 0xff); (f[1]) = ::volta::cvt_f16x2_e2m1x2(((uint32_t) (w) >> 8) & 0xff); (f[2]) = ::volta::cvt_f16x2_e2m1x2(((uint32_t) (w) >> 16) & 0xff); (f[3]) = ::volta::cvt_f16x2_e2m1x2(((uint32_t) (w) >> 24) & 0xff);
#pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = f16x2_bf16x2(f[i]);
}

/// two E4M3 bytes (the low 16 bits of x, the low byte the lower half) as bf16x2 (exact)
__device__ __forceinline__ unsigned e4m3x2_bf16x2(unsigned x) {
#if BASALT_CVT_BF16X2_NARROW
    unsigned h;
    const unsigned short v = (unsigned short) x;
    (h) = ::volta::cvt_bf16x2_e4m3x2((uint32_t) (v));
    return h;
#else
    return e4m3x2_bf16x2_via_f16(x);
#endif
}

/// the four bytes of w, each two E2M1 codes (the low nibble the lower half), as bf16x2 times the bf16x2 scale sc (exact:
/// a code times a UE4M3 scale has at most five significant bits)
__device__ __forceinline__ void e2m1x8_bf16x2_scaled(unsigned w, unsigned sc, unsigned (&h)[4]) {
#if BASALT_CVT_BF16X2_NARROW
    ::volta::unported(__FILE__, __LINE__);  /* basalt-volta: hand port: { .reg .b8 b0, b1, b2, b3; .reg .b32 t0, t1, t2, t3; mov.b32 */
#else
    unsigned t[4];
    e2m1x8_bf16x2_via_f16(w, t);
#pragma unroll
    for (int i = 0; i < 4; ++i) (h[i]) = ::volta::mul_bf16x2((uint32_t) (t[i]), (uint32_t) (sc));
#endif
}

}  // namespace basalt::kernels
