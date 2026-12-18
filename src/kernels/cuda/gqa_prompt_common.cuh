// src/kernels/cuda/gqa_prompt_common.cuh - what the prompt kernels of gqa_attn.cu share: the unsigned mma, the packing
// and copy helpers, the exponential and the warp and quad reductions.
#pragma once

#include "gqa_common.cuh"
#include "volta/volta_compat.cuh"  // basalt-volta
#include "gqa_mma.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {
namespace {

__device__ __forceinline__ void mma16832_u8s8(int (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                              unsigned b1) {
    ::volta::mma_16832_s32<true>((c[0]), (c[1]), (c[2]), (c[3]), (uint32_t) (a0), (uint32_t) (a1), (uint32_t) (a2), (uint32_t) (a3), (uint32_t) (b0), (uint32_t) (b1), (c[0]), (c[1]), (c[2]), (c[3]));
}
__device__ __forceinline__ unsigned pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
    ::volta::cp_async((smem_u32(dst)), (const void*) (src), 16, (ok ? 16 : 0));
}
__device__ __forceinline__ void cp8(void* dst, const void* src, bool ok) {
    ::volta::cp_async((smem_u32(dst)), (const void*) (src), 8, (ok ? 8 : 0));
}
__device__ __forceinline__ float h2f(uint16_t u) { return __half2float(__ushort_as_half(u)); }
__device__ __forceinline__ float ex2(float x) {   // 2^x, -inf -> 0
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

}  // namespace
}  // namespace basalt::kernels
