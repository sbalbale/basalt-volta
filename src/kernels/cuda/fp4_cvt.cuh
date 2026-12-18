#pragma once

#include <cuda_fp16.h>
#include "volta/volta_compat.cuh"  // basalt-volta
#include <cuda_fp8.h>
#include <cstdint>
// src/kernels/cuda/fp4_cvt.cuh - the E2M1 / E4M3 -> FP16 conversions, shared by the tile experts (expert_tile.cuh) and
// the v3 prompt attention (qsa_prompt_attn.cu) and the decode verify attention (qsa_dec_attn.cu). cvt.rn.f16x2.e2m1x2 / cvt.rn.f16x2.e4m3x2 exist only on the arch- and
// family-specific targets, so only translation units built for BASALT_CUDA_ARCH_A include this header.

namespace basalt::kernels {

// the four bytes of a word as four f16 pairs of E2M1 codes, exactly: byte j (first code in its low nibble) as d[j] (the
// conversions read the bytes in place, no shifts)
__device__ __forceinline__ void e2m1x8_f16x2(uint32_t w, uint32_t (&d)[4]) {
    (d[0]) = ::volta::cvt_f16x2_e2m1x2(((uint32_t) (w) >> 0) & 0xff); (d[1]) = ::volta::cvt_f16x2_e2m1x2(((uint32_t) (w) >> 8) & 0xff); (d[2]) = ::volta::cvt_f16x2_e2m1x2(((uint32_t) (w) >> 16) & 0xff); (d[3]) = ::volta::cvt_f16x2_e2m1x2(((uint32_t) (w) >> 24) & 0xff);
}
// the two halves of a word as two f16 pairs of E4M3 codes, exactly (read in place)
__device__ __forceinline__ void e4m3x4_f16x2(uint32_t w, uint32_t& lo, uint32_t& hi) {
    (lo) = ::volta::cvt_f16x2_e4m3x2((uint32_t) (w) & 0xffff); (hi) = ::volta::cvt_f16x2_e4m3x2((uint32_t) (w) >> 16);
}

// The two E4M3 scale bytes of one raw NVFP4 block (db = the 16-bit pair, low byte = group 2b) as the FP16 pair
// {s_2b, s_2b + 1}. E4M3 -> FP16 is exact, subnormals included.
__device__ __forceinline__ __half2 nv4_scale_pair(uint32_t db) {
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) db, __NV_E4M3);
    return *reinterpret_cast<const __half2*>(&hr);   // the codes convert to their true E2M1 values: the scale stays raw
}

}  // namespace basalt::kernels
