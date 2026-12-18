// include/basalt/kernels/fp8_tma/common.cuh - device primitives of NInfer's kernels (Apache-2.0, see THIRD_PARTY_LICENSES),
// ported verbatim for the kernels that follow NInfer's code: memory and cache hints, ldmatrix and the FP8/BF16 MMAs,
// cp.async and mbarrier/TMA pipelines, warp and block reductions, BF16 and E4M3 conversions, PDL, launch helpers.
// Sources: ninfer src/ops/common/{cuda/memory,mma,pipeline,reduce,numeric/math,convert,quant/fp8}.cuh,
// src/core/pdl.cuh, src/ops/common/host/launch.h.
#pragma once

#include "basalt/log.hpp"
#include "volta/volta_compat.cuh"  // basalt-volta
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <utility>

namespace basalt::kernels::fp8_tma {

enum class Cache { ca, cg };

/// A failed CUDA call in host launch code: report and stop (the engine's launch paths have no recovery).
inline void cuda_check(cudaError_t e, const char* what, const char* file, int line) {
    if (e == cudaSuccess) return;
    basalt::log::error("basalt", "%s failed at %s:%d: %s", what, file, line, cudaGetErrorString(e));
    std::abort();
}
#define FP8_TMA_CUDA_CHECK(expr) ::basalt::kernels::fp8_tma::cuda_check((expr), #expr, __FILE__, __LINE__)

template <class T>
__host__ __device__ constexpr T div_up(T a, T b) {
    return (a + b - 1) / b;
}
template <class T>
__host__ __device__ constexpr T round_up(T a, T b) {
    return div_up(a, b) * b;
}

// ---- memory -----------------------------------------------------------------------------------------------------

template <class V, class T>
__device__ __forceinline__ V load_vec(const T* ptr) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 || sizeof(V) == 16);
    return *reinterpret_cast<const V*>(ptr);
}

template <class V, class T>
__device__ __forceinline__ V load_ldg(const T* ptr) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 || sizeof(V) == 16);
    return __ldg(reinterpret_cast<const V*>(ptr));
}

template <class T, class V>
__device__ __forceinline__ void store_vec(T* ptr, V value) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 || sizeof(V) == 16);
    *reinterpret_cast<V*>(ptr) = value;
}

__device__ __forceinline__ uint4 streaming_load(const uint4* input) {
    uint4 value;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
                 : "l"(input));
    return value;
}

__device__ __forceinline__ unsigned smem_addr(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ std::uint64_t l2_retained_policy() {
    std::uint64_t policy;
    policy = 0;  /* basalt-volta: no L2 cache policies */
    return policy;
}

// Storage and launch must select the same static/dynamic representation.
template <int Bytes>
__device__ __forceinline__ unsigned char* shared_storage() {
    static_assert(Bytes > 0 && Bytes <= 99 * 1024);
    if constexpr (Bytes > 48 * 1024) {
        extern __shared__ __align__(16) unsigned char fp8_tma_dynamic_storage[];
        return fp8_tma_dynamic_storage;
    } else {
        __shared__ __align__(16) unsigned char static_storage[Bytes];
        return static_storage;
    }
}

// ---- mma ----------------------------------------------------------------------------------------------------------

__device__ __forceinline__ void ldmatrix_x2(unsigned& r0, unsigned& r1, unsigned addr) {
    ::volta::ldmatrix_x2<false>((r0), (r1), (addr));
}

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    ::volta::ldmatrix_x4<false>((r0), (r1), (r2), (r3), (addr));
}

__device__ __forceinline__ void mma_bf16(float& c0, float& c1, float& c2, float& c3, unsigned a0, unsigned a1,
                                         unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    ::volta::mma_16816_f32<true>((c0), (c1), (c2), (c3), (uint32_t) (a0), (uint32_t) (a1), (uint32_t) (a2), (uint32_t) (a3), (uint32_t) (b0), (uint32_t) (b1), (c0), (c1), (c2), (c3));
}

// On RTX 5090, block-scaled FP8 avoids the plain form's half-rate FP32 accumulation.
// UE8M0 0x7f is exactly 1: preserve the raw E4M3 dot product and keep the callers'
// existing row scales in FP32 after the MMA. No operand repacking is needed.
__device__ __forceinline__ void mma_fp8_e4m3(float& c0, float& c1, float& c2, float& c3, unsigned a0, unsigned a1,
                                             unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    constexpr unsigned kUnitScale8 = 0x7Fu;
    constexpr unsigned short kScaleBlockId = 0;
    constexpr unsigned short kScaleThreadId = 0;
    // basalt-volta: unit scale (0x7F = 2^0) makes the block-scaled form the plain E4M3 product
    (void) kUnitScale8; (void) kScaleBlockId; (void) kScaleThreadId;
    ::volta::mma_16832_e4m3_f32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
}

// ---- pipeline -----------------------------------------------------------------------------------------------------

template <int Bytes, Cache Policy = Cache::ca>
__device__ __forceinline__ void cp_async(void* smem_dst, const void* gmem_src) {
    static_assert(Bytes == 4 || Bytes == 8 || Bytes == 16, "cp_async supports 4, 8, or 16 bytes");
    if constexpr (Policy == Cache::cg) {
        static_assert(Bytes == 16, "cp.async.cg requires a 16-byte copy");
        ::volta::cp_async((smem_addr(smem_dst)), (const void*) (gmem_src), 16);
    } else {
        ::volta::cp_async((smem_addr(smem_dst)), (const void*) (gmem_src), (Bytes));
    }
}

template <int Bytes, Cache Policy = Cache::ca>
__device__ __forceinline__ void cp_async_zfill(void* smem_dst, const void* gmem_src, int src_bytes) {
    static_assert(Bytes == 4 || Bytes == 8 || Bytes == 16, "cp_async_zfill supports 4, 8, or 16 bytes");
    if constexpr (Policy == Cache::cg) {
        static_assert(Bytes == 16, "cp.async.cg requires a 16-byte copy");
        ::volta::cp_async((smem_addr(smem_dst)), (const void*) (gmem_src), 16, (src_bytes));
    } else {
        ::volta::cp_async((smem_addr(smem_dst)), (const void*) (gmem_src), (Bytes), (src_bytes));
    }
}

__device__ __forceinline__ void cp_commit() { ::volta::cp_async_commit(); ::volta::cp_async_wait(); }

template <int Groups>
__device__ __forceinline__ void cp_wait() {
    static_assert(Groups >= 0 && Groups <= 7, "cp_wait group count must fit the PTX immediate");
    ::volta::cp_async_commit(); ::volta::cp_async_wait();
}

__device__ __forceinline__ void cta_mbarrier_init(std::uint64_t* barrier, std::uint32_t arrivals) {
    ::volta::mbar_init((smem_addr(barrier)), (arrivals));
}

__device__ __forceinline__ void cta_mbarrier_wait(std::uint64_t* barrier, std::uint32_t phase) {
    constexpr std::uint32_t kSuspendTicks = 0x989680;
    ::volta::mbar_wait_parity((smem_addr(barrier)), (phase));
}

__device__ __forceinline__ void cta_mbarrier_arrive(std::uint64_t* barrier) {
    ::volta::mbar_arrive((smem_addr(barrier)));
}

__device__ __forceinline__ void cta_mbarrier_arrive_expect_tx(std::uint64_t* barrier, std::uint32_t bytes) {
    ::volta::mbar_arrive_expect_tx((smem_addr(barrier)), (bytes));
}

// A consumer's generic-proxy reads of a stage, ordered before the producer's async-proxy refill of it: the empty arrive
// alone orders them only against generic writes, so a late shared read could see the next tile.
__device__ __forceinline__ void cta_fence_reads_before_refill() {
    ::volta::fence_async();
}

__device__ __forceinline__ void cta_mbarrier_fence_init() {
    ::volta::fence_async();
}

// The caller owns tensor-map geometry, shared layout, and mbarrier transaction accounting.
__device__ __forceinline__ void tma_load_2d(void* destination, const CUtensorMap* map, int c0, int c1,
                                            std::uint64_t* barrier) {
    ::volta::unported(__FILE__, __LINE__);  /* basalt-volta: hand port: cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::co */
}

// ---- reductions ---------------------------------------------------------------------------------------------------

inline constexpr int kWarpSize = 32;
inline constexpr unsigned kFullWarpMask = 0xffffffffu;

template <int Width = kWarpSize, class T>
__device__ __forceinline__ T warp_sum(T x, unsigned mask = kFullWarpMask) {
    static_assert(Width > 0 && Width <= kWarpSize && (Width & (Width - 1)) == 0);
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) x += __shfl_xor_sync(mask, x, offset, Width);
    return x;
}

template <int Width = kWarpSize, class T>
__device__ __forceinline__ T warp_reduce_sum(T x, unsigned mask = kFullWarpMask) {
    static_assert(Width > 0 && Width <= kWarpSize && (Width & (Width - 1)) == 0);
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) x += __shfl_down_sync(mask, x, offset, Width);
    return x;
}

template <int Width = kWarpSize>
__device__ __forceinline__ float warp_max(float x, unsigned mask = kFullWarpMask) {
    static_assert(Width > 0 && Width <= kWarpSize && (Width & (Width - 1)) == 0);
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) x = fmaxf(x, __shfl_xor_sync(mask, x, offset, Width));
    return x;
}

template <int BlockSize>
__device__ __forceinline__ float block_reduce_sum(float x, float* sums) {
    static_assert(BlockSize >= kWarpSize && BlockSize <= 1024);
    static_assert((BlockSize & (BlockSize - 1)) == 0);
    constexpr int Warps = BlockSize / kWarpSize;
    x = warp_reduce_sum(x);
    if constexpr (Warps == 1) return x;
    const int lane = threadIdx.x & (kWarpSize - 1);
    const int warp = threadIdx.x / kWarpSize;
    if (lane == 0) sums[warp] = x;
    __syncthreads();
    x = threadIdx.x < Warps ? sums[lane] : 0.0f;
    if (warp == 0) x = warp_reduce_sum<Warps>(x);
    return x;
}

template <int BlockSize>
__device__ __forceinline__ float block_max_broadcast(float value) {
    static_assert(BlockSize >= kWarpSize && BlockSize <= 1024);
    static_assert((BlockSize & (BlockSize - 1)) == 0);
    constexpr int kWarps = BlockSize / kWarpSize;
    __shared__ float warp_maxima[kWarps];
    __shared__ float result;
    const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp = static_cast<int>(threadIdx.x) / kWarpSize;
    value = warp_max(value);
    if (lane == 0) warp_maxima[warp] = value;
    __syncthreads();
    if (warp == 0) {
        value = lane < kWarps ? warp_maxima[lane] : -CUDART_INF_F;
        value = warp_max(value);
        if (lane == 0) result = value;
    }
    __syncthreads();
    return result;
}

// ---- math and conversions -----------------------------------------------------------------------------------------

__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

template <int Pairs>
struct alignas(Pairs * static_cast<int>(sizeof(__nv_bfloat162))) Bf16PairPack {
    static_assert(Pairs == 1 || Pairs == 2 || Pairs == 4);
    __nv_bfloat162 pair[Pairs];
};
using Bf16x8Pack = Bf16PairPack<4>;
static_assert(sizeof(Bf16x8Pack) == 16);

__device__ __forceinline__ float2 bf16x2_bits_to_float2(std::uint32_t bits) {
    return __bfloat1622float2(load_vec<__nv_bfloat162>(&bits));
}

__device__ __forceinline__ unsigned fp8_e4m3x2_to_bf16x2_bits(unsigned packed) {
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)
    unsigned result;
    (result) = ::volta::cvt_bf16x2_e4m3x2((uint32_t) (static_cast<std::uint16_t>(packed)));
    return result;
#else
    __nv_fp8x2_e4m3 fp8;
    fp8.__x = static_cast<std::uint16_t>(packed);
    const __half2 half_pair = static_cast<__half2>(fp8);
    union {
        __nv_bfloat162 pair;
        unsigned bits;
    } result;
    result.pair = __halves2bfloat162(__nv_bfloat16(__low2half(half_pair)), __nv_bfloat16(__high2half(half_pair)));
    return result.bits;
#endif
}

__device__ __forceinline__ float2 fp8_code2_to_float2(std::uint16_t storage) {
    __nv_fp8x2_e4m3 value;
    value.__x = storage;
    return static_cast<float2>(value);
}

// ---- programmatic dependent launch (ninfer src/core/pdl.cuh) -------------------------------------------------------

struct LaunchConfig {
    dim3 grid;
    dim3 block;
    std::size_t dynamic_smem_bytes = 0;
    cudaStream_t stream = nullptr;
};

// Launches a consumer kernel as a programmatic dependent of the immediately preceding producer kernel in the same
// stream. Every consumer control path that reads producer output must first call wait_for_dependencies().
template <class... KernelArgs, class... CallArgs>
[[nodiscard]] inline cudaError_t launch_dependent(const LaunchConfig& launch, void (*kernel)(KernelArgs...),
                                                  CallArgs&&... args) {
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = launch.grid;
    config.blockDim = launch.block;
    config.dynamicSmemBytes = launch.dynamic_smem_bytes;
    config.stream = launch.stream;
    config.attrs = &attribute;
    config.numAttrs = 1;
    return cudaLaunchKernelEx(&config, kernel, std::forward<CallArgs>(args)...);
}

// Every producer CTA must call this at least once or exit. This enables dependent scheduling but does not make
// producer writes visible to the consumer.
#ifdef BASALT_VOLTA
__device__ __forceinline__ void trigger_dependents() {}
__device__ __forceinline__ void wait_for_dependencies() {}
#else
__device__ __forceinline__ void trigger_dependents() { cudaTriggerProgrammaticLaunchCompletion(); }

// Call on every consumer control path before its first access to producer-dependent data.
__device__ __forceinline__ void wait_for_dependencies() { cudaGridDependencySynchronize(); }
#endif

// ---- host launch helpers ------------------------------------------------------------------------------------------

// AlwaysDynamic is for kernels that declare extern shared storage at every size.
template <int Bytes, auto Kernel, bool AlwaysDynamic = false>
int prepare_shared() {
    static_assert(Bytes >= 0 && Bytes <= 99 * 1024);
    if constexpr (Bytes > 48 * 1024 || (AlwaysDynamic && Bytes > 0)) {
        // The attribute belongs to the device's module copy of the kernel: set it once per device.
        constexpr int kMaxDevices = 16;
        static std::atomic<bool> done[kMaxDevices];
        static std::mutex lock;
        int device = 0;
        FP8_TMA_CUDA_CHECK(cudaGetDevice(&device));
        if (device < 0 || device >= kMaxDevices || !done[device].load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> guard(lock);
            if (device >= 0 && device < kMaxDevices && done[device].load(std::memory_order_relaxed)) return Bytes;
            FP8_TMA_CUDA_CHECK(cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Bytes));
            if (device >= 0 && device < kMaxDevices) done[device].store(true, std::memory_order_release);
        }
        return Bytes;
    } else {
        return AlwaysDynamic ? Bytes : 0;
    }
}

// Slice only when the selected kernel would exceed grid.y; this is not model chunking.
inline constexpr std::int32_t kCudaGridYLimit = 65'535;

template <class Launch>
void for_each_token_slice(std::int32_t tokens, std::int32_t columns_per_block, Launch&& launch) {
    const std::int64_t capacity = static_cast<std::int64_t>(columns_per_block) * kCudaGridYLimit;
    std::int32_t offset = 0;
    while (offset < tokens) {
        const std::int32_t count =
            static_cast<std::int32_t>(std::min<std::int64_t>(capacity, static_cast<std::int64_t>(tokens) - offset));
        launch(offset, count);
        offset += count;
    }
}

}  // namespace basalt::kernels::fp8_tma
