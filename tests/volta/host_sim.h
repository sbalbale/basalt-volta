// host_sim.h - run compat_test.cu on the CPU (no GPU context needed). Each CUDA thread is an OS thread; a warp's 32
// threads meet at a std::barrier inside every __shfl_*_sync, so the header's warp-collective code runs unchanged.
// Shared memory: function-static storage of a -no-pie binary, so a "shared address" is the pointer's low 32 bits.
// The header copy used here (hostsim/volta/volta_compat.cuh) is the real header with only its inline-asm primitives
// (ld/st.shared, dp4a) replaced by tools/xform_header.pl. Limits: x86 memory ordering is stronger than the GPU's, and
// alignment faults cannot happen, so ordering/alignment questions are answered on the GPU or by reading SASS.
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <atomic>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <thread>
#include <vector>

struct SimDim { unsigned x = 1, y = 1, z = 1; };
inline thread_local SimDim threadIdx, blockIdx, blockDim;
inline thread_local int sim_lane = 0, sim_warp = 0;

struct SimWarp {
    std::unique_ptr<std::barrier<>> bar;
    uint64_t slot[32];
};
struct SimBlock {
    std::unique_ptr<std::barrier<>> bar;
    std::vector<std::unique_ptr<SimWarp>> warps;
};
inline thread_local SimBlock* sim_block = nullptr;

inline float __uint_as_float(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
inline uint32_t __float_as_uint(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
inline float __int_as_float(int u) { float f; memcpy(&f, &u, 4); return f; }

template <class T> inline T sim_shfl(T v, int src) {
    static_assert(sizeof(T) <= 8, "shfl size");
    SimWarp* w = sim_block->warps[sim_warp].get();
    uint64_t raw = 0;
    memcpy(&raw, &v, sizeof(T));
    w->slot[sim_lane] = raw;
    w->bar->arrive_and_wait();
    const uint64_t r = w->slot[src & 31];
    w->bar->arrive_and_wait();
    T out;
    memcpy(&out, &r, sizeof(T));
    return out;
}
template <class T> inline T __shfl_sync(unsigned, T v, int src, int = 32) { return sim_shfl(v, src); }
template <class T> inline T __shfl_xor_sync(unsigned, T v, int m, int = 32) { return sim_shfl(v, sim_lane ^ m); }
inline void __syncwarp(unsigned = 0xffffffffu) { sim_block->warps[sim_warp]->bar->arrive_and_wait(); }
inline void __syncthreads() { sim_block->bar->arrive_and_wait(); }
inline void __threadfence_block() { std::atomic_thread_fence(std::memory_order_seq_cst); }
inline void __trap() { fprintf(stderr, "__trap\n"); abort(); }
inline long long clock64() {
    return (long long) (std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count() * 1.5);
}
inline unsigned long long atomicCAS(unsigned long long* p, unsigned long long cmp, unsigned long long v) {
    __atomic_compare_exchange_n(p, &cmp, v, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    return cmp;  // old value (cmp updated on failure, unchanged == old on success)
}
inline int atomicAdd(int* p, int v) { return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST); }
inline int atomicExch(int* p, int v) { return __atomic_exchange_n(p, v, __ATOMIC_SEQ_CST); }
inline size_t __cvta_generic_to_shared(const void* p) { return (size_t) (uint32_t) (uintptr_t) p; }
inline void* __cvta_shared_to_generic(size_t a) { return (void*) (uintptr_t) (uint32_t) a; }

// dp4a: PTX dp4a.atype.btype, a/b byte-wise (signed when .s32)
template <bool AU, bool BU> inline int sim_dp4a(uint32_t a, uint32_t b, int c) {
    int s = c;
    for (int i = 0; i < 4; ++i) {
        const int x = AU ? (int) ((a >> 8 * i) & 255) : (int) (int8_t) (a >> 8 * i);
        const int y = BU ? (int) ((b >> 8 * i) & 255) : (int) (int8_t) (b >> 8 * i);
        s = (int) ((uint32_t) s + (uint32_t) (x * y));
    }
    return s;
}
inline int __dp4a(int a, int b, int c) { return sim_dp4a<false, false>((uint32_t) a, (uint32_t) b, c); }
inline uint32_t sim_lds32(uint32_t a) { uint32_t v; memcpy(&v, (const void*) (uintptr_t) a, 4); return v; }
inline uint16_t sim_lds16(uint32_t a) { uint16_t v; memcpy(&v, (const void*) (uintptr_t) a, 2); return v; }
template <class V> inline void sim_sts(uint32_t a, const V& v) { memcpy((void*) (uintptr_t) a, &v, sizeof(V)); }

// ---- runtime API stand-ins (host memory) ----
inline cudaError_t sim_malloc(void** p, size_t n) { *p = aligned_alloc(256, (n + 255) / 256 * 256); return cudaSuccess; }
#define cudaMalloc(p, n) sim_malloc((void**) (p), (n))
#define cudaFree(p) (free((void*) (p)), cudaSuccess)
#define cudaMemcpy(d, s, n, k) (memcpy((d), (s), (n)), cudaSuccess)
#define cudaMemset(d, v, n) (memset((d), (v), (n)), cudaSuccess)
#define cudaDeviceSynchronize() cudaSuccess
#define cudaGetLastError() cudaSuccess
#define cudaDeviceSetLimit(a, b) cudaSuccess
#define cudaMemGetInfo(f, t) (*(f) = 0, *(t) = 0, cudaSuccess)
#define cudaGetErrorString(e) ((e) == cudaSuccess ? "success(host-sim)" : "error")

inline void sim_launch(SimDim grid, SimDim block, const std::function<void()>& body) {
    const int nt = (int) (block.x * block.y * block.z);
    const int nw = (nt + 31) / 32;
    for (unsigned bz = 0; bz < grid.z; ++bz)
        for (unsigned by = 0; by < grid.y; ++by)
            for (unsigned bx = 0; bx < grid.x; ++bx) {
                SimBlock B;
                B.bar = std::make_unique<std::barrier<>>(nt);
                for (int w = 0; w < nw; ++w) {
                    auto W = std::make_unique<SimWarp>();
                    W->bar = std::make_unique<std::barrier<>>(std::min(32, nt - 32 * w));
                    B.warps.push_back(std::move(W));
                }
                std::vector<std::thread> th;
                th.reserve(nt);
                for (int t = 0; t < nt; ++t)
                    th.emplace_back([&, t] {
                        sim_block = &B;
                        blockIdx = {bx, by, bz};
                        blockDim = block;
                        threadIdx = {(unsigned) (t % block.x), (unsigned) ((t / block.x) % block.y), (unsigned) (t / (block.x * block.y))};
                        sim_lane = t & 31;
                        sim_warp = t / 32;
                        body();
                    });
                for (auto& x : th) x.join();
            }
}
inline SimDim sim_dim(dim3 d) { return SimDim{d.x, d.y, d.z}; }
inline SimDim sim_dim(int x) { return SimDim{(unsigned) x, 1, 1}; }
#define LAUNCH(k, g, b, ...) sim_launch(sim_dim(g), sim_dim(b), [&] { k(__VA_ARGS__); })
#undef __shared__
#define __shared__ static
#ifndef __noinline__
#define __noinline__ __attribute__((noinline))
#endif
using std::signbit;
inline unsigned max(unsigned a, unsigned b) { return a > b ? a : b; }
inline int max(int a, int b) { return a > b ? a : b; }
inline unsigned min(unsigned a, unsigned b) { return a < b ? a : b; }
inline int min(int a, int b) { return a < b ? a : b; }
inline bool __isShared(const void*) { return false; }  // host: shared offsets and pointers coincide
