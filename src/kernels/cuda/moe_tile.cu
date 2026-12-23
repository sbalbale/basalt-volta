// src/kernels/cuda/moe_tile.cu - a decode window's routed experts on tensor cores (moe_ffn.hpp): expert_tile.cuh's
// products over moe_plan's groups, FP32 accumulation. NVFP4 runs on the pipelined kernels of kernels/cuda/expert_tma.cuh
// with f16 activation rows at xh_pos; MXFP8 on expert_tile.cuh's own kernels with bf16 rows at xh_pos. An entry's bits
// do not depend on the tile shape or the pairs beside it (expert_tile.cuh), so the shapes below serve every window.
#include "basalt/kernels/moe_ffn.hpp"

#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/expert_rows.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"
#include "kernels/cuda/expert_tma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdlib>
#include <mutex>
#include <utility>
#include <vector>

namespace basalt::kernels::moe {
namespace {

namespace xt = basalt::kernels::xt;

constexpr int kHidden = 2048, kFf = 512;   // the widths the kernels are built for (Qwen3.6-35B-A3B)
constexpr int kMaxTileDevs = 64;

void check_err(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

void check(const char* what) { check_err(cudaGetLastError(), what); }

// a thread a pair of one 16-value group: values j and j + 8 as one f16 word at the group's word j
template<bool PDL>
__global__ void rows_kernel(const float* __restrict__ x, int words, uint32_t* __restrict__ xh) {
    if constexpr (PDL) {
        pdl_wait();
        pdl_launch_dependents();
    }
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    const int g = i >> 3, j = i & 7;
    const __half2 h = __floats2half2_rn(x[(size_t) g * 16 + j], x[(size_t) g * 16 + j + 8]);
    xh[i] = *reinterpret_cast<const uint32_t*>(&h);
}

// the same pairs as one bf16 word (the MXFP8 products' activations)
__global__ void rows_bf16_kernel(const float* __restrict__ x, int words, uint32_t* __restrict__ xh) {
    pdl_wait();
    pdl_launch_dependents();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    const int g = i >> 3, j = i & 7;
    const __nv_bfloat162 h = __floats2bfloat162_rn(x[(size_t) g * 16 + j], x[(size_t) g * 16 + j + 8]);
    xh[i] = *reinterpret_cast<const uint32_t*>(&h);
}

// Gate/up: up to kSmallGateUp pairs on discrete GPUs stages FP32 rows directly (32 gate + 32 up rows by 8 entries over
// 4 stages, skipping rows_kernel); above that, rows_kernel packs f16 rows first. Discrete GPUs use full-K bulk CTA copies
// (16 + 16 rows by 8 entries, 1 stage) up to kBulkGateUp pairs, 32 + 32 rows by 16 entries (KS=512, 2 stages, 4 producer
// warps) up to kMidGateUp pairs, and 64 + 64 rows by 32 entries (2 stages, 4 producer warps) above. Compact integrated
// GPUs keep the single-producer shapes: full-K bulk copies below kCompactGateUp pairs, 32 + 32 by 16 (KS=512, 2 stages)
// up to kMidGateUp pairs, and 64 + 64 by 16 (3 stages) above.
using GateUpSmall = xt::TmaCfg<kHidden, 4, 8, 4, true, 256, 4>;
using GateUpSmallBulk = xt::TmaCfg<kHidden, 2, 8, 1, false, kHidden, 1>;
using GateUpMid = xt::TmaCfg<kHidden, 4, 16, 2, false, 512, 4>;
using GateUp = xt::TmaCfg<kHidden, 8, 32, 2, false, 256, 4>;
using GateUpMidCompact = xt::TmaCfg<kHidden, 4, 16, 2, false, 512>;
using GateUpCompact = xt::TmaCfg<kHidden, 8, 16, 3>;
constexpr int kSmallGateUp = 8;
constexpr int kBulkGateUp = 192;
constexpr int kCompactGateUp = 256;
constexpr int kMidGateUp = 1024;

// Down (ff == 512): discrete GPUs stream full-K weight slices via persistent bulk CTA copies with evict-first L2 hint over
// 2 stages, scaling from 64 rows by 8 entries (up to kSmallDown pairs, keeping wide SM counts filled) to 128 rows by 8
// entries (up to kMidDown pairs) and 64 rows by 16 entries above. Compact integrated GPUs use 32 rows by 8 entries
// (full-K bulk) below kCompactDown pairs and 128 rows by 16 entries from there. Tensor-parallel ff == 256 uses Down256
// below kWideDown pairs and DownWide256 from there.
using DownBulk = xt::TmaCfg<kFf, 2, 8, 2, false, kFf, 1>;
using DownBulk64 = xt::TmaCfg<kFf, 4, 8, 2, false, kFf, 1>;
using DownBulk128 = xt::TmaCfg<kFf, 8, 8, 2, false, kFf, 1>;
using DownBulk64T16 = xt::TmaCfg<kFf, 4, 16, 2, false, kFf, 1>;
using DownWide = xt::TmaCfg<kFf, 8, 16, 2>;
using Down256 = xt::TmaCfg<256, 4, 8, 2, false, 256, 1>;
using DownWide256 = xt::TmaCfg<256, 8, 16, 2>;
constexpr int kSmallDown = 16;
constexpr int kMidDown = 128;
constexpr int kCompactDown = 1024;
constexpr int kWideDown = 1024;
// Integrated GPUs up to this SM count keep the narrower compact tile schedule.
constexpr int kCompactSmMax = 64;

// MXFP8 (expert_tile.cuh's kernels; rows twice NVFP4's bytes): below kMxNarrow pairs 64 weight rows an item by 8 entries
// over three stages (more items: a few experts' rows still fill the card), then 128 rows by 8, 128 rows by 16 over two
// stages from kMxMid, and 64 rows by 32 from kMxWide, where most experts have more than 16 entries.
constexpr int kMxNarrow = 24, kMxMid = 128, kMxWide = 1024;
template<int K> using MxNarrow = xt::Cfg<xt::kMxfp8, K, 8, 64, 3>;
template<int K> using MxSmall = xt::Cfg<xt::kMxfp8, K, 8, 128, 3>;
template<int K> using MxMid = xt::Cfg<xt::kMxfp8, K, 16, 128, 2>;
template<int K> using MxWide = xt::Cfg<xt::kMxfp8, K, 32, 64, 2>;

// down_kernel's finish, never run here (fin is false): the pairs' rows are the call's output
struct NoFinish {
    int* tickets = nullptr;
    __device__ int seg(int) const { return 0; }
    __device__ int target(int) const { return 0; }
    __device__ void finish(int, int, int, int) const {}
};

xt::Plan plan_of(const TilePlan& p) {
    xt::Plan x;
    x.ptr = p.ptr;
    x.start = p.start;
    x.n_groups = p.n_groups;
    x.dst = p.dst;
    x.tok = p.tok;
    return x;
}

NativeExpertLayout layout_of(const Experts& e) {
    NativeExpertLayout L;
    const bool mx = e.type == xt::kMxfp8;
    L.gu_type = L.d_type = L.up_type = mx ? xt::kMxfp8 : xt::kNvfp4;
    L.n_embd = e.hidden;
    L.n_ff = e.ff;
    L.gu_row = L.up_row = mx ? (size_t) e.hidden / 128 * 132 : (size_t) e.hidden / 64 * 36;
    L.d_row = mx ? (size_t) e.ff / 128 * 132 : (size_t) e.ff / 64 * 36;
    L.up_off = (size_t) e.ff * L.gu_row;
    L.down_off = 2 * L.up_off;
    // NVFP4: expert_scale reads the FP32 tail (moe_ffn.hpp's tail_offset) at bytes - 16; MXFP8 has none
    L.bytes = L.down_off + (size_t) e.hidden * L.d_row + (mx ? 0 : 16);
    return L;
}

void ensure_smem(const void* kern, size_t smem) {
    if (smem <= 44 * 1024) return;
    static thread_local std::vector<std::pair<const void*, int>> set_kerns;
    int dev = 0;
    check_err(cudaGetDevice(&dev), "moe tile device");
    for (const auto& kd : set_kerns) {
        if (kd.first == kern && kd.second == dev) return;
    }
    check_err(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem), "moe tile smem");
    set_kerns.emplace_back(kern, dev);
}

// Launches a kernel in the mode matching the PDL launch state: only the PDL instantiation emits griddepcontrol.wait /
// launch_dependents, while the plain instantiation avoids wait overhead when PDL is off.
template<typename KT, typename KF, typename... Args>
void launch_kernel_mode(bool pdl, KT kt, KF kf, dim3 grid, dim3 block, size_t smem, cudaStream_t s, Args... args) {
    if (pdl)
        launch_pdl(kt, grid, block, smem, s, args...);
    else {
        (void) pdl_consume_plain();   // the plain launch takes one plain allowance, as launch_pdl's plain branch does
        kf<<<grid, block, smem, s>>>(args...);
    }
}

template<typename KT, typename KF, typename... Args>
void launch_tile(KT kt, KF kf, dim3 grid, dim3 block, size_t smem, cudaStream_t s, Args... args) {
    const bool pdl = pdl_will_launch((const void*) kt);
    ensure_smem(pdl ? (const void*) kt : (const void*) kf, smem);
    launch_kernel_mode(pdl, kt, kf, grid, block, smem, s, args...);
}

void launch_rows_f16(const float* x, int rows, uint16_t* xh, cudaStream_t s) {
    const int words = rows * kHidden / 2;
    if (words <= 0) return;
    launch_tile(rows_kernel<true>, rows_kernel<false>, dim3((unsigned) ((words + 255) / 256)), dim3(256), 0, s, x,
                words, reinterpret_cast<uint32_t*>(xh));
}

bool compact_sm() {
    static thread_local int cached_dev = -1;
    static thread_local bool cached = false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        cached_dev = -1;
        cached = false;
        return false;
    }
    if (cached_dev != dev) {
        int integrated = 0, sms = 0;
        if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev) == cudaSuccess
            && cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess) {
            cached = integrated != 0 && sms > 0 && sms <= kCompactSmMax;
            cached_dev = dev;
        } else {
            (void) cudaGetLastError();
            cached_dev = -1;
            cached = false;
        }
    }
    return cached;
}

template<class C>
void mx_gate_up_one(const Experts& e, const TilePlan& p, const uint16_t* xh, uint16_t* h, cudaStream_t s) {
    const int items = xt::max_tiles(p.pairs, e.n_expert, C::TT) * (2 * e.ff / C::ROWS);
    launch_tile(xt::gate_up_kernel<xt::kMxfp8, kHidden, C, true>, xt::gate_up_kernel<xt::kMxfp8, kHidden, C, false>,
                dim3((unsigned) items), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), layout_of(e), xh, h);
}

template<int K, class C>
void mx_down_one(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, cudaStream_t s) {
    const int items = xt::max_tiles(p.pairs, e.n_expert, C::TT) * (kHidden / C::ROWS);
    launch_tile(xt::down_kernel<xt::kMxfp8, K, C, NoFinish, true>, xt::down_kernel<xt::kMxfp8, K, C, NoFinish, false>,
                dim3((unsigned) items), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), layout_of(e), h, y, NoFinish{}, false);
}

// Persistent kernel shared-memory attribute and occupancy cache, per (kernel, device).
template<class C, auto KT, auto KF>
int persistent_grid(int items, bool pdl) {
    static std::mutex mu;
    static std::atomic<bool> ready[kMaxTileDevs] = {};
    static int res_pdl[kMaxTileDevs] = {};
    static int res_plain[kMaxTileDevs] = {};
    int dev = 0;
    check_err(cudaGetDevice(&dev), "moe tile device");
    int resident = 0;
    if (dev >= 0 && dev < kMaxTileDevs && ready[dev].load(std::memory_order_acquire)) {
        resident = pdl ? res_pdl[dev] : res_plain[dev];
    } else {
        std::lock_guard<std::mutex> lock(mu);
        if (dev >= 0 && dev < kMaxTileDevs && ready[dev].load(std::memory_order_relaxed)) {
            resident = pdl ? res_pdl[dev] : res_plain[dev];
        } else {
            if (C::SMEM > 44 * 1024) {
                check_err(cudaFuncSetAttribute((const void*) KT, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) C::SMEM),
                          "moe tile smem");
                check_err(cudaFuncSetAttribute((const void*) KF, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) C::SMEM),
                          "moe tile smem");
            }
            int sms = 0, per_t = 0, per_f = 0;
            check_err(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev), "moe tile sms");
            check_err(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_t, (const void*) KT, C::NT, C::SMEM),
                      "moe tile occ");
            check_err(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_f, (const void*) KF, C::NT, C::SMEM),
                      "moe tile occ");
            const int rt = sms * (per_t > 0 ? per_t : 1);
            const int rf = sms * (per_f > 0 ? per_f : 1);
            if (dev >= 0 && dev < kMaxTileDevs) {
                res_pdl[dev] = rt;
                res_plain[dev] = rf;
                ready[dev].store(true, std::memory_order_release);
            }
            resident = pdl ? rt : rf;
        }
    }
    return items < resident ? items : resident;
}

template<class C>
int gate_up_items(const Experts& e, const TilePlan& p) { return xt::max_tiles(p.pairs, e.n_expert, C::TT) * (2 * e.ff / C::ROWS); }

template<class C>
void gate_up_one(const Experts& e, const TilePlan& p, const void* xh, uint16_t* h, cudaStream_t s) {
    auto* kt = xt::gate_up_tma<kHidden, C, true>;
    auto* kf = xt::gate_up_tma<kHidden, C, false>;
    const bool pdl = pdl_will_launch((const void*) kt);
    const int grid = persistent_grid<C, xt::gate_up_tma<kHidden, C, true>, xt::gate_up_tma<kHidden, C, false>>(
        gate_up_items<C>(e, p), pdl);
    launch_kernel_mode(pdl, kt, kf, dim3((unsigned) grid), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), layout_of(e),
                       xh, h);
}

template<int K, class C>
void down_one(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, cudaStream_t s) {
    auto* kt = xt::down_tma<K, C, true>;
    auto* kf = xt::down_tma<K, C, false>;
    const int items = xt::max_tiles(p.pairs, e.n_expert, C::TT) * (kHidden / C::ROWS);
    const bool pdl = pdl_will_launch((const void*) kt);
    const int grid = persistent_grid<C, xt::down_tma<K, C, true>, xt::down_tma<K, C, false>>(items, pdl);
    launch_kernel_mode(pdl, kt, kf, dim3((unsigned) grid), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), layout_of(e),
                       h, y);
}

void check_shape(const Experts& e, const TilePlan& p, const char* what) {
    if (e.hidden != kHidden || (e.ff != kFf && e.ff != 256) || e.n_expert <= 0 || e.n_expert > xt::kMaxGroups ||
        p.pairs > kPlanMaxPairs || (e.type != xt::kNvfp4 && e.type != xt::kMxfp8)) {
        basalt::log::error("basalt", "%s: type %d, hidden %d, width %d, %d experts, %d pairs (built for NVFP4 / MXFP8 %d x %d/256, "
                           "%d experts)", what, e.type, e.hidden, e.ff, e.n_expert, p.pairs, kHidden, kFf, xt::kMaxGroups);
        std::abort();
    }
}

}  // namespace

#ifdef BASALT_VOLTA
// basalt-volta: NVFP4 experts through expert_tile.cuh's cp.async kernels (the peer tier's shapes), whose entries carry the
// TMA kernels' bits; defined at the end of the file
static void volta_gate_up(const Experts& e, const TilePlan& p, const float* x, int rows, uint16_t* xh, uint16_t* h, cudaStream_t s);
static void volta_down(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, cudaStream_t s);
#endif
void gate_up_tile(const Experts& e, const TilePlan& p, const float* x, int rows, uint16_t* xh, uint16_t* h, void* stream) {
    if (p.pairs <= 0) return;
    check_shape(e, p, "moe gate_up_tile");
    const cudaStream_t s = (cudaStream_t) stream;
    if (e.type == xt::kMxfp8) {
        const int words = rows * kHidden / 2;
        launch_pdl(rows_bf16_kernel, dim3((unsigned) ((words + 255) / 256)), dim3(256), 0, s, x, words,
                   reinterpret_cast<uint32_t*>(xh));
        if (p.pairs < kMxNarrow) mx_gate_up_one<MxNarrow<kHidden>>(e, p, xh, h, s);
        else if (p.pairs < kMxMid) mx_gate_up_one<MxSmall<kHidden>>(e, p, xh, h, s);
        else if (p.pairs < kMxWide) mx_gate_up_one<MxMid<kHidden>>(e, p, xh, h, s);
        else mx_gate_up_one<MxWide<kHidden>>(e, p, xh, h, s);
        check("moe gate_up_tile");
        return;
    }
#ifdef BASALT_VOLTA
    volta_gate_up(e, p, x, rows, xh, h, s);
    check("moe gate_up_tile");
    return;
#endif
    if (compact_sm()) {
        launch_rows_f16(x, rows, xh, s);
        if (p.pairs < kCompactGateUp) gate_up_one<GateUpSmallBulk>(e, p, xh, h, s);
        else if (p.pairs <= kMidGateUp) gate_up_one<GateUpMidCompact>(e, p, xh, h, s);
        else gate_up_one<GateUpCompact>(e, p, xh, h, s);
    } else if (p.pairs <= kSmallGateUp) {
        gate_up_one<GateUpSmall>(e, p, x, h, s);
    } else {
        launch_rows_f16(x, rows, xh, s);
        if (p.pairs <= kBulkGateUp) gate_up_one<GateUpSmallBulk>(e, p, xh, h, s);
        else if (p.pairs <= kMidGateUp) gate_up_one<GateUpMid>(e, p, xh, h, s);
        else gate_up_one<GateUp>(e, p, xh, h, s);
    }
    check("moe gate_up_tile");
}

void down_tile(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, void* stream) {
    if (p.pairs <= 0) return;
    check_shape(e, p, "moe down_tile");
    const cudaStream_t s = (cudaStream_t) stream;
    if (e.type == xt::kMxfp8) {
        if (e.ff == 256) {
            if (p.pairs < kMxNarrow) mx_down_one<256, MxNarrow<256>>(e, p, h, y, s);
            else if (p.pairs < kMxMid) mx_down_one<256, MxSmall<256>>(e, p, h, y, s);
            else if (p.pairs < kMxWide) mx_down_one<256, MxMid<256>>(e, p, h, y, s);
            else mx_down_one<256, MxWide<256>>(e, p, h, y, s);
        } else {
            if (p.pairs < kMxNarrow) mx_down_one<kFf, MxNarrow<kFf>>(e, p, h, y, s);
            else if (p.pairs < kMxMid) mx_down_one<kFf, MxSmall<kFf>>(e, p, h, y, s);
            else if (p.pairs < kMxWide) mx_down_one<kFf, MxMid<kFf>>(e, p, h, y, s);
            else mx_down_one<kFf, MxWide<kFf>>(e, p, h, y, s);
        }
        check("moe down_tile");
        return;
    }
#ifdef BASALT_VOLTA
    volta_down(e, p, h, y, s);
    check("moe down_tile");
    return;
#endif
    if (e.ff == 256) {
        if (p.pairs < kWideDown) down_one<256, Down256>(e, p, h, y, s);
        else down_one<256, DownWide256>(e, p, h, y, s);
    } else if (compact_sm()) {
        if (p.pairs < kCompactDown) down_one<kFf, DownBulk>(e, p, h, y, s);
        else down_one<kFf, DownWide>(e, p, h, y, s);
    } else if (p.pairs <= kSmallDown) {
        down_one<kFf, DownBulk64>(e, p, h, y, s);
    } else if (p.pairs <= kMidDown) {
        down_one<kFf, DownBulk128>(e, p, h, y, s);
    } else {
        down_one<kFf, DownBulk64T16>(e, p, h, y, s);
    }
    check("moe down_tile");
}

// ---- the peer tier's launches: any layout tile_layout_ok accepts, the cp.async kernels of expert_tile.cuh ----------------
namespace {

// the widths the launches are built for: {hidden, expert width}
constexpr int kInkWidth = 2304, kInkFf = 1152;

// The tile shapes by the call's pairs: the fewest take shallow 8-entry tiles, a few more deeper pipelines (NVFP4 gate/up) or
// wider items (MXFP8), more 16-entry tiles, a wide batch 32-entry tiles. Every shape gives an entry the same bits.
constexpr int kLNarrow = 24, kLSmall = 128, kLWide = 1024;
template<int TY, int K> using LNarrow = xt::Cfg<TY, K, 8, 64, 3>;
template<int TY, int K> using LSmall = xt::Cfg<TY, K, 8, TY == xt::kNvfp4 ? 64 : 128, 3>;
template<int TY, int K> using LSmallGu = xt::Cfg<TY, K, 8, TY == xt::kNvfp4 ? 64 : 128, TY == xt::kNvfp4 ? 8 : 3>;
template<int TY, int K> using LMid = xt::Cfg<TY, K, 16, 128, 2>;
template<int TY, int K> using LWide = xt::Cfg<TY, K, 32, TY == xt::kNvfp4 ? 128 : 64, 2>;

template<int TY, int KH, int KF, class C>
void layout_gate_up_one(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* xh, uint16_t* h,
                        cudaStream_t s) {
    const int items = xt::max_tiles(p.pairs, n_expert, C::TT) * (2 * KF / C::ROWS);
    launch_tile(xt::gate_up_kernel<TY, KH, C, true>, xt::gate_up_kernel<TY, KH, C, false>, dim3((unsigned) items),
                dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), L, xh, h);
}

template<int TY, int KH, int KF, class C>
void layout_down_one(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* h, float* y, cudaStream_t s) {
    const int items = xt::max_tiles(p.pairs, n_expert, C::TT) * (KH / C::ROWS);
    launch_tile(xt::down_kernel<TY, KF, C, NoFinish, true>, xt::down_kernel<TY, KF, C, NoFinish, false>,
                dim3((unsigned) items), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), L, h, y, NoFinish{}, false);
}

template<int TY, int KH, int KF>
void layout_gate_up_by_pairs(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* xh, uint16_t* h,
                             cudaStream_t s) {
    if (p.pairs < kLNarrow) layout_gate_up_one<TY, KH, KF, LNarrow<TY, KH>>(L, n_expert, p, xh, h, s);
    else if (p.pairs < kLSmall) layout_gate_up_one<TY, KH, KF, LSmallGu<TY, KH>>(L, n_expert, p, xh, h, s);
    else if (p.pairs < kLWide) layout_gate_up_one<TY, KH, KF, LMid<TY, KH>>(L, n_expert, p, xh, h, s);
    else layout_gate_up_one<TY, KH, KF, LWide<TY, KH>>(L, n_expert, p, xh, h, s);
}

template<int TY, int KH, int KF>
void layout_down_by_pairs(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* h, float* y,
                          cudaStream_t s) {
    if (p.pairs < kLNarrow) {   // the NVFP4 down's small shape is the narrow one
        if (TY == xt::kNvfp4) layout_down_one<TY, KH, KF, LSmall<TY, KF>>(L, n_expert, p, h, y, s);
        else layout_down_one<TY, KH, KF, LNarrow<TY, KF>>(L, n_expert, p, h, y, s);
    } else if (p.pairs < kLSmall) {
        layout_down_one<TY, KH, KF, LSmall<TY, KF>>(L, n_expert, p, h, y, s);
    } else if (p.pairs < kLWide) {
        layout_down_one<TY, KH, KF, LMid<TY, KF>>(L, n_expert, p, h, y, s);
    } else {
        layout_down_one<TY, KH, KF, LWide<TY, KF>>(L, n_expert, p, h, y, s);
    }
}

// rows_kernel / rows_bf16_kernel whose blocks past `rblocks` copy `n_words` words from src to dst instead
template<bool BF>
__global__ void rows_xh_copy_kernel(const float* __restrict__ x, int words, unsigned rblocks, const uint32_t* __restrict__ src,
                                    uint32_t* __restrict__ dst, int n_words, uint32_t* __restrict__ xh) {
    if (blockIdx.x >= rblocks) {
        const int w = (int) (blockIdx.x - rblocks) * blockDim.x + threadIdx.x;
        if (w < n_words) dst[w] = src[w];
        return;
    }
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    const int g = i >> 3, j = i & 7;
    uint32_t v;
    if constexpr (BF) {
        const __nv_bfloat162 h = __floats2bfloat162_rn(x[(size_t) g * 16 + j], x[(size_t) g * 16 + j + 8]);
        v = *reinterpret_cast<const uint32_t*>(&h);
    } else {
        const __half2 h = __floats2half2_rn(x[(size_t) g * 16 + j], x[(size_t) g * 16 + j + 8]);
        v = *reinterpret_cast<const uint32_t*>(&h);
    }
    xh[i] = v;
}

bool layout_dims_ok(const NativeExpertLayout& L) {
    return (L.n_embd == kHidden && L.n_ff == kFf) || (L.n_embd == kInkWidth && L.n_ff == kInkFf);
}

}  // namespace

bool tile_layout_ok(const NativeExpertLayout& L) {
    if ((L.gu_type != xt::kNvfp4 && L.gu_type != xt::kMxfp8) || L.up_type != L.gu_type || L.d_type != L.gu_type) return false;
    if (!layout_dims_ok(L) || L.gelu) return false;
    const bool mx = L.gu_type == xt::kMxfp8;
    const size_t gu = mx ? (size_t) L.n_embd / 128 * 132 : (size_t) L.n_embd / 64 * 36;
    const size_t d = mx ? (size_t) L.n_ff / 128 * 132 : (size_t) L.n_ff / 64 * 36;
    return L.gu_row == gu && L.up_row == gu && L.d_row == d && L.up_off == (size_t) L.n_ff * gu && L.down_off == 2 * L.up_off;
}

size_t tile_row_bytes(int64_t n_embd) { return (size_t) n_embd * 2; }

void rows_xh(const NativeExpertLayout& L, const float* x, int rows, uint16_t* xh, const void* src, void* dst, int n_words,
             void* stream) {
    const int words = rows * (int) L.n_embd / 2;
    const unsigned rblocks = (unsigned) ((words + 255) / 256), cblocks = (unsigned) ((n_words + 255) / 256);
    if (rblocks + cblocks == 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    if (L.gu_type == xt::kMxfp8)
        rows_xh_copy_kernel<true><<<rblocks + cblocks, 256, 0, s>>>(x, words, rblocks, (const uint32_t*) src, (uint32_t*) dst,
                                                                    n_words, reinterpret_cast<uint32_t*>(xh));
    else
        rows_xh_copy_kernel<false><<<rblocks + cblocks, 256, 0, s>>>(x, words, rblocks, (const uint32_t*) src, (uint32_t*) dst,
                                                                     n_words, reinterpret_cast<uint32_t*>(xh));
    check("moe rows_xh");
}

void gate_up_layout(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* xh, uint16_t* h, void* stream) {
    if (p.pairs <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    const bool mx = L.gu_type == xt::kMxfp8, ink = L.n_embd == kInkWidth;
    if (mx) {
        if (ink) layout_gate_up_by_pairs<xt::kMxfp8, kInkWidth, kInkFf>(L, n_expert, p, xh, h, s);
        else layout_gate_up_by_pairs<xt::kMxfp8, kHidden, kFf>(L, n_expert, p, xh, h, s);
    } else {
        if (ink) layout_gate_up_by_pairs<xt::kNvfp4, kInkWidth, kInkFf>(L, n_expert, p, xh, h, s);
        else layout_gate_up_by_pairs<xt::kNvfp4, kHidden, kFf>(L, n_expert, p, xh, h, s);
    }
    check("moe gate_up_layout");
}

void down_layout(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* h, float* y, void* stream) {
    if (p.pairs <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    const bool mx = L.gu_type == xt::kMxfp8, ink = L.n_embd == kInkWidth;
    if (mx) {
        if (ink) layout_down_by_pairs<xt::kMxfp8, kInkWidth, kInkFf>(L, n_expert, p, h, y, s);
        else layout_down_by_pairs<xt::kMxfp8, kHidden, kFf>(L, n_expert, p, h, y, s);
    } else {
        if (ink) layout_down_by_pairs<xt::kNvfp4, kInkWidth, kInkFf>(L, n_expert, p, h, y, s);
        else layout_down_by_pairs<xt::kNvfp4, kHidden, kFf>(L, n_expert, p, h, y, s);
    }
    check("moe down_layout");
}

void warm_layout(const NativeExpertLayout& L, int n_expert, const TilePlan& p, uint16_t* xh, uint16_t* h, float* y, void* stream) {
    TilePlan w = p;
    for (const int pairs : {1, kLNarrow, kLSmall, kLWide}) {
        w.pairs = pairs;
        gate_up_layout(L, n_expert, w, xh, h, stream);
        down_layout(L, n_expert, w, h, y, stream);
    }
}

#ifdef BASALT_VOLTA
// basalt-volta: NVFP4 experts for a few entries a tile on CUDA cores (shapes and numerics below).
namespace vx {
// basalt-volta NVFP4 experts on CUDA cores, a few entries a tile. Each output channel gets a quad of lanes (gate/up: its
// gate and up rows; down: two channels 8 apart). Lane c of the quad reads code words 1 + c and 5 + c of every 36-byte
// block, i.e. half q = c & 1 of sub-blocks h = c >> 1 and h + 2, so it holds only chains 2q and 2q + 1. KS warps split
// K and their chain partials add in shared memory in a fixed order (ks = 0, 1, ...), then the quad's in a butterfly.
// Numerics as expert_tile.cuh: chain m is the fp32 sum of the exact products of pairs 2m, 2m + 1 of every 16-value
// sub-block, the output (c0 + c1) + (c2 + c3) times the expert's scale. Only the order of a chain's adds differs. The
// decoded weight is the f16 product (e2m1 x 2^-14) x ue4m3. It is exact: at most 5 significant bits, never below f16's
// 2^-24. So every fp32 product and sum is HEAD's times 2^-14 exactly; nothing nears fp32's subnormals. The output scales
// back by 2^14 (exact) before the expert scale. Each block stages the entries' activation rows in shared memory,
// in natural order, as fp32 (f16 past 2 entries a pass). Each warp stages its 16 weight rows a batch of 4 blocks
// at a time: 144-byte pieces, loaded as whole uint4 sectors.
constexpr int kTT = 8;   // entries a tile (the planner's tiles of 8)
__device__ __forceinline__ float2 h2f(uint32_t u) { return __half22float2(*reinterpret_cast<const __half2*>(&u)); }
__device__ __forceinline__ uint32_t ld32(const uint8_t* p) { return __ldg(reinterpret_cast<const uint32_t*>(p)); }

// The two UE4M3 scales at bytes 0 and 2 of sw (bit 7 ignored, 0x7F as 0) as f16 pairs {s, s}: the bytes shifted into
// f16 fields are the scale times 2^-8 (normal and subnormal alike), times 256 exact.
__device__ __forceinline__ void scales2(uint32_t sw, uint32_t& s_lo, uint32_t& s_hi) {
    const uint32_t m = sw & 0x007F007Fu;
    const uint32_t nan = ((m + 0x00010001u) >> 7) & 0x00010001u;    // 1 where the byte was 0x7F
    const uint32_t b = (m << 7) & ~(nan * 0xFFFFu);
    const uint32_t s = xt::hmul2_u(b, 0x5C005C00u);                // x 256
    s_lo = __byte_perm(s, 0, 0x1010);
    s_hi = __byte_perm(s, 0, 0x3232);
}
// a code word's 8 weights (bytes j = 0..3), times 2^-14 as fp32: w[0] = (byte 0 lo, byte 2 lo), w[1] = (0 hi, 2 hi),
// w[2] = (1 lo, 3 lo), w[3] = (1 hi, 3 hi). The e2m1 bits are volta::cvt_f16x2_e2m1x2's (value x 2^-14); the rotates
// (funnel shifts: the ALU pipe, not IMAD) put nothing else under the masks.
__device__ __forceinline__ uint32_t rotl(uint32_t w, int s) { return __funnelshift_l(w, w, s); }
__device__ __forceinline__ void decode_word(uint32_t w, uint32_t s2, float2 (&o)[4]) {
    uint32_t p[4];
    p[0] = (rotl(w, 9) & 0x0E000E00u) | (rotl(w, 12) & 0x80008000u);
    p[1] = (rotl(w, 5) & 0x0E000E00u) | (rotl(w, 8) & 0x80008000u);
    p[2] = (rotl(w, 1) & 0x0E000E00u) | (rotl(w, 4) & 0x80008000u);
    p[3] = (rotl(w, 29) & 0x0E000E00u) | (w & 0x80008000u);
#pragma unroll
    for (int k = 0; k < 4; ++k) o[k] = h2f(xt::hmul2_u(p[k], s2));
}
// chains 2q, 2q + 1 of one entry over a code word: a = values 4q .. 4q + 3 of the sub-block, b = 8 + 4q ..
__device__ __forceinline__ void fma_word(const float2 (&w)[4], const float4& a, const float4& b, float& c0, float& c1) {
    c0 = fmaf(w[3].x, b.y, fmaf(w[1].x, b.x, fmaf(w[2].x, a.y, fmaf(w[0].x, a.x, c0))));
    c1 = fmaf(w[3].y, b.w, fmaf(w[1].y, b.z, fmaf(w[2].y, a.w, fmaf(w[0].y, a.z, c1))));
}

// activation rows in shared memory: fp32 (F32) or f16, natural order
template<bool F32>
struct Act {
    // a sub-block's values o .. o + 3 of row t (K values a row)
    __device__ __forceinline__ static float4 get(const void* xs, int idx) {
        if constexpr (F32) return reinterpret_cast<const float4*>(xs)[idx >> 2];
        else {
            const uint2 u = reinterpret_cast<const uint2*>(xs)[idx >> 2];
            const float2 a = h2f(u.x), b = h2f(u.y);
            return make_float4(a.x, a.y, b.x, b.y);
        }
    }
    // rows src(t) (pair layout, K f16) of entries t < m into xs in natural order
    template<int K, class F>
    __device__ __forceinline__ static void stage(void* xs, int m, F src) {
        constexpr int W = K / 8;   // uint4 a row: half a 16-value group each (words 4 hh .. 4 hh + 3)
        for (int k = threadIdx.x; k < m * W; k += blockDim.x) {
            const int t = k / W, o = k - t * W;
            const uint4 v = __ldg(src(t) + o);
            const int base = t * K + (o >> 1) * 16 + (o & 1) * 4;   // values j (lo halves) and j + 8 (hi halves)
            const uint32_t lo01 = __byte_perm(v.x, v.y, 0x5410), lo23 = __byte_perm(v.z, v.w, 0x5410);
            const uint32_t hi01 = __byte_perm(v.x, v.y, 0x7632), hi23 = __byte_perm(v.z, v.w, 0x7632);
            if constexpr (F32) {
                float4* d = reinterpret_cast<float4*>(xs);
                const float2 a = h2f(lo01), b = h2f(lo23), c = h2f(hi01), e = h2f(hi23);
                d[base >> 2] = make_float4(a.x, a.y, b.x, b.y);
                d[(base + 8) >> 2] = make_float4(c.x, c.y, e.x, e.y);
            } else {
                uint2* d = reinterpret_cast<uint2*>(xs);
                d[base >> 2] = make_uint2(lo01, lo23);
                d[(base + 8) >> 2] = make_uint2(hi01, hi23);
            }
        }
    }
};

// the item's tile (warp 0 finds it) -> gi, e0, n for the block
__device__ __forceinline__ void tile_of(const xt::Plan& P, int tile, int& gi, int& e0, int& n) {
    __shared__ int s_t[3];
    if (threadIdx.x < 32) xt::find_tile<kTT>(P, tile, s_t);
    __syncthreads();
    gi = s_t[0], e0 = s_t[1], n = s_t[2];
}

// the quad's two rows' chain partials acc[t][r][k] (chain 2q + k) -> lanes' row outputs (x 2^-14): xor 2 halves the
// rows (lane bit 1 keeps row h), then (c0 + c1) or (c2 + c3) and xor 1 completes it; o is the other row's output.
template<int NT>
__device__ __forceinline__ void quad_sum(const float (&acc)[NT][2][2], int c, float (&f)[NT], float (&o)[NT]) {
    const bool h = c & 2;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float k[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float mv = h ? acc[t][1][j] : acc[t][0][j], ov = h ? acc[t][0][j] : acc[t][1][j];
            k[j] = mv + __shfl_xor_sync(0xffffffffu, ov, 2);
        }
        const float s = __fadd_rn(k[0], k[1]);                     // (c0 + c1) on q = 0 lanes, (c2 + c3) on q = 1
        f[t] = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 1));  // row h's output
        o[t] = __shfl_xor_sync(0xffffffffu, f[t], 2);
    }
}


// A warp's 16 weight rows, a 144-byte piece of each a batch (4 blocks: 9 uint4 a row, 144 a warp, 4.5 a lane), staged
// kWsRow bytes apart (the quads' words then fall in distinct banks).
constexpr int kWsRow = 176, kWsWarp = 16 * kWsRow;
struct Pieces {
    uint32_t go[5], so[5];   // the lane's pieces: byte offsets in the blob (batch 0), in the warp's rows
    uint4 v[5];
    template<class RowOff>
    __device__ __forceinline__ void init(int lane, RowOff row_off) {
#pragma unroll
        for (int k = 0; k < 5; ++k) {
            const int p = min(lane + 32 * k, 143), r = p / 9, part = p - 9 * r;
            go[k] = row_off(r) + 16 * part;
            so[k] = r * kWsRow + 16 * part;
        }
    }
    __device__ __forceinline__ void load(const uint8_t* blob, int boff, int lane) {
#pragma unroll
        for (int k = 0; k < 5; ++k)
            if (k < 4 || lane < 16) v[k] = __ldg(reinterpret_cast<const uint4*>(blob + go[k] + boff));
    }
    __device__ __forceinline__ void store(uint8_t* ws, int lane) const {
#pragma unroll
        for (int k = 0; k < 5; ++k)
            if (k < 4 || lane < 16) *reinterpret_cast<uint4*>(ws + so[k]) = v[k];
    }
};

// rows r0, r1 of the warp's staged pieces, block jb: chain partials of m <= NT entries (rows xs at value x0 + t K)
template<int NT, bool F32, int K>
__device__ __forceinline__ void block_fma(const uint8_t* ws, int r0, int r1, int jb, int c, int hb, const void* xs, int x0,
                                          int m, float (&acc)[NT][2][2]) {
    float2 w[2][2][4];   // [row][sub-block h, h + 2][pair]
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const uint8_t* blk = ws + (r ? r1 : r0) * kWsRow + jb * 36;
        uint32_t sl, sh;
        scales2(*reinterpret_cast<const uint32_t*>(blk) >> (8 * hb), sl, sh);
        decode_word(*reinterpret_cast<const uint32_t*>(blk + 4 + 4 * c), sl, w[r][0]);
        decode_word(*reinterpret_cast<const uint32_t*>(blk + 20 + 4 * c), sh, w[r][1]);
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t > 0 && t >= m) break;
        const int xi = x0 + t * K;
        const float4 a0 = Act<F32>::get(xs, xi), b0v = Act<F32>::get(xs, xi + 8);
        const float4 a1 = Act<F32>::get(xs, xi + 32), b1v = Act<F32>::get(xs, xi + 40);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            fma_word(w[r][0], a0, b0v, acc[t][r][0], acc[t][r][1]);
            fma_word(w[r][1], a1, b1v, acc[t][r][0], acc[t][r][1]);
        }
    }
}

// The shapes. Gate/up: a group of 8 channels (warp rows 0..7 their gate rows, 8..15 the up rows), KS = 2 warps over K
// (16 blocks each), 4 groups a block. Down: a group of 16 channels (one row each), KS = 2 (4 blocks each) below 4
// entries a pass, else 1; 4 groups a block. Past 2 entries a pass the rows stage as f16 (the shared memory).
template<bool GU, int NT>
struct Cfg {
    static constexpr int K = GU ? kHidden : kFf, NB = K / 64, ROWB = NB * 36;
    static constexpr int KS = GU ? 2 : NT >= 4 ? 1 : 2, CG = GU ? 8 / 2 : 4, WARPS = KS * CG, THREADS = 32 * WARPS;
    static constexpr int BPW = NB / KS, NBAT = BPW / 4;
    static constexpr int CH = GU ? 8 : 16, CHB = CG * CH;
    static constexpr bool F32 = NT <= 2;
    static constexpr int XS = NT * K * (F32 ? 4 : 2);
    static constexpr int WS = WARPS * kWsWarp, RED = WARPS * NT * 4 * 32 * 4;
    static constexpr int SMEM = XS + (WS > RED ? WS : RED);
    static constexpr int MINB = NT <= 1 ? 3 : NT <= 2 ? 2 : NT <= 4 ? 2 : 1;   // blocks an SM (registers <= 85 at 3, 128 at 2)
    static_assert(BPW % 4 == 0, "batches of 4 blocks");
};
constexpr int kGuCh = Cfg<true, 1>::CHB, kDnCh = Cfg<false, 1>::CHB;

// NT: the entries a pass (a tile of more takes several passes over its rows; the launcher picks NT >= the window's
// rows). GU: gate/up -> H (f16, SwiGLU, at xh_pos); else down -> out (fp32, out[dst][n_embd]).
template<bool GU, int NT>
__global__ void __launch_bounds__(Cfg<GU, NT>::THREADS, Cfg<GU, NT>::MINB)
expert_kernel(xt::Plan P, NativeExpertLayout L, const uint16_t* __restrict__ X, uint16_t* __restrict__ H, float* __restrict__ out) {
    using C = Cfg<GU, NT>;
    extern __shared__ __align__(16) uint8_t smem[];
    const int nblk = (int) (GU ? L.n_ff : L.n_embd) / C::CHB;
    const int tile = (int) blockIdx.x / nblk, rblk = (int) blockIdx.x - tile * nblk;
    int gi, e0, n;
    tile_of(P, tile, gi, e0, n);
    if (gi < 0) return;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(P.ptr[gi]);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = w / C::KS, ks = w - g * C::KS;
    const int c = lane & 3, q = c & 1, hb = c >> 1, ch = lane >> 2;
    const int cb = rblk * C::CHB + g * C::CH;   // the group's first channel
    const int kb0 = ks * C::BPW;                // the warp's first block
    uint8_t* ws = smem + C::XS + w * kWsWarp;
    float* red = reinterpret_cast<float*>(smem + C::XS);
    Pieces pc;
    pc.init(lane, [&](int r) {
        return GU ? (uint32_t) ((cb + (r & 7)) * C::ROWB + (r >> 3) * L.up_off) : (uint32_t) (L.down_off + (cb + r) * C::ROWB);
    });
    pc.load(blob, kb0 * 36, lane);
    const int xo = kb0 * 64 + hb * 16 + 4 * q;   // the lane's values in its first block: xo .. xo + 3, + 8; sub-block h + 2: + 32
    for (int t0 = 0; t0 < n; t0 += NT) {
        const int m = min(NT, n - t0);
        if (t0 > 0) {
            __syncthreads();   // the last pass's rows and partials read
            pc.load(blob, kb0 * 36, lane);
        }
        if constexpr (GU)
            Act<C::F32>::template stage<C::K>(smem, m, [&](int t) { return reinterpret_cast<const uint4*>(X + (size_t) P.tok[e0 + t0 + t] * C::K); });
        else
            Act<C::F32>::template stage<C::K>(smem, m, [&](int t) { return reinterpret_cast<const uint4*>(X + (size_t) (e0 + t0 + t) * C::K); });
        __syncthreads();
        float acc[NT][2][2];
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int r = 0; r < 2; ++r) acc[t][r][0] = acc[t][r][1] = 0.0f;
#pragma unroll 1
        for (int b = 0; b < C::NBAT; ++b) {
            __syncwarp();
            pc.store(ws, lane);
            __syncwarp();
            if (b + 1 < C::NBAT) pc.load(blob, (kb0 + 4 * (b + 1)) * 36, lane);
#pragma unroll
            for (int jb = 0; jb < 4; ++jb) block_fma<NT, C::F32, C::K>(ws, ch, 8 + ch, jb, c, hb, smem, xo + (4 * b + jb) * 64, m, acc);
        }
        // the KS warps' partials, added in ks order by warp ks = 0 of the group
        __syncthreads();
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int v = 0; v < 4; ++v) red[((w * NT + t) * 4 + v) * 32 + lane] = acc[t][v >> 1][v & 1];
        __syncthreads();
        if (ks != 0) continue;
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                float s = acc[t][v >> 1][v & 1];
#pragma unroll
                for (int k = 1; k < C::KS; ++k) s = __fadd_rn(s, red[(((w + k) * NT + t) * 4 + v) * 32 + lane]);
                acc[t][v >> 1][v & 1] = s;
            }
        float f[NT], o[NT];
        quad_sum<NT>(acc, c, f, o);
        if constexpr (GU) {
            const float sg = xt::expert_scale<xt::kNvfp4>(blob, L, 0), su = xt::expert_scale<xt::kNvfp4>(blob, L, 1);
            const int pos = xt::xh_pos(cb + ch);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float gv = (hb ? o[t] : f[t]) * 16384.0f, uv = (hb ? f[t] : o[t]) * 16384.0f;
                if (t < m && (t & 3) == c)
                    H[(size_t) (e0 + t0 + t) * L.n_ff + pos] = __half_as_ushort(__float2half_rn(xt::swiglu(L, __fmul_rn(gv, sg), __fmul_rn(uv, su))));
            }
        } else {
            const float sd = xt::expert_scale<xt::kNvfp4>(blob, L, 2);
            const int nc = cb + ch + (hb ? 8 : 0);
#pragma unroll
            for (int t = 0; t < NT; ++t)
                if (t < m && (t & 1) == q) out[(size_t) P.dst[e0 + t0 + t] * L.n_embd + nc] = __fmul_rn(f[t] * 16384.0f, sd);
        }
    }
}

// launches (host): the kernel of NT entries a pass, its shared memory opted in once (past 48 KB, and the carveout that
// lets several blocks an SM hold it)
template<bool GU, int NT>
void launch(unsigned items, xt::Plan P, const NativeExpertLayout& L, const uint16_t* X, uint16_t* H, float* out, cudaStream_t s) {
    using C = Cfg<GU, NT>;
    static bool prepped = false;
    if (!prepped) {
        prepped = true;
        cudaFuncSetAttribute(expert_kernel<GU, NT>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
        cudaFuncSetAttribute(expert_kernel<GU, NT>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    }
    expert_kernel<GU, NT><<<items, C::THREADS, C::SMEM, s>>>(P, L, X, H, out);
}
// NT from a bound on a tile's entries (the window's rows: an expert takes a row once)
template<bool GU>
void launch_nt(int bound, unsigned items, xt::Plan P, const NativeExpertLayout& L, const uint16_t* X, uint16_t* H, float* out,
               cudaStream_t s) {
    if (bound <= 1) launch<GU, 1>(items, P, L, X, H, out, s);
    else if (bound <= 2) launch<GU, 2>(items, P, L, X, H, out, s);
    else if (bound <= 4) launch<GU, 4>(items, P, L, X, H, out, s);
    else launch<GU, 8>(items, P, L, X, H, out, s);
}
inline void gate_up(int bound, unsigned items, xt::Plan P, const NativeExpertLayout& L, const uint16_t* X, uint16_t* H, cudaStream_t s) {
    launch_nt<true>(bound, items, P, L, X, H, nullptr, s);
}
inline void down(int bound, unsigned items, xt::Plan P, const NativeExpertLayout& L, const uint16_t* Hin, float* out, cudaStream_t s) {
    launch_nt<false>(bound, items, P, L, Hin, nullptr, out, s);
}
}  // namespace vx

// the window's rows of the last volta_gate_up on this thread and its plan (volta_down's bound on a tile's entries)
struct RowsHint {
    const int32_t* start = nullptr;
    int pairs = 0, rows = 0;
};
thread_local RowsHint g_rows_hint;

static void volta_gate_up(const Experts& e, const TilePlan& p, const float* x, int rows, uint16_t* xh, uint16_t* h, cudaStream_t s) {
    const int words = rows * kHidden / 2;
    launch_pdl(rows_kernel<true>, dim3((unsigned) ((words + 255) / 256)), dim3(256), 0, s, x, words, reinterpret_cast<uint32_t*>(xh));
    const NativeExpertLayout L = layout_of(e);
    if (L.n_ff != kFf || L.n_embd != kHidden) {
        layout_gate_up_by_pairs<xt::kNvfp4, kHidden, kFf>(L, e.n_expert, p, xh, h, s);
        return;
    }
    const int items = xt::max_tiles(p.pairs, e.n_expert, vx::kTT) * (kFf / vx::kGuCh);
    (void) pdl_consume_plain();
    g_rows_hint = {p.start, p.pairs, rows};
    vx::gate_up(rows, (unsigned) items, plan_of(p), L, xh, h, s);
}
static void volta_down(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, cudaStream_t s) {
    const NativeExpertLayout L = layout_of(e);
    if (L.n_ff != kFf || L.n_embd != kHidden) {
        layout_down_by_pairs<xt::kNvfp4, kHidden, kFf>(L, e.n_expert, p, h, y, s);
        return;
    }
    const int items = xt::max_tiles(p.pairs, e.n_expert, vx::kTT) * (kHidden / vx::kDnCh);
    (void) pdl_consume_plain();
    // a tile has at most the window's rows of entries (an expert takes a row once): the rows of the gate/up just run on this
    // plan, else a tile's 8 (any bound is correct: a tile of more entries takes several passes)
    const RowsHint& r = g_rows_hint;
    const int bound = r.start == p.start && r.pairs == p.pairs ? r.rows : min(vx::kTT, p.pairs);
    vx::down(bound, (unsigned) items, plan_of(p), L, h, y, s);
}
#endif

}  // namespace basalt::kernels::moe
