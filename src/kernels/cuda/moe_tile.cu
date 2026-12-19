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

#include <cstdlib>
#include <utility>
#include <vector>

namespace basalt::kernels::moe {
namespace {

namespace xt = basalt::kernels::xt;

constexpr int kHidden = 2048, kFf = 512;   // the widths the kernels are built for (Qwen3.6-35B-A3B)

void check_err(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

void check(const char* what) { check_err(cudaGetLastError(), what); }

// a thread a pair of one 16-value group: values j and j + 8 as one f16 word at the group's word j
__global__ void rows_kernel(const float* __restrict__ x, int words, uint32_t* __restrict__ xh) {
    pdl_wait();
    pdl_launch_dependents();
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

// Gate/up: below kWideGateUp pairs 32 gate and 32 up rows an item by 8 entries over four stages (twice the items: a
// small window's few experts still fill a card of many SMs) on the FP32 rows themselves, from there 64 + 64 rows by 16
// entries over three (a wide window reads an expert's rows once) on the rows kernel's f16 rows. Down (its K is two stages): 64 rows by 8 entries, or 128 rows by 16 from
// kWideDown pairs, where most experts have more than 8 entries.
using GateUpSmall = xt::TmaCfg<kHidden, 4, 8, 4, true, 256, 4>;
using GateUpSmallBulk = xt::TmaCfg<kHidden, 2, 8, 1, false, kHidden, 1>;
using GateUp = xt::TmaCfg<kHidden, 8, 16, 3>;
constexpr int kWideGateUp = 256;
// From kWideGateUp to kMidGateUp pairs the stages carry 512 values of k (288-byte row pieces stream faster than 144-byte
// ones; 32 + 32 rows by 16 entries over two stages fit the shared memory), past it the wide shape.
using GateUpMid = xt::TmaCfg<kHidden, 4, 16, 2, false, 512>;
constexpr int kMidGateUp = 1024;
using Down = xt::TmaCfg<kFf, 4, 8, 2, false, 256, 4>;
using DownBulk = xt::TmaCfg<kFf, 2, 8, 2, false, kFf, 1>;
using DownWide = xt::TmaCfg<kFf, 8, 16, 2>;
constexpr int kWideDown = 1024;
// Integrated GPUs up to this SM count stream full-K weight slices via persistent bulk CTA copies with evict-first L2 hint.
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

// Launches a tile kernel in the mode its waits assume: the PDL instantiation (which waits on the
// programmatic dependency) only when launch_pdl will carry the attribute, the plain one otherwise
// (a plain kernel's griddepcontrol.wait never returns).
template<typename KT, typename KF, typename... Args>
void launch_tile(KT kt, KF kf, dim3 grid, dim3 block, size_t smem, cudaStream_t s, Args... args) {
    const bool pdl = pdl_will_launch((const void*) kt);
    const void* kern = pdl ? (const void*) kt : (const void*) kf;
    static thread_local std::vector<std::pair<const void*, int>> set_kerns;
    int dev = 0;
    check_err(cudaGetDevice(&dev), "moe tile device");
    bool set_done = false;
    for (const auto& kd : set_kerns) set_done = set_done || (kd.first == kern && kd.second == dev);
    if (!set_done) {
        if (smem > 48 * 1024)
            check_err(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem), "moe tile smem");
        set_kerns.emplace_back(kern, dev);
    }
    if (pdl)
        launch_pdl(kt, grid, block, smem, s, args...);
    else {
        (void) pdl_consume_plain();   // the plain launch takes one plain allowance, as launch_pdl's plain branch does
        kf<<<grid, block, smem, s>>>(args...);
    }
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
    const int items = xt::max_tiles(p.pairs, e.n_expert, C::TT) * (2 * kFf / C::ROWS);
    launch_tile(xt::gate_up_kernel<xt::kMxfp8, kHidden, C, true>, xt::gate_up_kernel<xt::kMxfp8, kHidden, C, false>,
                dim3((unsigned) items), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), layout_of(e), xh, h);
}

template<class C>
void mx_down_one(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, cudaStream_t s) {
    const int items = xt::max_tiles(p.pairs, e.n_expert, C::TT) * (kHidden / C::ROWS);
    launch_tile(xt::down_kernel<xt::kMxfp8, kFf, C, NoFinish, true>, xt::down_kernel<xt::kMxfp8, kFf, C, NoFinish, false>,
                dim3((unsigned) items), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), layout_of(e), h, y, NoFinish{}, false);
}

// the kernel's shared memory set and its persistent grid (resident blocks on every SM), once per device
template<class C>
int grid_of(const void* kern, int items) {
    static thread_local int set_dev = -1, resident = 0;
    int dev = 0;
    check_err(cudaGetDevice(&dev), "moe tile device");
    if (set_dev != dev) {
        int sms = 0, per = 0;
        if (C::SMEM > 48 * 1024) {
            check_err(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM), "moe tile smem");
        }
        check_err(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev), "moe tile sms");
        check_err(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, kern, C::NT, C::SMEM), "moe tile occ");
        resident = sms * (per > 0 ? per : 1);
        set_dev = dev;
    }
    return items < resident ? items : resident;
}

template<class C>
int gate_up_items(const Experts& e, const TilePlan& p) { return xt::max_tiles(p.pairs, e.n_expert, C::TT) * (2 * kFf / C::ROWS); }

template<class C>
void gate_up_one(const Experts& e, const TilePlan& p, const void* xh, uint16_t* h, cudaStream_t s) {
    auto* kern = xt::gate_up_tma<kHidden, C, true>;
    launch_tile(kern, xt::gate_up_tma<kHidden, C, false>,
                dim3((unsigned) grid_of<C>((const void*) kern, gate_up_items<C>(e, p))), dim3(C::NT), (size_t) C::SMEM, s,
                plan_of(p), layout_of(e), xh, h);
}

void check_shape(const Experts& e, const TilePlan& p, const char* what) {
    if (e.hidden != kHidden || e.ff != kFf || e.n_expert > xt::kMaxGroups || p.pairs > kPlanMaxPairs ||
        (e.type != xt::kNvfp4 && e.type != xt::kMxfp8)) {
        basalt::log::error("basalt", "%s: type %d, hidden %d, width %d, %d experts, %d pairs (built for NVFP4 / MXFP8 %d x %d, "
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
    const bool small_bulk = p.pairs < kWideGateUp && compact_sm();
    if (p.pairs < kWideGateUp && !small_bulk) {
        gate_up_one<GateUpSmall>(e, p, x, h, s);
    } else {
        const int words = rows * kHidden / 2;
        launch_pdl(rows_kernel, dim3((unsigned) ((words + 255) / 256)), dim3(256), 0, s, x, words, reinterpret_cast<uint32_t*>(xh));
        if (small_bulk) gate_up_one<GateUpSmallBulk>(e, p, xh, h, s);
        else if (p.pairs <= kMidGateUp) gate_up_one<GateUpMid>(e, p, xh, h, s);
        else gate_up_one<GateUp>(e, p, xh, h, s);
    }
    check("moe gate_up_tile");
}

namespace {
template<class C>
void down_one(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, cudaStream_t s) {
    auto* kern = xt::down_tma<kFf, C, true>;
    const int items = xt::max_tiles(p.pairs, e.n_expert, C::TT) * (kHidden / C::ROWS);
    launch_tile(kern, xt::down_tma<kFf, C, false>,
                dim3((unsigned) grid_of<C>((const void*) kern, items)), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p),
                layout_of(e), h, y);
}
}  // namespace

void down_tile(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, void* stream) {
    if (p.pairs <= 0) return;
    check_shape(e, p, "moe down_tile");
    if (e.type == xt::kMxfp8) {
        const cudaStream_t s = (cudaStream_t) stream;
        if (p.pairs < kMxNarrow) mx_down_one<MxNarrow<kFf>>(e, p, h, y, s);
        else if (p.pairs < kMxMid) mx_down_one<MxSmall<kFf>>(e, p, h, y, s);
        else if (p.pairs < kMxWide) mx_down_one<MxMid<kFf>>(e, p, h, y, s);
        else mx_down_one<MxWide<kFf>>(e, p, h, y, s);
        check("moe down_tile");
        return;
    }
    const cudaStream_t s = (cudaStream_t) stream;
#ifdef BASALT_VOLTA
    volta_down(e, p, h, y, s);
    check("moe down_tile");
    return;
#endif
    if (p.pairs < kWideDown) {
        if (compact_sm()) down_one<DownBulk>(e, p, h, y, s);
        else down_one<Down>(e, p, h, y, s);
    } else {
        down_one<DownWide>(e, p, h, y, s);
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
// basalt-volta: NVFP4 experts for a few entries a tile on CUDA cores.  The products are expert_tile.cuh's: chain m of
// an output is the fp32 sum of the exact f16 products of pairs 2m and 2m + 1 of every 16-value sub-block over K, the
// output (c0 + c1) + (c2 + c3) times the expert's scale.  Within a chain the order of the fp32 adds differs from the
// MMA's (rounding only).  A warp an output channel (gate/up: its gate and up rows), lanes over the sub-blocks.
namespace vx {
constexpr int kTT = 8;          // entries a tile (the planner's tiles of 8)
constexpr int kWarps = 4;
constexpr int kChW = 4;         // channels a warp
constexpr int kTP = 8;          // entries a pass (a tile's entries in one pass over the rows)
constexpr int kChB = kWarps * kChW;

// a sub-block's 4 chain partials for the n entries: codes (two words, bytes j = 0..7), scale byte; entry t's 8 activation
// words at xr[t] + off, loaded as they are used (the weights decoded once for every entry)
template<int NT>
__device__ __forceinline__ void sub_dot(uint32_t c0, uint32_t c1, uint32_t sb, const uint16_t* const (&xr)[NT], int off, int n,
                                        float (&acc)[NT][4]) {
    const uint32_t s2 = xt::ue4m3_f16x2(sb);
    float2 wf[8];
    {
        uint32_t lo[4], hi[4];
        e2m1x8_f16x2(c0, lo);
        e2m1x8_f16x2(c1, hi);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t dl = xt::hmul2_u(lo[j], s2), dh = xt::hmul2_u(hi[j], s2);
            wf[j] = __half22float2(*reinterpret_cast<const __half2*>(&dl));
            wf[4 + j] = __half22float2(*reinterpret_cast<const __half2*>(&dh));
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t >= n) break;
        const uint4* ap = reinterpret_cast<const uint4*>(xr[t] + off);
        const uint4 a0 = __ldg(ap), a1 = __ldg(ap + 1);
        const uint32_t xw[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 xf = __half22float2(*reinterpret_cast<const __half2*>(&xw[j]));
            acc[t][j >> 1] = fmaf(wf[j].y, xf.y, fmaf(wf[j].x, xf.x, acc[t][j >> 1]));
        }
    }
}

// a row's words this lane reads (K values, NVFP4 rows of K/64 36-byte blocks): sub-block lane + 32 i
template<int K>
struct RowW {
    static constexpr int SB = K / 16, N = (SB + 31) / 32;
    uint32_t sb[N], c0[N], c1[N];
    __device__ __forceinline__ void load(const uint8_t* row, int lane) {
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const int sbi = lane + 32 * i;
            if (SB % 32 != 0 && sbi >= SB) break;
            const uint8_t* blk = row + (sbi >> 2) * 36;
            const int c = sbi & 3;
            sb[i] = __ldg(blk + c);
            c0[i] = __ldg(reinterpret_cast<const uint32_t*>(blk + 4 + 8 * c));
            c1[i] = __ldg(reinterpret_cast<const uint32_t*>(blk + 8 + 8 * c));
        }
    }
    // the chain partials of this lane, for n entries' activation rows
    template<int NT>
    __device__ __forceinline__ void dot(const uint16_t* const (&xr)[NT], int n, int lane, float (&acc)[NT][4]) const {
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.0f;
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const int sbi = lane + 32 * i;
            if (SB % 32 != 0 && sbi >= SB) break;
            sub_dot<NT>(c0[i], c1[i], sb[i], xr, (sbi >> 2) * 64 + 16 * (sbi & 3), n, acc);
        }
    }
};
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
template<int NT>
__device__ __forceinline__ float chains_of(float (&acc)[NT][4], int t) {
    const float a0 = warp_sum(acc[t][0]), a1 = warp_sum(acc[t][1]), a2 = warp_sum(acc[t][2]), a3 = warp_sum(acc[t][3]);
    return __fadd_rn(__fadd_rn(a0, a1), __fadd_rn(a2, a3));
}

template<int NT>
__global__ void __launch_bounds__(kWarps * 32) gate_up_kernel(xt::Plan P, NativeExpertLayout L, const uint16_t* __restrict__ X,
                                                              uint16_t* __restrict__ H) {
    __shared__ int s_t[3];
    const int nblk = (int) L.n_ff / kChB;
    const int tile = (int) blockIdx.x / nblk, rblk = (int) blockIdx.x - tile * nblk;
    if (threadIdx.x < 32) xt::find_tile<kTT>(P, tile, s_t);
    __syncthreads();
    const int gi = s_t[0];
    if (gi < 0) return;
    const int e0 = s_t[1], n = s_t[2];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(P.ptr[gi]);
    const float sg = xt::expert_scale<xt::kNvfp4>(blob, L, 0), su = xt::expert_scale<xt::kNvfp4>(blob, L, 1);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    constexpr int ROWB = kHidden / 64 * 36;
    for (int t0 = 0; t0 < n; t0 += kTP) {
    const int m = min(kTP, n - t0);
    const uint16_t* xr[kTP];
#pragma unroll
    for (int t = 0; t < kTP; ++t) xr[t] = X + (size_t) P.tok[e0 + t0 + (t < m ? t : 0)] * kHidden;
    for (int k = 0; k < kChW; ++k) {
        const int i = rblk * kChB + w * kChW + k;
        float ga[kTP][4], ua[kTP][4];
        RowW<kHidden> wg, wu;
        wg.load(blob + (size_t) i * ROWB, lane);
        wu.load(blob + L.up_off + (size_t) i * ROWB, lane);
        wg.dot<kTP>(xr, m, lane, ga);
        wu.dot<kTP>(xr, m, lane, ua);
        const int pos = xt::xh_pos(i);
#pragma unroll
        for (int t = 0; t < kTP; ++t) {
            if (t >= m) break;
            const float gv = chains_of<kTP>(ga, t), uv = chains_of<kTP>(ua, t);
            if (lane == 0)
                H[(size_t) (e0 + t0 + t) * L.n_ff + pos] = __half_as_ushort(__float2half_rn(xt::swiglu(L, __fmul_rn(gv, sg), __fmul_rn(uv, su))));
        }
    }
    }
}

template<int NT>
__global__ void __launch_bounds__(kWarps * 32) down_kernel(xt::Plan P, NativeExpertLayout L, const uint16_t* __restrict__ Hin,
                                                           float* __restrict__ out) {
    __shared__ int s_t[3];
    const int nblk = (int) L.n_embd / kChB;
    const int tile = (int) blockIdx.x / nblk, rblk = (int) blockIdx.x - tile * nblk;
    if (threadIdx.x < 32) xt::find_tile<kTT>(P, tile, s_t);
    __syncthreads();
    const int gi = s_t[0];
    if (gi < 0) return;
    const int e0 = s_t[1], n = s_t[2];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(P.ptr[gi]);
    const float sd = xt::expert_scale<xt::kNvfp4>(blob, L, 2);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    constexpr int ROWB = kFf / 64 * 36;
    for (int t0 = 0; t0 < n; t0 += kTP) {
    const int m = min(kTP, n - t0);
    const uint16_t* hr[kTP];
#pragma unroll
    for (int t = 0; t < kTP; ++t) hr[t] = Hin + (size_t) (e0 + t0 + (t < m ? t : 0)) * kFf;
    RowW<kFf> wd[kChW];
#pragma unroll
    for (int k = 0; k < kChW; ++k) wd[k].load(blob + L.down_off + (size_t) (rblk * kChB + w * kChW + k) * ROWB, lane);
#pragma unroll
    for (int k = 0; k < kChW; ++k) {
        const int ch = rblk * kChB + w * kChW + k;
        float acc[kTP][4];
        wd[k].dot<kTP>(hr, m, lane, acc);
#pragma unroll
        for (int t = 0; t < kTP; ++t) {
            if (t >= m) break;
            const float v = chains_of<kTP>(acc, t);
            if (lane == 0) out[(size_t) P.dst[e0 + t0 + t] * L.n_embd + ch] = __fmul_rn(v, sd);
        }
    }
    }
}
}  // namespace vx

static void volta_gate_up(const Experts& e, const TilePlan& p, const float* x, int rows, uint16_t* xh, uint16_t* h, cudaStream_t s) {
    const int words = rows * kHidden / 2;
    launch_pdl(rows_kernel, dim3((unsigned) ((words + 255) / 256)), dim3(256), 0, s, x, words, reinterpret_cast<uint32_t*>(xh));
    const NativeExpertLayout L = layout_of(e);
    if (L.n_ff != kFf || L.n_embd != kHidden) {
        layout_gate_up_by_pairs<xt::kNvfp4, kHidden, kFf>(L, e.n_expert, p, xh, h, s);
        return;
    }
    const int items = xt::max_tiles(p.pairs, e.n_expert, vx::kTT) * (kFf / vx::kChB);
    (void) pdl_consume_plain();
    vx::gate_up_kernel<vx::kTT><<<(unsigned) items, vx::kWarps * 32, 0, s>>>(plan_of(p), L, xh, h);
}
static void volta_down(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, cudaStream_t s) {
    const NativeExpertLayout L = layout_of(e);
    if (L.n_ff != kFf || L.n_embd != kHidden) {
        layout_down_by_pairs<xt::kNvfp4, kHidden, kFf>(L, e.n_expert, p, h, y, s);
        return;
    }
    const int items = xt::max_tiles(p.pairs, e.n_expert, vx::kTT) * (kHidden / vx::kChB);
    (void) pdl_consume_plain();
    vx::down_kernel<vx::kTT><<<(unsigned) items, vx::kWarps * 32, 0, s>>>(plan_of(p), L, h, y);
}
#endif

}  // namespace basalt::kernels::moe
