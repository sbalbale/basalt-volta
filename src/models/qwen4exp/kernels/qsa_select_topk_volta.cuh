// src/models/qwen4exp/kernels/qsa_select_topk_volta.cuh - basalt-volta: block_topk_wide_kernel's selection with
// each query's block scores read from memory about once instead of six times (the wide kernel's four radix passes
// and its two emission passes each re-read the whole row: the prompt's top-k was ~2.4 us a query at 220K cells).
//
//   sample  1/16 of the row (256-byte runs every 4 KB) -> a floor L0, the sample's QV_RANK-th largest key, so that
//           some 3x the selection's blocks are expected at or over it;
//   pass    one read of the row: the blocks at or over L0 are appended to a shared-memory list (key, block).  When the
//           list holds them all and they cover at least `width` cells, the threshold is at or over L0 and is the
//           list's own; otherwise (an unlucky sample, heavy ties) the exact two-read path: a histogram of the key's
//           top 12 bits gives the threshold's bucket, a second read lists that bucket's blocks and marks those over it.
//   resolve radix digits over the list (choose_topk_digit), the bucket's blocks over the threshold go to a bitmap G
//           and those equal to it to E (a list past QV_CAND resolves by re-reading the row, as the wide kernel does);
//   emit    the bitmaps in block order: G blocks whole, E blocks lowest index first up to the tie budget (a block cut
//           at the budget keeps its first cells).
// The threshold is the unique key with cells(> thr) < width <= cells(>= thr), the key the wide kernel's radix
// reaches; the tie rule (lowest index first, cells ascending) and the cell order are its own: identical ids.
#pragma once

#include "qsa_select_common.cuh"
#include "qsa_select_topk.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {
namespace {

#ifndef QV_THREADS
#define QV_THREADS 512
#endif
#ifndef QV_MINB
#define QV_MINB 2
#endif
#ifndef QV_UNROLL
#define QV_UNROLL 2
#endif
constexpr int QV_T = QV_THREADS;           // threads a query
constexpr int QV_NW = QV_T / 32;
constexpr int QV_U = QV_UNROLL;            // 16-byte loads in flight a thread
constexpr int QV_B1 = 4096;                // the exact path's first digit: the key's top 12 bits
constexpr int QV_BPT = QV_B1 / QV_T;       // its bins a thread
constexpr int QV_CAND = 3072;              // list entries kept in shared memory (key, block)
constexpr int QV_RANK = 96;                // the sample's rank of the floor (1/16 of the row: ~1536 blocks over it)
constexpr int QV_H2 = 4;                   // copies of the 256-bin histogram of the radix digits
constexpr int QV_AREA = QV_CAND * 2 > QV_B1 ? QV_CAND * 2 : QV_B1;   // ints: a histogram or the sample, then the list
constexpr int QV_STATIC = (QV_AREA + QV_H2 * 256 + 40) * 4;
constexpr int QV_MAX_SMEM = 48 * 1024;     // no opt-in
static_assert(QV_T >= 256 && QV_T <= 1024 && QV_T % 32 == 0 && QV_B1 % QV_T == 0, "qv geometry");

// Exclusive prefix sum over the CTA's threads in thread order, and the total.
__device__ __forceinline__ int qv_excl_scan(int v, int* s_warp, int& total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        const int w = lane < QV_NW ? s_warp[lane] : 0;
        int z = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, z, o);
            if (lane >= o) z += y;
        }
        if (lane < QV_NW) s_warp[lane] = z - w;
        if (lane == 31) s_warp[32] = z;
    }
    __syncthreads();
    const int r = s_warp[warp] + x - v;
    total = s_warp[32];
    __syncthreads();
    return r;
}

// fn(b, key, w) for every block b < nb (w = 0 for lanes past the end), 16-byte loads; fn is called by whole warps.
template <class F>
__device__ __forceinline__ void qv_row(const float* __restrict__ sc, int nb, int n_bid, int tw, F&& fn) {
    const int t = threadIdx.x, lane = t & 31;
    const int head = (int) ((4u - (unsigned) ((reinterpret_cast<uintptr_t>(sc) >> 2) & 3u)) & 3u);
    const int h = head < nb ? head : nb;
    const int n4 = (nb - h) >> 2;
    const float4* s4 = reinterpret_cast<const float4*>(sc + h);
    auto wgt = [&](int b) -> int { return b < n_bid ? R : tw; };
    for (int i0 = t - lane; i0 < n4; i0 += QV_U * QV_T) {
        float4 a[QV_U];
#pragma unroll
        for (int u = 0; u < QV_U; ++u) {
            const int i = i0 + lane + u * QV_T;
            a[u] = i < n4 ? __ldg(s4 + i) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int u = 0; u < QV_U; ++u) {
            const int i = i0 + lane + u * QV_T;
            const bool v = i < n4;
            if (u > 0 && !__any_sync(0xffffffffu, v)) break;
            const int b = h + 4 * i;
            fn(b + 0, order_key(a[u].x), v ? wgt(b + 0) : 0);
            fn(b + 1, order_key(a[u].y), v ? wgt(b + 1) : 0);
            fn(b + 2, order_key(a[u].z), v ? wgt(b + 2) : 0);
            fn(b + 3, order_key(a[u].w), v ? wgt(b + 3) : 0);
        }
    }
    if (t < 32) {                                   // the unaligned head and the tail: at most 6 blocks, warp 0
        const int tail0 = h + 4 * n4;
        const int b = lane < h ? lane : tail0 + (lane - h);
        const bool v = b < nb;
        fn(b, v ? order_key(sc[b]) : 0u, v ? wgt(b) : 0);
    }
}

// Appends (k, b) for the lanes with c to the list (warp-aggregated); entries past QV_CAND are only counted.
__device__ __forceinline__ void qv_append(bool c, uint32_t k, int b, uint32_t* ckey, int32_t* cidx, int* s_nc) {
    const unsigned m = __ballot_sync(0xffffffffu, c);
    if (m) {
        const int lane = threadIdx.x & 31, lead = __ffs(m) - 1;
        int base = 0;
        if (lane == lead) base = atomicAdd(s_nc, __popc(m));
        base = __shfl_sync(0xffffffffu, base, lead);
        if (c) {
            const int p = base + __popc(m & ((1u << lane) - 1u));
            if (p < QV_CAND) { ckey[p] = k; cidx[p] = (int32_t) b; }
        }
    }
}

__global__ void __launch_bounds__(QV_T, QV_MINB) qv_topk_kernel(const float* __restrict__ scores,
                                                          const int32_t* __restrict__ steps, int64_t max_blocks,
                                                          int64_t cap, int32_t* __restrict__ ids) {
    __shared__ int area[QV_AREA];
    __shared__ int h2[QV_H2][256];
    __shared__ int s_warp[33];
    __shared__ int s_digit, s_above, s_nc;
    extern __shared__ uint32_t qv_bits[];           // G then E, (nb + 31) / 32 words each
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];   // int32 step entries
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (n_kv <= width) {
        for (int j = t; j < n_kv; j += QV_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int nb = n_bid + 1;
    const int tw = n_kv - n_bid * R;
    const int nw = (nb + 31) >> 5;
    uint32_t* gbits = qv_bits;
    uint32_t* ebits = qv_bits + nw;
    uint32_t* ckey = reinterpret_cast<uint32_t*>(area);
    int32_t* cidx = area + QV_CAND;
    auto wgt = [&](int b) -> int { return b < n_bid ? R : tw; };
    for (int i = t; i < 2 * nw; i += QV_T) qv_bits[i] = 0u;

    // ---- radix digits over the list (or the row), from bit `top` down: the threshold, prefix and cells over it
    // (weights 1 for the sample); every thread returns the same values
    auto resolve = [&](int n, bool from_row, bool unit, int target, int top, uint32_t prefix, int above,
                       uint32_t& thr, int& above_thr) {
        while (top > 0) {
            const int bits = top >= 8 ? 8 : top, shift = top - bits;
            const uint32_t dmask = (1u << bits) - 1u, hi_mask = top >= 32 ? 0u : 0xffffffffu << top;
            for (int i = t; i < QV_H2 * 256; i += QV_T) (&h2[0][0])[i] = 0;
            __syncthreads();
            int* hh = h2[warp & (QV_H2 - 1)];
            if (!from_row) {
                for (int i = t; i < n; i += QV_T) {
                    const uint32_t k = ckey[i];
                    if ((k & hi_mask) == prefix) atomicAdd(&hh[(k >> shift) & dmask], unit ? 1 : wgt(cidx[i]));
                }
            } else {
                qv_row(sc, nb, n_bid, tw, [&](int, uint32_t k, int w) {
                    if (w && (k & hi_mask) == prefix) atomicAdd(&hh[(k >> shift) & dmask], w);
                });
            }
            __syncthreads();
            if (t < 256) {
                int s = 0;
#pragma unroll
                for (int r = 0; r < QV_H2; ++r) s += h2[r][t];
                h2[0][t] = s;
            }
            __syncthreads();
            if (warp == 0) choose_topk_digit(h2[0], target, above, s_digit, s_above);
            __syncthreads();
            prefix |= (uint32_t) s_digit << shift;
            above = s_above;
            __syncthreads();
            top = shift;
        }
        thr = prefix;
        above_thr = above;
    };

    // ---- the sample: 16 float4 (64 blocks) of every 256, from the row's first 16-byte boundary
    const int head = (int) ((4u - (unsigned) ((reinterpret_cast<uintptr_t>(sc) >> 2) & 3u)) & 3u);
    const int n4 = (nb - head) >> 2;
    const int ns = (n4 >> 8) * 16 + ((n4 & 255) < 16 ? (n4 & 255) : 16);   // sampled float4s
    uint32_t floor_key = 0u;
    if (nb > QV_CAND && ns * 4 >= QV_RANK && ns * 4 <= QV_AREA) {
        const float4* s4 = reinterpret_cast<const float4*>(sc + head);
        for (int j = t; j < ns; j += QV_T) {
            const float4 a = __ldg(s4 + (j >> 4) * 256 + (j & 15));
            ckey[4 * j + 0] = order_key(a.x);
            ckey[4 * j + 1] = order_key(a.y);
            ckey[4 * j + 2] = order_key(a.z);
            ckey[4 * j + 3] = order_key(a.w);
        }
        __syncthreads();
        int dummy;
        resolve(4 * ns, false, true, QV_RANK, 32, 0u, 0, floor_key, dummy);
    }
    if (t == 0) s_nc = 0;
    __syncthreads();

    // ---- one read: the blocks at or over the floor
    qv_row(sc, nb, n_bid, tw, [&](int b, uint32_t k, int w) { qv_append(w && k >= floor_key, k, b, ckey, cidx, &s_nc); });
    __syncthreads();
    int nc = s_nc;
    int cells = 0;
    if (nc <= QV_CAND) {                            // the cells the list covers
        int c = 0;
        for (int i = t; i < nc; i += QV_T) c += wgt(cidx[i]);
        int tot;
        qv_excl_scan(c, s_warp, tot);
        cells = tot;
    }
    uint32_t thr;
    int above;
    bool from_row = false;
    uint32_t d1 = 0u;                               // the exact path's bucket (the list's blocks are those in it)
    const bool fast = nc <= QV_CAND && cells >= width;
    if (fast) {
        resolve(nc, false, false, width, 32, 0u, 0, thr, above);
    } else {
        // ---- the exact path: cells per top-12-bit bucket
        __syncthreads();
        for (int i = t; i < QV_B1; i += QV_T) area[i] = 0;
        if (t == 0) s_nc = 0;
        __syncthreads();
        qv_row(sc, nb, n_bid, tw, [&](int, uint32_t k, int w) {
            if (w) atomicAdd(&area[k >> 20], w);
        });
        __syncthreads();
        {   // the d1 with cells(over d1) < width <= cells(d1 and over): thread t holds QV_BPT bins from QV_BPT * t
            int hb[QV_BPT], loc = 0;
#pragma unroll
            for (int i = 0; i < QV_BPT; ++i) { hb[i] = area[QV_BPT * t + i]; loc += hb[i]; }
            int tot;
            const int excl = qv_excl_scan(loc, s_warp, tot);
            int cum = tot - excl - loc;             // cells in the bins over this thread's
#pragma unroll
            for (int i = QV_BPT - 1; i >= 0; --i) {
                if (cum < width && cum + hb[i] >= width) { s_digit = QV_BPT * t + i; s_above = cum; }
                cum += hb[i];
            }
        }
        __syncthreads();
        d1 = (uint32_t) s_digit;
        const int above1 = s_above;
        __syncthreads();                            // area becomes the list
        qv_row(sc, nb, n_bid, tw, [&](int b, uint32_t k, int w) {
            const uint32_t hk = k >> 20;
            if (w && hk > d1) atomicOr(&gbits[b >> 5], 1u << (b & 31));
            qv_append(w && hk == d1, k, b, ckey, cidx, &s_nc);
        });
        __syncthreads();
        nc = s_nc;
        from_row = nc > QV_CAND;
        resolve(nc, from_row, false, width, 20, d1 << 20, above1, thr, above);
    }
    const int eq_budget = width - above;            // cells equal to thr that fit, lowest index first

    // ---- the list's blocks over / at the threshold
    if (!from_row) {
        for (int i = t; i < nc; i += QV_T) {
            const uint32_t k = ckey[i];
            const int32_t b = cidx[i];
            if (k > thr) atomicOr(&gbits[b >> 5], 1u << (b & 31));
            else if (k == thr) atomicOr(&ebits[b >> 5], 1u << (b & 31));
        }
    } else {
        qv_row(sc, nb, n_bid, tw, [&](int b, uint32_t k, int w) {
            if (w && (k >> 20) == d1) {
                if (k > thr) atomicOr(&gbits[b >> 5], 1u << (b & 31));
                else if (k == thr) atomicOr(&ebits[b >> 5], 1u << (b & 31));
            }
        });
    }
    __syncthreads();

    // ---- emit in block order: thread t owns words [t * wpt, (t + 1) * wpt)
    const int wpt = (nw + QV_T - 1) / QV_T;
    const int w0 = t * wpt, w1 = w0 + wpt < nw ? w0 + wpt : nw;
    const int tl_word = n_bid >> 5;
    const uint32_t tl_bit = 1u << (n_bid & 31);
    int gt = 0, eq = 0;
    for (int wi = w0; wi < w1; ++wi) {
        const uint32_t g = gbits[wi], e = ebits[wi];
        gt += R * __popc(g);
        eq += R * __popc(e);
        if (wi == tl_word) {
            if (g & tl_bit) gt += tw - R;
            if (e & tl_bit) eq += tw - R;
        }
    }
    int tot;
    const int eq_before = qv_excl_scan(eq, s_warp, tot);
    int my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    int wpos = qv_excl_scan(gt + my_eq, s_warp, tot);
    int eq_left = my_eq;
    for (int wi = w0; wi < w1; ++wi) {
        const uint32_t g = gbits[wi];
        uint32_t m = g | ebits[wi];
        while (m) {
            const int bit = __ffs(m) - 1;
            m &= m - 1;
            const int b = wi * 32 + bit;
            const int w = wgt(b);
            int n = w;
            if (!((g >> bit) & 1u)) { n = w < eq_left ? w : eq_left; eq_left -= n; }
            for (int c = 0; c < n; ++c) out[wpos + c] = (int32_t) (b * R + c);
            wpos += n;
        }
    }
}

// false when the row's bitmaps do not fit (the caller keeps block_topk_wide_kernel)
inline bool qv_topk_launch(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                           int32_t* ids, cudaStream_t stream) {
    const int64_t words = (max_blocks + 31) / 32;
    const int64_t dyn = 2 * words * 4;
    if (nq > 0x7fffffffLL || max_blocks > (1LL << 28) || dyn + QV_STATIC > QV_MAX_SMEM) return false;
    qv_topk_kernel<<<(unsigned) nq, QV_T, (size_t) dyn, stream>>>(scores, steps, max_blocks, cap, ids);
    return true;
}

}  // namespace
}  // namespace basalt::kernels
