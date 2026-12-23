// src/prefill/i8_gemm.cu - see include/basalt/prefill/i8_gemm.hpp.
// Adapted from NInfer (Apache-2.0), src/ops/linear/kernels/fp8/fp8_a8_tma_mma.cuh, fp8_a8_mma_common.cuh and
// fp8_schedule.cuh (the row-scaled A8 TMA schedule): one producer warp streams 128-byte-swizzled TMA tiles of the
// activations and the weights through an mbarrier ring, the consumer warps ping-pong their ldmatrix fragments over the
// k32 steps of a stage and accumulate the whole K in registers; the token and row scales are applied once at the end.
// Here on the int8 mma (m16n8k32 s8, int32 accumulators: exact over any K the models have).
#include "basalt/prefill/i8_gemm.hpp"
#include "volta/volta_compat.cuh"  // basalt-volta
#include "basalt/prefill/i8_rows.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

#include "basalt/kernels/i8p.cuh"
#include "basalt/log.hpp"

namespace basalt::prefill::i8 {
namespace {

constexpr int BK = 128;   // K per stage (one 128-byte swizzle row)

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "i8 gemm: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct alignas(64) TmaDesc {
    unsigned long long w[16];
};
static_assert(sizeof(TmaDesc) == sizeof(CUtensorMap), "a descriptor argument is the descriptor's size");

struct Seg {
    const float* scale;   // [rows]
    void* dst;            // FP32, or BF16 (StoreBF16)
    int64_t ld;
    int rows, tile0;
    int part_off;         // split K: the segment's first row in a split's sums
    int wide;             // the tile epilogue stores 16-byte runs (wide_stores)
    int planes;           // the weights are the int8 head's bit planes (i8p.cuh): each stage decoded before its reads
};
struct Args {
    TmaDesc tm[1 + kMaxSegments];   // activations, then each segment's weights
    Seg seg[kMaxSegments];
    const float* a_scale;           // [tokens]
    int* part;                      // split K: the splits' int32 sums [split][tokens][part_ld] (each segment's rows from its
                                    // part_off), or null
    int part_ld;
    int nseg, ntok, tok_tiles, k_tiles, epi;
    int tiles, splits;              // the output tiles; the K splits (each k_tiles / splits stages)
    int group;                      // the raster: token tiles a group (raster_group)
    // stream-K (one segment): the CTAs past the tiles' share sk_units = the sk tiles x k_tiles stages evenly, the sk tiles
    // being every row tile of the token tiles from sk_tok0 on; each adds its exact int32 sums into sk [token - sk_tok0 *
    // BT][rows] (zeroed first), and i8_finish stores them
    int* sk;
    int sk_tok0, sk_ctas, sk_units;
    int persist;   // the tile CTAs loop over the tiles (tile += gridDim.x): the next tile's loads under this one's stores
};
// the stored value of a sum: (float) sum * s_token * s_row, then added to the output (Add)
__device__ __forceinline__ float i8_value(int acc, float sa, float sw) { return __fmul_rn(__fmul_rn((float) acc, sa), sw); }
// two neighbouring outputs (r even) of token tk as the epilogue stores them
__device__ __forceinline__ void i8_store2(void* dst, int64_t ld, int tk, int r, float2 v, int epi) {
    if (epi == (int) Epilogue::StoreBF16) {
        *reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(dst) + (int64_t) tk * ld + r) = __floats2bfloat162_rn(v.x, v.y);
        return;
    }
    float2* o = reinterpret_cast<float2*>(static_cast<float*>(dst) + (int64_t) tk * ld + r);
    if (epi == (int) Epilogue::Add) {
        const float2 prev = *o;
        v = make_float2(__fadd_rn(prev.x, v.x), __fadd_rn(prev.y, v.y));
    }
    *o = v;
}
// a quad's 4 x 4 words transposed: lane q's word j becomes lane j's word q
__device__ __forceinline__ void quad_transpose(unsigned (&w)[4], int q) {
#pragma unroll
    for (int x = 2; x >= 1; x >>= 1)
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            if (a & x) continue;
            const bool hi = (q & x) != 0;
            const unsigned got = __shfl_xor_sync(0xffffffffu, hi ? w[a] : w[a | x], x);
            if (hi) w[a] = got;
            else w[a | x] = got;
        }
}

// The schedule: a BT x BR output tile per CTA, WT x WR consumer warps, ST stages (NInfer's Fp8A8TmaMmaSchedule).
template <int BT_, int BR_, int WT_, int WR_, int ST_>
struct Cfg {
    static constexpr int BT = BT_, BR = BR_, WT = WT_, WR = WR_, ST = ST_;
    static constexpr int NT = WT * WR * 32 + 32;
    static constexpr int WTOK = BT / WT, WROW = BR / WR;
    static constexpr int MT = WTOK / 16, MR = WROW / 8;
    static constexpr int ACT = ST * BT * BK, WGT = ST * BR * BK;
    static constexpr int SCALES = (BT + BR) * 4;   // a tile's token scales, then its row scales
    static constexpr int SMEM = ACT + WGT + (2 * ST + 1) * 8 + SCALES;   // the ring's barriers, then `landed`
    static_assert(WTOK % 16 == 0 && WROW % 8 == 0 && BR <= 256 && BT <= 256 && SMEM <= 99 * 1024);
};
using Big = Cfg<128, 256, 2, 4, 2>;     // NInfer's 128x256x128, warps 2x4, two stages
using Mid = Cfg<128, 128, 4, 2, 2>;     // 128x128x128, warps 4x2
using Small = Cfg<64, 128, 2, 4, 3>;    // 64x128x128, warps 2x4, three stages
using Tiny = Cfg<32, 128, 1, 4, 3>;     // a few dozen tokens (batch windows)

__device__ __forceinline__ unsigned su(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
    ::volta::ldmatrix_x4<false>((r0), (r1), (r2), (r3), (a));
}
__device__ __forceinline__ void mma_s8(int (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    ::volta::mma_16832_s32<false>((c[0]), (c[1]), (c[2]), (c[3]), (uint32_t) (a0), (uint32_t) (a1), (uint32_t) (a2), (uint32_t) (a3), (uint32_t) (b0), (uint32_t) (b1), (c[0]), (c[1]), (c[2]), (c[3]));
}
__device__ __forceinline__ void mb_init(unsigned long long* b, unsigned n) {
    ::volta::mbar_init((su(b)), (n));
}
__device__ __forceinline__ void mb_wait(unsigned long long* b, unsigned phase) {
    ::volta::mbar_wait_parity((su(b)), (phase));
}
__device__ __forceinline__ void mb_arrive(unsigned long long* b) {
    ::volta::mbar_arrive((su(b)));
}
__device__ __forceinline__ void mb_expect(unsigned long long* b, unsigned bytes) {
    ::volta::mbar_arrive_expect_tx((su(b)), (bytes));
}
__device__ __forceinline__ void tma2d(void* dst, const TmaDesc* map, int k, int row, unsigned long long* bar) {
    ::volta::unported(__FILE__, __LINE__);  /* basalt-volta: hand port: cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::co */
}
__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
    ::volta::cp_async((su(dst)), (const void*) (src), 4);
}
// the barrier's arrival once every cp.async this thread issued has landed
__device__ __forceinline__ void cp_async_arrive(unsigned long long* b) {
    ::volta::mbar_arrive((su(b)));
}
// the consumer warps alone (the producer warp has its own loop): named barrier 1
template <class C> __device__ __forceinline__ void consumers_sync() {
    asm volatile("bar.sync 1, %0;" ::"n"(C::NT - 32) : "memory");
}
// the TMA 128-byte swizzle of a [rows][128] tile
__device__ __forceinline__ int sw(int row, int byte) { return row * BK + (byte ^ ((row & 7) << 4)); }

// A stage's [BR][128] weight tile of the int8 head's bit planes (a 128-value tile of a row keeps its 128 bytes) decoded in
// place into the int8 codes: four adjacent lanes a row, each its block of 32 values; a row's reads end before its writes.
template <class C>
__device__ __forceinline__ void decode_planes(unsigned char* ws, int tid) {
    static_assert((C::BR * 4) % (C::NT - 32) == 0, "every lane runs the same rounds");
    for (int it = tid; it < C::BR * 4; it += C::NT - 32) {
        const int row = it >> 2, j = it & 3;
        basalt::kernels::i8p::Block b;
        b.nib = *reinterpret_cast<const uint4*>(ws + sw(row, 16 * j));
        b.top = *reinterpret_cast<const uint2*>(ws + sw(row, 64 + 8 * j));
        b.low = *reinterpret_cast<const uint2*>(ws + sw(row, 96 + 8 * j));
        uint32_t q[8];
        basalt::kernels::i8p::codes(b, q);
        __syncwarp();
        *reinterpret_cast<uint4*>(ws + sw(row, 32 * j)) = make_uint4(q[0], q[1], q[2], q[3]);
        *reinterpret_cast<uint4*>(ws + sw(row, 32 * j + 16)) = make_uint4(q[4], q[5], q[6], q[7]);
    }
}

template <class C>
__global__ void __launch_bounds__(C::NT, 1) gemm_kernel(const __grid_constant__ Args p) {
    extern __shared__ __align__(1024) unsigned char raw[];
    unsigned char* act = raw;
    unsigned char* wt = raw + C::ACT;
    unsigned long long* full = reinterpret_cast<unsigned long long*>(raw + C::ACT + C::WGT);
    unsigned long long* empty = full + C::ST;
    unsigned long long* landed = empty + C::ST;   // a tile's scales are in shared memory (one phase a tile)
    float* sc_tok = reinterpret_cast<float*>(landed + 1);
    float* sc_row = sc_tok + C::BT;
    // a piece: the stages [kt0, kt0 + kn) of one output tile. A tile CTA runs one piece (its tile, or its split's share of
    // it); a stream-K CTA runs its share of the sk units, a piece per tile the share touches
    struct Piece {
        int si, row0, tok0, kt0, kn;
    };
    const int row_tiles = p.tiles / p.tok_tiles;
    auto tile_piece = [&](int row_tile, int tok_tile, int kt0, int kn) {
        int si = 0;
        for (int i = 1; i < p.nseg; ++i)
            if (row_tile >= p.seg[i].tile0) si = i;
        return Piece{si, (row_tile - p.seg[si].tile0) * C::BR, tok_tile * C::BT, kt0, kn};
    };
    const bool skc = !p.persist && (int) blockIdx.x >= p.tiles * p.splits;
    int u0 = 0, u1 = 0, split = 0;
    if (skc) {
        const int j = (int) blockIdx.x - p.tiles * p.splits;
        u0 = (int) ((int64_t) p.sk_units * j / p.sk_ctas);
        u1 = (int) ((int64_t) p.sk_units * (j + 1) / p.sk_ctas);
    }
    // a tile CTA's piece (blockIdx.x then, persistent, every gridDim.x-th tile after it)
    auto piece_of = [&](int b) {
        split = b / p.tiles;
        const int tile = b - split * p.tiles;
        // the raster: p.group token tiles at a time, token tiles fastest inside the group, then the next row tile (a
        // group of every token tile: tokens fastest; a group of one: rows fastest). The CTAs resident at once read a row
        // tile's weights from L2 for the group's token tiles while the group's activations stay in L2 as its row tiles
        // sweep by: each weight is read once a group, each activation once a sweep
        const int first = tile / (p.group * row_tiles) * p.group;
        const int gsz = min(p.group, p.tok_tiles - first), in = tile - first * row_tiles;
        const int kps = p.k_tiles / p.splits;
        return tile_piece(in / gsz, first + in % gsz, split * kps, kps);
    };
    // the pieces in order: a stream-K share's units u0..u1, tile by tile (row tiles fastest)
    auto for_pieces = [&](auto&& f) {
        if (!skc) {
            if (!p.persist) { f(piece_of((int) blockIdx.x)); return; }
            for (int b = (int) blockIdx.x; b < p.tiles; b += (int) gridDim.x) f(piece_of(b));
            return;
        }
        for (int u = u0; u < u1;) {
            const int t = u / p.k_tiles, k0 = u - t * p.k_tiles, kn = min(p.k_tiles - k0, u1 - u);
            f(tile_piece(t % row_tiles, p.sk_tok0 + t / row_tiles, k0, kn));
            u += kn;
        }
    };
    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < C::ST; ++s) {
            mb_init(full + s, 1);
            mb_init(empty + s, C::WT * C::WR);
        }
        mb_init(landed, C::NT - 32);   // every consumer thread's copies
        ::volta::fence_async();
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        if (threadIdx.x == 0) {
            int n = 0;   // the stages issued so far: the ring's slot and phase run on across pieces
            for_pieces([&](const Piece& pc) {
                for (int kt = 0; kt < pc.kn; ++kt, ++n) {
                    const int st = n % C::ST;
                    mb_wait(empty + st, 1u ^ ((n / C::ST) & 1u));
                    mb_expect(full + st, (C::BT + C::BR) * BK);
                    tma2d(act + st * C::BT * BK, &p.tm[0], (pc.kt0 + kt) * BK, pc.tok0, full + st);
                    tma2d(wt + st * C::BR * BK, &p.tm[1 + pc.si], (pc.kt0 + kt) * BK, pc.row0, full + st);
                }
            });
        }
        return;
    }
    const int tid = threadIdx.x - 32, lane = tid & 31, warp = tid >> 5, wtk = warp / C::WR, wrw = warp % C::WR;
    const int am = lane >> 3, a_row = (lane & 7) + ((am & 1) << 3), a_col = (am >> 1) * 16;
    // B: two 8-row tiles a ldmatrix.x4 (matrices: rows 0-7 then 8-15 of the pair, bytes 0-15 then 16-31 of the k32 step)
    const int b_row = (lane & 7) + ((lane >> 4) << 3), b_col = ((lane >> 3) & 1) * 16;
    static_assert(C::MR % 2 == 0);
    int n = 0;
    // the epilogue applies the scales itself (not a split's or a stream-K share's sums): the consumer threads copy the
    // tile's token and row scales into shared memory by cp.async during its stages; the epilogue waits on `landed`
    const bool scaled = !skc && p.part == nullptr;
    unsigned landed_phase = 0;
    for_pieces([&](const Piece& pc) {
        // The copy overwrites the last tile's scales, so every consumer must be past that tile's epilogue. At stage
        // kt >= ST it is: this stage's full wait returns only after the producer refilled the slot, which waited for every
        // consumer warp to release stage kt - ST of this tile, and each warp released that stage after its last
        // epilogue. A piece of at most ST stages has no such stage: the consumers meet at a barrier and copy at stage 0.
        // The same holds for `landed`: a thread arrives for this tile only past that point, after every thread's wait on
        // the last tile's phase.
        const int copy_kt = pc.kn > C::ST ? C::ST : 0;
        if (scaled && copy_kt == 0) consumers_sync<C>();
        int acc[C::MT][C::MR][4] = {};
        for (int kt = 0; kt < pc.kn; ++kt, ++n) {
            const int st = n % C::ST;
            mb_wait(full + st, (n / C::ST) & 1u);
            if (scaled && kt == copy_kt) {
                const int rows = p.seg[pc.si].rows;
                const float* row_scale = p.seg[pc.si].scale;
                for (int i = tid; i < C::BT + C::BR; i += C::NT - 32) {
                    if (i < C::BT) {
                        if (pc.tok0 + i < p.ntok) cp_async4(sc_tok + i, p.a_scale + pc.tok0 + i);
                    } else if (pc.row0 + i - C::BT < rows) {
                        cp_async4(sc_row + (i - C::BT), row_scale + pc.row0 + i - C::BT);
                    }
                }
                cp_async_arrive(landed);
            }
            const unsigned char* as = act + st * C::BT * BK;
            const unsigned char* ws = wt + st * C::BR * BK;
            if (p.seg[pc.si].planes) {   // every consumer decodes its share of the stage, then all of them read it
                decode_planes<C>(wt + st * C::BR * BK, tid);
                consumers_sync<C>();
            }
            unsigned af[2][C::MT][4], bf[2][C::MR][2];
            auto load = [&](int ks, unsigned (&a)[C::MT][4], unsigned (&b)[C::MR][2]) {
#pragma unroll
                for (int mt = 0; mt < C::MT; ++mt)
                    ldsm4(a[mt][0], a[mt][1], a[mt][2], a[mt][3], su(as + sw(wtk * C::WTOK + mt * 16 + a_row, ks * 32 + a_col)));
#pragma unroll
                for (int mr = 0; mr < C::MR; mr += 2)
                    ldsm4(b[mr][0], b[mr][1], b[mr + 1][0], b[mr + 1][1], su(ws + sw(wrw * C::WROW + mr * 8 + b_row, ks * 32 + b_col)));
            };
            load(0, af[0], bf[0]);
#pragma unroll
            for (int ks = 0; ks < BK / 32; ++ks) {
                const int slot = ks & 1;
                if (ks + 1 < BK / 32) load(ks + 1, af[slot ^ 1], bf[slot ^ 1]);
#pragma unroll
                for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
                    for (int mr = 0; mr < C::MR; ++mr)
                        mma_s8(acc[mt][mr], af[slot][mt][0], af[slot][mt][1], af[slot][mt][2], af[slot][mt][3], bf[slot][mr][0],
                               bf[slot][mr][1]);
            }
            // the stage's reads (generic proxy) are ordered before the producer's async-proxy refill
            ::volta::fence_async();
            // release once every lane of the warp has finished its shared reads
            __syncwarp();
            if (lane == 0) mb_arrive(empty + st);
        }
        if (scaled) {
            mb_wait(landed, landed_phase);   // every consumer's copies are in
            landed_phase ^= 1u;
        }
        const Seg sg = p.seg[pc.si];
        const int g = lane >> 2, q = lane & 3, c2 = 2 * q;
        // a token's 16-byte runs of columns: the quad transposes its pairs so a lane stores an 8-column group (BF16) or
        // half of one (FP32) at once; every lane takes part, a token past the end stores nothing
        const bool bf = p.epi == (int) Epilogue::StoreBF16;
        const bool wide = !skc && p.part == nullptr && sg.wide;
#pragma unroll
        for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int tk = pc.tok0 + wtk * C::WTOK + mt * 16 + g + h * 8;
                if (wide) {
                    // a token or row past the end takes a defined scale: its copy was skipped
                    const float sa = tk < p.ntok ? sc_tok[wtk * C::WTOK + mt * 16 + g + h * 8] : 0.0f;
                    const int rw = pc.row0 + wrw * C::WROW;
                    float2 v[C::MR];
#pragma unroll
                    for (int mr = 0; mr < C::MR; ++mr) {
                        const float2 swv = rw + mr * 8 < sg.rows
                                               ? *reinterpret_cast<const float2*>(sc_row + wrw * C::WROW + mr * 8 + c2)
                                               : make_float2(0.0f, 0.0f);
                        v[mr] = make_float2(i8_value(acc[mt][mr][2 * h], sa, swv.x), i8_value(acc[mt][mr][2 * h + 1], sa, swv.y));
                    }
                    static_assert(C::MR % 4 == 0, "the BF16 runs store four row pairs at a time");
                    if (bf) {
#pragma unroll
                        for (int j = 0; j < C::MR; j += 4) {
                            unsigned w[4];
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const __nv_bfloat162 b = __floats2bfloat162_rn(v[j + i].x, v[j + i].y);
                                w[i] = *reinterpret_cast<const unsigned*>(&b);
                            }
                            quad_transpose(w, q);
                            const int r = rw + (j + q) * 8;
                            if (tk >= p.ntok || r >= sg.rows) continue;
                            *reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(sg.dst) + (int64_t) tk * sg.ld + r) =
                                make_uint4(w[0], w[1], w[2], w[3]);
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < C::MR; j += 2) {
                            const bool odd = (q & 1) != 0;
                            const float2 v0 = v[j], v1 = v[j + 1], send = odd ? v0 : v1;
                            const float2 got =
                                make_float2(__shfl_xor_sync(0xffffffffu, send.x, 1), __shfl_xor_sync(0xffffffffu, send.y, 1));
                            const float4 o = odd ? make_float4(got.x, got.y, v1.x, v1.y) : make_float4(v0.x, v0.y, got.x, got.y);
                            const int r = rw + (j + odd) * 8 + 4 * (q >> 1);
                            if (tk >= p.ntok || r >= sg.rows) continue;
                            *reinterpret_cast<float4*>(static_cast<float*>(sg.dst) + (int64_t) tk * sg.ld + r) = o;
                        }
                    }
                    continue;
                }
                if (tk >= p.ntok) continue;
                if (skc) {   // the share's exact sums, added in any order (int32): i8_finish stores the total
                    int* prow = p.sk + (int64_t) (tk - p.sk_tok0 * C::BT) * sg.rows;
#pragma unroll
                    for (int mr = 0; mr < C::MR; ++mr) {
                        const int r = pc.row0 + wrw * C::WROW + mr * 8 + c2;
                        if (r < sg.rows) {
                            atomicAdd(prow + r, acc[mt][mr][2 * h]);
                            atomicAdd(prow + r + 1, acc[mt][mr][2 * h + 1]);
                        }
                    }
                    continue;
                }
                if (p.part != nullptr) {   // the split's exact sums; i8_finish adds the splits and scales them
                    int* prow = p.part + ((int64_t) split * p.ntok + tk) * p.part_ld + sg.part_off;
#pragma unroll
                    for (int mr = 0; mr < C::MR; ++mr) {
                        const int r = pc.row0 + wrw * C::WROW + mr * 8 + c2;
                        if (r < sg.rows) *reinterpret_cast<int2*>(prow + r) = make_int2(acc[mt][mr][2 * h], acc[mt][mr][2 * h + 1]);
                    }
                    continue;
                }
                const float sa = sc_tok[wtk * C::WTOK + mt * 16 + g + h * 8];
#pragma unroll
                for (int mr = 0; mr < C::MR; ++mr) {
                    const int r = pc.row0 + wrw * C::WROW + mr * 8 + c2;
                    if (r >= sg.rows) continue;   // the segment's last tile past its rows
                    const float2 swv = *reinterpret_cast<const float2*>(sc_row + wrw * C::WROW + mr * 8 + c2);
                    i8_store2(sg.dst, sg.ld, tk, r,
                              make_float2(i8_value(acc[mt][mr][2 * h], sa, swv.x), i8_value(acc[mt][mr][2 * h + 1], sa, swv.y)),
                              p.epi);
                }
            }
    });
}

// The splits' sums of a split-K product added (exact in int32, so in any order) and stored as the GEMM's epilogue would:
// the same bits as one CTA over the whole K. Two rows a thread.
__global__ void __launch_bounds__(256) finish_kernel(const int* __restrict__ part, int64_t pld, int splits, int ntok, int rows,
                                                     const float* __restrict__ a_scale, const float* __restrict__ w_scale,
                                                     void* __restrict__ dst, int64_t ld, int epi) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x, half = rows / 2;
    if (i >= (int64_t) ntok * half) return;
    const int tk = (int) (i / half), r = 2 * (int) (i - (int64_t) tk * half);
    int2 s = make_int2(0, 0);
    for (int k = 0; k < splits; ++k) {
        const int2 v = *reinterpret_cast<const int2*>(part + ((int64_t) k * ntok + tk) * pld + r);
        s.x += v.x;
        s.y += v.y;
    }
    const float sa = a_scale[tk];
    const float2 swv = *reinterpret_cast<const float2*>(w_scale + r);
    i8_store2(dst, ld, tk, r, make_float2(i8_value(s.x, sa, swv.x), i8_value(s.y, sa, swv.y)), epi);
}

// The few-token form (decode and verify windows): one warp per weight row, the row read once for every token, the
// exact int32 dot product and then the GEMM's own epilogue arithmetic, so the bits are the GEMM's.
constexpr int GV_WARPS = 8;
template <int T>
__global__ void __launch_bounds__(GV_WARPS * 32) gemv_kernel(const __grid_constant__ Args p, const void* __restrict__ act,
                                                             int64_t K) {
    const int lane = threadIdx.x & 31;
    int64_t row = (int64_t) blockIdx.x * GV_WARPS + (threadIdx.x >> 5);
    int si = 0;
    while (si + 1 < p.nseg && row >= p.seg[si].rows) { row -= p.seg[si].rows; ++si; }
    const Seg sg = p.seg[si];
    if (row >= sg.rows) return;
    const int8_t* wr = reinterpret_cast<const int8_t*>(p.tm[1 + si].w[0]) + row * K;
    const int8_t* a = static_cast<const int8_t*>(act);
    int sum[T];
#pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = 0;
    for (int64_t off = lane * 16; off < K; off += 512) {
        const int4 wv = __ldg(reinterpret_cast<const int4*>(wr + off));
#pragma unroll
        for (int t = 0; t < T; ++t)
            if (t < p.ntok) {
                const int4 av = __ldg(reinterpret_cast<const int4*>(a + (int64_t) t * K + off));
                sum[t] = __dp4a(wv.x, av.x, sum[t]);
                sum[t] = __dp4a(wv.y, av.y, sum[t]);
                sum[t] = __dp4a(wv.z, av.z, sum[t]);
                sum[t] = __dp4a(wv.w, av.w, sum[t]);
            }
    }
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum[t] += __shfl_xor_sync(0xffffffffu, sum[t], o);
    if (lane < T && lane < p.ntok) {
        int s = sum[0];
#pragma unroll
        for (int t = 1; t < T; ++t) if (lane == t) s = sum[t];
        const float v = i8_value(s, p.a_scale[lane], sg.scale[row]);
        if (p.epi == (int) Epilogue::StoreBF16) {
            static_cast<__nv_bfloat16*>(sg.dst)[(int64_t) lane * sg.ld + row] = __float2bfloat16_rn(v);
        } else {
            float* o = static_cast<float*>(sg.dst) + (int64_t) lane * sg.ld + row;
            *o = p.epi == (int) Epilogue::Add ? __fadd_rn(*o, v) : v;
        }
    }
}

// Rows into a plane: one block per row, with i8_rows.cuh's arithmetic (the producers' fused form gives the same bits).
template <class T> __device__ __forceinline__ float4 load4(const T* p);
template <> __device__ __forceinline__ float4 load4<float>(const float* p) { return *reinterpret_cast<const float4*>(p); }
template <> __device__ __forceinline__ float4 load4<__half>(const __half* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x)), b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
}
template <> __device__ __forceinline__ float4 load4<__nv_bfloat16>(const __nv_bfloat16* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
}
constexpr int QT = 256;
template <class T>
__global__ void __launch_bounds__(QT) quantize_kernel(const T* __restrict__ x, int64_t cols, int64_t ld,
                                                      int8_t* __restrict__ codes, float* __restrict__ scales) {
    __shared__ float red[QT / 32];
    const int64_t r = blockIdx.x;
    const T* xr = x + r * ld;
    float amax = 0.0f;
    for (int64_t c = threadIdx.x * 4; c < cols; c += QT * 4) {
        const float4 v = load4<T>(xr + c);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    amax = block_amax<QT>(amax, red);
    const float s = row_scale(amax), inv = row_inv(amax);
    for (int64_t c = threadIdx.x * 4; c < cols; c += QT * 4) {
        const float4 v = load4<T>(xr + c);
        codes4(codes + r * cols + c, v.x, v.y, v.z, v.w, inv);
    }
    if (threadIdx.x == 0) scales[r] = s;
}

size_t scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * (size_t) cols + 15) & ~(size_t) 15; }

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = [] {
        void* fp = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &q) != cudaSuccess ||
            q != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (EncodeFn) nullptr;
        }
        return reinterpret_cast<EncodeFn>(fp);
    }();
    return f;
}
void tmap(TmaDesc* out, const void* base, int64_t rows, int64_t cols, int box_rows) {
    const EncodeFn f = encode_fn();
    CUtensorMap m{};
    const cuuint64_t dim[2] = {(cuuint64_t) cols, (cuuint64_t) rows}, str[1] = {(cuuint64_t) cols};
    const cuuint32_t box[2] = {(cuuint32_t) BK, (cuuint32_t) box_rows}, es[2] = {1, 1};
    if (f == nullptr || f(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(base), dim, str, box, es,
                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        basalt::log::error("basalt", "i8 gemm: tensor map for a [%lld x %lld] matrix", (long long) rows, (long long) cols);
        std::exit(1);
    }
    std::memcpy(out, &m, sizeof m);
}

int sm_count() {
    static std::atomic<int> n{0};
    int v = n.load(std::memory_order_relaxed);
    if (v == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
        if (v <= 0) v = 1;
        n.store(v, std::memory_order_relaxed);
    }
    return v;
}

void check(const Segment* seg, int nseg, int64_t w_cols, int64_t tokens, int64_t& rows) {
    if (nseg > kMaxSegments || w_cols % BK != 0) {
        basalt::log::error("basalt", "i8 gemm: %d segments of %lld columns", nseg, (long long) w_cols);
        std::exit(1);
    }
    rows = 0;
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        if (s.rows <= 0 || s.rows % 128 != 0 || ((uintptr_t) s.w & 15) != 0 || ((uintptr_t) s.dst & 7) != 0 ||
            s.ld_dst % 2 != 0 || s.ld_dst < s.rows) {
            basalt::log::error("basalt", "i8 gemm: segment %d: [%lld x %lld] matrix, ld %lld, %lld tokens", i,
                               (long long) s.rows, (long long) w_cols, (long long) s.ld_dst, (long long) tokens);
            std::exit(1);
        }
        rows += s.rows;
    }
}

// The raster's group (token tiles): BASALT_I8_RASTER (0: tokens fastest, else that many token tiles a group), else by
// the card's L2: tokens fastest below 64 MB (the weights would not stay in L2 across a group), 4 token tiles above.
int raster_group(int tok_tiles) {
    static std::atomic<int> cached[64];
    int dev = 0;
    cudaGetDevice(&dev);
    int g = dev >= 0 && dev < 64 ? cached[dev].load(std::memory_order_relaxed) : 0;
    if (g == 0) {
        int l2 = 0;
        cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev);
        const char* e = std::getenv("BASALT_I8_RASTER");
        const bool set = e != nullptr && *e != '\0';   // set but empty: unset
        g = set ? std::atoi(e) : l2 >= (64 << 20) ? 4 : -1;
        if (g <= 0) g = -1;   // tokens fastest
        basalt::log::info("basalt", "i8 gemm: CUDA%d (L2 %d MB) raster %s%s", dev, l2 >> 20,
                          g < 0 ? "tokens fastest" : (std::to_string(g) + " token tiles a group").c_str(),
                          set ? " (BASALT_I8_RASTER)" : "");
        if (dev >= 0 && dev < 64) cached[dev].store(g, std::memory_order_relaxed);
    }
    return g < 0 || g > tok_tiles ? tok_tiles : g;
}

template <class C>
int tiles_of(const Segment* seg, int nseg) {
    int tiles = 0;
    for (int i = 0; i < nseg; ++i) tiles += (int) ((seg[i].rows + C::BR - 1) / C::BR);
    return tiles;
}
// the tile epilogue stores 16-byte runs: a Store or StoreBF16 output whose rows start 16-byte aligned
bool wide_stores(const Segment& s, Epilogue epi) {
    const int64_t esz = epi == Epilogue::StoreBF16 ? 2 : 4;
    return epi != Epilogue::Add && ((uintptr_t) s.dst & 15) == 0 && (s.ld_dst * esz) % 16 == 0;
}
// stream-K: the token tiles before sk_tok0 as tiles, the rest shared by sk_ctas CTAs through the int32 sums in sk
struct StreamK {
    int tok0 = 0, ctas = 0;
    int* sums = nullptr;
};
template <class C>
void launch(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t tokens, Epilogue epi, cudaStream_t stream,
            const float* act_scales, int splits = 1, int* part = nullptr, StreamK sk = {}, bool persist = false) {
    static std::atomic<bool> raised[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) { basalt::log::error("basalt", "i8 gemm: device %d out of range", dev); std::exit(1); }
    if (!raised[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(gemm_kernel<C>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) != cudaSuccess) {
            basalt::log::error("basalt", "i8 gemm: shared-memory opt-in failed");
            std::exit(1);
        }
        raised[dev].store(true, std::memory_order_release);
    }
    Args p{};
    tmap(&p.tm[0], act, tokens, w_cols, C::BT);
    int tiles = 0;
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        tmap(&p.tm[1 + i], s.w, s.rows, w_cols, C::BR);
        p.seg[i] = {s.scales ? s.scales : plane_scales(const_cast<void*>(s.w), s.rows, w_cols), s.dst, s.ld_dst, (int) s.rows,
                    tiles, p.part_ld, wide_stores(s, epi), s.planes ? 1 : 0};
        tiles += (int) ((s.rows + C::BR - 1) / C::BR);
        p.part_ld += (int) s.rows;
    }
    p.a_scale = act_scales ? act_scales : plane_scales(const_cast<void*>(act), tokens, w_cols);
    p.nseg = nseg;
    p.ntok = (int) tokens;
    const int tok_all = (int) ((tokens + C::BT - 1) / C::BT);
    p.tok_tiles = sk.ctas > 0 ? sk.tok0 : tok_all;
    p.group = raster_group(p.tok_tiles);
    p.k_tiles = (int) (w_cols / BK);
    p.epi = (int) epi;
    p.tiles = tiles * p.tok_tiles;
    p.splits = splits;
    p.part = splits > 1 ? part : nullptr;
    if (sk.ctas > 0) {
        p.sk = sk.sums;
        p.sk_tok0 = sk.tok0;
        p.sk_ctas = sk.ctas;
        p.sk_units = tiles * (tok_all - sk.tok0) * p.k_tiles;
        cudaMemsetAsync(sk.sums, 0, (size_t) (tokens - (int64_t) sk.tok0 * C::BT) * (size_t) seg[0].rows * 4, stream);
    }
    p.persist = persist;
    const int64_t grid = persist ? std::min<int64_t>(p.tiles, sm_count()) : (int64_t) p.tiles * splits + sk.ctas;
    gemm_kernel<C><<<(unsigned) grid, C::NT, C::SMEM, stream>>>(p);
    ck("gemm");
    if (sk.ctas > 0) {
        const int64_t t0 = (int64_t) sk.tok0 * C::BT, nt = tokens - t0, n = nt * (seg[0].rows / 2);
        void* dst = epi == Epilogue::StoreBF16 ? (void*) (static_cast<__nv_bfloat16*>(seg[0].dst) + t0 * seg[0].ld_dst)
                                               : (void*) (static_cast<float*>(seg[0].dst) + t0 * seg[0].ld_dst);
        finish_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(sk.sums, seg[0].rows, 1, (int) nt, (int) seg[0].rows,
                                                                       p.a_scale + t0, p.seg[0].scale, dst, seg[0].ld_dst, (int) epi);
        ck("finish");
    }
    for (int i = 0; splits > 1 && i < nseg; ++i) {
        const int64_t n = tokens * (seg[i].rows / 2);
        finish_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(part + p.seg[i].part_off, p.part_ld, splits, (int) tokens,
                                                                       (int) seg[i].rows, p.a_scale, p.seg[i].scale, seg[i].dst,
                                                                       seg[i].ld_dst, (int) epi);
        ck("finish");
    }
}

#ifdef BASALT_VOLTA
// basalt-volta: no TMA / mbarrier / int8 mma on sm_70.  A dp4a tile kernel: 64 tokens x 64 rows a CTA, K in 128-byte
// stages through padded shared memory, exact int32 sums, then the tile epilogue's own arithmetic (i8_value, i8_store2's
// rounding), so the stored bits are the TMA kernel's.  Bit-plane weights (the int8 head) are decoded per stage.
constexpr int VBT = 64, VBR = 64, VNT = 256, VLD = BK + 4;   // 132-byte rows: 33 words, conflict-free column reads
__global__ void __launch_bounds__(VNT) volta_gemm_kernel(const __grid_constant__ Args p, const void* __restrict__ act,
                                                         int64_t K, int tiles_per_seg_cum0) {
    __shared__ __align__(16) unsigned char sa[VBT * VLD];
    __shared__ __align__(16) unsigned char sw_[VBR * VLD];
    (void) tiles_per_seg_cum0;
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    int tile = blockIdx.x, si = 0;
    while (si + 1 < p.nseg && tile >= p.seg[si].rows / VBR) { tile -= p.seg[si].rows / VBR; ++si; }
    const Seg sg = p.seg[si];
    const int row0 = tile * VBR, tok0 = blockIdx.y * VBT;
    const int8_t* W = reinterpret_cast<const int8_t*>(p.tm[1 + si].w[0]);
    const int8_t* A = static_cast<const int8_t*>(act);
    int acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0;
    for (int64_t k0 = 0; k0 < K; k0 += BK) {
        // 64 rows x 128 bytes = 512 uint4 each, two per thread
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int it = tid + h * VNT, r = it >> 3, c = (it & 7) * 16;
            const int tk = tok0 + r;
            uint4 av = make_uint4(0, 0, 0, 0);
            if (tk < p.ntok) av = __ldg(reinterpret_cast<const uint4*>(A + (int64_t) tk * K + k0 + c));
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(W + (int64_t) (row0 + r) * K + k0 + c));
            unsigned* da = reinterpret_cast<unsigned*>(sa + r * VLD + c);
            unsigned* dw = reinterpret_cast<unsigned*>(sw_ + r * VLD + c);
            da[0] = av.x; da[1] = av.y; da[2] = av.z; da[3] = av.w;
            dw[0] = wv.x; dw[1] = wv.y; dw[2] = wv.z; dw[3] = wv.w;
        }
        __syncthreads();
        if (sg.planes) {   // one 32-value block a thread: 64 rows x 4 blocks; read all, then write
            const int r = tid >> 2, j = tid & 3;
            const unsigned char* rb = sw_ + r * VLD;
            const unsigned* n = reinterpret_cast<const unsigned*>(rb + 16 * j);
            const unsigned* t = reinterpret_cast<const unsigned*>(rb + 64 + 8 * j);
            const unsigned* l = reinterpret_cast<const unsigned*>(rb + 96 + 8 * j);
            basalt::kernels::i8p::Block b;
            b.nib = make_uint4(n[0], n[1], n[2], n[3]);
            b.top = make_uint2(t[0], t[1]);
            b.low = make_uint2(l[0], l[1]);
            uint32_t q[8];
            basalt::kernels::i8p::codes(b, q);
            __syncthreads();
            unsigned* d = reinterpret_cast<unsigned*>(sw_ + r * VLD + 32 * j);
#pragma unroll
            for (int x = 0; x < 8; ++x) d[x] = q[x];
            __syncthreads();
        }
#pragma unroll 8
        for (int w = 0; w < BK / 4; ++w) {
            int a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = *reinterpret_cast<const int*>(sa + (ty + 16 * i) * VLD + 4 * w);
#pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = *reinterpret_cast<const int*>(sw_ + (tx + 16 * j) * VLD + 4 * w);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = __dp4a(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int tk = tok0 + ty + 16 * i;
        if (tk >= p.ntok) continue;
        const float s_a = p.a_scale[tk];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = row0 + tx + 16 * j;
            const float v = i8_value(acc[i][j], s_a, sg.scale[r]);
            if (p.epi == (int) Epilogue::StoreBF16) {
                static_cast<__nv_bfloat16*>(sg.dst)[(int64_t) tk * sg.ld + r] = __float2bfloat16_rn(v);
            } else {
                float* o = static_cast<float*>(sg.dst) + (int64_t) tk * sg.ld + r;
                *o = p.epi == (int) Epilogue::Add ? __fadd_rn(*o, v) : v;
            }
        }
    }
}


// basalt-volta: the same product on Volta's tensor cores (mma.sync m8n8k4, FP16 x FP16 -> FP32), still exact. The int8
// codes are widened to FP16 on their way to shared memory (integers -128..127, exact); a product is at most 2^14 in
// magnitude, so an FP32 run of at most 1024 of them (fold stages) is an integer of magnitude <= 2^24 at every partial sum,
// which FP32 holds exactly whatever the adder's rounding; each run is then folded into int32 sums. The int32 sums are the
// dp4a kernel's, and the epilogue is its arithmetic, so the stored bits are too. A CTA: 128 rows x BT tokens, warps of 64
// rows x 32 tokens, K in BK-value stages through two shared buffers, two stages' loads in registers ahead of the mma.
template <int BT_, int BK_, int MINB_>
struct HCfg {
    static constexpr int BR = 128, BT = BT_, BK = BK_, MINB = MINB_;
    static constexpr int NT = (BR / 64) * (BT / 32) * 32;
    static constexpr int LD = 2 * BK + 16;              // FP16 rows padded 16 bytes: a load phase's 8 rows on distinct banks
    static constexpr int STAGE = (BR + BT) * LD;         // a stage: the weights' rows, then the tokens'
    static constexpr int FOLD = 1024 / BK;               // stages a FP32 run: 1024 products of at most 2^14
    static constexpr int OLD = BR + 4;                   // the epilogue's int32 tile [token][row]
    static constexpr int SMEM = 2 * STAGE > BT * OLD * 4 ? 2 * STAGE : BT * OLD * 4;
    static constexpr int WU = BR * BK / 16 / NT, AU = BT * BK / 16 / NT;   // a thread's 16-byte loads a stage
    static_assert(FOLD * BK * 128 * 128 <= (1 << 24), "an FP32 run stays exact");
    static_assert(BR * BK / 32 == NT && WU >= 1 && AU >= 1 && WU <= 2 && AU <= 2, "one bit-plane block a thread");
    static_assert(SMEM <= 96 * 1024 && BK % 32 == 0 && 128 % BK == 0, "");
};
using HC = HCfg<128, 64, 1>;   // 8 warps, one CTA an SM (248 registers: the FP32 runs and the int32 sums)

// four int8 codes as two FP16 pairs (values 0-1, 2-3): 0x64xx is 1024 + xx, xx the code + 128
__device__ __forceinline__ void i8x4_f16(unsigned w, unsigned& lo, unsigned& hi) {
    const unsigned u = w ^ 0x80808080u;
    lo = __byte_perm(u, 0x64646464u, 0x5140);
    hi = __byte_perm(u, 0x64646464u, 0x5342);
    asm("sub.f16x2 %0, %0, %1;" : "+r"(lo) : "r"(0x64806480u));
    asm("sub.f16x2 %0, %0, %1;" : "+r"(hi) : "r"(0x64806480u));
}
// 16 codes as FP16 at d (32 bytes)
__device__ __forceinline__ void st16(unsigned char* d, uint4 v) {
    uint4 lo, hi;
    i8x4_f16(v.x, lo.x, lo.y);
    i8x4_f16(v.y, lo.z, lo.w);
    i8x4_f16(v.z, hi.x, hi.y);
    i8x4_f16(v.w, hi.z, hi.w);
    reinterpret_cast<uint4*>(d)[0] = lo;
    reinterpret_cast<uint4*>(d)[1] = hi;
}
__device__ __forceinline__ void mma884(float (&c)[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
        "{%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

template <class C>
__global__ void __launch_bounds__(C::NT, C::MINB) volta_hmma_kernel(const __grid_constant__ Args p, const void* __restrict__ act,
                                                                    int64_t K) {
    constexpr int BR = C::BR, BT = C::BT, BK = C::BK, NT = C::NT, LD = C::LD;
    extern __shared__ __align__(16) unsigned char hsm[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    // the raster: p.group token tiles a group, its row tiles in turn, a group's tiles fastest (the CTAs in flight share
    // their weight and token rows in L2)
    const int id = blockIdx.x, span = p.group * p.tiles, gr = id / span, in = id - gr * span;
    const int gn = min(p.group, p.tok_tiles - gr * p.group);
    int tile = in / gn, si = 0;
    while (si + 1 < p.nseg && tile >= p.seg[si].rows / BR) { tile -= p.seg[si].rows / BR; ++si; }
    const Seg sg = p.seg[si];
    const int row0 = tile * BR, tok0 = (gr * p.group + in % gn) * BT;
    const int8_t* W = reinterpret_cast<const int8_t*>(p.tm[1 + si].w[0]);
    const int8_t* A = static_cast<const int8_t*>(act);
    const int nk = (int) (K / BK);
    // the fragments: quad pair qp's 8 x 8 product takes rows {0-3, 8-11} (+4 for odd qp) of a warp's 16 and tokens
    // {0-3, 8-11} (+4 for qp 2, 3); a lane loads 8 consecutive values of its row and of its token (two k4 steps)
    const int qp = (lane >> 2) & 3, hf = lane >> 4, li = lane & 3;
    const int wr = warp & 1, wt = warp >> 1;
    const int fa = (wr * 64 + hf * 8 + (qp & 1) * 4 + li) * LD;
    const int fb = (BR + wt * 32 + hf * 8 + (qp >> 1) * 4 + li) * LD;

    float accf[4][2][8];
    int acc[4][2][8];
#pragma unroll
    for (int g = 0; g < 4; ++g)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int x = 0; x < 8; ++x) { accf[g][h][x] = 0.0f; acc[g][h][x] = 0; }

    // a stage's loads: plain codes, 16 bytes of a row a load (BK / 16 threads a row); bit planes, one 32-value block (its
    // nibbles, top and low bits) of a weight row a thread, decoded on the way to shared memory
    constexpr int RQ = BK / 16;   // 16-byte pieces a row
    struct Ld {
        uint4 w[C::WU], a[C::AU];
        uint2 t, l;
    };
    const auto load = [&](Ld& L, int kt) {
        const int64_t k0 = (int64_t) kt * BK;
#pragma unroll
        for (int h = 0; h < C::AU; ++h) {
            const int it = tid + h * NT, r = it / RQ, c = (it % RQ) * 16;
            const int tk = tok0 + r;
            L.a[h] = tk < p.ntok ? __ldg(reinterpret_cast<const uint4*>(A + (int64_t) tk * K + k0 + c)) : make_uint4(0, 0, 0, 0);
        }
        if (sg.planes) {
            const int r = tid / (BK / 32), b = (int) ((k0 & 127) >> 5) + tid % (BK / 32);
            const int8_t* base = W + (int64_t) (row0 + r) * K + (k0 & ~(int64_t) 127);
            L.w[0] = __ldg(reinterpret_cast<const uint4*>(base + 16 * b));
            L.t = __ldg(reinterpret_cast<const uint2*>(base + 64 + 8 * b));
            L.l = __ldg(reinterpret_cast<const uint2*>(base + 96 + 8 * b));
        } else {
#pragma unroll
            for (int h = 0; h < C::WU; ++h) {
                const int it = tid + h * NT, r = it / RQ, c = (it % RQ) * 16;
                L.w[h] = __ldg(reinterpret_cast<const uint4*>(W + (int64_t) (row0 + r) * K + k0 + c));
            }
        }
    };
    const auto store = [&](const Ld& L, unsigned char* sb) {
#pragma unroll
        for (int h = 0; h < C::AU; ++h) {
            const int it = tid + h * NT, r = it / RQ, c = (it % RQ) * 16;
            st16(sb + (BR + r) * LD + 2 * c, L.a[h]);
        }
        if (sg.planes) {
            basalt::kernels::i8p::Block b;
            b.nib = L.w[0];
            b.top = L.t;
            b.low = L.l;
            uint32_t q[8];
            basalt::kernels::i8p::codes(b, q);
            unsigned char* d = sb + (tid / (BK / 32)) * LD + 64 * (tid % (BK / 32));
            st16(d, make_uint4(q[0], q[1], q[2], q[3]));
            st16(d + 32, make_uint4(q[4], q[5], q[6], q[7]));
        } else {
#pragma unroll
            for (int h = 0; h < C::WU; ++h) {
                const int it = tid + h * NT, r = it / RQ, c = (it % RQ) * 16;
                st16(sb + r * LD + 2 * c, L.w[h]);
            }
        }
    };
    // stage kt from shared memory; `next` holds stage kt + 1's loads, `spare` takes stage kt + 2's
    const auto stage = [&](int kt, const Ld& next, Ld& spare) {
        if (kt + 2 < nk) load(spare, kt + 2);
        const unsigned char* sb = hsm + (kt & 1) * C::STAGE;
#pragma unroll
        for (int kk = 0; kk < BK / 8; ++kk) {   // 8 values (two k4 steps) a fragment load
            uint4 a[4], b[2];
#pragma unroll
            for (int g = 0; g < 4; ++g) a[g] = *reinterpret_cast<const uint4*>(sb + fa + g * 16 * LD + 16 * kk);
#pragma unroll
            for (int h = 0; h < 2; ++h) b[h] = *reinterpret_cast<const uint4*>(sb + fb + h * 16 * LD + 16 * kk);
#pragma unroll
            for (int g = 0; g < 4; ++g)
#pragma unroll
                for (int h = 0; h < 2; ++h) mma884(accf[g][h], a[g].x, a[g].y, b[h].x, b[h].y);
#pragma unroll
            for (int g = 0; g < 4; ++g)
#pragma unroll
                for (int h = 0; h < 2; ++h) mma884(accf[g][h], a[g].z, a[g].w, b[h].z, b[h].w);
        }
        if ((kt + 1) % C::FOLD == 0 || kt + 1 == nk) {
#pragma unroll
            for (int g = 0; g < 4; ++g)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int x = 0; x < 8; ++x) {
                        acc[g][h][x] += __float2int_rn(accf[g][h][x]);
                        accf[g][h][x] = 0.0f;
                    }
        }
        if (kt + 1 < nk) store(next, hsm + ((kt + 1) & 1) * C::STAGE);
        __syncthreads();
    };

    Ld L0, L1;
    load(L0, 0);
    if (nk > 1) load(L1, 1);
    store(L0, hsm);
    __syncthreads();
    for (int kt = 0; kt < nk; kt += 2) {
        stage(kt, L1, L0);
        if (kt + 1 < nk) stage(kt + 1, L0, L1);
    }
    // the int32 sums through shared memory [token][row], then the dp4a kernel's epilogue two rows a thread, a warp's 64
    // consecutive rows of a token
    int* t32 = reinterpret_cast<int*>(hsm);
#pragma unroll
    for (int g = 0; g < 4; ++g)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int x = 0; x < 8; ++x) {
                const int r = wr * 64 + g * 16 + hf * 8 + (qp & 1) * 4 + (lane & 1) + (x & 2);
                const int t = wt * 32 + h * 16 + ((x >> 2) & 1) * 8 + (qp >> 1) * 4 + (lane & 2) + (x & 1);
                t32[t * C::OLD + r] = acc[g][h][x];
            }
    __syncthreads();
    const int rp = (tid & 63) * 2, r = row0 + rp;
    const float s0 = sg.scale[r], s1 = sg.scale[r + 1];
#pragma unroll 4
    for (int t = tid >> 6; t < BT; t += NT / 64) {
        const int tk = tok0 + t;
        if (tk >= p.ntok) break;
        const int2 v = *reinterpret_cast<const int2*>(t32 + t * C::OLD + rp);
        const float s_a = p.a_scale[tk];
        const float2 o = make_float2(i8_value(v.x, s_a, s0), i8_value(v.y, s_a, s1));
        i8_store2(sg.dst, sg.ld, tk, r, o, p.epi);
    }
}

// the products both kernels take: the segments' arguments (dp4a: VBR-row tiles)
Args volta_args(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t tokens, Epilogue epi, int& tiles,
                int br, const float* act_scales) {
    Args p{};
    tiles = 0;
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        p.tm[1 + i].w[0] = (unsigned long long) (uintptr_t) s.w;
        p.seg[i] = {s.scales ? s.scales : plane_scales(const_cast<void*>(s.w), s.rows, w_cols), s.dst, s.ld_dst, (int) s.rows,
                    tiles, 0, 0, s.planes ? 1 : 0};
        tiles += (int) (s.rows / br);
    }
    p.a_scale = act_scales ? act_scales : plane_scales(const_cast<void*>(act), tokens, w_cols);
    p.nseg = nseg;
    p.ntok = (int) tokens;
    p.epi = (int) epi;
    return p;
}
constexpr int kHmmaGroup = 8;   // the raster's token tiles a group (BASALT_I8_HGROUP)
void volta_hmma(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t tokens, Epilogue epi, cudaStream_t st,
                const float* act_scales) {
    static std::atomic<bool> raised[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) { basalt::log::error("basalt", "i8 gemm: device %d out of range", dev); std::exit(1); }
    if (!raised[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(volta_hmma_kernel<HC>, cudaFuncAttributeMaxDynamicSharedMemorySize, HC::SMEM) != cudaSuccess) {
            basalt::log::error("basalt", "i8 gemm: shared-memory opt-in failed");
            std::exit(1);
        }
        raised[dev].store(true, std::memory_order_release);
    }
    int tiles = 0;
    Args p = volta_args(seg, nseg, w_cols, act, tokens, epi, tiles, HC::BR, act_scales);
    p.tiles = tiles;
    p.tok_tiles = (int) ((tokens + HC::BT - 1) / HC::BT);
    static const int group = [] {
        const char* e = std::getenv("BASALT_I8_HGROUP");
        return e != nullptr && std::atoi(e) > 0 ? std::atoi(e) : kHmmaGroup;
    }();
    p.group = std::min(group, p.tok_tiles);
    volta_hmma_kernel<HC><<<(unsigned) (tiles * p.tok_tiles), HC::NT, HC::SMEM, st>>>(p, act, w_cols);
    ck("volta hmma");
}
// the tensor-core kernel's products: K in whole stages (a bit-plane weight's in whole 128-value chunks), enough tokens
// for its 128-token tiles, and tiles for at least 0.6 of the SMs (fewer: the dp4a kernel's 4x as many CTAs are faster
// on the V100); BASALT_I8_DP4A=1 keeps every product on the dp4a kernel
constexpr int64_t kHmmaMinT = 96;
bool volta_hmma_takes(const Segment* seg, int nseg, int64_t w_cols, int64_t tokens) {
    static const bool off = [] {
        const char* e = std::getenv("BASALT_I8_DP4A");
        return e != nullptr && *e != '\0' && *e != '0';
    }();
    if (off || tokens < kHmmaMinT || w_cols % HC::BK != 0) return false;
    int64_t tiles = 0;
    for (int i = 0; i < nseg; ++i) {
        if (seg[i].rows % HC::BR != 0 || (seg[i].planes && w_cols % BK != 0)) return false;
        tiles += seg[i].rows / HC::BR;
    }
    return 5 * tiles * ((tokens + HC::BT - 1) / HC::BT) >= 3 * (int64_t) sm_count();
}

void volta_dp4a(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t tokens, Epilogue epi, cudaStream_t st,
                const float* act_scales) {
    Args p{};
    int tiles = 0;
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        p.tm[1 + i].w[0] = (unsigned long long) (uintptr_t) s.w;
        p.seg[i] = {s.scales ? s.scales : plane_scales(const_cast<void*>(s.w), s.rows, w_cols), s.dst, s.ld_dst, (int) s.rows,
                    tiles, 0, 0, s.planes ? 1 : 0};
        tiles += (int) (s.rows / VBR);
    }
    p.a_scale = act_scales ? act_scales : plane_scales(const_cast<void*>(act), tokens, w_cols);
    p.nseg = nseg;
    p.ntok = (int) tokens;
    p.epi = (int) epi;
    const dim3 grid((unsigned) tiles, (unsigned) ((tokens + VBT - 1) / VBT));
    volta_gemm_kernel<<<grid, VNT, 0, st>>>(p, act, w_cols, 0);
    ck("volta gemm");
}
// act_scales: the activations' per-token scales when they are not the plane's own (a token slice of a wider plane)
void volta_gemm(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t tokens, Epilogue epi, cudaStream_t st,
                const float* act_scales) {
    if (volta_hmma_takes(seg, nseg, w_cols, tokens)) return volta_hmma(seg, nseg, w_cols, act, tokens, epi, st, act_scales);
    volta_dp4a(seg, nseg, w_cols, act, tokens, epi, st, act_scales);
}
#endif

}  // namespace

size_t plane_bytes(int64_t rows, int64_t cols) { return scale_off(rows, cols) + (size_t) rows * sizeof(float); }
float* plane_scales(void* plane, int64_t rows, int64_t cols) {
    return reinterpret_cast<float*>(static_cast<uint8_t*>(plane) + scale_off(rows, cols));
}

void quantize_into(const void* x, In in, int64_t rows, int64_t cols, int64_t ld, int8_t* codes, float* sc, void* stream) {
    if (rows <= 0) return;
    if (cols % 4 != 0 || ld % 4 != 0) {
        basalt::log::error("basalt", "i8 gemm: rows of %lld values (ld %lld)", (long long) cols, (long long) ld);
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    const unsigned grid = (unsigned) rows;
    if (in == In::F32)
        quantize_kernel<float><<<grid, QT, 0, s>>>(static_cast<const float*>(x), cols, ld, codes, sc);
    else if (in == In::F16)
        quantize_kernel<__half><<<grid, QT, 0, s>>>(static_cast<const __half*>(x), cols, ld, codes, sc);
    else
        quantize_kernel<__nv_bfloat16><<<grid, QT, 0, s>>>(static_cast<const __nv_bfloat16*>(x), cols, ld, codes, sc);
    ck("quantize");
}

void quantize(const void* x, In in, int64_t rows, int64_t cols, int64_t ld, void* plane, void* stream) {
    quantize_into(x, in, rows, cols, ld, static_cast<int8_t*>(plane), plane_scales(plane, rows, cols), stream);
}

namespace {
// gemm_segmented's schedule for a product of more than kGemvMaxT tokens: the tile (bt x br), its K splits, stream-K,
// persistent CTAs. `ws_bytes` 0: no workspace.
struct Plan {
    int bt = 0, br = 0, splits = 1;
    StreamK sk;
    bool persist = false;
};
Plan plan_of(const Segment* seg, int nseg, int64_t w_cols, int64_t tokens, int64_t rows, size_t ws_bytes) {
    const int64_t sms = sm_count(), k_tiles = w_cols / BK;
    const auto waves = [&](int64_t ctas) { return (ctas + sms - 1) / sms; };
    // K split where the output tiles leave SMs idle (a window of a few hundred tokens): the cost in stage times, a
    // split's waves times its stages plus its ring's fill, and the pass that adds the splits (its int32 sums written and
    // read, in the stages' bytes over every SM)
    const auto split_of = [&](int64_t tiles, int bt, int br) {
        double best = (double) waves(tiles) * (double) (k_tiles + 1);
        int split = 1;
        for (int sp = 2; ws_bytes > 0 && sp <= 16; sp *= 2) {
            if (k_tiles % sp != 0 || k_tiles / sp < 2 || (size_t) sp * (size_t) tokens * (size_t) rows * 4 > ws_bytes) continue;
            const double fin = 8.0 * (double) sp * (double) tokens * (double) rows / ((double) sms * (double) (bt + br) * BK);
            const double c = (double) waves(tiles * sp) * (double) (k_tiles / sp + 1) + fin;
            if (c < 0.85 * best) { best = c; split = sp; }
        }
        return split;
    };
    if (tokens <= 32)
        return {Tiny::BT, Tiny::BR, split_of(tiles_of<Tiny>(seg, nseg) * ((tokens + Tiny::BT - 1) / Tiny::BT), Tiny::BT, Tiny::BR)};
    if (tokens < 128)
        return {Small::BT, Small::BR,
                split_of(tiles_of<Small>(seg, nseg) * ((tokens + Small::BT - 1) / Small::BT), Small::BT, Small::BR)};
    // NInfer's routing: the 128 x 256 tile, or 128 x 128 where it fills the card in fewer waves, and K split (the splits'
    // int32 sums in ws) where the tiles leave SMs idle. The cost in a 128 x 256 tile's stage times: the waves
    // times the stages a CTA runs (plus one to fill its ring); a 128 x 128 stage takes about 0.77 of one.
    const int64_t tok_big = (tokens + Big::BT - 1) / Big::BT;
    const int64_t t_big = tiles_of<Big>(seg, nseg) * tok_big, t_mid = tiles_of<Mid>(seg, nseg) * ((tokens + Mid::BT - 1) / Mid::BT);
    double best = (double) waves(t_big) * (double) (k_tiles + 1);
    int split = 1;
    bool mid = false;
    if (const double c = 0.77 * (double) waves(t_mid) * (double) (k_tiles + 1); c < best) { best = c; mid = true; }
    if (ws_bytes > 0)
        for (int s = 2; s <= 16; s *= 2) {
            if (k_tiles % s != 0 || k_tiles / s < 2 || (size_t) s * (size_t) tokens * (size_t) rows * 4 > ws_bytes) continue;
            const double c = (double) waves(t_big * s) * (double) (k_tiles / s + 1);
            if (c < 0.85 * best) { best = c; split = s; mid = false; }
        }
    // stream-K where the tiles leave a part wave: the whole waves' token tiles as tiles, the rest shared evenly by every
    // SM (the stages over the SMs, plus the ring's fill and the zeroing and finishing of the shared tiles' sums)
    StreamK sk;
    if (nseg == 1 && ws_bytes > 0) {
        const int64_t rt = tiles_of<Big>(seg, nseg), dp_tok = t_big / sms * sms / rt;
        const int64_t sk_tiles = t_big - dp_tok * rt, sk_tok = tokens - dp_tok * Big::BT;
        if (dp_tok > 0 && sk_tiles > 0 && (size_t) sk_tok * (size_t) rows * 4 <= ws_bytes) {
            const double c = (double) waves(dp_tok * rt) * (double) (k_tiles + 1) +
                             std::ceil((double) (sk_tiles * k_tiles) / (double) sms) + 2.0 + 8.0 * (double) sk_tiles / (double) sms;
            if (c < 0.85 * best) {
                best = c;
                split = 1;
                mid = false;
                sk = {(int) dp_tok, (int) std::min<int64_t>(sms, sk_tiles * k_tiles), nullptr};
            }
        }
    }
    if (sk.ctas > 0) return {Big::BT, Big::BR, 1, sk};
    if (split > 1) return {Big::BT, Big::BR, split};
    if (mid) return {Mid::BT, Mid::BR};
    // a short K (a few stages a tile) over many waves: persistent CTAs, each tile's stores under the next tile's loads
    return {Big::BT, Big::BR, 1, {}, t_big > sms};
}
}  // namespace

Route route(const Segment* seg, int nseg, int64_t w_cols, int64_t tokens, Epilogue epi, size_t ws_bytes) {
    Route r;
    if (tokens <= kGemvMaxT) return r;
    int64_t rows = 0;
    check(seg, nseg, w_cols, tokens, rows);
    const Plan pl = plan_of(seg, nseg, w_cols, tokens, rows, ws_bytes);
    r.bt = pl.bt;
    r.br = pl.br;
    r.splits = pl.splits;
    r.sk_ctas = pl.sk.ctas;
    r.persistent = pl.persist;
    for (int i = 0; i < nseg && pl.splits == 1; ++i) r.wide += wide_stores(seg[i], epi);
    return r;
}

void gemm_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t tokens, Epilogue epi, void* stream,
                    void* ws, size_t ws_bytes, const float* act_scales) {
    if (tokens <= 0 || nseg < 1) return;
    if (tokens <= kGemvMaxT) return gemv_segmented(seg, nseg, w_cols, act, tokens, epi, stream, act_scales);
    int64_t rows = 0;
    check(seg, nseg, w_cols, tokens, rows);
    const cudaStream_t st = (cudaStream_t) stream;
#ifdef BASALT_VOLTA
    (void) ws; (void) ws_bytes;
    return volta_gemm(seg, nseg, w_cols, act, tokens, epi, st, act_scales);
#endif
    int* part = static_cast<int*>(ws);
    Plan pl = plan_of(seg, nseg, w_cols, tokens, rows, part != nullptr ? ws_bytes : 0);
    if (pl.sk.ctas > 0) {
        pl.sk.sums = part;
        return launch<Big>(seg, nseg, w_cols, act, tokens, epi, st, act_scales, 1, nullptr, pl.sk);
    }
    if (pl.bt == Tiny::BT) return launch<Tiny>(seg, nseg, w_cols, act, tokens, epi, st, act_scales, pl.splits, part);
    if (pl.bt == Small::BT) return launch<Small>(seg, nseg, w_cols, act, tokens, epi, st, act_scales, pl.splits, part);
    if (pl.bt == Mid::BT && pl.br == Mid::BR) return launch<Mid>(seg, nseg, w_cols, act, tokens, epi, st, act_scales);
    launch<Big>(seg, nseg, w_cols, act, tokens, epi, st, act_scales, pl.splits, part, {}, pl.persist);
}

void gemv_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t tokens, Epilogue epi, void* stream,
                    const float* act_scales) {
    if (tokens <= 0 || nseg < 1) return;
    if (nseg > kMaxSegments || w_cols % 16 != 0 || tokens > kGemvMaxT) {
        basalt::log::error("basalt", "i8 gemv: %d segments of %lld columns, %lld tokens", nseg, (long long) w_cols,
                           (long long) tokens);
        std::exit(1);
    }
    Args p{};
    int64_t rows = 0;
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        p.tm[1 + i].w[0] = (unsigned long long) (uintptr_t) s.w;   // the row pointers ride in the unused descriptors
        if (s.planes) {
            basalt::log::error("basalt", "i8 gemv: bit planes take the head's own kernels (i8p_head)");
            std::exit(1);
        }
        p.seg[i] = {s.scales ? s.scales : plane_scales(const_cast<void*>(s.w), s.rows, w_cols), s.dst, s.ld_dst, (int) s.rows, 0};
        rows += s.rows;
    }
    p.a_scale = act_scales ? act_scales : plane_scales(const_cast<void*>(act), tokens, w_cols);
    p.nseg = nseg;
    p.ntok = (int) tokens;
    p.epi = (int) epi;
    const unsigned grid = (unsigned) ((rows + GV_WARPS - 1) / GV_WARPS);
    const cudaStream_t st = (cudaStream_t) stream;
    switch (tokens) {
    case 1: gemv_kernel<1><<<grid, GV_WARPS * 32, 0, st>>>(p, act, w_cols); break;
    case 2: gemv_kernel<2><<<grid, GV_WARPS * 32, 0, st>>>(p, act, w_cols); break;
    case 3: case 4: gemv_kernel<4><<<grid, GV_WARPS * 32, 0, st>>>(p, act, w_cols); break;
    default: gemv_kernel<8><<<grid, GV_WARPS * 32, 0, st>>>(p, act, w_cols); break;
    }
    ck("gemv");
}

void gemm(const void* w, int64_t w_rows, int64_t w_cols, const void* act, int64_t tokens, float* dst, int64_t ld_dst,
          Epilogue epi, void* stream) {
    const Segment s{w, w_rows, dst, ld_dst, nullptr};
    gemm_segmented(&s, 1, w_cols, act, tokens, epi, stream, nullptr, 0);
}

}  // namespace basalt::prefill::i8
