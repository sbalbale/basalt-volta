// src/models/qwen4exp/kernels/qsa_prompt_union_hmma.cuh - basalt-volta: union_attn_kernel on Volta's own tensor-core
// instruction (mma.sync.m8n8k4, f16 x f16 -> f32).  The sm_80 kernel is written in m16n8k16 fragments and ldmatrix,
// which volta_compat.cuh emulates (each m16n8k16 four half-redundant HMMA.884 plus 16 shuffles, each ldmatrix a
// shuffle cascade).  Same CTA and warp roles (a CTA per (8-query tile, KV head), a warp per query, the union walked in
// 64-key stages, K / V staged and decoded by the very same code), the products laid out for m8n8k4:
//   lane position p = (lane & 3) + 4 ((lane >> 4) & 1), quadpair q = (lane >> 2) & 3; a row-major A row and a
//   column-major B column are lane p's four consecutive k; a row-major B row k = lane & 3 holds columns
//   4 ((lane >> 4) & 1) + 0..3; accumulator i holds row (i & 2) | (lane & 1) | 4 ((lane >> 4) & 1) and column
//   (i & 1) | 2 ((lane >> 1) & 1) | 4 (i >> 2)  (the maps volta-revival measured, attention_wide_hmma.cu).
//   QK: A = 8 key rows x 4 dims of the decoded FP16 tile, B = the query's 8 heads (registers, held for the walk);
//   quadpair q sums dims 64 q .. 64 q + 63 of all 64 keys, the four partial sums meet in two shuffle steps.
//   PV: A = P (8 heads x 4 keys, FP16, through a padded per-warp row), B = 4 value rows; quadpair q owns dims
//   64 q .. 64 q + 63 (lanes 16..31 take the upper 32 of them, a bank-conflict-free 16-byte read per lane).
// Numerics against union_attn_kernel: the same FP16 query (BF16 rounded to FP16 as there), the same decoded FP16
// K / V, the same FP16 P and FP32 softmax statistics; FP32 accumulation on the tensor cores in another order (the
// emulated kernel's sums are HMMA.884 sums too).  Not bit-identical; same arithmetic class.
#pragma once

#include "qsa_prompt_union_common.cuh"
#include "qsa_prompt_union_tile.cuh"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {
namespace {

__device__ __forceinline__ void uh_mma_rc(float (&d)[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void uh_mma_rr(float (&d)[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float uh_sel(bool c, float a, float b) { return c ? a : b; }

constexpr int UH_PLD = 64 + 8;   // halves per P row (8 heads x 64 keys, padded: conflict-free 16-byte reads)

template <bool Q8>
struct UnionHmmaSmem {
    UnionSmem<Q8> u;
    alignas(16) uint16_t p[8][8 * UH_PLD];   // per warp: P [head][key], FP16
    float alpha[8][8];                       // per warp: the stage's rescale, by head
};

template <bool Q8, bool GATE, bool BF>
__global__ void __launch_bounds__(256, 1)
    union_attn_hmma_kernel(const void* __restrict__ q, QsaAttnPools p, const UnionTile* __restrict__ tiles, int n_q,
                           int n_kv_heads, int page_size, float* __restrict__ attn, const void* __restrict__ qfull,
                           uint16_t* __restrict__ o16, RowQ rq) {
    using S = UnionSmem<Q8>;
    constexpr int N = S::N;
    static_assert(N == 64 || N == 32, "stage width");
    constexpr int KG = N / 8;   // 8-key groups a stage
    extern __shared__ __align__(16) unsigned char smem_raw[];
    UnionHmmaSmem<Q8>& sh = *reinterpret_cast<UnionHmmaSmem<Q8>*>(smem_raw);
    S& s = sh.u;
    const int group = (int) gridDim.x - 1 - (int) blockIdx.x, head = blockIdx.y;
    pdl_launch_dependents();
    const UnionTile& tile = tiles[group];
    const int count = tile.count;
    if (count == UFALLBACK) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int b0 = lane & 1, b1 = (lane >> 1) & 1, b2 = (lane >> 2) & 1, b3 = (lane >> 3) & 1, b4 = (lane >> 4) & 1;
    const int pos = (lane & 3) + 4 * b4, qp = (lane >> 2) & 3;
    const int qi = group * UQ + warp;
    const bool live = qi < n_q && ((tile.live >> warp) & 1u);
    const int n_head = n_kv_heads * UHEADS;
    const int end = count * 4;

    // the query: head `pos`, dims 64 qp + 8 j .. + 7, FP16 (column-major B fragments, two per 16-byte chunk)
    uint4 qb[8];
    {
        const int qq = qi < n_q ? qi : 0;
        const size_t at = ((size_t) qq * n_head + head * UHEADS + pos) * 256 + 64 * qp;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint4 v = make_uint4(0, 0, 0, 0);
            if (qi < n_q) {
                if constexpr (BF) {
                    const uint4 r = __ldg(reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(q) + at + 8 * j));
                    v = make_uint4(pack_h2(bf_lo(r.x), bf_hi(r.x)), pack_h2(bf_lo(r.y), bf_hi(r.y)),
                                   pack_h2(bf_lo(r.z), bf_hi(r.z)), pack_h2(bf_lo(r.w), bf_hi(r.w)));
                } else {
                    const float4* src = reinterpret_cast<const float4*>(static_cast<const float*>(q) + at + 8 * j);
                    const float4 x = __ldg(src), y = __ldg(src + 1);
                    v = make_uint4(pack_h2(x.x, x.y), pack_h2(x.z, x.w), pack_h2(y.x, y.y), pack_h2(y.z, y.w));
                }
            }
            qb[j] = v;
        }
    }

    const int8_t* kq = p.k_q;
    const int8_t* vq = p.v_q;
    const uint16_t* ksc = p.k_scale;
    const uint16_t* vsc = p.v_scale;
    const uint16_t* kh = p.k_pool;
    const uint16_t* vh = p.v_pool;
    // ---- the staging of union_attn_kernel, unchanged ----
    struct Rows {
        unsigned m;
        int row[4];
    };
    auto fetch = [&](int start) {
        Rows f{0u, {-1, -1, -1, -1}};
        if (t < N / 4) {
            const int e = start / 4 + t;
            int id = -1;
            if (e < count) {
                const UnionBlock b = tile.blocks[e];
                id = b.id;
                f.m = b.membership;
            }
#pragma unroll
            for (int r = 0; r < 4; ++r)
                if (id >= 0 && ((f.m >> (8 * r)) & 0xffu)) {
                    const int cell = id * 4 + r;
                    const int page = __ldg(p.page_table + cell / page_size);
                    f.row[r] = (page * n_kv_heads + head) * page_size + (cell % page_size);
                }
        }
        return f;
    };
    auto publish = [&](const Rows& f) {
        if (t < N / 4) {
            s.mask[t] = f.m;
#pragma unroll
            for (int r = 0; r < 4; ++r) s.rows[t * 4 + r] = f.row[r];
        }
        __syncthreads();
    };
    auto stage = [&](bool key) {
        if constexpr (Q8) {
            const int8_t* codes = key ? kq : vq;
            const uint16_t* sc = key ? ksc : vsc;
            for (int i = t; i < N * 16; i += 256) {
                const int row = i / 16, c = i % 16;
                const long long r = s.rows[row];
                uint8_t* dst = s.c.codes + row * 256 + c * 16;
                if (r >= 0) cp16(dst, codes + (size_t) r * 256 + c * 16);
                else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
            if (t < N) {
                const long long r = s.rows[t];
                if (r >= 0) cp8(s.c.scales + t * 4, sc + (size_t) r * 4);
                else *reinterpret_cast<uint2*>(s.c.scales + t * 4) = make_uint2(0, 0);
            }
        } else {
            const uint16_t* pool = key ? kh : vh;
            uint16_t* base = s.c.dec + (key ? 0 : N * 256);
            for (int i = t; i < N * 32; i += 256) {
                const int row = i / 32, d = (i % 32) * 8;
                const long long r = s.rows[row];
                uint16_t* dst = base + row * 256 + swz(row, d);
                if (r >= 0) cp16(dst, pool + (size_t) r * 256 + d);
                else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
        }
    };
    auto expand = [&]() {
        if constexpr (Q8) {
            for (int i = t; i < N * 32; i += 256) {
                const int row = i / 32, d = (i % 32) * 8;
                const uint2 packed = *reinterpret_cast<const uint2*>(s.c.codes + row * 256 + d);
                const __half sc0 = __ushort_as_half(s.c.scales[row * 4 + d / 64]);
                const __half sc = (__hisinf(sc0) || __hisnan(sc0)) ? __ushort_as_half(0) : sc0;
                const __half2 sc2 = __halves2half2(sc, sc);
                unsigned out[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const unsigned word = (j < 2 ? packed.x : packed.y) ^ 0x80808080u;
                    const unsigned b = __byte_perm(word, 0x64646464u, (j & 1) ? 0x4342 : 0x4140);
                    const unsigned bias = 0x64806480u;
                    const __half2 codes = __hsub2(*reinterpret_cast<const __half2*>(&b),
                                                  *reinterpret_cast<const __half2*>(&bias));
                    const __half2 v = __hmul2(codes, sc2);
                    out[j] = *reinterpret_cast<const unsigned*>(&v);
                }
                *reinterpret_cast<uint4*>(s.c.dec + row * 256 + swz(row, d)) = make_uint4(out[0], out[1], out[2], out[3]);
            }
            __syncthreads();
        }
    };

    // PV accumulators: [m][e] = dims 64 qp + 8 m + 4 e + (c & 3) + 32 (c >> 2) for column c; rows are heads
    float acc[4][2][8];
#pragma unroll
    for (int m = 0; m < 4; ++m)
#pragma unroll
        for (int e = 0; e < 2; ++e)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[m][e][i] = 0.0f;
    // softmax state of this lane's four QK heads: slot hs = (i & 1) + 2 (i >> 2) is head (i & 1) + 2 b1 + 4 (i >> 2)
    float mx[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY}, sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    constexpr float scale = 1.4426950408889634f / 16.0f;   // log2(e) / sqrt(256)
    uint16_t* pw = sh.p[warp];

    Rows ahead{};
    if (end > 0) {
        publish(fetch(0));
        stage(true);
        cp_commit();
        ahead = fetch(N);
    }
    for (int start = 0; start < end; start += N) {
        cp_wait0();
        __syncthreads();
        expand();
        stage(false);
        cp_commit();
        const bool mine = __any_sync(0xffffffffu, lane < N / 4 && (s.mask[lane] & (0x01010101u << warp)));
        float sc[2][8];   // after the reduction: key groups 4 b2 + 2 b3 + k (N = 64), heads by column
        if (mine) {
            float sacc[KG][8];
#pragma unroll
            for (int g = 0; g < KG; ++g)
#pragma unroll
                for (int i = 0; i < 8; ++i) sacc[g][i] = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
#pragma unroll
                for (int g = 0; g < KG; ++g) {
                    const int r = g * 8 + pos;
                    const uint4 kv = *reinterpret_cast<const uint4*>(s.c.dec + r * 256 + swz(r, 64 * qp + 8 * j));
                    uh_mma_rc(sacc[g], kv.x, kv.y, qb[j].x, qb[j].y);
                    uh_mma_rc(sacc[g], kv.z, kv.w, qb[j].z, qb[j].w);
                }
            }
            // the four quadpairs' partial sums (dims 64 qp ..): reduce-scatter over lane bits 2 and 3
            if constexpr (KG == 8) {
                float r1[4][8];
#pragma unroll
                for (int k = 0; k < 4; ++k)
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float send = uh_sel(b2, sacc[k][i], sacc[k + 4][i]);
                        const float keep = uh_sel(b2, sacc[k + 4][i], sacc[k][i]);
                        r1[k][i] = keep + __shfl_xor_sync(0xffffffffu, send, 4);
                    }
#pragma unroll
                for (int k = 0; k < 2; ++k)
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float send = uh_sel(b3, r1[k][i], r1[k + 2][i]);
                        const float keep = uh_sel(b3, r1[k + 2][i], r1[k][i]);
                        sc[k][i] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
                    }
            } else {   // N = 32: four groups, one a lane after the two steps (sc[1] stays masked)
                float r1[2][8];
#pragma unroll
                for (int k = 0; k < 2; ++k)
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float send = uh_sel(b2, sacc[k][i], sacc[k + 2][i]);
                        const float keep = uh_sel(b2, sacc[k + 2][i], sacc[k][i]);
                        r1[k][i] = keep + __shfl_xor_sync(0xffffffffu, send, 4);
                    }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float send = uh_sel(b3, r1[0][i], r1[1][i]);
                    const float keep = uh_sel(b3, r1[1][i], r1[0][i]);
                    sc[0][i] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
                    sc[1][i] = -INFINITY;
                }
            }
            // the membership mask (a cell of the union this query did not select: -inf)
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int g = KG == 8 ? 4 * b2 + 2 * b3 + k : 2 * b2 + b3;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = g * 8 + ((i & 2) | b0 | 4 * b4);
                    if ((KG == 8 || k == 0) && !(s.mask[r >> 2] & (1u << (8 * (r & 3) + warp)))) sc[k][i] = -INFINITY;
                }
            }
        }
        cp_wait0();
        __syncthreads();   // every warp's QK is done with K; V has arrived
        expand();
        const uint16_t* vs = s.c.dec + (Q8 ? 0 : N * 256);
        if (start + N < end) {
            publish(ahead);
            stage(true);
            cp_commit();
            ahead = fetch(start + 2 * N);
        }
        if (!mine) continue;
        // online softmax (log2 domain) over the stage, as union_attn_kernel
        float alpha[4], smx[4];
#pragma unroll
        for (int hs = 0; hs < 4; ++hs) {
            const int i0 = (hs & 1) + 4 * (hs >> 1);
            float m = fmaxf(fmaxf(sc[0][i0], sc[0][i0 + 2]), fmaxf(sc[1][i0], sc[1][i0 + 2]));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 8));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 16));
            const float prev = mx[hs];
            mx[hs] = fmaxf(mx[hs], m);
            smx[hs] = mx[hs] == -INFINITY ? 0.0f : mx[hs] * scale;
            alpha[hs] = ex2(__fmaf_rn(prev, scale, -smx[hs]));
        }
        float ts[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int g = KG == 8 ? 4 * b2 + 2 * b3 + k : 2 * b2 + b3;
            if (KG != 8 && k == 1) break;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int hs = (i & 1) + 2 * (i >> 2);
                const float pr = ex2(__fmaf_rn(sc[k][i], scale, -smx[hs]));
                ts[hs] += pr;
                const int r = g * 8 + ((i & 2) | b0 | 4 * b4), h = (i & 1) + 2 * b1 + 4 * (i >> 2);
                pw[h * UH_PLD + r] = __half_as_ushort(__float2half_rn(pr));
            }
        }
#pragma unroll
        for (int hs = 0; hs < 4; ++hs) sum[hs] = __fmaf_rn(sum[hs], alpha[hs], ts[hs]);
        if ((lane & ~2) == 0) {   // lanes 0 and 2: heads 2 b1 + {0, 1, 4, 5}
#pragma unroll
            for (int hs = 0; hs < 4; ++hs) sh.alpha[warp][(hs & 1) + 2 * b1 + 4 * (hs >> 1)] = alpha[hs];
        }
        __syncwarp();
        {
            const float aa = sh.alpha[warp][b0 + 4 * b4], ab = sh.alpha[warp][2 + b0 + 4 * b4];
#pragma unroll
            for (int m = 0; m < 4; ++m)
#pragma unroll
                for (int e = 0; e < 2; ++e)
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[m][e][i] *= (i & 2) ? ab : aa;
        }
#pragma unroll
        for (int kp = 0; kp < N / 8; ++kp) {
            const uint4 pa = *reinterpret_cast<const uint4*>(pw + pos * UH_PLD + 8 * kp);
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const unsigned a0 = hf ? pa.z : pa.x, a1 = hf ? pa.w : pa.y;
                const int r = 8 * kp + 4 * hf + (lane & 3);
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const uint4 vv = *reinterpret_cast<const uint4*>(vs + r * 256 + swz(r, (8 * qp + m + 4 * b4) * 8));
                    uh_mma_rr(acc[m][0], a0, a1, vv.x, vv.y);
                    uh_mma_rr(acc[m][1], a0, a1, vv.z, vv.w);
                }
            }
        }
        __syncwarp();   // P and alpha are read before the next stage writes them
    }
    cp_wait0();
    float pmax = 0.0f;
    if (live) {
        // the row sums: this lane's four QK heads over every key lane, then to the PV heads through shared memory
        float l[4];
#pragma unroll
        for (int hs = 0; hs < 4; ++hs) {
            l[hs] = sum[hs];
            l[hs] += __shfl_xor_sync(0xffffffffu, l[hs], 1);
            l[hs] += __shfl_xor_sync(0xffffffffu, l[hs], 4);
            l[hs] += __shfl_xor_sync(0xffffffffu, l[hs], 8);
            l[hs] += __shfl_xor_sync(0xffffffffu, l[hs], 16);
        }
        __syncwarp();
        if ((lane & ~2) == 0) {
#pragma unroll
            for (int hs = 0; hs < 4; ++hs) sh.alpha[warp][(hs & 1) + 2 * b1 + 4 * (hs >> 1)] = l[hs] > 0.0f ? 1.0f / l[hs] : 0.0f;
        }
        __syncwarp();
        const float inva = sh.alpha[warp][b0 + 4 * b4], invb = sh.alpha[warp][2 + b0 + 4 * b4];
#pragma unroll
        for (int m = 0; m < 4; ++m)
#pragma unroll
            for (int e = 0; e < 2; ++e)
#pragma unroll
                for (int i = 0; i < 8; i += 2) {
                    const float inv = (i & 2) ? invb : inva;
                    const float x = acc[m][e][i] * inv, y = acc[m][e][i + 1] * inv;
                    const int c = 2 * b1 + 4 * (i >> 2);   // (i & 1) = 0: the pair's first column
                    const int h = head * UHEADS + ((i & 2) | b0 | 4 * b4);
                    const int d = 64 * qp + 8 * m + 4 * e + (c & 3) + 32 * (c >> 2);
                    const size_t at = ((size_t) qi * n_head + h) * 256 + d;
                    if constexpr (GATE) {
                        const size_t gat = ((size_t) qi * n_head + h) * 512 + 256 + d;
                        float2 g;
                        if constexpr (BF) {
                            const unsigned w = *reinterpret_cast<const unsigned*>(static_cast<const uint16_t*>(qfull) + gat);
                            g = make_float2(bf_lo(w), bf_hi(w));
                        } else {
                            g = *reinterpret_cast<const float2*>(static_cast<const float*>(qfull) + gat);
                        }
                        const auto gate = [](float a, float b) {
                            return __float2half_rn(a * (1.0f / (1.0f + expf(-b))));
                        };
                        const __half gx = gate(x, g.x), gy = gate(y, g.y);
                        pmax = fmaxf(pmax, fmaxf(fabsf(__half2float(gx)), fabsf(__half2float(gy))));
                        *reinterpret_cast<ushort2*>(o16 + at) = make_ushort2(__half_as_ushort(gx), __half_as_ushort(gy));
                    } else {
                        *reinterpret_cast<float2*>(attn + at) = make_float2(x, y);
                    }
                }
    }
    if constexpr (GATE) {
        if (rq.codes == nullptr) return;
        pmax = basalt::prefill::i8::warp_amax(pmax);
        if (lane == 0 && qi < n_q) rq.pamax[(size_t) qi * n_kv_heads + head] = pmax;
        if (!rowq_last(rq, group * UQ, n_kv_heads)) return;
        if (qi < n_q) rowq_emit(rq, o16, qi, n_kv_heads, lane, 32);
    }
}

}  // namespace
}  // namespace basalt::kernels
