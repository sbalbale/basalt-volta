// src/models/qwen4exp/kernels/qsa_prompt_union_nvfp4_hmma.cuh - basalt-volta: split_d_nvfp4_kernel (the NVFP4 KV
// prompt attention) on Volta's own tensor-core instruction, mma.sync.m8n8k4 (f16 x f16 -> f32).  The sm_80 kernel
// is written in m16n8k16 fragments and ldmatrix, which volta_compat.cuh emulates (four half-redundant HMMA.884 and 16
// shuffles an MMA).  Same CTA and warp roles as split_d_nvfp4_kernel: a CTA per (query, KV head); warp pair `seq`
// takes keys 16 seq .. 16 seq + 15 of every 64-key stage, warp `slice` of the pair dims 128 slice .. + 127 (in the
// rotated domain); the same staging (cp.async of the raw 18-byte blocks), the same per-pair online softmax, the same
// four-way merge, inverse rotation and gate.  Only the products are laid out for m8n8k4 (maps of
// qsa_prompt_union_hmma.cuh: p = (lane & 3) + 4 b4 the lane's row/column, qp = (lane >> 2) & 3 its quadpair):
//   QK (row.col): quadpair qp takes block qp of the slice (32 dims): A row p = key 8 kh + p, B column p = head p, the
//      four k of a step code bytes j, j + 1 of the block -> dims j, j + 1, 16 + j, 17 + j; the quadpairs' partial sums
//      meet in two shuffle steps.
//   PV (row.row): A = P (row p = head p, 4 keys, FP16 through a per-warp row), B row k = key 4 ks + k, columns 4 b4 ..
//      of dim group cg of block qp: dims j, j + 1, 16 + j, 17 + j with j = 4 cg + 2 b4.
// Numerics against split_d_nvfp4_kernel: the same FP16 rotated query, the same decoded FP16 K / V (E2M1 x E4M3,
// exact in FP16), the same per-pair FP32 running max, the same FP16 P; FP32 sums in another order (the emulated
// kernel's are HMMA.884 sums too).  Not bit-identical; same arithmetic.
#pragma once

#include "qsa_prompt_union_common.cuh"
#include "qsa_prompt_union_nvfp4.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {
namespace {

__device__ __forceinline__ void nv4h_mma_rc(float (&d)[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void nv4h_mma_rr(float (&d)[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// two code bytes (b in the low 16 bits) of a block with its scale pair: {dims j, j + 1} and {16 + j, 17 + j} as FP16
__device__ __forceinline__ void nv4h_pair(uint32_t b, __half2 sc_lo, __half2 sc_hi, unsigned& lo, unsigned& hi) {
    const unsigned d0 = ::volta::cvt_f16x2_e2m1x2(b & 0xffu), d1 = ::volta::cvt_f16x2_e2m1x2((b >> 8) & 0xffu);
    lo = hmul2_u32(__byte_perm(d0, d1, 0x5410u), sc_lo);
    hi = hmul2_u32(__byte_perm(d0, d1, 0x7632u), sc_hi);
}

constexpr int NV4H_PLD = 16 + 8;   // halves per P row (8 heads x 16 keys, padded)

struct SplitNv4HmmaSmem {
    SplitNv4Smem u;
    alignas(16) uint16_t p[8][8 * NV4H_PLD];   // per warp: P [head][key], FP16
    float alpha[8][8];                         // per warp: the stage's rescale, by head
};

template <bool GATE, bool BF>
__global__ void __launch_bounds__(256, 2)
    split_d_nvfp4_hmma_kernel(const void* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
                              const int32_t* __restrict__ steps, int cap, int n_q, int n_kv_heads, int page_size,
                              float* __restrict__ attn, const void* __restrict__ qfull, uint16_t* __restrict__ o16,
                              RowQ rq) {
    using S = SplitNv4Smem;
    constexpr int N = S::N;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    SplitNv4HmmaSmem& sh = *reinterpret_cast<SplitNv4HmmaSmem*>(smem_raw);
    S& s = sh.u;
    const int qi = blockIdx.x, head = blockIdx.z;
    if (qi >= n_q) return;
    const int end = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    if (end <= 0) return;
    const int32_t* my = ids + (size_t) qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int seq = warp >> 1, slice = warp & 1;
    const int n_head = n_kv_heads * UHEADS;
    const int b0 = lane & 1, b1 = (lane >> 1) & 1, b2 = (lane >> 2) & 1, b3 = (lane >> 3) & 1, b4 = (lane >> 4) & 1;
    const int pos = (lane & 3) + 4 * b4, qp = (lane >> 2) & 3;

    // Q prologue: FWHT-256 as split_d_nvfp4_kernel, kept in natural dim order
    {
        const int h = warp;
        const size_t at = ((size_t) qi * n_head + head * UHEADS + h) * 256;
        float reg[8];
        if constexpr (BF) {
            const uint16_t* qp16 = static_cast<const uint16_t*>(q) + at;
#pragma unroll
            for (int k = 0; k < 8; ++k) reg[k] = __uint_as_float((uint32_t) qp16[32 * k + lane] << 16);
        } else {
            const float* qp32 = static_cast<const float*>(q) + at;
#pragma unroll
            for (int k = 0; k < 8; ++k) reg[k] = qp32[32 * k + lane];
        }
        fwht256_regs(reg, lane, 1.0f / 16.0f);
#pragma unroll
        for (int k = 0; k < 8; ++k) s.queries[h * 256 + 32 * k + lane] = __half_as_ushort(__float2half_rn(reg[k]));
    }
    __syncthreads();
    // head `pos`, block qp of the slice: step js = code bytes j = 2 js, j + 1 -> {dims j, j + 1}, {16 + j, 17 + j}
    unsigned qr[8][2];
    {
        const uint16_t* qrow = s.queries + pos * 256 + slice * 128 + 32 * qp;
#pragma unroll
        for (int js = 0; js < 8; ++js) {
            qr[js][0] = *reinterpret_cast<const unsigned*>(qrow + 2 * js);
            qr[js][1] = *reinterpret_cast<const unsigned*>(qrow + 16 + 2 * js);
        }
    }
    __syncthreads();

    const auto pair_sync = [&]() {
        switch (seq) {
            case 0: asm volatile("bar.sync 1, 64;\n" ::: "memory"); break;
            case 1: asm volatile("bar.sync 2, 64;\n" ::: "memory"); break;
            case 2: asm volatile("bar.sync 3, 64;\n" ::: "memory"); break;
            default: asm volatile("bar.sync 4, 64;\n" ::: "memory"); break;
        }
    };
    const int first_key = seq * 16;
    constexpr int kNoCell = -2147483647 - 1;
    const auto load_cell = [&](int start) {
        const int key = start + first_key + (lane & 15);
        return key < end ? __ldg(my + key) : kNoCell;
    };
    const auto load_page = [&](int cell) { return cell != kNoCell ? __ldg(p.page_table + cell / page_size) : 0; };
    const auto make_row = [&](int cell, int page) {
        return cell != kNoCell ? (page * n_kv_heads + head) * page_size + (cell % page_size) : -1;
    };
    auto stage_half = [&](bool key, int rows) {
        const uint8_t* src = (key ? p.k_q4 : p.v_q4) + slice * 72;
        uint8_t* dst_base = key ? s.c.k_raw[warp] : s.c.v_raw[warp];
#pragma unroll
        for (int j = 0; j < 5; ++j) {
            const int idx = j * 32 + lane;
            const int k = (min(idx, 143) * 7282) >> 16;
            const int r = __shfl_sync(0xffffffffu, rows, k);
            if (idx < 144) {
                const int pc = idx - k * 9;
                const bool ok = r >= 0;
                cp_zfill<8>(dst_base + k * S::HSTRIDE + pc * 8,
                          src + (ok ? (size_t) r * UNV4_ROWB + pc * 8 : 0), ok);
            }
        }
    };

    // PV accumulators: [cg][i] = head (i & 2) | b0 | 4 b4, column c = (i & 1) | 2 b1 | 4 (i >> 2) of dim group cg
    float acc[4][8];
#pragma unroll
    for (int g = 0; g < 4; ++g)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[g][i] = 0.0f;
    // softmax state of this lane's two heads hh | 2 b1 | 4 b3
    float mx[2] = {-INFINITY, -INFINITY}, smx[2] = {0.0f, 0.0f}, sum[2] = {0.0f, 0.0f};
    constexpr float scale = 1.4426950408889634f / 16.0f;
    uint16_t* pw = sh.p[warp];
    float* wa = sh.alpha[warp];

    int cell0 = load_cell(0);
    int rows = make_row(cell0, load_page(cell0));
    stage_half(true, rows);
    cp_commit();
    stage_half(false, rows);
    cp_commit();
    int a_cell = load_cell(N);
    int a_page = load_page(a_cell);
    int c2 = load_cell(2 * N);

    for (int start = 0, phase = 0; start < end; start += N, phase ^= 1) {
        cp_wait1();
        __syncwarp();
        float sacc[2][8];
#pragma unroll
        for (int kh = 0; kh < 2; ++kh)
#pragma unroll
            for (int i = 0; i < 8; ++i) sacc[kh][i] = 0.0f;
        const uint8_t* kbase = s.c.k_raw[warp];
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const uint8_t* r = kbase + (8 * kh + pos) * S::HSTRIDE + 18 * qp;
            const __half2 sp = nv4_scale_pair(*reinterpret_cast<const uint16_t*>(r));
            const __half2 sl = __low2half2(sp), shh = __high2half2(sp);
            const uint16_t* cw = reinterpret_cast<const uint16_t*>(r + 2);
#pragma unroll
            for (int js = 0; js < 8; ++js) {
                unsigned a0, a1;
                nv4h_pair(cw[js], sl, shh, a0, a1);
                nv4h_mma_rc(sacc[kh], a0, a1, qr[js][0], qr[js][1]);
            }
        }
        // the four quadpairs' partial sums (blocks qp): reduce-scatter over lane bits 2 (key half) and 3 (head half)
        float score[4];
        {
            float r1[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float send = b2 ? sacc[0][i] : sacc[1][i];
                const float keep = b2 ? sacc[1][i] : sacc[0][i];
                r1[i] = keep + __shfl_xor_sync(0xffffffffu, send, 4);
            }
#pragma unroll
            for (int ii = 0; ii < 4; ++ii) {
                const float send = b3 ? r1[ii] : r1[4 + ii];
                const float keep = b3 ? r1[4 + ii] : r1[ii];
                score[ii] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
            }
        }
        // score[ii]: key 8 b2 + ((ii & 2) | b0 | 4 b4) of the pair's 16, head (ii & 1) | 2 b1 | 4 b3

        const bool has_next = start + N < end;
        const int next_rows = has_next ? make_row(a_cell, a_page) : -1;
        __syncwarp();
        if (has_next) stage_half(true, next_rows);
        cp_commit();

        *reinterpret_cast<float4*>(&s.c.logits[phase][seq][slice][lane * 4]) =
            make_float4(score[0], score[1], score[2], score[3]);
        pair_sync();
        {
            const float4 x = *reinterpret_cast<const float4*>(&s.c.logits[phase][seq][slice ^ 1][lane * 4]);
            score[0] += x.x; score[1] += x.y; score[2] += x.z; score[3] += x.w;
        }
#pragma unroll
        for (int ii = 0; ii < 4; ++ii)
            if (start + first_key + 8 * b2 + ((ii & 2) | b0 | 4 * b4) >= end) score[ii] = -INFINITY;

        float alpha[2];
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            float m = fmaxf(score[hh], score[hh + 2]);
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 16));
            const float prev = mx[hh];
            mx[hh] = fmaxf(mx[hh], m);
            smx[hh] = mx[hh] == -INFINITY ? 0.0f : mx[hh] * scale;
            alpha[hh] = ex2(__fmaf_rn(prev, scale, -smx[hh]));
        }
        {
            float ts[2] = {0.0f, 0.0f};
#pragma unroll
            for (int ii = 0; ii < 4; ++ii) {
                const float pr = ex2(__fmaf_rn(score[ii], scale, -smx[ii & 1]));
                ts[ii & 1] += pr;
                const int key = 8 * b2 + ((ii & 2) | b0 | 4 * b4), h = (ii & 1) | 2 * b1 | 4 * b3;
                pw[h * NV4H_PLD + key] = __half_as_ushort(__float2half_rn(pr));
            }
            sum[0] = __fmaf_rn(sum[0], alpha[0], ts[0]);
            sum[1] = __fmaf_rn(sum[1], alpha[1], ts[1]);
        }
        if ((lane & 0x15) == 0) {   // b0 = b2 = b4 = 0: heads 2 b1 + 4 b3 + {0, 1}
            wa[2 * b1 + 4 * b3] = alpha[0];
            wa[2 * b1 + 4 * b3 + 1] = alpha[1];
        }
        __syncwarp();
        {
            const float aa = wa[b0 | 4 * b4], ab = wa[2 | b0 | 4 * b4];
#pragma unroll
            for (int g = 0; g < 4; ++g)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[g][i] *= (i & 2) ? ab : aa;
        }

        cp_wait1();
        __syncwarp();
        const uint8_t* vbase = s.c.v_raw[warp];
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint2 pa = *reinterpret_cast<const uint2*>(pw + pos * NV4H_PLD + 4 * ks);
            const uint8_t* r = vbase + (4 * ks + (lane & 3)) * S::HSTRIDE + 18 * qp;
            const __half2 sp = nv4_scale_pair(*reinterpret_cast<const uint16_t*>(r));
            const __half2 sl = __low2half2(sp), shh = __high2half2(sp);
            const uint16_t* cw = reinterpret_cast<const uint16_t*>(r + 2);
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                unsigned v0, v1;
                nv4h_pair(cw[2 * g + b4], sl, shh, v0, v1);
                nv4h_mma_rr(acc[g], pa.x, pa.y, v0, v1);
            }
        }
        __syncwarp();
        if (has_next) {
            stage_half(false, next_rows);
            a_cell = c2;
            a_page = load_page(a_cell);
            c2 = load_cell(start + 3 * N);
        }
        cp_commit();
    }
    cp_wait0();
    __syncthreads();

#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        float l = sum[hh];
        l += __shfl_xor_sync(0xffffffffu, l, 1);
        l += __shfl_xor_sync(0xffffffffu, l, 4);
        l += __shfl_xor_sync(0xffffffffu, l, 16);
        if ((lane & 0x15) == 0 && slice == 0) {
            const int h = hh | 2 * b1 | 4 * b3;
            s.fin.mxs[seq * UHEADS + h] = l > 0.0f ? smx[hh] : -INFINITY;
            s.fin.sums[seq * UHEADS + h] = l;
        }
    }
#pragma unroll
    for (int g = 0; g < 4; ++g)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = (i & 2) | b0 | 4 * b4, c = (i & 1) | 2 * b1 | 4 * (i >> 2);
            const int d = slice * 128 + 32 * qp + 4 * g + 2 * (c >> 2) + (c & 1) + 16 * ((c >> 1) & 1);
            s.fin.out[(seq * UHEADS + h) * 256 + d] = acc[g][i];
        }
    __syncthreads();

    // ---- the merge, inverse rotation and gate of split_d_nvfp4_kernel, unchanged ----
    float pmax = 0.0f;
    {
        const int h = warp;
        float M = -INFINITY;
#pragma unroll
        for (int w = 0; w < 4; ++w) M = fmaxf(M, s.fin.mxs[w * UHEADS + h]);
        float wt[4], denom = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float mw = s.fin.mxs[w * UHEADS + h];
            wt[w] = mw == -INFINITY ? 0.0f : ex2(mw - M);
            denom = __fmaf_rn(wt[w], s.fin.sums[w * UHEADS + h], denom);
        }
        const float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float a = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) a = __fmaf_rn(wt[w], s.fin.out[(w * UHEADS + h) * 256 + i * 32 + lane], a);
            v[i] = a * inv;
        }
        fwht256_regs(v, lane, 1.0f / 16.0f);
        const int hh = head * UHEADS + h;
        const size_t at_base = ((size_t) qi * n_head + hh) * 256;
        if constexpr (GATE) {
            const size_t gat_base = ((size_t) qi * n_head + hh) * 512 + 256;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = i * 32 + lane;
                float gg;
                if constexpr (BF) gg = __uint_as_float((uint32_t) static_cast<const uint16_t*>(qfull)[gat_base + d] << 16);
                else gg = static_cast<const float*>(qfull)[gat_base + d];
                const __half g = __float2half_rn(v[i] * (1.0f / (1.0f + expf(-gg))));
                pmax = fmaxf(pmax, fabsf(__half2float(g)));
                o16[at_base + d] = __half_as_ushort(g);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) attn[at_base + i * 32 + lane] = v[i];
        }
    }
    if constexpr (GATE) {
        if (rq.codes == nullptr) return;
        __shared__ float red[8];
        pmax = basalt::prefill::i8::block_amax<256>(pmax, red);
        if (t == 0) rq.pamax[(size_t) qi * n_kv_heads + head] = pmax;
        if (!rowq_last(rq, qi, n_kv_heads)) return;
        rowq_emit(rq, o16, qi, n_kv_heads, t, 256);
    }
}

}  // namespace
}  // namespace basalt::kernels
