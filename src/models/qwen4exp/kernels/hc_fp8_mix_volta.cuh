// src/models/qwen4exp/kernels/hc_fp8_mix_volta.cuh - basalt-volta: hc_fp8_mix.cu's read on sm_70 (no FP8 MMA, no TMA,
// no cp.async) in three kernels with many CTAs each, every window width the same per-token arithmetic:
//   combine:  combine_stream_encode's CTA a token's stream (R', the norm, the normalized BF16 rows, E4M3 codes and a scale
//             per K segment of 512, the injection partials), the routed experts' picks loaded together
//   down:     a warp a K segment and a CTA `Rows` rank rows: the segment's E4M3 code products (exact) summed in fp32, then
//             finish_small_down's reduction over the segments (their scales, in segment order), the row scale and SiLU
//   up:       a half warp a w_up row; each CTA quantizes the rank vector as finish_small_down does (one E4M3 scale a
//             token), the row's products (exact) summed in fp32, then A8UpEpilogue's gate and the mean over the streams
// Only the order of the fp32 sums inside a K segment's (down) or a row's (up) products differs from the MMA chains.
// The E4M3 codes are decoded exactly with integer ops: the code's bits shifted into fp32's fields are value * 2^-120
// (subnormal codes as fp32 denormals); a weight's stays scaled (its products and sums are value * 2^-120 exactly, no
// result reaches the denormal range with bits to lose), the activation's is scaled back with one exact multiply.  The
// PTX below has no .ftz, whatever the build's flags.  NaN codes (0x7f, 0xff) never occur: the copies are finite and the
// activations are encoded with satfinite.
#pragma once

#include "hc_fp8_mix_encoded.cuh"
#include "hc_fp8_mix_io.cuh"

namespace basalt::kernels {
namespace {
namespace hcv {

constexpr int kParts = 16, kSegK = G::kTotal / kParts;   // the down product's K segments (512 codes)
constexpr int kMaxTile = 4;                                // tokens a pass of the down and up kernels
constexpr int kDownRows = 4;                               // rank rows a down CTA: 64 CTAs of 16 warps
constexpr int kUpFeatures = 16;                            // features a up CTA (64 w_up rows): 128 CTAs of 8 warps
constexpr int kMaxPasses = 8;                              // the grids' token-tile dimension at most
static_assert(kSegK == 32 * 16 && G::kRank == 256 && G::kRank % kDownRows == 0 && G::kWidth % kUpFeatures == 0);

__device__ __forceinline__ float fma_rn(float a, float b, float c) {
    float d;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
    return d;
}
__device__ __forceinline__ float mul_rn(float a, float b) {
    float d;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}
__device__ __forceinline__ float two120() { return __int_as_float(0x7b800000); }   // 2^120

// byte B of `word` (an E4M3 code) as value * 2^-120, exactly
template <int B>
__device__ __forceinline__ float e4m3_scaled(unsigned word) {
    const int top = (int) (B == 3 ? word : word << (24 - 8 * B));
    return __int_as_float((top >> 4) & (int) 0x87f00000u);
}
// sixteen codes, scaled (Exact: the values)
template <bool Exact>
__device__ __forceinline__ void decode16(uint4 q, float (&v)[16]) {
    const unsigned w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[4 * i + 0] = e4m3_scaled<0>(w[i]);
        v[4 * i + 1] = e4m3_scaled<1>(w[i]);
        v[4 * i + 2] = e4m3_scaled<2>(w[i]);
        v[4 * i + 3] = e4m3_scaled<3>(w[i]);
    }
    if constexpr (Exact) {
#pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = mul_rn(v[i], two120());
    }
}

// V values (a power of two) summed across a group of Lanes lanes (xor offsets Lanes / 2 .. 1), each of the group's
// lanes left with one full sum in a[0]: value (lane % Lanes) / (Lanes / V) (halving exchange, then a butterfly)
template <int Lanes, int V>
__device__ __forceinline__ float reduce_scatter(float (&a)[V], int lane) {
    static_assert(V >= 1 && V <= Lanes && (V & (V - 1)) == 0);
    int count = V;
#pragma unroll
    for (int o = Lanes / 2; o > 0; o >>= 1) {
        if (count > 1) {
            const int half = count / 2;
            const bool upper = (lane & o) != 0;
#pragma unroll
            for (int i = 0; i < V / 2; ++i)
                if (i < half) {
                    const float send = upper ? a[i] : a[i + half], keep = upper ? a[i + half] : a[i];
                    a[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
                }
            count = half;
        } else {
            a[0] += __shfl_xor_sync(0xffffffffu, a[0], o);
        }
    }
    return a[0];
}
__host__ __device__ constexpr int pow2_ceil(int x) { return x <= 1 ? 1 : 2 * pow2_ceil((x + 1) / 2); }

// combine8's block output of token t at features d..d+7 when it is the routed experts' combine (block8's arithmetic),
// every pick's loads issued together
__device__ __forceinline__ void parts4(const Inputs& o, int t, int d, float (&b)[4]) {
    const float* p = o.c_parts + (std::int64_t) t * o.c_k * G::kWidth + d;
    const float* w = o.c_w + t * o.c_k;
    float4 x[kMaxParts];
    float wj[kMaxParts];
#pragma unroll
    for (int j = 0; j < kMaxParts; ++j)
        if (j < o.c_k) {
            x[j] = load_vec<float4>(p + (std::int64_t) j * G::kWidth);
            wj[j] = w[j];
        }
    float4 sh{};
    if (o.c_shared != nullptr) sh = load_vec<float4>(o.c_shared + (std::int64_t) t * G::kWidth + d);
    b[0] = x[0].x * wj[0]; b[1] = x[0].y * wj[0]; b[2] = x[0].z * wj[0]; b[3] = x[0].w * wj[0];
#pragma unroll
    for (int j = 1; j < kMaxParts; ++j)
        if (j < o.c_k) {
            b[0] = fmaf(x[j].x, wj[j], b[0]); b[1] = fmaf(x[j].y, wj[j], b[1]);
            b[2] = fmaf(x[j].z, wj[j], b[2]); b[3] = fmaf(x[j].w, wj[j], b[3]);
        }
    if (o.c_shared != nullptr) {
        b[0] += sh.x; b[1] += sh.y; b[2] += sh.z; b[3] += sh.w;
    }
}

// combine_stream_encode<Segment<16, 16>, M, Inject> with combine8's loads in flight together (the same arithmetic)
template <Mode M, bool Inject>
__global__ __launch_bounds__(256) void combine(Inputs o, const Bf* weight, std::uint8_t* codes, float* controls,
                                               Bf* normalized) {
    constexpr int H = G::kWidth, Parts = kParts, LocalParts = Parts / 4, WarpsPerPart = 8 / LocalParts;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, t = blockIdx.x / 4, s = blockIdx.x % 4;
    const int row = t * 4 + s, d = tid * 8;
    const int start = row * H + d;
    float gain[8];
    gain8(o.w_norm + s * H + d, gain);
    [[maybe_unused]] Bf16x8Pack iw[4];
    if constexpr (Inject) {
#pragma unroll
        for (int j = 0; j < 4; ++j) iw[j] = load_vec<Bf16x8Pack>(weight + (j * 4 + s) * H + d);
    }
    float v[8];
    {
        const float* in = o.R + (std::int64_t) row * H + d;
        const float4 lo = load_vec<float4>(in), hi = load_vec<float4>(in + 4);
        v[0] = lo.x; v[1] = lo.y; v[2] = lo.z; v[3] = lo.w; v[4] = hi.x; v[5] = hi.y; v[6] = hi.z; v[7] = hi.w;
    }
    if constexpr (M != Mode::None) {
        float b[8];
        if constexpr (M == Mode::Parts) {
            float b0[4], b1[4];
            parts4(o, t, d, b0);
            parts4(o, t, d + 4, b1);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                b[i] = b0[i];
                b[4 + i] = b1[i];
            }
        } else {
            block8<M>(o, t, d, b);
        }
        const float gate = gate_of(o, row);
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = fmaf(b[i], gate, v[i]);
    }
    float sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) sum += v[i] * v[i];
    if (M != Mode::None || o.R_out != o.R) {
        store_vec(o.R_out + (std::int64_t) row * H + d, make_float4(v[0], v[1], v[2], v[3]));
        store_vec(o.R_out + (std::int64_t) row * H + d + 4, make_float4(v[4], v[5], v[6], v[7]));
    }
    __shared__ float sums[8], inverse, warp_maxima[8], warp_dots[4][8], segment_scales[LocalParts];
    sum = block_reduce_sum<256>(sum, sums);
    if (tid == 0) inverse = rsqrtf(sum * (1.F / H) + o.epsilon);
    __syncthreads();
    const Bf16x8Pack xn = normalize8(v, gain, inverse);
    store_vec(normalized + start, load_vec<uint4>(&xn));
    float2 x[4];
    float maximum = 0;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        x[p] = __bfloat1622float2(xn.pair[p]);
        maximum = fmaxf(maximum, fmaxf(fabsf(x[p].x), fabsf(x[p].y)));
    }
    if constexpr (Inject) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const Bf16x8Pack& w = iw[j];
            float a = 0;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                auto y = __bfloat1622float2(w.pair[p]);
                a = fmaf(x[p].x, y.x, a);
                a = fmaf(x[p].y, y.y, a);
            }
            a = warp_reduce_sum(a);
            if (lane == 0) warp_dots[j][warp] = a;
        }
    }
    maximum = warp_max(maximum);
    if (lane == 0) warp_maxima[warp] = maximum;
    __syncthreads();
    const int part = warp / WarpsPerPart, idx = t * Parts + s * LocalParts + part;
    if (warp % WarpsPerPart == 0) {
        if (lane == 0) {
            maximum = warp_maxima[warp];
#pragma unroll
            for (int i = 1; i < WarpsPerPart; ++i) maximum = fmaxf(maximum, warp_maxima[warp + i]);
            controls[idx] = segment_scales[part] = maximum / 448.F;
        }
        if constexpr (Inject)
            if (lane < 4) {
                float a = warp_dots[lane][warp];
#pragma unroll
                for (int i = 1; i < WarpsPerPart; ++i) a += warp_dots[lane][warp + i];
                controls[o.columns * Parts + idx * 4 + lane] = a;
            }
    }
    __syncthreads();
    const float inv = segment_scales[part] > 0 ? 1.F / segment_scales[part] : 0;
    alignas(8) std::uint16_t bits[4];
#pragma unroll
    for (int p = 0; p < 4; ++p)
        bits[p] = __nv_cvt_float2_to_fp8x2(make_float2(x[p].x * inv, x[p].y * inv), __NV_SATFINITE, __NV_E4M3);
    store_vec(codes + start, load_vec<uint2>(bits));
}

// The down product and finish_small_down's reduction and SiLU (not its quantization: the up kernel's).  Warp `part`
// takes K segment `part`, 16 codes a lane, for the CTA's Rows rank rows; tokens Tile at a time.  values: [m][Rank].
template <int Tile, int Rows>
__global__ __launch_bounds__(512) void down(const std::uint8_t* __restrict__ codes, const float* controls,
                                            const std::uint8_t* __restrict__ wcodes, const Bf* __restrict__ wscales,
                                            float* values, float* inject_out, int m) {
    constexpr int K = G::kTotal, R = G::kRank;
    const int tid = threadIdx.x, lane = tid % 32, part = tid / 32;
    const int row0 = blockIdx.x * Rows;
    __shared__ float partial[Tile][kParts][Rows];
    float w[Rows][16];   // value * 2^-120
#pragma unroll
    for (int i = 0; i < Rows; ++i)
        decode16<false>(__ldg(reinterpret_cast<const uint4*>(wcodes + (std::size_t) (row0 + i) * K + part * kSegK + lane * 16)), w[i]);
    for (int t0 = blockIdx.y * Tile; t0 < m; t0 += gridDim.y * Tile) {
        const int n = min(Tile, m - t0);
        // the finishing threads' segment scales (or injection partials), before the products
        const int ft = tid < Tile * Rows ? tid / Rows : (tid - 32) / G::kStreams;
        const bool finisher = tid < Tile * Rows && ft < n;
        const bool injector = inject_out != nullptr && blockIdx.x == 0 && tid >= 32 && tid < 32 + Tile * G::kStreams && ft < n;
        float fin[kParts];
        if (finisher || injector) {
#pragma unroll
            for (int p = 0; p < kParts; ++p)
                fin[p] = finisher ? controls[(t0 + ft) * kParts + p]
                                  : controls[m * kParts + ((t0 + ft) * kParts + p) * G::kStreams + (tid - 32) % G::kStreams];
        }
        float acc[Rows][Tile];
#pragma unroll
        for (int t = 0; t < Tile; ++t) {
            float x[16];
            const int tok = t < n ? t0 + t : t0;
            decode16<true>(__ldg(reinterpret_cast<const uint4*>(codes + (std::size_t) tok * K + part * kSegK + lane * 16)), x);
#pragma unroll
            for (int i = 0; i < Rows; ++i) {
                float a = 0;
#pragma unroll
                for (int k = 0; k < 16; ++k) a = fma_rn(w[i][k], x[k], a);
                acc[i][t] = a;
            }
        }
        {
            constexpr int V = pow2_ceil(Rows * Tile), Spread = 32 / V;
            float a[V];
#pragma unroll
            for (int v = 0; v < V; ++v) a[v] = v < Rows * Tile ? acc[v / Tile][v % Tile] : 0.F;
            const float total = reduce_scatter<32, V>(a, lane);
            const int v = lane / Spread;
            if (lane % Spread == 0 && v < Rows * Tile) partial[v % Tile][part][v / Tile] = mul_rn(total, two120());
        }
        __syncthreads();
        if (finisher) {
            const int i = tid % Rows;
            float sum = 0;
#pragma unroll
            for (int p = 0; p < kParts; ++p) sum = fmaf(partial[ft][p][i], fin[p], sum);
            values[(std::size_t) (t0 + ft) * R + row0 + i] = silu(sum * __bfloat162float(wscales[row0 + i]) * .25F);
        }
        // finish_small_down's injection dots (the combine's segment partials in segment order), by the first CTA
        if (injector) {
            float dot = 0;
#pragma unroll
            for (int p = 0; p < kParts; ++p) dot += fin[p];
            inject_out[(t0 + ft) * G::kStreams + (tid - 32) % G::kStreams] = dot;
        }
        __syncthreads();
    }
}
// The up product with A8UpEpilogue's gate and mix.  The CTA's 4F rows are stream r / F's feature f0 + r % F; half warp h
// takes rows h, h + 16, ..., 16 codes a lane.  Every CTA quantizes the window's rank vectors itself (finish_small_down's
// arithmetic: one E4M3 scale a token, max / 448), into shared memory with lane l's 16 values at float4 slots q * 16 + l.
template <int Tile, int F>
__global__ __launch_bounds__(256, 2) void up(const float* values, const std::uint8_t* __restrict__ wcodes,
                                                       const Bf* __restrict__ wscales, const Bf* z, float* mixed, int m) {
    constexpr int R = G::kRank, H = G::kWidth, Rows = 4 * F, PerHalf = Rows / 16;
    static_assert(Rows % 16 == 0 && R == 256);
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, half = tid / 16, hl = tid % 16;
    const int f0 = blockIdx.x * F;
    __shared__ __align__(16) float xs[Tile][R];
    __shared__ float maxima[Tile][8], gates[Tile][Rows];
    // the half warp's PerHalf * Tile sums end one a lane (reduce_scatter): lane hl gates sum p = hl / Spread, the
    // token pt of row pj
    constexpr int V = pow2_ceil(PerHalf * Tile), Spread = 16 / V;
    static_assert(V <= 16);
    const int p = hl / Spread, pj = p / Tile, pt = p % Tile;
    const bool gater = hl % Spread == 0 && p < PerHalf * Tile;
    const int prow_p = (half + 16 * pj) / F * H + f0 + (half + 16 * pj) % F;
    uint4 wq[PerHalf];
#pragma unroll
    for (int j = 0; j < PerHalf; ++j) {
        const int r = half + 16 * j, prow = r / F * H + f0 + r % F;
        wq[j] = __ldg(reinterpret_cast<const uint4*>(wcodes + (std::size_t) prow * R + hl * 16));
    }
    const float w_s = gater ? __bfloat162float(wscales[prow_p]) : 0.F;
    // the slot of value tid: lane tid / 16's float4 (tid % 16) / 4, element tid % 4
    const int slot = ((tid % 16) / 4 * 16 + tid / 16) * 4 + tid % 4;
    for (int t0 = blockIdx.y * Tile; t0 < m; t0 += gridDim.y * Tile) {
        const int n = min(Tile, m - t0);
        float v[Tile];
#pragma unroll
        for (int t = 0; t < Tile; ++t) v[t] = values[(std::size_t) (t < n ? t0 + t : t0) * R + tid];
        const bool gates_now = gater && pt < n;
        const float zv = gates_now ? __bfloat162float(z[(std::int64_t) (t0 + pt) * G::kTotal + prow_p]) : 0.F;
#pragma unroll
        for (int t = 0; t < Tile; ++t) {
            const float mx = warp_max(fabsf(v[t]));
            if (lane == 0) maxima[t][warp] = mx;
        }
        __syncthreads();
        float scale[Tile];
#pragma unroll
        for (int t = 0; t < Tile; ++t) {
            float maximum = maxima[t][0];
#pragma unroll
            for (int i = 1; i < 8; ++i) maximum = fmaxf(maximum, maxima[t][i]);
            scale[t] = maximum > 0 ? maximum / 448.F : 0.F;
            const float inverse = scale[t] > 0 ? 1.F / scale[t] : 0.F;
            const unsigned code = __nv_cvt_float_to_fp8(v[t] * inverse, __NV_SATFINITE, __NV_E4M3);
            xs[t][slot] = mul_rn(e4m3_scaled<0>(code), two120());
        }
        __syncthreads();
        float acc[PerHalf][Tile];
#pragma unroll
        for (int j = 0; j < PerHalf; ++j) {
            float w[16];
            decode16<false>(wq[j], w);
#pragma unroll
            for (int t = 0; t < Tile; ++t) {
                float a = 0;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float4 x = *reinterpret_cast<const float4*>(&xs[t][(q * 16 + hl) * 4]);
                    a = fma_rn(w[4 * q], x.x, a);
                    a = fma_rn(w[4 * q + 1], x.y, a);
                    a = fma_rn(w[4 * q + 2], x.z, a);
                    a = fma_rn(w[4 * q + 3], x.w, a);
                }
                acc[j][t] = a;
            }
        }
        {
            float a[V];
#pragma unroll
            for (int i = 0; i < V; ++i) a[i] = i < PerHalf * Tile ? acc[i / Tile][i % Tile] : 0.F;
            const float total = reduce_scatter<16, V>(a, hl);
            float sc = 0;
#pragma unroll
            for (int t = 0; t < Tile; ++t)
                if (pt == t) sc = scale[t];
            if (gates_now) {
                const float sum = fmaf(mul_rn(total, two120()), sc, 0.F);
                gates[pt][half + 16 * pj] = sigmoid(sum * w_s) * zv;
            }
        }
        __syncthreads();
        if (tid < Tile * F) {
            const int t = tid / F, f = tid % F;
            if (t < n) {
                float sum = 0;
#pragma unroll
                for (int s = 0; s < G::kStreams; ++s) sum += gates[t][s * F + f];
                mixed[(std::int64_t) (t0 + t) * H + f0 + f] = sum * .25F;
            }
        }
        __syncthreads();
    }
}

}  // namespace hcv
}  // namespace
}  // namespace basalt::kernels
