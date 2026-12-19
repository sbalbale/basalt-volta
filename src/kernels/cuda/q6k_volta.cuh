// src/kernels/cuda/q6k_volta.cuh - basalt-volta: Q6_K routed experts (2048 x 512, SwiGLU) for native_expert_grouped
// on sm_70, a section of iq_kernels.cu after iq_kernels_quant.cuh.
//
// An item is a tile of one group's weight rows (gate/up: 8 channels = 8 gate + 8 up rows of 1680 bytes; down: 64 rows
// of 420 bytes; 26,880 bytes either way) copied to shared memory with 16-byte loads, together with the group's first
// entries' q8_1 rows. Each lane then takes four 32-weight units of one row (four of vec_dot_q6_K_q8_1's calls that
// share their scales and q8_1 blocks; their words read as aligned 4-byte shared-memory words) for up to kTT entries
// of the group at once, so a weight word is decoded once per pass.
//
// Numerics: every call's value is native_expert_grouped's (Split<14>::apply): the same exact dp4a integer dot of the
// 6-bit codes - 32 (bytewise (b + 96) ^ 128, which __vsubss4 equals on 6-bit codes) with the q8_1 codes, x = float(dot
// sc) (formed without the quarter-rate I2F: dp4a accumulates from the bits of 1.5 * 2^23, one exact subtraction, an
// exact product by the float scale), sumf = d8_0 x_0 + d8_1 x_1 (the second product fused, as nvcc contracts it
// there) and the call's value d * sumf. Only the order a row's calls are summed in differs (lane-partial sums, then a
// shuffle tree). The SwiGLU and its q8_1 rows are iq_kernels_quant.cuh's swiglu_q8_1_entries_kernel, unchanged.
#pragma once

#ifdef BASALT_VOLTA
namespace basalt::kernels {
namespace {
namespace q6v {
constexpr int kTT = 8;              // entries a pass (a group has at most one per window token)
constexpr int kTile = 26880;        // weight bytes an item
constexpr int kU4 = kTile / 16;     // its 16-byte words
constexpr int kU4PerThread = (kU4 + 255) / 256;

// 16 bytes at a 2-byte-aligned offset of `s` (a 4-byte-aligned base): five aligned words, shifted
__device__ __forceinline__ void ld16(const uint8_t* s, int off, int (&w)[4]) {
    const uint32_t* p = (const uint32_t*) (s + (off & ~3));
    const uint32_t sh = (uint32_t) (off & 3) * 8u;
    const uint32_t x0 = p[0], x1 = p[1], x2 = p[2], x3 = p[3], x4 = p[4];
    w[0] = (int) __funnelshift_r(x0, x1, sh);
    w[1] = (int) __funnelshift_r(x1, x2, sh);
    w[2] = (int) __funnelshift_r(x2, x3, sh);
    w[3] = (int) __funnelshift_r(x3, x4, sh);
}
// the bytewise x - 32 of 6-bit codes: (b + 96) ^ 128 = b - 32 (mod 256), no carry leaves a byte
__device__ __forceinline__ int sub32(int x) { return (int) (((uint32_t) x + 0x60606060u) ^ 0x80808080u); }

// One unit: Q6_K block kbx of a row (the block at byte blk_off of `base`), calls iqs = 4 grp .. 4 grp + 3
struct Unit {
    int vi0[4], vi1[4];   // the signed codes of each call's two 4-value words
    float sf0, sf1;       // the two scales (exact as floats)
    float d;
};
__device__ __forceinline__ Unit unit_load(const uint8_t* base, int blk_off, int grp) {
    Unit U;
    int ql[4], qh[4];
    ld16(base, blk_off + 16 * grp, ql);
    ld16(base, blk_off + 128 + 32 * (grp >> 2) + 16 * (grp & 1), qh);
    const int vsh = 2 * ((grp >> 1) & 1);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int vh = qh[c] >> vsh;
        U.vi0[c] = sub32((ql[c] & 0x0F0F0F0F) | ((vh << 4) & 0x30303030));
        U.vi1[c] = sub32(((ql[c] >> 4) & 0x0F0F0F0F) | (((vh >> 4) << 4) & 0x30303030));
    }
    const int so = 8 * (grp >> 2) + (grp & 3);
    const uint32_t sw = *(const uint32_t*) (base + ((blk_off + 192 + so) & ~3));
    const uint32_t sw4 = *(const uint32_t*) (base + ((blk_off + 196 + so) & ~3));
    const int sb = ((blk_off + 192 + so) & 3) * 8;
    U.sf0 = (float) (int) (int8_t) (sw >> sb);
    U.sf1 = (float) (int) (int8_t) (sw4 >> sb);
    const uint32_t dw = *(const uint32_t*) (base + ((blk_off + 208) & ~3));
    U.d = __half2float(__ushort_as_half((uint16_t) (dw >> (((blk_off + 208) & 2) * 8))));
    return U;
}
// The unit's four calls against one entry's q8_1 words u0 (vec_dot's i = 0 block) and u1 (i = 1), scales d80 / d81,
// each call's value added to acc
__device__ __forceinline__ float unit_dot(const Unit& U, const int4 u0, const int4 u1, float d80, float d81, float acc) {
    const int a0[4] = {u0.x, u0.y, u0.z, u0.w}, a1[4] = {u1.x, u1.y, u1.z, u1.w};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float x0 = __fmul_rn(__int_as_float(ggml_cuda_dp4a(U.vi0[c], a0[c], 0x4B400000)) - 12582912.0f, U.sf0);
        const float x1 = __fmul_rn(__int_as_float(ggml_cuda_dp4a(U.vi1[c], a1[c], 0x4B400000)) - 12582912.0f, U.sf1);
        const float sumf = __fmaf_rn(d81, x1, __fmul_rn(d80, x0));
        acc = __fadd_rn(acc, __fmul_rn(U.d, sumf));
    }
    return acc;
}

// DOWN = false: gate/up, an item is 8 channels (gate rows then up rows), 16 lanes a row, 64 q8_1 blocks an entry
// (the token's row, ent_idx = ent_tok); true: down, an item is 64 rows, 4 lanes a row, 16 q8_1 blocks an entry (the
// SwiGLU rows, entry-indexed; ent_idx = ent_dst). Group g is computed by block row g % gridDim.y, as the grouped
// kernels stride.
template<bool DOWN>
__global__ void __launch_bounds__(256, 2) expert_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                        const int32_t* __restrict__ grp_start,
                                                        const int32_t* __restrict__ n_groups,
                                                        const int32_t* __restrict__ ent_idx,
                                                        const block_q8_1* __restrict__ act, NativeExpertLayout L,
                                                        float* __restrict__ out0, float* __restrict__ out1) {
    constexpr int ROWS = DOWN ? 64 : 16, ROWB = DOWN ? 420 : 1680, NBLK = ROWB / 210, LPR = 256 / ROWS;
    constexpr int XB = DOWN ? 16 : 64;           // q8_1 blocks of an entry's activation row
    constexpr int AW = XB * 9;                   // its words (9 a block: ds, then 8 of codes)
    constexpr int PF = DOWN ? 2 : 1;             // entries whose words load with the weights (registers allow)
    constexpr int APT = (PF * AW + 255) / 256;
    static_assert(ROWS * ROWB == kTile, "tile");
    __shared__ alignas(16) uint4 sw[kU4];
    __shared__ alignas(16) int sq[kTT * XB * 8];
    __shared__ float sd[kTT * XB];
    const int ng = *n_groups;
    const int tid = threadIdx.x, r = tid / LPR, l = tid % LPR;
    const size_t offA = DOWN ? L.down_off + (size_t) blockIdx.x * kTile : (size_t) blockIdx.x * (kTile / 2);
    const size_t offB = DOWN ? offA + kTile / 2 : L.up_off + offA;
    const uint8_t* sb = (const uint8_t*) sw;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        const int npf = min(PF, e1 - e0);
        uint4 v[kU4PerThread];
        int av[APT];
        {
            const uint4* A = (const uint4*) (blob + offA);
            const uint4* B = (const uint4*) (blob + offB);
#pragma unroll
            for (int j = 0; j < kU4PerThread; ++j) {
                const int i = tid + 256 * j;
                if (i < kU4) v[j] = i < kU4 / 2 ? __ldg(A + i) : __ldg(B + i - kU4 / 2);
            }
#pragma unroll
            for (int j = 0; j < APT; ++j) {
                const int i = tid + 256 * j;
                if (i < npf * AW) {
                    const int t = i / AW;
                    const int row = DOWN ? e0 + t : __ldg(ent_idx + e0 + t);
                    av[j] = __ldg((const int*) (act + (size_t) row * XB) + i - t * AW);
                }
            }
        }
        __syncthreads();   // the previous group's reads of sw, sq and sd are done
#pragma unroll
        for (int j = 0; j < kU4PerThread; ++j) {
            const int i = tid + 256 * j;
            if (i < kU4) sw[i] = v[j];
        }
        for (int e = e0; e < e1; e += kTT) {
            const int n = min(kTT, e1 - e);
            if (e != e0) __syncthreads();   // the previous pass's reads of sq / sd are done
            if (e == e0) {
#pragma unroll
                for (int j = 0; j < APT; ++j) {
                    const int i = tid + 256 * j;
                    if (i < npf * AW) {
                        const int t = i / AW, w = i - t * AW, b = w / 9, k = w - b * 9;
                        if (k == 0) sd[t * XB + b] = __low2float(*(const half2*) &av[j]);
                        else sq[(t * XB + b) * 8 + k - 1] = av[j];
                    }
                }
            }
            for (int i = (e == e0 ? npf : 0) * AW + tid; i < n * AW; i += 256) {
                const int t = i / AW, w = i - t * AW, b = w / 9, k = w - b * 9;
                const int row = DOWN ? e + t : ent_idx[e + t];
                const int val = __ldg((const int*) (act + (size_t) row * XB) + w);
                if (k == 0) sd[t * XB + b] = __low2float(*(const half2*) &val);
                else sq[(t * XB + b) * 8 + k - 1] = val;
            }
            __syncthreads();
            float acc[kTT];
#pragma unroll
            for (int t = 0; t < kTT; ++t) acc[t] = 0.0f;
#pragma unroll
            for (int jj = 0; jj < NBLK * 8 / LPR; ++jj) {
                const int u = l + LPR * jj, kbx = u >> 3, grp = u & 7;
                const Unit U = unit_load(sb, r * ROWB + kbx * 210, grp);
                const int q8b = kbx * 8 + 4 * (grp >> 2) + ((grp >> 1) & 1), wo = 4 * (grp & 1);
#pragma unroll
                for (int t = 0; t < kTT; ++t) {
                    if (t < n) {
                        const int4 u0 = *(const int4*) &sq[(t * XB + q8b) * 8 + wo];
                        const int4 u1 = *(const int4*) &sq[(t * XB + q8b + 2) * 8 + wo];
                        acc[t] = unit_dot(U, u0, u1, sd[t * XB + q8b], sd[t * XB + q8b + 2], acc[t]);
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < kTT; ++t) {
                float s = acc[t];
#pragma unroll
                for (int o = LPR / 2; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
                if (t < n && l == 0) {
                    if constexpr (DOWN) out0[(size_t) ent_idx[e + t] * L.n_embd + blockIdx.x * ROWS + r] = s;
                    else {
                        const int ch = blockIdx.x * (ROWS / 2) + (r & (ROWS / 2 - 1));
                        (r < ROWS / 2 ? out0 : out1)[(size_t) (e + t) * L.n_ff + ch] = s;
                    }
                }
            }
        }
    }
}

// Whether these kernels take L: Q6_K gate, up and down at 2048 x 512 with the plain SwiGLU (blobs 16-byte aligned,
// as native_expert_stride and the staging keep them).
inline bool usable(const NativeExpertLayout& L) {
    return L.gu_type == 14 && L.up_type == 14 && L.d_type == 14 && L.n_embd == 2048 && L.n_ff == 512 &&
           L.gu_row == 1680 && L.d_row == 420 && L.swiglu_limit == 0.0f && L.gate_softcap == 0.0f &&
           L.up_softcap == 0.0f && !L.gelu && L.relu2_cap == 0.0f;
}
inline void gate_up(cudaStream_t s, int gy, const unsigned long long* grp_ptr, const int32_t* grp_start,
                    const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X, const NativeExpertLayout& L,
                    float* gate, float* up) {
    expert_kernel<false><<<dim3(512 / 8, (unsigned) gy), 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L,
                                                                      gate, up);
}
inline void down(cudaStream_t s, int gy, const unsigned long long* grp_ptr, const int32_t* grp_start,
                 const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq, const NativeExpertLayout& L,
                 float* out) {
    expert_kernel<true><<<dim3(2048 / 64, (unsigned) gy), 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L,
                                                                       out, nullptr);
}
}  // namespace q6v
}  // namespace
}  // namespace basalt::kernels
#endif  // BASALT_VOLTA
