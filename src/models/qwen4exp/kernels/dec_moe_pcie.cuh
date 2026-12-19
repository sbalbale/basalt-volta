// src/models/qwen4exp/kernels/dec_moe_pcie.cuh - basalt-volta: the decode MoE tail's PCIe tier.  Upstream's
// device-planned tail sends every missed expert to the CPU pool (its PCIe share lives only in the host-planned
// windows).  Here the route's kinds mark the bus's share as kind 1 (dm_pcie_pick); after CUDA0's VRAM groups one
// block plans those entries' groups over the staging slots, the blobs come over the link by SM loads from their
// mapped pinned host copies, and the VRAM tier's own grouped kernels compute them, so a staged expert's rows are the
// bits a resident one gives (the test mode compares them).  A section of dec_moe.cu.
#pragma once

#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {
namespace {

constexpr int kDmPcieMaxBlobs = 64;   // dm_pcie_pick's cap

// One block of kDmThreads: the selected entries (kind 1; test: kind 0 with an alias, the first cap experts) grouped
// by expert in routing order, exactly as dm_group groups the VRAM tier's (one group per distinct expert, entries in
// routing order), each group over its staging slot.
// The body: every block of the fused plan-and-copy launch plans (the same lists); block 0 (`w`) writes them, and each
// keeps the copies' sources and slots (l_src, l_dst, *l_nf) in shared memory.
__device__ void dm_pcie_plan_body(const int32_t* __restrict__ ids, const DmPlan* __restrict__ plan, int n, int k,
                                  int n_expert, const unsigned long long* __restrict__ src, const DmPcieParams* par,
                                  unsigned long long stage, long long blob, DmPcie* __restrict__ out,
                                  const DmPcieFetch* __restrict__ pf, int layer, unsigned long long* ctr, bool w,
                                  unsigned long long* l_src, unsigned long long* l_dst, int* l_nf) {
    __shared__ int32_t s_ids[kDmCap], s_sel[kDmCap], s_cnt[kDmCap], s_b[kDmCap], s_off[kDmCap];
    __shared__ int32_t s_list[kDmPcieMaxBlobs];
    __shared__ int s_test, s_cap, s_nb;
    const int tid = threadIdx.x;
    if (tid == 0) {
        const DmPcieParams* p = par;
        s_test = p->test;
        s_cap = min(p->cap + (p->test ? 0 : min(p->pf, kDmPfMax)), kDmPcieMaxBlobs);
        s_nb = 0;
    }
    const int32_t e = tid < n ? __ldcg(ids + tid) : -1;
    if (tid < kDmCap) { s_ids[tid] = e; s_cnt[tid] = 0; }
    __syncthreads();
    bool sel = false;
    if (tid < n && e >= 0 && e < n_expert) {
        const int kd = __ldcg(plan->kind + tid);
        sel = s_test ? (kd == 0 && src[e] != 0ull) : kd == 1;
    }
    if (tid < kDmCap) s_sel[tid] = sel;
    __syncthreads();
    int first = tid, rank = 0;
    if (sel)
        for (int j = 0; j < tid; ++j)
            if (s_sel[j] && s_ids[j] == e) {
                if (rank == 0) first = j;
                ++rank;
            }
    if (sel) atomicAdd(&s_cnt[first], 1);
    __syncthreads();
    if (sel && first == tid) {   // the expert's blob: distinct experts in routing order
        int b = 0;
        for (int j = 0; j < tid; ++j) b += s_cnt[j] > 0;
        s_b[tid] = b;
        if (b < s_cap) s_list[b] = tid;
        atomicAdd(&s_nb, 1);
    }
    __syncthreads();
    if (tid == 0) {
        const int nb = min(s_nb, s_cap);
        const int npf = !s_test && pf != nullptr && pf->layer == layer ? min(pf->n, kDmPfMax) : 0;
        int ent = 0, nf = 0;
        bool used = false;
        for (int b = 0; b < nb; ++b) {
            const int i = s_list[b];
            const int32_t ei = s_ids[i];
            int j = 0;
            while (j < npf && pf->ids[j] != ei) ++j;
            if (j < npf) {   // copied ahead: its own slot, no copy now
                used = true;
                if (w) out->ptr[b] = pf->ptr[j];
            } else {         // the demand slots: copies in group order
                const unsigned long long p = stage + (unsigned long long) nf * (unsigned long long) blob;
                const unsigned long long sp = src[ei];
                if (w) {
                    out->ptr[b] = p;
                    out->fdst[nf] = p;
                    out->src[nf] = sp;
                }
                l_dst[nf] = p;
                l_src[nf] = sp;
                ++nf;
            }
            if (w) out->start[b] = ent;
            s_off[i] = ent;
            ent += s_cnt[i];
        }
        *l_nf = nf;
        // a prefetched expert in use: its copies (another stream) must have landed before the groups read the slot
        if (used)
            while (atomicAdd((int*) &pf->landed, 0) == 0) __nanosleep(1000);
        if (w) {
            out->start[nb] = ent;
            out->counts[0] = nb;
            out->counts[1] = ent;
            out->counts[2] = nf;
            out->counts[3] = 0;
            if (ctr != nullptr && !s_test) atomicAdd(ctr + 6, (unsigned long long) nf);
        }
    }
    __syncthreads();
    if (w && sel && s_b[first] < s_cap) {
        const int pos = s_off[first] + rank;
        out->dst[pos] = tid;
        out->tok[pos] = tid / k;
    }
}
__global__ void __launch_bounds__(kDmThreads) dm_pcie_plan_kernel(const int32_t* __restrict__ ids,
                                                                   const DmPlan* __restrict__ plan, int n, int k,
                                                                   int n_expert, const unsigned long long* __restrict__ src,
                                                                   const DmPcieParams* par, unsigned long long stage,
                                                                   long long blob, DmPcie* __restrict__ out,
                                                                   const DmPcieFetch* __restrict__ pf, int layer,
                                                                   unsigned long long* ctr) {
    __shared__ unsigned long long l_src[kDmPcieMaxBlobs], l_dst[kDmPcieMaxBlobs];
    __shared__ int l_nf;
    dm_pcie_plan_body(ids, plan, n, k, n_expert, src, par, stage, blob, out, pf, layer, ctr, true, l_src, l_dst, &l_nf);
}

// The planned blobs from their host aliases into the staging slots: 16-byte loads over the link, blob-major, kFetchU
// loads in flight a thread (a few blocks keep the link busy, so the copies can run beside CUDA0's own kernels).
constexpr int kFetchU = 8;
__device__ void dm_pcie_copy_sh(int nb, const unsigned long long* s_src, const unsigned long long* s_dst, long long per);
__device__ void dm_pcie_copy(int nb, const unsigned long long* src, const unsigned long long* dst, long long per) {
    __shared__ unsigned long long s_src[kDmPcieMaxBlobs], s_dst[kDmPcieMaxBlobs];
    if (nb <= 0) return;
    nb = min(nb, kDmPcieMaxBlobs);
    for (int b = threadIdx.x; b < nb; b += blockDim.x) { s_src[b] = __ldcg(src + b); s_dst[b] = __ldcg(dst + b); }
    __syncthreads();
    dm_pcie_copy_sh(nb, s_src, s_dst, per);
}
// the copies from shared lists (every thread of the block calls it)
__device__ void dm_pcie_copy_sh(int nb, const unsigned long long* s_src, const unsigned long long* s_dst, long long per) {
    if (nb <= 0) return;
    const long long total = (long long) nb * per, stride = (long long) gridDim.x * blockDim.x;
    for (long long i0 = (long long) blockIdx.x * blockDim.x + threadIdx.x; i0 < total; i0 += kFetchU * stride) {
        uint4 v[kFetchU];
#pragma unroll
        for (int u = 0; u < kFetchU; ++u) {
            const long long i = i0 + u * stride;
            if (i < total) {
                const long long b = i / per;
                v[u] = __ldcv((const uint4*) s_src[b] + (i - b * per));
            }
        }
#pragma unroll
        for (int u = 0; u < kFetchU; ++u) {
            const long long i = i0 + u * stride;
            if (i < total) {
                const long long b = i / per;
                ((uint4*) s_dst[b])[i - b * per] = v[u];
            }
        }
    }
}
__global__ void __launch_bounds__(256) dm_pcie_fetch_kernel(const DmPcie* __restrict__ pc, long long per) {
    dm_pcie_copy(__ldcg(pc->counts + 2), pc->src, pc->fdst, per);
}
// plan and copies in one launch (the side stream's chain one kernel shorter): every block plans, block 0 writes
__global__ void __launch_bounds__(kDmThreads) dm_pcie_planfetch_kernel(const int32_t* __restrict__ ids,
                                                                        const DmPlan* __restrict__ plan, int n, int k,
                                                                        int n_expert,
                                                                        const unsigned long long* __restrict__ src,
                                                                        const DmPcieParams* par, unsigned long long stage,
                                                                        long long blob, DmPcie* __restrict__ out,
                                                                        const DmPcieFetch* __restrict__ pf, int layer,
                                                                        unsigned long long* ctr) {
    __shared__ unsigned long long l_src[kDmPcieMaxBlobs], l_dst[kDmPcieMaxBlobs];
    __shared__ int l_nf;
    dm_pcie_plan_body(ids, plan, n, k, n_expert, src, par, stage, blob, out, pf, layer, ctr, blockIdx.x == 0, l_src,
                      l_dst, &l_nf);
    __syncthreads();
    dm_pcie_copy_sh(min(l_nf, kDmPcieMaxBlobs), l_src, l_dst, blob / 16);
}
__global__ void __launch_bounds__(256) dm_pcie_prefetch_kernel(DmPcieFetch* pf, long long per) {
    dm_pcie_copy(min(__ldcg(&pf->n), kDmPfMax), pf->src, pf->ptr, per);
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(&pf->done, 1) == (int) gridDim.x - 1) {   // the last block: landed
        pf->done = 0;
        __threadfence();
        atomicExch(&pf->landed, 1);
    }
}

// The next layer's likely misses (dec_moe_pcie_predict): one block of 512 threads, thread e holding expert e.
__device__ __forceinline__ float dm_block_max(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = red[0];
    for (int w = 1; w < (int) (blockDim.x >> 5); ++w) r = fmaxf(r, red[w]);
    return r;
}
__device__ __forceinline__ float dm_block_sum(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = 0.0f;
    for (int w = 0; w < (int) (blockDim.x >> 5); ++w) r += red[w];
    return r;
}
__global__ void __launch_bounds__(512) dm_pcie_predict_kernel(const float* __restrict__ logits, int n_tok, int n_expert,
                                                              int k, const int32_t* __restrict__ res,
                                                              const unsigned long long* __restrict__ src,
                                                              const DmPcieParams* par, int layer,
                                                              unsigned long long stage, long long blob,
                                                              DmPcieFetch* __restrict__ out, unsigned long long* ctr) {
    __shared__ float s_l[512], s_sc[512], s_red[16];
    __shared__ int s_n;
    const int e = threadIdx.x;
    const bool on = e < n_expert;
    float score = 0.0f;
    for (int t = 0; t < n_tok; ++t) {
        const float v = on ? logits[(size_t) t * n_expert + e] : -INFINITY;
        __syncthreads();
        s_l[e] = v;
        __syncthreads();
        int gt = 0;   // the experts ahead of e in this token's order (stops at k)
        if (on)
            for (int j = 0; j < n_expert && gt < k; ++j) gt += s_l[j] > v || (s_l[j] == v && j < e);
        const float m = dm_block_max(v, s_red);
        const float p = on ? __expf(v - m) : 0.0f;
        const float z = dm_block_sum(p, s_red);
        if (on && gt < k) score += p / z;
    }
    const DmPcieParams* q = par;
    const int cap = min(q->pf, kDmPfMax);
    const bool cand = on && score > 0.0f && score >= q->pf_min && res[e] < 0 && src[e] != 0ull;
    s_sc[e] = cand ? score : -1.0f;
    if (e == 0) s_n = 0;
    __syncthreads();
    if (cand) {
        int rank = 0;
        for (int j = 0; j < n_expert && rank < cap; ++j) rank += s_sc[j] > score || (s_sc[j] == score && j < e);
        if (rank < cap) {
            out->ids[rank] = e;
            out->ptr[rank] = stage + (unsigned long long) rank * (unsigned long long) blob;
            out->src[rank] = src[e];
            atomicAdd(&s_n, 1);
        }
    }
    __syncthreads();
    if (e == 0) {
        out->n = s_n;
        out->layer = layer;
        out->landed = 0;
        if (ctr != nullptr) atomicAdd(ctr + 3, (unsigned long long) s_n);
    }
}

// test: each staged entry's row against the VRAM tier's, bitwise
__global__ void dm_pcie_compare_kernel(const DmPcie* __restrict__ pc, const float* __restrict__ rows,
                                       const float* __restrict__ test_rows, int n_embd, unsigned long long* ctr) {
    __shared__ int s_bad;
    const int ne = __ldcg(pc->counts + 1);
    for (int en = blockIdx.x; en < ne; en += gridDim.x) {
        const int r = __ldcg(pc->dst + en);
        const uint32_t* a = (const uint32_t*) (rows + (size_t) r * n_embd);
        const uint32_t* b = (const uint32_t*) (test_rows + (size_t) r * n_embd);
        int bad = 0;
        for (int c = threadIdx.x; c < n_embd; c += blockDim.x) bad += a[c] != b[c];
        if (threadIdx.x == 0) s_bad = 0;
        __syncthreads();
        if (bad) atomicAdd(&s_bad, bad);
        __syncthreads();
        if (threadIdx.x == 0) {
            atomicAdd(ctr + 0, 1ull);
            if (s_bad) { atomicAdd(ctr + 1, 1ull); atomicAdd(ctr + 2, (unsigned long long) s_bad); }
        }
        __syncthreads();
    }
}

}  // namespace

void dec_moe_pcie_plan(const int32_t* ids, const DmPlan* plan, int n_tok, int k, int n_expert,
                       const unsigned long long* src_tab, const DmPcieParams* par, uint8_t* staging, long long blob,
                       DmPcie* out, const DmPcieFetch* pf, int layer, unsigned long long* ctr, void* stream) {
    dm_pcie_plan_kernel<<<1, kDmThreads, 0, (cudaStream_t) stream>>>(ids, plan, n_tok * k, k, n_expert, src_tab, par,
                                                                     (unsigned long long) staging, blob, out, pf, layer,
                                                                     ctr);
    check("dec_moe_pcie_plan");
}

void dec_moe_pcie_planfetch(const int32_t* ids, const DmPlan* plan, int n_tok, int k, int n_expert,
                            const unsigned long long* src_tab, const DmPcieParams* par, uint8_t* staging, long long blob,
                            DmPcie* out, const DmPcieFetch* pf, int layer, unsigned long long* ctr, int blocks,
                            void* stream) {
    dm_pcie_planfetch_kernel<<<blocks < 1 ? 1 : blocks, kDmThreads, 0, (cudaStream_t) stream>>>(
        ids, plan, n_tok * k, k, n_expert, src_tab, par, (unsigned long long) staging, blob, out, pf, layer, ctr);
    check("dec_moe_pcie_planfetch");
}

void dec_moe_pcie_fetch(const DmPcie* pc, uint8_t* staging, long long blob, int blocks, void* stream) {
    (void) staging;   // the plan holds each copy's slot
    dm_pcie_fetch_kernel<<<blocks < 1 ? 1 : blocks, 256, 0, (cudaStream_t) stream>>>(pc, blob / 16);
    check("dec_moe_pcie_fetch");
}

void dec_moe_pcie_predict(const float* logits, int n_tok, int n_expert, int k, const int32_t* res,
                          const unsigned long long* src_tab, const DmPcieParams* par, int layer, uint8_t* stage,
                          long long blob, DmPcieFetch* out, unsigned long long* ctr, void* stream) {
    dm_pcie_predict_kernel<<<1, 512, 0, (cudaStream_t) stream>>>(logits, n_tok, n_expert, k, res, src_tab, par, layer,
                                                                 (unsigned long long) stage, blob, out, ctr);
    check("dec_moe_pcie_predict");
}

void dec_moe_pcie_prefetch(const DmPcieFetch* pf, long long blob, int blocks, void* stream) {
    dm_pcie_prefetch_kernel<<<blocks < 1 ? 1 : blocks, 256, 0, (cudaStream_t) stream>>>((DmPcieFetch*) pf, blob / 16);
    check("dec_moe_pcie_prefetch");
}

void dec_moe_pcie_compare(const DmPcie* pc, const float* rows, const float* test_rows, int n_embd,
                          unsigned long long* ctr, void* stream) {
    dm_pcie_compare_kernel<<<64, 256, 0, (cudaStream_t) stream>>>(pc, rows, test_rows, n_embd, ctr);
    check("dec_moe_pcie_compare");
}

}  // namespace basalt::kernels
