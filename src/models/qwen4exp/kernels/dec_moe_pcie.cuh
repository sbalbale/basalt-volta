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
__global__ void __launch_bounds__(kDmThreads) dm_pcie_plan_kernel(const int32_t* __restrict__ ids,
                                                                   const DmPlan* __restrict__ plan, int n, int k,
                                                                   int n_expert, const unsigned long long* __restrict__ src,
                                                                   const DmPcieParams* par, unsigned long long stage,
                                                                   long long blob, DmPcie* __restrict__ out) {
    __shared__ int32_t s_ids[kDmCap], s_sel[kDmCap], s_cnt[kDmCap], s_b[kDmCap], s_off[kDmCap];
    __shared__ int32_t s_list[kDmPcieMaxBlobs];
    __shared__ int s_test, s_cap, s_nb;
    const int tid = threadIdx.x;
    if (tid == 0) {
        const volatile DmPcieParams* p = par;
        s_test = p->test;
        s_cap = min(p->cap, kDmPcieMaxBlobs);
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
        int ent = 0;
        for (int b = 0; b < nb; ++b) {
            const int i = s_list[b];
            out->src[b] = src[s_ids[i]];
            out->ptr[b] = stage + (unsigned long long) b * (unsigned long long) blob;
            out->start[b] = ent;
            s_off[i] = ent;
            ent += s_cnt[i];
        }
        out->start[nb] = ent;
        out->counts[0] = nb;
        out->counts[1] = ent;
        out->counts[2] = nb;
        out->counts[3] = 0;
    }
    __syncthreads();
    if (sel && s_b[first] < s_cap) {
        const int pos = s_off[first] + rank;
        out->dst[pos] = tid;
        out->tok[pos] = tid / k;
    }
}

// The planned blobs from their host aliases into the staging slots: 16-byte loads over the link, blob-major, kFetchU
// loads in flight a thread (a few blocks keep the link busy, so the copies can run beside CUDA0's own kernels).
constexpr int kFetchU = 8;
__global__ void __launch_bounds__(256) dm_pcie_fetch_kernel(const DmPcie* __restrict__ pc, uint4* __restrict__ stage,
                                                            long long per) {
    __shared__ unsigned long long s_src[kDmPcieMaxBlobs];
    const int nb = __ldcg(pc->counts + 2);
    if (nb <= 0) return;
    for (int b = threadIdx.x; b < nb; b += blockDim.x) s_src[b] = __ldcg(pc->src + b);
    __syncthreads();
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
            if (i < total) stage[i] = v[u];
        }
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
                       DmPcie* out, void* stream) {
    dm_pcie_plan_kernel<<<1, kDmThreads, 0, (cudaStream_t) stream>>>(ids, plan, n_tok * k, k, n_expert, src_tab, par,
                                                                     (unsigned long long) staging, blob, out);
    check("dec_moe_pcie_plan");
}

void dec_moe_pcie_fetch(const DmPcie* pc, uint8_t* staging, long long blob, int blocks, void* stream) {
    dm_pcie_fetch_kernel<<<blocks < 1 ? 1 : blocks, 256, 0, (cudaStream_t) stream>>>(pc, (uint4*) staging, blob / 16);
    check("dec_moe_pcie_fetch");
}

void dec_moe_pcie_compare(const DmPcie* pc, const float* rows, const float* test_rows, int n_embd,
                          unsigned long long* ctr, void* stream) {
    dm_pcie_compare_kernel<<<64, 256, 0, (cudaStream_t) stream>>>(pc, rows, test_rows, n_embd, ctr);
    check("dec_moe_pcie_compare");
}

}  // namespace basalt::kernels
