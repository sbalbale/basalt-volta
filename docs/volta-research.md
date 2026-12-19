# basalt-volta: Volta speedup research (2026-12-18)
Quality rule (2026-12-18): the reference is upstream Basalt numerics, not f16. dp4a with q8_1 activations matches upstream and is the chosen int8 path. Rejected as lossy vs upstream: f16 accumulation (HFMA2 GEMV, f16-acc MMA), __expf, expert skipping/deferral/budgets, dynamic top-k, low-precision expert swaps, relaxed draft acceptance.
Box facts: PCIe Gen3 x16 confirmed (~11 GB/s pinned); GPU 300 W limit, no throttle at idle, persistence on.

## Merged priority (feeds Stage 2/3 port order)
1. Expert path: Strata-style split of misses (CPU AVX2 pool + PCIe share) + adaptive tier + frequency profile relearned on V100; cross-layer gate-preview prefetch (bit-exact). Biggest lever: Strata prod hit rate 86-94%.
2. Expert GEMV/GEMM: offline repack to HMMA.884 operand layout, Marlin e2m1/E4M3 bit-trick dequant, f32 accumulate; TurboMind sm70 kernels as base (Apache-2.0); M=8/16 tiles for verify windows.
3. Dense int8: dp4a + q8_1 activations (upstream math); port Strata kIlRows_70-style rows table + nwarps tuning.
4. CUDA graphs per window size + fusions (router+topk, norm+mul, gate/up+SwiGLU); Strata already graphs 1/2/3/4/6-token windows.
5. Drafting: DFlash 2 vs MTP, sweep draft length by tok/s (expect short: 4-8), expert-aware (prefetch during draft, read CPU experts once per verify batch).
6. Attention: Strata prompt_attn_v70 (m884, 1063->1251 prefill) / TurboMind sm70 attention; exact expf; int8 KV.
7. Gated delta-net: f32 state; Strata GDN_REC_WARP=2 (+6-9% recurrence) to evaluate.
8. Prefill GEMM: m884 128x256x16 tiles, f32-acc; Strata i8h_volta.cuh fragment layout as reference.
9. Micro: 128-bit loads, ld.global.cs for streamed weights, smem carveout, FFMA epilogues.
10. Host: keep cooling checked under load (nvidia-smi -q -d PERFORMANCE); clocks/power from the hypervisor host only, small gain.

## Sources by agent
# Agent 1: tensor cores / kernels
- LMDeploy TurboMind (Apache-2.0): Volta m8n8k4 GEMM f32-acc for u4 and MXFP4 (e2m1), tiles from 8x128x64, grouped/MoE; sm70 attention prefill+decode (head dims 64-576). src/turbomind/kernels/gemm/arch/{mma_sm70.h,smem_copy_sm70.h,operand_sm70_s884.h}, attention/kernel/*_sm70_*.cu. NVFP4 delta: E4M3 per-16 scale vs UE8M0 per-32.
1. Offline pre-permute weights into HMMA.884 operand layout, LDG.128 straight to regs (no smem). Target % of ~750 GiB/s measured HBM ceiling.
2. e2m1->f16 bit trick (Marlin kFE2M1f): (q&0x80008000)|((q&0x70007000)>>3), *2^14 folded into scale. e2m1*E4M3 exact in f16. Bit-exact.
3. E4M3->f16 bit trick (mask 0x7F007F00 >>1, *2^8). Bit-exact.
4. int8 dense: CHOSEN = dp4a with q8_1 activations (matches upstream Basalt bit-for-bit math). Alt int8->f16 + f32 FFMA not used. HFMA2 f16-acc = LOSSY (reject).
5. m8n8k4 tiles M=8/16 for spec-verify batches: weights read once.
6. Prefill: TurboMind 128x256x16 tiles, XOR-swizzled LDS.128; f32-acc (f16-acc only ~5% faster, lossy).
7. Attention: adapt TurboMind sm70 kernels; exact expf (not __expf).
8. Gated delta-net: no Volta TC impl; llama.cpp GATED_DELTA_NET CUDA op is plain CUDA; force f32 state/accum.
9. Micro: half ops 6-cycle latency vs f32 4; prefer FFMA chains in epilogues; L1/shared up to 96 KiB.
10. GEMV nwarps=2 on sm_70 (+3% llama.cpp, bit-identical).
- bf16->f16 activation range risk: keep residual/HC stream f32.
# Agent 2: memory / PCIe / offload (summary)
1. CPU compute of missed experts (Fiddler, 8-10x vs load-on-demand); needs hand AVX2 int4 GEMV, 8 threads, f32 accum; overlap with GPU-resident experts. Lossless (fp order). Reject kTransformers Expert Deferral (lossy).
2. Cache policy: static hot set from profiled frequency + LRU/LFU region; favour shallow layers (Fate 99% hit). Bit-exact. Profile on own traffic.
3. Cross-layer gate preview prefetch (layer N+1 router on layer N hidden; Fate 97% accuracy, HOBBIT). Bit-exact if real routing decides. Reject low-precision swaps / Pre-gated.
4. Expert-aware spec decode: adaptive draft length (Cascade +7-14%), prefetch during draft (SP-MoE), CPU expert reads once per verify batch (small GEMM). Reject MoE-Spec expert budget.
5. Transfer: pinned ~11 GB/s H2D on Gen3 x16; zero-copy coalesced 128B ~12.2 GB/s; dedicated copy stream. VERIFY link: nvidia-smi -q -d PCI under load, lspci LnkSta 8GT/s x16, bandwidthTest.
6. HBM GEMV: 128-bit loads, ld.global.nc / .cs evict-first for streamed weights, carveout attr; ~880 GB/s achievable. No L2 persistence on sm_70.
Back-of-envelope: 1 expert ~1.76 MB, ~190 misses/token -> PCIe ceiling ~36 tok/s; CPU-side ~9 ms.
# Agent 3: Strata sm_70 catalog (MIT, reusable with notice)
- Build: CUDA 12.8, arch 70, STRATA_EXPERIMENTAL_SM60=ON, STRATA_GEOMETRY=q4_lite (auto STRATA_Q4_OPT: fused 256x8 router native_router.cu, QFUSE=1, SMALL_UNR=3).
- Auto sm_70 table engine/src/core/nv_defaults.cpp ~L149 (21 bit-exact switches): +24% decode on V100 (docs/NVIDIA_V100.md).
- EXP_MODE=8 native_expert_grouped (iq_kernels.cu): codebook+q8_1 acts in smem, fused SwiGLU+requant; 4.50->3.73 ms/window.
- kIlRows_70 rows table for native_mmvq_il (native_mmvq.cu L3881): +10-15% decode bit-identical; tool mmvq_il_parity --emit-table.
- gr_up_fast_kernel (fused_gr.cu/gr.cu) hyper-connection up.
- prompt_attn_v70_kernel (qsa_prompt_attn.cu L1536): mma.m8n8k4 prompt attention; prefill 1063->1251 @28K.
- STRATA_ATTN_PRE75 lean decode attention (qsa_decode_attn.cu), bit-exact.
- i8h_volta.cuh: int8 expert prompt GEMM on m884, exact (int8->f16 exact, f32 accum); documents m884 fragment layout. COPY THIS.
- Opt-in untested on prod: PF_WMMA (+10% prompt, not bit-exact), PF_WMMA2, GDN_REC_WARP=2 (+6-9% recurrence), GR_V70, Q8_V70, FUSE_DECODE.
- Experts: profile bin prefill of cache; expert-cache auto 4,029 slots 7.84 GiB; full arena pinned RAM ~20 GiB; misses split CPU pool (5 AVX2 workers) + PCIe share (--pcie-frac 0.35); adaptive tier with overlap. Prod hit rate 86-94%.
- KV k8v4 8,160 B/token; kv-resident 32768 (92-99.5% VRAM hits).
- MTP: --mtp-q4 all, hnorm stream, spec 4, spec-min-p 0.35, batch-mtp. CUDA graphs for 1/2/3/4/6-token windows.
- Decode window profile (Flash-Next): routed experts 3.73 ms, GEMVs ~5.5 ms, other ~11.5 ms of 21.2; GEMVs at 1/3-1/2 HBM BW; waitCPU swings 25-30%.
# Agent 4: system/engine level
1. Spec decoding: DFlash 4.86x on Qwen3-8B dense (tau 6.5); MoE offload makes verify touch union of experts -> expect best draft short (MTP 1-3, DFlash 4-8). Sweep by tok/s. Relaxed acceptance = lossy.
2. Fusion + CUDA graphs: llama.cpp fusions +37-43% on Qwen3-30B-A3B (4090/5090). Graphs supported sm_70/12.x. Keep graph static via device-side expert IDs. BE/LFP.
3. CPU expert overlap (AVX2, pin 1 thread/core, keep 1 core for launch thread). LFP. Avoid expert deferral.
4. Megakernel: no Volta implementations; last.
5. Clocks: memory clock fixed 877 MHz so small gain; check thermal throttle (nvidia-smi -q -d PERFORMANCE); persistence mode + power limit from the hypervisor host, not the container.
