# Lapilli ideas tried on basalt-volta (2026-12-20), dropped

Three ideas from Lapilli (MIT, https://github.com/chris83-dev/lapilli-v100), measured on Qwen4-35B-A3B NVFP4, V100 16 GB,
`--kv int8 --max-running 3 --max-context 262144 --drafter mtp`, `--decode-timing` ms/window over about 3,000 windows a
session, two interleaved sessions per arm (logs and scripts: `volta/results/lapilli-ab-20261219/`). None is in the
shipped code; the patches are kept there (`t1.patch`, `t2.patch`).

| Idea | Exactness | Result | Verdict |
|---|---|---|---|
| Streaming cache hint (`ld.global.cs`) on decode weight loads: NVFP4 experts, dense_sk/skv/skg, hc up/down, i8p draft-head rows (`t1.patch`, switch `BASALT_VOLTA_LDCS`) | SASS identical apart from the load hints (expert kernels: same instructions, scheduling differs; i8p rows: same arithmetic, load placement differs); 20/20 greedy outputs identical | ms/window on 16.05-16.09 vs off 15.95-16.02 (about +0.5%, within noise) | dropped |
| GDN recurrence with the tree code compiled out for chains (rec_block TREES, chain-only rec_split / seg kernels; `t2.patch`, switch `BASALT_VOLTA_GDN_TREES`) | bitwise equal in the harness (T 1-8, 2-segment batches 1+1 to 8+8); 20/20 greedy identical | per call T 5-8 -7 to -11% (15.6 to 13.9 us at T 5), batch segments -1 to -3%, stack frame 24-192 B to 0; end to end 15.99 vs 16.06 and 16.07 vs 16.11 ms/window (-0.3 to -0.4%, within noise) | dropped (no end-to-end gain) |
| Whole-vocabulary MTP drafting (`--draft-vocab` of 247,296 ids; `exp_flag mtp_q4head=3` does not apply to this pack's int8 head) | n/a (drafts only) | acceptance about the same (0 to +4 points); ms/window 16.3 to 19.2; tok/s down 5-12% (code 164 to 149, q5 218 to 197) | dropped; a head index would pay only if a step cost under about 0.1 ms |

Measured window cost shape (single stream): ms/window about 10.7 + 2.8 (T - 1), i.e. 1 + 0.26 (T - 1) windows of one
(Lapilli's V100 kShapeV70: 1 + 0.16 (T - 1)). Hot-kernel code sizes (sm_70): vx::expert_kernel<true,8> 78 KiB,
<true,4> and <false,8> 49 KiB, rec_split_kernel<8,8> 82 KiB (55 KiB chain-only), seg_conv_kernel<8> 55 KiB,
volta_rec_split_kernel<4,8> 42 KiB, verify_attn<2,4,...> about 190 KiB; unrolling left unchanged (not measured).
