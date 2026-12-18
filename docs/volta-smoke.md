# basalt-volta: first smoke test on the Tesla V100 (sm_70)

Goal: get Qwen4-35B-A3B (NVFP4 pack) past startup and through a few greedy tokens on one V100-SXM2-16GB, on the most
conservative paths. Host: ai-volta (10.1.1.107). The build is CUDA 12.8 in `build/` (`-DCMAKE_CUDA_ARCHITECTURES=70`,
so `BASALT_CUDA_CC=70` and `BASALT_VOLTA=1`), with binaries in `bin/`. Stop anything else on the GPU first
(`nvidia-smi` must show 0 MiB used), because the plan sizes the expert cache from the free VRAM at start.

Memory: the 16 GiB of VRAM holds the dense weights, the KV and part of the experts. The experts that do not fit stay in
the CPU tier, the resident RAM arena (about 17-18 GiB of the 34 GB pack). The container is capped at 54 GB of RAM, so
keep `--ple-io direct`. It is the default: the ~10.7 GiB n-gram table is read from the SSD, not locked in RAM.

## 0. The card as the build sees it

```sh
cd /opt/basalt-volta
bin/basalt-device            # compute capability 7.0, SMs, VRAM (reads the device properties only)
bin/basalt doctor --json     # driver CUDA 13.0 >= the build's 12; GPU 7.0 == build 7.0; cuBLAS 12.8 loads
```

## 1. One-shot engine, no server (the first real run)

```sh
cd /opt/basalt-volta
CUDA_VISIBLE_DEVICES=0 CUDA_LAUNCH_BLOCKING=1 \
bin/basalt --model models/Qwen4-35B-A3B-NVFP4.basalt \
  --tokens 9707,11,1879,0 --max-new 8 --greedy \
  --spec 0 --max-context 8192 --kv fp16 --ple-io direct \
  --diag-tier-frozen --stats 2>&1 | tee /tmp/volta-smoke-1.log
```

| Flag / variable | What it does here |
| --- | --- |
| `CUDA_VISIBLE_DEVICES=0` | Uses only the V100, with no peer or split planning. |
| `CUDA_LAUNCH_BLOCKING=1` | Makes every launch synchronous. The error then names the first kernel that fails: an unported `__trap`, a refused shared-memory opt-in or an illegal address. It is slow, so drop it once startup passes. |
| `--model` | The pack. Its experts are NVFP4. Decode experts take the non-TMA `expert_tile.cuh` cp.async kernels (`moe_tile.cu` `volta_gate_up` / `volta_down`). Prompt experts take MMQ: the FP4 block-scaled prompt path is off under `BASALT_VOLTA` (`prefill/layout.cpp` `fp4_pack`). |
| `--tokens 9707,11,1879,0` | Any valid ids work (these are Qwen-family "Hello, world!"). This run only proves the pipeline; text checks come with the server (step 3). |
| `--max-new 8 --greedy` | Eight argmax tokens, so the output is deterministic and runs can be compared. |
| `--spec 0` | Turns drafting off. Every window is one row, so no DFlash 2 / MTP drafter windows run and no batch-window kernels such as `dec_gdn_rec_seg`. |
| `--max-context 8192` | Keeps the KV and state small (this is the default size). |
| `--kv fp16` | The default, unrounded KV path. Run `--kv int8` (recommended on Blackwell) second, once fp16 works. |
| `--ple-io direct` | Leaves the n-gram table on the SSD (the default), so 10.7 GiB is not locked under the 54 GB cap. |
| `--diag-tier-frozen` | Turns off bus fetches and promotions. The experts on the card never change after load, so the adaptive tier's copies are out of the first run. |
| `--stats` | Prints per-token wall time, host phases and the CPU pool's share. |

If startup passes but graph capture fails, isolate it with the run below. Its output is NOT correct: the CPU pool is
skipped, so experts outside VRAM are not computed. `--no-capture` needs `--no-pool`.

```sh
CUDA_VISIBLE_DEVICES=0 CUDA_LAUNCH_BLOCKING=1 bin/basalt --model models/Qwen4-35B-A3B-NVFP4.basalt \
  --tokens 9707,11,1879,0 --max-new 4 --spec 0 --max-context 8192 --kv fp16 --no-pool --no-capture
```

For a kernel that faults, run `compute-sanitizer --tool memcheck bin/basalt ...` with the same flags and `--max-new 1`.

## 2. Second run: int8 KV

Repeat step 1 with `--kv int8`. It takes 11.8 KB per token, and it is the format to compare against Strata.

## 3. The server, one slot

```sh
cd /opt/basalt-volta
CUDA_VISIBLE_DEVICES=0 bin/basalt serve models/Qwen4-35B-A3B-NVFP4.basalt --port 8090 \
  --spec 0 --max-context 8192 --kv int8 --max-running 1 --ple-io direct
curl -s localhost:8090/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hello in five words."}],"max_tokens":32,"temperature":0}'
```

`basalt serve` runs the `basalt doctor` checks first and stops if one fails. They cover the driver, the GPU's compute
capability against the build's 7.0, and cuBLAS 12, which loads from `/usr/local/cuda-12.8/lib64` through the binary's
RUNPATH. The server runs on `.venv`. Port 8090 keeps clear of 8080. `--max-running 1` is the default (one slot), and
there is no `--vision`.

## Known Volta risks to watch for in the log

- Some kernels ask for 99 KiB of dynamic shared memory, but sm_70's opt-in limit is 96 KiB (98,304 B). Their
  `cudaFuncSetAttribute(..., 99 * 1024)` call fails, and `dense_tc.cu` aborts with "shared-memory opt-in failed". The
  `dense_tc_*supported` predicates have no compute-capability check, so the decode projections pick `dense_tc` unless
  those predicates return false under `BASALT_VOLTA`. They must take the dp4a `dense_sk` / `native_mmvq` path. The same
  applies to `qsa_qproj_half_supported` (`qsa_mid.cu` traps below sm_90).
- cuBLAS BF16 `cublasGemmEx` / cuBLASLt with FP32 compute (`prefill/gemm.cu`: the PLE products and the f16/bf16 prompt
  products). sm_70 has no BF16 tensor cores, so cuBLAS has to use its SIMT kernels. The start-up warm-ups only log a
  failure, but a product aborts on one.
- FP8 hyper-connection reads (`hc_fp8`, the pack's only HC form), and any kernel that still `__trap()`s below
  `__CUDA_ARCH__` 900.
