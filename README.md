# basalt-volta: Basalt on the Tesla V100 (sm_70)

> **Unofficial community fork.** This repository is not affiliated with, endorsed by or supported by the Basalt project
> or its author. Please do not file Volta or V100 issues upstream; open them in this repository instead.

basalt-volta is a fork of [Basalt](https://github.com/jesdga95/basalt) that runs Basalt's Qwen4-35B-A3B (`qwen4exp`) path on
NVIDIA Volta GPUs (Tesla V100, compute capability 7.0). Upstream Basalt only builds for Blackwell (sm_120/121); this fork adds
Volta variants of the kernels that path uses. Basalt's CONTRIBUTING rules out main paths for older cards, so these changes
are kept here and not proposed upstream.

Basalt is written by Jesús Gulfo ([jesdga95](https://github.com/jesdga95)) and released under the MIT license; see
[LICENSE](LICENSE). The fork keeps that license and copyright, and the upstream credits in
[THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).

Branch `volta`, based on upstream 72a7274. The upstream README follows below the line, unchanged; its requirements
(Blackwell, CUDA 13) do not apply to this fork's Volta build.

**This fork builds for sm_70 only.** The Volta changes replace the sm_80+ instructions in the shared kernels, so a Blackwell
(sm_120/121) build of this branch does not compile. On a Blackwell card, use upstream Basalt. CUDA 13 also dropped sm_70,
so build with CUDA 12.x (tested with 12.8). The fork's CI (`.github/workflows/volta-ci.yml`) runs upstream's lint scripts
and a compile-only sm_70 build of `qwen4exp` with CUDA 12.8; upstream's own workflows are disabled on this repo.

## Status

Tested on:

| Part | Detail |
|---|---|
| GPU | one Tesla V100-SXM2 16 GB on a PCIe 3.0 x16 adapter (80 SMs, f16 HMMA only: no bf16/int8/fp4 MMA, `cp.async` or `ldmatrix`) |
| CPU | i7-9700K, 6 cores available to the server, AVX2 only |
| RAM | 54 GB cap (container limit); DDR4-2666, 2 DIMMs per channel, ~35 GB/s measured read bandwidth |
| Toolchain | Debian 13, GCC 14, CMake 3.31, Ninja, CUDA 12.8 (cuBLAS 12 loaded at run time), driver 580 |

Not tested:

- V100 PCIe 16/32 GB and V100-SXM2 32 GB cards (expected to work; more VRAM changes expert placement, not the kernels).
- More than one GPU.
- Any model other than Qwen4-35B-A3B. Only the `qwen4exp` path is ported; other models will not build or run on sm_70.
- Other Volta parts (Titan V, Quadro GV100) and Windows.

## Build

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 -DBASALT_MODELS=qwen4exp
cmake --build build -j2      # -j2 keeps peak RAM under 54 GB; the MMQ objects alone take ~1.5 h
```

`CMAKE_CUDA_ARCHITECTURES=70` sets `BASALT_CUDA_CC=70` and `BASALT_VOLTA=1`, which turns off the FP4/FP8/TMA targets and
selects the Volta kernels described below. Binaries land in `bin/`.

## How to get the models

The packs are the same `.basalt` files upstream uses; nothing Volta-specific is baked into them.

- NVFP4 pack: download `Qwen4-35B-A3B-NVFP4.basalt` as described in upstream's
  [Qwen4-35B-A3B model page](docs/models/qwen4-35b-a3b.md).
- Packs from Unsloth's GGUFs (for example UD-Q6_K_XL): convert with `--compat-bf16`, taking the drafter and vision
  sections from the NVFP4 pack. The general procedure is in [the `.basalt` file](docs/model-file.md) and
  [the Qwen4 model file notes](docs/model-file/qwen4-35b-a3b.md):

  ```sh
  python3 tools/convert/convert.py --gguf <path-to-first-gguf-shard> --compat-bf16 \
      --sections-from models/Qwen4-35B-A3B-NVFP4.basalt --out models/Qwen4-35B-A3B-UD-Q6_K_XL.basalt
  ```

## Serve

```sh
BASALT_PLE_GGUF=<path>/engram-BF16.gguf \
bin/basalt serve models/Qwen4-35B-A3B-NVFP4.basalt --host 127.0.0.1 --port 8093 \
  --kv int8 --max-running 3 --max-context 262144 --drafter mtp --vision dynamic --ple-io direct
```

- `BASALT_PLE_GGUF` (optional, added by this fork) reads the n-gram (engram) table `per_layer_token_embd.weight` from a
  GGUF instead of the pack's IQ4_NL copy. The benchmarks below use a BF16 table so that Basalt and Strata read the same
  one. Leave it unset to use the pack's table.
- `--ple-io direct` reads the ~10.7 GiB table from the SSD instead of locking it in RAM, which keeps the server under the
  54 GB cap.
- `--kv int8` is the KV cache used for the results below. NVFP4 KV saves VRAM but costs +0.004-0.008 KLD upstream.
- The Q6 pack (`Qwen4-35B-A3B-UD-Q6_K_XL.basalt`) runs at `--max-running 2` on 16 GB.

## What changed for Volta

Volta has f16 tensor cores (HMMA.884 via `mma.sync.m8n8k4`/`wmma`) and `dp4a`, and nothing newer. Every sm_80+/sm_120
kernel on the qwen4exp path got a Volta variant:

- **Arch gate and cuBLAS:** `cmake/target_arch.cmake` accepts CC 70; the run-time loader takes cuBLAS 12, and FP8/FP4
  cublasLt calls go to f16 `cublasGemmEx`.
- **Decode:** NVFP4 expert GEMV with an e2m1 LUT and E4M3 scales applied in f16 (`moe_tile` `volta_gate_up`/`volta_down`);
  int8 dense rows on `dp4a`; FP8 hyper-connection rows dequantized to f16; Q6_K experts (`q6k_volta.cuh`); exact Q8_0
  multi-matrix GEMV (`dense_tc_pair`).
- **Prefill:** NVFP4 and Q6_K MMQ on `dp4a_volta` dots, then on HMMA; Q8_0 dense prefill GEMM on HMMA; the Q6 hyper-connection
  up-mix on f16 HMMA; NVFP4-KV prompt attention on HMMA. The s8 `mma` used by the other MMQ types is emulated in
  `volta_compat.cuh`.
- **Attention and GDN:** `cp.async` becomes plain loads, `ldmatrix`/`mma` becomes `wmma` or HMMA.884.
- **Expert placement:** warm burst after long prompts (`BASALT_VOLTA_WARM_BURST`), 1 KB CPU-pool prefetch, and an optional
  PCIe expert tier (`BASALT_VOLTA_PCIE=1`, off by default).

Numerics follow upstream Basalt. The one exception is f16 HMMA accumulation in the prefill hyper-connection,
attention, BF16 GDN/router and expert GEMM kernels. It is kept because GSM8K, the 230k needle and exact router top-k
all pass with it on.

Kernel switches, for A/B runs: `BASALT_Q8_DP4A=1`, `BASALT_VOLTA_PF_Q6_HMMA=0`, `BASALT_VOLTA_UPMIX_HMMA=0` fall back to
the earlier kernels.

## Benchmarks against Strata (same card, same model, 2x256k unless noted)

As a reference point, the tables compare against Strata, a llama.cpp-family engine, on the same machine with the same
model: UD-Q4_K_XL GGUF, MTP, BF16 engram, `--kv k8v4`.

| tok/s | Strata | Basalt NVFP4, 2x256k | Basalt NVFP4, 3x256k | Basalt UD-Q6_K_XL, 2x256k |
|---|---|---|---|---|
| Decode (real prompts) | 103-111 | 124-129 | 124-126 | 95-101 |
| 2 streams, total | 122-128 | 157-167 | 158-161 | 109-123 |
| 3 streams, total | - | - | 197 | - |
| Prefill, 17k prompt | 1,730 | 3,702-3,728 | 3,711 | 3,699-3,732 |
| Prefill, 230k prompt | 1,802 | ~4,000 | ~4,000 | 3,285 |
| Decode at 230k, first turn | 84 | 120-137 | 109 | 73-81 |
| Decode at 230k, repeat turn | 84 | 117-155 | - | 100-112 |
| Vision prompt (q9) | 10.4 s | 6.9 s | - | ~11 s |
| GSM8K, first 100 | 97 | 99-100 | 100 | 98-100 |

Quality, 2026-12-19 (results in `volta/results/quality-*`):

| Bench | Strata | Basalt NVFP4, 3x256k | Basalt UD-Q6_K_XL, 2x256k | Basalt UD-Q4_K_XL (control) |
|---|---|---|---|---|
| MMLU-Pro, 500 questions | 87.2% | 87.2% (agree on 468; 16 right only on each side) | 86.2% (within noise) | not run |
| RULER 32k / 128k / 230k | 95.8 / 100 / 100% | 95.8 / 100 / 100% | not run | not run |
| Next-token probe accuracy, 2,048 positions | 14.7% | 12.5% | 13.5% | 14.9% |
| Next-token probe, target in top-20 | 63.3% | 60.0% | 61.6% | 61.7% |

The UD-Q4_K_XL control is a Basalt pack converted with `--compat-bf16` from the exact GGUF Strata serves. It matches
Strata on the next-token probe (14.9% vs 14.7%), so the port's numerics match and the NVFP4 probe gap (12.5%) comes from
the quant, not the port. The probe puts raw text inside a chat turn, which makes it sensitive to uncertain positions (151
of the NVFP4 disagreements differ only by a leading space); it is a coarse check, not a KLD measurement. For the quants
themselves, published KLD against BF16 is about 0.07 for NVFP4 (upstream Basalt's
[Qwen4 precision notes](docs/precision/qwen4-35b-a3b.md)) and 0.035-0.038 for UD-Q4_K_XL and 0.025 for UD-Q6_K_XL
(Unsloth's Qwen4 model page).

## Recommended configuration

- NVFP4 pack, `--max-running 3 --max-context 262144 --kv int8 --drafter mtp` (the Serve command above). It matches Strata
  on MMLU-Pro and RULER (table above).
- The static expert profile that ships in `data/profiles/` (the default). Saved profiles (`--expert-profile-save`) are
  not recommended: on Q6 the first request after a start hit worse, and on NVFP4 there was no gain.

## Load test through a proxy

NVFP4 pack, recommended configuration, requests sent through an OpenAI-compatible proxy in front of the server:

| Load | Result |
|---|---|
| 1 / 2 / 3 / 4 / 6 concurrent 1,200-token answers | 121 / 175 / 198 / 177 / 192 tok/s total, 0 errors |
| 3 prompts of ~85-93k tokens at once | prefilled at ~3,600 tok/s combined |
| One 192k-token prompt | prefilled in 50 s, then decoded at 116 tok/s |
| Mixed burst (long prompts plus short requests) | short requests answered in 0.2-1.1 s |
| Peak RAM | 25 GB |

## Tried and dropped

| Idea | Result |
|---|---|
| Fused persistent hyper-connection read | 63.5 µs vs 31 µs per read; Q6 decode fell to 92-93 |
| `mid_chain` | sm_90-only, about 1% |
| DFlash 2 drafter | 18% slower than MTP on Q6 |
| NVFP4 KV cache | small KLD cost; int8 kept |
| `k8v4` KV | slower, no batch kernel |
| PCIe expert tier on by default | 2-6% slower warm; 230k gain unproven; next-layer prefetch negative |
| Huge pages for the CPU pool | no measurable gain |
| Faster RAM | the CPU pool is 8-10% of a decode window, so at most 1-3% end to end |
| Streaming cache hint (`ld.global.cs`) on decode weight loads (from Lapilli) | +0.5% ms/window (16.05-16.09 vs 15.95-16.02), within noise |
| Chain-only GDN recurrence kernels (from Lapilli) | -7 to -11% per call at T 5-8, but -0.3 to -0.4% end to end, within noise |
| Whole-vocabulary MTP drafting (from Lapilli) | acceptance about the same; 5-12% fewer tok/s (code 164 to 149, q5 218 to 197) |
| K-quant kernels for a UD-Q4_K_XL pack | stopped once the NVFP4 pack was chosen |

Details of the Lapilli A/B runs: [docs/volta-lapilli-ab.md](docs/volta-lapilli-ab.md); patches and logs in
`volta/results/lapilli-ab-20261219/`.

## Related projects

Other independent V100 projects: [Lapilli](https://github.com/chris83-dev/lapilli-v100) and
[llama.cpp-v100](https://github.com/1115714829/llama.cpp-v100).

## Repo layout added by the fork

- `docs/volta-research.md`, `docs/volta-smoke.md`, `docs/volta-decode-plan.txt`, `docs/volta-compat-results.txt`: research
  notes, the first smoke test, the decode port plan and early parity results. `docs/volta-lapilli-ab.md`: the Lapilli A/B.
- `tests/volta/`: compat parity test and kernel harnesses.
- `volta/tools/`: smoke, accuracy (`acc8091.py`, `acc8093.py`), profiling and memory-guard scripts. They were written for
  the test machine; paths to external benchmark scripts and data are environment variables or placeholders.
- `volta/results/`: benchmark and quality logs, with host-specific paths replaced by placeholders.

---

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-lockup-dark.png"><img src="assets/basalt-lockup-light.png" alt="Basalt" width="480"></picture></p>

Basalt is a local inference engine for large language models: **Qwen3.8-Flash-Next**, **DeepSeek-V4.1-Flash**, **Qwen3.8-27B**, **Qwen4-35B-A3B**, **Qwen3.6-35B-A3B**, **Hy4-flash**, **Inkling 2 Mini**, **ERNIE-5.5-Flash**, **Gemma 4**, **GLM-5.3-Flash**, **Mistral 5 Nano** and **Muse Glimmer 1.5**. It runs
on an NVIDIA Blackwell GPU (sm_120) on Linux and Windows x64, and on the integrated Blackwell of the DGX Spark and the RTX Spark
(Arm64, sm_121), with what does not fit in VRAM
(the experts of a mixture-of-experts model) in system RAM, and optionally on more GPUs. The server speaks the OpenAI and Anthropic APIs. Website: [basaltllm.com](https://basaltllm.com).

<p align="center"><img src="docs/img/frontend.webp" alt="The Basalt web UI while a reply streams" width="720"></p>

**Help wanted:** spare Blackwell compute for testing? See [Contributing](CONTRIBUTING.md#other-ways-to-help).

Questions, help or just hanging out: join the [Discord](https://discord.gg/HMakYWw9G6).

<p align="center">
  <a href="https://github.com/sponsors/jesdga95"><img src="assets/donate/github.svg" height="44" alt="Sponsor on GitHub"></a>
  <a href="https://ko-fi.com/jesdga"><img src="assets/donate/kofi.svg" height="44" alt="Support on Ko-fi"></a>
  <a href="https://paypal.me/jesdga"><img src="assets/donate/paypal.svg" height="44" alt="Donate on PayPal"></a>
</p>

Installing a release for the first time? Follow the [step-by-step installation guide](docs/install.md).

## Requirements

- Linux x86-64 with AVX2, or Windows 10 1903+ x64, with an NVIDIA Blackwell GPU (compute capability 12.0) ([platforms](docs/platforms.md)).
- Or a DGX Spark or another GB10 machine: Linux Arm64 with its integrated Blackwell GPU (12.1) ([Arm64](docs/arm64.md)).
- Or an RTX Spark laptop: Windows on Arm with the N1X's integrated Blackwell GPU (12.1) and CUDA 13.4+ ([Arm64](docs/arm64.md#windows-on-arm)).
- An NVIDIA driver of the R580 branch or newer, and the CUDA 13 toolkit (or its cuBLAS package): Basalt loads cuBLAS at run time.
- To build: CMake 3.30+ with Ninja and GCC 13+ on Linux, or Visual Studio 2022+ with its C++ workload on Windows.
- Enough system RAM for the experts that do not fit in VRAM.
- The prebuilt Linux archives need glibc 2.38 and a libstdc++ with `GLIBCXX_3.4.32` (GCC 13's), so they do not run on Ubuntu 22.04 (glibc 2.35). Build from source or use the container image there ([platforms](docs/platforms.md#release-archives)).
- For the v0.9.0 Windows archives, install the
  [Visual C++ v14 Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)
  matching the archive (x64 or Arm64). Without it, even `basalt.exe doctor` can exit silently with `0xC0000135`.
  Current source builds link the MSVC runtime statically by default.

## Quick start

Either unpack a prebuilt archive (Linux and Windows, x64 and Arm64) from a
[release](https://github.com/jesdga95/basalt/releases) and make the server's Python environment in its folder with
[uv](https://docs.astral.sh/uv/getting-started/installation/):

Use a **v0.8.0 or newer** prebuilt archive for the commands below. Replace `X.Y.Z` and the platform with the
folder name you unpacked. Run `uv sync` in the folder containing `pyproject.toml`, `uv.lock` and `serve/`.
If uv cannot find `pyproject.toml`, check whether you are inside `bin/` or one level above the extracted folder.

The v0.7.3 archive ships `requirements.txt`. Follow the [v0.7.3 instructions](https://github.com/jesdga95/basalt/blob/v0.7.3/README.md#quick-start)
for that release or extract the newer archive into a fresh folder. Copying individual files from main mixes versions.

```sh
cd basalt-vX.Y.Z-linux-x64
uv sync                                 # .venv with the packages uv.lock pins, and a Python 3.12-3.14 if the machine has none
```

Or build from source, which also makes `.venv` (and fetches uv when it is not installed):

```sh
git clone https://github.com/jesdga95/basalt
cd basalt
cmake --workflow --preset release       # every model: bin/basalt, bin/basalt-bench, bin/basalt-vision, and .venv
```

Optional, to build only some models:

```sh
cmake --preset release -DBASALT_MODELS=qwen4exp
cmake --build --preset release
```

The preset builds with Ninja on Linux and with Visual Studio on Windows, so no Developer prompt is needed. A build of
some models only, the tests, or a generator of your own: [building](docs/building.md).

Then check the machine. `basalt doctor` names each missing piece (driver, GPU, cuBLAS, Python packages) in one line with
its fix, and warns when FFmpeg is missing for video; `basalt serve` runs the same checks before it starts. The Windows archive needs the CUDA 13 cuBLAS DLLs at
run time: download a CUDA 13 `libcublas` zip from NVIDIA's redist folder
(`https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-x86_64/`, or `windows-arm64/` on Arm64)
and copy `bin\x64\cublas64_13.dll` and `bin\x64\cublasLt64_13.dll` (`bin\arm64\` on Arm64) beside `basalt.exe` (or put
that folder on `PATH`), or install the CUDA 13 toolkit; `doctor` names the cuBLAS DLL it could not load:

```sh
bin/basalt doctor
```

On Windows, run `.\bin\basalt.exe doctor` from PowerShell.

This example uses one Blackwell card. From the Basalt folder, download the [Qwen4 NVFP4 pack](docs/models/qwen4-35b-a3b.md):

```sh
uv tool run --from huggingface-hub hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models
```

`uv tool run` runs the Hugging Face CLI in a separate Python environment. If CMake fetched `uv` during a source build,
replace `uv` in the command with the executable path printed after `made by` in the configure output. Quote the path if it
contains spaces. In PowerShell, use `& "<path-to-uv.exe>" tool run ...`.

Put the settings in `basalt_config.json`:

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen4-35B-A3B-NVFP4.basalt", "alias": "qwen4", "gpu": 0, "kv": "int8", "max-context": 8192 }],
  "server": { "port": 8080 }
}
```

```sh
bin/basalt serve --config basalt_config.json
```

On Windows, start it with `.\bin\basalt.exe serve --config basalt_config.json`. The console logs `loaded` when the weights are ready. A client can check the `loaded` field at `http://127.0.0.1:8080/health`.

Send the first message with the OpenAI-compatible API:

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
```

In PowerShell:

```powershell
$body = '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
(Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/chat/completions' -Method Post -ContentType 'application/json' -Body $body).choices[0].message.content
```

See [configuration](docs/configuration/index.md) and [example configurations](docs/configuration/examples.md) for other context sizes and multi-GPU setups.
The server's own API reference is at `/openapi.json`, rendered as Swagger UI at `/docs` and ReDoc at `/redoc` ([api](docs/api.md)).

## Models

| Model | Context | Drafter | Images | Pack | Precision |
|---|---|---|---|---|---|
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K, longer with YaRN | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | [precision](docs/precision/qwen38-flash-next.md) |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) ([STQ](docs/models/deepseek41.md#community-stq-packs)) | [precision](docs/precision/deepseek41.md) |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) | [precision](docs/precision/qwen38-27b.md) |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | DFlash 2, MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) ([STQ](docs/models/qwen4-35b-a3b.md#community-stq-packs)) | [precision](docs/precision/qwen4-35b-a3b.md) |
| [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md) | 262K | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) | [precision](docs/precision/qwen36-35b-a3b.md) |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | DFly2 | yes | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) ([hybrids](docs/models/hy4-flash.md#community-hybrid-packs)) | [precision](docs/precision/hy4-flash.md) |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) | [precision](docs/precision/inkling2.md) |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | DSpark | no | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) | [precision](docs/precision/ernie55.md) |
| [Gemma 4](docs/models/gemma4.md) | 262K | assistant drafter | 26B A4B and 31B | [Hugging Face](https://huggingface.co/jesdga/Gemma-4-Basalt) | [precision](docs/precision/gemma4.md) |
| [Mistral 5 Nano](docs/models/mistral5.md) | 1M | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) | [precision](docs/precision/mistral5.md) |
| [Muse Glimmer 1.5](docs/models/museglimmer.md) | 1M | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt) ([STQ](docs/models/museglimmer.md#stq-packs)) | [precision](docs/precision/museglimmer.md) |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | the pack's own | next-n, off by default | no | [convert from Unsloth's GGUFs](docs/models/glm-5-3-flash.md#pack) | [precision](docs/models/glm-5-3-flash.md#against-the-bf16-reference) |

Every model reads documents (PDF, text), and its drafter is on by default unless the table says otherwise.

STQ-Trellis packs use Hadamard-rotated trellis coding with mixed-bitrate allocation (1.50 to 4.00 bpw) for smaller VRAM/RAM footprints (measured weights, sizes, and BF16 KLD comparisons in [precision](docs/precision/index.md)): per-expert (`v8`) for [DeepSeek-V4.1-Flash](docs/precision/deepseek41.md#1214-stq-packs) (`1214` 1.75 to 3.25 bpw and `1017`; single GPU, two-GPU `--gpu-mode split`, and multi-GPU `--gpu-mode peer`) and [Qwen4-35B-A3B](docs/precision/qwen4-35b-a3b.md#stq-packs) (`v3` 2.00 to 4.00 bpw for 6 to 24 GB single GPUs), and dense per-projection (`PAIR1`) for [Muse Glimmer 1.5](docs/precision/museglimmer.md#stq-packs) (2.00 to 3.50 bpw MLP / 2.50 to 4.00 bpw attention for 12 to 24 GB single GPUs and multi-GPU `--gpu-mode split`), with further models to follow.

All models compared, with each one's context limit, flags and cards: [models](docs/models/index.md).

## Video

Qwen4-35B-A3B, Qwen3.8-Flash-Next, Qwen3.8-27B and Muse Glimmer 1.5 read video; DeepSeek, Hy4-flash, Inkling 2 Mini, ERNIE-5.5-Flash, Gemma 4, GLM-5.3-Flash and Mistral 5 Nano do not. A video is named like an image in a chat message, and needs
`--vision` and FFmpeg on the machine. Flash-Next decodes frames on the GPU with NVDEC; the 27B decodes them on the CPU.
How a request names a video, and the limits: [video](docs/running.md#video).

## Documentation

- **About:** [what Basalt is and who makes it](docs/about.md).
- **Run:** [running](docs/running.md), [metrics for sizing](docs/metrics.md), [configuration](docs/configuration/index.md), [models and the router](docs/configuration/models.md),
  [sampling](docs/configuration/sampling.md), [image sources](docs/configuration/image-sources.md),
  [documents](docs/configuration/documents.md),
  [diagnostics](docs/configuration/diagnostics.md), [platforms](docs/platforms.md).
- **Models:** [models](docs/models/index.md), [Flash-Next](docs/models/qwen38-flash-next.md), [DeepSeek](docs/models/deepseek41.md),
  [Qwen3.8-27B](docs/models/qwen38-27b.md), [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md), [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md), [Hy4-flash](docs/models/hy4-flash.md), [Inkling 2 Mini](docs/models/inkling2.md),
  [ERNIE-5.5-Flash](docs/models/ernie55.md), [Gemma 4](docs/models/gemma4.md), [Mistral 5 Nano](docs/models/mistral5.md), [Muse Glimmer 1.5](docs/models/museglimmer.md),
  [the `.basalt` file](docs/model-file.md), [file format changes](docs/basalt-file-changelog.md).
- **Quality:** [precision](docs/precision/index.md), [method](docs/precision/quality-suite.md).
- **Build and develop:** [building](docs/building.md), [adding a model](docs/architecture/adding-a-model.md), [community runs](docs/community.md),
  [changelog](docs/changelog/index.md), [contributing](CONTRIBUTING.md).
- **Coding agents:** In a Basalt checkout, ask your agent to read [AGENTS.md](AGENTS.md) and follow [CONTRIBUTING.md](CONTRIBUTING.md) before changing or benchmarking Basalt.

## Credits

- **Code:** [Strata](https://github.com/Niko1221/Strata) (MIT), where Basalt started; [Infernix](https://github.com/Wallawalla47/Infernix)
  (Ian Ranson and contributors, Apache-2.0), whose kernels are adapted; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
  (MIT); and [NInfer](https://github.com/Neroued/ninfer) (Neroued and contributors, Apache-2.0), whose FP8, int8 and expert
  kernels are adapted. Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Models:** [Qwen](https://huggingface.co/Qwen), [DeepSeek](https://huggingface.co/deepseek-ai), [Tencent](https://huggingface.co/tencent) (Hy4-flash), Thinking Machines Lab (Inkling 2 Mini), [Baidu](https://huggingface.co/baidu) (ERNIE-5.5-Flash), [Google](https://huggingface.co/google) (Gemma 4), [Mistral AI](https://huggingface.co/mistralai) (Mistral 5 Nano) and [Meta](https://huggingface.co/meta-models) (Muse Glimmer 1.5), under the licences on their cards;
  [Unsloth](https://huggingface.co/unsloth)'s GGUFs; [NVIDIA](https://huggingface.co/nvidia)'s NVFP4 checkpoints;
  [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)'s NVFP4 27B (Apache-2.0); [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)'s DFlash 2 drafter.

Thank you to everyone who has [contributed](https://github.com/jesdga95/basalt/graphs/contributors) or
[sponsored](https://github.com/sponsors/jesdga95) the project.

## License

MIT, see [LICENSE](LICENSE).
