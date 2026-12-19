# basalt-volta: Basalt on the Tesla V100 (sm_70)

This is a private fork of [Basalt](https://github.com/jesdga95/basalt) that runs Qwen4-35B-A3B on a single Tesla V100-SXM2
16 GB (compute capability 7.0). Upstream Basalt only builds for Blackwell (sm_120/121). The goal is to replace
Strata as the homelab's production engine, which means beating it on speed with no quality loss.
It is not meant for upstream: Basalt's CONTRIBUTING rules out older-card main paths.

Branch `volta`, based on upstream 72a7274. The upstream README follows below the line.

## Host

| Part | Detail |
|---|---|
| GPU | V100-SXM2 16 GB on a PCIe 3.0 x16 adapter (80 SMs, f16 HMMA only: no bf16/int8/fp4 MMA, `cp.async` or `ldmatrix`) |
| CPU | i7-9700K, 6 cores given to the container, AVX2 only |
| RAM | 54 GB container cap; DDR4-2666, 2 DIMMs per channel, ~35 GB/s measured read bandwidth |
| Toolchain | Debian 13, GCC 14, CMake 3.31, Ninja, CUDA 12.8 (cuBLAS 12 loaded at run time), driver 580 |

## Build

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 -DBASALT_MODELS=qwen4exp
cmake --build build -j2      # -j2: the container's 54 GB cap; the mmq objects alone take ~1.5 h
```

`CMAKE_CUDA_ARCHITECTURES=70` sets `BASALT_CUDA_CC=70` and `BASALT_VOLTA=1`, which turns off the FP4/FP8/TMA targets and
selects the Volta kernels described below. Binaries land in `bin/`.

## Serve

```sh
BASALT_PLE_GGUF=/opt/llama-qwen4/models/engram-BF16.gguf \
bin/basalt serve models/Qwen4-35B-A3B-NVFP4.basalt --host 127.0.0.1 --port 8093 \
  --kv int8 --max-running 3 --max-context 262144 --drafter mtp --vision dynamic --ple-io direct
```

- `BASALT_PLE_GGUF` swaps the pack's IQ4_NL n-gram (engram) table for the BF16 one that Strata uses, so both engines read
  the same table.
- `--ple-io direct` reads the ~10.7 GiB table from the SSD instead of locking it in RAM, which keeps the server under the
  54 GB cap.
- `--kv int8` is the chosen KV cache. NVFP4 KV saves VRAM but costs +0.004-0.008 KLD upstream, so it is not used.
- Q6 (`Qwen4-35B-A3B-UD-Q6_K_XL.basalt`, built with `tools/convert/convert.py --compat-bf16`) runs at `--max-running 2`.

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

Numerics follow upstream Basalt. The one approved exception is f16 HMMA accumulation in the prefill hyper-connection,
attention, BF16 GDN/router and expert GEMM kernels. It is allowed because GSM8K, the 230k needle and exact router top-k
all pass with it on.

Kernel switches, for A/B runs: `BASALT_Q8_DP4A=1`, `BASALT_VOLTA_PF_Q6_HMMA=0`, `BASALT_VOLTA_UPMIX_HMMA=0` fall back to
the earlier kernels.

## Results against Strata (same box, same model, 2x256k unless noted)

Strata is production: UD-Q4_K_XL GGUF, MTP, BF16 engram, `--kv k8v4`.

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

Quality, 2026-12-19 (`/opt/quality-bench`, results in `volta/results/quality-*`):

| Bench | Strata | Basalt NVFP4, 3x256k | Basalt UD-Q6_K_XL |
|---|---|---|---|
| MMLU-Pro, 500 questions | 87.2% | 87.2% (agree on 468; 16 right only on each side) | pending |
| RULER 32k / 128k / 230k | 95.8 / 100 / 100% | pending | pending |
| Next-token probe accuracy, 2,048 positions | 14.7% | 12.5% | pending |
| Next-token probe, target in top-20 | 63.3% | 60.0% | pending |

The next-token probe puts raw text inside a chat turn, which makes it sensitive to uncertain positions (151 of the
disagreements differ only by a leading space). A Basalt pack built from Strata's exact UD-Q4_K_XL GGUF is the control:
it separates the NVFP4 quant from the port.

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

## Repo layout added by the fork

- `docs/volta-research.md`, `docs/volta-smoke.md`, `docs/volta-decode-plan.txt`, `docs/volta-compat-results.txt`: research
  notes, the first smoke test, the decode port plan and early parity results.
- `volta/tools/`: smoke, accuracy (`acc8091.py`, `acc8093.py`), profiling and memory-guard scripts.
- `volta/results/`: benchmark and quality logs.

---

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-lockup-dark.png"><img src="assets/basalt-lockup-light.png" alt="Basalt" width="480"></picture></p>

Basalt is a local inference engine for large language models: **Qwen3.8-Flash-Next**, **DeepSeek-V4.1-Flash**, **Qwen3.8-27B**, **Qwen4-35B-A3B**, **Qwen3.6-35B-A3B**, **Hy4-flash**, **Inkling 2 Mini**, **ERNIE-5.5-Flash**, **Gemma 4**, **GLM-5.3-Flash** and **Mistral 5 Nano**. It runs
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

## Requirements

- Linux x86-64 with AVX2, or Windows 10 1903+ x64, with an NVIDIA Blackwell GPU (compute capability 12.0) ([platforms](docs/platforms.md)).
- Or a DGX Spark or another GB10 machine: Linux Arm64 with its integrated Blackwell GPU (12.1) ([Arm64](docs/arm64.md)).
- Or an RTX Spark laptop: Windows on Arm with the N1X's integrated Blackwell GPU (12.1) and CUDA 13.4+ ([Arm64](docs/arm64.md#windows-on-arm)).
- An NVIDIA driver of the R580 branch or newer, and the CUDA 13 toolkit (or its cuBLAS package): Basalt loads cuBLAS at run time.
- To build: CMake 3.30+ with Ninja and GCC 13+ on Linux, or Visual Studio 2022+ with its C++ workload on Windows.
- Enough system RAM for the experts that do not fit in VRAM.
- The prebuilt Linux archives need glibc 2.38 and a libstdc++ with `GLIBCXX_3.4.32` (GCC 13's), so they do not run on Ubuntu 22.04 (glibc 2.35). Build from source or use the container image there ([platforms](docs/platforms.md#release-archives)).

## Quick start

Either unpack a prebuilt archive (Linux and Windows, x64 and Arm64) from a
[release](https://github.com/jesdga95/basalt/releases) and make the server's Python environment in its folder with
[uv](https://docs.astral.sh/uv/getting-started/installation/):

```sh
cd basalt-vX.Y.Z-linux-x64
uv sync                                 # .venv with the packages uv.lock pins, and a Python 3.12+ if the machine has none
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
its fix, and `basalt serve` runs the same checks before it starts. The Windows archive needs the CUDA 13 cuBLAS DLLs at
run time — `cublas64_13.dll` and `cublasLt64_13.dll` — beside `basalt.exe` or on `PATH`; `doctor` names the cuBLAS DLL
it could not load:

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
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | the pack's own | next-n, off by default | no | [convert from Unsloth's GGUFs](docs/models/glm-5-3-flash.md#pack) | [precision](docs/models/glm-5-3-flash.md#against-the-bf16-reference) |

Every model reads documents (PDF, text), and its drafter is on by default unless the table says otherwise.

STQ-Trellis (`v8`) packs use mixed-bitrate per-expert trellis quantization (1.50 to 4.00 bpw) for smaller VRAM/RAM footprints; supported for DeepSeek-V4.1-Flash (single GPU, two-GPU `--gpu-mode split`, and multi-GPU `--gpu-mode peer`, with lower KLD at matched size) and Qwen4-35B-A3B (single GPU), with further models to follow.

All models compared, with each one's context limit, flags and cards: [models](docs/models/index.md).

## Video

Qwen4-35B-A3B, Qwen3.8-Flash-Next and Qwen3.8-27B read video; DeepSeek, Hy4-flash, Inkling 2 Mini, ERNIE-5.5-Flash, Gemma 4, GLM-5.3-Flash and Mistral 5 Nano do not. A video is named like an image in a chat message, and needs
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
  [ERNIE-5.5-Flash](docs/models/ernie55.md), [Gemma 4](docs/models/gemma4.md), [Mistral 5 Nano](docs/models/mistral5.md),
  [the `.basalt` file](docs/model-file.md), [file format changes](docs/basalt-file-changelog.md).
- **Quality:** [precision](docs/precision/index.md), [method](docs/precision/quality-suite.md).
- **Build and develop:** [building](docs/building.md), [adding a model](docs/architecture/adding-a-model.md), [community runs](docs/community.md),
  [changelog](docs/changelog/index.md), [contributing](CONTRIBUTING.md).
- **Coding agents:** In a Basalt checkout, ask your agent to read [AGENTS.md](AGENTS.md) and follow [CONTRIBUTING.md](CONTRIBUTING.md) before changing or benchmarking Basalt.

## Credits

- **Code:** [Strata](https://github.com/Niko1221/Strata), the project Basalt forks (MIT); [Infernix](https://github.com/Wallawalla47/Infernix)
  (Ian Ranson and contributors, Apache-2.0), whose kernels are adapted; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
  (MIT); and [NInfer](https://github.com/Neroued/ninfer) (Neroued and contributors, Apache-2.0), whose FP8, int8 and expert
  kernels are adapted. Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Models:** [Qwen](https://huggingface.co/Qwen), [DeepSeek](https://huggingface.co/deepseek-ai), [Tencent](https://huggingface.co/tencent) (Hy4-flash), Thinking Machines Lab (Inkling 2 Mini), [Baidu](https://huggingface.co/baidu) (ERNIE-5.5-Flash) [Google](https://huggingface.co/google) (Gemma 4) and [Mistral AI](https://huggingface.co/mistralai) (Mistral 5 Nano), under the licences on their cards;
  [Unsloth](https://huggingface.co/unsloth)'s GGUFs; [NVIDIA](https://huggingface.co/nvidia)'s NVFP4 checkpoints;
  [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)'s NVFP4 27B (Apache-2.0); [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)'s DFlash 2 drafter.

Thank you to everyone who has [contributed](https://github.com/jesdga95/basalt/graphs/contributors) or
[sponsored](https://github.com/sponsors/jesdga95) the project.

## License

MIT, see [LICENSE](LICENSE).
