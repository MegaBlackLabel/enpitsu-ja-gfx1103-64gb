# enpitsu-ja-gfx1103-64gb

[日本語 README はこちら](README.md)

A reproducible project for running the Japanese-tuned model **Qwen4-35B-A3B-Enpitsu-JA v2.1**
on a Radeon 780M (`gfx1103`) with 64GB RAM under Omarchy/Arch, using a gfx1103-optimized
HIP build of llama.cpp.

- Fork: [`AaronWangTT/llama.cpp`](https://github.com/AaronWangTT/llama.cpp), branch `Qwen4-35B-A3B`,
  commit `f848e73896b659e64512456e1f3f0a36f0790690`
- Model: Q4_K_M (two shards) from `yasono-enpitsu/Qwen4-35B-A3B-Enpitsu-JA`
- Configuration: 52GiB GTT, all layers on GPU, built-in MTP (`n_max=3`), Japanese/code draft shortlist
- Measured on this machine: **48.3 tok/s code generation**, **36.9 tok/s Japanese generation**,
  **4.22 s** total for a 2,921-token long-prompt task; code tests 6/6 and Japanese answer OK

See [`docs/worklog-2026-12-23.md`](docs/worklog-2026-12-23.md) for the full investigation log,
[`docs/results-post-gtt.md`](docs/results-post-gtt.md) for the measured summary, and `benchmarks/`
for raw measurements.

## Tested environment

| Item | Value |
|---|---|
| Machine | Dell Inspiron 14 5445 |
| CPU | AMD Ryzen 7 8840HS (8C/16T) |
| GPU | Radeon 780M (`gfx1103`, RADV Vulkan / ROCm HIP) |
| RAM | 64GB DDR5-5600 (32GB × 2) |
| OS | **Omarchy 4.6.1** (Arch Linux, Hyprland, Linux 7.3.6-17-omarchy) |
| GTT | 52.62 GiB (`ttm.pages_limit=13793424`, set by the procedure below) |
| ROCm/HIP | Arch packages extracted into an isolated SDK (rocm-llvm / rocblas / hipblas, etc.; 10.2 series as of 2026-12) |
| llama.cpp | Fork above, Release, `GGML_HIP=ON`, `GPU_TARGETS=gfx1103`, `GGML_HIP_GRAPHS=ON` |

## Requirements

- Arch Linux / Omarchy (`pacman`, `bsdtar`, `curl`, `cmake`, `ninja`, `uv`, `bubblewrap`)
- 64GB RAM and at least 52GiB GTT (needed for Q4_K_M all layers + MTP)
- Free disk: ~38GB for the model + ~3–4GB for the build workspace (fork / isolated ROCm SDK / build)
- The prebuilt settings target `gfx1103` only; other AMD GPUs require changing `GPU_TARGETS`

## 1. Expand GTT (GPU shared-memory limit)

Expand GTT with the official Omarchy commands, then reboot to apply:

```bash
sudo omarchy-apply-gpu-memory
sudo omarchy-boot-rebuild
# reboot to apply
```

### Note: other OSes

This setting is really the Linux kernel (TTM/amdgpu) boot argument `ttm.pages_limit`; the Omarchy command just
writes `MemTotal - 8GiB` converted to 4KiB pages (13793424 pages ≈ 52.62GiB on this 64GB machine).
The value changes with RAM size.

- **Other Linux (AMD APU/iGPU, Intel xe iGPU)**: add `ttm.pages_limit=<pages>` to the kernel command line in your
  bootloader (GRUB / systemd-boot / Limine / rEFInd, etc.) and reboot. `<pages> = (MemTotal - 8GiB) / 4KiB`.
  Verify with `/sys/module/ttm/parameters/pages_limit` and
  `/sys/class/drm/cardN/device/mem_info_gtt_total`. Writing sysfs at runtime does not resize the existing GTT,
  so a reboot is required.
- **Caveats**: this targets APUs/iGPUs. On discrete GPUs it has been reported to reduce performance, so leave it
  alone there. `amdgpu.gttsize` is deprecated and `amdttm.pages_limit` is ignored on current kernels.
- **Windows**: there is no equivalent user setting. WDDM/VidMm computes shared GPU memory automatically
  (on a 64GB machine the cap is 48GB ≈ 44.7GiB minus the UMA carve-out; 52GiB is not reachable).
  BIOS UMA Frame Buffer Size is dedicated VRAM, and AMD Variable Graphics Memory targets Ryzen AI 300 and later —
  neither is the same thing. On Windows, use a smaller quantization, shorter context, or offload some layers
  to CPU with `-ngl` instead.

## 2. Download the model

```bash
scripts/download-enpitsu.sh
```

Downloads the two shards into `~/models/qwen4-enpitsu-ja/` and verifies SHA-256.
Use `MODELS_DIR=/path/to/models` to choose another directory.

The files are Enpitsu-JA v2.1 Q4_K_M (`00001-of-00002` main weights, `00002-of-00002` PLE Q5_0).
The vision projector `mmproj-BF16.gguf` (about 0.9GB) is also downloaded and enabled automatically
when the server starts. The standalone PLE Q8_0 (21.76GB) is optional.

## 3. Build the HIP-optimized llama.cpp

```bash
scripts/build-hip-gfx1103.sh
```

What it does:

1. Fetches the fork at the pinned commit into `.build-gfx1103/src`
2. Downloads ROCm/HIP packages with `pacman -Sw` and extracts their `/opt/rocm` and `/usr`
   files into `.build-gfx1103/sdk` using `bsdtar` (**does not modify system `/opt/rocm`**)
3. Builds `llama-server`, `llama-bench`, and `llama-mtp-graft` for `gfx1103`

Output: `.build-gfx1103/build/bin/llama-server`.
You can reuse an existing build with `LLAMA_SERVER` / `WORK_DIR`.

## 4. Start the server

```bash
scripts/serve-enpitsu.sh
# OpenAI-compatible API on http://127.0.0.1:8080
```

Settings used for the measurement:

- All layers on GPU: `-ngl 999`, `-c 8192`, `-fa on`, K/V `q8_0`, `-b 2048 -ub 1024`
- Built-in MTP: `--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-ubatch 1024`
- Shortlist: `config/shortlist-ja-code.txt` (13,908 tokens; balanced Japanese + code corpus)
  via `--spec-draft-shortlist-n 32768`
- Prompt cache enabled (server default); the cold-start benchmark condition is
  disabled separately in `scripts/bench-enpitsu.py`

Environment variables: `HOST` (default `127.0.0.1`), `PORT` (default `8080`), `CTX` (default `8192`),
`DRAFT_N` (default `3`; `0` disables MTP), `USE_SHORTLIST` (default `1`), `API_KEY`, `ALLOW_INSECURE`,
`MMPROJ` (default `$MODELS_DIR/mmproj-BF16.gguf`), `IMAGE_MIN_TOKENS` / `IMAGE_MAX_TOKENS` (default `1024`),
`MMPROJ_CPU=1` (keep the vision encoder on CPU).

Image input uses the OpenAI-compatible `image_url` content parts. With `mmproj-BF16.gguf` present,
the startup script adds `--mmproj` automatically. For OMP image pasting, add `input: [text, image]`
to the model entry in `models.yml` and set `contextWindow` to the server's `CTX`.

PNG/JPEG and WebP (`image/webp`) are supported. WebP is decoded by invoking `ffmpeg` / `ffprobe`
as subprocesses, so both must be in PATH (`llama-server` must be built with
`LLAMA_SUBPROCESS=ON` / `MTMD_VIDEO=ON`). Animated WebP is treated as a single still image
(first frame only).

Example request:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "enpitsu",
    "messages": [{"role": "user", "content": "Write a Python merge_intervals function."}],
    "temperature": 0,
    "chat_template_kwargs": {"reasoning_effort": "off", "enable_thinking": false},
    "max_tokens": 384,
    "stream": false
  }' | jq -r '.choices[0].message.content'
```

Image request example:

```bash
IMG=$(base64 -w0 /path/to/image.png)
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H "Authorization: Bearer $API_KEY" \
  -d "{
    \"model\": \"enpitsu\",
    \"messages\": [{\"role\": \"user\", \"content\": [
      {\"type\": \"text\", \"text\": \"What is in this image?\"},
      {\"type\": \"image_url\", \"image_url\": {\"url\": \"data:image/png;base64,$IMG\"}}
    ]}],
    \"max_tokens\": 256,
    \"stream\": false
  }" | jq -r '.choices[0].message.content'
```

> **Security note**: the server can run without an API key and the model generates code.
> It binds to loopback by default. If exposing it on a LAN, always set `API_KEY` and restrict
> sources with `ufw` (e.g. `192.168.1.0/24`). Never expose it directly to the public internet.

## 5. Benchmark

```bash
uv run --no-project --managed-python --python 3.13 scripts/bench-enpitsu.py
```

`CASES` selects cases (default `q4-0,q4-3,q4-3-rank`). `MODELS_DIR`, `LLAMA_SERVER`, and `WORK_DIR`
can point to an existing build/models. Results go to `benchmarks/run-<timestamp>/result.md`,
`measurements.jsonl`, and per-case logs.

Tasks: one Japanese sentence, Python `merge_intervals` (6 cases executed and verified inside bwrap),
and extracting a ticket number from a 2,921-token prompt. Temperature 0, thinking off, ctx 8192.

### Measured results (GTT 52.62 GiB)

| Configuration | Japanese | Code generation | Long-prompt wall | Long-prompt pp | Draft accepted |
|---|---:|---:|---:|---:|---|
| Q4_K_M all layers / no MTP | 21.3 | 21.4 tok/s | 4.13 s | 743.8 tok/s | - |
| Q4_K_M all layers / MTP n=3 | 29.2 | 40.9 tok/s | 4.27 s | 701.2 tok/s | 117/138 |
| **Q4_K_M all layers / MTP n=3 + shortlist** | **36.9** | **48.3 tok/s** | **4.22 s** | **705.5 tok/s** | 114/147 |
| IQ4_XS all layers / MTP n=3 + shortlist (optional) | 38.4 | 50.4 tok/s | 5.35 s | 554.6 tok/s | 117/150 |

- Before the GTT fix (22.64GiB, Q4_K_M had to drop one layer to CPU): MTP n=3 gave 31.6 tok/s.
  With all layers: 40.9 tok/s; with shortlist: 48.3 tok/s.
- Q4_K_M has faster prompt processing and shorter long-prompt latency, and is the author's original
  quant, so **Q4_K_M + MTP n=3 + shortlist is the recommended default**.
- IQ4_XS is not included in this project (it is a custom re-quant derived from Q4_K_M). To use it,
  place it in `MODELS_DIR` and run `CASES=iq-3-rank`.

## Findings and caveats

- **MTP**: the built-in `blk.40` MTP head works with `--spec-type draft-mtp`; `n_max=3` was best.
- **Shortlist**: reduces the draft-head output-matrix computation. A code-only list helps code but
  hurts Japanese draft acceptance; `config/shortlist-ja-code.txt` is the balanced list.
- **Paired prefill** (`--sched-piece 1024`): rejected at startup on the Enpitsu distributed Q4_K_M
  with `--sched-piece 1024 is not supported by this target context`.
- **ChainTuned v5 MTP head graft**: `llama-mtp-graft` works, but gains were negligible on Q4_K_M,
  no gain and worse Japanese on IQ4_XS, so it is not used.
- **`--lazy-mode`**: not needed when all layers are on GPU (works with defaults).

## Repository layout

```
.
├── README.md                       # Japanese README (default)
├── README.en.md                    # English README (this file)
├── config/
│   └── shortlist-ja-code.txt       # draft shortlist (13,908 token IDs)
├── scripts/
│   ├── build-hip-gfx1103.sh        # fetch fork + isolated ROCm + gfx1103 build
│   ├── download-enpitsu.sh         # download Q4_K_M shards + SHA-256 verification
│   ├── serve-enpitsu.sh            # start llama-server (MTP n=3 + shortlist)
│   └── bench-enpitsu.py            # 3-task benchmark + automated verification
├── docs/
│   ├── worklog-2026-12-23.md       # full investigation/build/benchmark history
│   └── results-post-gtt.md         # post-GTT result summary
└── benchmarks/
    ├── pre-gtt-measurements.jsonl
    └── post-gtt-measurements.jsonl
```

## Credits & acknowledgments

This project stands on the work of the following projects and communities. Many thanks to their
authors and maintainers:

- [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B) — base model Qwen4-35B-A3B (Apache-2.0)
- [nokeep / Unbound](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound) — Unbound v1.4, the base
  of Enpitsu-JA v2.1 ([GGUF](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF) /
  [Basalt](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-Basalt))
- [yasono-enpitsu / Qwen4-35B-A3B-Enpitsu-JA](https://huggingface.co/yasono-enpitsu/Qwen4-35B-A3B-Enpitsu-JA)
  — Japanese tuning, English/Chinese mixing mitigation, and Q4_K_M distribution
- [LPFchan / Qwen4-35B-A3B-Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA)
  (original fix: @AVTamara) — multilingual fix LoRA (credited by Enpitsu)
- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) — inference engine and MTP/server implementation
- [AaronWangTT/llama.cpp (Qwen4-35B-A3B branch)](https://github.com/AaronWangTT/llama.cpp/tree/Qwen4-35B-A3B)
  — gfx1103 HIP kernels, MTP drafting, shortlist, mtp-graft, and related optimizations
- [Unsloth / Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
  — UD quantization and MTP head comparisons
- [zjj1993 / Qwen4-35B-A3B-MTP-ChainTuned](https://huggingface.co/zjj1993/Qwen4-35B-A3B-MTP-ChainTuned)
  — ChainTuned v5 MTP head comparison
- [AMD ROCm](https://www.amd.com/en/products/software/rocm.html), Arch Linux, and
  [Omarchy](https://omarchy.org/) — HIP runtime, packages, and GTT configuration command
- [bubblewrap](https://github.com/containers/bubblewrap) — sandboxed execution of generated code

Model files are not included in this repository. Follow each distributor's license and notices.
Scripts in this project are provided as-is, without warranty.
