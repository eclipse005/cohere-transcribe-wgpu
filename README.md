# Cohere Transcribe wgpu

**Cohere Transcribe 2.0 (Nano 450M & 2B) speech recognition and forced alignment in Rust with wgpu.**

[![GitHub stars](https://img.shields.io/github/stars/eclipse005/cohere-transcribe-wgpu?style=flat-square&logo=github&color=f59e0b)](https://github.com/eclipse005/cohere-transcribe-wgpu/stargazers) [![GitHub forks](https://img.shields.io/github/forks/eclipse005/cohere-transcribe-wgpu?style=flat-square&logo=github)](https://github.com/eclipse005/cohere-transcribe-wgpu/network/members) [![Build](https://img.shields.io/github/actions/workflow/status/eclipse005/cohere-transcribe-wgpu/build.yml?branch=master&style=flat-square&label=build)](https://github.com/eclipse005/cohere-transcribe-wgpu/actions/workflows/build.yml) [![License](https://img.shields.io/github/license/eclipse005/cohere-transcribe-wgpu?style=flat-square&color=16a34a)](LICENSE)

[![Windows](https://img.shields.io/badge/Windows-x64-0078D6?style=flat-square&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0iI2ZmZiI%2BPHBhdGggZD0iTTAsMEgxMS4zNzdWMTEuMzcySDBaTTEyLjYyMywwSDI0VjExLjM3MkgxMi42MjNaTTAsMTIuNjIzSDExLjM3N1YyNEgwWm0xMi42MjMsMEgyNFYyNEgxMi42MjMiLz48L3N2Zz4%3D)](#install) [![macOS](https://img.shields.io/badge/macOS-Apple%20Silicon-111111?style=flat-square&logo=apple&logoColor=white)](#install) [![Linux](https://img.shields.io/badge/Linux-x86__64-FCC624?style=flat-square&logo=linux&logoColor=111111)](#install)

**English** · [简体中文](README.zh-CN.md)

A lightweight, cross-platform Rust implementation of [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (`cohere_asr_v2`, supporting both `cohere-transcribe-2.0-nano` 450M and `cohere-transcribe-2.0` 2B), using [wgpu](https://github.com/gfx-rs/wgpu) for GPU acceleration.

The goal is simple: run Cohere Transcribe 2.0 **locally and natively** directly from the official Hugging Face `safetensors` checkpoint — with full transcription and forced-alignment parity, no Python, no weight conversion, and no vendor-specific GPU runtimes.

### Features

* 🦀 Pure Rust
* 🎮 GPU acceleration with wgpu (Vulkan / D3D12 / Metal / OpenGL fallback) — **no `SHADER_F16` required**
* 🌍 Cross-vendor portable WGSL kernels (NVIDIA, AMD, Intel, Apple Silicon; adapter-limit gated down to the 16 KiB WebGPU baseline)
* 🖥️ Windows / macOS / Linux
* ⚡ High-speed zero-copy `mmap` BF16 CPU backend (AVX2 + scalar fallback, 2–5× less RAM than PyTorch CPU)
* 📦 Config-driven & checkpoint-agnostic: reads geometry directly from `config.json`, `processor_config.json`, `generation_config.json`, and `model.safetensors`
* 🎙️ All 14 languages (`ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh`) + automatic language detection (`<|unklang|>`)
* ✨ Both `verbatim` and `clean` transcript modes
* 🎯 Single-clip & mixed-language batched inference, greedy decoding, and HuggingFace-exact beam search (`--beams >= 2`) with native on-GPU/CPU loop-breaking (`RepetitionGuard`)
* 📏 Energy-based long-audio chunking (`audio_chunk_index`) with streaming micro-batches and bounded VRAM
* ⏱️ Two word-timestamp modes: **10 ms** word-boundary refined (`10ms`) and **80 ms** CTC (`80ms`), off by default for maximum pure-transcription throughput, with graceful run-folding & prefix alignment recovery on over-capacity chunks
* 🧲 Standalone forced alignment (`align`): early-exits the encoder at `max(word_timestamp_layer, word_boundary_layer)` and skips the decoder completely
* 🔊 Flexible inputs: WAV / MP3 / FLAC / OGG / MP4 files, in-memory PCM (`16 kHz` or auto-resampled), raw encoded bytes, and optional HTTP(S) URLs (`--features url`)
* 🧩 CLI (`cohere-transcribe`) + clean Rust library (`Transcriber`, `Processor`, `LoadOptions`, `TranscribeOptions`)

### Install

As a Cargo dependency:

```toml
[dependencies]
cohere-transcribe-wgpu = { git = "https://github.com/eclipse005/cohere-transcribe-wgpu.git" }
```

Or build the CLI from source:

```bash
git clone https://github.com/eclipse005/cohere-transcribe-wgpu.git
cd cohere-transcribe-wgpu
cargo build --release        # target/release/cohere-transcribe
```

| Feature | Description |
|---------|-------------|
| `url` | Enables HTTP(S) audio URL inputs via `reqwest`. Off by default |
| `internals` | Exposes internal encoder/decoder/kernel modules and builds developer verification & benchmark tools (`ct-verify`, `ct-bench`). Off by default |

### Model download

Weights are **not** included in this repository. Download an official checkpoint from Hugging Face and pass the directory to `--model` unchanged (no conversion required):

- [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (450M)
- [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (2B)

```bash
hf download CohereLabs/cohere-transcribe-2.0-nano --local-dir ./models/cohere-transcribe-2.0-nano
hf download CohereLabs/cohere-transcribe-2.0 --local-dir ./models/cohere-transcribe-2.0
```

### Quick Start

```bash
# List available GPU adapters
cohere-transcribe devices

# Pure transcription (auto GPU with CPU fallback, timestamps off by default)
cohere-transcribe transcribe --model ./models/cohere-transcribe-2.0-nano ./audio.wav

# Transcribe with 10 ms word timestamps, clean mode, and stage timings
cohere-transcribe transcribe --model ./models/cohere-transcribe-2.0-nano \
  --language en --mode clean --timestamps 10ms --timings ./audio.wav

# Mixed-language batch inference with structured JSON output
cohere-transcribe batch --model ./models/cohere-transcribe-2.0 \
  --languages en,zh --json ./clip_en.wav ./clip_zh.wav

# Standalone forced alignment (early-exit encoder, no decoder)
cohere-transcribe align --model ./models/cohere-transcribe-2.0 \
  --language zh --timestamps 10ms --text-file ./transcript.txt ./long.wav

# Pick a specific backend or adapter
cohere-transcribe transcribe --model ./models/cohere-transcribe-2.0-nano --device dx12 ./audio.wav
cohere-transcribe transcribe --model ./models/cohere-transcribe-2.0-nano --backend cpu ./audio.wav
```

#### CLI Options

| Option | Description |
|--------|-------------|
| `--model <dir>` | Hugging Face checkpoint directory |
| `--language <code>` | Language code (`ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh`) or `auto` |
| `--languages <a,b,...>` | Per-audio languages for `batch` |
| `--mode verbatim\|clean` | Transcript formatting mode (default: `verbatim`) |
| `--timestamps none\|10ms\|80ms` | Word timestamp mode (default: `none` for `transcribe`/`batch`, `10ms` for `align`) |
| `--beams <N>` | Greedy (`1`, default) or HuggingFace-exact beam search (`>= 2`) |
| `--no-repetition-guard` | Disable the built-in repetition/cycle loop guard for raw unguarded decoding |
| `--backend auto\|gpu\|cpu` | Execution backend (default: `auto`) |
| `--device <selector>` | `vulkan`, `dx12`, `metal`, `gl`, adapter index (`0`, `1`), or device name substring |
| `--channel average\|N` | Multi-channel audio selector (default: `average`; auto-resampled to 16 kHz) |
| `--json` | Emit structured JSON (`text`, `chunk_texts`, `words`, `timings`) |
| `--timings` | Print per-stage latency (`preprocess`, `encode`, `decode`, `align`, `total`, `RTFx`) to stderr |

### Library

```rust
use cohere_transcribe_wgpu::{
    AudioInput, LoadOptions, TimestampMode, TranscribeOptions, Transcriber,
};

let mut asr = Transcriber::load(
    "models/cohere-transcribe-2.0-nano".as_ref(),
    LoadOptions::default(),
)?;

// Pure transcription (default: TimestampMode::None)
let out = asr.transcribe(AudioInput::Path("audio.wav".as_ref()), &TranscribeOptions::default())?;
println!("{}", out.text);

// With 10 ms word timestamps
let timed = asr.transcribe(
    AudioInput::Path("audio.wav".as_ref()),
    &TranscribeOptions::default().with_timestamps(TimestampMode::Word),
)?;
for word in timed.words.iter().flatten() {
    println!("{:6.2} {:6.2}  {}", word.start_s, word.end_s, word.word);
}
```

Weights are streamed once at `Transcriber::load` through a bounded staging buffer (`<= 64 MiB`) and kept resident across calls; varying audio lengths resize scratch buffers without reloading weights. All internal engine modules stay hidden behind `#[cfg(feature = "internals")]`.

### Benchmarks vs HuggingFace PyTorch

Measured on Windows 11 (Intel Core Ultra 7 265K, NVIDIA P104-100 8 GB, driver 572.75) comparing pure cross-vendor WGSL / Rust CPU against the official HuggingFace `transformers` (`cohere_asr_v2`) PyTorch baseline:

#### `cohere-transcribe-2.0-nano` (450M)

| Benchmark | PyTorch GPU | `wgpu` GPU (Rust) | PyTorch VRAM\* / RSS | `wgpu` VRAM† / RSS |
|---|---:|---:|---:|---:|
| Model load | `1.93 s` | `2.08 s` | `896 MB` / `776 MB` | `1,287 MiB` / **`150 MiB`** (**5.2× less RAM**) |
| `short_en` (15.0 s) | `25.49×` | **`83.06×`** (**3.26× faster**) | `953 MB` / `1,367 MB` | `1,289 MiB` / **`150 MiB`** (**9.1× less RAM**) |
| `batch_2` (45.1 s, EN+ZH) | `23.11×` | **`83.08×`** (**3.59× faster**) | `1,095 MB` / `1,447 MB` | `1,545 MiB` / **`150 MiB`** (**9.6× less RAM**) |
| `long_en_180s` (176.3 s) | `83.38×` | **`142.11×`** (**1.70× faster**) | `1,556 MB` / `1,538 MB` | `1,545 MiB` / **`191 MiB`** (**8.1× less RAM**) |
| `long_zh_180s` (180.0 s) | `63.30×` | **`130.23×`** (**2.06× faster**) | `1,567 MB` / `1,541 MB` | `1,545 MiB` / **`191 MiB`** (**8.1× less RAM**) |
| `878.8s` long transcribe | `152.81×` | **`209.07×`** (**1.37× faster**) | `3,992 MB` / `2,532 MB` | **`2,057 MiB`** (**-48% VRAM**) / **`347 MiB`** (**7.3× less RAM**) |
| `878.8s` forced align | `219.37×` | **`295.65×`** (**1.35× faster**) | `4,934 MB` / `2,551 MB` | **`2,057 MiB`** (**-58% VRAM**) / **`385 MiB`** (**6.6× less RAM**) |
| `mini_asr_data` (180 clips) | `124.84×` | **`205.07×`** (**1.64× faster**) | — | — |

| CPU Benchmark (Nano) | PyTorch CPU | Rust CPU | PyTorch RSS | Rust CPU RSS |
|---|---:|---:|---:|---:|
| `short_en` (15.0 s) | `16.36×` | **`23.12×`** (**1.41× faster**) | `2,530 MB` | **`1,032 MiB`** (**2.5× less RAM**) |
| `long_zh_180s` (180.0 s) | `24.16×` | **`46.64×`** (**1.93× faster**, `54.8×` peak) | `5,893 MB` | **`1,205 MiB`** (**4.9× less RAM**) |

#### `cohere-transcribe-2.0` (2B)

| Benchmark | PyTorch GPU | `wgpu` GPU (Rust) | PyTorch VRAM\* / RSS | `wgpu` VRAM† / RSS |
|---|---:|---:|---:|---:|
| Model load | `6.66 s` | `7.52 s` | `4,136 MB` / `847 MB` | `4,359 MiB` / **`152 MiB`** (**5.6× less RAM**) |
| `short_en` (15.0 s) | `13.12×` | **`30.94×`** (**2.36× faster**) | `4,193 MB` / `1,437 MB` | `4,617 MiB` / **`152 MiB`** (**9.5× less RAM**) |
| `batch_2` (45.1 s, EN+ZH) | `11.04×` | **`32.35×`** (**2.93× faster**) | `4,336 MB` / `1,518 MB` | `4,873 MiB` / **`152 MiB`** (**10.0× less RAM**) |
| `long_en_180s` (176.3 s) | `30.81×` | **`44.85×`** (**1.46× faster**) | `4,796 MB` / `1,618 MB` | `5,129 MiB` / **`194 MiB`** (**8.3× less RAM**) |
| `long_zh_180s` (180.0 s) | `27.42×` | **`42.45×`** (**1.55× faster**) | `4,808 MB` / `1,620 MB` | `5,129 MiB` / **`194 MiB`** (**8.4× less RAM**) |
| `878.8s` long transcribe | `50.55×` | **`57.05×`** (**1.13× faster**) | `7,233 MB` / `2,610 MB` | **`5,643 MiB`** (**-1.6 GB VRAM**) / **`385 MiB`** (**6.8× less RAM**) |
| `878.8s` forced align | `24.84×` | **`111.10×`** (**4.47× faster**) | `8,410 MB` / `3,513 MB` | **`5,643 MiB`** (**-2.8 GB VRAM**) / **`411 MiB`** (**8.5× less RAM**) |
| `mini_asr_data` (180 clips) | `36.68×` | **`57.05×`** (**1.56× faster**) | — | — |

| CPU Benchmark (2B) | PyTorch CPU | Rust CPU | PyTorch RSS | Rust CPU RSS |
|---|---:|---:|---:|---:|
| `short_en` (15.0 s) | `6.83×` | **`7.10×`** (**+4%**) | `9,007 MB` | **`4,294 MiB`** (**2.1× less RAM**) |
| `long_zh_180s` (180.0 s) | `9.71×` | **`12.57×`** (**1.29× faster**, `15.0×` peak) | `9,417 MB` | **`4,596 MiB`** (**2.0× less RAM**) |

> \* PyTorch VRAM reports `torch.cuda.max_memory_allocated()` (excludes ~250–350 MB CUDA context overhead). † `wgpu` VRAM reports full process GPU memory from `nvidia-smi` (includes Vulkan driver/context overhead).

### Verification & Parity

* **Official `tests/samples.json` (all 14 languages × `verbatim` & `clean`, 56 cases each)**:
  * **Nano (450M) GPU**: **56/56** exact transcripts, **1,906 / 1,906** exact 10 ms word timestamps and **1,906 / 1,906** exact 80 ms CTC timestamps (`0` mismatches).
  * **2B (2.0) GPU**: **56/56** exact transcripts, **1,883 / 1,883** exact 10 ms word timestamps and **1,883 / 1,883** exact 80 ms CTC timestamps (`0` mismatches).
* **878.8 s Forced Alignment vs. Python JSON (2,647 words)**:
  * **Nano GPU**: **2,647 / 2,647 (100.00%)** exact words & timestamps (`Start/End MAE = 0.000 ms`).
  * **2B GPU**: **2,647 / 2,647 (100.00%)** exact words, **2,646 / 2,647 (99.96%)** exact `< 0.5 ms` (`Start MAE = 0.000 ms`, `End MAE = 0.030 ms`).
* **Multilingual 180-Clip Eval (9 groups: FLEURS en/zh/ja/yue/de/fr + MLS fr/de/es, 0.66 h)**:
  * **2B GPU**: **179 / 180 (99.44%)** exact match with Python (**160/160 = 100.00%** across all 8 supported languages; `Latin dWER = +0.0000`, `CJK/Yue dCER = -0.0014`).
  * **Nano GPU**: **171 / 180 (95.00%)** exact / **174 / 180 (96.67%)** normalized-exact (`Latin dWER = +0.0004`, `CJK/Yue dCER = -0.0003`).
* **Cross-vendor / cross-backend smoke test** (`15s_en.wav`, Nano): identical transcript across Vulkan discrete GPU, DirectX 12, Intel(R) Integrated Graphics (Vulkan), and CPU AVX2. Pure portable WGSL GEMM reaches **4.25 TFLOP/s** (Vulkan), **4.10 TFLOP/s** (DX12), and **1.22 TFLOP/s** (Intel iGPU) with zero `SHADER_F16` or vendor extensions.

### Why wgpu?

Instead of relying on CUDA, ROCm, or other vendor-specific runtimes, this project uses **wgpu** as a unified GPU abstraction (Vulkan, D3D12, Metal, OpenGL). Dense weights stay packed as BF16 (`u32` pairs decoded losslessly to `f32` in WGSL), decoder KV caches pack to IEEE-754 FP16 via core WGSL `pack2x16float`/`unpack2x16float` (zero extensions), and every kernel gates cleanly on `adapter.limits()` down to the 16 KiB WebGPU baseline — paired with a zero-copy `mmap` BF16 CPU backend when no GPU is used.

### Related

* [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) & [Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) — the official model releases
* [wgpu](https://github.com/gfx-rs/wgpu)
* [fluid-speech-pro-wgpu](https://github.com/eclipse005/fluid-speech-pro-wgpu) — Fluid Speech Pro (Parakeet TDT 0.63B) in Rust with wgpu
* [qwen3-asr-wgpu](https://github.com/eclipse005/qwen3-asr-wgpu) — Qwen3-ASR in Rust with wgpu
* [qwen3-aligner-wgpu](https://github.com/eclipse005/qwen3-aligner-wgpu) — word-level forced alignment in Rust with wgpu

### License

Apache-2.0 for this implementation (see [LICENSE](LICENSE)). Model weights remain under their respective upstream Cohere Labs license.

This repository is an **independent Rust inference implementation** for loading and running the officially released Cohere Transcribe 2.0 weights — not an official Cohere release, and not affiliated with the original authors.
