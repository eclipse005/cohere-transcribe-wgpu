# Cohere Transcribe wgpu

**Cohere Transcribe 2.0 speech recognition and forced alignment in Rust with wgpu.**

[![GitHub stars](https://img.shields.io/github/stars/eclipse005/cohere-transcribe-wgpu?style=flat-square&logo=github&color=f59e0b)](https://github.com/eclipse005/cohere-transcribe-wgpu/stargazers) [![GitHub forks](https://img.shields.io/github/forks/eclipse005/cohere-transcribe-wgpu?style=flat-square&logo=github)](https://github.com/eclipse005/cohere-transcribe-wgpu/network/members) [![Build](https://img.shields.io/github/actions/workflow/status/eclipse005/cohere-transcribe-wgpu/build.yml?branch=master&style=flat-square&label=build)](https://github.com/eclipse005/cohere-transcribe-wgpu/actions/workflows/build.yml) [![License](https://img.shields.io/github/license/eclipse005/cohere-transcribe-wgpu?style=flat-square&color=16a34a)](LICENSE)

[![Windows](https://img.shields.io/badge/Windows-x64-0078D6?style=flat-square&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0iI2ZmZiI%2BPHBhdGggZD0iTTAsMEgxMS4zNzdWMTEuMzcySDBaTTEyLjYyMywwSDI0VjExLjM3MkgxMi42MjNaTTAsMTIuNjIzSDExLjM3N1YyNEgwWm0xMi42MjMsMEgyNFYyNEgxMi42MjMiLz48L3N2Zz4%3D)](#install) [![macOS](https://img.shields.io/badge/macOS-Apple%20Silicon-111111?style=flat-square&logo=apple&logoColor=white)](#install) [![Linux](https://img.shields.io/badge/Linux-x86__64-FCC624?style=flat-square&logo=linux&logoColor=111111)](#install)

**English** · [简体中文](README.zh-CN.md)

A lightweight, cross-platform Rust implementation of [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0), using [wgpu](https://github.com/gfx-rs/wgpu) for GPU acceleration.

The goal is simple: run Cohere Transcribe 2.0 **locally and natively** without Python or vendor-specific GPU runtimes.

### Features

* 🦀 Pure Rust
* 🎮 GPU acceleration with wgpu
* 🌍 Cross-platform GPU support
* 🖥️ Windows / macOS / Linux
* ⚡ CPU fallback
* 📦 Offline local inference
* 🎙️ Cohere Transcribe 2.0 Nano (450M) / 2B
* 📏 Forced alignment with word timestamps
* 🧩 CLI + Rust library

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
| `gpu-quant` | Enabled by default, including `cpu-quant`. The same packed model runs on CPU and GPU |
| `cpu-quant` | Use with `--no-default-features` for CPU-only quantization. `--no-default-features` alone loads only floating-point models |
| `url` | Lets the CLI take HTTP(S) audio URLs as input. Off by default |
| `internals` | Also builds the developer tools `ct-bench` and `ct-verify`. Off by default |

### Model download

Weights are **not** included in this repository. Download a checkpoint from Hugging Face (rights remain with the original authors) and pass the downloaded directory to `--model` unchanged:

- [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (450M)
- [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (2B)

### Packed models (optional)

The standard CLI and `Transcriber::load` detect official floating-point and v2 packed Nano/2B models. Keep `ct-cpu-packed.json` with the weights, configs and tokenizers; CPU and GPU use the same folder. No precision flag is needed. Legacy row-I8 files are unsupported: repack from the original float model.

```bash
cohere-transcribe pack-model --model ./original --output ./packed --quant w8  # skip if already packed
cohere-transcribe transcribe --model ./packed --backend cpu ./audio.wav
cohere-transcribe transcribe --model ./packed --backend gpu ./audio.wav
```

### Quick Start

```bash
cohere-transcribe transcribe --model ./cohere-transcribe-2.0-nano ./audio.wav
cohere-transcribe transcribe --model ./cohere-transcribe-2.0-nano --language en --timestamps 10ms ./audio.wav
cohere-transcribe batch      --model ./cohere-transcribe-2.0 --languages en,zh ./en.wav ./zh.wav
cohere-transcribe align      --model ./cohere-transcribe-2.0 --text-file ./transcript.txt ./audio.wav
cohere-transcribe devices
```

`transcribe` transcribes one file, `batch` transcribes several files at once, and `align` puts words from known text onto the audio timeline instead of transcribing it. The audio can be WAV, MP3, FLAC, OGG or MP4; any sample rate is resampled to 16 kHz internally.

| Option | Description |
|--------|-------------|
| `--model <dir>` | Model directory |
| `--language <code>` | Language such as `en` or `zh`; omit for automatic detection (`auto`) |
| `--languages <a,b,...>` | One language per audio, for `batch` only |
| `--mode <verbatim\|clean>` | Transcript formatting, default `verbatim` |
| `--timestamps <none\|10ms\|80ms>` | Word timestamps; off by default for `transcribe` / `batch` |
| `--beams <n>` | Beam search width, default `1` (greedy) |
| `--no-repetition-guard` | Disable the built-in repetition/cycle loop guard |
| `--channel <average\|N>` | Multi-channel audio selector, default `average`; also accepts `[0,2]` |
| `--backend <auto\|gpu\|cpu>` | `auto` (default) picks a GPU when one is available, otherwise CPU |
| `--device <selector>` | `vulkan` / `dx12` / `metal` / `gl`, an adapter index, or a device name substring |
| `--json`, `--timings` | Structured JSON output; per-stage timings |

On hardware Vulkan, eligible greedy transcription uses compact CTC readback automatically when word timestamps are enabled. No setting is required.

### Library

```rust
use cohere_transcribe_wgpu::{AudioInput, LoadOptions, TranscribeOptions, Transcriber};

let mut asr = Transcriber::load("cohere-transcribe-2.0-nano".as_ref(), LoadOptions::default())?;
let out = asr.transcribe(AudioInput::Path("audio.wav".as_ref()), &TranscribeOptions::default())?;
println!("{}", out.text);
```

A model is loaded once and reused across calls. Also available:

* Word timestamps — `TranscribeOptions::default().with_timestamps(TimestampMode::Word)` gives each word a start and end time
* Forced alignment — `asr.align(...)` places known text on the audio and returns a start and end time per word, without transcribing
* Device query — `cohere-transcribe devices` lists the GPU adapters found on this machine

See `cargo doc` for the full API.

### Why wgpu?

Instead of relying on CUDA, ROCm, or other vendor-specific runtimes, this project uses **wgpu** as a unified GPU abstraction.

This makes it possible to run the same Rust runtime on different platforms and GPU vendors, with a CPU fallback when no GPU is available.

### Project Status

🚧 **Active development**

Performance and hardware compatibility are still being actively optimized and tested across different GPUs.

### Related

* [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) — the official model release
* [wgpu](https://github.com/gfx-rs/wgpu)
* [qwen3-asr-wgpu](https://github.com/eclipse005/qwen3-asr-wgpu) — Qwen3-ASR in Rust with wgpu
* [fluid-speech-pro-wgpu](https://github.com/eclipse005/fluid-speech-pro-wgpu) — Fluid Speech Pro in Rust with wgpu
* [qwen3-aligner-wgpu](https://github.com/eclipse005/qwen3-aligner-wgpu) — word-level timestamps (forced alignment)

### License

Apache-2.0.

This repository is an **independent Rust inference implementation** for loading and running the officially released Cohere Transcribe 2.0 weights — not an official Cohere release, and not affiliated with the original authors. Model weights remain under their respective upstream Cohere Labs license.
