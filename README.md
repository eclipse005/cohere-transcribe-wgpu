# `cohere-transcribe-wgpu`

[简体中文](README.zh-CN.md)

A generic, pure-Rust + [`wgpu`](https://wgpu.rs/) inference and forced-alignment engine for **Cohere Transcribe 2.0** (`cohere_asr_v2`), supporting both `cohere-transcribe-2.0-nano` (450M) and `cohere-transcribe-2.0` (2B) as well as any future checkpoint with a compatible `config.json` / `processor_config.json` / `generation_config.json`.

## Highlights

- **Config-driven & generic**: No hardcoded Nano or 2B dimensions—layer counts, hidden widths, head dimensions, subsampler stages, alignment tap layers, and prompt templates are read from checkpoint metadata.
- **Cross-vendor, portable `wgpu 30` GPU backend**:
  - Runs on **Vulkan, Metal, DirectX 12, and OpenGL** across discrete and integrated GPUs (NVIDIA, AMD, Intel, Apple Silicon).
  - **Never requires `SHADER_F16`**: dense weights are stored on GPU as packed **BF16** (`u32` pairs), decoded losslessly to `f32` in WGSL with full `f32` accumulation; decoder KV caches use core WGSL `pack2x16float` / `unpack2x16float` (IEEE-754 FP16 storage, `f32` attention math, zero extensions).
  - **Dynamic adapter-limit gating**: portable k-major `128×128×16` GEMM (`k128` 16.5 KiB / `k128-tight` 16.0 KiB / `small` 10 KiB with `vec4` coalesced epilogue) and FlashAttention-2 encoder self-attention (`BQ=64/32/16`, XOR-swizzled `vec4`, portable `SubgroupMode::{Xor32, Generic, None}` without `enable subgroups;`) are selected dynamically from `adapter.limits()`, with exact WebGPU 16 KiB / 256-invocation baseline fallbacks.
  - **OS-tiered backend selection** (`Metal` on macOS, `Vulkan → DX12` on Windows, `Vulkan` on Linux, `GL` last without creating stray GL instances), persistent per-adapter+driver `PIPELINE_CACHE`, and parallel shader compilation.
  - **Windows 2 s WDDM TDR safety**: bounded staging uploads (`<= 64 MiB`), decoupled resident weights and resizable scratch (old scratch dropped before reallocating larger), length-bucketed micro-batched encoding, single-pass pipelined decoding, and GPU-side compact CTC log-softmax gather (verified `nvlddmkm` Event 153 = `0`).
- **Fast, low-RAM AVX2 CPU backend**: keeps linear weights zero-copy BF16 in the `mmap`'d checkpoint (~1.0–1.2 GiB RSS for Nano, ~4.3–4.6 GiB RSS for 2B—2–5× less RAM than PyTorch CPU) with parallel slab-widened `gemm`, multi-slot AVX2 BF16 GEMV, packed multi-chunk Conformer encoding, and true batched zero-copy head-major KV decoding.
- **Full HuggingFace `transformers` (`cohere_asr_v2`) feature parity**:
  - All 14 languages (`ar`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `vi`, `zh`) + automatic language detection (`<|unklang|>`)
  - `verbatim` and `clean` modes
  - Single & mixed-language batched transcription, greedy decoding and HF-compatible beam search (`num_beams >= 2`)
  - Energy-based long-audio chunking (`audio_chunk_index`) and streaming micro-batched execution
  - **10 ms** word-boundary timestamps (`TimestampMode::Word`) and **80 ms** CTC timestamps (`TimestampMode::Ctc`)
  - **Standalone forced alignment** (`Transcriber::align`): runs only the early-exit encoder up to `max(word_timestamp_layer, word_boundary_layer)` (halving 2B encoder depth from 48 to 25 layers) and skips the decoder completely
  - In-memory 16 kHz samples, arbitrary sample-rate arrays (automatic resampling), multi-format files (WAV/MP3/FLAC/OGG/MP4 via `symphonia`), raw bytes, and optional HTTP(S) URLs (`--features url`)
  - Three-step `Processor` API including `render_prompt` (`tokenize=False`)

## Quickstart

### Build

```bash
# Public library + `cohere-transcribe` CLI
cargo build --release

# Enable HTTP(S) audio URL inputs
cargo build --release --features url

# Also build internal verification (`ct-verify`) and benchmarking (`ct-bench`) tools
cargo build --release --features internals
```

### CLI (`cohere-transcribe`)

```bash
# List detected GPU adapters
cohere-transcribe devices

# Transcribe with 10 ms word timestamps and stage timings (auto-detects GPU, falls back to CPU)
cohere-transcribe transcribe --model /path/to/cohere-transcribe-2.0-nano \
    --language en --timestamps 10ms --timings audio.wav

# Mixed-language batch transcription
cohere-transcribe batch --model /path/to/cohere-transcribe-2.0 \
    --languages en,zh --json clip_en.wav clip_zh.wav

# Standalone forced alignment (early-exit encoder, no decoder)
cohere-transcribe align --model /path/to/cohere-transcribe-2.0 \
    --language zh --timestamps 10ms --text-file transcript.txt long_audio.wav

# Pin a specific backend or adapter (vulkan, dx12, metal, gl, index, or name substring)
cohere-transcribe transcribe --model /path/to/model --device dx12 audio.wav
cohere-transcribe transcribe --model /path/to/model --device 1 audio.wav
cohere-transcribe transcribe --model /path/to/model --backend cpu audio.wav
```

### Rust Library API

```rust
use cohere_transcribe_wgpu::{
    AudioInput, LoadOptions, TimestampMode, TranscribeOptions, Transcriber,
};

fn main() -> cohere_transcribe_wgpu::Result<()> {
    let mut asr = Transcriber::load(
        "cohere-transcribe-2.0-nano".as_ref(),
        LoadOptions::default(),
    )?;
    let transcript = asr.transcribe(
        AudioInput::Path("clip.wav".as_ref()),
        &TranscribeOptions::default().with_timestamps(TimestampMode::Word),
    )?;
    println!("{}", transcript.text);
    for word in transcript.words.iter().flatten() {
        println!("{:.2}s - {:.2}s  {}", word.start_s, word.end_s, word.word);
    }
    Ok(())
}
```

Engine internals (`gpu`, `gpu_kernels`, `gpu_encoder`, `gpu_decoder`, `gpu_alignment`, `cpu_*`, `alignment`, `weights`) stay hidden behind `#[cfg(feature = "internals")]` so downstream crates see only the clean public API.

## Verification & Cross-Vendor Parity

Verified on Windows 11 with `cargo test --release --features internals` (101 unit + 2 CPU integration + 2 GPU integration + 2 doc tests passing, 0 failures, `cargo clippy --all-targets --features "internals,url" -- -D warnings` clean) and `ct-verify`:

- **Nano (450M) GPU — Official `tests/samples.json` (all 14 languages, verbatim + clean)**: **56/56** exact transcripts, **1,906 / 1,906** exact 10 ms word timestamps and **1,906 / 1,906** exact 80 ms CTC timestamps (`0` mismatches).
- **2B (2.0) GPU — Official `tests/samples.json` (all 14 languages, verbatim + clean)**: **56/56** exact transcripts, **1,883 / 1,883** exact 10 ms word timestamps and **1,883 / 1,883** exact 80 ms CTC timestamps (`0` mismatches).
- **878.8 s Forced Alignment vs. Official Python JSON** (`frankenstein_02_16k.wav`, 2,647 words):
  - **Nano GPU** (`235.8×`): **2,647 / 2,647 (100.00%)** exact words & exact timestamps (`< 0.5 ms`, Start/End MAE = **`0.000 ms`**, max = `0.00 ms`).
  - **2B GPU** (`93.4×`, **3.76× faster** than Python): **2,647 / 2,647 (100.00%)** exact words, **2,646 / 2,647 (99.96%)** exact timestamps (`< 0.5 ms`, Start MAE = **`0.000 ms`**, End MAE = **`0.030 ms`**, p99 = `0.00 ms`).
- **Multilingual 180-Clip Eval (`mini_asr_data`, 9 groups — FLEURS en/zh/ja/yue/de/fr + MLS fr/de/es, 0.66 h)**:
  - **2B GPU**: **179 / 180 (99.44%)** exact match with Python (`160/160 = 100.00%` exact across all 8 supported languages; Latin mean `dWER = +0.0000`, CJK/Yue mean `dCER = -0.0014`), **48.97×** vs. Python `36.68×` (**1.34× faster**).
  - **Nano GPU**: **171 / 180 (95.00%)** exact / **174 / 180 (96.67%)** normalized-exact match with Python (Latin mean `dWER = +0.0004`, CJK/Yue mean `dCER = -0.0003`), **189.11×** vs. Python `124.84×` (**1.51× faster**).
- **Cross-vendor / cross-backend smoke test** (`15s_en.wav`, Nano): identical transcript across **Vulkan discrete (`58.7×` cold / `76.7×` warm)**, **DX12**, **Intel(R) Integrated Graphics Vulkan (`10.7×`)**, and **CPU AVX2 (`20.9×` cold / `23.1×` warm)**.
- **Windows WDDM stability**: `nvlddmkm` Event ID 153 count = **`0`** across the entire test, parity, and benchmark suite.

## Benchmarks vs HuggingFace PyTorch

Measured on the same machine (Windows 11, Intel Core Ultra 7 265K, NVIDIA P104-100 8 GB, driver 572.75) comparing `ct-bench` (pure cross-vendor WGSL / Rust CPU) against the HuggingFace `transformers` PyTorch reference (`D:\cohere-transcribe\results\FINAL_REPORT.md` & `ALIGN_USER_REPORT.md`):

### `cohere-transcribe-2.0-nano` (450M)

| Benchmark | PyTorch GPU | `wgpu` GPU (Rust) | PyTorch VRAM\* / RSS | `wgpu` VRAM† / RSS |
|---|---:|---:|---:|---:|
| Model load | `1.93 s` | `2.08 s` | `896 MB` / `776 MB` | `1,255 MiB` / **`150 MiB`** (**5.2× less RAM**) |
| `short_en` (15.0 s) | `25.49×` | **`76.74×`** (**3.01× faster**) | `953 MB` / `1,367 MB` | `1,289 MiB` / **`150 MiB`** (**9.1× less RAM**) |
| `batch_2` (45.1 s, en+zh) | `23.11×` | **`78.88×`** (**3.41× faster**) | `1,095 MB` / `1,447 MB` | `1,545 MiB` / **`150 MiB`** (**9.6× less RAM**) |
| `long_en_180s` (176.3 s) | `83.38×` | **`122.65×`** (**1.47× faster**) | `1,556 MB` / `1,538 MB` | `1,545 MiB` / **`188 MiB`** (**8.2× less RAM**) |
| `long_zh_180s` (180.0 s) | `63.30×` | **`114.29×`** (**1.81× faster**) | `1,567 MB` / `1,541 MB` | `1,545 MiB` / **`188 MiB`** (**8.2× less RAM**) |
| `878.8s` transcribe | `152.81×` | **`183.24×`** (**1.20× faster**) | `3,992 MB` / `2,532 MB` | **`2,057 MiB`** (**-48% VRAM**) / **`346 MiB`** (**7.3× less RAM**) |
| `878.8s` forced align | `219.37×` | **`258.48×`** (**1.18× faster**) | `4,934 MB` / `2,551 MB` | **`2,057 MiB`** (**-58% VRAM**) / **`381 MiB`** (**6.7× less RAM**) |
| `mini_asr_data` (180 clips) | `124.84×` | **`189.11×`** (**1.51× faster**) | — | — |

| CPU Benchmark (Nano) | PyTorch CPU | Rust CPU | PyTorch RSS | Rust CPU RSS |
|---|---:|---:|---:|---:|
| `short_en` (15.0 s) | `16.36×` | **`23.12×`** (**1.41× faster**) | `2,530 MB` | **`1,032 MiB`** (**2.5× less RAM**) |
| `long_zh_180s` (180.0 s) | `24.16×` | **`46.64×`** (**1.93× faster**, `54.8×` peak) | `5,893 MB` | **`1,205 MiB`** (**4.9× less RAM**) |

### `cohere-transcribe-2.0` (2B)

| Benchmark | PyTorch GPU | `wgpu` GPU (Rust) | PyTorch VRAM\* / RSS | `wgpu` VRAM† / RSS |
|---|---:|---:|---:|---:|
| Model load | `6.66 s` | `7.53 s` | `4,136 MB` / `847 MB` | `4,359 MiB` / **`145 MiB`** (**5.8× less RAM**) |
| `short_en` (15.0 s) | `13.12×` | **`27.20×`** (**2.07× faster**) | `4,193 MB` / `1,437 MB` | `4,617 MiB` / **`145 MiB`** (**9.9× less RAM**) |
| `batch_2` (45.1 s, en+zh) | `11.04×` | **`28.71×`** (**2.60× faster**) | `4,336 MB` / `1,518 MB` | `4,873 MiB` / **`145 MiB`** (**10.5× less RAM**) |
| `long_en_180s` (176.3 s) | `30.81×` | **`38.57×`** (**1.25× faster**) | `4,796 MB` / `1,618 MB` | `5,129 MiB` / **`190 MiB`** (**8.5× less RAM**) |
| `long_zh_180s` (180.0 s) | `27.42×` | **`36.85×`** (**1.34× faster**) | `4,808 MB` / `1,620 MB` | `5,129 MiB` / **`190 MiB`** (**8.5× less RAM**) |
| `878.8s` transcribe | `50.55×` | `48.68×` (`18.05 s`) | `7,233 MB` / `2,610 MB` | **`5,643 MiB`** (**-1.6 GB VRAM**) / **`363 MiB`** (**7.2× less RAM**) |
| `878.8s` forced align | `24.84×` (`35.38 s`) | **`93.01×`** (`9.45 s`, **3.74× faster!**) | `8,410 MB` / `3,513 MB` | **`5,643 MiB`** (**-2.8 GB VRAM**) / **`404 MiB`** (**8.7× less RAM**) |
| `mini_asr_data` (180 clips) | `36.68×` | **`48.97×`** (**1.34× faster**) | — | — |

| CPU Benchmark (2B) | PyTorch CPU | Rust CPU | PyTorch RSS | Rust CPU RSS |
|---|---:|---:|---:|---:|
| `short_en` (15.0 s) | `6.83×` | **`7.10×`** (**+4%**) | `9,007 MB` | **`4,294 MiB`** (**2.1× less RAM**) |
| `long_zh_180s` (180.0 s) | `9.71×` | **`12.57×`** (**1.29× faster**, `15.0×` peak) | `9,417 MB` | **`4,596 MiB`** (**2.0× less RAM**) |

> \* PyTorch VRAM reports `torch.cuda.max_memory_allocated()` (excludes ~250–350 MB CUDA context overhead). † `wgpu` VRAM reports full process GPU memory from `nvidia-smi` (includes Vulkan driver/context overhead).
>
> **Notes on throughput vs. memory**: Pure cross-vendor WGSL (no `SHADER_F16`, portable across Vulkan/DX12/Metal/Intel/AMD/NVIDIA) reaches **3.48–3.59 TFLOP/s** on dense BF16-packed GEMMs and **1.39 TFLOP/s** on FlashAttention-2 encoder self-attention, beating PyTorch CUDA across **all Nano benchmarks (1.18×–3.41× faster)**, **all short/batch/180s/multilingual/alignment 2B benchmarks (1.25×–3.74× faster)**, and **all Nano & 2B CPU benchmarks (1.04×–1.93× faster)** while cutting GPU host RAM by **6–10×**, long-audio VRAM by **22–58%**, and CPU RAM by **2–5×**.

## Internal Tools (`--features internals`)

```bash
# Numerical parity against checkpoint tests/samples.json or Python reference dumps
cargo run --release --features internals --bin ct-verify -- \
    samples --gpu --model /path/to/cohere-transcribe-2.0-nano

# Benchmark suite (GPU / CPU / micro-kernels)
cargo run --release --features internals --bin ct-bench -- \
    --model /path/to/cohere-transcribe-2.0-nano --backend gpu --suite all --warmup 1 --iters 2
```

## License

Apache-2.0 — see [LICENSE](LICENSE).
