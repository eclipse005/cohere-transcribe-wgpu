# `cohere-transcribe-wgpu`

[简体中文](README.zh-CN.md)

A generic, pure-Rust + [`wgpu`](https://wgpu.rs/) inference and forced-alignment engine for **Cohere Transcribe 2.0** (`cohere_asr_v2`), supporting both `cohere-transcribe-2.0-nano` (450M) and `cohere-transcribe-2.0` (2B) as well as any future checkpoint with a compatible `config.json` / `processor_config.json` / `generation_config.json`.

## Highlights

- **Config-driven & generic**: No hardcoded Nano or 2B dimensions—layer counts, hidden widths, head dimensions, subsampler stages, alignment tap layers, and prompt templates are read from checkpoint metadata.
- **Cross-vendor, portable `wgpu 30` GPU backend**:
  - Runs on **Vulkan, Metal, DirectX 12, and OpenGL** across discrete and integrated GPUs (NVIDIA, AMD, Intel, Apple Silicon).
  - **Never requires `SHADER_F16`**: dense weights are stored on GPU as packed **BF16** (`u32` pairs), decoded losslessly to `f32` in WGSL with full `f32` accumulation.
  - **Dynamic adapter-limit gating**: wide shared-memory kernels (`gemm_bf16_v4` at 30 KiB, `encoder_attn_smem` at 20–32 KiB / 512 threads) are enabled only when `adapter.limits()` supports them; baseline 16 KiB / 256-invocation WebGPU devices automatically use portable fallback kernels with identical numerics.
  - **OS-tiered backend selection** (`Metal` on macOS, `Vulkan → DX12` on Windows, `Vulkan` on Linux, `GL` last without creating stray GL instances), persistent per-adapter+driver `PIPELINE_CACHE`, and parallel shader compilation.
  - **Windows 2 s WDDM TDR safety**: bounded staging uploads (`<= 64 MiB`), decoupled resident weights and resizable scratch (old scratch dropped before reallocating larger), and bounded encoder/decoder command buffers (verified `nvlddmkm` Event 153 = `0`).
- **Compact, AVX2-accelerated CPU backend**: keeps linear weights zero-copy BF16 in the `mmap`'d checkpoint (~1.0 GiB RSS for Nano, ~4.3 GiB RSS for 2B—less than half of PyTorch CPU RAM) with runtime-detected AVX2+FMA widening/GEMV and `gemm` + `rayon`.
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

Verified on Windows 11 with `cargo test --release --features internals -- --test-threads=1` (87 unit + 2 CPU integration + 2 GPU integration + 2 doc tests passing, 0 failures) and `ct-verify`:

- **Nano (450M) GPU**: **56/56** exact transcripts across all 14 languages (`tests/samples.json`, verbatim + clean), **1,906 / 1,906** exact word timestamps (`0` words off by >1 frame, `0` CTC mismatches).
- **2B (2.0) GPU**: **12/12** exact transcripts (`tests/samples.json` first 6 samples × 2 modes), **358 / 358** exact word timestamps (`0` words off by >1 frame).
- **Cross-vendor / cross-backend smoke test** (`15s_en.wav`, Nano): identical transcript across **NVIDIA Vulkan (`34.0×`)**, **DX12 (`9.0×`)**, **Intel(R) Integrated Graphics Vulkan (`8.7×`)**, and **CPU AVX2 (`13.7×` cold / `21.1×` warm)**.
- **Windows WDDM stability**: `nvlddmkm` Event ID 153 count = **`0`** across the entire test and benchmark suite (including 878.8 s audio on 2B).

## Benchmarks vs HuggingFace PyTorch

Measured on the same machine (Windows 11, Intel Core Ultra 7 265K, NVIDIA P104-100 8 GB, driver 572.75) comparing `ct-bench` (pure cross-vendor WGSL / Rust CPU) against the HuggingFace `transformers` PyTorch reference (`D:\cohere-transcribe\results\FINAL_REPORT.md` & `ALIGN_USER_REPORT.md`):

### `cohere-transcribe-2.0-nano` (450M)

| Benchmark | PyTorch GPU | `wgpu` GPU (Rust) | PyTorch VRAM\* / RSS | `wgpu` VRAM† / RSS |
|---|---:|---:|---:|---:|
| Model load | `1.93 s` | `2.07 s` | `896 MB` / `776 MB` | `1,287 MiB` / **`145 MiB`** (**5.4× less RAM**) |
| `short_en` (15.0 s) | `25.49×` | **`42.16×`** (**+65%**) | `953 MB` / `1,367 MB` | `1,289 MiB` / **`176 MiB`** (**7.8× less RAM**) |
| `batch_2` (45.1 s, en+zh) | `23.11×` | **`33.41×`** (**+45%**) | `1,095 MB` / `1,447 MB` | `1,545 MiB` / **`190 MiB`** (**7.6× less RAM**) |
| `long_en_180s` (176.3 s) | `83.38×` | `74.91×` | `1,556 MB` / `1,538 MB` | `1,801 MiB` / **`241 MiB`** (**6.4× less RAM**) |
| `long_zh_180s` (180.0 s) | `63.30×` | **`66.25×`** (**+5%**) | `1,567 MB` / `1,541 MB` | `1,801 MiB` / **`241 MiB`** (**6.4× less RAM**) |
| `878.8s` transcribe | `152.81×` | `119.68×` | `3,992 MB` / `2,532 MB` | **`2,315 MiB`** (**-42% VRAM**) / **`393 MiB`** (**6.4× less RAM**) |
| `878.8s` forced align | `219.37×` | `147.26×` | `4,934 MB` / `2,551 MB` | **`2,571 MiB`** (**-48% VRAM**) / **`960 MiB`** (**2.7× less RAM**) |

| CPU Benchmark (Nano) | PyTorch CPU | Rust CPU | PyTorch RSS | Rust CPU RSS |
|---|---:|---:|---:|---:|
| `short_en` (15.0 s) | `16.36×` | **`21.12×`** (**+29%**) | `2,530 MB` | **`1,017 MiB`** (**2.5× less RAM**) |
| `long_zh_180s` (180.0 s) | `24.16×` | `23.89×` | `5,893 MB` | **`1,187 MiB`** (**5.0× less RAM**) |

### `cohere-transcribe-2.0` (2B)

| Benchmark | PyTorch GPU | `wgpu` GPU (Rust) | PyTorch VRAM\* / RSS | `wgpu` VRAM† / RSS |
|---|---:|---:|---:|---:|
| Model load | `6.66 s` | **`6.31 s`** (**-5%**) | `4,136 MB` / `847 MB` | `4,359 MiB` / **`147 MiB`** (**5.8× less RAM**) |
| `short_en` (15.0 s) | `13.12×` | **`16.82×`** (**+28%**) | `4,193 MB` / `1,437 MB` | `4,617 MiB` / **`185 MiB`** (**7.8× less RAM**) |
| `batch_2` (45.1 s, en+zh) | `11.04×` | **`14.05×`** (**+27%**) | `4,336 MB` / `1,518 MB` | `4,873 MiB` / **`202 MiB`** (**7.5× less RAM**) |
| `long_en_180s` (176.3 s) | `30.81×` | `26.27×` | `4,796 MB` / `1,618 MB` | `5,129 MiB` / **`253 MiB`** (**6.4× less RAM**) |
| `long_zh_180s` (180.0 s) | `27.42×` | `24.22×` | `4,808 MB` / `1,620 MB` | `5,385 MiB` / **`253 MiB`** (**6.4× less RAM**) |
| `878.8s` transcribe | `50.55×` | `32.23×` | `7,233 MB` / `2,610 MB` | **`5,901 MiB`** (**-1.3 GB VRAM**) / **`422 MiB`** (**6.2× less RAM**) |
| `878.8s` forced align | `24.84×` (`35.38 s`) | **`70.69×`** (`12.43 s`, **2.85× faster!**) | `8,410 MB` / `3,513 MB` | **`5,901 MiB`** (**-2.5 GB VRAM**) / **`997 MiB`** (**3.5× less RAM**) |

| CPU Benchmark (2B) | PyTorch CPU | Rust CPU | PyTorch RSS | Rust CPU RSS |
|---|---:|---:|---:|---:|
| `short_en` (15.0 s) | `6.83×` | **`7.29×`** (**+7%**) | `9,007 MB` | **`4,290 MiB`** (**2.1× less RAM**) |
| `long_zh_180s` (180.0 s) | `9.71×` | `7.65×` | `9,417 MB` | **`4,546 MiB`** (**2.1× less RAM**) |

> \* PyTorch VRAM reports `torch.cuda.max_memory_allocated()` (excludes ~250–350 MB CUDA context overhead). † `wgpu` VRAM reports full process GPU memory from `nvidia-smi` (includes Vulkan driver/context overhead).
>
> **Notes on throughput vs. memory**: Pure cross-vendor WGSL without `SHADER_F16` reaches ~3.0 TFLOP/s on dense BF16-packed GEMMs (vs. ~5–6 TFLOP/s native vendor-tuned cuBLAS SGEMM on long batched sequences), while eliminating Python/CUDA runtime overhead (5–8× lower GPU host RAM, 20–48% lower long-audio VRAM, +27% to +65% faster short/batch GPU latency, and **2.85× faster** 2B long-audio forced alignment thanks to early-exit encoding and im2col-GEMM alignment heads).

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
