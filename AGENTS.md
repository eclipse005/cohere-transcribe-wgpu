# AGENTS.md — `cohere-transcribe-wgpu`

Generic, cross-platform Rust + `wgpu` inference and forced-alignment engine for **Cohere Transcribe 2.0** (`cohere_asr_v2`, supporting both `cohere-transcribe-2.0-nano` 450M and `cohere-transcribe-2.0` 2B, plus any compatible checkpoint config).

## Core Design Rules

1. **Config-driven & generic**: Never hardcode Nano vs 2B dimensions (`hidden_size`, `num_hidden_layers`, `head_dim`, `intermediate_size`, `word_timestamp_layer`, `word_boundary_layer`, `vocab_size`, `tie_word_embeddings`, etc.). Read all geometry from `config.json`, `processor_config.json`, `generation_config.json`, and `model.safetensors`.
2. **Cross-vendor `wgpu` portability (`shader_f16` NOT required)**:
   - Do NOT require `wgpu::Features::SHADER_F16` (the local NVIDIA P104-100 reports `shader_f16 == false`).
   - Store dense GPU weights as packed **BF16** (`u32` pairs of two BF16 values) decoded losslessly to `f32` in WGSL (`bitcast<f32>(w << 16u)` and `bitcast<f32>(w & 0xFFFF0000u)`), with all norms, attention, and GEMM accumulation in `f32`.
   - Use `wgpu = "30"`, enable `wgpu::Features::PIPELINE_CACHE` when supported (persisting per-adapter/driver cache), and compile pipelines in parallel.
   - Use `DeviceSelector` ranking (`Vulkan` / `Metal` -> `Dx12` on Windows -> `Gl` fallback, avoiding stray GL `Instance` creation when native/compat tiers have a real GPU; see `D:\fluid-speech-pro-wgpu\src\gpu.rs` and `D:\qwen3-asr-wgpu\src\gpu.rs`).
3. **Windows 2s WDDM TDR Safety & Memory Discipline**:
   - Stream weights from `mmap`'d `model.safetensors` through a bounded staging buffer (`<= 64 MiB`) via `BulkUpload`, flushing with `queue.submit([]) + poll` per layer during load.
   - Submit encoder layers individually or in bounded slices with `poll` for long sequences so no GPU command buffer runs > ~200 ms.
   - Decouple resident weights from resizable activation/KV scratch; release old scratch before allocating larger scratch.
   - Process long audio chunks through the encoder in bounded micro-batches (so 2B never overflows 8 GB VRAM) and batch-decode chunks together where applicable.
   - Never run `staging.unmap()` on a failed/unmapped staging buffer retry.
4. **Pure Rust dependencies**: Prefer pure Rust crates (`wgpu 30`, `gemm 0.18`, `rayon`, `rustfft`, `hound`, `symphonia`, `safetensors`, `memmap2`, `half`, `tokenizers 0.22` with `fancy-regex` and `default-features = false`, `serde`, `serde_json`, `anyhow`, `thiserror`, `bytemuck`, `pollster`, `unicode-normalization`, `libm`, optional `reqwest` behind `url` feature) and in-tree pure Rust modules (`src/resample.rs`). Avoid adding CMake/C++ build steps unless strictly necessary.
5. **Library + CLI layout**:
   - Keep crate internals behind `#[cfg(feature = "internals")]` (like `D:\fluid-speech-pro-wgpu`) so downstream callers see a clean public API (`Transcriber`, `Processor`, `LoadOptions`, `TranscribeOptions`, `Transcript`, `AlignmentResult`, `Backend`, `DeviceSelector`).
   - Do **not** run `git add` or `git commit` inside worker sessions; leave edits uncommitted in the working tree.

## Reference Paths & Environment

- Python reference & handoff: `D:\cohere-transcribe\HANDOFF.md`, `D:\cohere-transcribe\scripts\run_checks.py`
- Models:
  - Nano: `D:\cohere-transcribe\models\cohere-transcribe-2.0-nano` (`tests\samples.json`, `tests\audio\*.wav`)
  - 2B: `D:\cohere-transcribe\models\cohere-transcribe-2.0` (`tests\samples.json`, `tests\audio\*.wav`)
- Sibling reference Rust/wgpu repos: `D:\qwen3-asr-wgpu`, `D:\fluid-speech-pro-wgpu`
- Python env for verification: `C:/Users/ADMIN/miniconda3/envs/cohere-asr-py312/python.exe` with `USE_HUB_KERNELS=NO`, `PYTHONIOENCODING=utf-8`, `PYTHONUTF8=1`
- Test audio fixtures: `D:\Qwen3-ASR\fixtures\` (`15s_en.wav`, `30s_zh.wav`, `90s_ja.wav`, `180s_en.wav`, `180s_zh.wav`), `D:\cohere-transcribe\artifacts\frankenstein_02_16k.wav`

## Build & Verification Gates

- `cargo check --all-targets --features internals`
- `cargo test --release --features internals`
- `cargo clippy --all-targets --features internals` (keep warning-free where practical)
