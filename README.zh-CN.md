# Cohere Transcribe wgpu

**基于 wgpu 的 Cohere Transcribe 2.0（Nano 450M & 2B）语音识别与强制对齐引擎（Rust 实现）。**

[![GitHub stars](https://img.shields.io/github/stars/eclipse005/cohere-transcribe-wgpu?style=flat-square&logo=github&color=f59e0b)](https://github.com/eclipse005/cohere-transcribe-wgpu/stargazers) [![GitHub forks](https://img.shields.io/github/forks/eclipse005/cohere-transcribe-wgpu?style=flat-square&logo=github)](https://github.com/eclipse005/cohere-transcribe-wgpu/network/members) [![Build](https://img.shields.io/github/actions/workflow/status/eclipse005/cohere-transcribe-wgpu/build.yml?branch=master&style=flat-square&label=build)](https://github.com/eclipse005/cohere-transcribe-wgpu/actions/workflows/build.yml) [![License](https://img.shields.io/github/license/eclipse005/cohere-transcribe-wgpu?style=flat-square&color=16a34a)](LICENSE)

[![Windows](https://img.shields.io/badge/Windows-x64-0078D6?style=flat-square&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0iI2ZmZiI%2BPHBhdGggZD0iTTAsMEgxMS4zNzdWMTEuMzcySDBaTTEyLjYyMywwSDI0VjExLjM3MkgxMi42MjNaTTAsMTIuNjIzSDExLjM3N1YyNEgwWm0xMi42MjMsMEgyNFYyNEgxMi42MjMiLz48L3N2Zz4%3D)](#安装) [![macOS](https://img.shields.io/badge/macOS-Apple%20Silicon-111111?style=flat-square&logo=apple&logoColor=white)](#安装) [![Linux](https://img.shields.io/badge/Linux-x86__64-FCC624?style=flat-square&logo=linux&logoColor=111111)](#安装)

[English](README.md) · **简体中文**

[Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)（`cohere_asr_v2`，同时支持 `cohere-transcribe-2.0-nano` 450M 与 `cohere-transcribe-2.0` 2B）的轻量级跨平台 Rust 实现，使用 [wgpu](https://github.com/gfx-rs/wgpu) 进行 GPU 加速。

目标很简单：直接从官方 Hugging Face `safetensors` 权重目录**在本地原生运行** Cohere Transcribe 2.0——完整对齐转写、双时间戳与独立强制对齐特性，不依赖 Python、无需转换权重，也不依赖特定厂商的 GPU 运行时。

### 特性

* 🦀 纯 Rust
* 🎮 wgpu GPU 加速（Vulkan / D3D12 / Metal / OpenGL 兜底）—— **不依赖 `SHADER_F16`**
* 🌍 跨厂商通用 WGSL 计算着色器（NVIDIA / AMD / Intel / Apple Silicon，按 `adapter.limits()` 自适应至 16 KiB 基础 WebGPU 适配器）
* 🖥️ Windows / macOS / Linux
* ⚡ 高速零拷贝 `mmap` BF16 CPU 后端（AVX2 + 标量回退，比 PyTorch CPU 省 2–5× 内存）
* 📦 完全配置驱动、模型无关：几何参数直接从 `config.json`、`processor_config.json`、`generation_config.json` 与 `model.safetensors` 读取
* 🎙️ 全部 14 种语言（`ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh`）+ 自动语种检测（`<|unklang|>`）
* ✨ 同时支持 `verbatim`（逐字）与 `clean`（规整）双输出模式
* 🎯 单条与多语种混合批处理、贪心解码以及与 HuggingFace 对齐的束搜索（`--beams >= 2`），内置 GPU/CPU 原生重复循环拦截（`RepetitionGuard`）
* 📏 基于能量的长音频自动分段（`audio_chunk_index`）与流式微批推理，显存可控
* ⏱️ 两种词级时间戳：**10 ms** 词边界精修（`10ms`）与 **80 ms** CTC（`80ms`）；纯转录默认关闭以获最高吞吐，并内置超帧容量重复串折叠与前缀兜底恢复
* 🧲 独立强制对齐（`align`）：Encoder 在 `max(word_timestamp_layer, word_boundary_layer)` 早退（2B 从 48 层减半至 25 层）且完全跳过 Decoder
* 🔊 丰富音频输入：WAV / MP3 / FLAC / OGG / MP4 文件、内存 PCM（16 kHz 或自动重采样）、原始字节流及可选 HTTP(S) URL（`--features url`）
* 🧩 CLI（`cohere-transcribe`）+ 简洁 Rust 库 API（`Transcriber`、`Processor`、`LoadOptions`、`TranscribeOptions`）

### 安装

作为 Cargo 依赖：

```toml
[dependencies]
cohere-transcribe-wgpu = { git = "https://github.com/eclipse005/cohere-transcribe-wgpu.git" }
```

或从源码构建 CLI：

```bash
git clone https://github.com/eclipse005/cohere-transcribe-wgpu.git
cd cohere-transcribe-wgpu
cargo build --release        # target/release/cohere-transcribe
```

| Feature | 说明 |
|---------|------|
| `url` | 开启基于 `reqwest` 的 HTTP(S) 音频 URL 输入支持。默认关闭 |
| `internals` | 暴露内部编码器/解码器/内核模块并构建开发者校验与基准工具（`ct-verify`、`ct-bench`）。默认关闭 |

### 模型下载

权重**不在**本仓库内。请从 Hugging Face 下载官方 checkpoint 目录，无需任何转换，直接通过 `--model` 传入即可：

- [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)（450M）
- [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)（2B）

```bash
hf download CohereLabs/cohere-transcribe-2.0-nano --local-dir ./models/cohere-transcribe-2.0-nano
hf download CohereLabs/cohere-transcribe-2.0 --local-dir ./models/cohere-transcribe-2.0
```

### 快速上手

```bash
# 列出当前可用 GPU 设备
cohere-transcribe devices

# 纯转录（自动选 GPU，无 GPU 自动回退 CPU，默认不计算时间戳）
cohere-transcribe transcribe --model ./models/cohere-transcribe-2.0-nano ./audio.wav

# 开启 10 ms 词级时间戳、clean 模式与分阶段耗时
cohere-transcribe transcribe --model ./models/cohere-transcribe-2.0-nano \
  --language en --mode clean --timestamps 10ms --timings ./audio.wav

# 多语种混合批处理并输出结构化 JSON
cohere-transcribe batch --model ./models/cohere-transcribe-2.0 \
  --languages en,zh --json ./clip_en.wav ./clip_zh.wav

# 独立强制对齐（早退编码器，完全跳过解码器）
cohere-transcribe align --model ./models/cohere-transcribe-2.0 \
  --language zh --timestamps 10ms --text-file ./transcript.txt ./long.wav

# 手动指定后端或设备
cohere-transcribe transcribe --model ./models/cohere-transcribe-2.0-nano --device dx12 ./audio.wav
cohere-transcribe transcribe --model ./models/cohere-transcribe-2.0-nano --backend cpu ./audio.wav
```

#### CLI 参数

| 参数 | 说明 |
|------|------|
| `--model <dir>` | Hugging Face checkpoint 目录 |
| `--language <code>` | 语言代码（`ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh`）或 `auto` |
| `--languages <a,b,...>` | `batch` 模式逐条音频指定语言 |
| `--mode verbatim\|clean` | 输出模式（默认 `verbatim`） |
| `--timestamps none\|10ms\|80ms` | 时间戳模式（`transcribe`/`batch` 默认 `none`，`align` 默认 `10ms`） |
| `--beams <N>` | 贪心（`1`，默认）或 HuggingFace 对齐束搜索（`>= 2`） |
| `--no-repetition-guard` | 关闭内置重复/周期循环保护，回退到原始无保护解码 |
| `--backend auto\|gpu\|cpu` | 执行后端（默认 `auto`） |
| `--device <selector>` | `vulkan`、`dx12`、`metal`、`gl`、设备序号（`0`、`1`）或设备名子串 |
| `--channel average\|N` | 多声道选择策略（默认 `average`；内部自动重采样到 16 kHz） |
| `--json` | 输出结构化 JSON（`text`、`chunk_texts`、`words`、`timings`） |
| `--timings` | 向 stderr 输出分阶段耗时（`preprocess`、`encode`、`decode`、`align`、`total`、`RTFx`） |

### Rust 库

```rust
use cohere_transcribe_wgpu::{
    AudioInput, LoadOptions, TimestampMode, TranscribeOptions, Transcriber,
};

let mut asr = Transcriber::load(
    "models/cohere-transcribe-2.0-nano".as_ref(),
    LoadOptions::default(),
)?;

// 纯转录（默认 TimestampMode::None）
let out = asr.transcribe(AudioInput::Path("audio.wav".as_ref()), &TranscribeOptions::default())?;
println!("{}", out.text);

// 开启 10 ms 词级时间戳
let timed = asr.transcribe(
    AudioInput::Path("audio.wav".as_ref()),
    &TranscribeOptions::default().with_timestamps(TimestampMode::Word),
)?;
for word in timed.words.iter().flatten() {
    println!("{:6.2} {:6.2}  {}", word.start_s, word.end_s, word.word);
}
```

权重在 `Transcriber::load` 时通过受限暂存窗口（`<= 64 MiB`）流式上传并常驻显存/内存，后续跨时长推理仅按需调整 scratch 缓冲而不重载权重。所有引擎内部模块均隐藏在 `#[cfg(feature = "internals")]` 之后。

### 基准测试对比（对比 HuggingFace PyTorch）

测试环境：同一台 Windows 11 主机（Intel Core Ultra 7 265K、NVIDIA P104-100 8 GB、驱动 572.75），对比纯跨厂商 WGSL / Rust CPU 与官方 HuggingFace `transformers`（`cohere_asr_v2`）PyTorch 基线：

#### `cohere-transcribe-2.0-nano` (450M)

| 测试项 | PyTorch GPU | `wgpu` GPU (Rust) | PyTorch 显存\* / 内存 | `wgpu` 显存† / 内存 |
|---|---:|---:|---:|---:|
| 模型加载 | `1.93 s` | `2.08 s` | `896 MB` / `776 MB` | `1,287 MiB` / **`150 MiB`**（**内存降 5.2×**） |
| `short_en` (15.0 s) | `25.49×` | **`83.06×`**（**快 3.26×**） | `953 MB` / `1,367 MB` | `1,289 MiB` / **`150 MiB`**（**内存降 9.1×**） |
| `batch_2` (45.1 s, 中英混批) | `23.11×` | **`83.08×`**（**快 3.59×**） | `1,095 MB` / `1,447 MB` | `1,545 MiB` / **`150 MiB`**（**内存降 9.6×**） |
| `long_en_180s` (176.3 s) | `83.38×` | **`142.11×`**（**快 1.70×**） | `1,556 MB` / `1,538 MB` | `1,545 MiB` / **`191 MiB`**（**内存降 8.1×**） |
| `long_zh_180s` (180.0 s) | `63.30×` | **`130.23×`**（**快 2.06×**） | `1,567 MB` / `1,541 MB` | `1,545 MiB` / **`191 MiB`**（**内存降 8.1×**） |
| `878.8s` 长音频转写 | `152.81×` | **`209.07×`**（**快 1.37×**） | `3,992 MB` / `2,532 MB` | **`2,057 MiB`**（**显存省 48%**）/ **`347 MiB`**（**内存降 7.3×**） |
| `878.8s` 独立强制对齐 | `219.37×` | **`295.65×`**（**快 1.35×**） | `4,934 MB` / `2,551 MB` | **`2,057 MiB`**（**显存省 58%**）/ **`385 MiB`**（**内存降 6.6×**） |
| `mini_asr_data`（180 条） | `124.84×` | **`205.07×`**（**快 1.64×**） | — | — |

| CPU 测试项（Nano） | PyTorch CPU | Rust CPU | PyTorch 内存 | Rust CPU 内存 |
|---|---:|---:|---:|---:|
| `short_en` (15.0 s) | `16.36×` | **`23.12×`**（**快 1.41×**） | `2,530 MB` | **`1,032 MiB`**（**省 2.5×**） |
| `long_zh_180s` (180.0 s) | `24.16×` | **`46.64×`**（**快 1.93×**，峰值 `54.8×`） | `5,893 MB` | **`1,205 MiB`**（**省 4.9×**） |

#### `cohere-transcribe-2.0` (2B)

| 测试项 | PyTorch GPU | `wgpu` GPU (Rust) | PyTorch 显存\* / 内存 | `wgpu` 显存† / 内存 |
|---|---:|---:|---:|---:|
| 模型加载 | `6.66 s` | `7.52 s` | `4,136 MB` / `847 MB` | `4,359 MiB` / **`152 MiB`**（**内存降 5.6×**） |
| `short_en` (15.0 s) | `13.12×` | **`30.94×`**（**快 2.36×**） | `4,193 MB` / `1,437 MB` | `4,617 MiB` / **`152 MiB`**（**内存降 9.5×**） |
| `batch_2` (45.1 s, 中英混批) | `11.04×` | **`32.35×`**（**快 2.93×**） | `4,336 MB` / `1,518 MB` | `4,873 MiB` / **`152 MiB`**（**内存降 10.0×**） |
| `long_en_180s` (176.3 s) | `30.81×` | **`44.85×`**（**快 1.46×**） | `4,796 MB` / `1,618 MB` | `5,129 MiB` / **`194 MiB`**（**内存降 8.3×**） |
| `long_zh_180s` (180.0 s) | `27.42×` | **`42.45×`**（**快 1.55×**） | `4,808 MB` / `1,620 MB` | `5,129 MiB` / **`194 MiB`**（**内存降 8.4×**） |
| `878.8s` 长音频转写 | `50.55×` | **`57.05×`**（**快 1.13×**） | `7,233 MB` / `2,610 MB` | **`5,643 MiB`**（**显存省 1.6 GB**）/ **`385 MiB`**（**内存降 6.8×**） |
| `878.8s` 独立强制对齐 | `24.84×` | **`111.10×`**（**快 4.47×**） | `8,410 MB` / `3,513 MB` | **`5,643 MiB`**（**显存省 2.8 GB**）/ **`411 MiB`**（**内存降 8.5×**） |
| `mini_asr_data`（180 条） | `36.68×` | **`57.05×`**（**快 1.56×**） | — | — |

| CPU 测试项（2B） | PyTorch CPU | Rust CPU | PyTorch 内存 | Rust CPU 内存 |
|---|---:|---:|---:|---:|
| `short_en` (15.0 s) | `6.83×` | **`7.10×`**（**+4%**） | `9,007 MB` | **`4,294 MiB`**（**省 2.1×**） |
| `long_zh_180s` (180.0 s) | `9.71×` | **`12.57×`**（**快 1.29×**，峰值 `15.0×`） | `9,417 MB` | **`4,596 MiB`**（**省 2.0×**） |

> \* PyTorch 显存口径为 `torch.cuda.max_memory_allocated()`（不含约 250–350 MB CUDA 上下文开销）；† `wgpu` 显存口径为 `nvidia-smi` 实测完整进程显存占用（含 Vulkan 驱动/上下文开销）。

### 精度校验与跨厂商实测

* **官方 `tests/samples.json`（全量 14 语种 × `verbatim` & `clean`，各 56 项）**：
  * **Nano (450M) GPU**：**56/56 逐字完全一致**，**1,906 / 1,906** 词级 10 ms 时间戳零误差，**1,906 / 1,906** 80 ms CTC 时间戳零误差。
  * **2B (2.0) GPU**：**56/56 逐字完全一致**，**1,883 / 1,883** 词级 10 ms 时间戳零误差，**1,883 / 1,883** 80 ms CTC 时间戳零误差。
* **878.8 s 独立强制对齐逐词比对（对比官方 Python JSON，共 2,647 词）**：
  * **Nano GPU**：**2,647 / 2,647（100.00%）** 词文本与起止时间戳完全一致（Start/End MAE = `0.000 ms`）。
  * **2B GPU**：**2,647 / 2,647（100.00%）** 词文本一致，**2,646 / 2,647（99.96%）** 时间戳 `< 0.5 ms` 一致（Start MAE = `0.000 ms`，End MAE = `0.030 ms`）。
* **多语言 180 条公开集对拍（9 组：FLEURS en/zh/ja/yue/de/fr + MLS fr/de/es，共 0.66 小时）**：
  * **2B GPU**：**179 / 180（99.44%）** 与 Python 逐字一致（8 个支持语种 **160/160 全 100.00%** 精确，`Latin dWER = +0.0000`，`CJK/Yue dCER = -0.0014`）。
  * **Nano GPU**：**171 / 180（95.00%）** 逐字一致 / **174 / 180（96.67%）** 归一化一致（`Latin dWER = +0.0004`，`CJK/Yue dCER = -0.0003`）。
* **跨厂商 / 跨后端一致性实测**（Nano，`15s_en.wav`）：Vulkan 独显、DirectX 12、Intel(R) 核显 Vulkan 与 CPU AVX2 输出文本 **100% 一致**。纯跨厂商 WGSL GEMM 在不依赖 `SHADER_F16` 或任何厂商扩展的前提下可达 **4.25 TFLOP/s**（Vulkan）、**4.10 TFLOP/s**（DX12）与 **1.22 TFLOP/s**（Intel 核显）。

### 为什么选择 wgpu？

本项目不依赖 CUDA、ROCm 或其他厂商专属运行时，而是采用 **wgpu** 作为跨平台统一 GPU 抽象（Vulkan、D3D12、Metal、OpenGL）。稠密权重以 packed BF16（`u32` 成对打包）驻留显存并在 WGSL 中无损解码为 `f32` 计算；解码器 KV 缓存使用核心 WGSL `pack2x16float` / `unpack2x16float`（标准 IEEE-754 FP16 存储，零扩展依赖）；所有着色器均按 `adapter.limits()` 自动选档至 16 KiB 基础 WebGPU 适配器，并在无 GPU 时无缝回退到零拷贝 `mmap` BF16 CPU 后端。

### 相关项目

* [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) 与 [Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) — 官方模型发布页
* [wgpu](https://github.com/gfx-rs/wgpu)
* [fluid-speech-pro-wgpu](https://github.com/eclipse005/fluid-speech-pro-wgpu) — 基于 wgpu 的 Fluid Speech Pro（Parakeet TDT 0.63B）Rust 实现
* [qwen3-asr-wgpu](https://github.com/eclipse005/qwen3-asr-wgpu) — 基于 wgpu 的 Qwen3-ASR Rust 实现
* [qwen3-aligner-wgpu](https://github.com/eclipse005/qwen3-aligner-wgpu) — 基于 wgpu 的词级强制对齐 Rust 实现

### 开源协议

本实现采用 Apache-2.0 协议（详见 [LICENSE](LICENSE)），模型权重仍遵循 Cohere Labs 原上游许可协议。

本仓库为**独立的 Rust 推理实现**，用于加载和运行官方发布的 Cohere Transcribe 2.0 权重——并非 Cohere 官方发布，与原作者无从属关系。
