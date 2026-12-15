# Cohere Transcribe wgpu

**基于 wgpu 的 Cohere Transcribe 2.0 语音识别与强制对齐（Rust 实现）。**

[![GitHub stars](https://img.shields.io/github/stars/eclipse005/cohere-transcribe-wgpu?style=flat-square&logo=github&color=f59e0b)](https://github.com/eclipse005/cohere-transcribe-wgpu/stargazers) [![GitHub forks](https://img.shields.io/github/forks/eclipse005/cohere-transcribe-wgpu?style=flat-square&logo=github)](https://github.com/eclipse005/cohere-transcribe-wgpu/network/members) [![Build](https://img.shields.io/github/actions/workflow/status/eclipse005/cohere-transcribe-wgpu/build.yml?branch=master&style=flat-square&label=build)](https://github.com/eclipse005/cohere-transcribe-wgpu/actions/workflows/build.yml) [![License](https://img.shields.io/github/license/eclipse005/cohere-transcribe-wgpu?style=flat-square&color=16a34a)](LICENSE)

[![Windows](https://img.shields.io/badge/Windows-x64-0078D6?style=flat-square&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0iI2ZmZiI%2BPHBhdGggZD0iTTAsMEgxMS4zNzdWMTEuMzcySDBaTTEyLjYyMywwSDI0VjExLjM3MkgxMi42MjNaTTAsMTIuNjIzSDExLjM3N1YyNEgwWm0xMi42MjMsMEgyNFYyNEgxMi42MjMiLz48L3N2Zz4%3D)](#安装) [![macOS](https://img.shields.io/badge/macOS-Apple%20Silicon-111111?style=flat-square&logo=apple&logoColor=white)](#安装) [![Linux](https://img.shields.io/badge/Linux-x86__64-FCC624?style=flat-square&logo=linux&logoColor=111111)](#安装)

[English](README.md) · **简体中文**

[Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) 的轻量级跨平台 Rust 实现，使用 [wgpu](https://github.com/gfx-rs/wgpu) 进行 GPU 加速。

目标很简单：让 Cohere Transcribe 2.0 **在本地原生运行**，不依赖 Python，也不依赖特定厂商的 GPU 运行时。

### 特性

* 🦀 纯 Rust
* 🎮 wgpu GPU 加速
* 🌍 跨平台 GPU 支持
* 🖥️ Windows / macOS / Linux
* ⚡ CPU 回退
* 📦 离线本地推理
* 🎙️ Cohere Transcribe 2.0 Nano（450M）/ 2B
* 📏 强制对齐与词级时间戳
* 🧩 CLI + Rust 库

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
| `gpu-quant` | 默认开启，同时启用 `cpu-quant`；同一份打包权重可在 CPU 和 GPU 上使用 |
| `cpu-quant` | 配合 `--no-default-features` 可只启用 CPU 量化；单独使用 `--no-default-features` 则仅支持浮点模型 |
| `url` | 让 CLI 可以直接读取 HTTP(S) 音频链接。默认关闭 |
| `internals` | 同时构建开发者工具 `ct-bench` 与 `ct-verify`。默认关闭 |

### 模型下载

权重**不在**本仓库内。请从 Hugging Face 下载检查点（版权归原作者），下载得到的目录直接作为 `--model` 传入：

- [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)（450M）
- [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)（2B）

### 量化模型（可选）

标准构建和 `Transcriber::load` 自动识别 Nano、2B 的官方浮点版和 v2 量化版，无需指定精度。CPU 和 GPU 共用同一目录，请保留 `ct-cpu-packed.json`、权重、配置和分词器。旧逐行 I8 格式不再支持，请从原始浮点模型重新打包。

```bash
cohere-transcribe pack-model --model ./original --output ./packed --quant w8  # 已有量化模型可跳过
cohere-transcribe transcribe --model ./packed --backend cpu ./audio.wav
cohere-transcribe transcribe --model ./packed --backend gpu ./audio.wav
```

### 快速上手

```bash
cohere-transcribe transcribe --model ./cohere-transcribe-2.0-nano ./audio.wav
cohere-transcribe transcribe --model ./cohere-transcribe-2.0-nano --language en --timestamps 10ms ./audio.wav
cohere-transcribe batch      --model ./cohere-transcribe-2.0 --languages en,zh ./en.wav ./zh.wav
cohere-transcribe align      --model ./cohere-transcribe-2.0 --text-file ./transcript.txt ./audio.wav
cohere-transcribe devices
```

`transcribe` 转写单个文件，`batch` 一次转写多个文件，`align` 把已知文本的每个词放到音频时间线上，而不是重新转写。音频可以是 WAV、MP3、FLAC、OGG 或 MP4；任意采样率都会在内部自动重采样到 16 kHz。

| 参数 | 说明 |
|------|------|
| `--model <dir>` | 模型目录 |
| `--language <code>` | 语言，如 `en`、`zh`；不填则自动识别（`auto`） |
| `--languages <a,b,...>` | 每条音频一个语言，仅 `batch` 使用 |
| `--mode <verbatim\|clean>` | 转写文本格式，默认 `verbatim` |
| `--timestamps <none\|10ms\|80ms>` | 词级时间戳；`transcribe` / `batch` 默认关闭 |
| `--beams <n>` | 束搜索宽度，默认 `1`（贪心） |
| `--no-repetition-guard` | 关闭内置的重复/循环解码保护 |
| `--channel <average\|N>` | 多声道音频选择，默认 `average`；也支持 `[0,2]` |
| `--backend <auto\|gpu\|cpu>` | `auto`（默认）有 GPU 就用 GPU，否则用 CPU |
| `--device <selector>` | `vulkan` / `dx12` / `metal` / `gl`、适配器序号，或设备名子串 |
| `--json`、`--timings` | 输出结构化 JSON；打印分阶段耗时 |

### 作为库使用

```rust
use cohere_transcribe_wgpu::{AudioInput, LoadOptions, TranscribeOptions, Transcriber};

let mut asr = Transcriber::load("cohere-transcribe-2.0-nano".as_ref(), LoadOptions::default())?;
let out = asr.transcribe(AudioInput::Path("audio.wav".as_ref()), &TranscribeOptions::default())?;
println!("{}", out.text);
```

模型只需加载一次，之后可反复调用。此外还提供：

* 词级时间戳 —— `TranscribeOptions::default().with_timestamps(TimestampMode::Word)` 让每个词带上起止时间
* 强制对齐 —— `asr.align(...)` 把已知文本放到音频上，逐词返回起止时间，不做转写
* 设备查询 —— `cohere-transcribe devices` 列出本机找到的 GPU 适配器

完整 API 见 `cargo doc`。

### 为什么选择 wgpu？

本项目不依赖 CUDA、ROCm 或其他特定厂商的运行时，而是以 **wgpu** 作为统一的 GPU 抽象层。

这使得同一套 Rust 运行时可以覆盖不同平台与不同显卡厂商；没有可用 GPU 时则回退到 CPU。

### 项目状态

🚧 **积极开发中**

性能与硬件兼容性仍在不同显卡上持续优化与测试。

### 相关项目

* [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) —— 官方模型发布页
* [wgpu](https://github.com/gfx-rs/wgpu)
* [qwen3-asr-wgpu](https://github.com/eclipse005/qwen3-asr-wgpu) —— 基于 wgpu 的 Qwen3-ASR Rust 实现
* [fluid-speech-pro-wgpu](https://github.com/eclipse005/fluid-speech-pro-wgpu) —— 基于 wgpu 的 Fluid Speech Pro Rust 实现
* [qwen3-aligner-wgpu](https://github.com/eclipse005/qwen3-aligner-wgpu) —— 词级时间戳（强制对齐）

### 许可证

Apache-2.0。

本仓库是**独立的 Rust 推理实现**，用于加载并运行官方发布的 Cohere Transcribe 2.0 权重，并非 Cohere 官方发行版，与原作者无隶属关系。模型权重版权归原作者所有。
