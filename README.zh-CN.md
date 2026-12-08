# `cohere-transcribe-wgpu`

[English](README.md)

面向 **Cohere Transcribe 2.0**（`cohere_asr_v2`）的通用、纯 Rust + [`wgpu`](https://wgpu.rs/) 推理与强制对齐引擎，完整支持 `cohere-transcribe-2.0-nano`（450M）、`cohere-transcribe-2.0`（2B）及任意兼容 `config.json` / `processor_config.json` / `generation_config.json` 的新 checkpoint。

## 核心特性

- **完全配置驱动、模型无关**：绝不写死 Nano / 2B 维度；层数、隐藏维度、注意力头数与 `head_dim`、下采样阶段、对齐抽头层、Prompt 模板均从 checkpoint 配置文件读取。
- **跨厂商通用 `wgpu 30` GPU 后端**：
  - 跨平台支持 **Vulkan / Metal / DirectX 12 / OpenGL**，兼容 NVIDIA、AMD、Intel、Apple Silicon 独显与核显。
  - **不依赖 `SHADER_F16`**：稠密权重以紧凑的 **packed BF16**（`u32` 成对打包）驻留显存，在 WGSL 中无损解码为 `f32` 并全程使用 `f32` 累加计算；解码器 KV 缓存使用核心 WGSL `pack2x16float` / `unpack2x16float`（标准 IEEE-754 FP16 存储、`f32` 注意力累加，零扩展依赖）。
  - **按 `adapter.limits()` 动态能力门控**：通用 k-major `128×128×16` GEMM（`k128` 16.5 KiB / `k128-tight` 16.0 KiB / `small` 10 KiB，含 `vec4` 合并写回 epilogue）与 FlashAttention-2 编码器自注意力（`BQ=64/32/16`、XOR-swizzle `vec4`、跨厂商 `SubgroupMode::{Xor32, Generic, None}`，无 `enable subgroups;`）按设备上限自动选档，基础 16 KiB / 256 线程 WebGPU 适配器自动回退到数值完全一致的通用 kernel，无任何单卡或厂商特判。
  - **分 OS 梯队后端探测**（macOS 优先 Metal，Windows 优先 Vulkan → DX12，Linux 优先 Vulkan，GL 兜底且不创建多余 GL `Instance`）、持久化按设备+驱动隔离的 `PIPELINE_CACHE` 与多线程并行编译。
  - **Windows 2 秒 WDDM TDR 安全**：权重上传走受限暂存窗口（`<= 64 MiB`），常驻权重与可变激活/KV scratch 解耦（扩容前先释放旧缓冲），长度分桶微批编码、单 Pass 流水线解码与 GPU 端紧凑 CTC log-softmax 收集（全程 `nvlddmkm` Event 153 = `0`）。
- **高速低内存 AVX2 CPU 后端**：线性层权重零拷贝以 BF16 形式保留在 `mmap` 映射的 safetensors 中（Nano 约 1.0–1.2 GiB RSS、2B 约 4.3–4.6 GiB RSS，比 PyTorch CPU 省 2–5× 内存），结合并行 slab 扩宽 `gemm`、多槽位 AVX2 BF16 GEMV、多 chunk 打包 Conformer 编码与零拷贝 head-major KV 真批处理解码。
- **与 HuggingFace `transformers`（`cohere_asr_v2`）全功能对齐**：
  - 全部 14 种语言（`ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh`）+ 自动语种检测（`<|unklang|>`）
  - `verbatim` / `clean` 双输出模式
  - 单条与多语种混合 Batch 推理、贪心解码与 HF 对齐的 Beam Search（`num_beams >= 2`）
  - 基于能量的长音频分块（`audio_chunk_index`）与流式微批推理
  - **10 ms** 词边界时间戳（`TimestampMode::Word`）与 **80 ms** CTC 时间戳（`TimestampMode::Ctc`）
  - **独立强制对齐**（`Transcriber::align`）：Encoder 在 `max(word_timestamp_layer, word_boundary_layer)` 处早退（2B 从 48 层减半至 25 层）且完全跳过 Decoder
  - 支持 16 kHz 内存数组、任意采样率数组（自动重采样）、多格式音频文件（WAV/MP3/FLAC/OGG/MP4）、原始字节流及可选 HTTP(S) URL（`--features url`）
  - 三步式 `Processor` API，含 `render_prompt`（`tokenize=False`）

## 快速开始

### 编译

```bash
# 编译公开库与 `cohere-transcribe` 命令行工具
cargo build --release

# 开启 HTTP(S) 音频 URL 输入支持
cargo build --release --features url

# 额外编译内部精度验证（ct-verify）与基准测试（ct-bench）工具
cargo build --release --features internals
```

### 命令行工具（`cohere-transcribe`）

```bash
# 列出当前可用 GPU 设备
cohere-transcribe devices

# 转写并输出 10 ms 词级时间戳与分阶段耗时（自动选 GPU，无 GPU 时回退 CPU）
cohere-transcribe transcribe --model /path/to/cohere-transcribe-2.0-nano \
    --language en --timestamps 10ms --timings audio.wav

# 多语种混合批处理转写
cohere-transcribe batch --model /path/to/cohere-transcribe-2.0 \
    --languages en,zh --json clip_en.wav clip_zh.wav

# 独立强制对齐（早退编码器，不运行解码器）
cohere-transcribe align --model /path/to/cohere-transcribe-2.0 \
    --language zh --timestamps 10ms --text-file transcript.txt long_audio.wav

# 手动指定后端或设备（vulkan / dx12 / metal / gl / 序号 / 设备名子串）
cohere-transcribe transcribe --model /path/to/model --device dx12 audio.wav
cohere-transcribe transcribe --model /path/to/model --device 1 audio.wav
cohere-transcribe transcribe --model /path/to/model --backend cpu audio.wav
```

### Rust 库调用示例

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

所有引擎内部模块（`gpu`, `gpu_kernels`, `gpu_encoder`, `gpu_decoder`, `gpu_alignment`, `cpu_*`, `alignment`, `weights`）均隐藏在 `#[cfg(feature = "internals")]` 之后，下游仅看到简洁的公开 API。

## 精度校验与跨厂商实测

在 Windows 11 上通过 `cargo test --release --features internals`（100 项单元测试 + 2 项 CPU 集成测试 + 2 项 GPU 集成测试 + 2 项文档测试全部通过，0 失败；`cargo clippy --all-targets --features "internals,url" -- -D warnings` 0 警告）与 `ct-verify` 验证：

- **Nano (450M) GPU — 官方 `tests/samples.json`（全量 14 语种 × verbatim/clean 共 56 项）**：**56/56 逐字完全一致**，**1,906 / 1,906** 词级 10 ms 时间戳零误差，**1,906 / 1,906** 80 ms CTC 时间戳零误差。
- **2B (2.0) GPU — 官方 `tests/samples.json`（全量 14 语种 × verbatim/clean 共 56 项）**：**56/56 逐字完全一致**，**1,883 / 1,883** 词级 10 ms 时间戳零误差，**1,883 / 1,883** 80 ms CTC 时间戳零误差。
- **878.8 s 独立强制对齐逐词比对（对比官方 Python JSON，共 2,647 词）**：
  - **Nano GPU**（`235.8×`）：**2,647 / 2,647（100.00%）** 词文本与起止时间戳完全一致（`< 0.5 ms`，Start/End MAE = **`0.000 ms`**，最大差 `0.00 ms`）。
  - **2B GPU**（`93.4×`，比 Python 快 **3.76×**）：**2,647 / 2,647（100.00%）** 词文本一致，**2,646 / 2,647（99.96%）** 时间戳 `< 0.5 ms` 完全一致（Start MAE = **`0.000 ms`**，End MAE = **`0.030 ms`**，p99 = `0.00 ms`）。
- **多语言 180 条公开集对拍（`mini_asr_data`，9 组：FLEURS en/zh/ja/yue/de/fr + MLS fr/de/es，共 0.66 小时）**：
  - **2B GPU**：**179 / 180（99.44%）** 与 Python 逐字一致（8 个支持语种 160/160 全 **100.00%** 精确，`Latin dWER = +0.0000`，`CJK/Yue dCER = -0.0014`），推理速度 **44.99×** vs Python `36.68×`（**快 1.23×**）。
  - **Nano GPU**：**171 / 180（95.00%）** 逐字一致 / **174 / 180（96.67%）** 归一化一致（`Latin dWER = +0.0004`，`CJK/Yue dCER = -0.0003`），推理速度 **148.00×** vs Python `124.84×`（**快 1.19×**）。
- **跨厂商 / 跨后端一致性实测**（Nano，`15s_en.wav`）：**Vulkan 独显（冷启动 `58.7×` / 预热 `76.7×`）**、**DX12**、**Intel(R) 核显 Vulkan（`10.7×`）** 与 **CPU AVX2（冷启动 `20.9×` / 预热 `23.1×`）** 输出文本 **100% 一致**。
- **Windows WDDM 稳定性**：全套测试、全量对拍与 878.8 s 2B 压测期间，系统事件日志 `nvlddmkm` Event ID 153 = **`0`**。

## 基准测试对比（对比 HuggingFace PyTorch）

测试环境：同一台 Windows 11 主机（Intel Core Ultra 7 265K、NVIDIA P104-100 8 GB、驱动 572.75），使用 `ct-bench` 对比官方 HuggingFace `transformers` PyTorch 基线（`D:\cohere-transcribe\results\FINAL_REPORT.md` 与 `ALIGN_USER_REPORT.md`）：

### `cohere-transcribe-2.0-nano` (450M)

| 测试项 | PyTorch GPU | `wgpu` GPU (Rust) | PyTorch 显存\* / 内存 | `wgpu` 显存† / 内存 |
|---|---:|---:|---:|---:|
| 模型加载 | `1.93 s` | `2.08 s` | `896 MB` / `776 MB` | `1,255 MiB` / **`150 MiB`**（**内存降 5.2×**） |
| `short_en` (15.0 s) | `25.49×` | **`76.74×`**（**快 3.01×**） | `953 MB` / `1,367 MB` | `1,289 MiB` / **`150 MiB`**（**内存降 9.1×**） |
| `batch_2` (45.1 s, 中英混批) | `23.11×` | **`78.88×`**（**快 3.41×**） | `1,095 MB` / `1,447 MB` | `1,545 MiB` / **`150 MiB`**（**内存降 9.6×**） |
| `long_en_180s` (176.3 s) | `83.38×` | **`122.65×`**（**快 1.47×**） | `1,556 MB` / `1,538 MB` | `1,545 MiB` / **`188 MiB`**（**内存降 8.2×**） |
| `long_zh_180s` (180.0 s) | `63.30×` | **`114.29×`**（**快 1.81×**） | `1,567 MB` / `1,541 MB` | `1,545 MiB` / **`188 MiB`**（**内存降 8.2×**） |
| `878.8s` 长音频转写 | `152.81×` | **`183.24×`**（**快 1.20×**） | `3,992 MB` / `2,532 MB` | **`2,057 MiB`**（**显存省 48%**）/ **`346 MiB`**（**内存降 7.3×**） |
| `878.8s` 独立强制对齐 | `219.37×` | **`258.48×`**（**快 1.18×**） | `4,934 MB` / `2,551 MB` | **`2,057 MiB`**（**显存省 58%**）/ **`381 MiB`**（**内存降 6.7×**） |
| `mini_asr_data`（180 条） | `124.84×` | **`148.00×`**（**快 1.19×**） | — | — |

| CPU 测试项（Nano） | PyTorch CPU | Rust CPU | PyTorch 内存 | Rust CPU 内存 |
|---|---:|---:|---:|---:|
| `short_en` (15.0 s) | `16.36×` | **`23.12×`**（**快 1.41×**） | `2,530 MB` | **`1,032 MiB`**（**省 2.5×**） |
| `long_zh_180s` (180.0 s) | `24.16×` | **`46.64×`**（**快 1.93×**，峰值 `54.8×`） | `5,893 MB` | **`1,205 MiB`**（**省 4.9×**） |

### `cohere-transcribe-2.0` (2B)

| 测试项 | PyTorch GPU | `wgpu` GPU (Rust) | PyTorch 显存\* / 内存 | `wgpu` 显存† / 内存 |
|---|---:|---:|---:|---:|
| 模型加载 | `6.66 s` | `7.53 s` | `4,136 MB` / `847 MB` | `4,359 MiB` / **`145 MiB`**（**内存降 5.8×**） |
| `short_en` (15.0 s) | `13.12×` | **`27.20×`**（**快 2.07×**） | `4,193 MB` / `1,437 MB` | `4,617 MiB` / **`145 MiB`**（**内存降 9.9×**） |
| `batch_2` (45.1 s, 中英混批) | `11.04×` | **`28.71×`**（**快 2.60×**） | `4,336 MB` / `1,518 MB` | `4,873 MiB` / **`145 MiB`**（**内存降 10.5×**） |
| `long_en_180s` (176.3 s) | `30.81×` | **`38.57×`**（**快 1.25×**） | `4,796 MB` / `1,618 MB` | `5,129 MiB` / **`190 MiB`**（**内存降 8.5×**） |
| `long_zh_180s` (180.0 s) | `27.42×` | **`36.85×`**（**快 1.34×**） | `4,808 MB` / `1,620 MB` | `5,129 MiB` / **`190 MiB`**（**内存降 8.5×**） |
| `878.8s` 长音频转写 | `50.55×` | `48.68×`（`18.05 s`） | `7,233 MB` / `2,610 MB` | **`5,643 MiB`**（**显存省 1.6 GB**）/ **`363 MiB`**（**内存降 7.2×**） |
| `878.8s` 独立强制对齐 | `24.84×` (`35.38 s`) | **`93.01×`**（`9.45 s`，**快 3.74×**） | `8,410 MB` / `3,513 MB` | **`5,643 MiB`**（**显存省 2.8 GB**）/ **`404 MiB`**（**内存降 8.7×**） |
| `mini_asr_data`（180 条） | `36.68×` | **`44.99×`**（**快 1.23×**） | — | — |

| CPU 测试项（2B） | PyTorch CPU | Rust CPU | PyTorch 内存 | Rust CPU 内存 |
|---|---:|---:|---:|---:|
| `short_en` (15.0 s) | `6.83×` | **`7.10×`**（**+4%**） | `9,007 MB` | **`4,294 MiB`**（**省 2.1×**） |
| `long_zh_180s` (180.0 s) | `9.71×` | **`12.57×`**（**快 1.29×**，峰值 `15.0×`） | `9,417 MB` | **`4,596 MiB`**（**省 2.0×**） |

> \* PyTorch 显存口径为 `torch.cuda.max_memory_allocated()`（不含约 250–350 MB CUDA 上下文开销）；† `wgpu` 显存口径为 `nvidia-smi` 实测完整进程显存占用（含 Vulkan 驱动/上下文开销）。
>
> **性能与资源说明**：纯跨厂商 WGSL（不依赖 `SHADER_F16`，兼容 Vulkan / DX12 / Metal 与 NVIDIA / AMD / Intel / Apple GPU）在稠密 BF16 打包 GEMM 上可达 **3.48–3.59 TFLOP/s**、FlashAttention-2 编码器自注意力可达 **1.39 TFLOP/s**；在 **Nano 全部 GPU 场景（快 1.18×–3.41×）**、**2B 短音频/混批/180s/180 条多语言/强制对齐（快 1.23×–3.74×）** 以及 **Nano & 2B 全部 CPU 场景（快 1.04×–1.93×）** 全面领先官方 PyTorch，同时将 GPU 主机内存降低 **6–10×**、长音频显存降低 **22–58%**、CPU 内存降低 **2–5×**。

## 内部工具（`--features internals`）

```bash
# 对齐校验（对照 checkpoint tests/samples.json 或 Python 参考输出）
cargo run --release --features internals --bin ct-verify -- \
    samples --gpu --model /path/to/cohere-transcribe-2.0-nano

# 基准测试套件（GPU / CPU / 微基准）
cargo run --release --features internals --bin ct-bench -- \
    --model /path/to/cohere-transcribe-2.0-nano --backend gpu --suite all --warmup 1 --iters 2
```

## 许可证

Apache-2.0 — 详见 [LICENSE](LICENSE)。
