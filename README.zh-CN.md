# `cohere-transcribe-wgpu`

[English](README.md)

面向 **Cohere Transcribe 2.0**（`cohere_asr_v2`）的通用、纯 Rust + [`wgpu`](https://wgpu.rs/) 推理与强制对齐引擎，完整支持 `cohere-transcribe-2.0-nano`（450M）、`cohere-transcribe-2.0`（2B）及任意兼容 `config.json` / `processor_config.json` / `generation_config.json` 的新 checkpoint。

## 核心特性

- **完全配置驱动、模型无关**：绝不写死 Nano / 2B 维度；层数、隐藏维度、注意力头数与 `head_dim`、下采样阶段、对齐抽头层、Prompt 模板均从 checkpoint 配置文件读取。
- **跨厂商通用 `wgpu 30` GPU 后端**：
  - 跨平台支持 **Vulkan / Metal / DirectX 12 / OpenGL**，兼容 NVIDIA、AMD、Intel、Apple Silicon 独显与核显。
  - **不依赖 `SHADER_F16`**：稠密权重以紧凑的 **packed BF16**（`u32` 成对打包）驻留显存，在 WGSL 中无损解码为 `f32` 并全程使用 `f32` 累加计算。
  - **按 `adapter.limits()` 动态能力门控**：需要 >16 KiB 共享内存或 512 线程的高吞吐 kernel（如 30 KiB 双缓冲 `gemm_bf16_v4`、`encoder_attn_smem`）仅在设备能力满足时编译与启用；基础 16 KiB / 256 线程 WebGPU 适配器自动回退到数值完全一致的通用 kernel，无任何单卡或厂商特判。
  - **分 OS 梯队后端探测**（macOS 优先 Metal，Windows 优先 Vulkan → DX12，Linux 优先 Vulkan，GL 兜底且不创建多余 GL `Instance`）、持久化按设备+驱动隔离的 `PIPELINE_CACHE` 与多线程并行编译。
  - **Windows 2 秒 WDDM TDR 安全**：权重上传走受限暂存窗口（`<= 64 MiB`），常驻权重与可变激活/KV scratch 解耦（扩容前先释放旧缓冲），长音频分微批流式编解码（全程 `nvlddmkm` Event 153 = `0`）。
- **低内存 AVX2 CPU 后端**：线性层权重零拷贝以 BF16 形式保留在 `mmap` 映射的 safetensors 中（Nano 约 1.0 GiB RSS、2B 约 4.3 GiB RSS，不到 PyTorch CPU 内存的一半），结合运行时检测的 AVX2+FMA 扩展/GEMV 与 `gemm` + `rayon`。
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

在 Windows 11 上通过 `cargo test --release --features internals -- --test-threads=1`（87 项单元测试 + 2 项 CPU 集成测试 + 2 项 GPU 集成测试 + 2 项文档测试全部通过，0 失败）与 `ct-verify` 验证：

- **Nano (450M) GPU**：全部 14 种语言 `tests/samples.json`（verbatim + clean 共 56 项）**56/56 逐字完全一致**，**1,906 / 1,906** 词级时间戳零超差（`0` 词超过 1 帧，CTC `0` 误差）。
- **2B (2.0) GPU**：`tests/samples.json`（前 6 条 × 双模式共 12 项）**12/12 逐字完全一致**，**358 / 358** 词级时间戳零超差。
- **跨厂商 / 跨后端一致性实测**（Nano，`15s_en.wav`）：**NVIDIA Vulkan（`34.0×`）**、**DX12（`9.0×`）**、**Intel(R) 核显 Vulkan（`8.7×`）** 与 **CPU AVX2（冷启动 `13.7×` / 预热 `21.1×`）** 输出文本 **100% 一致**。
- **Windows WDDM 稳定性**：全套测试与 878.8 s 2B 长音频压测期间，系统事件日志 `nvlddmkm` Event ID 153 = **`0`**。

## 基准测试对比（对比 HuggingFace PyTorch）

测试环境：同一台 Windows 11 主机（Intel Core Ultra 7 265K、NVIDIA P104-100 8 GB、驱动 572.75），使用 `ct-bench` 对比官方 HuggingFace `transformers` PyTorch 基线（`D:\cohere-transcribe\results\FINAL_REPORT.md` 与 `ALIGN_USER_REPORT.md`）：

### `cohere-transcribe-2.0-nano` (450M)

| 测试项 | PyTorch GPU | `wgpu` GPU (Rust) | PyTorch 显存\* / 内存 | `wgpu` 显存† / 内存 |
|---|---:|---:|---:|---:|
| 模型加载 | `1.93 s` | `2.07 s` | `896 MB` / `776 MB` | `1,287 MiB` / **`145 MiB`**（**内存降 5.4×**） |
| `short_en` (15.0 s) | `25.49×` | **`42.16×`**（**+65%**） | `953 MB` / `1,367 MB` | `1,289 MiB` / **`176 MiB`**（**内存降 7.8×**） |
| `batch_2` (45.1 s, 中英混批) | `23.11×` | **`33.41×`**（**+45%**） | `1,095 MB` / `1,447 MB` | `1,545 MiB` / **`190 MiB`**（**内存降 7.6×**） |
| `long_en_180s` (176.3 s) | `83.38×` | `74.91×` | `1,556 MB` / `1,538 MB` | `1,801 MiB` / **`241 MiB`**（**内存降 6.4×**） |
| `long_zh_180s` (180.0 s) | `63.30×` | **`66.25×`**（**+5%**） | `1,567 MB` / `1,541 MB` | `1,801 MiB` / **`241 MiB`**（**内存降 6.4×**） |
| `878.8s` 长音频转写 | `152.81×` | `119.68×` | `3,992 MB` / `2,532 MB` | **`2,315 MiB`**（**显存省 42%**）/ **`393 MiB`**（**内存降 6.4×**） |
| `878.8s` 独立强制对齐 | `219.37×` | `147.26×` | `4,934 MB` / `2,551 MB` | **`2,571 MiB`**（**显存省 48%**）/ **`960 MiB`**（**内存降 2.7×**） |

| CPU 测试项（Nano） | PyTorch CPU | Rust CPU | PyTorch 内存 | Rust CPU 内存 |
|---|---:|---:|---:|---:|
| `short_en` (15.0 s) | `16.36×` | **`21.12×`**（**+29%**） | `2,530 MB` | **`1,017 MiB`**（**省 2.5×**） |
| `long_zh_180s` (180.0 s) | `24.16×` | `23.89×` | `5,893 MB` | **`1,187 MiB`**（**省 5.0×**） |

### `cohere-transcribe-2.0` (2B)

| 测试项 | PyTorch GPU | `wgpu` GPU (Rust) | PyTorch 显存\* / 内存 | `wgpu` 显存† / 内存 |
|---|---:|---:|---:|---:|
| 模型加载 | `6.66 s` | **`6.31 s`**（**-5%**） | `4,136 MB` / `847 MB` | `4,359 MiB` / **`147 MiB`**（**内存降 5.8×**） |
| `short_en` (15.0 s) | `13.12×` | **`16.82×`**（**+28%**） | `4,193 MB` / `1,437 MB` | `4,617 MiB` / **`185 MiB`**（**内存降 7.8×**） |
| `batch_2` (45.1 s, 中英混批) | `11.04×` | **`14.05×`**（**+27%**） | `4,336 MB` / `1,518 MB` | `4,873 MiB` / **`202 MiB`**（**内存降 7.5×**） |
| `long_en_180s` (176.3 s) | `30.81×` | `26.27×` | `4,796 MB` / `1,618 MB` | `5,129 MiB` / **`253 MiB`**（**内存降 6.4×**） |
| `long_zh_180s` (180.0 s) | `27.42×` | `24.22×` | `4,808 MB` / `1,620 MB` | `5,385 MiB` / **`253 MiB`**（**内存降 6.4×**） |
| `878.8s` 长音频转写 | `50.55×` | `32.23×` | `7,233 MB` / `2,610 MB` | **`5,901 MiB`**（**显存省 1.3 GB**）/ **`422 MiB`**（**内存降 6.2×**） |
| `878.8s` 独立强制对齐 | `24.84×` (`35.38 s`) | **`70.69×`**（`12.43 s`，**快 2.85×**） | `8,410 MB` / `3,513 MB` | **`5,901 MiB`**（**显存省 2.5 GB**）/ **`997 MiB`**（**内存降 3.5×**） |

| CPU 测试项（2B） | PyTorch CPU | Rust CPU | PyTorch 内存 | Rust CPU 内存 |
|---|---:|---:|---:|---:|
| `short_en` (15.0 s) | `6.83×` | **`7.29×`**（**+7%**） | `9,007 MB` | **`4,290 MiB`**（**省 2.1×**） |
| `long_zh_180s` (180.0 s) | `9.71×` | `7.65×` | `9,417 MB` | **`4,546 MiB`**（**省 2.1×**） |

> \* PyTorch 显存口径为 `torch.cuda.max_memory_allocated()`（不含约 250–350 MB CUDA 上下文开销）；† `wgpu` 显存口径为 `nvidia-smi` 实测完整进程显存占用（含 Vulkan 驱动/上下文开销）。
>
> **性能与资源说明**：纯跨厂商 WGSL（不依赖 `SHADER_F16`）在稠密 BF16 打包 GEMM 上可达约 `3.0 TFLOP/s`（在超长批量计算密集场景下略低于厂商原生汇编级 cuBLAS SGEMM 的 ~5–6 TFLOP/s），但在去除了 Python/CUDA 运行时开销后，实现了 **5–8× 更低的主机内存占用**、**20–48% 更低的长音频显存峰值**、**+27%～+65% 更快的短音频与批处理 GPU 延迟**，以及得益于早退编码与 im2col-GEMM 对齐头的 **2.85× 更快 2B 长音频强制对齐**，同时原生支持 Vulkan / Metal / DX12 跨厂商核显与独显。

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
