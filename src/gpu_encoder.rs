//! The `wgpu` forward pass of the `cohere_asr_v2` Conformer encoder.
//!
//! Geometry comes entirely from [`EncoderConfig`]; the two published
//! checkpoints (Nano 768/24/96 and 2B 1280/48/160) differ only in what the
//! config says. Dense weights stay packed BF16 (`u32` pairs, widened losslessly
//! to `f32` in WGSL) and every norm, attention and GEMM accumulates in `f32`.
//!
//! Three rules shape the code:
//!
//! * Resident weights are separate from [`EncoderScratch`]. A longer chunk
//!   drops the old scratch *before* allocating the larger one, so peak VRAM
//!   never doubles, and nothing in the weight set is ever re-uploaded.
//! * Every layer's weights are flushed by [`BulkUpload::flush`] while loading,
//!   so a 48-layer 2B upload never holds more than one layer of staging memory
//!   and never approaches Windows' 2 s WDDM timeout.
//! * Layers are submitted in bounded slices ([`LAYERS_PER_SUBMIT`]), so one
//!   command buffer stays far below the watchdog and the 1024-slot
//!   [`crate::gpu::UniformRing`] is never exhausted.
//!
//! `capture_alignment` taps the two blocks the alignment heads read (the raw
//! block output, before `out_norm`) during the *same* pass that feeds the
//! decoder, and `early_exit` stops right after the later of them, which is all
//! a standalone forced alignment needs.

use crate::config::EncoderConfig;
use crate::error::{CohereAsrError, Result, ensure_stage};
use crate::flash_attn_wgsl::FlashTile;
use crate::gpu::{BulkUpload, GpuContext};
use crate::gpu_kernels::{
    Attention, DepthwiseConv1d, FlashAttn, Gemm, GluMask, Kernels, QkvNorm, RmsNorm,
    SubsamplerConv, Swiglu,
};
use crate::weights::{WeightStore, fold_batch_norm_into_dw_conv1d};

// ---------------------------------------------------------------------------
// Shared weight helpers (the decoder and the alignment heads reuse them)
// ---------------------------------------------------------------------------

/// A dense `f32` projection `[n, k]` whose weights are packed BF16 on the GPU,
/// or resident INT8 rows with per-row `f32` scales when the checkpoint stores
/// them quantized and the caller opted in (`allow_int8`).
pub(crate) struct Dense {
    pub w: wgpu::Buffer,
    /// Per-row scales when `w` holds int8 rows; `None` for packed BF16.
    pub scale: Option<wgpu::Buffer>,
    pub int8: bool,
    pub n: usize,
    pub k: usize,
    pub bias: Option<wgpu::Buffer>,
}

impl Dense {
    /// Fetch upload-ready bytes for one or more dense weights that will be
    /// concatenated into a single buffer. With `allow_int8`, I8 tensors are
    /// handed over verbatim (raw int8 rows plus their `F32 [rows]` scale
    /// siblings); otherwise they take the host-dequantize path inside
    /// [`WeightStore::get_bf16_words_bytes`]. A fused group must be
    /// uniformly BF16 or uniformly INT8.
    fn fetch_parts(
        store: &WeightStore,
        names: &[String],
        allow_int8: bool,
    ) -> Result<(Vec<bytes::Bytes>, Option<Vec<bytes::Bytes>>)> {
        let mut datas = Vec::with_capacity(names.len());
        let mut scales = Vec::with_capacity(names.len());
        let mut int8: Option<bool> = None;
        for name in names {
            let tensor = store.get(name)?;
            let this_int8 = allow_int8 && tensor.dtype == safetensors::Dtype::I8;
            ensure_stage!(
                CohereAsrError::weights,
                int8.is_none_or(|prev| prev == this_int8),
                "mixed BF16/INT8 in one fused dense weight ({name}); quantize the whole group or none"
            );
            int8 = Some(this_int8);
            if this_int8 {
                let rows = tensor.shape[0];
                let cols = tensor.numel() / rows;
                ensure_stage!(
                    CohereAsrError::weights,
                    cols.is_multiple_of(4),
                    "{name}: int8 cols {cols} is not a multiple of 4"
                );
                datas.push(tensor.data.clone());
                scales.push(store.i8_scale_bytes(name, rows)?);
            } else {
                datas.push(store.get_bf16_words_bytes(name)?.0);
            }
        }
        Ok((datas, (int8 == Some(true)).then_some(scales)))
    }

    fn scale_buffer(
        upload: &mut BulkUpload<'_>,
        label: &str,
        scales: &Option<Vec<bytes::Bytes>>,
    ) -> Result<Option<wgpu::Buffer>> {
        match scales {
            None => Ok(None),
            Some(parts) => {
                let refs: Vec<&[u8]> = parts.iter().map(|part| &part[..]).collect();
                Ok(Some(upload.upload_concat(label, &refs)?))
            }
        }
    }

    /// Upload `name` (`[n, k]`) as packed BF16 (or resident INT8 when
    /// `allow_int8` and the tensor is I8), plus an optional `f32` bias.
    pub(crate) fn load(
        upload: &mut BulkUpload<'_>,
        store: &WeightStore,
        label: &str,
        name: &str,
        bias: Option<&str>,
        allow_int8: bool,
    ) -> Result<Self> {
        let tensor = store.get(name)?;
        // `[out, in]`, or `[out, in, 1]` for the convolution module's
        // pointwise projections (which are `Conv1d(k=1)` in the checkpoint).
        ensure_stage!(
            CohereAsrError::weights,
            tensor.shape.len() >= 2 && tensor.shape[2..].iter().all(|dim| *dim == 1),
            "{name}: expected a dense weight, got {:?}",
            tensor.shape
        );
        let (n, k) = (tensor.shape[0], tensor.shape[1..].iter().product::<usize>());
        let (datas, scales) = Self::fetch_parts(store, &[name.to_string()], allow_int8)?;
        let int8 = scales.is_some();
        let w = upload.upload_bytes(label, &datas[0])?;
        let scale = Self::scale_buffer(upload, label, &scales)?;
        let bias = match bias {
            Some(bias) => Some(upload_vector(upload, store, bias)?),
            None => None,
        };
        Ok(Self {
            w,
            scale,
            int8,
            n,
            k,
            bias,
        })
    }

    /// `q_proj`, `k_proj` and `v_proj` stacked into one `[q_n + k_n + v_n, k]`
    /// matrix (and their biases into one vector), so the encoder's three
    /// attention projections are **one** wide GEMM writing one packed `qkv`
    /// buffer instead of three narrow ones writing three buffers.
    pub(crate) fn load_qkv(
        upload: &mut BulkUpload<'_>,
        store: &WeightStore,
        label: &str,
        prefix: &str,
        bias: bool,
        allow_int8: bool,
    ) -> Result<Self> {
        let mut names: Vec<String> = Vec::with_capacity(3);
        let mut biases: Vec<f32> = Vec::new();
        let mut n = 0usize;
        let mut k = 0usize;
        for name in ["q_proj", "k_proj", "v_proj"] {
            let weight = format!("{prefix}.self_attn.{name}.weight");
            let tensor = store.get(&weight)?;
            ensure_stage!(
                CohereAsrError::weights,
                tensor.shape.len() == 2,
                "{weight}: expected a dense weight, got {:?}",
                tensor.shape
            );
            if k == 0 {
                k = tensor.shape[1];
            }
            ensure_stage!(
                CohereAsrError::weights,
                tensor.shape[1] == k,
                "{weight}: {} inputs against k = {k}",
                tensor.shape[1]
            );
            n += tensor.shape[0];
            names.push(weight);
            if bias {
                let (values, _) = store.get_f32(&format!("{prefix}.self_attn.{name}.bias"))?;
                ensure_stage!(
                    CohereAsrError::weights,
                    values.len() == tensor.shape[0],
                    "{prefix}.self_attn.{name}.bias has {} values, expected {}",
                    values.len(),
                    tensor.shape[0]
                );
                biases.extend_from_slice(&values);
            }
        }
        let (datas, scales) = Self::fetch_parts(store, &names, allow_int8)?;
        let int8 = scales.is_some();
        let parts: Vec<&[u8]> = datas.iter().map(|part| &part[..]).collect();
        let w = upload.upload_concat(label, &parts)?;
        let scale = Self::scale_buffer(upload, label, &scales)?;
        let bias = if bias {
            Some(upload.upload_bytes(label, bytemuck::cast_slice(&biases))?)
        } else {
            None
        };
        Ok(Self {
            w,
            scale,
            int8,
            n,
            k,
            bias,
        })
    }

    /// `gate_proj` and `up_proj` concatenated into one `[2n, k]` matrix, so the
    /// FFN is a single GEMM followed by a single concatenated `swiglu`.
    pub(crate) fn load_gate_up(
        upload: &mut BulkUpload<'_>,
        store: &WeightStore,
        label: &str,
        prefix: &str,
        bias: bool,
        allow_int8: bool,
    ) -> Result<Self> {
        let gate_name = format!("{prefix}.gate_proj.weight");
        let up_name = format!("{prefix}.up_proj.weight");
        let gate = store.get(&gate_name)?;
        let up = store.get(&up_name)?;
        ensure_stage!(
            CohereAsrError::weights,
            gate.shape == up.shape && gate.shape.len() == 2,
            "{prefix}: gate_proj {:?} and up_proj {:?} do not line up",
            gate.shape,
            up.shape
        );
        let (n, k) = (gate.shape[0] * 2, gate.shape[1]);
        let (datas, scales) = Self::fetch_parts(store, &[gate_name, up_name], allow_int8)?;
        let int8 = scales.is_some();
        let parts: Vec<&[u8]> = datas.iter().map(|part| &part[..]).collect();
        let w = upload.upload_concat(label, &parts)?;
        let scale = Self::scale_buffer(upload, label, &scales)?;
        let bias = if bias {
            let (gate_bias, _) = store.get_f32(&format!("{prefix}.gate_proj.bias"))?;
            let (up_bias, _) = store.get_f32(&format!("{prefix}.up_proj.bias"))?;
            let joined: Vec<f32> = gate_bias.into_iter().chain(up_bias).collect();
            Some(upload.upload_bytes(label, bytemuck::cast_slice(&joined))?)
        } else {
            None
        };
        Ok(Self {
            w,
            scale,
            int8,
            n,
            k,
            bias,
        })
    }
}

/// Permute the `k` axis of a packed-BF16 `[n, k]` matrix from a
/// `[outer][inner]` order to `[inner][outer]`.
///
/// The subsampler's `[hidden, channels * freq]` projection is indexed
/// `[channel][freq]` by the reference (it flattens a `[time, channel, freq]`
/// tensor), while the GPU keeps its activations `[time, freq, channel]`. Doing
/// the permutation once here keeps the activation side a zero-copy view.
fn permute_bf16_columns(words: &[u8], n: usize, outer: usize, inner: usize) -> Result<Vec<u8>> {
    ensure_stage!(
        CohereAsrError::weights,
        words.len() == n * outer * inner * 2,
        "packed BF16 matrix of {n} x {} values, got {} bytes",
        outer * inner,
        words.len()
    );
    let source: &[u16] = bytemuck::cast_slice(words);
    let k = outer * inner;
    let mut values = vec![0u16; n * k];
    for row in 0..n {
        let from = &source[row * k..(row + 1) * k];
        let to = &mut values[row * k..(row + 1) * k];
        for o in 0..outer {
            for i in 0..inner {
                to[i * outer + o] = from[o * inner + i];
            }
        }
    }
    Ok(bytemuck::cast_slice(&values).to_vec())
}

/// Upload a checkpoint vector as `f32`.
pub(crate) fn upload_vector(
    upload: &mut BulkUpload<'_>,
    store: &WeightStore,
    name: &str,
) -> Result<wgpu::Buffer> {
    let (values, _) = store.get_f32(name)?;
    upload.upload_bytes(name, bytemuck::cast_slice(&values))
}

/// Upload a checkpoint tensor as `f32` whatever its stored dtype.
pub(crate) fn upload_f32_tensor(
    upload: &mut BulkUpload<'_>,
    store: &WeightStore,
    name: &str,
) -> Result<(wgpu::Buffer, Vec<usize>)> {
    let (values, shape) = store.get_f32(name)?;
    let buffer = upload.upload_bytes(name, bytemuck::cast_slice(&values))?;
    Ok((buffer, shape))
}

/// The reference's `hidden_act` set as far as this crate computes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GpuActivation {
    Silu,
}

impl GpuActivation {
    pub(crate) fn from_name(name: &str) -> Result<Self> {
        match name {
            "silu" | "swish" => Ok(Self::Silu),
            other => Err(CohereAsrError::InvalidOptions(format!(
                "the GPU backend computes SiLU activations; this checkpoint asks for {other:?}"
            ))),
        }
    }
}

/// `cos`/`sin` half tables, `[max_positions, head_dim / 2]`, the shape
/// `qk_norm_rope.wgsl` indexes.
pub(crate) fn rope_halves(
    head_dim: usize,
    theta: f64,
    max_positions: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    ensure_stage!(
        CohereAsrError::config,
        head_dim > 0 && head_dim.is_multiple_of(2),
        "rope head_dim ({head_dim}) must be positive and even"
    );
    let half = head_dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|index| (1.0 / theta.powf((2 * index) as f64 / head_dim as f64)) as f32)
        .collect();
    let mut cos = Vec::with_capacity(max_positions * half);
    let mut sin = Vec::with_capacity(max_positions * half);
    for position in 0..max_positions {
        for freq in &inv_freq {
            let angle = position as f32 * freq;
            cos.push(angle.cos());
            sin.push(angle.sin());
        }
    }
    Ok((cos, sin))
}

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------

struct EncoderAttention {
    /// `[q_n + k_n + v_n, hidden]`: the three projections as one matrix.
    qkv: Dense,
    o: Dense,
    q_norm: wgpu::Buffer,
    k_norm: wgpu::Buffer,
}

struct EncoderConv {
    pw1: Dense,
    pw2: Dense,
    /// `[kernel, channels]` with the BatchNorm folded in.
    dw: wgpu::Buffer,
    dw_bias: wgpu::Buffer,
}

struct EncoderLayer {
    ff1_gate_up: Dense,
    ff1_down: Dense,
    ff2_gate_up: Dense,
    ff2_down: Dense,
    attn: EncoderAttention,
    conv: EncoderConv,
    norm_ff1: wgpu::Buffer,
    norm_attn: wgpu::Buffer,
    norm_conv: wgpu::Buffer,
    norm_ff2: wgpu::Buffer,
}

/// One convolution of the 2-D subsampler.
///
/// The strided and depthwise stages stay `f32` convolutions. The pointwise
/// (`1x1`) stage is a plain `[time * freq, in] @ [out, in]^T` projection once the
/// activations are `[time, freq, channel]`, so it is held as a packed-BF16
/// [`Dense`] and dispatched as one GEMM instead of one thread per output
/// element reading a `256 * 256` cross-product out of VRAM.
enum SubsamplerStage {
    Conv {
        /// `[out, in / groups, k, k]` in `f32`.
        weight: wgpu::Buffer,
        bias: wgpu::Buffer,
        depthwise: bool,
    },
    Pointwise(Dense),
}

struct Subsampler {
    stages: Vec<SubsamplerStage>,
    linear: Dense,
}

/// Resident encoder weights: uploaded once, never re-uploaded.
struct EncoderWeights {
    layers: Vec<EncoderLayer>,
    subsampler: Subsampler,
    out_norm: wgpu::Buffer,
}

// ---------------------------------------------------------------------------
// Scratch
// ---------------------------------------------------------------------------

/// One chunk of a packed encoder batch.
#[derive(Clone, Copy, Debug)]
pub struct EncoderChunk<'a> {
    /// `[mel_frames, mel_bins]` log-Mel values.
    pub features: &'a [f32],
    /// The chunk's own valid mel frame count (the rest of the padded row is
    /// masked, exactly as a single-chunk pass masks it).
    pub valid_mel: usize,
}

/// Where one chunk of a packed batch lives in the encoder's packed buffers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BatchSpan {
    /// First row of this chunk in `[rows, hidden]` scratch.
    pub base: usize,
    /// This chunk's own encoder frames (its rows are `base..base + frames`).
    pub frames: usize,
}

/// Smallest frame stride that keeps every packed slice offset 256-byte aligned
/// (wgpu's `min_storage_buffer_offset_alignment`) for every row width a packed
/// encoder batch slices into a sub-buffer.
fn packed_frame_alignment(config: &EncoderConfig) -> usize {
    let mut align = 1usize;
    for width in [
        config.hidden_size,
        config.hidden_size * 2,
        config.intermediate_size,
        config.intermediate_size * 2,
        config.num_mel_bins,
        config.hidden_size * config.num_attention_heads,
    ] {
        let need = 64 / gcd(width.max(1), 64);
        align = align * need / gcd(align, need);
    }
    align.clamp(1, 64)
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// Per-call activation buffers; rebuilt only when a longer chunk (or a wider
/// batch) arrives.
///
/// A packed batch lays `B` chunks back to back, each owning `slot` rows so no
/// chunk's padding tail can alias the next one's first frame; the dense
/// projections then run over all `B * slot` rows at once while the three
/// per-chunk sequence operations (QK-norm/RoPE, attention, depthwise conv) run
/// over each chunk's own `base..base + frames` slice.
struct EncoderScratch {
    /// Mel frames this scratch holds (capacity; only grows).
    mel_frames: usize,
    mel_bins: usize,
    /// Packed rows this scratch holds (`>= chunks * slot`).
    frames_cap: usize,
    /// Rows per chunk, including the padded tail.
    slot: usize,
    /// Rows of the packed feature buffer per chunk.
    feat_slot: usize,
    /// Chunks this scratch holds.
    chunks: usize,
    /// Subsampler output frames including the masked padding tail.
    tout: usize,
    /// Valid encoder frames (`subsampled_length(valid mel frames)`).
    latent: usize,

    features: wgpu::Buffer,
    masked: wgpu::Buffer,
    conv_a: wgpu::Buffer,
    conv_b: wgpu::Buffer,

    x: wgpu::Buffer,
    normed: wgpu::Buffer,
    ff: wgpu::Buffer,
    act: wgpu::Buffer,
    /// `[rows, q_n + 2 * kv_n]`: the packed `q`/`k`/`v` projection output, which
    /// the in-place norm + RoPE rotates where it lies.
    qkv: wgpu::Buffer,
    attn: wgpu::Buffer,
    glu: wgpu::Buffer,
    dw: wgpu::Buffer,
    final_hidden: wgpu::Buffer,
    timestamp: wgpu::Buffer,
    boundary: wgpu::Buffer,
    slot_map: wgpu::Buffer,
    /// `[chunks, 2]` `(base row, frames)` of the packed batch, which every
    /// chunk-batched dispatch reads instead of being dispatched once per chunk.
    spans: wgpu::Buffer,
    /// Unpacked `q`/`k`/`v` `[rows, hidden]`, allocated only on adapters whose
    /// workgroup limits cannot hold a FlashAttention tile (the streaming
    /// attention then reads them once per chunk).
    unpacked: Option<Box<UnpackedQkv>>,
}

/// The `q`/`k`/`v` copies the streaming attention fallback reads.
struct UnpackedQkv {
    q: wgpu::Buffer,
    k: wgpu::Buffer,
    v: wgpu::Buffer,
}

impl EncoderScratch {
    #[allow(clippy::too_many_arguments)]
    fn new(
        ctx: &GpuContext,
        config: &EncoderConfig,
        mel_frames: usize,
        valid_mel: usize,
        chunks: usize,
        feat_slot: usize,
        slot: usize,
        unpacked: bool,
    ) -> Self {
        let mel_bins = config.num_mel_bins;
        let h = config.hidden_size;
        let inter = config.intermediate_size;
        let (tout, latent) = subsampler_frames(config, mel_frames, valid_mel);
        let frames_cap = (chunks.max(1) * slot.max(1)).max(1);
        let subsampler_bytes = subsampler_buffer_floats(config, mel_frames).max(1);
        let out = |label: &str, count: usize| ctx.storage_buffer_out(label, count * 4);
        Self {
            mel_frames,
            mel_bins,
            frames_cap,
            slot: slot.max(1),
            feat_slot: feat_slot.max(1),
            chunks: chunks.max(1),
            tout,
            latent: latent.max(1),
            features: out("enc-features", chunks.max(1) * feat_slot.max(1) * mel_bins),
            masked: out("enc-masked", mel_frames * mel_bins),
            conv_a: out("enc-conv-a", subsampler_bytes),
            conv_b: out("enc-conv-b", subsampler_bytes),
            x: out("enc-x", frames_cap * h),
            normed: out("enc-normed", frames_cap * h),
            ff: out("enc-ff", frames_cap * 2 * inter),
            act: out("enc-act", frames_cap * inter),
            qkv: out("enc-qkv", frames_cap * 3 * h),
            attn: out("enc-attn", frames_cap * h),
            glu: out("enc-glu", frames_cap * 2 * h),
            dw: out("enc-dw", frames_cap * h),
            final_hidden: out("enc-final", frames_cap * h),
            timestamp: out("enc-timestamp", frames_cap * h),
            boundary: out("enc-boundary", frames_cap * h),
            slot_map: ctx.upload_bytes("enc-slot-map", &0u32.to_le_bytes()),
            spans: out("enc-spans-bytes", 2 * chunks.max(1)),
            unpacked: unpacked.then(|| {
                Box::new(UnpackedQkv {
                    q: out("enc-q", frames_cap * h),
                    k: out("enc-k", frames_cap * h),
                    v: out("enc-v", frames_cap * h),
                })
            }),
        }
    }
}

/// `(tout, latent)` of the 2-D subsampler.
fn subsampler_frames(
    config: &EncoderConfig,
    mel_frames: usize,
    valid_mel: usize,
) -> (usize, usize) {
    let mut tout = mel_frames;
    let mut latent = valid_mel.min(mel_frames);
    for _ in 0..config.subsampling_stages() {
        tout = SubsamplerConv::out_len(
            tout,
            config.subsampling_conv_kernel_size,
            config.subsampling_conv_stride,
            (config.subsampling_conv_kernel_size - 1) / 2,
        );
        latent = SubsamplerConv::out_len(
            latent,
            config.subsampling_conv_kernel_size,
            config.subsampling_conv_stride,
            (config.subsampling_conv_kernel_size - 1) / 2,
        );
    }
    (tout, latent)
}

/// Widest intermediate of the subsampler stack, in `f32` values.
fn subsampler_buffer_floats(config: &EncoderConfig, mel_frames: usize) -> usize {
    let mut floats = mel_frames * config.num_mel_bins;
    let mut time = mel_frames;
    let mut freq = config.num_mel_bins;
    for _ in 0..config.subsampling_stages() {
        time = SubsamplerConv::out_len(
            time,
            config.subsampling_conv_kernel_size,
            config.subsampling_conv_stride,
            (config.subsampling_conv_kernel_size - 1) / 2,
        );
        freq = SubsamplerConv::out_len(
            freq,
            config.subsampling_conv_kernel_size,
            config.subsampling_conv_stride,
            (config.subsampling_conv_kernel_size - 1) / 2,
        );
        floats = floats.max(time * config.subsampling_conv_channels * freq);
    }
    floats
}

/// How many encoder layers one `CommandEncoder` may carry, before the packed
/// batch's row count shrinks the slice.
pub const LAYERS_PER_SUBMIT: usize = 6;

/// Packed rows one layer's slice is budgeted at. A slice of six layers over
/// this many rows stays near 200 ms on the target adapter, comfortably inside
/// Windows' 2 s WDDM watchdog.
const PACKED_LAYER_ROWS: usize = 1500;

/// Async layer slices that may be in flight before the ring is recycled. Each
/// slice is well under 200 ms of GPU work, so four of them still retire long
/// before the watchdog could fire.
const ASYNC_SLICES: usize = 4;

// ---------------------------------------------------------------------------
// The encoder
// ---------------------------------------------------------------------------

/// Which raw block outputs a pass should keep.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EncoderCapture {
    pub timestamp_layer: Option<usize>,
    pub boundary_layer: Option<usize>,
}

impl EncoderCapture {
    /// The later of the two captured blocks, i.e. how many layers a
    /// timestamp-only pass must run.
    pub fn last_layer(&self) -> Option<usize> {
        match (self.timestamp_layer, self.boundary_layer) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(layer), None) | (None, Some(layer)) => Some(layer),
            (None, None) => None,
        }
    }
}

/// How this encoder's self-attention runs on the adapter it was loaded
/// against, resolved once at load from `GpuContext::flash_tile`.
///
/// The plan — not a re-derivation at dispatch time — decides both scratch
/// allocation (the streaming path needs unpacked `q`/`k`/`v` buffers) and
/// the kernel dispatched, so the two can never disagree. `Streaming`
/// covers every adapter/checkpoint combination with no fitting tile,
/// including grouped KV (`kv_heads != heads`), for which the packed
/// FlashAttention layout is not defined.
#[derive(Clone, Copy, Debug)]
enum EncoderAttnPlan {
    Flash(FlashTile),
    Streaming,
}

/// The resident GPU Conformer encoder.
pub struct CohereEncoderGpu {
    config: EncoderConfig,
    weights: EncoderWeights,
    scratch: Option<EncoderScratch>,
    cos: wgpu::Buffer,
    sin: wgpu::Buffer,
    ff_scale: f32,
    eps: f32,
    /// Frames of the last pass (chunk 0's own encoder frames).
    frames: usize,
    /// Where each chunk of the last batch lives in the packed buffers.
    spans: Vec<BatchSpan>,
    /// Rows per chunk (including the padded tail) of the last batch.
    slot: usize,
    /// Whether `out_norm` was applied by the last pass.
    normed_output: bool,
    /// Attention plan resolved at load (see [`EncoderAttnPlan`]).
    attn_plan: EncoderAttnPlan,
    captured_timestamp: bool,
    captured_boundary: bool,
}

impl CohereEncoderGpu {
    /// Stream every encoder weight into VRAM, flushing per layer.
    pub fn load(ctx: &GpuContext, store: &WeightStore, config: &EncoderConfig) -> Result<Self> {
        Self::load_with_layers(ctx, store, config, config.num_hidden_layers)
    }

    /// Stream only the first `layer_count` encoder blocks (the subsampler
    /// and `out_norm` are always loaded whole). `LoadScope::AlignOnly`
    /// uses this to skip the upper blocks no alignment tap reads; such an
    /// encoder must not run a forward pass without an early exit at or
    /// below `layer_count`.
    pub fn load_with_layers(
        ctx: &GpuContext,
        store: &WeightStore,
        config: &EncoderConfig,
        layer_count: usize,
    ) -> Result<Self> {
        ensure_stage!(
            CohereAsrError::config,
            (1..=config.num_hidden_layers).contains(&layer_count),
            "encoder layer_count {layer_count} outside 1..={}",
            config.num_hidden_layers
        );
        GpuActivation::from_name(&config.hidden_act)?;
        GpuActivation::from_name(&config.subsampling_act)?;
        ensure_stage!(
            CohereAsrError::config,
            config.subsampling_factor.is_power_of_two(),
            "subsampling_factor {} is not a power of two",
            config.subsampling_factor
        );
        let mel = config.subsampling_conv_kernel_size;
        let channels = config.subsampling_conv_channels;
        let stride = config.subsampling_conv_stride;
        ensure_stage!(
            CohereAsrError::config,
            mel % 2 == 1 && stride > 0 && channels > 0,
            "the subsampler needs an odd kernel and a positive stride"
        );

        // The reference names the strided input convolution `layers.0` and each
        // later stage's depthwise/pointwise pair `layers.3s-1` / `layers.3s`.
        let mut conv_names = Vec::with_capacity(config.subsampler_conv_count());
        for stage in 0..config.subsampling_stages() {
            if stage == 0 {
                conv_names.push(0usize);
            } else {
                conv_names.push(3 * stage - 1);
                conv_names.push(3 * stage);
            }
        }
        let mut upload = ctx.bulk_upload();
        let mut stages = Vec::with_capacity(conv_names.len());
        for (position, name_index) in conv_names.iter().enumerate() {
            let name = format!("model.encoder.subsampler.layers.{name_index}");
            // Stages after the input conv alternate depthwise and pointwise.
            let depthwise = position > 0 && position % 2 == 1;
            if position > 0 && !depthwise {
                stages.push(SubsamplerStage::Pointwise(Dense::load(
                    &mut upload,
                    store,
                    "subsampler-pw",
                    &format!("{name}.weight"),
                    Some(&format!("{name}.bias")),
                    true,
                )?));
                continue;
            }
            let (weight, shape) = upload_f32_tensor(&mut upload, store, &format!("{name}.weight"))?;
            ensure_stage!(
                CohereAsrError::weights,
                shape.len() == 4,
                "{name}: expected a 4-D conv weight, got {shape:?}"
            );
            let bias = upload_vector(&mut upload, store, &format!("{name}.bias"))?;
            stages.push(SubsamplerStage::Conv {
                weight,
                bias,
                depthwise,
            });
        }
        ensure_stage!(
            CohereAsrError::weights,
            stages.len() == config.subsampler_conv_count(),
            "subsampler has {} convolutions, expected {}",
            stages.len(),
            config.subsampler_conv_count()
        );
        let _ = channels;
        // `[hidden, channels * freq]`, permuted from the checkpoint's
        // `[channel][freq]` column order to the activation's `[freq][channel]`.
        let (words, linear_shape) =
            store.get_bf16_words_bytes("model.encoder.subsampler.linear.weight")?;
        ensure_stage!(
            CohereAsrError::weights,
            linear_shape.len() == 2
                && linear_shape[1].is_multiple_of(config.subsampling_conv_channels),
            "subsampler linear has shape {linear_shape:?}"
        );
        let (linear_n, linear_k) = (linear_shape[0], linear_shape[1]);
        let permuted = permute_bf16_columns(
            &words,
            linear_n,
            config.subsampling_conv_channels,
            linear_k / config.subsampling_conv_channels,
        )?;
        let linear = Dense {
            w: upload.upload_bytes("subsampler-linear", &permuted)?,
            scale: None,
            int8: false,
            n: linear_n,
            k: linear_k,
            bias: Some(upload_vector(
                &mut upload,
                store,
                "model.encoder.subsampler.linear.bias",
            )?),
        };
        upload.flush()?;

        let mut layers = Vec::with_capacity(layer_count);
        for index in 0..layer_count {
            let prefix = format!("model.encoder.layers.{index}");
            let mut upload = ctx.bulk_upload();
            let ff1_gate_up = Dense::load_gate_up(
                &mut upload,
                store,
                "ff1-gate-up",
                &format!("{prefix}.feed_forward1"),
                config.mlp_bias,
                true,
            )?;
            let ff1_down = Dense::load(
                &mut upload,
                store,
                "ff1-down",
                &format!("{prefix}.feed_forward1.down_proj.weight"),
                config
                    .mlp_bias
                    .then(|| format!("{prefix}.feed_forward1.down_proj.bias"))
                    .as_deref(),
                true,
            )?;
            let ff2_gate_up = Dense::load_gate_up(
                &mut upload,
                store,
                "ff2-gate-up",
                &format!("{prefix}.feed_forward2"),
                config.mlp_bias,
                true,
            )?;
            let ff2_down = Dense::load(
                &mut upload,
                store,
                "ff2-down",
                &format!("{prefix}.feed_forward2.down_proj.weight"),
                config
                    .mlp_bias
                    .then(|| format!("{prefix}.feed_forward2.down_proj.bias"))
                    .as_deref(),
                true,
            )?;
            let attn = EncoderAttention {
                qkv: Dense::load_qkv(
                    &mut upload,
                    store,
                    "attn-qkv",
                    &prefix,
                    config.attention_bias,
                    true,
                )?,
                o: Dense::load(
                    &mut upload,
                    store,
                    "attn-o",
                    &format!("{prefix}.self_attn.o_proj.weight"),
                    config
                        .attention_output_bias
                        .then(|| format!("{prefix}.self_attn.o_proj.bias"))
                        .as_deref(),
                    true,
                )?,
                q_norm: upload_vector(
                    &mut upload,
                    store,
                    &format!("{prefix}.self_attn.q_norm.weight"),
                )?,
                k_norm: upload_vector(
                    &mut upload,
                    store,
                    &format!("{prefix}.self_attn.k_norm.weight"),
                )?,
            };
            let (dw, dw_bias) = fold_depthwise(
                &mut upload,
                store,
                &prefix,
                config.hidden_size,
                config.conv_kernel_size,
                config.convolution_bias,
            )?;
            let conv = EncoderConv {
                pw1: Dense::load(
                    &mut upload,
                    store,
                    "conv-pw1",
                    &format!("{prefix}.conv.pointwise_conv1.weight"),
                    config
                        .convolution_bias
                        .then(|| format!("{prefix}.conv.pointwise_conv1.bias"))
                        .as_deref(),
                    true,
                )?,
                pw2: Dense::load(
                    &mut upload,
                    store,
                    "conv-pw2",
                    &format!("{prefix}.conv.pointwise_conv2.weight"),
                    config
                        .convolution_bias
                        .then(|| format!("{prefix}.conv.pointwise_conv2.bias"))
                        .as_deref(),
                    true,
                )?,
                dw,
                dw_bias,
            };
            let layer = EncoderLayer {
                ff1_gate_up,
                ff1_down,
                ff2_gate_up,
                ff2_down,
                attn,
                conv,
                norm_ff1: upload_vector(
                    &mut upload,
                    store,
                    &format!("{prefix}.norm_feed_forward1.weight"),
                )?,
                norm_attn: upload_vector(
                    &mut upload,
                    store,
                    &format!("{prefix}.norm_self_att.weight"),
                )?,
                norm_conv: upload_vector(
                    &mut upload,
                    store,
                    &format!("{prefix}.norm_conv.weight"),
                )?,
                norm_ff2: upload_vector(
                    &mut upload,
                    store,
                    &format!("{prefix}.norm_feed_forward2.weight"),
                )?,
            };
            upload.flush()?;
            layers.push(layer);
        }

        let mut upload = ctx.bulk_upload();
        let out_norm = upload_vector(&mut upload, store, "model.encoder.out_norm.weight")?;
        let (cos_values, sin_values) = rope_halves(
            config.head_dim(),
            config.rope_theta(),
            config.max_position_embeddings,
        )?;
        let cos = upload.upload_bytes("enc-rope-cos", bytemuck::cast_slice(&cos_values))?;
        let sin = upload.upload_bytes("enc-rope-sin", bytemuck::cast_slice(&sin_values))?;
        upload.finish()?;

        // Validate the geometry the kernels assume.
        ensure_stage!(
            CohereAsrError::config,
            config.hidden_size.is_multiple_of(2) && config.intermediate_size.is_multiple_of(2),
            "encoder hidden_size and intermediate_size must be even"
        );
        ensure_stage!(
            CohereAsrError::config,
            config.head_dim() > 0,
            "encoder head_dim must be positive"
        );
        // Resolve the attention plan once, from the context's own capability
        // snapshot. The packed-`qkv` FlashAttention path additionally needs
        // `kv_heads == heads`, so the three blocks of one row are equally
        // wide. No tile fitting this adapter means the streaming fallback —
        // a plan, not a dispatch-time error.
        let attn_plan = match ctx.flash_tile(config.head_dim()) {
            Some(tile) if config.num_kv_heads() == config.num_attention_heads => {
                EncoderAttnPlan::Flash(tile)
            }
            _ => EncoderAttnPlan::Streaming,
        };

        Ok(Self {
            weights: EncoderWeights {
                layers,
                subsampler: Subsampler { stages, linear },
                out_norm,
            },
            config: config.clone(),
            scratch: None,
            cos,
            sin,
            ff_scale: config.feed_forward_residual_scale,
            eps: config.rms_norm_eps as f32,
            frames: 0,
            spans: Vec::new(),
            slot: 1,
            normed_output: false,
            attn_plan,
            captured_timestamp: false,
            captured_boundary: false,
        })
    }

    pub fn config(&self) -> &EncoderConfig {
        &self.config
    }

    /// Whether a packed multi-chunk batch can run this checkpoint's attention.
    ///
    /// The shared-memory encoder attention that carries per-chunk `q_off` and
    /// `kv_off` needs a head width that is a multiple of a warp (so one lane owns
    /// one key) and grouped KV equal to the query heads (so one warp covers the
    /// whole key row). Both published checkpoints satisfy this; a checkpoint that
    /// does not stays on the one-chunk-at-a-time path.
    pub fn supports_packed_batch(&self) -> bool {
        let dim = self.config.head_dim();
        dim >= 32
            && dim.is_multiple_of(32)
            && self.config.num_kv_heads() == self.config.num_attention_heads
    }

    pub fn num_layers(&self) -> usize {
        self.weights.layers.len()
    }

    /// Frames of the last pass.
    pub fn frames(&self) -> usize {
        self.frames
    }

    /// The raw residual stream of the last pass: the subsampler output with
    /// `max_layer == None` and `last_layer = Some(_)`, or that block's output.
    pub fn residual(&self) -> &wgpu::Buffer {
        &self.scratch.as_ref().expect("a pass ran").x
    }

    /// `[frames, hidden]` after `out_norm`, or the raw last block when the pass
    /// stopped early.
    pub fn hidden(&self) -> &wgpu::Buffer {
        &self.scratch.as_ref().expect("a pass ran").final_hidden
    }

    /// The captured `word_timestamp_layer` block output, when requested.
    pub fn timestamp_hidden(&self) -> Option<&wgpu::Buffer> {
        self.captured_timestamp
            .then(|| &self.scratch.as_ref().expect("a pass ran").timestamp)
    }

    /// The captured `word_boundary_layer` block output, when requested.
    pub fn boundary_hidden(&self) -> Option<&wgpu::Buffer> {
        self.captured_boundary
            .then(|| &self.scratch.as_ref().expect("a pass ran").boundary)
    }

    pub fn normed_output(&self) -> bool {
        self.normed_output
    }

    /// The raw `[mel_frames, mel_bins]` features of the last pass, one padded
    /// row per chunk of the batch.
    pub fn features(&self) -> &wgpu::Buffer {
        &self.scratch.as_ref().expect("a pass ran").features
    }

    /// Rows of [`Self::features`] one chunk owns.
    pub fn feature_rows(&self) -> usize {
        self.scratch.as_ref().expect("a pass ran").feat_slot
    }

    /// Where each chunk of the last batch lives in the packed buffers.
    pub fn spans(&self) -> &[BatchSpan] {
        &self.spans
    }

    /// Rows the dense projections of the last batch ran over (all chunks' slots
    /// back to back).
    pub fn packed_rows(&self) -> usize {
        self.scratch.as_ref().expect("a pass ran").chunks * self.slot
    }

    /// Scratch bytes one packed row costs: every `[rows, *]` activation buffer
    /// the Conformer block touches (`x`, two `glu` columns, two FFN widths, ...).
    pub fn bytes_per_packed_row(&self) -> usize {
        let h = self.config.hidden_size;
        4 * (15 * h + 3 * self.config.intermediate_size)
    }

    /// How many chunks of `mel_frames` may be packed into one batch without the
    /// scratch exceeding `budget` bytes.
    ///
    /// Packing is what turns a lone chunk's `M = ~375` GEMM into a batch at the
    /// tile's full throughput, but it is also linear in scratch VRAM, so a long
    /// audio must pack a few chunks at a time rather than all thirty at once.
    pub fn chunks_for_budget(&self, mel_frames: usize, budget: usize) -> usize {
        let (tout, _) = subsampler_frames(&self.config, mel_frames, mel_frames);
        let align = packed_frame_alignment(&self.config);
        let slot = tout.max(1).div_ceil(align) * align;
        (budget / (slot * self.bytes_per_packed_row()).max(1)).max(1)
    }

    /// Run one chunk of `[mel_frames, mel_bins]` log-Mel frames.
    ///
    /// `valid_mel` is the chunk's own frame count (the rest of the padded row
    /// is masked). `max_layer` stops after that block and skips `out_norm`;
    /// `capture` lists the block indices whose raw output is kept.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        ctx: &mut GpuContext,
        kernels: &Kernels,
        features: &[f32],
        mel_frames: usize,
        valid_mel: usize,
        max_layer: Option<usize>,
        capture: EncoderCapture,
    ) -> Result<()> {
        self.forward_batch(
            ctx,
            kernels,
            &[EncoderChunk {
                features,
                valid_mel,
            }],
            mel_frames,
            max_layer,
            capture,
        )
    }

    /// Run a packed micro-batch of chunks that all share one padded
    /// `mel_frames`.
    ///
    /// Every dense projection and elementwise op runs over all chunks at once
    /// (so the `128x64` BF16 tile is fed `M = chunks * slot` rows instead of one
    /// chunk's few hundred); the three sequence operations (QK-norm + RoPE,
    /// self-attention, depthwise convolution) run once per chunk over its own
    /// rows, so no chunk can see another's frames. Layers are submitted in
    /// slices without waiting between them — only the uniform ring and the WDDM
    /// watchdog bound how much may be in flight — so the batch costs one
    /// pipeline drain instead of one per layer group.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch(
        &mut self,
        ctx: &mut GpuContext,
        kernels: &Kernels,
        chunks: &[EncoderChunk<'_>],
        mel_frames: usize,
        max_layer: Option<usize>,
        capture: EncoderCapture,
    ) -> Result<()> {
        let mel_bins = self.config.num_mel_bins;
        ensure_stage!(
            CohereAsrError::options,
            !chunks.is_empty() && mel_frames > 0,
            "the encoder needs at least one chunk of positive length"
        );
        for chunk in chunks {
            ensure_stage!(
                CohereAsrError::options,
                chunk.features.len() == mel_frames * mel_bins,
                "encoder got {} values for [{mel_frames}, {mel_bins}] mel frames",
                chunk.features.len()
            );
            ensure_stage!(
                CohereAsrError::options,
                chunk.valid_mel > 0 && chunk.valid_mel <= mel_frames,
                "valid mel frame count {} is outside 1..={mel_frames}",
                chunk.valid_mel
            );
        }

        self.prepare(ctx, mel_frames, chunks)?;
        let (feat_slot, slot) = {
            let scratch = self.scratch.as_ref().expect("scratch exists");
            (scratch.feat_slot, scratch.slot)
        };
        {
            let scratch = self.scratch.as_ref().expect("scratch exists");
            for (index, chunk) in chunks.iter().enumerate() {
                ctx.queue().write_buffer(
                    &scratch.features,
                    (index * feat_slot * mel_bins * 4) as u64,
                    bytemuck::cast_slice(chunk.features),
                );
            }
        }

        let mut encoder = ctx.encoder("encoder-subsampler");
        for (index, chunk) in chunks.iter().enumerate() {
            self.run_subsampler_chunk(
                ctx,
                kernels,
                &mut encoder,
                index * slot,
                index * feat_slot,
                mel_frames,
                chunk.valid_mel,
            )?;
        }
        ctx.submit(encoder)?;

        let rows = chunks.len() * slot;
        let spans = self.spans.clone();
        let last = max_layer.map_or(self.weights.layers.len(), |layer| {
            (layer + 1).min(self.weights.layers.len())
        });
        // Bound every command buffer well under the WDDM watchdog: a slice of
        // ~1500 packed rows per layer keeps one 128-row-tile GEMM batch near
        // 30 ms, so six layers stay inside ~200 ms.
        let per_slice =
            (LAYERS_PER_SUBMIT * PACKED_LAYER_ROWS / rows.max(1)).clamp(1, LAYERS_PER_SUBMIT);
        let mut start = 0usize;
        let mut queued = 0usize;
        while start < last {
            let stop = (start + per_slice).min(last);
            let mut encoder = ctx.encoder_continuing("encoder-layers");
            {
                // One compute pass for the whole slice: `wgpu` hazard-synchronises
                // storage buffers between dispatches inside a pass, so the slice
                // costs one pass instead of one per dispatch.
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("encoder-layers"),
                    timestamp_writes: None,
                });
                for index in start..stop {
                    let cap_ts = capture.timestamp_layer == Some(index);
                    let cap_bd = capture.boundary_layer == Some(index);
                    self.run_layer(ctx, kernels, &mut pass, index, rows, &spans, cap_ts, cap_bd)?;
                }
            }
            ctx.submit_async(encoder);
            start = stop;
            queued += 1;
            // Drain on the slice budget, and as soon as the ring is mostly
            // handed out: the slots of an in-flight submission stay live.
            if queued >= ASYNC_SLICES || ctx.ring_nearly_full() {
                ctx.drain()?;
                queued = 0;
            }
        }
        // `drain` waits for every queued slice and recycles the uniform ring, so
        // the final `out_norm` slice can use a fresh `encoder`.
        ctx.drain()?;

        self.captured_timestamp = capture.timestamp_layer.is_some();
        self.captured_boundary = capture.boundary_layer.is_some();
        self.normed_output = max_layer.is_none();
        let mut encoder = ctx.encoder("encoder-out");
        if max_layer.is_none() {
            let scratch = self.scratch.as_ref().expect("scratch exists");
            kernels.rms_norm(
                ctx,
                &mut encoder,
                &RmsNorm {
                    rows,
                    dim: self.config.hidden_size,
                    eps: self.eps,
                    x: &scratch.x,
                    weight: &self.weights.out_norm,
                    out: &scratch.final_hidden,
                },
            )?;
        } else {
            kernels.copy_at(
                ctx,
                &mut encoder,
                rows * self.config.hidden_size,
                &self.scratch.as_ref().expect("scratch exists").x,
                0,
                &self.scratch.as_ref().expect("scratch exists").final_hidden,
                0,
            )?;
        }
        ctx.submit(encoder)?;
        Ok(())
    }

    /// Allocate (or grow) the scratch for a packed batch of `chunks`.
    fn prepare(
        &mut self,
        ctx: &GpuContext,
        mel_frames: usize,
        chunks: &[EncoderChunk<'_>],
    ) -> Result<()> {
        let mel_bins = self.config.num_mel_bins;
        let align = packed_frame_alignment(&self.config);
        let round = |value: usize| value.max(1).div_ceil(align) * align;
        let (tout, _) = subsampler_frames(&self.config, mel_frames, mel_frames);
        let slot = round(tout);
        let feat_slot = round(mel_frames);
        let count = chunks.len();
        let rebuild = match &self.scratch {
            None => true,
            Some(scratch) => {
                scratch.mel_bins != mel_bins
                    || scratch.mel_frames < mel_frames
                    || scratch.frames_cap < count.max(1) * slot
                    || scratch.features.size() < (count.max(1) * feat_slot * mel_bins * 4) as u64
                    || scratch.spans.size() < (count.max(1) * 2 * 4) as u64
                    || scratch.masked.size() < (mel_frames * mel_bins * 4) as u64
            }
        };
        if rebuild {
            // Drop before allocating: peak VRAM never doubles.
            self.scratch = None;
            self.scratch = Some(EncoderScratch::new(
                ctx,
                &self.config,
                mel_frames,
                chunks
                    .iter()
                    .map(|chunk| chunk.valid_mel)
                    .max()
                    .unwrap_or(1),
                count,
                feat_slot,
                slot,
                matches!(self.attn_plan, EncoderAttnPlan::Streaming),
            ));
        }
        let mut spans = Vec::with_capacity(count);
        for (index, chunk) in chunks.iter().enumerate() {
            let (_, latent) = subsampler_frames(&self.config, mel_frames, chunk.valid_mel);
            spans.push(BatchSpan {
                base: index * slot,
                frames: latent.max(1),
            });
        }
        let scratch = self.scratch.as_mut().expect("scratch exists");
        scratch.mel_bins = mel_bins;
        scratch.tout = tout;
        scratch.chunks = count.max(1);
        scratch.slot = slot;
        scratch.feat_slot = feat_slot;
        scratch.latent = spans.iter().map(|span| span.frames).max().unwrap_or(1);
        let needed = count.max(1) * scratch.slot;
        ensure_stage!(
            CohereAsrError::options,
            needed <= scratch.frames_cap
                && count * scratch.feat_slot * mel_bins * 4 <= scratch.features.size() as usize,
            "scratch of {} frames cannot hold {needed} packed frames",
            scratch.frames_cap
        );
        self.slot = scratch.slot;
        // Publish `(base, frames)` of every chunk: each chunk-batched dispatch
        // (QK-norm/RoPE, FlashAttention, GLU, depthwise convolution) reads it
        // through `wid.z` instead of being dispatched once per chunk.
        let words: Vec<u32> = spans
            .iter()
            .flat_map(|span| [span.base as u32, span.frames as u32])
            .collect();
        ctx.queue()
            .write_buffer(&scratch.spans, 0, bytemuck::cast_slice(&words));
        self.spans = spans;
        // `frames()` keeps its single-chunk meaning: chunk 0's own frames.
        self.frames = self.spans.first().map_or(1, |span| span.frames);
        Ok(())
    }

    /// The 2-D subsampler, `Conv2d(k=3, s=2, p=1) -> SiLU` per stage.
    #[allow(clippy::too_many_arguments)]
    fn run_subsampler_chunk(
        &mut self,
        ctx: &mut GpuContext,
        kernels: &Kernels,
        encoder: &mut wgpu::CommandEncoder,
        frame_base: usize,
        feature_base: usize,
        mel_frames: usize,
        valid_mel: usize,
    ) -> Result<()> {
        let config = &self.config;
        let mel_bins = config.num_mel_bins;
        let stride = config.subsampling_conv_stride;
        let kernel = config.subsampling_conv_kernel_size;
        let padding = (kernel - 1) / 2;
        let scratch = self.scratch.as_ref().expect("scratch exists");
        // The reference zeroes the padded mel rows before the first convolution.
        kernels.copy_at(
            ctx,
            encoder,
            mel_frames * mel_bins,
            &scratch.features,
            feature_base * mel_bins,
            &scratch.masked,
            0,
        )?;
        kernels.mask_zero_rows(
            ctx,
            encoder,
            mel_frames,
            valid_mel,
            mel_bins,
            &scratch.masked,
        )?;

        let mut time = mel_frames;
        let mut freq = mel_bins;
        let mut valid = valid_mel;
        let mut source = &scratch.masked;
        let mut uses_a = true;
        for (stage_index, stage) in self.weights.subsampler.stages.iter().enumerate() {
            let in_ch = if stage_index == 0 {
                1
            } else {
                config.subsampling_conv_channels
            };
            let out_ch = config.subsampling_conv_channels;
            let target = if uses_a {
                &scratch.conv_b
            } else {
                &scratch.conv_a
            };
            match stage {
                SubsamplerStage::Pointwise(dense) => {
                    // `[time, freq, channels] -> [time * freq, channels] @
                    // [out, in]^T`, then the stage's SiLU and the padding mask.
                    kernels.gemm_auto_silu(
                        ctx,
                        encoder,
                        &Gemm {
                            scale: dense.scale.as_ref(),
                            m: time * freq,
                            n: out_ch,
                            k: in_ch,
                            a: source,
                            w: &dense.w,
                            bias: dense.bias.as_ref(),
                            c: target,
                            alpha: 1.0,
                            beta: 0.0,
                            a_offset: 0,
                            c_offset: 0,
                        },
                    )?;
                    kernels.mask_zero_rows(ctx, encoder, time, valid, out_ch * freq, target)?;
                }
                SubsamplerStage::Conv {
                    weight,
                    bias,
                    depthwise,
                } => {
                    let (groups, k, s, p) = if *depthwise {
                        (out_ch, kernel, stride, padding)
                    } else {
                        (1, kernel, stride, padding)
                    };
                    // The output shape follows *this* stage's own kernel/stride.
                    let out_time = SubsamplerConv::out_len(time, k, s, p);
                    let out_freq = SubsamplerConv::out_len(freq, k, s, p);
                    kernels.conv2d(
                        ctx,
                        encoder,
                        &SubsamplerConv {
                            time,
                            freq,
                            in_ch,
                            out_ch,
                            kernel: k,
                            stride: s,
                            padding: p,
                            groups,
                            valid,
                            // The reference applies each stage's SiLU after its
                            // last convolution: the input convolution ends its
                            // own stage, a depthwise convolution does not.
                            silu: !*depthwise,
                            x: source,
                            weight,
                            bias: Some(bias),
                            out: target,
                        },
                    )?;
                    time = out_time;
                    freq = out_freq;
                    valid = SubsamplerConv::out_len(valid, k, s, p);
                }
            }
            source = target;
            uses_a = !uses_a;
        }
        // `[tout, channels * freq] -> [tout, hidden]`.
        let flat = config.subsampler_flat_width();
        ensure_stage!(
            CohereAsrError::weights,
            self.weights.subsampler.linear.k == flat,
            "subsampler linear expects {flat} inputs, has {}",
            self.weights.subsampler.linear.k
        );
        let scratch = self.scratch.as_ref().expect("scratch exists");
        kernels.gemm_auto(
            ctx,
            encoder,
            &Gemm {
                scale: self.weights.subsampler.linear.scale.as_ref(),
                m: time,
                n: self.weights.subsampler.linear.n,
                k: self.weights.subsampler.linear.k,
                a: source,
                w: &self.weights.subsampler.linear.w,
                bias: self.weights.subsampler.linear.bias.as_ref(),
                c: &scratch.x,
                alpha: 1.0,
                beta: 0.0,
                a_offset: 0,
                c_offset: frame_base * self.weights.subsampler.linear.n,
            },
        )?;
        Ok(())
    }

    /// One Conformer block over a packed batch, recorded into **one** compute
    /// pass.
    ///
    /// 19 dispatches instead of ~25 plus one per chunk per sequence op:
    ///
    /// * the three attention projections are one wide GEMM into one packed
    ///   `qkv`, and the two per-head norms rotate that buffer **in place**;
    /// * every Macaron/attention/convolution residual is fused into its GEMM's
    ///   epilogue (`(acc + bias) * alpha + beta * C`), which removes four full
    ///   read-modify-write passes over `[rows, hidden]` per layer;
    /// * the QK-norm/RoPE, the FlashAttention pass, the GLU and the depthwise
    ///   convolution each run **once for every chunk of the batch** (`wid.z` over
    ///   the `spans` buffer) instead of once per chunk.
    ///
    /// Everything lands in one `ComputePass`, whose dispatches `wgpu`
    /// hazard-synchronises internally, so a layer costs one pass instead of
    /// nineteen.
    #[allow(clippy::too_many_arguments)]
    fn run_layer(
        &mut self,
        ctx: &mut GpuContext,
        kernels: &Kernels,
        pass: &mut wgpu::ComputePass<'_>,
        index: usize,
        rows: usize,
        spans: &[BatchSpan],
        capture_timestamp: bool,
        capture_boundary: bool,
    ) -> Result<()> {
        let config = &self.config;
        let hidden = config.hidden_size;
        let inter = config.intermediate_size;
        let heads = config.num_attention_heads;
        let kv_heads = config.num_kv_heads();
        let dim = config.head_dim();
        let scale = (dim as f32).powf(-0.5);
        let eps = self.eps;
        let scratch = self.scratch.as_ref().expect("scratch exists");
        let layer = &self.weights.layers[index];
        ensure_stage!(
            CohereAsrError::config,
            kv_heads * dim == hidden,
            "the packed encoder needs grouped-KV width == hidden ({} vs {hidden})",
            kv_heads * dim
        );
        let max_frames = spans
            .iter()
            .map(|span| span.frames)
            .max()
            .unwrap_or(1)
            .max(1);
        let chunks = spans.len().max(1);

        fn rms<'a>(
            x: &'a wgpu::Buffer,
            weight: &'a wgpu::Buffer,
            out: &'a wgpu::Buffer,
            rows: usize,
            dim: usize,
            eps: f32,
        ) -> RmsNorm<'a> {
            RmsNorm {
                rows,
                dim,
                eps,
                x,
                weight,
                out,
            }
        }

        // Macaron half-layer 1.
        kernels.rms_norm(
            ctx,
            pass,
            &rms(
                &scratch.x,
                &layer.norm_ff1,
                &scratch.normed,
                rows,
                hidden,
                eps,
            ),
        )?;
        Self::ffn(
            ctx,
            kernels,
            pass,
            &layer.ff1_gate_up,
            &layer.ff1_down,
            inter,
            rows,
            &scratch.normed,
            &scratch.ff,
            &scratch.act,
            &scratch.x,
            self.ff_scale,
        )?;

        // Self-attention: one wide QKV projection, its in-place per-head norms,
        // then one FlashAttention dispatch for the whole batch.
        kernels.rms_norm(
            ctx,
            pass,
            &rms(
                &scratch.x,
                &layer.norm_attn,
                &scratch.normed,
                rows,
                hidden,
                eps,
            ),
        )?;
        kernels.gemm_auto(
            ctx,
            pass,
            &Gemm {
                scale: layer.attn.qkv.scale.as_ref(),
                m: rows,
                n: layer.attn.qkv.n,
                k: hidden,
                a: &scratch.normed,
                w: &layer.attn.qkv.w,
                bias: layer.attn.qkv.bias.as_ref(),
                c: &scratch.qkv,
                alpha: 1.0,
                beta: 0.0,
                a_offset: 0,
                c_offset: 0,
            },
        )?;
        kernels.qkv_norm_rope(
            ctx,
            pass,
            &QkvNorm {
                row_stride: layer.attn.qkv.n,
                heads,
                head_dim: dim,
                col_base: 0,
                eps,
                frames: max_frames,
                chunks,
                spans: &scratch.spans,
                qkv: &scratch.qkv,
                weight: &layer.attn.q_norm,
                cos: &self.cos,
                sin: &self.sin,
            },
        )?;
        kernels.qkv_norm_rope(
            ctx,
            pass,
            &QkvNorm {
                row_stride: layer.attn.qkv.n,
                heads: kv_heads,
                head_dim: dim,
                col_base: heads * dim,
                eps,
                frames: max_frames,
                chunks,
                spans: &scratch.spans,
                qkv: &scratch.qkv,
                weight: &layer.attn.k_norm,
                cos: &self.cos,
                sin: &self.sin,
            },
        )?;
        match self.attn_plan {
            EncoderAttnPlan::Flash(tile) => {
                kernels.flash_attn(
                    ctx,
                    pass,
                    &FlashAttn {
                        tile,
                        hidden,
                        heads,
                        head_dim: dim,
                        frames: max_frames,
                        chunks,
                        scale,
                        qkv: &scratch.qkv,
                        spans: &scratch.spans,
                        out: &scratch.attn,
                    },
                )?;
            }
            EncoderAttnPlan::Streaming => {
                // No FlashAttention tile fits this adapter (or the checkpoint
                // groups KV): the
                // packed buffer is unpacked once, then each chunk attends over
                // its own rows.
                let unpacked = scratch
                    .unpacked
                    .as_ref()
                    .expect("the fallback allocates its q/k/v buffers");
                for (x, offset, width) in [
                    (&unpacked.q, 0usize, heads * dim),
                    (&unpacked.k, heads * dim, kv_heads * dim),
                    (&unpacked.v, heads * dim + kv_heads * dim, kv_heads * dim),
                ] {
                    kernels.row_copy(
                        ctx,
                        pass,
                        rows,
                        width,
                        layer.attn.qkv.n,
                        width,
                        &scratch.qkv,
                        x,
                        offset,
                        0,
                    )?;
                }
                for span in spans {
                    kernels.encoder_attn(
                        ctx,
                        pass,
                        &Attention {
                            slots: 1,
                            q_len: span.frames,
                            heads,
                            kv_heads,
                            head_dim: dim,
                            kv_len: span.frames,
                            kv_alloc: span.frames,
                            kv_valid: span.frames,
                            kv_valid_per_lane: None,
                            pos_offset: 0,
                            kv_offset: span.base,
                            scale,
                            causal: false,
                            q: &unpacked.q,
                            k: &unpacked.k,
                            v: &unpacked.v,
                            kv_packed: false,
                            finished: None,
                            slot_map: &scratch.slot_map,
                            out: &scratch.attn,
                            q_offset: span.base,
                        },
                    )?;
                }
            }
        }
        kernels.gemm_auto(
            ctx,
            pass,
            &Gemm {
                scale: layer.attn.o.scale.as_ref(),
                m: rows,
                n: hidden,
                k: hidden,
                a: &scratch.attn,
                w: &layer.attn.o.w,
                bias: layer.attn.o.bias.as_ref(),
                c: &scratch.x,
                alpha: 1.0,
                beta: 1.0,
                a_offset: 0,
                c_offset: 0,
            },
        )?;

        // Convolution module.
        kernels.rms_norm(
            ctx,
            pass,
            &rms(
                &scratch.x,
                &layer.norm_conv,
                &scratch.normed,
                rows,
                hidden,
                eps,
            ),
        )?;
        Self::project(
            ctx,
            kernels,
            pass,
            &layer.conv.pw1,
            rows,
            &scratch.normed,
            &scratch.glu,
        )?;
        kernels.glu_mask(
            ctx,
            pass,
            &GluMask {
                frames: max_frames,
                hidden,
                valid: max_frames,
                frame_offset: 0,
                spans: Some(&scratch.spans),
                x: &scratch.glu,
                out: &scratch.dw,
            },
        )?;
        kernels.depthwise_conv1d_silu(
            ctx,
            pass,
            &DepthwiseConv1d {
                frames: max_frames,
                channels: hidden,
                kernel: config.conv_kernel_size,
                padding: config.conv_kernel_size / 2,
                frame_offset: 0,
                spans: Some(&scratch.spans),
                x: &scratch.dw,
                weight: &layer.conv.dw,
                bias: &layer.conv.dw_bias,
                out: &scratch.glu,
            },
        )?;
        kernels.gemm_auto(
            ctx,
            pass,
            &Gemm {
                scale: layer.conv.pw2.scale.as_ref(),
                m: rows,
                n: hidden,
                k: layer.conv.pw2.k,
                a: &scratch.glu,
                w: &layer.conv.pw2.w,
                bias: layer.conv.pw2.bias.as_ref(),
                c: &scratch.x,
                alpha: 1.0,
                beta: 1.0,
                a_offset: 0,
                c_offset: 0,
            },
        )?;

        // Macaron half-layer 2.
        kernels.rms_norm(
            ctx,
            pass,
            &rms(
                &scratch.x,
                &layer.norm_ff2,
                &scratch.normed,
                rows,
                hidden,
                eps,
            ),
        )?;
        Self::ffn(
            ctx,
            kernels,
            pass,
            &layer.ff2_gate_up,
            &layer.ff2_down,
            inter,
            rows,
            &scratch.normed,
            &scratch.ff,
            &scratch.act,
            &scratch.x,
            self.ff_scale,
        )?;

        if capture_timestamp {
            kernels.copy_at(
                ctx,
                pass,
                rows * hidden,
                &scratch.x,
                0,
                &scratch.timestamp,
                0,
            )?;
        }
        if capture_boundary {
            kernels.copy_at(
                ctx,
                pass,
                rows * hidden,
                &scratch.x,
                0,
                &scratch.boundary,
                0,
            )?;
        }
        Ok(())
    }

    /// `C = x @ W^T + bias` into `out` (`m = frames`).
    fn project(
        ctx: &mut GpuContext,
        kernels: &Kernels,
        pass: &mut wgpu::ComputePass<'_>,
        dense: &Dense,
        frames: usize,
        x: &wgpu::Buffer,
        out: &wgpu::Buffer,
    ) -> Result<()> {
        kernels.gemm_auto(
            ctx,
            pass,
            &Gemm {
                scale: dense.scale.as_ref(),
                m: frames,
                n: dense.n,
                k: dense.k,
                a: x,
                w: &dense.w,
                bias: dense.bias.as_ref(),
                c: out,
                alpha: 1.0,
                beta: 0.0,
                a_offset: 0,
                c_offset: 0,
            },
        )
    }

    /// `residual += ff_scale * (down(swiglu(gate_up(x))) + bias)`, with the
    /// scaling and the residual fused into the `down` projection's epilogue.
    #[allow(clippy::too_many_arguments)]
    fn ffn(
        ctx: &mut GpuContext,
        kernels: &Kernels,
        pass: &mut wgpu::ComputePass<'_>,
        gate_up: &Dense,
        down: &Dense,
        inter: usize,
        frames: usize,
        normed: &wgpu::Buffer,
        ff: &wgpu::Buffer,
        act: &wgpu::Buffer,
        residual: &wgpu::Buffer,
        scale: f32,
    ) -> Result<()> {
        kernels.gemm_auto(
            ctx,
            pass,
            &Gemm {
                scale: gate_up.scale.as_ref(),
                m: frames,
                n: gate_up.n,
                k: gate_up.k,
                a: normed,
                w: &gate_up.w,
                bias: gate_up.bias.as_ref(),
                c: ff,
                alpha: 1.0,
                beta: 0.0,
                a_offset: 0,
                c_offset: 0,
            },
        )?;
        kernels.swiglu(
            ctx,
            pass,
            &Swiglu {
                rows: frames,
                width: inter,
                concatenated: true,
                gate: ff,
                up: kernels.zeros(),
                out: act,
            },
        )?;
        kernels.gemm_auto(
            ctx,
            pass,
            &Gemm {
                scale: down.scale.as_ref(),
                m: frames,
                n: down.n,
                k: down.k,
                a: act,
                w: &down.w,
                bias: down.bias.as_ref(),
                c: residual,
                alpha: scale,
                beta: 1.0,
                a_offset: 0,
                c_offset: 0,
            },
        )
    }
}

/// Fold `conv.norm` (`BatchNorm1d`) into the depthwise convolution and transpose
/// it to the `[kernel, channels]` form [`DepthwiseConv1d`] reads.
fn fold_depthwise(
    upload: &mut BulkUpload<'_>,
    store: &WeightStore,
    prefix: &str,
    channels: usize,
    kernel: usize,
    has_bias: bool,
) -> Result<(wgpu::Buffer, wgpu::Buffer)> {
    let (weight, shape) = store.get_f32(&format!("{prefix}.conv.depthwise_conv.weight"))?;
    let bias = if has_bias {
        Some(
            store
                .get_f32(&format!("{prefix}.conv.depthwise_conv.bias"))?
                .0,
        )
    } else {
        None
    };
    let (bn_weight, _) = store.get_f32(&format!("{prefix}.conv.norm.weight"))?;
    let (bn_bias, _) = store.get_f32(&format!("{prefix}.conv.norm.bias"))?;
    let (bn_mean, _) = store.get_f32(&format!("{prefix}.conv.norm.running_mean"))?;
    let (bn_var, _) = store.get_f32(&format!("{prefix}.conv.norm.running_var"))?;
    let (folded, folded_bias) = fold_batch_norm_into_dw_conv1d(
        &weight,
        &shape,
        bias.as_deref(),
        &bn_weight,
        &bn_bias,
        &bn_mean,
        &bn_var,
        1e-5,
    )?;
    let mut transposed = vec![0.0f32; kernel * channels];
    for c in 0..channels {
        for tap in 0..kernel {
            transposed[tap * channels + c] = folded[c * kernel + tap];
        }
    }
    let dw = upload.upload_bytes("conv-dw", bytemuck::cast_slice(&transposed))?;
    let bias = upload.upload_bytes("conv-dw-bias", bytemuck::cast_slice(&folded_bias))?;
    Ok((dw, bias))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::CohereAsrConfig;
    use crate::cpu_encoder::CohereEncoderCpu;
    use crate::gpu::{DeviceSelector, GpuContext};
    use crate::gpu_kernels::Kernels;
    use crate::mel::FeatureExtractor;

    pub(super) fn fixture() -> Option<(CohereAsrConfig, crate::mel::MelFeatures, WeightStore)> {
        let dir = crate::config::tests::nano_dir();
        if !crate::config::is_checkpoint_dir(&dir) {
            eprintln!("skipping: no checkpoint at {}", dir.display());
            return None;
        }
        let wav = std::path::PathBuf::from("D:/Qwen3-ASR/fixtures/15s_en.wav");
        if !wav.is_file() {
            eprintln!("skipping: no {}", wav.display());
            return None;
        }
        let config = CohereAsrConfig::load(&dir).unwrap();
        let processor = crate::config::ProcessorConfig::load(&dir).unwrap();
        let extractor = FeatureExtractor::new(&processor.feature_extractor).unwrap();
        let samples =
            crate::audio::load_path(wav.as_path(), crate::ChannelSelector::Average).unwrap();
        let features = extractor.extract(&samples).unwrap();
        let store = WeightStore::load(&dir).unwrap();
        Some((config, features, store))
    }

    fn open() -> Option<(GpuContext, Kernels)> {
        let selector = DeviceSelector::from_env().unwrap_or_default();
        let ctx = match GpuContext::new_on(&selector) {
            Ok(ctx) => ctx,
            Err(error) => {
                eprintln!("skipping: no GPU adapter ({error})");
                return None;
            }
        };
        let kernels = Kernels::new(&ctx).unwrap();
        Some((ctx, kernels))
    }

    #[test]
    fn matches_the_cpu_encoder_on_a_real_chunk() {
        let Some((config, features, store)) = fixture() else {
            return;
        };
        let Some((mut ctx, kernels)) = open() else {
            return;
        };
        let head = &config.alignment_head_config;
        let capture = EncoderCapture {
            timestamp_layer: Some(head.word_timestamp_layer),
            boundary_layer: Some(head.word_boundary_layer),
        };
        let cpu = CohereEncoderCpu::load(&store, &config.encoder_config).unwrap();
        let expected = cpu
            .forward(
                features.row(0),
                features.n_frames,
                Some(features.attention_mask_row(0)),
                None,
                &[head.word_timestamp_layer, head.word_boundary_layer],
            )
            .unwrap();
        let mut gpu = CohereEncoderGpu::load(&ctx, &store, &config.encoder_config).unwrap();
        gpu.forward(
            &mut ctx,
            &kernels,
            features.row(0),
            features.n_frames,
            features.attention_mask_sum(0),
            None,
            capture,
        )
        .unwrap();
        assert_eq!(gpu.frames(), expected.frames);
        let hidden = ctx.read_f32(gpu.hidden(), expected.hidden.len()).unwrap();
        let diff = crate::reference::diff(&expected.hidden, &hidden);
        eprintln!("gpu encoder last_hidden: {diff}");
        assert!(diff.max_abs < 6e-3, "{diff}");
        for (layer, values) in &expected.captured {
            let buffer = if *layer == head.word_timestamp_layer {
                gpu.timestamp_hidden().unwrap()
            } else {
                gpu.boundary_hidden().unwrap()
            };
            let got = ctx.read_f32(buffer, values.len()).unwrap();
            let diff = crate::reference::diff(values, &got);
            eprintln!("gpu encoder block {layer}: {diff}");
            assert!(diff.max_abs < 1e-2, "block {layer}: {diff}");
        }
    }

    #[test]
    fn early_exit_matches_the_captured_block() {
        let Some((config, features, store)) = fixture() else {
            return;
        };
        let Some((mut ctx, kernels)) = open() else {
            return;
        };
        let head = &config.alignment_head_config;
        let layer = head.word_timestamp_layer.max(head.word_boundary_layer);
        let cpu = CohereEncoderCpu::load(&store, &config.encoder_config).unwrap();
        let expected = cpu
            .forward(
                features.row(0),
                features.n_frames,
                Some(features.attention_mask_row(0)),
                Some(layer),
                &[],
            )
            .unwrap();
        let mut gpu = CohereEncoderGpu::load(&ctx, &store, &config.encoder_config).unwrap();
        gpu.forward(
            &mut ctx,
            &kernels,
            features.row(0),
            features.n_frames,
            features.attention_mask_sum(0),
            Some(layer),
            EncoderCapture::default(),
        )
        .unwrap();
        assert!(!gpu.normed_output());
        let hidden = ctx.read_f32(gpu.hidden(), expected.hidden.len()).unwrap();
        let diff = crate::reference::diff(&expected.hidden, &hidden);
        eprintln!("gpu early-exit block: {diff}");
        assert!(diff.max_abs < 1e-2, "{diff}");
    }
}
