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
use crate::gpu::{BulkUpload, GpuContext};
use crate::gpu_kernels::{
    Attention, DepthwiseConv1d, Gemm, GluMask, Kernels, QkNorm, ResidualAdd, RmsNorm,
    SubsamplerConv, Swiglu,
};
use crate::weights::{WeightStore, fold_batch_norm_into_dw_conv1d};

// ---------------------------------------------------------------------------
// Shared weight helpers (the decoder and the alignment heads reuse them)
// ---------------------------------------------------------------------------

/// A dense `f32` projection `[n, k]` whose weights are packed BF16 on the GPU.
pub(crate) struct Dense {
    pub w: wgpu::Buffer,
    pub n: usize,
    pub k: usize,
    pub bias: Option<wgpu::Buffer>,
}

impl Dense {
    /// Upload `name` (`[n, k]`) as packed BF16, plus an optional `f32` bias.
    pub(crate) fn load(
        upload: &mut BulkUpload<'_>,
        store: &WeightStore,
        label: &str,
        name: &str,
        bias: Option<&str>,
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
        let (words, _) = store.get_bf16_words_bytes(name)?;
        let w = upload.upload_bytes(label, &words)?;
        let bias = match bias {
            Some(bias) => Some(upload_vector(upload, store, bias)?),
            None => None,
        };
        Ok(Self { w, n, k, bias })
    }

    /// `gate_proj` and `up_proj` concatenated into one `[2n, k]` matrix, so the
    /// FFN is a single GEMM followed by a single concatenated `swiglu`.
    pub(crate) fn load_gate_up(
        upload: &mut BulkUpload<'_>,
        store: &WeightStore,
        label: &str,
        prefix: &str,
        bias: bool,
    ) -> Result<Self> {
        let gate = store.get(&format!("{prefix}.gate_proj.weight"))?;
        let up = store.get(&format!("{prefix}.up_proj.weight"))?;
        ensure_stage!(
            CohereAsrError::weights,
            gate.shape == up.shape && gate.shape.len() == 2,
            "{prefix}: gate_proj {:?} and up_proj {:?} do not line up",
            gate.shape,
            up.shape
        );
        let (n, k) = (gate.shape[0] * 2, gate.shape[1]);
        let (gate_words, _) = store.get_bf16_words_bytes(&format!("{prefix}.gate_proj.weight"))?;
        let (up_words, _) = store.get_bf16_words_bytes(&format!("{prefix}.up_proj.weight"))?;
        let w = upload.upload_concat(label, &[&gate_words, &up_words])?;
        let bias = if bias {
            let (gate_bias, _) = store.get_f32(&format!("{prefix}.gate_proj.bias"))?;
            let (up_bias, _) = store.get_f32(&format!("{prefix}.up_proj.bias"))?;
            let joined: Vec<f32> = gate_bias.into_iter().chain(up_bias).collect();
            Some(upload.upload_bytes(label, bytemuck::cast_slice(&joined))?)
        } else {
            None
        };
        Ok(Self { w, n, k, bias })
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
    q: Dense,
    k: Dense,
    v: Dense,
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

/// Per-call activation buffers; rebuilt only when a longer chunk arrives.
struct EncoderScratch {
    mel_frames: usize,
    mel_bins: usize,
    frames_cap: usize,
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
    proj: wgpu::Buffer,
    q: wgpu::Buffer,
    q_out: wgpu::Buffer,
    k: wgpu::Buffer,
    k_out: wgpu::Buffer,
    v: wgpu::Buffer,
    attn: wgpu::Buffer,
    glu: wgpu::Buffer,
    dw: wgpu::Buffer,
    final_hidden: wgpu::Buffer,
    timestamp: wgpu::Buffer,
    boundary: wgpu::Buffer,
    slot_map: wgpu::Buffer,
}

impl EncoderScratch {
    fn new(ctx: &GpuContext, config: &EncoderConfig, mel_frames: usize, valid_mel: usize) -> Self {
        let mel_bins = config.num_mel_bins;
        let h = config.hidden_size;
        let inter = config.intermediate_size;
        let (tout, latent) = subsampler_frames(config, mel_frames, valid_mel);
        let frames_cap = tout.max(1);
        let subsampler_bytes = subsampler_buffer_floats(config, mel_frames).max(1);
        let out = |label: &str, count: usize| ctx.storage_buffer_out(label, count * 4);
        Self {
            mel_frames,
            mel_bins,
            frames_cap,
            tout,
            latent: latent.max(1),
            features: out("enc-features", mel_frames * mel_bins),
            masked: out("enc-masked", mel_frames * mel_bins),
            conv_a: out("enc-conv-a", subsampler_bytes),
            conv_b: out("enc-conv-b", subsampler_bytes),
            x: out("enc-x", frames_cap * h),
            normed: out("enc-normed", frames_cap * h),
            ff: out("enc-ff", frames_cap * 2 * inter),
            act: out("enc-act", frames_cap * inter),
            proj: out("enc-proj", frames_cap * h),
            q: out("enc-q", frames_cap * h),
            q_out: out("enc-q-out", frames_cap * h),
            k: out("enc-k", frames_cap * h),
            k_out: out("enc-k-out", frames_cap * h),
            v: out("enc-v", frames_cap * h),
            attn: out("enc-attn", frames_cap * h),
            glu: out("enc-glu", frames_cap * 2 * h),
            dw: out("enc-dw", frames_cap * h),
            final_hidden: out("enc-final", frames_cap * h),
            timestamp: out("enc-timestamp", frames_cap * h),
            boundary: out("enc-boundary", frames_cap * h),
            slot_map: ctx.upload_bytes("enc-slot-map", &0u32.to_le_bytes()),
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

/// How many encoder layers one `CommandEncoder` may carry.
pub const LAYERS_PER_SUBMIT: usize = 6;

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

/// The resident GPU Conformer encoder.
pub struct CohereEncoderGpu {
    config: EncoderConfig,
    weights: EncoderWeights,
    scratch: Option<EncoderScratch>,
    cos: wgpu::Buffer,
    sin: wgpu::Buffer,
    ff_scale: f32,
    eps: f32,
    /// Frames of the last pass.
    frames: usize,
    /// Whether `out_norm` was applied by the last pass.
    normed_output: bool,
    captured_timestamp: bool,
    captured_boundary: bool,
}

impl CohereEncoderGpu {
    /// Stream every encoder weight into VRAM, flushing per layer.
    pub fn load(ctx: &GpuContext, store: &WeightStore, config: &EncoderConfig) -> Result<Self> {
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
            n: linear_n,
            k: linear_k,
            bias: Some(upload_vector(
                &mut upload,
                store,
                "model.encoder.subsampler.linear.bias",
            )?),
        };
        upload.flush()?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for index in 0..config.num_hidden_layers {
            let prefix = format!("model.encoder.layers.{index}");
            let mut upload = ctx.bulk_upload();
            let ff1_gate_up = Dense::load_gate_up(
                &mut upload,
                store,
                "ff1-gate-up",
                &format!("{prefix}.feed_forward1"),
                config.mlp_bias,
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
            )?;
            let ff2_gate_up = Dense::load_gate_up(
                &mut upload,
                store,
                "ff2-gate-up",
                &format!("{prefix}.feed_forward2"),
                config.mlp_bias,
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
            )?;
            let attn = EncoderAttention {
                q: Dense::load(
                    &mut upload,
                    store,
                    "attn-q",
                    &format!("{prefix}.self_attn.q_proj.weight"),
                    config
                        .attention_bias
                        .then(|| format!("{prefix}.self_attn.q_proj.bias"))
                        .as_deref(),
                )?,
                k: Dense::load(
                    &mut upload,
                    store,
                    "attn-k",
                    &format!("{prefix}.self_attn.k_proj.weight"),
                    config
                        .attention_bias
                        .then(|| format!("{prefix}.self_attn.k_proj.bias"))
                        .as_deref(),
                )?,
                v: Dense::load(
                    &mut upload,
                    store,
                    "attn-v",
                    &format!("{prefix}.self_attn.v_proj.weight"),
                    config
                        .attention_bias
                        .then(|| format!("{prefix}.self_attn.v_proj.bias"))
                        .as_deref(),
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
            normed_output: false,
            captured_timestamp: false,
            captured_boundary: false,
        })
    }

    pub fn config(&self) -> &EncoderConfig {
        &self.config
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

    /// The raw `[mel_frames, mel_bins]` features of the last pass.
    pub fn features(&self) -> &wgpu::Buffer {
        &self.scratch.as_ref().expect("a pass ran").features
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
        let mel_bins = self.config.num_mel_bins;
        ensure_stage!(
            CohereAsrError::options,
            mel_frames > 0 && features.len() == mel_frames * mel_bins,
            "encoder got {} values for [{mel_frames}, {mel_bins}] mel frames",
            features.len()
        );
        ensure_stage!(
            CohereAsrError::options,
            valid_mel > 0 && valid_mel <= mel_frames,
            "valid mel frame count {valid_mel} is outside 1..={mel_frames}"
        );

        self.prepare(ctx, mel_frames, valid_mel)?;
        let scratch = self.scratch.as_ref().expect("scratch exists");
        ctx.queue()
            .write_buffer(&scratch.features, 0, bytemuck::cast_slice(features));

        self.run_subsampler(ctx, kernels, mel_frames, valid_mel)?;
        let frames = self.frames;
        let last = max_layer.map_or(self.weights.layers.len(), |layer| {
            (layer + 1).min(self.weights.layers.len())
        });
        let mut start = 0usize;
        while start < last {
            let stop = (start + LAYERS_PER_SUBMIT).min(last);
            let mut encoder = ctx.encoder("encoder-layers");
            for index in start..stop {
                let cap_ts = capture.timestamp_layer == Some(index);
                let cap_bd = capture.boundary_layer == Some(index);
                self.run_layer(ctx, kernels, &mut encoder, index, frames, cap_ts, cap_bd)?;
            }
            ctx.submit(encoder)?;
            start = stop;
        }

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
                    rows: frames,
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
                frames * self.config.hidden_size,
                &self.scratch.as_ref().expect("scratch exists").x,
                0,
                &self.scratch.as_ref().expect("scratch exists").final_hidden,
                0,
            )?;
        }
        ctx.submit(encoder)?;
        Ok(())
    }

    /// Allocate (or grow) the scratch for one chunk.
    fn prepare(&mut self, ctx: &GpuContext, mel_frames: usize, valid_mel: usize) -> Result<()> {
        let mel_bins = self.config.num_mel_bins;
        let (tout, latent) = subsampler_frames(&self.config, mel_frames, valid_mel);
        let rebuild = match &self.scratch {
            None => true,
            Some(scratch) => {
                scratch.mel_frames < mel_frames
                    || scratch.mel_bins != mel_bins
                    || scratch.frames_cap < tout
            }
        };
        if rebuild {
            // Drop before allocating: peak VRAM never doubles.
            self.scratch = None;
            self.scratch = Some(EncoderScratch::new(
                ctx,
                &self.config,
                mel_frames,
                valid_mel,
            ));
        }
        let scratch = self.scratch.as_mut().expect("scratch exists");
        scratch.mel_frames = mel_frames;
        scratch.mel_bins = mel_bins;
        scratch.tout = tout;
        scratch.latent = latent.max(1);
        ensure_stage!(
            CohereAsrError::options,
            tout <= scratch.frames_cap
                && mel_frames * mel_bins <= scratch.features.size() as usize / 4,
            "scratch of {} frames cannot hold {tout} subsampled frames",
            scratch.frames_cap
        );
        self.frames = latent.max(1);
        Ok(())
    }

    /// The 2-D subsampler, `Conv2d(k=3, s=2, p=1) -> SiLU` per stage.
    fn run_subsampler(
        &mut self,
        ctx: &mut GpuContext,
        kernels: &Kernels,
        mel_frames: usize,
        valid_mel: usize,
    ) -> Result<()> {
        let config = &self.config;
        let mel_bins = config.num_mel_bins;
        let stride = config.subsampling_conv_stride;
        let kernel = config.subsampling_conv_kernel_size;
        let padding = (kernel - 1) / 2;
        let mut encoder = ctx.encoder("encoder-subsampler");
        let scratch = self.scratch.as_ref().expect("scratch exists");
        // The reference zeroes the padded mel rows before the first convolution.
        kernels.copy_at(
            ctx,
            &mut encoder,
            mel_frames * mel_bins,
            &scratch.features,
            0,
            &scratch.masked,
            0,
        )?;
        kernels.mask_zero_rows(
            ctx,
            &mut encoder,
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
                    kernels.gemm_bf16_silu(
                        ctx,
                        &mut encoder,
                        &Gemm {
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
                    kernels.mask_zero_rows(
                        ctx,
                        &mut encoder,
                        time,
                        valid,
                        out_ch * freq,
                        target,
                    )?;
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
                        &mut encoder,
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
        kernels.gemm_bf16(
            ctx,
            &mut encoder,
            &Gemm {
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
                c_offset: 0,
            },
        )?;
        ctx.submit(encoder)?;
        Ok(())
    }

    /// One Conformer block.
    #[allow(clippy::too_many_arguments)]
    fn run_layer(
        &mut self,
        ctx: &mut GpuContext,
        kernels: &Kernels,
        encoder: &mut wgpu::CommandEncoder,
        index: usize,
        frames: usize,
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
        let scratch = self.scratch.as_ref().expect("scratch exists");
        let layer = &self.weights.layers[index];

        fn rms<'a>(
            x: &'a wgpu::Buffer,
            weight: &'a wgpu::Buffer,
            out: &'a wgpu::Buffer,
            frames: usize,
            dim: usize,
            eps: f32,
        ) -> RmsNorm<'a> {
            RmsNorm {
                rows: frames,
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
            encoder,
            &rms(
                &scratch.x,
                &layer.norm_ff1,
                &scratch.normed,
                frames,
                hidden,
                self.eps,
            ),
        )?;
        Self::ffn(
            ctx,
            kernels,
            encoder,
            &layer.ff1_gate_up,
            &layer.ff1_down,
            inter,
            frames,
            &scratch.normed,
            &scratch.ff,
            &scratch.act,
            &scratch.proj,
            &scratch.x,
            self.ff_scale,
        )?;

        // Self-attention.
        kernels.rms_norm(
            ctx,
            encoder,
            &rms(
                &scratch.x,
                &layer.norm_attn,
                &scratch.normed,
                frames,
                hidden,
                self.eps,
            ),
        )?;
        Self::project(
            ctx,
            kernels,
            encoder,
            &layer.attn.q,
            frames,
            &scratch.normed,
            &scratch.q,
        )?;
        Self::project(
            ctx,
            kernels,
            encoder,
            &layer.attn.k,
            frames,
            &scratch.normed,
            &scratch.k,
        )?;
        Self::project(
            ctx,
            kernels,
            encoder,
            &layer.attn.v,
            frames,
            &scratch.normed,
            &scratch.v,
        )?;
        kernels.qk_norm_rope(
            ctx,
            encoder,
            &QkNorm {
                rows: frames,
                heads,
                head_dim: dim,
                pos_offset: 0,
                eps: self.eps,
                rope: true,
                broadcast_position: false,
                x_offset: 0,
                out_offset: 0,
                x: &scratch.q,
                weight: &layer.attn.q_norm,
                cos: &self.cos,
                sin: &self.sin,
                out: &scratch.q_out,
                cache: kernels.scratch(),
                scatter: None,
            },
        )?;
        kernels.qk_norm_rope(
            ctx,
            encoder,
            &QkNorm {
                rows: frames,
                heads: kv_heads,
                head_dim: dim,
                pos_offset: 0,
                eps: self.eps,
                rope: true,
                broadcast_position: false,
                x_offset: 0,
                out_offset: 0,
                x: &scratch.k,
                weight: &layer.attn.k_norm,
                cos: &self.cos,
                sin: &self.sin,
                out: &scratch.k_out,
                cache: kernels.scratch(),
                scatter: None,
            },
        )?;
        kernels.encoder_attn(
            ctx,
            encoder,
            &Attention {
                slots: 1,
                q_len: frames,
                heads,
                kv_heads,
                head_dim: dim,
                kv_len: frames,
                kv_alloc: frames,
                kv_valid: frames,
                kv_valid_per_lane: None,
                pos_offset: 0,
                scale,
                causal: false,
                q: &scratch.q_out,
                k: &scratch.k_out,
                v: &scratch.v,
                slot_map: &scratch.slot_map,
                out: &scratch.attn,
            },
        )?;
        Self::project(
            ctx,
            kernels,
            encoder,
            &layer.attn.o,
            frames,
            &scratch.attn,
            &scratch.proj,
        )?;
        kernels.residual_add(
            ctx,
            encoder,
            &ResidualAdd {
                count: frames * hidden,
                scale: 1.0,
                src: &scratch.proj,
                dst: &scratch.x,
            },
        )?;

        // Convolution module.
        kernels.rms_norm(
            ctx,
            encoder,
            &rms(
                &scratch.x,
                &layer.norm_conv,
                &scratch.normed,
                frames,
                hidden,
                self.eps,
            ),
        )?;
        Self::project(
            ctx,
            kernels,
            encoder,
            &layer.conv.pw1,
            frames,
            &scratch.normed,
            &scratch.glu,
        )?;
        kernels.glu_mask(
            ctx,
            encoder,
            &GluMask {
                frames,
                hidden,
                valid: frames,
                x: &scratch.glu,
                out: &scratch.dw,
            },
        )?;
        kernels.depthwise_conv1d_silu(
            ctx,
            encoder,
            &DepthwiseConv1d {
                frames,
                channels: hidden,
                kernel: config.conv_kernel_size,
                padding: config.conv_kernel_size / 2,
                x: &scratch.dw,
                weight: &layer.conv.dw,
                bias: &layer.conv.dw_bias,
                out: &scratch.glu,
            },
        )?;
        Self::project(
            ctx,
            kernels,
            encoder,
            &layer.conv.pw2,
            frames,
            &scratch.glu,
            &scratch.proj,
        )?;
        kernels.residual_add(
            ctx,
            encoder,
            &ResidualAdd {
                count: frames * hidden,
                scale: 1.0,
                src: &scratch.proj,
                dst: &scratch.x,
            },
        )?;

        // Macaron half-layer 2.
        kernels.rms_norm(
            ctx,
            encoder,
            &rms(
                &scratch.x,
                &layer.norm_ff2,
                &scratch.normed,
                frames,
                hidden,
                self.eps,
            ),
        )?;
        Self::ffn(
            ctx,
            kernels,
            encoder,
            &layer.ff2_gate_up,
            &layer.ff2_down,
            inter,
            frames,
            &scratch.normed,
            &scratch.ff,
            &scratch.act,
            &scratch.proj,
            &scratch.x,
            self.ff_scale,
        )?;

        if capture_timestamp {
            kernels.copy_at(
                ctx,
                encoder,
                frames * hidden,
                &scratch.x,
                0,
                &scratch.timestamp,
                0,
            )?;
        }
        if capture_boundary {
            kernels.copy_at(
                ctx,
                encoder,
                frames * hidden,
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
        encoder: &mut wgpu::CommandEncoder,
        dense: &Dense,
        frames: usize,
        x: &wgpu::Buffer,
        out: &wgpu::Buffer,
    ) -> Result<()> {
        kernels.gemm_bf16(
            ctx,
            encoder,
            &Gemm {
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

    /// `down(swiglu(gate_up(x)))` accumulated into `residual` with `scale`.
    #[allow(clippy::too_many_arguments)]
    fn ffn(
        ctx: &mut GpuContext,
        kernels: &Kernels,
        encoder: &mut wgpu::CommandEncoder,
        gate_up: &Dense,
        down: &Dense,
        inter: usize,
        frames: usize,
        normed: &wgpu::Buffer,
        ff: &wgpu::Buffer,
        act: &wgpu::Buffer,
        proj: &wgpu::Buffer,
        residual: &wgpu::Buffer,
        scale: f32,
    ) -> Result<()> {
        kernels.gemm_bf16(
            ctx,
            encoder,
            &Gemm {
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
            encoder,
            &Swiglu {
                rows: frames,
                width: inter,
                concatenated: true,
                gate: ff,
                up: kernels.zeros(),
                out: act,
            },
        )?;
        Self::project(ctx, kernels, encoder, down, frames, act, proj)?;
        kernels.residual_add(
            ctx,
            encoder,
            &ResidualAdd {
                count: frames * down.n,
                scale,
                src: proj,
                dst: residual,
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
