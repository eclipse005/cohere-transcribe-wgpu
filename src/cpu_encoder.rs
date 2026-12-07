//! CPU (f32) forward pass of the `cohere_asr_v2` Conformer encoder.
//!
//! Every dimension comes from [`EncoderConfig`]; nothing here knows whether it
//! is running the 450M or the 2B checkpoint. The module order, the masking and
//! the reshape order follow
//! `transformers.models.cohere_asr_v2.modeling_cohere_asr_v2` line by line.
//!
//! Activations are time-major (`[frames, channels]`), so each `Linear` is one
//! `gemm` with `M = frames`. One audio chunk is processed per call: the frames
//! past a chunk's own length are simply not materialised, which is numerically
//! identical to the reference's masked padding.

use rayon::prelude::*;

use crate::config::EncoderConfig;
use crate::cpu_ops::{
    Activation, Conv2d, Dense, DepthwiseConv1d, RopeTable, Vector, attention, rms_norm_rows,
};
use crate::error::{CohereAsrError, Result, ensure_stage};
use crate::weights::{WeightStore, fold_batch_norm_into_dw_conv1d};

/// One pre-norm SwiGLU feed-forward (`CohereAsrV2EncoderFeedForward`).
struct FeedForward {
    gate: Dense,
    up: Dense,
    down: Dense,
    gate_bias: Option<Vector>,
    up_bias: Option<Vector>,
    down_bias: Option<Vector>,
}

impl FeedForward {
    fn load(store: &WeightStore, prefix: &str, bias: bool) -> Result<Self> {
        let bias_of = |suffix: &str| -> Result<Option<Vector>> {
            if bias {
                Vector::optional(store, &format!("{prefix}.{suffix}.bias"))
            } else {
                Ok(None)
            }
        };
        Ok(Self {
            gate: Dense::from_store(store, &format!("{prefix}.gate_proj.weight"))?,
            up: Dense::from_store(store, &format!("{prefix}.up_proj.weight"))?,
            down: Dense::from_store(store, &format!("{prefix}.down_proj.weight"))?,
            gate_bias: bias_of("gate_proj")?,
            up_bias: bias_of("up_proj")?,
            down_bias: bias_of("down_proj")?,
        })
    }

    /// `down_proj(act(gate_proj(x)) * up_proj(x))` for `[frames, hidden]` input.
    fn forward(&self, x: &[f32], frames: usize, activation: Activation) -> Vec<f32> {
        let intermediate = self.gate.rows();
        let mut hidden =
            self.gate
                .linear_alloc(x, frames, self.gate_bias.as_ref().map(Vector::as_slice));
        let up = self
            .up
            .linear_alloc(x, frames, self.up_bias.as_ref().map(Vector::as_slice));
        hidden
            .par_chunks_mut(intermediate)
            .zip(up.par_chunks(intermediate))
            .for_each(|(gate, up)| {
                for (gate, up) in gate.iter_mut().zip(up) {
                    *gate = activation.apply(*gate) * up;
                }
            });
        self.down.linear_alloc(
            &hidden,
            frames,
            self.down_bias.as_ref().map(Vector::as_slice),
        )
    }
}

/// `CohereAsrV2EncoderAttention`: QK RMSNorm per head, then RoPE.
struct Attention {
    q: Dense,
    k: Dense,
    v: Dense,
    o: Dense,
    q_bias: Option<Vector>,
    k_bias: Option<Vector>,
    v_bias: Option<Vector>,
    o_bias: Option<Vector>,
    q_norm: Option<Vector>,
    k_norm: Option<Vector>,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    scale: f32,
}

impl Attention {
    fn load(store: &WeightStore, prefix: &str, config: &EncoderConfig) -> Result<Self> {
        let bias_of = |suffix: &str| -> Result<Option<Vector>> {
            if config.attention_bias {
                Vector::optional(store, &format!("{prefix}.{suffix}.bias"))
            } else {
                Ok(None)
            }
        };
        let q_norm = if config.qk_norm {
            Some(Vector::from_store(
                store,
                &format!("{prefix}.q_norm.weight"),
            )?)
        } else {
            None
        };
        let k_norm = if config.qk_norm {
            Some(Vector::from_store(
                store,
                &format!("{prefix}.k_norm.weight"),
            )?)
        } else {
            None
        };
        Ok(Self {
            q: Dense::from_store(store, &format!("{prefix}.q_proj.weight"))?,
            k: Dense::from_store(store, &format!("{prefix}.k_proj.weight"))?,
            v: Dense::from_store(store, &format!("{prefix}.v_proj.weight"))?,
            o: Dense::from_store(store, &format!("{prefix}.o_proj.weight"))?,
            q_bias: bias_of("q_proj")?,
            k_bias: bias_of("k_proj")?,
            v_bias: bias_of("v_proj")?,
            // `o_proj` is built with `bias=True` regardless of `attention_bias`.
            o_bias: if config.attention_output_bias {
                Vector::optional(store, &format!("{prefix}.o_proj.bias"))?
            } else {
                None
            },
            q_norm,
            k_norm,
            heads: config.num_attention_heads,
            kv_heads: config.num_kv_heads(),
            head_dim: config.head_dim(),
            scale: (config.head_dim() as f32).powf(-0.5),
        })
    }

    /// Bidirectional attention over `frames` valid frames.
    fn forward(&self, x: &[f32], frames: usize, rope: &RopeTable, eps: f32) -> Vec<f32> {
        let (heads, kv_heads, dim) = (self.heads, self.kv_heads, self.head_dim);
        let mut q = self
            .q
            .linear_alloc(x, frames, self.q_bias.as_ref().map(Vector::as_slice));
        let mut k = self
            .k
            .linear_alloc(x, frames, self.k_bias.as_ref().map(Vector::as_slice));
        if let Some(norm) = &self.q_norm {
            rms_norm_rows(&mut q, frames * heads, norm.as_slice(), eps);
        }
        if let Some(norm) = &self.k_norm {
            rms_norm_rows(&mut k, frames * kv_heads, norm.as_slice(), eps);
        }
        rope.apply(&mut q, frames, heads, 0);
        rope.apply(&mut k, frames, kv_heads, 0);
        let v = self
            .v
            .linear_alloc(x, frames, self.v_bias.as_ref().map(Vector::as_slice));

        // Transpose to per-head contiguous `[heads, frames, dim]`, repeating the
        // cached key/value heads across each query head group.
        let mut key = vec![0.0f32; heads * frames * dim];
        let mut value = vec![0.0f32; heads * frames * dim];
        let repeat = heads / kv_heads;
        for head in 0..heads {
            let source = head / repeat;
            for frame in 0..frames {
                let dst = head * frames * dim + frame * dim;
                let src = frame * kv_heads * dim + source * dim;
                key[dst..dst + dim].copy_from_slice(&k[src..src + dim]);
                value[dst..dst + dim].copy_from_slice(&v[src..src + dim]);
            }
        }

        let mut attn = vec![0.0f32; frames * heads * dim];
        attention(
            &q, &key, &value, frames, frames, heads, dim, self.scale, false, 0, None, &mut attn,
        );
        self.o
            .linear_alloc(&attn, frames, self.o_bias.as_ref().map(Vector::as_slice))
    }
}

/// `CohereAsrV2EncoderConvolutionModule` with the BatchNorm folded into the
/// depthwise convolution.
struct ConvModule {
    pw1: Dense,
    pw1_bias: Option<Vector>,
    dw: DepthwiseConv1d,
    pw2: Dense,
    pw2_bias: Option<Vector>,
}

impl ConvModule {
    fn load(store: &WeightStore, prefix: &str, config: &EncoderConfig) -> Result<Self> {
        let bias_of = |suffix: &str| -> Result<Option<Vector>> {
            if config.convolution_bias {
                Vector::optional(store, &format!("{prefix}.{suffix}.bias"))
            } else {
                Ok(None)
            }
        };
        let (dw_weight, dw_shape) = store.get_f32(&format!("{prefix}.depthwise_conv.weight"))?;
        let dw_bias = if config.convolution_bias {
            Some(Vector::from_store(store, &format!("{prefix}.depthwise_conv.bias"))?.data)
        } else {
            None
        };
        let (bn_weight, _) = store.get_f32(&format!("{prefix}.norm.weight"))?;
        let (bn_bias, _) = store.get_f32(&format!("{prefix}.norm.bias"))?;
        let (bn_mean, _) = store.get_f32(&format!("{prefix}.norm.running_mean"))?;
        let (bn_var, _) = store.get_f32(&format!("{prefix}.norm.running_var"))?;
        // `nn.BatchNorm1d`'s default epsilon.
        let (folded, folded_bias) = fold_batch_norm_into_dw_conv1d(
            &dw_weight,
            &dw_shape,
            dw_bias.as_deref(),
            &bn_weight,
            &bn_bias,
            &bn_mean,
            &bn_var,
            1e-5,
        )?;
        let kernel = config.conv_kernel_size;
        let dw = DepthwiseConv1d::new(&folded, &dw_shape, &folded_bias, kernel, kernel / 2)?;
        Ok(Self {
            pw1: Dense::from_store(store, &format!("{prefix}.pointwise_conv1.weight"))?,
            pw1_bias: bias_of("pointwise_conv1")?,
            dw,
            pw2: Dense::from_store(store, &format!("{prefix}.pointwise_conv2.weight"))?,
            pw2_bias: bias_of("pointwise_conv2")?,
        })
    }

    /// `pw1 -> GLU -> zero masked frames -> dw -> SiLU -> pw2`.
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        x: &[f32],
        frames: usize,
        mask: Option<&[bool]>,
        activation: Activation,
    ) -> Vec<f32> {
        let hidden = x.len() / frames.max(1);
        let projected =
            self.pw1
                .linear_alloc(x, frames, self.pw1_bias.as_ref().map(Vector::as_slice));
        // `nn.functional.glu(x, dim=1)`: the first half times the sigmoid of the
        // second half, compacted back to `hidden` channels per frame.
        let mut glu = vec![0.0f32; frames * hidden];
        glu.par_chunks_mut(hidden)
            .enumerate()
            .for_each(|(frame, row)| {
                let source = &projected[frame * 2 * hidden..(frame + 1) * 2 * hidden];
                let (first, second) = source.split_at(hidden);
                for (dst, (first, second)) in row.iter_mut().zip(first.iter().zip(second)) {
                    *dst = first * crate::cpu_ops::sigmoid(*second);
                }
            });
        if let Some(mask) = mask {
            for (frame, keep) in mask.iter().enumerate() {
                if !keep {
                    glu[frame * hidden..(frame + 1) * hidden].fill(0.0);
                }
            }
        }
        let mut convolved = self.dw.forward(&glu, frames);
        activation.apply_slice(&mut convolved);
        self.pw2.linear_alloc(
            &convolved,
            frames,
            self.pw2_bias.as_ref().map(Vector::as_slice),
        )
    }
}

/// One `CohereAsrV2EncoderBlock`.
struct EncoderLayer {
    feed_forward1: FeedForward,
    self_attn: Attention,
    conv: ConvModule,
    feed_forward2: FeedForward,
    norm_feed_forward1: Vector,
    norm_self_att: Vector,
    norm_conv: Vector,
    norm_feed_forward2: Vector,
}

impl EncoderLayer {
    fn load(store: &WeightStore, index: usize, config: &EncoderConfig) -> Result<Self> {
        let prefix = format!("model.encoder.layers.{index}");
        Ok(Self {
            feed_forward1: FeedForward::load(
                store,
                &format!("{prefix}.feed_forward1"),
                config.mlp_bias,
            )?,
            self_attn: Attention::load(store, &format!("{prefix}.self_attn"), config)?,
            conv: ConvModule::load(store, &format!("{prefix}.conv"), config)?,
            feed_forward2: FeedForward::load(
                store,
                &format!("{prefix}.feed_forward2"),
                config.mlp_bias,
            )?,
            norm_feed_forward1: Vector::from_store(
                store,
                &format!("{prefix}.norm_feed_forward1.weight"),
            )?,
            norm_self_att: Vector::from_store(store, &format!("{prefix}.norm_self_att.weight"))?,
            norm_conv: Vector::from_store(store, &format!("{prefix}.norm_conv.weight"))?,
            norm_feed_forward2: Vector::from_store(
                store,
                &format!("{prefix}.norm_feed_forward2.weight"),
            )?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        x: &[f32],
        frames: usize,
        mask: Option<&[bool]>,
        rope: &RopeTable,
        activation: Activation,
        ff_scale: f32,
        eps: f32,
    ) -> Vec<f32> {
        let hidden = self.norm_self_att.len();
        let mut normed = x.to_vec();
        rms_norm_rows(&mut normed, frames, self.norm_feed_forward1.as_slice(), eps);
        let ffn = self.feed_forward1.forward(&normed, frames, activation);
        let mut y: Vec<f32> = x
            .par_chunks(hidden)
            .zip(ffn.par_chunks(hidden))
            .flat_map_iter(|(residual, ffn)| {
                residual.iter().zip(ffn).map(move |(r, f)| r + ff_scale * f)
            })
            .collect();

        let mut normed = y.clone();
        rms_norm_rows(&mut normed, frames, self.norm_self_att.as_slice(), eps);
        let attn = self.self_attn.forward(&normed, frames, rope, eps);
        for (y, attn) in y.iter_mut().zip(&attn) {
            *y += attn;
        }

        let mut normed = y.clone();
        rms_norm_rows(&mut normed, frames, self.norm_conv.as_slice(), eps);
        let conv = self.conv.forward(&normed, frames, mask, activation);
        for (y, conv) in y.iter_mut().zip(&conv) {
            *y += conv;
        }

        let mut normed = y.clone();
        rms_norm_rows(&mut normed, frames, self.norm_feed_forward2.as_slice(), eps);
        let ffn = self.feed_forward2.forward(&normed, frames, activation);
        y.par_chunks_mut(hidden)
            .zip(ffn.par_chunks(hidden))
            .for_each(|(y, ffn)| {
                for (y, ffn) in y.iter_mut().zip(ffn) {
                    *y += ff_scale * ffn;
                }
            });
        y
    }
}

/// One stage of the 2-D subsampler: the strided input convolution, or a
/// depthwise + pointwise pair (which shares one activation).
enum SubsamplerStage {
    Input(Conv2d),
    DepthwisePointwise {
        depthwise: Conv2d,
        pointwise: Conv2d,
    },
}

/// The 2-D subsampler (`CohereAsrV2EncoderSubsamplingConv2D`).
struct Subsampler {
    stages: Vec<SubsamplerStage>,
    linear: Dense,
    linear_bias: Vector,
}

impl Subsampler {
    fn load(store: &WeightStore, config: &EncoderConfig) -> Result<Self> {
        let kernel = config.subsampling_conv_kernel_size;
        let stride = config.subsampling_conv_stride;
        let padding = (kernel - 1) / 2;
        let channels = config.subsampling_conv_channels;
        let name = |index: usize| format!("model.encoder.subsampler.layers.{index}.weight");
        let mut stages = Vec::with_capacity(config.subsampling_stages());
        for stage in 0..config.subsampling_stages() {
            stages.push(if stage == 0 {
                SubsamplerStage::Input(Conv2d::from_store(store, &name(0), 1, stride, padding)?)
            } else {
                SubsamplerStage::DepthwisePointwise {
                    depthwise: Conv2d::from_store(
                        store,
                        &name(3 * stage - 1),
                        channels,
                        stride,
                        padding,
                    )?,
                    pointwise: Conv2d::from_store(store, &name(3 * stage), 1, 1, 0)?,
                }
            });
        }
        Ok(Self {
            stages,
            linear: Dense::from_store(store, "model.encoder.subsampler.linear.weight")?,
            linear_bias: Vector::from_store(store, "model.encoder.subsampler.linear.bias")?,
        })
    }

    /// Mask the mel frames, run the convolution stack and the output `Linear`.
    ///
    /// Returns `([frames', hidden], frames')`. Frames past the chunk's own
    /// length are dropped, which is what the reference's `channel_mask`
    /// multiplication leaves behind.
    fn forward(
        &self,
        features: &[f32],
        frames: usize,
        mel_bins: usize,
        mask: Option<&[bool]>,
        activation: Activation,
    ) -> (Vec<f32>, usize) {
        let mut x = features.to_vec();
        let mut valid = frames;
        if let Some(mask) = mask {
            valid = mask.iter().filter(|keep| **keep).count();
            for (frame, keep) in mask.iter().enumerate() {
                if !keep {
                    x[frame * mel_bins..(frame + 1) * mel_bins].fill(0.0);
                }
            }
        }
        let (mut time, mut freq, mut channels) = (frames, mel_bins, 1usize);
        for stage in &self.stages {
            match stage {
                SubsamplerStage::Input(conv) => {
                    x = conv.forward(&x, time, freq);
                    (time, freq) = conv.output_shape(time, freq);
                    channels = conv.out_channels();
                    valid = conv_length(valid, conv);
                    zero_frames_after(&mut x, time, valid, channels * freq);
                }
                SubsamplerStage::DepthwisePointwise {
                    depthwise,
                    pointwise,
                } => {
                    x = depthwise.forward(&x, time, freq);
                    (time, freq) = depthwise.output_shape(time, freq);
                    valid = conv_length(valid, depthwise);
                    zero_frames_after(&mut x, time, valid, channels * freq);
                    x = pointwise.forward(&x, time, freq);
                    zero_frames_after(&mut x, time, valid, channels * freq);
                }
            }
            // One activation per stage, exactly like `nn.ModuleList`.
            activation.apply_slice(&mut x);
        }
        debug_assert_eq!(x.len(), time * channels * freq);
        debug_assert_eq!(channels * freq, self.linear.cols());
        let mut hidden = vec![0.0; time * self.linear.rows()];
        self.linear
            .linear(&x, time, &mut hidden, Some(self.linear_bias.as_slice()));
        (hidden, time)
    }
}

/// `_get_output_length` for a strided convolution over the time axis.
fn conv_length(length: usize, conv: &Conv2d) -> usize {
    conv.output_shape(length, 1).0
}

/// Zero every frame at or past `valid` (the reference's `channel_mask`).
fn zero_frames_after(x: &mut [f32], frames: usize, valid: usize, width: usize) {
    for frame in valid..frames {
        x[frame * width..(frame + 1) * width].fill(0.0);
    }
}

/// The CPU encoder.
pub struct CohereEncoderCpu {
    config: EncoderConfig,
    layers: Vec<EncoderLayer>,
    subsampler: Subsampler,
    out_norm: Vector,
    rope: RopeTable,
    activation: Activation,
    subsampling_activation: Activation,
    ff_scale: f32,
    eps: f32,
}

/// What one encoder pass produced.
#[derive(Clone, Debug, Default)]
pub struct EncoderOutput {
    /// `[frames, hidden]`, after `out_norm` (or after `max_layer` when the pass
    /// stopped early).
    pub hidden: Vec<f32>,
    /// Raw block outputs (before `out_norm`) that were asked for, as
    /// `(block index, [frames, hidden])`.
    pub captured: Vec<(usize, Vec<f32>)>,
    pub frames: usize,
}

impl CohereEncoderCpu {
    pub fn load(store: &WeightStore, config: &EncoderConfig) -> Result<Self> {
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for index in 0..config.num_hidden_layers {
            layers.push(EncoderLayer::load(store, index, config)?);
        }
        let max_positions = config.max_position_embeddings.max(1);
        Ok(Self {
            rope: RopeTable::new(config.head_dim(), config.rope_theta(), max_positions)?,
            layers,
            subsampler: Subsampler::load(store, config)?,
            out_norm: Vector::from_store(store, "model.encoder.out_norm.weight")?,
            activation: Activation::from_name(&config.hidden_act, "encoder hidden_act")?,
            subsampling_activation: Activation::from_name(
                &config.subsampling_act,
                "encoder subsampling_act",
            )?,
            ff_scale: config.feed_forward_residual_scale,
            eps: config.rms_norm_eps as f32,
            config: config.clone(),
        })
    }

    pub fn config(&self) -> &EncoderConfig {
        &self.config
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Run the encoder on one chunk of `[frames, num_mel_bins]` log-Mel frames.
    ///
    /// `capture` lists the block indices whose raw output (the reference's
    /// `hidden_states[layer + 1]`) should be kept. `max_layer` stops the pass
    /// after that block and skips `out_norm`, which is all a standalone forced
    /// alignment needs.
    pub fn forward(
        &self,
        features: &[f32],
        frames: usize,
        mask: Option<&[bool]>,
        max_layer: Option<usize>,
        capture: &[usize],
    ) -> Result<EncoderOutput> {
        let mel_bins = self.config.num_mel_bins;
        ensure_stage!(
            CohereAsrError::options,
            features.len() == frames * mel_bins,
            "encoder got {} values for [{frames}, {mel_bins}] mel frames",
            features.len()
        );
        let (mut hidden, valid) = self.subsampler.forward(
            features,
            frames,
            mel_bins,
            mask,
            self.subsampling_activation,
        );
        let latent = if mask.is_some() {
            valid
        } else {
            hidden.len() / self.config.hidden_size
        };
        ensure_stage!(
            CohereAsrError::options,
            latent > 0 && hidden.len() == latent * self.config.hidden_size,
            "subsampler produced {} values for {latent} frames",
            hidden.len()
        );
        // The reference masks the subsampler output with the same length rule.
        if let Some(mask) = mask {
            let total = mask.iter().filter(|keep| **keep).count();
            let expected = subsampled_length(&self.config, total);
            if expected < latent {
                hidden.truncate(expected * self.config.hidden_size);
            }
        }
        hidden.truncate(latent * self.config.hidden_size);

        let mut captured = Vec::with_capacity(capture.len());
        let last = max_layer.map_or(self.layers.len(), |layer| {
            (layer + 1).min(self.layers.len())
        });
        let mut frames_now = hidden.len() / self.config.hidden_size;
        for (index, layer) in self.layers.iter().take(last).enumerate() {
            hidden = layer.forward(
                &hidden,
                frames_now,
                None,
                &self.rope,
                self.activation,
                self.ff_scale,
                self.eps,
            );
            frames_now = hidden.len() / self.config.hidden_size;
            if capture.contains(&index) {
                captured.push((index, hidden.clone()));
            }
        }
        if max_layer.is_none() {
            rms_norm_rows(&mut hidden, frames_now, self.out_norm.as_slice(), self.eps);
        }
        Ok(EncoderOutput {
            hidden,
            captured,
            frames: frames_now,
        })
    }
}

/// `_get_subsampling_output_length`: floor((len - 1) / stride) + 1 per stage,
/// for a stack of stride-halving convolutions with `kernel` odd and padding
/// `(kernel - 1) / 2`.
pub fn subsampled_length(config: &EncoderConfig, frames: usize) -> usize {
    let mut length = frames;
    for _ in 0..config.subsampling_stages() {
        length = (length + 2 * (config.subsampling_conv_kernel_size - 1) / 2)
            .saturating_sub(config.subsampling_conv_kernel_size)
            / config.subsampling_conv_stride
            + 1;
    }
    length
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::CohereAsrConfig;
    use crate::reference::{Reference, assert_close};

    fn load(tag: &str) -> Option<(CohereAsrConfig, CohereEncoderCpu, Reference)> {
        let reference = Reference::load(&Reference::nano_dir(tag))?;
        let dir = crate::config::tests::nano_dir();
        if !crate::config::is_checkpoint_dir(&dir) {
            eprintln!("skipping: no checkpoint at {}", dir.display());
            return None;
        }
        let config = CohereAsrConfig::load(&dir).unwrap();
        let store = WeightStore::load(&dir).unwrap();
        let encoder = CohereEncoderCpu::load(&store, &config.encoder_config).unwrap();
        Some((config, encoder, reference))
    }

    #[test]
    fn matches_the_reference_block_by_block() {
        let Some((config, encoder, reference)) = load("15s_en_en") else {
            return;
        };
        let (features, frames) = reference.features();
        let capture: Vec<usize> = (0..config.encoder_config.num_hidden_layers).collect();
        let output = encoder
            .forward(&features, frames, None, None, &capture)
            .unwrap();
        eprintln!("{} encoder frames", output.frames);
        let (subsampler, subsampler_frames) = encoder.subsampler.forward(
            &features,
            frames,
            config.encoder_config.num_mel_bins,
            None,
            encoder.subsampling_activation,
        );
        eprintln!("subsampler produced {subsampler_frames} frames");
        let diff = reference.diff("subsampler", &subsampler);
        eprintln!("subsampler: {diff}");
        for (index, hidden) in &output.captured {
            let diff = reference.diff(&format!("enc_layer_{index}"), hidden);
            eprintln!("enc_layer_{index}: {diff}");
        }
        let diff = reference.diff("enc_last_hidden_state", &output.hidden);
        eprintln!("enc_last_hidden_state: {diff}");
        // Raw block outputs are `f32` sums over 24 blocks; the residual noise
        // against PyTorch's own accumulation order stays below 4e-3 here.
        assert_close(&reference, "subsampler", &subsampler, 1e-5);
        for (index, hidden) in &output.captured {
            assert_close(&reference, &format!("enc_layer_{index}"), hidden, 4e-3);
        }
        assert_close(&reference, "enc_last_hidden_state", &output.hidden, 2e-4);
    }

    /// The convolution module works channel-major `[B, C, T]`; the reference
    /// captures are transposed to this crate's time-major layout.
    fn transpose_bct(reference: &Reference, name: &str) -> Vec<f32> {
        let tensor = reference.get(name);
        let (channels, frames) = (tensor.shape[1], tensor.shape[2]);
        let mut out = vec![0.0f32; channels * frames];
        for c in 0..channels {
            for t in 0..frames {
                out[t * channels + c] = tensor.data[c * frames + t];
            }
        }
        out
    }

    #[test]
    fn block_zero_internals_match() {
        let Some((config, encoder, reference)) = load("15s_en_en") else {
            return;
        };
        let (features, frames) = reference.features();
        let (hidden, frames) = encoder.subsampler.forward(
            &features,
            frames,
            config.encoder_config.num_mel_bins,
            None,
            encoder.subsampling_activation,
        );
        let layer = &encoder.layers[0];
        let (eps, act, ff) = (encoder.eps, encoder.activation, encoder.ff_scale);
        let mut normed = hidden.clone();
        rms_norm_rows(
            &mut normed,
            frames,
            layer.norm_feed_forward1.as_slice(),
            eps,
        );
        assert_close(&reference, "blk0_norm_feed_forward1", &normed, 1e-5);
        let ffn1 = layer.feed_forward1.forward(&normed, frames, act);
        assert_close(&reference, "blk0_feed_forward1", &ffn1, 1e-5);
        let mut y: Vec<f32> = hidden.iter().zip(&ffn1).map(|(r, f)| r + ff * f).collect();
        let mut normed = y.clone();
        rms_norm_rows(&mut normed, frames, layer.norm_self_att.as_slice(), eps);
        assert_close(&reference, "blk0_norm_self_att", &normed, 1e-5);
        let attn = layer.self_attn.forward(&normed, frames, &encoder.rope, eps);
        assert_close(&reference, "blk0_self_attn", &attn, 1e-5);
        for (y, attn) in y.iter_mut().zip(&attn) {
            *y += attn;
        }
        let mut normed = y.clone();
        rms_norm_rows(&mut normed, frames, layer.norm_conv.as_slice(), eps);
        assert_close(&reference, "blk0_norm_conv", &normed, 1e-5);
        // The `glu` capture is the activation module, i.e. after the BatchNorm.
        let glu = layer.conv.pw1.linear_alloc(
            &normed,
            frames,
            layer.conv.pw1_bias.as_ref().map(Vector::as_slice),
        );
        let pw1_reference = transpose_bct(&reference, "blk0_conv_pointwise_conv1");
        let diff = crate::reference::diff(&pw1_reference, &glu);
        eprintln!("blk0_conv_pointwise_conv1: {diff}");
        assert!(diff.max_abs <= 5e-5, "{diff}");
        let conv = layer.conv.forward(&normed, frames, None, act);
        // The convolution module returns `[B, T, C]`, i.e. this crate's layout.
        let diff = reference.diff("blk0_conv", &conv);
        eprintln!("blk0_conv: {diff}");
        assert!(diff.max_abs <= 5e-5, "{diff}");
        for (y, conv) in y.iter_mut().zip(&conv) {
            *y += conv;
        }
        let mut normed = y.clone();
        rms_norm_rows(
            &mut normed,
            frames,
            layer.norm_feed_forward2.as_slice(),
            eps,
        );
        assert_close(&reference, "blk0_norm_feed_forward2", &normed, 1e-5);
        let ffn2 = layer.feed_forward2.forward(&normed, frames, act);
        assert_close(&reference, "blk0_feed_forward2", &ffn2, 1e-5);
        for (y, f) in y.iter_mut().zip(&ffn2) {
            *y += ff * f;
        }
        assert_close(&reference, "enc_layer_0", &y, 1e-5);
    }

    #[test]
    fn early_exit_returns_the_raw_block() {
        let Some((config, encoder, reference)) = load("15s_en_en") else {
            return;
        };
        let (features, frames) = reference.features();
        let layer = config.alignment_head_config.word_boundary_layer;
        let output = encoder
            .forward(&features, frames, None, Some(layer), &[])
            .unwrap();
        assert_close(
            &reference,
            &format!("enc_layer_{layer}"),
            &output.hidden,
            4e-3,
        );
    }

    #[test]
    fn subsampled_length_matches_the_reference_rule() {
        let config = EncoderConfig::default();
        // One stride-halving conv per stage: ceil(frame / 2) each time.
        assert_eq!(subsampled_length(&config, 1500), 188);
        assert_eq!(subsampled_length(&config, 1504), 188);
        assert_eq!(subsampled_length(&config, 1), 1);
    }
}
