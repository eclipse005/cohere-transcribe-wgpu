//! CPU (f32) forward pass of the `cohere_asr_v2` Conformer encoder.
//!
//! Every dimension comes from [`EncoderConfig`]; nothing here knows whether it
//! is running the 450M or the 2B checkpoint. The module order, the masking and
//! the reshape order follow
//! `transformers.models.cohere_asr_v2.modeling_cohere_asr_v2` line by line.
//!
//! Activations are time-major (`[frames, channels]`), so each `Linear` is one
//! `gemm` with `M = frames`. The frames past a chunk's own length are never
//! materialised, which is numerically identical to the reference's masked
//! padding.
//!
//! # Packed chunks
//!
//! [`CohereEncoderCpu::forward_batch`] concatenates the frames of several audio
//! chunks into one `[total_frames, channels]` buffer and runs every dense
//! projection of every block **once** over all of them, so a 2B pass reads its
//! ~4 GiB of BF16 weights once per wave instead of once per chunk. Only the
//! operations that are defined per sequence stay per chunk: the 2-D subsampler,
//! RoPE, self-attention and the depthwise convolution, each running over its own
//! `[base, base + frames)` slice. Concatenation cannot change any result: every
//! one of those operations is either row-local (norms, projections, SwiGLU) or
//! confined to a chunk's slice.

use rayon::prelude::*;

use crate::config::EncoderConfig;
use crate::cpu_ops::{
    Activation, Conv2d, Dense, DepthwiseConv1d, KvLayout, LinearInput, RopeTable, Vector,
    attention_gqa, rms_norm_rows, sigmoid,
};
use crate::error::{CohereAsrError, Result, ensure_stage};
use crate::weights::{WeightStore, fold_batch_norm_into_dw_conv1d};

/// Where one chunk's frames live in a packed `[total_frames, channels]` buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkSpan {
    pub start: usize,
    pub frames: usize,
}

impl ChunkSpan {
    fn end(&self) -> usize {
        self.start + self.frames
    }
}

/// One chunk's contribution to a packed pass.
#[derive(Clone, Copy, Debug)]
pub struct ChunkInput<'a> {
    /// `[frames, num_mel_bins]` log-Mel frames.
    pub features: &'a [f32],
    pub frames: usize,
    /// `frames` entries; `None` keeps every frame.
    pub mask: Option<&'a [bool]>,
}

/// Reused `[m, width]` activations for one packed pass: a pass over 48 blocks
/// would otherwise allocate and drop these tensors 48 times.
#[derive(Debug, Default)]
struct Scratch {
    normed: Vec<f32>,
    /// `[m, 2 * intermediate]`: the fused gate/up projection of one feed-forward.
    gate_up: Vec<f32>,
    /// `[m, hidden + 2 * kv_width]`: the fused query/key/value projection.
    qkv: Vec<f32>,
    attn: Vec<f32>,
    /// `[m, 2 * hidden]`: the first pointwise convolution of the convolution
    /// module, before the GLU halves it.
    projected: Vec<f32>,
    glu: Vec<f32>,
    convolved: Vec<f32>,
}

impl Scratch {
    fn new(m: usize, hidden: usize, intermediate: usize, kv_width: usize) -> Self {
        Self {
            normed: vec![0.0; m * hidden],
            gate_up: vec![0.0; m * 2 * intermediate],
            qkv: vec![0.0; m * (hidden + 2 * kv_width)],
            attn: vec![0.0; m * hidden],
            projected: vec![0.0; m * 2 * hidden],
            glu: vec![0.0; m * hidden],
            convolved: vec![0.0; m * hidden],
        }
    }
}

/// Run a SwiGLU over `[m, 2 * intermediate]`, leaving `act(gate) * up` in the
/// first half.
fn swiglu(values: &mut [f32], m: usize, intermediate: usize, activation: Activation) {
    let (gate, up) = values.split_at_mut(m * intermediate);
    gate.par_chunks_mut(intermediate)
        .zip(up.par_chunks(intermediate))
        .for_each(|(gate, up)| {
            for (gate, up) in gate.iter_mut().zip(up) {
                *gate = activation.apply(*gate) * up;
            }
        });
}

/// `nn.functional.glu(x, dim=1)`: `first * sigmoid(second)`, compacted to
/// `hidden` channels per frame.
fn glu(values: &[f32], hidden: usize, out: &mut [f32]) {
    out.par_chunks_mut(hidden)
        .enumerate()
        .for_each(|(frame, row)| {
            let source = &values[frame * 2 * hidden..(frame + 1) * 2 * hidden];
            let (first, second) = source.split_at(hidden);
            for (dst, (first, second)) in row.iter_mut().zip(first.iter().zip(second)) {
                *dst = first * sigmoid(*second);
            }
        });
}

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

    /// `y = dst_scale * y + product_scale * down(act(gate(x)) * up(x))`.
    ///
    /// `gate_up` is `[m, 2 * intermediate]` scratch: `gate(x)` lands in its first
    /// half and `up(x)` in the second, so the two projections share one buffer
    /// and one SwiGLU pass, and `down` reads the activated half in place.
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        x: &[f32],
        m: usize,
        y: &mut [f32],
        gate_up: &mut [f32],
        activation: Activation,
        dst_scale: f32,
        product_scale: f32,
    ) {
        let intermediate = self.gate.rows();
        let (gate, up) = gate_up.split_at_mut(m * intermediate);
        {
            let mut input = LinearInput::new(x, m);
            input.project(
                &self.gate,
                gate,
                self.gate_bias.as_ref().map(Vector::as_slice),
            );
            input.project(&self.up, up, self.up_bias.as_ref().map(Vector::as_slice));
        }
        swiglu(gate_up, m, intermediate, activation);
        self.down.linear_with(
            &gate_up[..m * intermediate],
            m,
            y,
            self.down_bias.as_ref().map(Vector::as_slice),
            dst_scale,
            product_scale,
        );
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

    fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// Bidirectional attention per chunk, accumulating `o_proj` into `y`.
    ///
    /// `qkv` is `[m, hidden + 2 * kv_width]` scratch holding `q`, `k` and `v` in
    /// that order, and `attn` is `[m, hidden]`.
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        x: &[f32],
        m: usize,
        spans: &[ChunkSpan],
        y: &mut [f32],
        qkv: &mut [f32],
        attn: &mut [f32],
        rope: &RopeTable,
        eps: f32,
        dst_scale: f32,
        product_scale: f32,
    ) {
        let (heads, dim, hidden) = (self.heads, self.head_dim, self.q.rows());
        let kv_width = self.kv_width();
        let (q, rest) = qkv.split_at_mut(m * hidden);
        let (k, v) = rest.split_at_mut(m * kv_width);
        {
            let mut input = LinearInput::new(x, m);
            input.project(&self.q, q, self.q_bias.as_ref().map(Vector::as_slice));
            input.project(&self.k, k, self.k_bias.as_ref().map(Vector::as_slice));
            input.project(&self.v, v, self.v_bias.as_ref().map(Vector::as_slice));
        }
        if let Some(norm) = &self.q_norm {
            rms_norm_rows(q, m * heads, norm.as_slice(), eps);
        }
        if let Some(norm) = &self.k_norm {
            rms_norm_rows(k, m * self.kv_heads, norm.as_slice(), eps);
        }
        // RoPE restarts at position 0 for every chunk.
        for span in spans {
            rope.apply(
                &mut q[span.start * heads * dim..span.end() * heads * dim],
                span.frames,
                heads,
                0,
            );
            rope.apply(
                &mut k[span.start * kv_width..span.end() * kv_width],
                span.frames,
                self.kv_heads,
                0,
            );
        }

        // Each chunk attends within its own frames only, so the chunks of a
        // packed pass fill the cores head by head.
        let heads_stride = heads * dim;
        let kv_stride = kv_width;
        let scale = self.scale;
        let base = attn.as_mut_ptr() as usize;
        let q_base = q.as_ptr() as usize;
        let k_base = k.as_ptr() as usize;
        let v_base = v.as_ptr() as usize;
        spans.par_iter().for_each(|span| {
            let frames = span.frames;
            let offset = span.start;
            // SAFETY: `span` is `frames` frames starting at `offset`, so the
            // per-chunk slices hold `frames * heads_stride` query/out values and
            // `frames * kv_stride` key/value values, all inside their buffers.
            let (q, k, v, out) = unsafe {
                (
                    std::slice::from_raw_parts(
                        (q_base as *const f32).add(offset * heads_stride),
                        frames * heads_stride,
                    ),
                    std::slice::from_raw_parts(
                        (k_base as *const f32).add(offset * kv_stride),
                        frames * kv_stride,
                    ),
                    std::slice::from_raw_parts(
                        (v_base as *const f32).add(offset * kv_stride),
                        frames * kv_stride,
                    ),
                    std::slice::from_raw_parts_mut(
                        (base as *mut f32).add(offset * heads_stride),
                        frames * heads_stride,
                    ),
                )
            };
            attention_gqa(
                q,
                k,
                v,
                frames,
                frames,
                heads,
                self.kv_heads,
                dim,
                scale,
                false,
                0,
                None,
                out,
                // The projections produce `[frames, kv_heads, head_dim]`.
                KvLayout::time_major(self.kv_heads, dim),
            );
        });
        self.o.linear_with(
            attn,
            m,
            y,
            self.o_bias.as_ref().map(Vector::as_slice),
            dst_scale,
            product_scale,
        );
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

    /// `y += pw2(act(dw(glu(pw1(x)))))`, with the depthwise convolution confined
    /// to each chunk.
    ///
    /// `projected` is `[m, 2 * hidden]` scratch, `glu` and `convolved` are
    /// `[m, hidden]`.
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        x: &[f32],
        m: usize,
        spans: &[ChunkSpan],
        y: &mut [f32],
        projected: &mut [f32],
        glu_buffer: &mut [f32],
        convolved: &mut [f32],
        activation: Activation,
        dst_scale: f32,
        product_scale: f32,
    ) {
        let hidden = self.pw2.rows();
        self.pw1.linear(
            x,
            m,
            projected,
            self.pw1_bias.as_ref().map(Vector::as_slice),
        );
        glu(projected, hidden, glu_buffer);
        let channels = self.dw.channels();
        let base = convolved.as_mut_ptr() as usize;
        let source = glu_buffer.as_ptr() as usize;
        spans.par_iter().for_each(|span| {
            // SAFETY: `span` covers `frames` frames of both `[m, channels]`
            // buffers, and the depthwise convolution reads and writes exactly
            // that slice.
            unsafe {
                let input = std::slice::from_raw_parts(
                    (source as *const f32).add(span.start * channels),
                    span.frames * channels,
                );
                let out = std::slice::from_raw_parts_mut(
                    (base as *mut f32).add(span.start * channels),
                    span.frames * channels,
                );
                self.dw.forward_into(input, span.frames, out);
            }
        });
        activation.apply_slice(convolved);
        self.pw2.linear_with(
            convolved,
            m,
            y,
            self.pw2_bias.as_ref().map(Vector::as_slice),
            dst_scale,
            product_scale,
        );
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

    /// The four Macaron sub-blocks, accumulating into `hidden` in place.
    ///
    /// Every projection writes into a reused scratch buffer and folds its
    /// residual add into the `gemm`, so a block costs no allocation and no
    /// separate pass over the `[m, hidden]` stream.
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        hidden: &mut [f32],
        m: usize,
        spans: &[ChunkSpan],
        scratch: &mut Scratch,
        rope: &RopeTable,
        activation: Activation,
        ff_scale: f32,
        eps: f32,
    ) {
        scratch.normed.copy_from_slice(hidden);
        rms_norm_rows(
            &mut scratch.normed,
            m,
            self.norm_feed_forward1.as_slice(),
            eps,
        );
        self.feed_forward1.forward(
            &scratch.normed,
            m,
            hidden,
            &mut scratch.gate_up,
            activation,
            1.0,
            ff_scale,
        );
        scratch.normed.copy_from_slice(hidden);
        rms_norm_rows(&mut scratch.normed, m, self.norm_self_att.as_slice(), eps);
        self.self_attn.forward(
            &scratch.normed,
            m,
            spans,
            hidden,
            &mut scratch.qkv,
            &mut scratch.attn,
            rope,
            eps,
            1.0,
            1.0,
        );
        scratch.normed.copy_from_slice(hidden);
        rms_norm_rows(&mut scratch.normed, m, self.norm_conv.as_slice(), eps);
        self.conv.forward(
            &scratch.normed,
            m,
            spans,
            hidden,
            &mut scratch.projected,
            &mut scratch.glu,
            &mut scratch.convolved,
            activation,
            1.0,
            1.0,
        );
        scratch.normed.copy_from_slice(hidden);
        rms_norm_rows(
            &mut scratch.normed,
            m,
            self.norm_feed_forward2.as_slice(),
            eps,
        );
        self.feed_forward2.forward(
            &scratch.normed,
            m,
            hidden,
            &mut scratch.gate_up,
            activation,
            1.0,
            ff_scale,
        );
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
        Self::load_with_layers(store, config, config.num_hidden_layers)
    }

    /// Load only the first `layer_count` encoder blocks (the subsampler is
    /// always loaded whole). `LoadScope::AlignOnly` uses this to skip the
    /// upper blocks no alignment tap reads.
    pub fn load_with_layers(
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
        let mut layers = Vec::with_capacity(layer_count);
        for index in 0..layer_count {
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
        let mut outputs = self.forward_batch(
            &[ChunkInput {
                features,
                frames,
                mask,
            }],
            max_layer,
            capture,
        )?;
        outputs
            .pop()
            .ok_or_else(|| CohereAsrError::options(anyhow::anyhow!("encoder produced no output")))
    }

    /// Run the encoder over several chunks at once.
    ///
    /// The subsampler stays per chunk (it is a 2-D convolution); from there on
    /// every dense projection runs once over the concatenated frames of all
    /// chunks, which is what makes a long audio read the BF16 weights once per
    /// wave instead of once per chunk. Results are identical to running each
    /// chunk through [`Self::forward`]: every packed operation is row-local or
    /// confined to one chunk's frame slice.
    pub fn forward_batch(
        &self,
        chunks: &[ChunkInput<'_>],
        max_layer: Option<usize>,
        capture: &[usize],
    ) -> Result<Vec<EncoderOutput>> {
        ensure_stage!(
            CohereAsrError::options,
            !chunks.is_empty(),
            "the encoder needs at least one chunk"
        );
        let mel_bins = self.config.num_mel_bins;
        let hidden = self.config.hidden_size;
        let mut spans = Vec::with_capacity(chunks.len());
        let mut total = 0usize;
        // The subsampler is the one stage that cannot be packed, and its
        // intermediates are the largest tensors of the pass, so the chunks run
        // one after another.
        let mut packed = Vec::new();
        for (index, chunk) in chunks.iter().enumerate() {
            ensure_stage!(
                CohereAsrError::options,
                chunk.features.len() == chunk.frames * mel_bins,
                "chunk {index} has {} values for {} frames of {mel_bins} mel bins",
                chunk.features.len(),
                chunk.frames
            );
            let (hidden_state, frames) = self.subsampler.forward(
                chunk.features,
                chunk.frames,
                mel_bins,
                chunk.mask,
                self.subsampling_activation,
            );
            let latent = if chunk.mask.is_some() {
                frames
            } else {
                hidden_state.len() / hidden
            };
            ensure_stage!(
                CohereAsrError::options,
                latent > 0 && hidden_state.len() == latent * hidden,
                "subsampler produced {} values for {latent} frames",
                hidden_state.len()
            );
            // The reference masks the subsampler output with the same length
            // rule and keeps the valid prefix.
            let keep = if let Some(mask) = chunk.mask {
                let valid = mask.iter().filter(|keep| **keep).count();
                subsampled_length(&self.config, valid).min(latent)
            } else {
                latent
            };
            ensure_stage!(
                CohereAsrError::options,
                keep > 0,
                "chunk {index} produced no latent frame"
            );
            spans.push(ChunkSpan {
                start: total,
                frames: keep,
            });
            total += keep;
            packed.extend_from_slice(&hidden_state[..keep * hidden]);
        }

        let mut scratch = Scratch::new(
            total,
            hidden,
            self.config.intermediate_size,
            self.config.num_kv_heads() * self.config.head_dim(),
        );
        let mut captured: Vec<Vec<(usize, Vec<f32>)>> = vec![Vec::new(); chunks.len()];
        let last = max_layer.map_or(self.layers.len(), |layer| {
            (layer + 1).min(self.layers.len())
        });
        for (index, layer) in self.layers.iter().take(last).enumerate() {
            layer.forward(
                &mut packed,
                total,
                &spans,
                &mut scratch,
                &self.rope,
                self.activation,
                self.ff_scale,
                self.eps,
            );
            if capture.contains(&index) {
                for (chunk, span) in spans.iter().enumerate() {
                    captured[chunk].push((
                        index,
                        packed[span.start * hidden..span.end() * hidden].to_vec(),
                    ));
                }
            }
        }
        if max_layer.is_none() {
            rms_norm_rows(&mut packed, total, self.out_norm.as_slice(), self.eps);
        }
        Ok(spans
            .iter()
            .enumerate()
            .map(|(chunk, span)| EncoderOutput {
                hidden: packed[span.start * hidden..span.end() * hidden].to_vec(),
                captured: std::mem::take(&mut captured[chunk]),
                frames: span.frames,
            })
            .collect())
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

    /// One scratch set for the single-chunk module checks below.
    fn scratch_for(encoder: &CohereEncoderCpu, frames: usize) -> Scratch {
        let config = encoder.config();
        Scratch::new(
            frames,
            config.hidden_size,
            config.intermediate_size,
            config.num_kv_heads() * config.head_dim(),
        )
    }

    fn single(frames: usize) -> [ChunkSpan; 1] {
        [ChunkSpan { start: 0, frames }]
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
        let spans = single(frames);
        let mut scratch = scratch_for(&encoder, frames);
        let mut normed = hidden.clone();
        rms_norm_rows(
            &mut normed,
            frames,
            layer.norm_feed_forward1.as_slice(),
            eps,
        );
        assert_close(&reference, "blk0_norm_feed_forward1", &normed, 1e-5);
        let mut ffn1 = vec![0.0f32; hidden.len()];
        layer.feed_forward1.forward(
            &normed,
            frames,
            &mut ffn1,
            &mut scratch.gate_up,
            act,
            1.0,
            1.0,
        );
        assert_close(&reference, "blk0_feed_forward1", &ffn1, 1e-5);
        let mut y: Vec<f32> = hidden.iter().zip(&ffn1).map(|(r, f)| r + ff * f).collect();
        let mut normed = y.clone();
        rms_norm_rows(&mut normed, frames, layer.norm_self_att.as_slice(), eps);
        assert_close(&reference, "blk0_norm_self_att", &normed, 1e-5);
        let mut attn = vec![0.0f32; hidden.len()];
        layer.self_attn.forward(
            &normed,
            frames,
            &spans,
            &mut attn,
            &mut scratch.qkv,
            &mut scratch.attn,
            &encoder.rope,
            eps,
            1.0,
            1.0,
        );
        assert_close(&reference, "blk0_self_attn", &attn, 1e-5);
        for (y, attn) in y.iter_mut().zip(&attn) {
            *y += attn;
        }
        let mut normed = y.clone();
        rms_norm_rows(&mut normed, frames, layer.norm_conv.as_slice(), eps);
        assert_close(&reference, "blk0_norm_conv", &normed, 1e-5);
        // The `glu` capture is the activation module, i.e. after the BatchNorm.
        let pw1 = layer.conv.pw1.linear_alloc(
            &normed,
            frames,
            layer.conv.pw1_bias.as_ref().map(Vector::as_slice),
        );
        let pw1_reference = transpose_bct(&reference, "blk0_conv_pointwise_conv1");
        let diff = crate::reference::diff(&pw1_reference, &pw1);
        eprintln!("blk0_conv_pointwise_conv1: {diff}");
        assert!(diff.max_abs <= 5e-5, "{diff}");
        let mut conv = vec![0.0f32; hidden.len()];
        layer.conv.forward(
            &normed,
            frames,
            &spans,
            &mut conv,
            &mut scratch.projected,
            &mut scratch.glu,
            &mut scratch.convolved,
            act,
            1.0,
            1.0,
        );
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
        let mut ffn2 = vec![0.0f32; hidden.len()];
        layer.feed_forward2.forward(
            &normed,
            frames,
            &mut ffn2,
            &mut scratch.gate_up,
            act,
            1.0,
            1.0,
        );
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

    /// Packing two different chunks into one pass must give exactly what two
    /// separate passes give.
    #[test]
    fn a_packed_pass_matches_separate_passes() {
        let Some((_, encoder, reference)) = load("15s_en_en") else {
            return;
        };
        let (features, frames) = reference.features();
        let half = frames / 2;
        let first = encoder
            .forward(&features[..half * 128], half, None, None, &[])
            .unwrap();
        let second = encoder
            .forward(&features[half * 128..], frames - half, None, None, &[])
            .unwrap();
        let packed = encoder
            .forward_batch(
                &[
                    ChunkInput {
                        features: &features[..half * 128],
                        frames: half,
                        mask: None,
                    },
                    ChunkInput {
                        features: &features[half * 128..],
                        frames: frames - half,
                        mask: None,
                    },
                ],
                None,
                &[],
            )
            .unwrap();
        assert_eq!(packed.len(), 2);
        assert_eq!(packed[0].frames, first.frames);
        assert_eq!(packed[1].frames, second.frames);
        let diff = crate::reference::diff(&first.hidden, &packed[0].hidden);
        eprintln!("packed chunk 0: {diff}");
        assert_eq!(diff.max_abs, 0.0, "packed chunk 0 differs: {diff}");
        let diff = crate::reference::diff(&second.hidden, &packed[1].hidden);
        eprintln!("packed chunk 1: {diff}");
        assert_eq!(diff.max_abs, 0.0, "packed chunk 1 differs: {diff}");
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
