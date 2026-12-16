//! The alignment heads on `wgpu`: the word timestamp (CTC) head and the word
//! boundary head.
//!
//! Both read raw encoder block outputs, which [`crate::gpu_encoder`] captures
//! during the same pass that feeds the decoder. The word timestamp head is
//! stored BF16 in the published checkpoints and stays packed BF16 on the
//! adapter (decoded losslessly to `f32` in the GEMM, like every dense
//! weight); the boundary head's weights are uploaded as `f32` — ~40 MB in
//! total — and every boundary dispatch uses the `f32` kernels.
//!
//! The boundary head's dilated convolutions run as `im2col` + one tiled
//! `gemm_f32` each (their `[out, in, k]` weights are repacked to
//! `[out, k * in]` once, at load): the scalar `conv1d_f32` they used to take
//! reads a `k * in_ch` cross-product per output element out of VRAM, which on
//! 878 s of audio is 5.6 s of pure memory traffic.
//!
//! Only the final logits come back to the host: `word_timestamp [T, vocab]`
//! (which [`crate::alignment`]'s pure-Rust Viterbi dynamic program consumes) and,
//! when the caller asked for 10 ms times, `word_boundary [mel_frames, 2]`. With
//! `with_boundary == false` (the 80 ms CTC-only mode) the entire boundary head —
//! projector, four dilated blocks and classifier — is skipped on the GPU.

use crate::alignment::AlignmentLogits;
use crate::config::{AlignmentHeadConfig, EncoderConfig};
use crate::error::{CohereAsrError, Result, ensure_stage};
use crate::gpu::{BulkUpload, GpuContext};
use crate::gpu_encoder::{upload_f32_tensor, upload_vector};
use crate::gpu_kernels::{
    AlignmentProjector, Conv1d, CtcLogProbsGather, Gemm, Kernels, MaskedGroupNorm,
};
use crate::weights::WeightStore;

/// `nn.GroupNorm`'s default epsilon (also the reference's alignment `eps`).
const GROUP_NORM_EPS: f32 = 1e-5;

/// Repack a checkpoint `[out, in, k]` convolution weight into the
/// `[out, k * in]` matrix `im2col_dilated` + `gemm_f32` consume.
///
/// Column `tap * in + c` is tap `tap` of input channel `c`, which is exactly the
/// im2col column the shader writes, so `y[t, o] = sum_{tap, c} w[o, c, tap] *
/// x[t + d (tap - k/2), c]` becomes `im2col(x) @ w^T`.
fn repack_conv_weight(
    upload: &mut BulkUpload<'_>,
    store: &WeightStore,
    name: &str,
) -> Result<wgpu::Buffer> {
    let (values, shape) = store.get_f32(name)?;
    ensure_stage!(
        CohereAsrError::weights,
        shape.len() == 3,
        "{name}: expected a [out, in, k] conv weight, got {shape:?}"
    );
    let (out_ch, in_ch, kernel) = (shape[0], shape[1], shape[2]);
    let mut packed = vec![0.0f32; out_ch * kernel * in_ch];
    for o in 0..out_ch {
        for tap in 0..kernel {
            for c in 0..in_ch {
                packed[(o * kernel + tap) * in_ch + c] = values[(o * in_ch + c) * kernel + tap];
            }
        }
    }
    upload.upload_bytes(name, bytemuck::cast_slice(&packed))
}

struct BoundaryBlock {
    norm_weight: wgpu::Buffer,
    norm_bias: wgpu::Buffer,
    conv: wgpu::Buffer,
    conv_bias: wgpu::Buffer,
    pointwise: wgpu::Buffer,
    pointwise_bias: wgpu::Buffer,
    dilation: usize,
}

struct AlignmentWeights {
    timestamp: wgpu::Buffer,
    /// Whether `timestamp` holds packed BF16 words (the published
    /// checkpoints) rather than the `f32` fallback buffer.
    timestamp_bf16: bool,
    timestamp_bias: wgpu::Buffer,
    encoder_projection: wgpu::Buffer,
    encoder_bias: wgpu::Buffer,
    subframes: wgpu::Buffer,
    mel_projection: wgpu::Buffer,
    mel_bias: wgpu::Buffer,
    blocks: Vec<BoundaryBlock>,
    classifier: wgpu::Buffer,
    classifier_bias: wgpu::Buffer,
}

/// Per-call buffers, sized to the current chunk and dropped before a bigger one
/// is allocated.
struct AlignmentScratch {
    enc_frames: usize,
    mel_frames: usize,
    /// Capacities of the compact (class-gathered) buffers below.
    compact_chunks: usize,
    compact_active: usize,
    compact_enc: usize,
    compact_mel: usize,
    word_timestamp: wgpu::Buffer,
    projected: wgpu::Buffer,
    stretched: wgpu::Buffer,
    hidden: wgpu::Buffer,
    normed: wgpu::Buffer,
    conv: wgpu::Buffer,
    word_boundary: wgpu::Buffer,
    mask: wgpu::Buffer,
    /// `[mel_frames, kernel * width]`: the matrix form of one dilated
    /// convolution, reused by every block (and large enough for the narrower
    /// `mel_projection`).
    im2col: wgpu::Buffer,
    /// Persistent `MAP_READ` staging for the logits, so a chunk's readback is one
    /// submission and one mapping instead of a fresh 27 MB allocation.
    timestamp_staging: Option<wgpu::Buffer>,
    boundary_staging: wgpu::Buffer,
    /// `[chunks, compact_enc, compact_active]` gathered log-probabilities.
    compact_ts: wgpu::Buffer,
    /// `[chunks, compact_mel, 2]` boundary logits.
    compact_bd: wgpu::Buffer,
    /// `[chunks, compact_mel]` per-chunk padding masks.
    mask_rows: wgpu::Buffer,
    /// `[compact_active]` `u32` class ids.
    active: wgpu::Buffer,
    /// `[enc_frames, compact_active]`: one chunk's gather, reused by every chunk.
    gathered: wgpu::Buffer,
    compact_ts_staging: wgpu::Buffer,
    compact_bd_staging: wgpu::Buffer,
}

/// One chunk of a compact alignment wave: what [`AlignmentHeadsGpu::forward`]
/// takes per call, minus the buffers, plus where the chunk's rows live in the
/// packed encoder batch.
#[derive(Clone, Copy, Debug)]
pub struct CompactSpan {
    pub enc_frames: usize,
    pub mel_frames: usize,
    pub valid_mel: usize,
    /// Element offset of this chunk's rows in the captured block output.
    pub hidden_offset: usize,
    /// Element offset of this chunk's rows in the mel feature buffer.
    pub features_offset: usize,
}

/// The resident GPU alignment heads.
pub struct AlignmentHeadsGpu {
    timestamp_width: usize,
    width: usize,
    mel_bins: usize,
    subframes: usize,
    kernel: usize,
    weights: AlignmentWeights,
    scratch: Option<AlignmentScratch>,
    vocab: usize,
    trace_ctc: bool,
}

impl AlignmentHeadsGpu {
    pub fn load(
        ctx: &GpuContext,
        store: &WeightStore,
        encoder: &EncoderConfig,
        config: &AlignmentHeadConfig,
    ) -> Result<Self> {
        ensure_stage!(
            CohereAsrError::config,
            config.hidden_act == "gelu",
            "the GPU boundary head applies the exact (`erf`-based) GELU; this checkpoint asks for {:?}",
            config.hidden_act
        );
        ensure_stage!(
            CohereAsrError::config,
            config.kernel_size % 2 == 1,
            "the word boundary head needs an odd kernel, got {}",
            config.kernel_size
        );
        let mut upload = ctx.bulk_upload();
        let timestamp_name = format!(
            "alignment_head.word_timestamp_head.{}.weight",
            config.word_timestamp_layer
        );
        // The published checkpoints store this head as BF16, and widening
        // BF16 to `f32` is exact, so keep it packed (half the upload, and
        // `gemm_bf16` decodes it in-register) unless the checkpoint says
        // otherwise. An odd `k` would pair elements across rows, which the
        // packed layout cannot represent, so that stays on the `f32` path.
        let (timestamp, timestamp_shape, timestamp_bf16) = {
            let tensor = store.get(&timestamp_name)?;
            let bf16_ok = tensor.dtype == safetensors::Dtype::BF16
                && tensor.shape.get(1).is_some_and(|width| width % 2 == 0);
            if bf16_ok {
                let (words, shape) = store.get_bf16_words_bytes(&timestamp_name)?;
                (upload.upload_bytes(&timestamp_name, &words)?, shape, true)
            } else {
                let (buffer, shape) = upload_f32_tensor(&mut upload, store, &timestamp_name)?;
                (buffer, shape, false)
            }
        };
        ensure_stage!(
            CohereAsrError::weights,
            timestamp_shape.first() == Some(&config.vocab_size),
            "{timestamp_name} has shape {timestamp_shape:?}, expected vocab {}",
            config.vocab_size
        );
        let timestamp_bias = upload_vector(
            &mut upload,
            store,
            &format!(
                "alignment_head.word_timestamp_head.{}.bias",
                config.word_timestamp_layer
            ),
        )?;
        let (encoder_projection, enc_shape) = upload_f32_tensor(
            &mut upload,
            store,
            "alignment_head.projector.encoder_projection.weight",
        )?;
        ensure_stage!(
            CohereAsrError::weights,
            enc_shape == vec![config.hidden_size, encoder.hidden_size],
            "encoder_projection has shape {enc_shape:?}, expected [{}, {}]",
            config.hidden_size,
            encoder.hidden_size
        );
        let encoder_bias = upload_vector(
            &mut upload,
            store,
            "alignment_head.projector.encoder_projection.bias",
        )?;
        let subframes = upload_vector(
            &mut upload,
            store,
            "alignment_head.projector.subframe_embeddings",
        )?;
        let mel_projection = repack_conv_weight(
            &mut upload,
            store,
            "alignment_head.projector.mel_projection.weight",
        )?;
        ensure_stage!(
            CohereAsrError::weights,
            store
                .get("alignment_head.projector.mel_projection.weight")?
                .shape
                == vec![config.hidden_size, encoder.num_mel_bins, 5],
            "mel_projection has shape {:?}, expected [{}, {}, 5]",
            store
                .get("alignment_head.projector.mel_projection.weight")?
                .shape,
            config.hidden_size,
            encoder.num_mel_bins
        );
        let mel_bias = upload_vector(
            &mut upload,
            store,
            "alignment_head.projector.mel_projection.bias",
        )?;
        let mut blocks = Vec::with_capacity(config.word_boundary_dilations.len());
        for (index, dilation) in config.word_boundary_dilations.iter().enumerate() {
            let prefix = format!("alignment_head.word_boundary_head.blocks.{index}");
            let conv = repack_conv_weight(&mut upload, store, &format!("{prefix}.conv.weight"))?;
            ensure_stage!(
                CohereAsrError::weights,
                store.get(&format!("{prefix}.conv.weight"))?.shape
                    == vec![config.hidden_size, config.hidden_size, config.kernel_size],
                "{prefix}.conv has shape {:?}",
                store.get(&format!("{prefix}.conv.weight"))?.shape
            );
            let (pointwise, pointwise_shape) = upload_f32_tensor(
                &mut upload,
                store,
                &format!("{prefix}.pointwise_conv.weight"),
            )?;
            ensure_stage!(
                CohereAsrError::weights,
                pointwise_shape == vec![config.hidden_size, config.hidden_size, 1],
                "{prefix}.pointwise_conv has shape {pointwise_shape:?}"
            );
            blocks.push(BoundaryBlock {
                norm_weight: upload_vector(&mut upload, store, &format!("{prefix}.norm.weight"))?,
                norm_bias: upload_vector(&mut upload, store, &format!("{prefix}.norm.bias"))?,
                conv,
                conv_bias: upload_vector(&mut upload, store, &format!("{prefix}.conv.bias"))?,
                pointwise,
                pointwise_bias: upload_vector(
                    &mut upload,
                    store,
                    &format!("{prefix}.pointwise_conv.bias"),
                )?,
                dilation: *dilation,
            });
        }
        let (classifier, classifier_shape) = upload_f32_tensor(
            &mut upload,
            store,
            "alignment_head.word_boundary_head.classifier.weight",
        )?;
        ensure_stage!(
            CohereAsrError::weights,
            classifier_shape == vec![2, config.hidden_size, 1],
            "the word boundary classifier has shape {classifier_shape:?}"
        );
        let classifier_bias = upload_vector(
            &mut upload,
            store,
            "alignment_head.word_boundary_head.classifier.bias",
        )?;
        upload.finish()?;
        Ok(Self {
            timestamp_width: timestamp_shape
                .get(1)
                .copied()
                .filter(|width| *width == encoder.hidden_size)
                .unwrap_or(encoder.hidden_size),
            width: config.hidden_size,
            mel_bins: encoder.num_mel_bins,
            subframes: encoder.subsampling_factor,
            kernel: config.kernel_size,
            weights: AlignmentWeights {
                timestamp,
                timestamp_bf16,
                timestamp_bias,
                encoder_projection,
                encoder_bias,
                subframes,
                mel_projection,
                mel_bias,
                blocks,
                classifier,
                classifier_bias,
            },
            scratch: None,
            vocab: config.vocab_size,
            trace_ctc: std::env::var_os("CT_CTC_TRACE").is_some_and(|value| value == "1"),
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab
    }

    /// One chunk of a compact (class-gathered) alignment wave.
    ///
    /// `hidden_offset`/`features_offset` are the same element offsets
    /// [`Self::forward`] takes: a packed multi-chunk encoder batch leaves chunk
    /// `c` at row `base_c` of the captured block output and of the feature rows.
    pub fn ensure_scratch(
        &mut self,
        ctx: &GpuContext,
        enc_frames: usize,
        mel_frames: usize,
        // `(chunks, active, max_enc, max_mel)` capacities the compact buffers need.
        compact: Option<(usize, usize, usize, usize)>,
    ) {
        let (chunks, active, max_enc, max_mel) = compact.unwrap_or((0, 0, 0, 0));
        let rebuild = match &self.scratch {
            None => true,
            Some(scratch) => {
                scratch.mel_frames < mel_frames
                    || scratch.enc_frames < enc_frames
                    || scratch.word_timestamp.size() < (enc_frames * self.vocab * 4) as u64
                    || scratch.compact_chunks < chunks
                    || scratch.compact_active < active
                    || scratch.compact_enc < max_enc
                    || scratch.compact_mel < max_mel
            }
        };
        if rebuild {
            // Drop before allocating.
            self.scratch = None;
            let enc = enc_frames.max(max_enc);
            let mel = mel_frames.max(max_mel);
            let chunks = chunks.max(1);
            let active = active.max(1);
            self.scratch = Some(AlignmentScratch {
                enc_frames: enc,
                mel_frames: mel,
                compact_chunks: chunks,
                compact_active: active,
                compact_enc: enc,
                compact_mel: mel,
                word_timestamp: ctx.storage_buffer_out("align-ts", enc * self.vocab * 4),
                projected: ctx.storage_buffer_out("align-proj", enc * self.width * 4),
                stretched: ctx.storage_buffer_out("align-stretch", mel * self.width * 4),
                hidden: ctx.storage_buffer_out("align-hidden", mel * self.width * 4),
                normed: ctx.storage_buffer_out("align-normed", mel * self.width * 4),
                conv: ctx.storage_buffer_out("align-conv", mel * self.width * 4),
                word_boundary: ctx.storage_buffer_out("align-bd", mel * 2 * 4),
                mask: ctx.storage_buffer_out("align-mask", mel * 4),
                im2col: ctx.storage_buffer_out("align-im2col", mel * self.kernel * self.width * 4),
                timestamp_staging: None,
                boundary_staging: ctx.readback_buffer("align-bd-readback", mel * 2),
                compact_ts: ctx.storage_buffer_out("align-compact-ts", chunks * enc * active * 4),
                compact_bd: ctx.storage_buffer_out("align-compact-bd", chunks * mel * 2 * 4),
                mask_rows: ctx.storage_buffer_out("align-mask-rows", chunks * mel * 4),
                active: ctx.storage_buffer_out("align-active", active * 4),
                gathered: ctx.storage_buffer_out("align-gathered", enc * active * 4),
                compact_ts_staging: ctx
                    .readback_buffer("align-compact-ts-readback", chunks * enc * active),
                compact_bd_staging: ctx
                    .readback_buffer("align-compact-bd-readback", chunks * mel * 2),
            });
        }
        // These fields are capacities, not the current dispatch geometry.
        // Compact chunks have different class counts; shrinking the metadata
        // would trigger unnecessary GPU reallocations on the next wider chunk.
    }

    /// The CTC head: `[T, enc_hidden] -> [T, vocab]`.
    ///
    /// Its kernel is `1`, so it is exactly a dense projection and runs as one
    /// tiled `gemm_f32`; the scalar `conv1d_f32` it used to take reads a
    /// `hidden`-wide cross-product per output element, which on a 900 s audio
    /// (~11k frames x 14965 classes) is over a second of pure memory traffic.
    #[allow(clippy::too_many_arguments)]
    fn record_ctc_head(
        &self,
        ctx: &mut GpuContext,
        kernels: &Kernels,
        encoder: &mut wgpu::CommandEncoder,
        timestamp_hidden: &wgpu::Buffer,
        out: &wgpu::Buffer,
        enc_frames: usize,
        hidden_offset: usize,
    ) -> Result<()> {
        // Packed-BF16 weights take the BF16 GEMM at any width (its small
        // tile covers `k` values the staged path rejects); the `f32`
        // fallback below keeps the previous dispatch split.
        if self.weights.timestamp_bf16 {
            return kernels.gemm_bf16(
                ctx,
                encoder,
                &Gemm {
                    scale: None,
                    m: enc_frames,
                    n: self.vocab,
                    k: self.timestamp_width,
                    a: timestamp_hidden,
                    w: &self.weights.timestamp,
                    bias: Some(&self.weights.timestamp_bias),
                    c: out,
                    alpha: 1.0,
                    beta: 0.0,
                    a_offset: hidden_offset,
                    c_offset: 0,
                },
            );
        }
        if self.timestamp_width.is_multiple_of(16) {
            return kernels.gemm_f32(
                ctx,
                encoder,
                &Gemm {
                    scale: None,
                    m: enc_frames,
                    n: self.vocab,
                    k: self.timestamp_width,
                    a: timestamp_hidden,
                    w: &self.weights.timestamp,
                    bias: Some(&self.weights.timestamp_bias),
                    c: out,
                    alpha: 1.0,
                    beta: 0.0,
                    a_offset: hidden_offset,
                    c_offset: 0,
                },
            );
        }
        kernels.conv1d_f32(
            ctx,
            encoder,
            &Conv1d {
                frames: enc_frames,
                in_ch: self.timestamp_width,
                out_ch: self.vocab,
                kernel: 1,
                dilation: 1,
                padding: 0,
                x_offset: hidden_offset,
                gelu: false,
                x: timestamp_hidden,
                weight: &self.weights.timestamp,
                bias: Some(&self.weights.timestamp_bias),
                out,
            },
        )
    }

    /// The word boundary head: projector, four dilated blocks, classifier.
    ///
    /// `scratch.mask` must already hold this chunk's padding mask; the batch path
    /// copies a row of `mask_rows` into it per chunk, because all of a wave's
    /// dispatches share one submission and a queue write would only land before
    /// all of them.
    #[allow(clippy::too_many_arguments)]
    fn record_boundary_head(
        &self,
        ctx: &mut GpuContext,
        kernels: &Kernels,
        encoder: &mut wgpu::CommandEncoder,
        scratch: &AlignmentScratch,
        boundary_hidden: &wgpu::Buffer,
        features: &wgpu::Buffer,
        enc_frames: usize,
        mel_frames: usize,
        valid_mel: usize,
        hidden_offset: usize,
        features_offset: usize,
    ) -> Result<()> {
        let width = self.width;
        kernels.alignment_projector(
            ctx,
            encoder,
            &AlignmentProjector {
                t_enc: enc_frames,
                t_mel: mel_frames,
                subframes: self.subframes,
                width,
                enc_hidden: self.timestamp_width,
                mel_bins: self.mel_bins,
                hidden: boundary_hidden,
                hidden_offset,
                enc_proj: &self.weights.encoder_projection,
                enc_bias: Some(&self.weights.encoder_bias),
                subframe: &self.weights.subframes,
                mel_proj: &self.weights.mel_projection,
                mel_bias: Some(&self.weights.mel_bias),
                features,
                features_offset,
                projected: &scratch.projected,
                out: &scratch.stretched,
                kernel: self.kernel,
                im2col: &scratch.im2col,
            },
        )?;
        // The projector writes into `stretched`; the block stack works in place
        // from there.
        kernels.copy_at(
            ctx,
            encoder,
            mel_frames * width,
            &scratch.stretched,
            0,
            &scratch.hidden,
            0,
        )?;
        for block in &self.weights.blocks {
            kernels.masked_group_norm(
                ctx,
                encoder,
                &MaskedGroupNorm {
                    frames: mel_frames,
                    channels: width,
                    groups: 1,
                    eps: GROUP_NORM_EPS,
                    mask: Some(&scratch.mask),
                    weight: &block.norm_weight,
                    bias: &block.norm_bias,
                    x: &scratch.hidden,
                    out: &scratch.normed,
                },
            )?;
            // `dilated Conv1d(k, d) -> GELU` as im2col + one tiled GEMM with the
            // activation fused into the epilogue.
            let conv = Conv1d {
                frames: mel_frames,
                in_ch: width,
                out_ch: width,
                kernel: self.kernel,
                dilation: block.dilation,
                padding: block.dilation * (self.kernel / 2),
                x_offset: 0,
                gelu: true,
                x: &scratch.normed,
                weight: &block.conv,
                bias: Some(&block.conv_bias),
                out: &scratch.conv,
            };
            kernels.im2col_dilated(ctx, encoder, &conv, &scratch.im2col)?;
            kernels.gemm_f32_gelu(
                ctx,
                encoder,
                &Gemm {
                    scale: None,
                    m: mel_frames,
                    n: width,
                    k: self.kernel * width,
                    a: &scratch.im2col,
                    w: &block.conv,
                    bias: Some(&block.conv_bias),
                    c: &scratch.conv,
                    alpha: 1.0,
                    beta: 0.0,
                    a_offset: 0,
                    c_offset: 0,
                },
            )?;
            // `h = h + (conv @ W^T + bias)`: `beta = 1.0` fuses the residual
            // into the GEMM's epilogue, so the block needs no second
            // read-modify-write pass over `[frames, width]`.
            kernels.gemm_f32(
                ctx,
                encoder,
                &Gemm {
                    scale: None,
                    m: mel_frames,
                    n: width,
                    k: width,
                    a: &scratch.conv,
                    w: &block.pointwise,
                    bias: Some(&block.pointwise_bias),
                    c: &scratch.hidden,
                    alpha: 1.0,
                    beta: 1.0,
                    a_offset: 0,
                    c_offset: 0,
                },
            )?;
        }
        kernels.conv1d_f32(
            ctx,
            encoder,
            &Conv1d {
                frames: mel_frames,
                in_ch: width,
                out_ch: 2,
                kernel: 1,
                dilation: 1,
                padding: 0,
                x_offset: 0,
                gelu: false,
                x: &scratch.hidden,
                weight: &self.weights.classifier,
                bias: Some(&self.weights.classifier_bias),
                out: &scratch.word_boundary,
            },
        )?;
        kernels.mask_zero_rows(
            ctx,
            encoder,
            mel_frames,
            valid_mel,
            2,
            &scratch.word_boundary,
        )
    }

    /// Run the heads on one chunk and read the full raw logits back.
    ///
    /// `hidden_offset` and `features_offset` are element offsets into
    /// `timestamp_hidden`/`boundary_hidden` and `features`: a packed
    /// multi-chunk encoder batch leaves chunk `c` at row `base_c`, and the two
    /// heads read exactly that chunk's rows (the CTC head as one
    /// `[frames, hidden] @ [vocab, hidden]^T` GEMM, the boundary head through
    /// the projector's own `[t_enc, enc_hidden]` slice).
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        ctx: &mut GpuContext,
        kernels: &Kernels,
        timestamp_hidden: &wgpu::Buffer,
        boundary_hidden: Option<&wgpu::Buffer>,
        enc_frames: usize,
        features: &wgpu::Buffer,
        mel_frames: usize,
        valid_mel: usize,
        with_boundary: bool,
        hidden_offset: usize,
        features_offset: usize,
    ) -> Result<AlignmentLogits> {
        ensure_stage!(
            CohereAsrError::options,
            enc_frames > 0 && mel_frames > 0 && valid_mel > 0 && valid_mel <= mel_frames,
            "alignment heads need 1..={mel_frames} valid mel frames and one encoder frame"
        );
        ensure_stage!(
            CohereAsrError::options,
            !with_boundary || boundary_hidden.is_some(),
            "the word boundary head was requested without its block output"
        );
        self.ensure_scratch(ctx, enc_frames, mel_frames, None);
        // Compact reads need a full GPU logits workspace for normalisation,
        // but must not also allocate a full-size MAP_READ buffer.
        let scratch = self.scratch.as_mut().expect("scratch exists");
        let timestamp_staging = scratch
            .timestamp_staging
            .get_or_insert_with(|| {
                ctx.readback_buffer(
                    "align-ts-readback",
                    scratch.word_timestamp.size() as usize / 4,
                )
            })
            .clone();
        let scratch = self.scratch.as_ref().expect("scratch exists");
        ensure_stage!(
            CohereAsrError::options,
            scratch.word_timestamp.size() >= (enc_frames * self.vocab * 4) as u64,
            "alignment scratch holds {} bytes, {enc_frames} frames of {} classes need {}",
            scratch.word_timestamp.size(),
            self.vocab,
            enc_frames * self.vocab * 4
        );

        // The group-norm mask is `1` for the chunk's own frames. A queue write is
        // ordered before the submission that follows it, which is why the batch
        // path copies a per-chunk row instead.
        let mut mask = vec![0u32; mel_frames];
        mask[..valid_mel].fill(1);
        ctx.queue()
            .write_buffer(&scratch.mask, 0, bytemuck::cast_slice(&mask));

        let trace = std::env::var_os("CT_ENC_TRACE").is_some();
        let mut mark = std::time::Instant::now();
        let heads_started = self.trace_ctc.then_some(mark);
        let mut encoder = ctx.encoder("alignment");
        self.record_ctc_head(
            ctx,
            kernels,
            &mut encoder,
            timestamp_hidden,
            &scratch.word_timestamp,
            enc_frames,
            hidden_offset,
        )?;
        if trace {
            eprintln!(
                "      heads: ctc dispatch {:.1} ms",
                mark.elapsed().as_secs_f64() * 1000.0
            );
            mark = std::time::Instant::now();
        }
        let boundary_count = if with_boundary {
            self.record_boundary_head(
                ctx,
                kernels,
                &mut encoder,
                scratch,
                boundary_hidden.expect("checked above"),
                features,
                enc_frames,
                mel_frames,
                valid_mel,
                hidden_offset,
                features_offset,
            )?;
            mel_frames * 2
        } else {
            0
        };
        if trace {
            eprintln!(
                "      heads: blocks encode {:.1} ms",
                mark.elapsed().as_secs_f64() * 1000.0
            );
            mark = std::time::Instant::now();
        }
        // Both copies ride in the same submission as the math, and land in
        // persistent staging buffers: one submit, one wait, two mappings.
        let boundary_staging = &scratch.boundary_staging;
        let timestamp_count = enc_frames * self.vocab;
        encoder.copy_buffer_to_buffer(
            &scratch.word_timestamp,
            0,
            &timestamp_staging,
            0,
            (timestamp_count * 4) as u64,
        );
        if boundary_count > 0 {
            encoder.copy_buffer_to_buffer(
                &scratch.word_boundary,
                0,
                boundary_staging,
                0,
                (boundary_count * 4) as u64,
            );
        }
        let read_started = self.trace_ctc.then(std::time::Instant::now);
        let mut read = ctx.submit_and_read_f32_multi(
            encoder,
            &[
                (&timestamp_staging, timestamp_count),
                (boundary_staging, boundary_count),
            ],
        )?;
        if let (Some(started), Some(read)) = (heads_started, read_started) {
            eprintln!(
                "ctc_readback mode=raw chunks=1 frames={enc_frames} vocab={} active={} ctc_bytes={} full_ctc_bytes={} boundary_bytes={} staging_bytes={} submit_wait_map_ms={:.3} heads_ms={:.3}",
                self.vocab,
                self.vocab,
                timestamp_count * 4,
                timestamp_count * 4,
                boundary_count * 4,
                timestamp_staging.size(),
                read.elapsed().as_secs_f64() * 1e3,
                started.elapsed().as_secs_f64() * 1e3,
            );
        }
        if trace {
            eprintln!(
                "      heads: submit+read {:.1} ms",
                mark.elapsed().as_secs_f64() * 1000.0
            );
        }
        let word_boundary = read.pop().unwrap_or_default();
        let word_timestamp = read.pop().unwrap_or_default();
        Ok(AlignmentLogits {
            word_timestamp,
            word_boundary,
            frames: enc_frames,
            mel_frames,
            active_classes: None,
        })
    }

    /// Conservative per-chunk budget for the compact transcription path.
    /// Existing forced alignment (text known before encoding) has its own
    /// batching and is unchanged.
    pub(crate) fn can_compact_transcription(
        &self,
        ctx: &GpuContext,
        frames: usize,
        active: &[usize],
    ) -> bool {
        let limits = ctx.limits();
        let limit = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        let limit = usize::try_from(limit).unwrap_or(usize::MAX);
        active.last().is_some_and(|last| *last < self.vocab)
            && frames <= limits.max_compute_workgroups_per_dimension as usize
            && compact_transcription_shape(frames, active.len(), self.vocab, limit)
    }

    /// Run the heads over a whole wave of chunks and read back **only** the
    /// classes `active_classes` can emit, already log-softmaxed.
    ///
    /// Forced alignment uses the supplied text; transcription can call this
    /// after its decoder returns text but before the encoder reuses its capture.
    /// For a 900 s audio forced alignment replaces, per 30 s chunk: a
    /// `[375, 14965]` = 22.5 MB readback (628 MB total), a host `log_softmax`
    /// over 157M values and a 628 MB host-side matrix with one 3.9 MB
    /// `[375, ~800]` readback (25 MB total), and the 56 blocking submits the old
    /// per-chunk loop made with 3.
    ///
    /// The CTC logits scratch is **reused** across the wave's chunks inside one
    /// encoder, so peak VRAM stays at one chunk's 22.5 MB.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_compact_batch(
        &mut self,
        ctx: &mut GpuContext,
        kernels: &Kernels,
        timestamp_hidden: &wgpu::Buffer,
        boundary_hidden: Option<&wgpu::Buffer>,
        features: &wgpu::Buffer,
        with_boundary: bool,
        active_classes: &[usize],
        spans: &[CompactSpan],
    ) -> Result<Vec<AlignmentLogits>> {
        ensure_stage!(
            CohereAsrError::options,
            !spans.is_empty() && !active_classes.is_empty(),
            "a compact alignment wave needs chunks and at least one active class"
        );
        ensure_stage!(
            CohereAsrError::options,
            !with_boundary || boundary_hidden.is_some(),
            "the word boundary head was requested without its block output"
        );
        ensure_stage!(
            CohereAsrError::options,
            active_classes.windows(2).all(|pair| pair[0] < pair[1]),
            "active classes must be sorted and deduplicated"
        );
        for span in spans {
            ensure_stage!(
                CohereAsrError::options,
                span.enc_frames > 0
                    && span.mel_frames > 0
                    && span.valid_mel > 0
                    && span.valid_mel <= span.mel_frames,
                "alignment heads need 1..={} valid mel frames and one encoder frame",
                span.mel_frames
            );
        }
        let max_enc = spans.iter().map(|span| span.enc_frames).max().unwrap_or(0);
        let max_mel = spans.iter().map(|span| span.mel_frames).max().unwrap_or(0);
        let active = active_classes.len();
        self.ensure_scratch(
            ctx,
            max_enc,
            max_mel,
            Some((spans.len(), active, max_enc, max_mel)),
        );
        let scratch = self.scratch.as_ref().expect("scratch exists");
        ensure_stage!(
            CohereAsrError::options,
            scratch.compact_chunks >= spans.len()
                && scratch.compact_active >= active
                && scratch.compact_enc >= max_enc
                && scratch.compact_mel >= max_mel,
            "compact alignment scratch is too small for {} chunks x {active} classes",
            spans.len()
        );

        // Class ids, and one padding-mask row per chunk.
        let ids: Vec<u32> = active_classes.iter().map(|id| *id as u32).collect();
        ctx.queue()
            .write_buffer(&scratch.active, 0, bytemuck::cast_slice(&ids));
        let mut masks = vec![0u32; spans.len() * max_mel];
        for (index, span) in spans.iter().enumerate() {
            masks[index * max_mel..index * max_mel + span.valid_mel].fill(1);
        }
        ctx.queue()
            .write_buffer(&scratch.mask_rows, 0, bytemuck::cast_slice(&masks));

        let trace = std::env::var_os("CT_ENC_TRACE").is_some();
        let mut mark = std::time::Instant::now();
        let heads_started = self.trace_ctc.then_some(mark);
        let mut encoder = ctx.encoder("alignment-compact");
        let mut ts_offset = 0usize;
        let mut bd_offset = 0usize;
        for (index, span) in spans.iter().enumerate() {
            self.record_ctc_head(
                ctx,
                kernels,
                &mut encoder,
                timestamp_hidden,
                &scratch.word_timestamp,
                span.enc_frames,
                span.hidden_offset,
            )?;
            kernels.ctc_log_probs_gather(
                ctx,
                &mut encoder,
                &CtcLogProbsGather {
                    frames: span.enc_frames,
                    vocab: self.vocab,
                    logits: &scratch.word_timestamp,
                    active: &scratch.active,
                    num_active: active,
                    out: &scratch.gathered,
                },
            )?;
            encoder.copy_buffer_to_buffer(
                &scratch.gathered,
                0,
                &scratch.compact_ts,
                (ts_offset * 4) as u64,
                (span.enc_frames * active * 4) as u64,
            );
            ts_offset += span.enc_frames * active;
            if with_boundary {
                encoder.copy_buffer_to_buffer(
                    &scratch.mask_rows,
                    (index * max_mel * 4) as u64,
                    &scratch.mask,
                    0,
                    (span.mel_frames * 4) as u64,
                );
                self.record_boundary_head(
                    ctx,
                    kernels,
                    &mut encoder,
                    scratch,
                    boundary_hidden.expect("checked above"),
                    features,
                    span.enc_frames,
                    span.mel_frames,
                    span.valid_mel,
                    span.hidden_offset,
                    span.features_offset,
                )?;
                encoder.copy_buffer_to_buffer(
                    &scratch.word_boundary,
                    0,
                    &scratch.compact_bd,
                    (bd_offset * 4) as u64,
                    (span.mel_frames * 2 * 4) as u64,
                );
                bd_offset += span.mel_frames * 2;
            }
            if trace {
                eprintln!(
                    "    compact chunk {index}: {} frames encoded, {:.1} ms",
                    span.enc_frames,
                    mark.elapsed().as_secs_f64() * 1000.0
                );
                mark = std::time::Instant::now();
            }
        }
        encoder.copy_buffer_to_buffer(
            &scratch.compact_ts,
            0,
            &scratch.compact_ts_staging,
            0,
            (ts_offset * 4) as u64,
        );
        if bd_offset > 0 {
            encoder.copy_buffer_to_buffer(
                &scratch.compact_bd,
                0,
                &scratch.compact_bd_staging,
                0,
                (bd_offset * 4) as u64,
            );
        }
        let read_started = self.trace_ctc.then(std::time::Instant::now);
        let mut read = ctx.submit_and_read_f32_multi(
            encoder,
            &[
                (&scratch.compact_ts_staging, ts_offset),
                (&scratch.compact_bd_staging, bd_offset),
            ],
        )?;
        if let (Some(started), Some(read)) = (heads_started, read_started) {
            let frames: usize = spans.iter().map(|span| span.enc_frames).sum();
            eprintln!(
                "ctc_readback mode=compact chunks={} frames={frames} vocab={} active={active} ctc_bytes={} full_ctc_bytes={} boundary_bytes={} staging_bytes={} submit_wait_map_ms={:.3} heads_ms={:.3}",
                spans.len(),
                self.vocab,
                ts_offset * 4,
                frames * self.vocab * 4,
                bd_offset * 4,
                scratch.compact_ts_staging.size(),
                read.elapsed().as_secs_f64() * 1e3,
                started.elapsed().as_secs_f64() * 1e3,
            );
        }
        if trace {
            eprintln!(
                "    compact wave of {} chunks: submit+read {:.1} ms",
                spans.len(),
                mark.elapsed().as_secs_f64() * 1000.0
            );
        }
        let boundaries = read.pop().unwrap_or_default();
        let timestamps = read.pop().unwrap_or_default();
        let mut out = Vec::with_capacity(spans.len());
        let (mut ts_at, mut bd_at) = (0usize, 0usize);
        for span in spans {
            let take = span.enc_frames * active;
            let boundary = if with_boundary {
                let count = span.mel_frames * 2;
                let slice = boundaries[bd_at..bd_at + count].to_vec();
                bd_at += count;
                slice
            } else {
                Vec::new()
            };
            out.push(AlignmentLogits {
                word_timestamp: timestamps[ts_at..ts_at + take].to_vec(),
                word_boundary: boundary,
                frames: span.enc_frames,
                mel_frames: span.mel_frames,
                active_classes: Some(active_classes.to_vec()),
            });
            ts_at += take;
        }
        Ok(out)
    }
}

fn compact_transcription_shape(frames: usize, active: usize, vocab: usize, limit: usize) -> bool {
    let padded_bytes = |cols: usize| {
        frames
            .checked_mul(cols)?
            .checked_mul(4)?
            .checked_next_multiple_of(16)
    };
    // A wide active set is not worth an extra GPU reduction. One dispatch
    // scans at most 32 MiB of full logits (the released models use ~21 MiB
    // per 30 s chunk). Three compact CTC buffers share an 8 MiB budget.
    frames > 0
        && active > 0
        && active <= vocab / 4
        && padded_bytes(vocab).is_some_and(|bytes| bytes <= limit.min(32 << 20))
        && padded_bytes(active).is_some_and(|bytes| bytes <= limit && bytes <= (8 << 20) / 3)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::CohereAsrConfig;
    use crate::cpu_encoder::CohereEncoderCpu;
    use crate::gpu::DeviceSelector;
    use crate::mel::FeatureExtractor;
    use crate::reference::Reference;

    #[test]
    fn compact_transcription_respects_working_set_and_valid_geometry() {
        assert!(compact_transcription_shape(375, 140, 14965, 64 << 20));
        for (frames, active) in [
            (0, 140),
            (375, 0),
            (375, 4000),
            (375, 2500),
            (usize::MAX, 140),
        ] {
            assert!(!compact_transcription_shape(
                frames,
                active,
                14965,
                64 << 20
            ));
        }
        assert!(!compact_transcription_shape(375, 140, 14965, 16 << 20));
        assert!(!compact_transcription_shape(375, 140, 80_000, 256 << 20));
    }

    #[test]
    fn alignment_heads_match_the_cpu_and_the_reference() {
        let dir = crate::config::tests::nano_dir();
        let Some(reference) = Reference::load(&Reference::nano_dir("15s_en_en")) else {
            return;
        };
        if !crate::config::is_checkpoint_dir(&dir) {
            eprintln!("skipping: no checkpoint at {}", dir.display());
            return;
        }
        let wav = std::path::PathBuf::from("D:/Qwen3-ASR/fixtures/15s_en.wav");
        if !wav.is_file() {
            eprintln!("skipping: no {}", wav.display());
            return;
        }
        let config = CohereAsrConfig::load(&dir).unwrap();
        let processor = crate::config::ProcessorConfig::load(&dir).unwrap();
        let extractor = FeatureExtractor::new(&processor.feature_extractor).unwrap();
        let samples =
            crate::audio::load_path(wav.as_path(), crate::ChannelSelector::Average).unwrap();
        let features = extractor.extract(&samples).unwrap();
        let store = WeightStore::load(&dir).unwrap();
        let selector = DeviceSelector::from_env().unwrap_or_default();
        let mut ctx = match GpuContext::new_on(&selector) {
            Ok(ctx) => ctx,
            Err(error) => {
                eprintln!("skipping: no GPU adapter ({error})");
                return;
            }
        };
        let kernels = Kernels::new(&ctx).unwrap();
        let head = &config.alignment_head_config;
        let encoder = CohereEncoderCpu::load(&store, &config.encoder_config).unwrap();
        let output = encoder
            .forward(
                features.row(0),
                features.n_frames,
                Some(features.attention_mask_row(0)),
                None,
                &[head.word_timestamp_layer, head.word_boundary_layer],
            )
            .unwrap();
        let timestamp = output
            .captured
            .iter()
            .find(|(layer, _)| *layer == head.word_timestamp_layer)
            .unwrap()
            .1
            .clone();
        let boundary = output
            .captured
            .iter()
            .find(|(layer, _)| *layer == head.word_boundary_layer)
            .unwrap()
            .1
            .clone();
        let mel = features.n_frames;
        let mut feature_values = vec![0.0f32; mel * features.feature_size];
        feature_values[..features.row(0).len()].copy_from_slice(features.row(0));
        let ts_buf = ctx.upload_f32("align-ts-hidden", &timestamp);
        let bd_buf = ctx.upload_f32("align-bd-hidden", &boundary);
        let features_buf = ctx.upload_f32("align-features", &feature_values);
        let mut heads =
            AlignmentHeadsGpu::load(&ctx, &store, &config.encoder_config, head).unwrap();
        let logits = heads
            .forward(
                &mut ctx,
                &kernels,
                &ts_buf,
                Some(&bd_buf),
                output.frames,
                &features_buf,
                mel,
                features.attention_mask_sum(0),
                true,
                0,
                0,
            )
            .unwrap();
        let cpu_heads =
            crate::alignment::AlignmentHeads::load(&store, &config.encoder_config, head).unwrap();
        let expected = cpu_heads
            .forward(
                &timestamp,
                &boundary,
                output.frames,
                features.row(0),
                mel,
                Some(features.attention_mask_row(0)),
            )
            .unwrap();
        let ts_diff = crate::reference::diff(&expected.word_timestamp, &logits.word_timestamp);
        let bd_diff = crate::reference::diff(&expected.word_boundary, &logits.word_boundary);
        eprintln!("gpu ctc head vs cpu: {ts_diff}");
        eprintln!("gpu boundary head vs cpu: {bd_diff}");
        assert!(ts_diff.max_abs < 1e-2, "{ts_diff}");
        assert!(bd_diff.max_abs < 1e-2, "{bd_diff}");
        let want_ts = reference.get("word_timestamp_logits");
        let count = want_ts.data.len().min(logits.word_timestamp.len());
        let diff = crate::reference::diff(&want_ts.data[..count], &logits.word_timestamp[..count]);
        eprintln!("gpu ctc head vs reference: {diff}");
        let want_bd = reference.get("word_boundary_logits");
        let count = want_bd.data.len().min(logits.word_boundary.len());
        let diff = crate::reference::diff(&want_bd.data[..count], &logits.word_boundary[..count]);
        eprintln!("gpu boundary head vs reference: {diff}");

        // The 80 ms path skips the boundary head entirely.
        let ctc_only = heads
            .forward(
                &mut ctx,
                &kernels,
                &ts_buf,
                None,
                output.frames,
                &features_buf,
                mel,
                features.attention_mask_sum(0),
                false,
                0,
                0,
            )
            .unwrap();
        assert!(ctc_only.word_boundary.is_empty());
        assert_eq!(ctc_only.word_timestamp, logits.word_timestamp);
    }
}
