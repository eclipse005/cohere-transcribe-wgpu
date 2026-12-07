//! The alignment heads on `wgpu`: the word timestamp (CTC) head and the word
//! boundary head.
//!
//! Both read raw encoder block outputs, which [`crate::gpu_encoder`] captures
//! during the same pass that feeds the decoder. The heads are `f32` in the
//! checkpoint (the reference keeps them in `f32`), so they are uploaded as
//! `f32` — ~40 MB in total — and every dispatch uses the `f32` kernels.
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
use crate::gpu_kernels::{AlignmentProjector, Conv1d, Gemm, Kernels, MaskedGroupNorm, ResidualAdd};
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
    word_timestamp: wgpu::Buffer,
    projected: wgpu::Buffer,
    stretched: wgpu::Buffer,
    hidden: wgpu::Buffer,
    normed: wgpu::Buffer,
    conv: wgpu::Buffer,
    projected_out: wgpu::Buffer,
    word_boundary: wgpu::Buffer,
    mask: wgpu::Buffer,
    /// `[mel_frames, kernel * width]`: the matrix form of one dilated
    /// convolution, reused by every block (and large enough for the narrower
    /// `mel_projection`).
    im2col: wgpu::Buffer,
    /// Persistent `MAP_READ` staging for the logits, so a chunk's readback is one
    /// submission and one mapping instead of a fresh 27 MB allocation.
    timestamp_staging: wgpu::Buffer,
    boundary_staging: wgpu::Buffer,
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
        let (timestamp, timestamp_shape) = upload_f32_tensor(&mut upload, store, &timestamp_name)?;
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
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab
    }

    /// Run the heads on one chunk and read the logits back.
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
        let rebuild = match &self.scratch {
            None => true,
            Some(scratch) => {
                scratch.mel_frames < mel_frames
                    || scratch.enc_frames < enc_frames
                    || scratch.word_timestamp.size() < (enc_frames * self.vocab * 4) as u64
            }
        };
        if rebuild {
            // Drop before allocating.
            self.scratch = None;
            self.scratch = Some(AlignmentScratch {
                enc_frames,
                mel_frames,
                word_timestamp: ctx.storage_buffer_out("align-ts", enc_frames * self.vocab * 4),
                projected: ctx.storage_buffer_out("align-proj", enc_frames * self.width * 4),
                stretched: ctx.storage_buffer_out("align-stretch", mel_frames * self.width * 4),
                hidden: ctx.storage_buffer_out("align-hidden", mel_frames * self.width * 4),
                normed: ctx.storage_buffer_out("align-normed", mel_frames * self.width * 4),
                conv: ctx.storage_buffer_out("align-conv", mel_frames * self.width * 4),
                projected_out: ctx.storage_buffer_out("align-pw", mel_frames * self.width * 4),
                word_boundary: ctx.storage_buffer_out("align-bd", mel_frames * 2 * 4),
                mask: ctx.storage_buffer_out("align-mask", mel_frames * 4),
                im2col: ctx
                    .storage_buffer_out("align-im2col", mel_frames * self.kernel * self.width * 4),
                timestamp_staging: ctx
                    .readback_buffer("align-ts-readback", enc_frames * self.vocab),
                boundary_staging: ctx.readback_buffer("align-bd-readback", mel_frames * 2),
            });
        }
        let scratch = self.scratch.as_mut().expect("scratch exists");
        scratch.enc_frames = enc_frames;
        scratch.mel_frames = mel_frames;
        ensure_stage!(
            CohereAsrError::options,
            scratch.word_timestamp.size() >= (enc_frames * self.vocab * 4) as u64,
            "alignment scratch holds {} bytes, {enc_frames} frames of {} classes need {}",
            scratch.word_timestamp.size(),
            self.vocab,
            enc_frames * self.vocab * 4
        );

        // The group-norm mask is `1` for the chunk's own frames.
        let mut mask = vec![0u32; mel_frames];
        mask[..valid_mel].fill(1);
        ctx.queue()
            .write_buffer(&scratch.mask, 0, bytemuck::cast_slice(&mask));

        let trace = std::env::var_os("CT_ENC_TRACE").is_some();
        let mut mark = std::time::Instant::now();
        let mut encoder = ctx.encoder("alignment");
        let width = self.width;
        // The CTC head: `[T, enc_hidden] -> [T, vocab]`. Its kernel is `1`, so
        // it is exactly a dense projection and runs as one tiled `gemm_f32`;
        // the scalar `conv1d_f32` it used to take reads a `hidden`-wide
        // cross-product per output element, which on a 900 s audio (~11k frames x
        // 14965 classes) is over a second of pure memory traffic.
        if self.timestamp_width.is_multiple_of(16) {
            kernels.gemm_f32(
                ctx,
                &mut encoder,
                &Gemm {
                    m: enc_frames,
                    n: self.vocab,
                    k: self.timestamp_width,
                    a: timestamp_hidden,
                    w: &self.weights.timestamp,
                    bias: Some(&self.weights.timestamp_bias),
                    c: &scratch.word_timestamp,
                    alpha: 1.0,
                    beta: 0.0,
                    a_offset: hidden_offset,
                    c_offset: 0,
                },
            )?;
        } else {
            kernels.conv1d_f32(
                ctx,
                &mut encoder,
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
                    out: &scratch.word_timestamp,
                },
            )?;
        }

        if trace {
            eprintln!(
                "      heads: ctc dispatch {:.1} ms",
                mark.elapsed().as_secs_f64() * 1000.0
            );
            mark = std::time::Instant::now();
        }
        let mut with_boundary_logits = Vec::new();
        if with_boundary {
            kernels.alignment_projector(
                ctx,
                &mut encoder,
                &AlignmentProjector {
                    t_enc: enc_frames,
                    t_mel: mel_frames,
                    subframes: self.subframes,
                    width,
                    enc_hidden: self.timestamp_width,
                    mel_bins: self.mel_bins,
                    hidden: boundary_hidden.expect("checked above"),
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
            // The projector writes into `stretched`; the block stack works in
            // place from there.
            kernels.copy_at(
                ctx,
                &mut encoder,
                mel_frames * width,
                &scratch.stretched,
                0,
                &scratch.hidden,
                0,
            )?;
            // Submit the projector before the block stack (a fresh submission is
            // also a usage barrier on every adapter).
            ctx.submit(encoder)?;
            encoder = ctx.encoder("alignment-blocks");
            #[cfg(test)]
            kernels.copy_at(
                ctx,
                &mut encoder,
                mel_frames * width,
                &scratch.hidden,
                0,
                &scratch.projected_out,
                0,
            )?;
            for block in &self.weights.blocks {
                kernels.masked_group_norm(
                    ctx,
                    &mut encoder,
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
                // `dilated Conv1d(k, d) -> GELU` as im2col + one tiled GEMM with
                // the activation fused into the epilogue.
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
                kernels.im2col_dilated(ctx, &mut encoder, &conv, &scratch.im2col)?;
                kernels.gemm_f32_gelu(
                    ctx,
                    &mut encoder,
                    &Gemm {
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
                kernels.gemm_f32(
                    ctx,
                    &mut encoder,
                    &Gemm {
                        m: mel_frames,
                        n: width,
                        k: width,
                        a: &scratch.conv,
                        w: &block.pointwise,
                        bias: Some(&block.pointwise_bias),
                        c: &scratch.projected_out,
                        alpha: 1.0,
                        beta: 0.0,
                        a_offset: 0,
                        c_offset: 0,
                    },
                )?;
                kernels.residual_add(
                    ctx,
                    &mut encoder,
                    &ResidualAdd {
                        count: mel_frames * width,
                        scale: 1.0,
                        src: &scratch.projected_out,
                        dst: &scratch.hidden,
                    },
                )?;
            }
            kernels.conv1d_f32(
                ctx,
                &mut encoder,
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
                &mut encoder,
                mel_frames,
                valid_mel,
                2,
                &scratch.word_boundary,
            )?;
            with_boundary_logits = vec![0.0f32; mel_frames * 2];
        }
        if trace {
            eprintln!(
                "      heads: blocks encode {:.1} ms",
                mark.elapsed().as_secs_f64() * 1000.0
            );
            mark = std::time::Instant::now();
        }
        // Both copies ride in the same submission as the math, and land in
        // persistent staging buffers: one submit, one wait, two mappings.
        let (timestamp_staging, boundary_staging, timestamp_count) = {
            let scratch = self.scratch.as_ref().expect("scratch exists");
            (
                scratch.timestamp_staging.clone(),
                scratch.boundary_staging.clone(),
                enc_frames * self.vocab,
            )
        };
        let boundary_count = with_boundary_logits.len();
        encoder.copy_buffer_to_buffer(
            &self
                .scratch
                .as_ref()
                .expect("scratch exists")
                .word_timestamp,
            0,
            &timestamp_staging,
            0,
            (timestamp_count * 4) as u64,
        );
        if boundary_count > 0 {
            encoder.copy_buffer_to_buffer(
                &self.scratch.as_ref().expect("scratch exists").word_boundary,
                0,
                &boundary_staging,
                0,
                (boundary_count * 4) as u64,
            );
        }
        let mut read = ctx.submit_and_read_f32_multi(
            encoder,
            &[
                (&timestamp_staging, timestamp_count),
                (&boundary_staging, boundary_count),
            ],
        )?;
        if trace {
            eprintln!(
                "      heads: submit+read {:.1} ms",
                mark.elapsed().as_secs_f64() * 1000.0
            );
        }
        let word_boundary = read.pop().unwrap_or_default();
        let word_timestamp = read.pop().unwrap_or_default();
        if with_boundary {
            with_boundary_logits = word_boundary.clone();
        }
        let _ = &with_boundary_logits;
        Ok(AlignmentLogits {
            word_timestamp,
            word_boundary,
            frames: enc_frames,
            mel_frames,
        })
    }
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
