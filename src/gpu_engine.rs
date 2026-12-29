//! The GPU engine: one checkpoint, resident weights, audio in and transcripts
//! (with optional word times) out.
//!
//! It ties [`GpuContext`], [`Kernels`], [`CohereEncoderGpu`],
//! [`CohereDecoderGpu`], [`AlignmentHeadsGpu`], the log-Mel front end and the
//! tokenizers into the reference's `apply_transcription_request` / `generate` /
//! `align_word_timestamps` flow.
//!
//! Long audio is processed in streaming micro-batches: up to
//! [`MICRO_BATCH`] chunks are encoded one after another (each writing its
//! bridge and every layer's cross-attention K/V into its own source lane), then
//! decoded in a *single* batched pass. Word timestamps are produced from the two
//! alignment blocks captured during that same encoder pass — the encoder never
//! runs twice for one request. Temporary buffers live in the encoder/decoder
//! scratch and are released before the next micro-batch, so even the 2B
//! checkpoint on 878.8 s of audio stays far below 8 GB of VRAM.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use crate::alignment::{AlignedAudio, Aligner, AlignmentLogits, RowAlignment, RowFrames};
use crate::api::LoadScope;
use crate::config::{CohereAsrConfig, ProcessorConfig};
use crate::cpu_decoder::BeamOptions;
use crate::cpu_encoder::subsampled_length;
use crate::cpu_engine::{DecodeOptions, TimestampMode};
use crate::error::{CohereAsrError, Result, ensure_stage};
use crate::gpu::{DeviceInfo, GpuBackend, GpuContext};
use crate::gpu_alignment::{AlignmentHeadsGpu, CompactSpan};
use crate::gpu_decoder::CohereDecoderGpu;
use crate::gpu_encoder::{CohereEncoderGpu, EncoderCapture, EncoderChunk};
use crate::gpu_kernels::Kernels;
use crate::mel::{FeatureExtractor, MelFeatures};
use crate::tokenizer::{Language, Tokenizers};
use crate::weights::WeightStore;

/// Hard cap on the chunks decoded together in one batched pass (each additional
/// lane also has to fit [`crate::gpu_decoder::DECODE_CROSS_KV_BUDGET`]).
pub const MICRO_BATCH: usize = crate::gpu_decoder::MAX_DECODE_LANES;

/// Scratch VRAM one packed encoder batch may hold.
///
/// A packed batch runs every dense projection over all of its chunks at once, so
/// the GEMM tile is full instead of a third full; the cap keeps the activations
/// of a 900 s audio (thirty chunks) to a few hundred MiB by packing a handful of
/// chunks per pass instead of all of them.
pub const ENCODER_PACKED_BUDGET: usize = 320 << 20;

#[derive(Clone, Copy)]
enum WaveAlignment<'a> {
    Raw,
    Compact(&'a [usize]),
    AfterDecode,
}

// The text-aware path has been validated on hardware Vulkan. Keep the
// established timestamp schedule for software adapters and other backends.
fn compact_ctc_by_default(
    backend: GpuBackend,
    device_type: wgpu::DeviceType,
    timestamps: TimestampMode,
    beams: usize,
) -> bool {
    backend == GpuBackend::Vulkan
        && matches!(
            device_type,
            wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
        )
        && timestamps != TimestampMode::None
        && beams <= 1
}

#[cfg(test)]
#[test]
fn compact_ctc_is_automatic_only_for_supported_vulkan_transcription() {
    let gpu = wgpu::DeviceType::DiscreteGpu;
    for mode in [TimestampMode::Ctc, TimestampMode::Both] {
        assert!(compact_ctc_by_default(GpuBackend::Vulkan, gpu, mode, 1));
        assert!(compact_ctc_by_default(
            GpuBackend::Vulkan,
            wgpu::DeviceType::IntegratedGpu,
            mode,
            1,
        ));
        for backend in [GpuBackend::Metal, GpuBackend::Dx12, GpuBackend::Gl] {
            assert!(!compact_ctc_by_default(backend, gpu, mode, 1));
        }
        assert!(!compact_ctc_by_default(
            GpuBackend::Vulkan,
            wgpu::DeviceType::Cpu,
            mode,
            1,
        ));
        assert!(!compact_ctc_by_default(GpuBackend::Vulkan, gpu, mode, 2));
    }
    assert!(!compact_ctc_by_default(
        GpuBackend::Vulkan,
        gpu,
        TimestampMode::None,
        1,
    ));
}

// A larger wave would reuse/overwrite the captured blocks before its
// decoder returned the text. Keep the old schedule rather than snapshotting
// captures or breaking an existing encoder/decoder batch apart.
fn can_defer_ctc(rows: usize, packed_supported: bool, packed_capacity: usize) -> bool {
    rows == 1 || (rows > 1 && packed_supported && rows <= packed_capacity)
}

#[cfg(test)]
#[test]
fn ctc_deferral_never_crosses_an_encoder_scratch_reuse() {
    assert!(!can_defer_ctc(0, true, 4));
    assert!(can_defer_ctc(1, false, 1));
    assert!(can_defer_ctc(3, true, 3));
    assert!(!can_defer_ctc(4, true, 3));
    assert!(!can_defer_ctc(2, false, 5));
}

/// The stage timings of one request, in milliseconds (except `audio_s`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuTimings {
    pub preprocess_ms: f64,
    pub encode_ms: f64,
    pub decode_ms: f64,
    pub align_ms: f64,
    pub total_ms: f64,
    pub audio_s: f64,
    /// `audio_s / (total_ms / 1000)`.
    pub rtfx: f64,
}

/// One audio's GPU result.
#[derive(Clone, Debug, Default)]
pub struct GpuTranscription {
    pub text: String,
    pub chunk_texts: Vec<String>,
    pub token_ids: Vec<Vec<u32>>,
    pub aligned: Option<AlignedAudio>,
    pub timings: GpuTimings,
}

/// Everything one checkpoint needs at run time, resident on the adapter.
pub struct GpuEngine {
    config: CohereAsrConfig,
    processor: ProcessorConfig,
    tokenizers: Arc<Tokenizers>,
    punct: crate::punct_recovery::PunctuationSet,
    extractor: FeatureExtractor,
    context: GpuContext,
    kernels: Kernels,
    encoder: CohereEncoderGpu,
    decoder: Option<CohereDecoderGpu>,
    heads: Option<AlignmentHeadsGpu>,
    /// Timings of the last [`GpuEngine::align_text`] call.
    last_timings: GpuTimings,
}

impl GpuEngine {
    /// Open the checkpoint and stream every weight to the adapter.
    pub fn load(model_dir: &Path) -> Result<Self> {
        Self::load_on(model_dir, &crate::gpu::DeviceSelector::from_env()?)
    }

    pub fn load_on(model_dir: &Path, selector: &crate::gpu::DeviceSelector) -> Result<Self> {
        let config = CohereAsrConfig::load(model_dir)?;
        let processor = ProcessorConfig::load(model_dir)?;
        config.validate_processor(&processor)?;
        let tokenizers = Arc::new(Tokenizers::load(model_dir)?);
        let extractor = FeatureExtractor::new(&processor.feature_extractor)?;
        Self::load_on_with_parts(
            model_dir,
            selector,
            config,
            processor,
            tokenizers,
            extractor,
            LoadScope::Full,
        )
    }

    /// Open the adapter and stream every weight, reusing config/tokenizer/
    /// extractor parts the caller already parsed (the `Transcriber`'s
    /// `Processor`) so a checkpoint's JSON files are parsed once.
    pub fn load_on_with_parts(
        model_dir: &Path,
        selector: &crate::gpu::DeviceSelector,
        config: CohereAsrConfig,
        processor: ProcessorConfig,
        tokenizers: Arc<Tokenizers>,
        extractor: FeatureExtractor,
        scope: LoadScope,
    ) -> Result<Self> {
        let trace = std::env::var_os("CT_LOAD_TRACE").is_some();
        let mark = Instant::now();
        let store = WeightStore::load_for_model(model_dir, Some(&config))?;
        #[cfg(all(feature = "cpu-quant", not(feature = "gpu-quant")))]
        if store.packed_manifest.is_some() {
            return Err(CohereAsrError::InvalidOptions(
                "this build only supports packed models on CPU; select --backend cpu or rebuild with --features gpu-quant".into(),
            ));
        }
        if trace {
            eprintln!("load: mmap {:.3} s", mark.elapsed().as_secs_f64());
        }
        Self::load_with_store(
            store, selector, config, processor, tokenizers, extractor, scope,
        )
    }

    pub(crate) fn load_with_store(
        store: WeightStore,
        selector: &crate::gpu::DeviceSelector,
        config: CohereAsrConfig,
        processor: ProcessorConfig,
        tokenizers: Arc<Tokenizers>,
        extractor: FeatureExtractor,
        scope: LoadScope,
    ) -> Result<Self> {
        config.validate_processor(&processor)?;
        let trace = std::env::var_os("CT_LOAD_TRACE").is_some();
        let mark = Instant::now();
        let context = GpuContext::new_on(selector)?;
        if trace {
            eprintln!("load: context {:.3} s", mark.elapsed().as_secs_f64());
        }
        // Kernel compilation depends only on the device, never on the
        // weights, so run it on a side thread while the uploads stream on
        // this one. Everything is still joined before returning, so the
        // first inference sees no compile stall. On DX12 this hides most
        // of the ~1.3 s cold compile behind the multi-second upload.
        let alignment_layer = config
            .alignment_head_config
            .word_timestamp_layer
            .max(config.alignment_head_config.word_boundary_layer);
        let layer_count = if scope == LoadScope::AlignOnly {
            alignment_layer + 1
        } else {
            config.encoder_config.num_hidden_layers
        };
        #[cfg(feature = "gpu-quant")]
        let packed = store.packed_manifest.is_some();
        let (kernels, encoder, decoder, heads) = std::thread::scope(|scope_thread| -> Result<_> {
            let kernels_handle = scope_thread.spawn(|| -> Result<Kernels> {
                let kernels = Kernels::new(&context)?;
                #[cfg(feature = "gpu-quant")]
                let kernels = if packed {
                    let mut kernels = kernels;
                    kernels.enable_packed(&context);
                    kernels
                } else {
                    kernels
                };
                Ok(kernels)
            });
            let encoder = CohereEncoderGpu::load_with_layers(
                &context,
                &store,
                &config.encoder_config,
                layer_count,
            )?;
            let decoder = if scope == LoadScope::AlignOnly {
                None
            } else {
                Some(CohereDecoderGpu::load(
                    &context,
                    &store,
                    &config.decoder_config,
                )?)
            };
            let heads = if scope == LoadScope::NoTimestamps {
                None
            } else {
                Some(AlignmentHeadsGpu::load(
                    &context,
                    &store,
                    &config.encoder_config,
                    &config.alignment_head_config,
                )?)
            };
            let kernels = match kernels_handle.join() {
                Ok(kernels) => kernels?,
                Err(payload) => std::panic::resume_unwind(payload),
            };
            Ok((kernels, encoder, decoder, heads))
        })?;
        if trace {
            #[cfg(feature = "gpu-quant")]
            eprintln!("load: model_buffer_bytes={}", context.bulk_storage_bytes());
            eprintln!(
                "load: kernels+uploads {:.3} s ({} ms in compile)",
                mark.elapsed().as_secs_f64(),
                kernels.compile_millis
            );
        }
        context.wait_idle()?;
        context.save_pipeline_cache();
        // The mmap is no longer needed: every weight is resident on the adapter.
        drop(store);
        let punct = crate::punct_recovery::PunctuationSet::from_tokenizer(&tokenizers.main);
        Ok(Self {
            config,
            processor,
            tokenizers,
            punct,
            extractor,
            context,
            kernels,
            encoder,
            decoder,
            heads,
            last_timings: GpuTimings::default(),
        })
    }

    pub fn config(&self) -> &CohereAsrConfig {
        &self.config
    }

    pub fn processor(&self) -> &ProcessorConfig {
        &self.processor
    }

    pub fn tokenizers(&self) -> &Tokenizers {
        &self.tokenizers
    }

    pub fn context(&self) -> &GpuContext {
        &self.context
    }

    pub fn device_info(&self) -> &DeviceInfo {
        self.context.info()
    }

    pub fn adapter_description(&self) -> &str {
        self.context.adapter_description()
    }

    pub fn encoder(&self) -> &CohereEncoderGpu {
        &self.encoder
    }

    pub fn decoder(&self) -> Option<&CohereDecoderGpu> {
        self.decoder.as_ref()
    }

    fn decoder_ref(&self) -> &CohereDecoderGpu {
        self.decoder
            .as_ref()
            .expect("decoder loaded: scope guards run at the entry points")
    }

    /// The `audio_chunk_index` a caller would pass to `processor.decode`.
    pub fn features(&self, audios: &[&[f32]]) -> Result<MelFeatures> {
        self.extractor.extract_batch(audios)
    }

    fn eos(&self) -> u32 {
        self.config
            .decoder_config
            .eos_token_id
            .or(self.config.eos_token_id)
            .unwrap_or(3)
    }

    fn pad(&self) -> u32 {
        self.config
            .decoder_config
            .pad_token_id
            .or(self.config.pad_token_id)
            .unwrap_or(2)
    }

    /// One decoder prompt per audio.
    fn prompts(
        &self,
        language: &[Option<Language>],
        mode: crate::tokenizer::TranscriptMode,
        audios: usize,
    ) -> Result<Vec<Vec<u32>>> {
        (0..audios)
            .map(|audio| {
                Ok(self
                    .tokenizers
                    .render_prompt(&self.processor, mode, language[audio])?
                    .token_ids)
            })
            .collect()
    }

    /// The capture/max-layer plan of a timestamp request.
    fn capture_plan(
        &self,
        timestamps: TimestampMode,
        early_exit: bool,
    ) -> (EncoderCapture, Option<usize>, bool) {
        let head = &self.config.alignment_head_config;
        match (timestamps, early_exit) {
            (TimestampMode::None, _) => (EncoderCapture::default(), None, false),
            (TimestampMode::Ctc, _) => (
                EncoderCapture {
                    timestamp_layer: Some(head.word_timestamp_layer),
                    boundary_layer: None,
                },
                early_exit.then_some(head.word_timestamp_layer),
                false,
            ),
            (TimestampMode::Both, early) => (
                EncoderCapture {
                    timestamp_layer: Some(head.word_timestamp_layer),
                    boundary_layer: Some(head.word_boundary_layer),
                },
                early.then_some(head.word_timestamp_layer.max(head.word_boundary_layer)),
                true,
            ),
        }
    }

    /// Transcribe one or more audios (each 16 kHz mono f32), with per-audio
    /// language and one shared decode/timestamp configuration.
    pub fn transcribe(
        &mut self,
        audios: &[&[f32]],
        languages: &[Option<Language>],
        options: &DecodeOptions,
        timestamps: TimestampMode,
    ) -> Result<Vec<GpuTranscription>> {
        ensure_stage!(
            CohereAsrError::options,
            !audios.is_empty() && languages.len() == audios.len(),
            "transcribe needs one audio per language entry"
        );
        ensure_stage!(
            CohereAsrError::options,
            self.decoder.is_some(),
            "engine was loaded with LoadScope::AlignOnly; transcribe needs LoadScope::Full"
        );
        ensure_stage!(
            CohereAsrError::options,
            timestamps == TimestampMode::None || self.heads.is_some(),
            "engine was loaded with LoadScope::NoTimestamps; timestamp requests need LoadScope::Full"
        );
        let started = Instant::now();
        let preprocess = Instant::now();
        let features = self.features(audios)?;
        let preprocess_ms = preprocess.elapsed().as_secs_f64() * 1000.0;
        let rows = features.rows();
        let prompts_per_audio = self.prompts(languages, options.mode, audios.len())?;
        let row_prompts: Vec<Vec<u32>> = features
            .audio_chunk_index
            .iter()
            .map(|(audio, _)| prompts_per_audio[*audio].clone())
            .collect();
        ensure_stage!(
            CohereAsrError::options,
            row_prompts.len() == rows,
            "{} prompts for {rows} feature rows",
            row_prompts.len()
        );

        let eos = self.eos();
        let pad = self.pad();
        let with_boundary = timestamps == TimestampMode::Both;
        let capture = if timestamps == TimestampMode::None {
            EncoderCapture::default()
        } else {
            self.capture_plan(timestamps, false).0
        };

        let device = self.context.info();
        let compact_ctc = compact_ctc_by_default(
            device.backend,
            device.device_type,
            timestamps,
            options.beams,
        );
        let mut early_texts: Vec<Option<String>> = vec![None; rows];
        let mut post_decode_heads_ms = 0.0;
        let mut token_ids = vec![Vec::new(); rows];
        let mut alignment: Vec<Option<AlignmentLogits>> = vec![None; rows];
        let mut encode_ms = 0.0;
        let mut decode_ms = 0.0;
        if options.beams > 1 {
            // Beam search: one chunk at a time, `beams` lanes inside the chunk.
            for row in 0..rows {
                let prompt = &row_prompts[row];
                let max_new = options.max_length.saturating_sub(prompt.len()).max(1);
                let latent = subsampled_length(
                    &self.config.encoder_config,
                    features.attention_mask_sum(row),
                )
                .max(1);
                // The decode scratch has to exist before the encoder runs: a
                // priming encode writes every layer's cross-attention K/V into
                // lane 0, so allocating the scratch afterwards would leave
                // `prime_cross` with nowhere to write.
                self.decoder
                    .as_mut()
                    .expect("decoder loaded: scope guards run at the entry points")
                    .ensure_capacity(
                        &self.context,
                        options.beams.min(crate::gpu_decoder::MAX_DECODE_LANES),
                        prompt.len() + max_new,
                        1,
                        latent,
                        prompt.len(),
                        true,
                    )?;
                let encoded = Instant::now();
                let logits = self.encode_and_prime_row(&features, row, capture)?;
                encode_ms += encoded.elapsed().as_secs_f64() * 1000.0;
                alignment[row] = logits;
                let source = vec![0usize; options.beams];
                self.decoder
                    .as_mut()
                    .expect("decoder loaded: scope guards run at the entry points")
                    .set_sources(&self.context, &source, std::slice::from_ref(&latent))?;
                let decoded = Instant::now();
                token_ids[row] = self
                    .decoder
                    .as_mut()
                    .expect("decoder loaded: scope guards run at the entry points")
                    .decode_beam(
                        &mut self.context,
                        &self.kernels,
                        prompt,
                        BeamOptions {
                            num_beams: options.beams,
                            length_penalty: options.length_penalty,
                            early_stopping: options.early_stopping,
                            max_new_tokens: max_new,
                            eos_token_id: eos,
                            pad_token_id: pad,
                            repetition_guard: options.repetition_guard,
                        },
                    )?;
                decode_ms += decoded.elapsed().as_secs_f64() * 1000.0;
            }
        } else {
            // Greedy: length-bucketed micro-batches of chunks decoded together
            // so short clips never pay the padding cost of a 30 s clip in a
            // mixed-length batch. Results scatter back to original row indices.
            let mut order: Vec<usize> = (0..rows).collect();
            if rows > 1 {
                order.sort_by_key(|&r| (row_prompts[r].len(), features.attention_mask_sum(r)));
            }
            let mut pos = 0usize;
            while pos < rows {
                let first = order[pos];
                let prompt_len = row_prompts[first].len();
                let mut end = pos + 1;
                let mut max_src = subsampled_length(
                    &self.config.encoder_config,
                    features.attention_mask_sum(first),
                )
                .max(1);
                while end < rows
                    && end - pos < MICRO_BATCH
                    && row_prompts[order[end]].len() == prompt_len
                {
                    let next = subsampled_length(
                        &self.config.encoder_config,
                        features.attention_mask_sum(order[end]),
                    )
                    .max(1);
                    // Extend until the extra lane's cross KV cache no longer
                    // fits the decode budget: wider batches amortise every
                    // weight read of the decoder across all lanes.
                    if end - pos + 1 > self.decoder_ref().max_lanes_for_source(max_src.max(next)) {
                        break;
                    }
                    max_src = max_src.max(next);
                    end += 1;
                }
                let wave = &order[pos..end];
                let lanes = wave.len();
                let latents: Vec<usize> = wave
                    .iter()
                    .map(|&index| {
                        subsampled_length(
                            &self.config.encoder_config,
                            features.attention_mask_sum(index),
                        )
                    })
                    .collect();
                let max_src = latents.iter().copied().max().unwrap_or(1).max(1);
                let max_new = options.max_length.saturating_sub(prompt_len).max(1);
                self.decoder
                    .as_mut()
                    .expect("decoder loaded: scope guards run at the entry points")
                    .ensure_capacity(
                        &self.context,
                        lanes,
                        prompt_len + max_new,
                        lanes,
                        max_src,
                        prompt_len,
                        false,
                    )?;
                let encoded = Instant::now();
                let defer = compact_ctc
                    && can_defer_ctc(
                        wave.len(),
                        self.encoder.supports_packed_batch(),
                        self.packed_wave_capacity(&features, wave),
                    );
                let wave_logits = self.encode_wave(
                    &features,
                    wave,
                    0,
                    None,
                    capture,
                    with_boundary,
                    true,
                    if defer {
                        WaveAlignment::AfterDecode
                    } else {
                        WaveAlignment::Raw
                    },
                )?;
                for (&row_idx, logits) in wave.iter().zip(wave_logits) {
                    alignment[row_idx] = logits;
                }
                encode_ms += encoded.elapsed().as_secs_f64() * 1000.0;
                let source: Vec<usize> = (0..lanes).collect();
                self.decoder
                    .as_mut()
                    .expect("decoder loaded: scope guards run at the entry points")
                    .set_sources(&self.context, &source, &latents)?;
                let decoded = Instant::now();
                let prompts: Vec<Vec<u32>> = wave
                    .iter()
                    .map(|&index| row_prompts[index].clone())
                    .collect();
                let mut decoded_rows = self
                    .decoder
                    .as_mut()
                    .expect("decoder loaded: scope guards run at the entry points")
                    .decode_greedy(
                        &mut self.context,
                        &self.kernels,
                        &prompts,
                        max_new,
                        eos,
                        pad,
                        options.repetition_guard,
                    )?;
                let punct = &self.punct;
                let punct_trace =
                    std::env::var_os("CT_PUNCT_TRACE").is_some_and(|v| !v.is_empty() && v != "0");
                let mut texts = self.tokenizers.decode_batch(&decoded_rows, true)?;
                if !punct.is_empty() {
                    for local_lane in 0..lanes {
                        let global_row = wave[local_lane];
                        let lang = languages[features.audio_chunk_index[global_row].0];
                        let ja_mode = punct.uses_ja_comma(lang, &texts[local_lane]);
                        if !punct.prompt_requests_punctuation(&prompts[local_lane])
                            || !crate::punct_recovery::is_chunk_collapsed_for_mode(
                                &texts[local_lane],
                                ja_mode,
                            )
                        {
                            continue;
                        }
                        let orig_text = texts[local_lane].clone();
                        let orig_reached_eos =
                            decoded_rows[local_lane].last().copied() == Some(eos);
                        let ctx = crate::punct_recovery::RecoveryContext {
                            orig_text: &orig_text,
                            orig_reached_eos,
                            ja_mode,
                        };
                        let (orig_excess, orig_cjk, orig_words, orig_punct) = if punct_trace {
                            let (c, w) = crate::punct_recovery::max_zero_punct_run(&orig_text);
                            let p = crate::punct_recovery::clause_punct_count(&orig_text)
                                + if ja_mode {
                                    orig_text.chars().filter(|&ch| ch == '、').count()
                                } else {
                                    0
                                };
                            (
                                crate::punct_recovery::collapse_excess(&orig_text, ja_mode),
                                c,
                                w,
                                p,
                            )
                        } else {
                            (0, 0, 0, 0)
                        };
                        let retry_started = Instant::now();
                        let mut best_text = orig_text.clone();
                        let mut best_tokens = decoded_rows[local_lane].clone();
                        let mut accepted_any = false;
                        let mut method = "none";
                        let mut rejected_cands: Vec<(f32, String, bool)> = Vec::new();
                        let mut punct_buf = Vec::new();
                        self.decoder
                            .as_mut()
                            .expect("decoder loaded: scope guards run at the entry points")
                            .set_sources(&self.context, &[local_lane], &latents)?;
                        for ratio in crate::punct_recovery::DEFAULT_RECOVERY_RATIOS {
                            let cand = self
                                .decoder
                                .as_mut()
                                .expect("decoder loaded: scope guards run at the entry points")
                                .decode_greedy_with_punct_mass(
                                    &mut self.context,
                                    &self.kernels,
                                    std::slice::from_ref(&prompts[local_lane]),
                                    max_new,
                                    eos,
                                    pad,
                                    options.repetition_guard,
                                    Some(punct.params_for_mode(ja_mode, ratio, &mut punct_buf)),
                                )?;
                            let cand_tokens = cand.into_iter().next().unwrap_or_default();
                            let cand_reached_eos = cand_tokens.last().copied() == Some(eos);
                            let cand_text = self.tokenizers.decode(&cand_tokens, true)?;
                            let decision = crate::punct_recovery::classify_recovery_with_context(
                                ctx,
                                &cand_text,
                                cand_reached_eos,
                            );
                            if punct_trace {
                                let cand_excess =
                                    crate::punct_recovery::collapse_excess(&cand_text, ja_mode);
                                let cand_punct =
                                    crate::punct_recovery::clause_punct_count(&cand_text)
                                        + if ja_mode {
                                            cand_text.chars().filter(|&c| c == '、').count()
                                        } else {
                                            0
                                        };
                                eprintln!(
                                    "[punct-trace] {{\"kind\":\"attempt\",\"row\":{global_row},\"ja\":{ja_mode},\"ratio\":{ratio:.2},\"decision\":\"{}\",\"orig_excess\":{orig_excess},\"cand_excess\":{cand_excess},\"orig_cjk\":{orig_cjk},\"orig_words\":{orig_words},\"punct_delta\":{},\"orig_eos\":{orig_reached_eos},\"cand_eos\":{cand_reached_eos},\"orig_tokens\":{},\"cand_tokens\":{}}}",
                                    decision.as_str(),
                                    cand_punct as isize - orig_punct as isize,
                                    decoded_rows[local_lane].len(),
                                    cand_tokens.len(),
                                );
                            }
                            if decision == crate::punct_recovery::RecoveryDecision::Accepted
                                && crate::punct_recovery::is_better_recovery_with_context(
                                    ctx, &best_text, &cand_text,
                                )
                            {
                                best_text = cand_text;
                                best_tokens = cand_tokens;
                                accepted_any = true;
                                method = "free";
                                if !crate::punct_recovery::is_chunk_collapsed_for_mode(
                                    &best_text, ja_mode,
                                ) {
                                    break;
                                }
                            } else if decision
                                == crate::punct_recovery::RecoveryDecision::RejectedLexicalMismatch
                            {
                                rejected_cands.push((ratio, cand_text, cand_reached_eos));
                            }
                        }
                        if !accepted_any && !rejected_cands.is_empty() {
                            let max_total_tokens = prompts[local_lane].len() + max_new;
                            for (ratio, cand_text, cand_reached_eos) in rejected_cands {
                                if let Some(proj) = crate::punct_recovery::project_punctuation(
                                    punct,
                                    &self.tokenizers,
                                    prompts[local_lane].len(),
                                    &decoded_rows[local_lane],
                                    &orig_text,
                                    &cand_text,
                                    cand_reached_eos,
                                    eos,
                                    max_total_tokens,
                                    lang,
                                    ja_mode,
                                ) {
                                    if punct_trace {
                                        let proj_excess = crate::punct_recovery::collapse_excess(
                                            &proj.text, ja_mode,
                                        );
                                        eprintln!(
                                            "[punct-trace] {{\"kind\":\"projection\",\"row\":{global_row},\"ja\":{ja_mode},\"ratio\":{ratio:.2},\"proposed\":{},\"projected\":{},\"skipped\":{},\"orig_excess\":{orig_excess},\"proj_excess\":{proj_excess},\"ctc_equal\":{}}}",
                                            proj.proposed,
                                            proj.projected,
                                            proj.skipped,
                                            proj.ctc_labels_equal,
                                        );
                                    }
                                    if crate::punct_recovery::is_better_recovery_with_context(
                                        ctx, &best_text, &proj.text,
                                    ) {
                                        best_text = proj.text;
                                        best_tokens = proj.tokens;
                                        accepted_any = true;
                                        method = "projection";
                                        if !crate::punct_recovery::is_chunk_collapsed_for_mode(
                                            &best_text, ja_mode,
                                        ) {
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        if punct_trace {
                            let final_excess =
                                crate::punct_recovery::collapse_excess(&best_text, ja_mode);
                            eprintln!(
                                "[punct-trace] {{\"kind\":\"chunk\",\"row\":{global_row},\"ja\":{ja_mode},\"accepted\":{accepted_any},\"method\":\"{method}\",\"orig_excess\":{orig_excess},\"final_excess\":{final_excess},\"retry_ms\":{:.1}}}",
                                retry_started.elapsed().as_secs_f64() * 1000.0,
                            );
                        }
                        decoded_rows[local_lane] = best_tokens;
                        texts[local_lane] = best_text;
                    }
                }
                decode_ms += decoded.elapsed().as_secs_f64() * 1000.0;
                if defer {
                    let heads_started = Instant::now();
                    // Only the decoder and alignment scratch changed since the
                    // encode. Finish this wave before reusing encoder buffers.
                    let logits = self.finish_wave_heads(
                        &features,
                        wave,
                        &texts,
                        languages,
                        capture,
                        with_boundary,
                    )?;
                    for ((&row, text), logits) in wave.iter().zip(texts).zip(logits) {
                        alignment[row] = logits;
                        early_texts[row] = Some(text);
                    }
                    post_decode_heads_ms += heads_started.elapsed().as_secs_f64() * 1000.0;
                } else {
                    for (&row, text) in wave.iter().zip(texts) {
                        early_texts[row] = Some(text);
                    }
                }
                for (&row_idx, tokens) in wave.iter().zip(decoded_rows) {
                    token_ids[row_idx] = tokens;
                }
                pos = end;
            }
        }
        let chunk_texts: Vec<String> = early_texts
            .into_iter()
            .zip(&token_ids)
            .map(|(text, ids)| match text {
                Some(text) => Ok(text),
                None => self.tokenizers.decode(ids, true),
            })
            .collect::<Result<Vec<_>>>()?;
        let mut aligned = None;
        let align_ms = if timestamps != TimestampMode::None {
            let align_started = Instant::now();
            let rows_logits: Vec<AlignmentLogits> = alignment
                .into_iter()
                .enumerate()
                .map(|(index, logits)| {
                    logits.ok_or_else(|| {
                        CohereAsrError::options(anyhow::anyhow!(
                            "no alignment logits for feature row {index}"
                        ))
                    })
                })
                .collect::<Result<_>>()?;
            let frames: Vec<RowFrames> = rows_logits
                .iter()
                .enumerate()
                .map(|(index, logits)| RowFrames {
                    mel_frames: features.attention_mask_sum(index),
                    encoder_frames: logits.frames,
                })
                .collect();
            let aligner = Aligner::new(&self.tokenizers, &self.processor);
            let row_languages: Vec<Option<Language>> = features
                .audio_chunk_index
                .iter()
                .map(|(audio, _)| languages[*audio])
                .collect();
            let per_audio = aligner.align_rows(
                &chunk_texts,
                &row_languages,
                &rows_logits,
                &frames,
                Some(&features.audio_chunk_index),
                with_boundary,
            )?;
            aligned = Some(per_audio);
            // Legacy heads ran inside encode_ms; deferred heads run here.
            // Compare wall time, not encode_ms alone, across these schedules.
            post_decode_heads_ms + align_started.elapsed().as_secs_f64() * 1000.0
        } else {
            0.0
        };
        let texts = self.tokenizers.reassemble_decoded_chunks(
            &chunk_texts,
            &token_ids,
            &features.audio_chunk_index,
        )?;
        if std::env::var_os("CT_PUNCT_TRACE").is_some_and(|v| !v.is_empty() && v != "0") {
            for (audio_idx, full_text) in texts.iter().enumerate() {
                let ja = self.punct.uses_ja_comma(languages[audio_idx], full_text);
                let chunk_excess: usize = features
                    .audio_chunk_index
                    .iter()
                    .enumerate()
                    .filter(|(_, (a, _))| *a == audio_idx)
                    .map(|(row, _)| crate::punct_recovery::collapse_excess(&chunk_texts[row], ja))
                    .sum();
                let full_excess = crate::punct_recovery::collapse_excess(full_text, ja);
                eprintln!(
                    "[punct-trace] {{\"kind\":\"audio\",\"audio\":{audio_idx},\"ja\":{ja},\"chunk_excess_sum\":{chunk_excess},\"full_excess\":{full_excess},\"cross_chunk_excess\":{}}}",
                    full_excess.saturating_sub(chunk_excess),
                );
            }
        }
        let total_ms = started.elapsed().as_secs_f64() * 1000.0;
        let audio_s: f64 = audios
            .iter()
            .map(|audio| audio.len() as f64 / 16_000.0)
            .sum();
        let timings = GpuTimings {
            preprocess_ms,
            encode_ms,
            decode_ms,
            align_ms,
            total_ms,
            audio_s,
            rtfx: if total_ms > 0.0 {
                audio_s / (total_ms / 1000.0)
            } else {
                0.0
            },
        };

        let chunk_ranges = chunk_ranges(&features.audio_chunk_index, rows);
        let mut out = Vec::with_capacity(audios.len());
        for audio in 0..audios.len() {
            let range = chunk_ranges[audio].clone();
            let aligned = aligned.as_mut().map(|all| all[audio].clone());
            out.push(GpuTranscription {
                text: texts[audio].clone(),
                chunk_texts: range.clone().map(|row| chunk_texts[row].clone()).collect(),
                token_ids: range.clone().map(|row| token_ids[row].clone()).collect(),
                aligned,
                timings,
            });
        }
        Ok(out)
    }

    fn wave_mel_frames(features: &MelFeatures, rows: &[usize]) -> usize {
        rows.iter()
            .map(|&row| features.attention_mask_sum(row))
            .max()
            .unwrap_or(features.n_frames)
            .clamp(1, features.n_frames)
    }

    fn packed_wave_capacity(&self, features: &MelFeatures, rows: &[usize]) -> usize {
        self.encoder
            .chunks_for_budget(Self::wave_mel_frames(features, rows), ENCODER_PACKED_BUDGET)
    }

    /// Resolve each chunk's actual CTC alphabet without widening it with
    /// unrelated chunks' languages or labels. Keep a raw fallback for empty,
    /// unsupported, or oversized alphabets. Both paths use the same captured
    /// features and boundary head; neither reruns any encoder block.
    fn finish_wave_heads(
        &mut self,
        features: &MelFeatures,
        rows: &[usize],
        texts: &[String],
        languages: &[Option<Language>],
        capture: EncoderCapture,
        with_boundary: bool,
    ) -> Result<Vec<Option<AlignmentLogits>>> {
        let mel_frames = Self::wave_mel_frames(features, rows);
        let hidden = self.encoder.config().hidden_size;
        let feature_row_len = self.encoder.feature_rows() * features.feature_size;
        let spans = self.encoder.spans().to_vec();
        ensure_stage!(
            CohereAsrError::options,
            spans.len() == rows.len() && texts.len() == rows.len(),
            "the deferred timestamp capture does not cover this decode wave"
        );
        let mut out = Vec::with_capacity(rows.len());
        for (index, (&row, span)) in rows.iter().zip(spans).enumerate() {
            let hidden_offset = span.base * hidden;
            let features_offset = index * feature_row_len;
            let language = languages[features.audio_chunk_index[row].0];
            let active = Aligner::new(&self.tokenizers, &self.processor)
                .active_classes(&texts[index], language)
                .unwrap_or_default();
            let heads = self.heads.as_mut().expect("alignment heads loaded");
            if heads.can_compact_transcription(&self.context, span.frames, &active) {
                let compact_span = CompactSpan {
                    enc_frames: span.frames,
                    mel_frames,
                    valid_mel: features.attention_mask_sum(row),
                    hidden_offset,
                    features_offset,
                };
                let ts = self.encoder.timestamp_hidden().ok_or_else(|| {
                    CohereAsrError::options(anyhow::anyhow!("missing timestamp block"))
                })?;
                let mut gathered = heads.forward_compact_batch(
                    &mut self.context,
                    &self.kernels,
                    ts,
                    self.encoder.boundary_hidden(),
                    self.encoder.features(),
                    with_boundary,
                    &active,
                    &[compact_span],
                )?;
                out.push(gathered.pop());
            } else {
                out.push(self.head_logits(
                    features,
                    row,
                    span.frames,
                    mel_frames,
                    capture,
                    with_boundary,
                    hidden_offset,
                    features_offset,
                )?);
            }
        }
        Ok(out)
    }

    /// Encode the feature rows `rows` as one packed batch, prime each chunk's
    /// cross-attention K/V into decode lane `first_lane + i`, and (when
    /// requested) compute every chunk's alignment logits from that same pass.
    ///
    /// A packed batch runs the encoder's dense projections over all chunks at
    /// once, which is what lets a 30 s chunk's `M = ~375` GEMM — barely a third
    /// of the `128x64` tile's throughput — become an `M = 2250..3000` batch at
    /// the tile's full speed. The three per-chunk sequence ops still stay inside
    /// each chunk's own rows, so the transcripts cannot change.
    #[allow(clippy::too_many_arguments)]
    fn encode_wave(
        &mut self,
        features: &MelFeatures,
        rows: &[usize],
        first_lane: usize,
        max_layer: Option<usize>,
        capture: EncoderCapture,
        with_boundary: bool,
        prime: bool,
        alignment: WaveAlignment<'_>,
    ) -> Result<Vec<Option<AlignmentLogits>>> {
        let trace = std::env::var_os("CT_ENC_TRACE").is_some();
        let mut encoded_wave = Instant::now();
        #[allow(unused_assignments)]
        let mut heads_started = Instant::now();
        ensure_stage!(
            CohereAsrError::options,
            !rows.is_empty(),
            "an encode wave needs at least one chunk"
        );
        for row in rows {
            ensure_stage!(
                CohereAsrError::options,
                features.attention_mask_sum(*row) > 0,
                "feature row {row} has no valid mel frame"
            );
        }
        let mut logits = Vec::with_capacity(rows.len());
        if rows.len() > 1 && self.encoder.supports_packed_batch() {
            // Trim each packed sub-batch to its own longest valid clip rather
            // than the global batch max so short clips never pay 30 s padding.
            let packed = self.packed_wave_capacity(features, rows);
            for group in rows.chunks(packed.max(1)) {
                let local_mel = Self::wave_mel_frames(features, group);
                let mel_slice_len = local_mel * features.feature_size;
                let chunks: Vec<EncoderChunk<'_>> = group
                    .iter()
                    .map(|row| EncoderChunk {
                        features: &features.row(*row)[..mel_slice_len],
                        valid_mel: features.attention_mask_sum(*row),
                    })
                    .collect();
                self.encoder.forward_batch(
                    &mut self.context,
                    &self.kernels,
                    &chunks,
                    local_mel,
                    max_layer,
                    capture,
                )?;
                if trace {
                    eprintln!(
                        "  enc wave {} chunks: {:.1} ms",
                        group.len(),
                        encoded_wave.elapsed().as_secs_f64() * 1000.0
                    );
                    encoded_wave = Instant::now();
                }
                let hidden = self.encoder.config().hidden_size;
                let feature_rows = self.encoder.feature_rows();
                let spans = self.encoder.spans().to_vec();
                let offset = logits.len();
                heads_started = Instant::now();
                if let WaveAlignment::Compact(active) = alignment {
                    // One submission for the whole group: the CTC logits scratch
                    // is reused per chunk inside a single encoder, and only the
                    // gathered columns come back.
                    let compact: Vec<CompactSpan> = spans
                        .iter()
                        .enumerate()
                        .map(|(index, span)| CompactSpan {
                            enc_frames: span.frames,
                            mel_frames: local_mel,
                            valid_mel: features.attention_mask_sum(group[index]),
                            hidden_offset: span.base * hidden,
                            features_offset: index * feature_rows * features.feature_size,
                        })
                        .collect();
                    let timestamp_hidden = self.encoder.timestamp_hidden().ok_or_else(|| {
                        CohereAsrError::options(anyhow::anyhow!("missing timestamp block"))
                    })?;
                    let gathered = self
                        .heads
                        .as_mut()
                        .expect("alignment heads loaded: scope guards run at the entry points")
                        .forward_compact_batch(
                            &mut self.context,
                            &self.kernels,
                            timestamp_hidden,
                            self.encoder.boundary_hidden(),
                            self.encoder.features(),
                            with_boundary,
                            active,
                            &compact,
                        )?;
                    logits.extend(gathered.into_iter().map(Some));
                    if trace {
                        eprintln!(
                            "  compact wave {} chunks heads: {:.1} ms",
                            spans.len(),
                            heads_started.elapsed().as_secs_f64() * 1000.0
                        );
                    }
                    continue;
                }
                if prime {
                    let prime_spans: Vec<(usize, usize, usize)> = spans
                        .iter()
                        .enumerate()
                        .map(|(index, span)| (span.base, span.frames, first_lane + offset + index))
                        .collect();
                    self.decoder
                        .as_mut()
                        .expect("decoder loaded: scope guards run at the entry points")
                        .prime_cross_batch(
                            &mut self.context,
                            &self.kernels,
                            self.encoder.hidden(),
                            &prime_spans,
                        )?;
                }
                if matches!(alignment, WaveAlignment::AfterDecode) {
                    logits.extend((0..spans.len()).map(|_| None));
                    continue;
                }
                for (index, span) in spans.iter().enumerate() {
                    logits.push(self.head_logits(
                        features,
                        group[index],
                        span.frames,
                        local_mel,
                        capture,
                        with_boundary,
                        span.base * hidden,
                        index * feature_rows * features.feature_size,
                    )?);
                    if trace {
                        eprintln!(
                            "    chunk {index} heads: {:.1} ms",
                            heads_started.elapsed().as_secs_f64() * 1000.0
                        );
                        heads_started = Instant::now();
                    }
                }
            }
        } else {
            for (index, row) in rows.iter().enumerate() {
                let local_mel = features
                    .attention_mask_sum(*row)
                    .clamp(1, features.n_frames);
                self.encoder.forward(
                    &mut self.context,
                    &self.kernels,
                    &features.row(*row)[..local_mel * features.feature_size],
                    local_mel,
                    local_mel,
                    max_layer,
                    capture,
                )?;
                if prime {
                    self.decoder
                        .as_mut()
                        .expect("decoder loaded: scope guards run at the entry points")
                        .prime_cross(
                            &mut self.context,
                            &self.kernels,
                            first_lane + index,
                            self.encoder.hidden(),
                            self.encoder.frames(),
                            0,
                        )?;
                }
                if matches!(alignment, WaveAlignment::AfterDecode) {
                    logits.push(None);
                    continue;
                }
                logits.push(self.head_logits(
                    features,
                    *row,
                    self.encoder.frames(),
                    local_mel,
                    capture,
                    with_boundary,
                    0,
                    0,
                )?);
            }
        }
        Ok(logits)
    }

    /// The alignment logits of the chunk the encoder just ran (`row`), when the
    /// request asked for timestamps.
    #[allow(clippy::too_many_arguments)]
    fn head_logits(
        &mut self,
        features: &MelFeatures,
        row: usize,
        enc_frames: usize,
        mel_frames: usize,
        capture: EncoderCapture,
        with_boundary: bool,
        hidden_offset: usize,
        features_offset: usize,
    ) -> Result<Option<AlignmentLogits>> {
        if capture.timestamp_layer.is_none() {
            return Ok(None);
        }
        let valid = features.attention_mask_sum(row);
        let logits = self
            .heads
            .as_mut()
            .expect("alignment heads loaded: scope guards run at the entry points")
            .forward(
                &mut self.context,
                &self.kernels,
                self.encoder.timestamp_hidden().ok_or_else(|| {
                    CohereAsrError::options(anyhow::anyhow!("missing timestamp block"))
                })?,
                self.encoder.boundary_hidden(),
                enc_frames,
                self.encoder.features(),
                mel_frames,
                valid,
                with_boundary,
                hidden_offset,
                features_offset,
            )?;
        Ok(Some(logits))
    }

    /// Encode feature row `row` on its own, prime lane 0 and (when requested)
    /// compute its alignment logits in the same pass.
    fn encode_and_prime_row(
        &mut self,
        features: &MelFeatures,
        row: usize,
        capture: EncoderCapture,
    ) -> Result<Option<AlignmentLogits>> {
        let with_boundary = capture.boundary_layer.is_some();
        let mut logits = self.encode_wave(
            features,
            &[row],
            0,
            None,
            capture,
            with_boundary,
            true,
            WaveAlignment::Raw,
        )?;
        Ok(logits.pop().flatten())
    }

    /// Standalone forced alignment: decode nothing, stop the encoder right after
    /// the later alignment block and run only the heads.
    pub fn align_text(
        &mut self,
        samples: &[f32],
        text: &str,
        language: Option<Language>,
        timestamps: TimestampMode,
    ) -> Result<AlignedAudio> {
        ensure_stage!(
            CohereAsrError::options,
            timestamps != TimestampMode::None,
            "forced alignment needs a timestamp mode"
        );
        ensure_stage!(
            CohereAsrError::options,
            self.heads.is_some(),
            "engine was loaded with LoadScope::NoTimestamps; alignment needs LoadScope::Full or LoadScope::AlignOnly"
        );
        let started = Instant::now();
        let preprocess = Instant::now();
        let features = self.extractor.extract(samples)?;
        let preprocess_ms = preprocess.elapsed().as_secs_f64() * 1000.0;
        let (capture, max_layer, with_boundary) = self.capture_plan(timestamps, true);
        // The text is known before the audio is encoded, so the CTC head only has
        // to produce the classes it can emit: the heads gather them on the GPU
        // and the whole-vocabulary logits never cross PCIe.
        let text = text.trim().to_string();
        let active_classes =
            Aligner::new(&self.tokenizers, &self.processor).active_classes(&text, language)?;
        let active = if active_classes.is_empty() {
            None
        } else {
            Some(active_classes.as_slice())
        };
        let encode = Instant::now();
        let mut rows = Vec::with_capacity(features.rows());
        let mut row_frames = Vec::with_capacity(features.rows());
        // Encode every chunk that shares this feature row length as one packed
        // batch, priming no decode lane (forced alignment decodes nothing).
        let wave: Vec<usize> = (0..features.rows()).collect();
        for (index, logits) in self
            .encode_wave(
                &features,
                &wave,
                0,
                max_layer,
                capture,
                with_boundary,
                false,
                active.map_or(WaveAlignment::Raw, WaveAlignment::Compact),
            )?
            .into_iter()
            .enumerate()
        {
            let logits = logits.ok_or_else(|| {
                CohereAsrError::options(anyhow::anyhow!("missing alignment logits"))
            })?;
            row_frames.push(RowFrames {
                mel_frames: features.attention_mask_sum(index),
                encoder_frames: logits.frames,
            });
            rows.push(logits);
        }
        let encode_ms = encode.elapsed().as_secs_f64() * 1000.0;
        if std::env::var_os("CT_ENC_TRACE").is_some() {
            eprintln!("align: encode {encode_ms:.1} ms");
        }
        let align_started = Instant::now();
        // One text over the audio's own rows: `_align_text_across_chunks`.
        let texts = vec![text];
        let languages = vec![language];
        let aligner = Aligner::new(&self.tokenizers, &self.processor);
        let chunk_index = features.audio_chunk_index.clone();
        let mut per_audio = aligner.align_rows(
            &texts,
            &languages,
            &rows,
            &row_frames,
            Some(&chunk_index),
            with_boundary,
        )?;
        let align_ms = align_started.elapsed().as_secs_f64() * 1000.0;
        let total_ms = started.elapsed().as_secs_f64() * 1000.0;
        let audio_s = samples.len() as f64 / 16_000.0;
        self.last_timings = GpuTimings {
            preprocess_ms,
            encode_ms,
            align_ms,
            decode_ms: 0.0,
            total_ms,
            audio_s,
            rtfx: audio_s / (total_ms / 1000.0).max(f64::MIN_POSITIVE),
        };
        per_audio
            .pop()
            .ok_or_else(|| CohereAsrError::options(anyhow::anyhow!("no audio output")))
    }

    /// Timings of a standalone [`Self::align_text`] call, since the returned
    /// [`AlignedAudio`] carries no timing of its own.
    pub fn last_timings(&self) -> GpuTimings {
        self.last_timings
    }

    /// The final `[frames, hidden]` encoder output of one single-chunk audio.
    pub fn encoder_output(&mut self, samples: &[f32]) -> Result<(Vec<f32>, usize)> {
        ensure_stage!(
            CohereAsrError::options,
            self.decoder.is_some(),
            "engine was loaded with LoadScope::AlignOnly; encoder_output needs LoadScope::Full"
        );
        let features = self.extractor.extract(samples)?;
        ensure_stage!(
            CohereAsrError::options,
            features.rows() == 1,
            "encoder_output needs a single chunk"
        );
        self.encoder.forward(
            &mut self.context,
            &self.kernels,
            features.row(0),
            features.n_frames,
            features.attention_mask_sum(0),
            None,
            EncoderCapture::default(),
        )?;
        let frames = self.encoder.frames();
        let values = self.context.read_f32(
            self.encoder.hidden(),
            frames * self.config.encoder_config.hidden_size,
        )?;
        Ok((values, frames))
    }

    /// The two alignment heads' logits of one single-chunk audio.
    pub fn alignment_logits(&mut self, samples: &[f32]) -> Result<Vec<AlignmentLogits>> {
        ensure_stage!(
            CohereAsrError::options,
            self.decoder.is_some() && self.heads.is_some(),
            "alignment_logits needs a full load (LoadScope::Full)"
        );
        let features = self.extractor.extract(samples)?;
        let head = &self.config.alignment_head_config;
        let capture = EncoderCapture {
            timestamp_layer: Some(head.word_timestamp_layer),
            boundary_layer: Some(head.word_boundary_layer),
        };
        let mut out = Vec::with_capacity(features.rows());
        for row in 0..features.rows() {
            out.push(
                self.encode_and_prime_row(&features, row, capture)?
                    .ok_or_else(|| {
                        CohereAsrError::options(anyhow::anyhow!("no alignment logits"))
                    })?,
            );
        }
        Ok(out)
    }

    /// One row's alignment from the logits the engine already computed
    /// (`transcribe` keeps them only for its own call).
    pub fn align_precomputed(
        &self,
        texts: &[String],
        languages: &[Option<Language>],
        logits: &[AlignmentLogits],
        frames: &[RowFrames],
        with_boundary: bool,
    ) -> Result<Vec<AlignedAudio>> {
        Aligner::new(&self.tokenizers, &self.processor).align_rows(
            texts,
            languages,
            logits,
            frames,
            None,
            with_boundary,
        )
    }
}

fn chunk_ranges(
    index: &[(usize, Option<usize>)],
    rows: usize,
) -> Vec<std::ops::RangeInclusive<usize>> {
    let mut out: Vec<std::ops::RangeInclusive<usize>> = Vec::new();
    let mut current: Option<(usize, usize)> = None;
    for (row, (audio, _)) in index.iter().enumerate() {
        match &current {
            Some((start, last)) if *last == *audio => {
                out.pop();
                out.push(*start..=row);
                current = Some((*start, *audio));
            }
            _ => {
                current = Some((row, *audio));
                out.push(row..=row);
            }
        }
    }
    ensure_range_count(&out, index, rows);
    out
}

fn ensure_range_count(
    ranges: &[std::ops::RangeInclusive<usize>],
    index: &[(usize, Option<usize>)],
    rows: usize,
) {
    debug_assert!(ranges.len() <= rows.max(1));
    let _ = index;
}

/// Keeps `Arc` referenced for callers that share one engine between threads.
#[allow(dead_code)]
pub type SharedGpuEngine = Arc<GpuEngine>;

/// A row's alignment for diagnostics (`ct-verify`).
pub type GpuRowAlignment = RowAlignment;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu_engine::CpuEngine;
    use crate::gpu::DeviceSelector;
    use crate::tokenizer::TranscriptMode;

    fn audio(name: &str) -> Option<Vec<f32>> {
        let path = std::path::PathBuf::from("D:/Qwen3-ASR/fixtures").join(name);
        if !path.is_file() {
            eprintln!("skipping: no {}", path.display());
            return None;
        }
        Some(crate::audio::load_path(path.as_path(), crate::ChannelSelector::Average).unwrap())
    }

    #[test]
    fn matches_the_cpu_engine_on_one_chunk() {
        let dir = crate::config::tests::nano_dir();
        if !crate::config::is_checkpoint_dir(&dir) {
            eprintln!("skipping: no checkpoint at {}", dir.display());
            return;
        }
        let Some(samples) = audio("15s_en.wav") else {
            return;
        };
        let selector = DeviceSelector::from_env().unwrap_or_default();
        let mut gpu = match GpuEngine::load_on(&dir, &selector) {
            Ok(engine) => engine,
            Err(error) => {
                eprintln!("skipping: no GPU ({error})");
                return;
            }
        };
        let cpu = CpuEngine::load(&dir).unwrap();
        let options = DecodeOptions {
            language: Some(Language::En),
            mode: TranscriptMode::Verbatim,
            ..DecodeOptions::default()
        };
        let expected = cpu.transcribe(&samples, &options).unwrap();
        let got = gpu
            .transcribe(
                &[&samples],
                &[Some(Language::En)],
                &options,
                TimestampMode::None,
            )
            .unwrap();
        eprintln!("gpu text: {}", got[0].text);
        assert_eq!(got[0].text, expected.text);
        assert_eq!(got[0].token_ids, expected.token_ids);

        let (_, expected_aligned) = cpu
            .transcribe_with_timestamps(&samples, &options, TimestampMode::Both)
            .unwrap();
        let timed = gpu
            .transcribe(
                &[&samples],
                &[Some(Language::En)],
                &options,
                TimestampMode::Both,
            )
            .unwrap();
        let aligned = timed[0].aligned.as_ref().unwrap();
        assert_eq!(aligned.chunks.len(), expected_aligned.chunks.len());
        for (a, b) in aligned.chunks.iter().zip(&expected_aligned.chunks) {
            assert_eq!(a.word, b.word);
            assert!((a.start_s - b.start_s).abs() < 0.011, "{a:?} vs {b:?}");
            assert!((a.end_s - b.end_s).abs() < 0.011, "{a:?} vs {b:?}");
        }
        eprintln!(
            "timings: preprocess {:.1} ms, encode {:.1} ms, decode {:.1} ms, align {:.1} ms, total {:.1} ms, {:.1}x",
            timed[0].timings.preprocess_ms,
            timed[0].timings.encode_ms,
            timed[0].timings.decode_ms,
            timed[0].timings.align_ms,
            timed[0].timings.total_ms,
            timed[0].timings.rtfx
        );

        // Standalone forced alignment (early exit) must agree with the CPU.
        let text = expected.text.clone();
        let expected_align = cpu
            .align_text(&samples, &text, Some(Language::En), TimestampMode::Both)
            .unwrap();
        let got_align = gpu
            .align_text(&samples, &text, Some(Language::En), TimestampMode::Both)
            .unwrap();
        assert_eq!(got_align.chunks.len(), expected_align.chunks.len());
        for (a, b) in got_align.chunks.iter().zip(&expected_align.chunks) {
            assert_eq!(a.word, b.word);
            assert!((a.start_s - b.start_s).abs() < 0.011, "{a:?} vs {b:?}");
            assert!((a.end_s - b.end_s).abs() < 0.011, "{a:?} vs {b:?}");
        }
        eprintln!("align timings: {:.2?}", gpu.last_timings());
    }
}
