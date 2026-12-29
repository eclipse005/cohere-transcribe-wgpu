//! The CPU engine: one audio, one pass, transcripts and word times.
//!
//! This wires the pieces this crate loads and computes — log-Mel features,
//! the Conformer encoder, the Transformer decoder and the two alignment heads —
//! into the reference's `apply_transcription_request` / `generate` /
//! `align_word_timestamps` flow, chunking long audio the same way. It is the
//! internals-facing engine the CLI (and a later `api` wrapper) drives; nothing
//! here is `wgpu`-specific.

use std::sync::Arc;

use anyhow::anyhow;

use crate::alignment::{AlignedAudio, Aligner, AlignmentHeads, AlignmentLogits, RowFrames};
use crate::api::LoadScope;
use crate::config::{CohereAsrConfig, ProcessorConfig};
use crate::cpu_decoder::{
    BeamOptions, CohereDecoderCpu, DecoderCache, RepetitionGuard, beam_search, greedy_decode_batch,
    greedy_decode_punct_mass,
};
use crate::cpu_encoder::{ChunkInput, CohereEncoderCpu};
use crate::error::{CohereAsrError, Result, ensure_stage};
use crate::mel::{FeatureExtractor, MelFeatures};
use crate::reference::Diff;
use crate::tokenizer::TranscriptMode;
use crate::tokenizer::{Language, Tokenizers};
use crate::weights::WeightStore;

/// How many audio chunks one packed encoder pass covers.
///
/// Every dense projection of the pass reads its BF16 weights once across all of
/// these chunks, so a bigger wave is a bigger win; the cap keeps the packed
/// `[total_frames, channels]` activations (a few hundred MiB on the 2B
/// checkpoint) bounded on a 15-minute audio.
const ENCODER_CHUNKS_PER_WAVE: usize = 8;

/// Which heads to run for a timestamp request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimestampMode {
    /// No alignment logits at all (transcript only).
    None,
    /// The CTC head alone (80 ms resolution).
    Ctc,
    /// The CTC head refined by the word boundary head (10 ms resolution).
    Both,
}

/// How to decode.
#[derive(Clone, Copy, Debug)]
pub struct DecodeOptions {
    pub language: Option<Language>,
    pub mode: TranscriptMode,
    /// `1` for greedy, `>= 2` for beam search.
    pub beams: usize,
    pub length_penalty: f64,
    pub early_stopping: bool,
    /// `generation_config.max_length` (prompt included).
    pub max_length: usize,
    /// Loop-breaking repetition guard applied natively during decoding.
    pub repetition_guard: RepetitionGuard,
}

impl Default for DecodeOptions {
    fn default() -> Self {
        Self {
            language: None,
            mode: TranscriptMode::Verbatim,
            beams: 1,
            length_penalty: 1.0,
            early_stopping: false,
            max_length: 512,
            repetition_guard: RepetitionGuard::DEFAULT,
        }
    }
}

/// One audio's transcription: the joined text and its per-chunk texts.
#[derive(Clone, Debug, Default)]
pub struct Transcription {
    pub text: String,
    pub chunk_texts: Vec<String>,
    pub token_ids: Vec<Vec<u32>>,
}

/// The extracted features and each encoder block's output.
type LayerCaptures = (MelFeatures, Vec<(usize, Vec<f32>)>);

/// Everything one checkpoint needs at run time.
/// The stage timings of the last CPU request, in milliseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CpuTimings {
    pub preprocess_ms: f64,
    pub encode_ms: f64,
    pub decode_ms: f64,
    pub align_ms: f64,
}

/// A `Mutex` rather than a `Cell` so [`CpuEngine`] stays `Sync` for the
/// per-chunk decode fan-out.
type Timings = std::sync::Mutex<CpuTimings>;

pub struct CpuEngine {
    config: CohereAsrConfig,
    /// Stage timings of the last call, for `ct-bench`'s `pre/enc/dec/align`.
    timings: Timings,
    processor: ProcessorConfig,
    tokenizers: Arc<Tokenizers>,
    punct: crate::punct_recovery::PunctuationSet,
    extractor: FeatureExtractor,
    encoder: CohereEncoderCpu,
    decoder: Option<CohereDecoderCpu>,
    heads: Option<AlignmentHeads>,
    /// `[max(word_timestamp_layer, word_boundary_layer)]`: how many encoder
    /// blocks a timestamp-only pass has to run.
    alignment_layer: usize,
}

impl CpuEngine {
    /// Record the stages of one request.
    fn record(&self, timings: CpuTimings) {
        if let Ok(mut slot) = self.timings.lock() {
            *slot = timings;
        }
    }

    /// The stage timings of the last [`Self::transcribe`] /
    /// [`Self::transcribe_with_timestamps`] / [`Self::align_text`].
    pub fn last_timings(&self) -> CpuTimings {
        self.timings.lock().map(|slot| *slot).unwrap_or_default()
    }
}

impl CpuEngine {
    /// Load a checkpoint directory (`config.json`, `processor_config.json`,
    /// `model.safetensors`, the tokenizers).
    pub fn load(model_dir: &std::path::Path) -> Result<Self> {
        let config = CohereAsrConfig::load(model_dir)?;
        let processor = ProcessorConfig::load(model_dir)?;
        config.validate_processor(&processor)?;
        let tokenizers = Arc::new(Tokenizers::load(model_dir)?);
        let extractor = FeatureExtractor::new(&processor.feature_extractor)?;
        Self::load_with_parts(
            model_dir,
            config,
            processor,
            tokenizers,
            extractor,
            LoadScope::Full,
        )
    }

    /// Load with the config/tokenizer/extractor parts already parsed by the
    /// caller (the `Transcriber`'s `Processor`), so a checkpoint's JSON
    /// files are parsed once per process.
    pub fn load_with_parts(
        model_dir: &std::path::Path,
        config: CohereAsrConfig,
        processor: ProcessorConfig,
        tokenizers: Arc<Tokenizers>,
        extractor: FeatureExtractor,
        scope: LoadScope,
    ) -> Result<Self> {
        let store = WeightStore::load_for_model(model_dir, Some(&config))?;
        Self::from_store(config, processor, tokenizers, extractor, scope, store)
    }

    #[cfg(feature = "cpu-quant")]
    pub fn load_quantized(
        model_dir: &std::path::Path,
        quantization: crate::CpuQuantization,
    ) -> Result<Self> {
        let config = CohereAsrConfig::load(model_dir)?;
        let processor = ProcessorConfig::load(model_dir)?;
        let tokenizers = Arc::new(Tokenizers::load(model_dir)?);
        let extractor = FeatureExtractor::new(&processor.feature_extractor)?;
        Self::load_quantized_with_parts(
            model_dir,
            config,
            processor,
            tokenizers,
            extractor,
            LoadScope::Full,
            quantization.into(),
        )
    }

    #[cfg(feature = "cpu-quant")]
    pub(crate) fn load_quantized_with_parts(
        model_dir: &std::path::Path,
        config: CohereAsrConfig,
        processor: ProcessorConfig,
        tokenizers: Arc<Tokenizers>,
        extractor: FeatureExtractor,
        scope: LoadScope,
        quantization: crate::CpuQuantOptions,
    ) -> Result<Self> {
        ensure_stage!(
            CohereAsrError::options,
            quantization.kernel.available(),
            "packed CPU kernel {} is not available on this machine",
            quantization.kernel.label()
        );
        let mut store = WeightStore::load_for_model(model_dir, Some(&config))?;
        if let Some(manifest) = &store.packed_manifest {
            manifest.check_profile(quantization.profile)?;
        }
        let plan = crate::quant_cpu::QuantPlan::for_config(quantization.profile, &config);
        store.cpu_quantization = Some((quantization, plan));
        Self::from_store(config, processor, tokenizers, extractor, scope, store)
    }

    fn from_store(
        config: CohereAsrConfig,
        processor: ProcessorConfig,
        tokenizers: Arc<Tokenizers>,
        extractor: FeatureExtractor,
        scope: LoadScope,
        store: WeightStore,
    ) -> Result<Self> {
        config.validate_processor(&processor)?;
        let alignment_layer = config
            .alignment_head_config
            .word_timestamp_layer
            .max(config.alignment_head_config.word_boundary_layer);
        let layer_count = if scope == LoadScope::AlignOnly {
            alignment_layer + 1
        } else {
            config.encoder_config.num_hidden_layers
        };
        let encoder =
            CohereEncoderCpu::load_with_layers(&store, &config.encoder_config, layer_count)?;
        let decoder = if scope == LoadScope::AlignOnly {
            None
        } else {
            Some(CohereDecoderCpu::load(&store, &config.decoder_config)?)
        };
        let heads = if scope == LoadScope::NoTimestamps {
            None
        } else {
            Some(AlignmentHeads::load(
                &store,
                &config.encoder_config,
                &config.alignment_head_config,
            )?)
        };
        let punct = crate::punct_recovery::PunctuationSet::from_tokenizer(&tokenizers.main);
        Ok(Self {
            config,
            processor,
            tokenizers,
            punct,
            extractor,
            encoder,
            decoder,
            heads,
            alignment_layer,
            timings: Timings::new(CpuTimings::default()),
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

    pub fn encoder(&self) -> &CohereEncoderCpu {
        &self.encoder
    }

    pub fn decoder(&self) -> Option<&CohereDecoderCpu> {
        self.decoder.as_ref()
    }

    pub fn heads(&self) -> Option<&AlignmentHeads> {
        self.heads.as_ref()
    }

    fn decoder_ref(&self) -> &CohereDecoderCpu {
        self.decoder
            .as_ref()
            .expect("decoder loaded: scope guards run at the entry points")
    }

    fn heads_ref(&self) -> &AlignmentHeads {
        self.heads
            .as_ref()
            .expect("alignment heads loaded: scope guards run at the entry points")
    }

    pub fn extractor(&self) -> &FeatureExtractor {
        &self.extractor
    }

    /// `processor.apply_transcription_request(audio): input_features,
    /// attention_mask, audio_chunk_index`.
    pub fn features(&self, samples: &[f32]) -> Result<MelFeatures> {
        self.extractor.extract(samples)
    }

    /// One decoder prompt per row of `features`.
    fn prompts(
        &self,
        features: &MelFeatures,
        language: Option<Language>,
        mode: TranscriptMode,
    ) -> Result<Vec<Vec<u32>>> {
        let prompt = self
            .tokenizers
            .render_prompt(&self.processor, mode, language)?;
        prompt.repeat_for_chunks(&features.audio_chunk_index)
    }

    /// One prompt per audio (not per chunk), for a sequence built by hand.
    pub fn prompt_tokens(
        &self,
        language: Option<Language>,
        mode: TranscriptMode,
    ) -> Result<Vec<u32>> {
        Ok(self
            .tokenizers
            .render_prompt(&self.processor, mode, language)?
            .token_ids)
    }

    /// Run the encoder on every chunk, keeping the two alignment blocks when
    /// `capture_alignment` is set, and stopping right after them when
    /// `early_exit` is set (standalone alignment skips the upper encoder blocks).
    ///
    /// Chunks are packed [`ENCODER_CHUNKS_PER_WAVE`] at a time so every dense
    /// projection of every block reads its BF16 weights once per wave instead of
    /// once per chunk; the wave size keeps the packed activations bounded on a
    /// long audio.
    fn encode(
        &self,
        features: &MelFeatures,
        capture_alignment: bool,
        early_exit: bool,
    ) -> Result<(
        Vec<crate::cpu_encoder::EncoderOutput>,
        Vec<Option<AlignmentLogits>>,
    )> {
        let encoder = &self.encoder;
        let head_config = &self.config.alignment_head_config;
        let capture = if capture_alignment {
            vec![
                head_config.word_timestamp_layer,
                head_config.word_boundary_layer,
            ]
        } else {
            Vec::new()
        };
        let max_layer = early_exit.then_some(self.alignment_layer);
        let mel_frames = features.n_frames;
        let mut outputs = Vec::with_capacity(features.rows());
        let mut aligned = Vec::with_capacity(features.rows());
        for wave in (0..features.rows()).step_by(ENCODER_CHUNKS_PER_WAVE) {
            let wave = wave..(wave + ENCODER_CHUNKS_PER_WAVE).min(features.rows());
            let inputs: Vec<ChunkInput<'_>> = wave
                .clone()
                .map(|row| ChunkInput {
                    features: features.row(row),
                    frames: mel_frames,
                    mask: Some(features.attention_mask_row(row)),
                })
                .collect();
            for (index, input) in inputs.iter().enumerate() {
                let valid = input.mask.map_or(input.frames, |mask| {
                    mask.iter().filter(|keep| **keep).count()
                });
                ensure_stage!(
                    CohereAsrError::options,
                    valid > 0,
                    "row {} has no valid mel frame",
                    wave.start + index
                );
            }
            let wave_outputs = encoder.forward_batch(&inputs, max_layer, &capture)?;
            for (index, output) in wave_outputs.into_iter().enumerate() {
                let row = wave.start + index;
                if capture_alignment {
                    let timestamp_hidden = output
                        .captured
                        .iter()
                        .find(|(layer, _)| *layer == head_config.word_timestamp_layer)
                        .map(|(_, hidden)| hidden)
                        .ok_or_else(|| {
                            CohereAsrError::options(anyhow!("missing timestamp block"))
                        })?;
                    let boundary_hidden = output
                        .captured
                        .iter()
                        .find(|(layer, _)| *layer == head_config.word_boundary_layer)
                        .map(|(_, hidden)| hidden)
                        .ok_or_else(|| {
                            CohereAsrError::options(anyhow!("missing boundary block"))
                        })?;
                    aligned.push(Some(self.heads_ref().forward(
                        timestamp_hidden,
                        boundary_hidden,
                        output.frames,
                        features.row(row),
                        mel_frames,
                        Some(features.attention_mask_row(row)),
                    )?));
                } else {
                    aligned.push(None);
                }
                outputs.push(output);
            }
        }
        Ok((outputs, aligned))
    }

    /// `generate(...)` for every chunk.
    fn decode_rows(
        &self,
        features: &MelFeatures,
        outputs: &[crate::cpu_encoder::EncoderOutput],
        options: &DecodeOptions,
    ) -> Result<Vec<Vec<u32>>> {
        let prompts = self.prompts(features, options.language, options.mode)?;
        let eos = self
            .config
            .decoder_config
            .eos_token_id
            .or(self.config.eos_token_id)
            .unwrap_or(3);
        let pad = self
            .config
            .decoder_config
            .pad_token_id
            .or(self.config.pad_token_id)
            .unwrap_or(2);
        ensure_stage!(
            CohereAsrError::options,
            !outputs.is_empty(),
            "no chunk to decode"
        );
        if options.beams > 1 {
            // Beam search: one chunk at a time, using batched lanes inside the
            // decoder for the beams.
            let decode_one = |index: usize| {
                let output = &outputs[index];
                let prompt = &prompts[index];
                let latent = output.frames;
                let bridge = self.decoder_ref().bridge(&output.hidden, latent)?;
                let max_new = options.max_length.saturating_sub(prompt.len()).max(1);
                let generated = beam_search(
                    self.decoder_ref(),
                    &bridge,
                    latent,
                    std::slice::from_ref(prompt),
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
                Ok(generated.into_iter().next().unwrap_or_default())
            };
            return (0..outputs.len()).map(decode_one).collect();
        }
        // Greedy: decode waves of chunks together so every decoder weight
        // matrix is read once per step across all active chunks instead of
        // `chunks` separate times.
        const CPU_DECODE_WAVE: usize = 16;
        let enc_hidden = self.config.encoder_config.hidden_size;
        let dec_hidden = self.decoder_ref().hidden_size();
        let mut results = vec![Vec::new(); outputs.len()];
        let mut row = 0usize;
        while row < outputs.len() {
            let prompt_len = prompts[row].len();
            let mut end = row + 1;
            while end < outputs.len()
                && end - row < CPU_DECODE_WAVE
                && prompts[end].len() == prompt_len
            {
                end += 1;
            }
            let wave_frames: Vec<usize> = outputs[row..end].iter().map(|o| o.frames).collect();
            let total_frames: usize = wave_frames.iter().sum();
            let packed_bridge = if end - row == 1 {
                self.decoder_ref()
                    .bridge(&outputs[row].hidden, wave_frames[0])?
            } else {
                let mut packed_hidden = Vec::with_capacity(total_frames * enc_hidden);
                for output in &outputs[row..end] {
                    packed_hidden.extend_from_slice(&output.hidden);
                }
                self.decoder_ref().bridge(&packed_hidden, total_frames)?
            };
            let mut bridges: Vec<&[f32]> = Vec::with_capacity(end - row);
            let mut base = 0usize;
            for &frames in &wave_frames {
                bridges.push(&packed_bridge[base * dec_hidden..(base + frames) * dec_hidden]);
                base += frames;
            }
            let max_new = options.max_length.saturating_sub(prompt_len).max(1);
            let wave_tokens = greedy_decode_batch(
                self.decoder_ref(),
                &bridges,
                &wave_frames,
                &prompts[row..end],
                max_new,
                eos,
                pad,
                options.repetition_guard,
            )?;
            let punct = &self.punct;
            for (offset, mut tokens) in wave_tokens.into_iter().enumerate() {
                let prompt = &prompts[row + offset];
                if !punct.is_empty() && punct.prompt_requests_punctuation(prompt) {
                    let orig_text = self.tokenizers.decode(&tokens, true)?;
                    let ja_mode = punct.uses_ja_comma(options.language, &orig_text);
                    if crate::punct_recovery::is_chunk_collapsed_for_mode(&orig_text, ja_mode) {
                        let orig_reached_eos = tokens.last().copied() == Some(eos);
                        let ctx = crate::punct_recovery::RecoveryContext {
                            orig_text: &orig_text,
                            orig_reached_eos,
                            ja_mode,
                        };
                        let orig_tokens_snapshot = tokens.clone();
                        let mut best_text = orig_text.clone();
                        let mut accepted_any = false;
                        let mut rejected_cands: Vec<(String, bool)> = Vec::new();
                        let mut punct_buf = Vec::new();
                        for ratio in crate::punct_recovery::DEFAULT_RECOVERY_RATIOS {
                            let cand_tokens = greedy_decode_punct_mass(
                                self.decoder_ref(),
                                bridges[offset],
                                wave_frames[offset],
                                prompt,
                                punct.params_for_mode(ja_mode, ratio, &mut punct_buf),
                                max_new,
                                eos,
                                pad,
                                options.repetition_guard,
                            )?;
                            let cand_reached_eos = cand_tokens.last().copied() == Some(eos);
                            let cand_text = self.tokenizers.decode(&cand_tokens, true)?;
                            let decision = crate::punct_recovery::classify_recovery_with_context(
                                ctx,
                                &cand_text,
                                cand_reached_eos,
                            );
                            if decision == crate::punct_recovery::RecoveryDecision::Accepted
                                && crate::punct_recovery::is_better_recovery_with_context(
                                    ctx, &best_text, &cand_text,
                                )
                            {
                                best_text = cand_text;
                                tokens = cand_tokens;
                                accepted_any = true;
                                if !crate::punct_recovery::is_chunk_collapsed_for_mode(
                                    &best_text, ja_mode,
                                ) {
                                    break;
                                }
                            } else if decision
                                == crate::punct_recovery::RecoveryDecision::RejectedLexicalMismatch
                            {
                                rejected_cands.push((cand_text, cand_reached_eos));
                            }
                        }
                        if !accepted_any && !rejected_cands.is_empty() {
                            let max_total_tokens = prompt.len() + max_new;
                            for (cand_text, cand_reached_eos) in rejected_cands {
                                if let Some(proj) = crate::punct_recovery::project_punctuation(
                                    punct,
                                    &self.tokenizers,
                                    prompt.len(),
                                    &orig_tokens_snapshot,
                                    &orig_text,
                                    &cand_text,
                                    cand_reached_eos,
                                    eos,
                                    max_total_tokens,
                                    options.language,
                                    ja_mode,
                                ) && crate::punct_recovery::is_better_recovery_with_context(
                                    ctx, &best_text, &proj.text,
                                ) {
                                    best_text = proj.text;
                                    tokens = proj.tokens;
                                    if !crate::punct_recovery::is_chunk_collapsed_for_mode(
                                        &best_text, ja_mode,
                                    ) {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                results[row + offset] = tokens;
            }
            row = end;
        }
        Ok(results)
    }

    /// Transcribe one audio (any length): `generate` + `processor.decode`.
    pub fn transcribe(&self, samples: &[f32], options: &DecodeOptions) -> Result<Transcription> {
        ensure_stage!(
            CohereAsrError::options,
            self.decoder.is_some(),
            "engine was loaded with LoadScope::AlignOnly; transcribe needs LoadScope::Full"
        );
        let started = std::time::Instant::now();
        let features = self.features(samples)?;
        let preprocess = started.elapsed().as_secs_f64() * 1000.0;
        let mark = std::time::Instant::now();
        let (outputs, _) = self.encode(&features, false, false)?;
        let encode = mark.elapsed().as_secs_f64() * 1000.0;
        let mark = std::time::Instant::now();
        let tokens = self.decode_rows(&features, &outputs, options)?;
        let decode = mark.elapsed().as_secs_f64() * 1000.0;
        self.record(CpuTimings {
            preprocess_ms: preprocess,
            encode_ms: encode,
            decode_ms: decode,
            align_ms: 0.0,
        });
        if std::env::var_os("CT_CPU_TRACE").is_some() {
            let tokens_total: usize = tokens.iter().map(Vec::len).sum();
            eprintln!(
                "cpu: {} rows x {} mel frames, {tokens_total} tokens; preprocess {preprocess:.0} ms, encode {encode:.0} ms, decode {:.0} ms",
                features.rows(),
                features.n_frames,
                decode
            );
        }
        let chunk_texts = self.tokenizers.decode_batch(&tokens, true)?;
        let text =
            self.tokenizers
                .decode_with_chunks(&tokens, true, &features.audio_chunk_index)?;
        Ok(Transcription {
            text: text.into_iter().next().unwrap_or_default(),
            chunk_texts,
            token_ids: tokens,
        })
    }

    /// Transcribe and time one audio: `generate(return_alignment_logits=True)`
    /// then `align_word_timestamps`. Runs a single full encoder pass that also
    /// taps the alignment blocks along the way.
    pub fn transcribe_with_timestamps(
        &self,
        samples: &[f32],
        options: &DecodeOptions,
        timestamp_mode: TimestampMode,
    ) -> Result<(Transcription, AlignedAudio)> {
        ensure_stage!(
            CohereAsrError::options,
            self.decoder.is_some(),
            "engine was loaded with LoadScope::AlignOnly; transcribe needs LoadScope::Full"
        );
        ensure_stage!(
            CohereAsrError::options,
            timestamp_mode == TimestampMode::None || self.heads.is_some(),
            "engine was loaded with LoadScope::NoTimestamps; timestamp requests need LoadScope::Full"
        );
        let started = std::time::Instant::now();
        let features = self.features(samples)?;
        let preprocess = started.elapsed().as_secs_f64() * 1000.0;
        let mark = std::time::Instant::now();
        let (outputs, alignment) = self.encode(&features, true, false)?;
        let encode = mark.elapsed().as_secs_f64() * 1000.0;
        let mark = std::time::Instant::now();
        let tokens = self.decode_rows(&features, &outputs, options)?;
        let decode = mark.elapsed().as_secs_f64() * 1000.0;
        let mark = std::time::Instant::now();
        let chunk_texts = self.tokenizers.decode_batch(&tokens, true)?;
        let text = self
            .tokenizers
            .decode_with_chunks(&tokens, true, &features.audio_chunk_index)?
            .into_iter()
            .next()
            .unwrap_or_default();
        let aligned = self.align_rows(
            &chunk_texts,
            options.language,
            &features,
            &alignment,
            timestamp_mode == TimestampMode::Both,
        )?;
        self.record(CpuTimings {
            preprocess_ms: preprocess,
            encode_ms: encode,
            decode_ms: decode,
            align_ms: mark.elapsed().as_secs_f64() * 1000.0,
        });
        Ok((
            Transcription {
                text,
                chunk_texts,
                token_ids: tokens,
            },
            aligned,
        ))
    }

    /// Standalone forced alignment of `text` (no decoder run at all).
    pub fn align_text(
        &self,
        samples: &[f32],
        text: &str,
        language: Option<Language>,
        timestamp_mode: TimestampMode,
    ) -> Result<AlignedAudio> {
        ensure_stage!(
            CohereAsrError::options,
            self.heads.is_some(),
            "engine was loaded with LoadScope::NoTimestamps; alignment needs LoadScope::Full or LoadScope::AlignOnly"
        );
        let started = std::time::Instant::now();
        let features = self.features(samples)?;
        let preprocess = started.elapsed().as_secs_f64() * 1000.0;
        let mark = std::time::Instant::now();
        let (_, alignment) = self.encode(&features, true, true)?;
        let encode = mark.elapsed().as_secs_f64() * 1000.0;
        let mark = std::time::Instant::now();
        let texts = vec![text.to_string()];
        let aligned = self.align_rows(
            &texts,
            language,
            &features,
            &alignment,
            timestamp_mode == TimestampMode::Both,
        )?;
        self.record(CpuTimings {
            preprocess_ms: preprocess,
            encode_ms: encode,
            decode_ms: 0.0,
            align_ms: mark.elapsed().as_secs_f64() * 1000.0,
        });
        Ok(aligned)
    }

    fn align_rows(
        &self,
        texts: &[String],
        language: Option<Language>,
        features: &MelFeatures,
        alignment: &[Option<AlignmentLogits>],
        with_boundary: bool,
    ) -> Result<AlignedAudio> {
        let rows: Vec<AlignmentLogits> = alignment
            .iter()
            .map(|logits| {
                logits.clone().ok_or_else(|| {
                    CohereAsrError::options(anyhow!("missing alignment logits for a row"))
                })
            })
            .collect::<Result<_>>()?;
        ensure_stage!(
            CohereAsrError::options,
            !rows.is_empty(),
            "no rows to align"
        );
        let frames: Vec<RowFrames> = rows
            .iter()
            .enumerate()
            .map(|(row, logits)| RowFrames {
                mel_frames: features.attention_mask_sum(row),
                encoder_frames: logits.frames,
            })
            .collect();
        let aligner = Aligner::new(&self.tokenizers, &self.processor);
        let languages = vec![language; texts.len()];
        let chunk_index = features.audio_chunk_index.clone();
        let mut aligned = aligner.align_rows(
            texts,
            &languages,
            &rows,
            &frames,
            Some(&chunk_index),
            with_boundary,
        )?;
        aligner_error(aligned.pop())
    }

    /// The raw head logits of every chunk (for `ct-verify layers`).
    pub fn alignment_logits(&self, features: &MelFeatures) -> Result<Vec<AlignmentLogits>> {
        ensure_stage!(
            CohereAsrError::options,
            self.heads.is_some(),
            "engine was loaded with LoadScope::NoTimestamps; alignment_logits needs LoadScope::Full or LoadScope::AlignOnly"
        );
        let (_, aligned) = self.encode(features, true, true)?;
        aligned
            .into_iter()
            .map(|logits| {
                logits.ok_or_else(|| CohereAsrError::options(anyhow!("missing alignment logits")))
            })
            .collect()
    }

    /// Run one chunk through the encoder and return every block's output (the
    /// reference's `output_hidden_states`).
    pub fn encoder_layers(&self, samples: &[f32]) -> Result<LayerCaptures> {
        ensure_stage!(
            CohereAsrError::options,
            self.decoder.is_some(),
            "engine was loaded with LoadScope::AlignOnly; layer capture needs LoadScope::Full"
        );
        let features = self.features(samples)?;
        ensure_stage!(
            CohereAsrError::options,
            features.rows() == 1,
            "layer capture needs a single chunk, got {}",
            features.rows()
        );
        let capture: Vec<usize> = (0..self.encoder.num_layers()).collect();
        let output = self.encoder.forward(
            features.row(0),
            features.n_frames,
            Some(features.attention_mask_row(0)),
            None,
            &capture,
        )?;
        Ok((features, output.captured))
    }

    /// The encoder's final (post-`out_norm`) hidden state of one chunk.
    pub fn encoder_layers_output(&self, samples: &[f32]) -> Result<Vec<f32>> {
        ensure_stage!(
            CohereAsrError::options,
            self.decoder.is_some(),
            "engine was loaded with LoadScope::AlignOnly; encoder output needs LoadScope::Full"
        );
        let features = self.features(samples)?;
        ensure_stage!(
            CohereAsrError::options,
            features.rows() == 1,
            "the output check needs a single chunk, got {}",
            features.rows()
        );
        let output = self.encoder.forward(
            features.row(0),
            features.n_frames,
            Some(features.attention_mask_row(0)),
            None,
            &[],
        )?;
        Ok(output.hidden)
    }

    /// The decoder's prefill logits for a prompt on one chunk.
    pub fn decoder_prefill(&self, samples: &[f32], prompt: &[u32]) -> Result<(Vec<f32>, Vec<f32>)> {
        ensure_stage!(
            CohereAsrError::options,
            self.decoder.is_some(),
            "engine was loaded with LoadScope::AlignOnly; decoder_prefill needs LoadScope::Full"
        );
        let features = self.features(samples)?;
        ensure_stage!(
            CohereAsrError::options,
            features.rows() == 1,
            "prefill needs a single chunk, got {}",
            features.rows()
        );
        let output = self.encoder.forward(
            features.row(0),
            features.n_frames,
            Some(features.attention_mask_row(0)),
            None,
            &[],
        )?;
        let bridge = self.decoder_ref().bridge(&output.hidden, output.frames)?;
        let mut cache: DecoderCache = self.decoder_ref().cache(1, prompt.len() + 1, output.frames);
        let hidden = self.decoder_ref().prefill_all(
            &mut cache,
            &bridge,
            output.frames,
            std::slice::from_ref(&prompt.to_vec()),
        )?;
        Ok((bridge, hidden))
    }
}

/// Take the single audio the engine produces.
fn aligner_error(aligned: Option<AlignedAudio>) -> Result<AlignedAudio> {
    aligned.ok_or_else(|| {
        CohereAsrError::options(anyhow!(
            "align_word_timestamps produced no audio (the chunk index is empty)"
        ))
    })
}

/// Compare one of the engine's tensors with a reference dump, printing the
/// difference and returning it.
pub fn compare(name: &str, expected: &[f32], actual: &[f32]) -> Diff {
    let diff = crate::reference::diff(expected, actual);
    println!("{name}: {diff}");
    diff
}
