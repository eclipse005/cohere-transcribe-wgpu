//! The clean public surface: audio in, transcripts (and word times) out.
//!
//! ```no_run
//! use cohere_transcribe_wgpu::{AudioInput, LoadOptions, TimestampMode, Transcriber, TranscribeOptions};
//!
//! # fn main() -> cohere_transcribe_wgpu::Result<()> {
//! let mut asr = Transcriber::load("cohere-transcribe-2.0-nano".as_ref(), LoadOptions::default())?;
//! let transcript = asr.transcribe(
//!     AudioInput::Path("clip.wav".as_ref()),
//!     &TranscribeOptions::default().with_timestamps(TimestampMode::Word),
//! )?;
//! for word in transcript.words.iter().flatten() {
//!     println!("{:.2}-{:.2} {}", word.start_s, word.end_s, word.word);
//! }
//! # Ok(())
//! # }
//! ```
//!
//! [`Backend::Auto`] opens the fastest GPU adapter and falls back to the CPU
//! engine when no adapter is available; [`Backend::Gpu`] and [`Backend::Cpu`]
//! pin one. Both engines expose the same [`Transcript`], [`AlignmentResult`]
//! and [`Timings`].

use std::path::Path;
use std::sync::Arc;

use crate::config::CohereAsrConfig;
use crate::mel::MelFeatures;
use crate::tokenizer::{Language, Prompt, Tokenizers, TranscriptMode};
use crate::{CohereAsrError, Result};

use crate::alignment::{AlignedAudio, AlignmentLogits as EngineLogits, RowFrames};
pub use crate::cpu_decoder::RepetitionGuard;
use crate::cpu_engine::{CpuEngine, DecodeOptions, TimestampMode as EngineTimestampMode};
use crate::gpu_engine::GpuEngine;

pub use crate::audio::ChannelSelector;
pub use crate::gpu::{DeviceInfo, DeviceSelector, GpuBackend, list_devices};

/// Where the model runs.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub enum Backend {
    /// The best real GPU, or the CPU when no adapter is available.
    #[default]
    Auto,
    /// A specific adapter (see [`DeviceSelector::parse`]).
    Gpu(DeviceSelector),
    /// The portable CPU engine.
    Cpu,
}

impl Backend {
    /// `"auto"`, `"cpu"` or the selector's own spelling.
    pub fn label(&self) -> String {
        match self {
            Backend::Auto => "auto".to_string(),
            Backend::Gpu(selector) => format!("gpu:{selector:?}"),
            Backend::Cpu => "cpu".to_string(),
        }
    }

    /// The default GPU selector.
    pub fn gpu() -> Self {
        Backend::Gpu(DeviceSelector::Auto)
    }
}

/// Which weights a load brings resident. Declaring the capability at load
/// time (rather than lazily at first use) keeps every later request's
/// latency unchanged: an out-of-scope request is an error, never a stall.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LoadScope {
    /// Everything: transcription and both timestamp modes.
    #[default]
    Full,
    /// Encoder + decoder only; the alignment heads are not uploaded, so
    /// timestamp requests fail instead of silently changing behaviour.
    NoTimestamps,
    /// Standalone forced alignment only: the subsampler and encoder layers
    /// up to the later alignment tap, plus the alignment heads. The upper
    /// encoder layers and the whole decoder are skipped.
    AlignOnly,
}

/// How a model is opened.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LoadOptions {
    pub backend: Backend,
    /// Which weights to bring resident; defaults to [`LoadScope::Full`].
    pub scope: LoadScope,
}

impl LoadOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_backend(mut self, backend: Backend) -> Self {
        self.backend = backend;
        self
    }

    /// Restrict the load to [`LoadScope`] (see its variants).
    pub fn with_scope(mut self, scope: LoadScope) -> Self {
        self.scope = scope;
        self
    }

    pub fn with_device(mut self, selector: DeviceSelector) -> Self {
        self.backend = Backend::Gpu(selector);
        self
    }

    /// Run on the best available GPU.
    pub fn gpu() -> Self {
        Self {
            backend: Backend::gpu(),
            scope: LoadScope::Full,
        }
    }

    /// Run on the CPU.
    pub fn cpu() -> Self {
        Self {
            backend: Backend::Cpu,
            scope: LoadScope::Full,
        }
    }
}

/// Which word times a request asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum TimestampMode {
    /// No alignment pass.
    #[default]
    None,
    /// The CTC head refined by the word boundary head (10 ms frames).
    Word,
    /// The CTC head alone (80 ms frames).
    Ctc,
}

impl TimestampMode {
    /// `"none"`, `"10ms"` or `"80ms"`.
    pub fn as_str(self) -> &'static str {
        match self {
            TimestampMode::None => "none",
            TimestampMode::Word => "10ms",
            TimestampMode::Ctc => "80ms",
        }
    }

    /// Parse `none`, `10ms`/`word` or `80ms`/`ctc`.
    pub fn parse(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "none" | "off" => Ok(TimestampMode::None),
            "10ms" | "word" | "words" | "both" => Ok(TimestampMode::Word),
            "80ms" | "ctc" => Ok(TimestampMode::Ctc),
            other => Err(CohereAsrError::InvalidOptions(format!(
                "unknown timestamp mode {other:?}; use none, 10ms or 80ms"
            ))),
        }
    }
}

/// What a call feeds the front end.
#[derive(Clone, Copy, Debug)]
pub enum AudioInput<'a> {
    /// Mono samples already at 16 kHz.
    Samples(&'a [f32]),
    /// Mono samples with their own rate, resampled to 16 kHz.
    SamplesWithRate {
        samples: &'a [f32],
        sample_rate: u32,
    },
    /// An audio file (wav/flac/mp3/ogg), decoded and resampled.
    Path(&'a Path),
    /// An encoded audio file in memory.
    Bytes(&'a [u8]),
    /// A URL, fetched with `reqwest` (the `url` feature).
    #[cfg(feature = "url")]
    Url(&'a str),
}

/// Per-call decoding and timestamp options.
#[derive(Clone, Debug)]
pub struct TranscribeOptions {
    /// `None` asks the model to detect the language (`<|unklang|>`).
    pub language: Option<Language>,
    /// `verbatim` or `clean`.
    pub mode: TranscriptMode,
    /// `1` is greedy; `>= 2` is HuggingFace-compatible beam search.
    pub num_beams: usize,
    /// `generation_config.max_length` (prompt included).
    pub max_length: Option<usize>,
    /// Beam search's length penalty.
    pub length_penalty: Option<f64>,
    /// Beam search's `early_stopping`.
    pub early_stopping: Option<bool>,
    pub timestamps: TimestampMode,
    /// Loop-breaking repetition guard applied natively during decoding.
    pub repetition_guard: RepetitionGuard,
    /// How multi-channel audio is reduced to mono.
    pub channel: ChannelSelector,
}

impl Default for TranscribeOptions {
    fn default() -> Self {
        Self {
            language: Some(Language::En),
            mode: TranscriptMode::Verbatim,
            num_beams: 1,
            max_length: None,
            length_penalty: None,
            early_stopping: None,
            timestamps: TimestampMode::None,
            repetition_guard: RepetitionGuard::DEFAULT,
            channel: ChannelSelector::Average,
        }
    }
}

impl TranscribeOptions {
    pub fn with_language(mut self, language: Option<Language>) -> Self {
        self.language = language;
        self
    }

    pub fn with_mode(mut self, mode: TranscriptMode) -> Self {
        self.mode = mode;
        self
    }

    pub fn with_beams(mut self, beams: usize) -> Self {
        self.num_beams = beams;
        self
    }

    pub fn with_timestamps(mut self, timestamps: TimestampMode) -> Self {
        self.timestamps = timestamps;
        self
    }

    pub fn with_max_length(mut self, max_length: usize) -> Self {
        self.max_length = Some(max_length);
        self
    }

    pub fn with_length_penalty(mut self, penalty: f64) -> Self {
        self.length_penalty = Some(penalty);
        self
    }

    pub fn with_early_stopping(mut self, early: bool) -> Self {
        self.early_stopping = Some(early);
        self
    }

    pub fn with_repetition_guard(mut self, guard: RepetitionGuard) -> Self {
        self.repetition_guard = guard;
        self
    }

    pub fn with_channel(mut self, channel: ChannelSelector) -> Self {
        self.channel = channel;
        self
    }
}

/// Stage timings of one request.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Timings {
    pub audio_s: f64,
    pub preprocess_ms: f64,
    pub encode_ms: f64,
    pub decode_ms: f64,
    pub align_ms: f64,
    pub total_ms: f64,
    /// `audio_s / (total_ms / 1000)`.
    pub rtfx: f64,
}

impl Timings {
    fn finish(mut self) -> Self {
        self.rtfx = if self.total_ms > 0.0 {
            self.audio_s / (self.total_ms / 1000.0)
        } else {
            0.0
        };
        self
    }
}

/// One timed word, in seconds.
#[derive(Clone, Debug, PartialEq)]
pub struct WordTimestamp {
    pub word: String,
    pub start_s: f64,
    pub end_s: f64,
}

/// A word the alignment could not place.
#[derive(Clone, Debug, PartialEq)]
pub struct UnalignedWord {
    pub text: String,
    pub index: usize,
}

/// One audio's transcript.
#[derive(Clone, Debug, Default)]
pub struct Transcript {
    pub text: String,
    /// One text per audio chunk; `[text]` for short audio.
    pub chunk_texts: Vec<String>,
    /// Timed words when [`TranscribeOptions::timestamps`] asked for them.
    pub words: Option<Vec<WordTimestamp>>,
    pub unaligned_words: Vec<UnalignedWord>,
    pub alignment_error: Option<String>,
    pub timings: Timings,
}

/// A standalone forced alignment.
#[derive(Clone, Debug, Default)]
pub struct AlignmentResult {
    pub words: Vec<WordTimestamp>,
    pub unaligned_words: Vec<UnalignedWord>,
    pub error: Option<String>,
    pub timings: Timings,
}

/// The alignment heads' logits of one chunk (the `Processor` three-step API).
#[derive(Clone, Debug, Default)]
pub struct AlignmentLogits {
    /// `[frames, vocab]` raw CTC logits.
    pub word_timestamp: Vec<f32>,
    /// `[mel_frames, 2]` raw boundary logits (empty in the 80 ms mode).
    pub word_boundary: Vec<f32>,
    pub frames: usize,
    pub mel_frames: usize,
}

// ---------------------------------------------------------------------------
// Processor
// ---------------------------------------------------------------------------

/// The standalone three-step API: prompt, features, decode, align.
pub struct Processor {
    config: CohereAsrConfig,
    processor: crate::config::ProcessorConfig,
    // Shared with the engine inside [`Transcriber`] so a load parses the
    // tokenizer JSON files once, not twice.
    tokenizers: Arc<Tokenizers>,
    extractor: crate::mel::FeatureExtractor,
}

impl Processor {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let config = CohereAsrConfig::load(model_dir)?;
        let processor = crate::config::ProcessorConfig::load(model_dir)?;
        config.validate_processor(&processor)?;
        let tokenizers = Arc::new(Tokenizers::load(model_dir)?);
        let extractor = crate::mel::FeatureExtractor::new(&processor.feature_extractor)?;
        Ok(Self {
            config,
            processor,
            tokenizers,
            extractor,
        })
    }

    pub fn config(&self) -> &CohereAsrConfig {
        &self.config
    }

    pub fn processor_config(&self) -> &crate::config::ProcessorConfig {
        &self.processor
    }

    pub fn tokenizers(&self) -> &Tokenizers {
        &self.tokenizers
    }

    /// `processor.apply_transcription_request(..., tokenize=False)`.
    pub fn render_prompt(
        &self,
        language: Option<Language>,
        mode: TranscriptMode,
    ) -> Result<Prompt> {
        self.tokenizers
            .render_prompt(&self.processor, mode, language)
    }

    /// Decode an [`AudioInput`] to 16 kHz mono samples.
    pub fn load_audio(&self, audio: AudioInput<'_>, channel: ChannelSelector) -> Result<Vec<f32>> {
        load_audio(audio, channel)
    }

    /// `processor.apply_transcription_request(audio)`: one row per chunk.
    pub fn extract_features(
        &self,
        audio: AudioInput<'_>,
        channel: ChannelSelector,
    ) -> Result<MelFeatures> {
        let samples = self.load_audio(audio, channel)?;
        self.extractor.extract(&samples)
    }

    /// As [`Self::extract_features`], for samples already at 16 kHz.
    pub fn extract_samples(&self, samples: &[f32]) -> Result<MelFeatures> {
        self.extractor.extract(samples)
    }

    /// `processor.decode(..., audio_chunk_index=...)`.
    pub fn decode_tokens(
        &self,
        rows: &[Vec<u32>],
        audio_chunk_index: &[(usize, Option<usize>)],
    ) -> Result<Vec<String>> {
        self.tokenizers
            .decode_with_chunks(rows, true, audio_chunk_index)
    }

    /// `processor.align_word_timestamps(...)` over logits the caller produced.
    pub fn align_word_timestamps(
        &self,
        texts: &[String],
        logits: &[AlignmentLogits],
        mel_frames: &[usize],
        languages: &[Option<Language>],
        audio_chunk_index: Option<&[(usize, Option<usize>)]>,
        with_boundary: bool,
    ) -> Result<Vec<AlignmentResult>> {
        ensure_len(texts.len(), languages.len(), "texts and languages")?;
        ensure_len(texts.len(), logits.len(), "texts and logits")?;
        ensure_len(texts.len(), mel_frames.len(), "texts and mel frames")?;
        let rows: Vec<EngineLogits> = logits.iter().map(to_engine_logits).collect();
        let frames: Vec<RowFrames> = rows
            .iter()
            .zip(mel_frames)
            .map(|(logits, mel)| RowFrames {
                mel_frames: *mel,
                encoder_frames: logits.frames,
            })
            .collect();
        let aligner = crate::alignment::Aligner::new(&self.tokenizers, &self.processor);
        let aligned = aligner.align_rows(
            texts,
            languages,
            &rows,
            &frames,
            audio_chunk_index,
            with_boundary,
        )?;
        Ok(aligned.into_iter().map(from_aligned).collect())
    }
}

// ---------------------------------------------------------------------------
// Transcriber
// ---------------------------------------------------------------------------

enum Stages {
    Cpu(Box<CpuEngine>),
    Gpu(Box<GpuEngine>),
}

/// A loaded model. Weights are resident for the lifetime of the value.
pub struct Transcriber {
    config: CohereAsrConfig,
    processor: Processor,
    stages: Stages,
    /// The backend that actually runs.
    backend: Backend,
    /// Which weights were loaded (see [`LoadScope`]); entry points check it
    /// so an out-of-scope request is an error, never a silent fallback.
    scope: LoadScope,
}

impl Transcriber {
    /// Load with [`LoadOptions::default`] (`Backend::Auto`).
    pub fn load_default(model_dir: &Path) -> Result<Self> {
        Self::load(model_dir, LoadOptions::default())
    }

    /// Recognize ordinary floating-point weights or a shared packed checkpoint
    /// by its validated descriptor. Backend selection never changes its format.
    pub fn load(model_dir: &Path, options: LoadOptions) -> Result<Self> {
        let processor = Processor::load(model_dir)?;
        let config = processor.config.clone();
        let scope = options.scope;
        // The engine reuses this `Processor`'s already-parsed parts instead
        // of re-reading config/tokenizer files a second time.
        let parts = || {
            (
                processor.config.clone(),
                processor.processor.clone(),
                Arc::clone(&processor.tokenizers),
                processor.extractor.clone(),
            )
        };
        let (backend, stages) = match options.backend {
            Backend::Cpu => {
                let (config, processor_config, tokenizers, extractor) = parts();
                (
                    Backend::Cpu,
                    Stages::Cpu(Box::new(CpuEngine::load_with_parts(
                        model_dir,
                        config,
                        processor_config,
                        tokenizers,
                        extractor,
                        scope,
                    )?)),
                )
            }
            Backend::Gpu(selector) => {
                let engine = open_gpu(model_dir, &selector, parts(), scope)?;
                (Backend::Gpu(selector), engine)
            }
            Backend::Auto => match open_gpu(model_dir, &DeviceSelector::Auto, parts(), scope) {
                Ok(engine) => (Backend::gpu(), engine),
                Err(_) => {
                    let (config, processor_config, tokenizers, extractor) = parts();
                    (
                        Backend::Cpu,
                        Stages::Cpu(Box::new(CpuEngine::load_with_parts(
                            model_dir,
                            config,
                            processor_config,
                            tokenizers,
                            extractor,
                            scope,
                        )?)),
                    )
                }
            },
        };
        Ok(Self {
            config,
            processor,
            stages,
            backend,
            scope,
        })
    }

    /// Run a prepacked checkpoint on the selected adapter. Packed dense
    /// tensors remain on the adapter in their original W4/W8 storage.
    /// Requires the shared packed format and never falls back to CPU.
    #[cfg(feature = "gpu-quant")]
    pub fn load_quantized_gpu(
        model_dir: &Path,
        selector: DeviceSelector,
        scope: LoadScope,
        profile: crate::PackedQuantization,
    ) -> Result<Self> {
        let processor = Processor::load(model_dir)?;
        let config = processor.config.clone();
        let store = crate::weights::WeightStore::load_for_model(model_dir, Some(&config))?;
        let manifest = store.packed_manifest.as_ref().ok_or_else(|| {
            CohereAsrError::InvalidOptions(
                "a GPU quantization override requires packed weights; run pack-model first".into(),
            )
        })?;
        manifest.check_profile(profile)?;
        let engine = GpuEngine::load_with_store(
            store,
            &selector,
            config.clone(),
            processor.processor.clone(),
            Arc::clone(&processor.tokenizers),
            processor.extractor.clone(),
            scope,
        )?;
        Ok(Self {
            config,
            processor,
            stages: Stages::Gpu(Box::new(engine)),
            backend: Backend::Gpu(selector),
            scope,
        })
    }

    /// Load floating-point weights or the same versioned bundle used by
    /// the GPU backend. The packed CPU engine preserves the load scopes,
    /// tokenizer and alignment heads used by `load`.
    #[cfg(feature = "cpu-quant")]
    pub fn load_quantized_cpu(
        model_dir: &Path,
        scope: LoadScope,
        quantization: impl Into<crate::CpuQuantOptions>,
    ) -> Result<Self> {
        let processor = Processor::load(model_dir)?;
        let config = processor.config.clone();
        let engine = CpuEngine::load_quantized_with_parts(
            model_dir,
            config.clone(),
            processor.processor.clone(),
            Arc::clone(&processor.tokenizers),
            processor.extractor.clone(),
            scope,
            quantization.into(),
        )?;
        Ok(Self {
            config,
            processor,
            stages: Stages::Cpu(Box::new(engine)),
            backend: Backend::Cpu,
            scope,
        })
    }

    /// `"gpu"` or `"cpu"`.
    pub fn backend_kind(&self) -> &'static str {
        match self.backend {
            Backend::Cpu => "cpu",
            _ => "gpu",
        }
    }

    pub fn backend(&self) -> &Backend {
        &self.backend
    }

    pub fn config(&self) -> &CohereAsrConfig {
        &self.config
    }

    pub fn processor(&self) -> &Processor {
        &self.processor
    }

    /// The opened adapter's one-line description, or `"cpu"`.
    pub fn device_info(&self) -> Option<&DeviceInfo> {
        if let Stages::Gpu(engine) = &self.stages {
            return Some(engine.device_info());
        }
        None
    }

    /// `NVIDIA P104-100 (vulkan, DiscreteGpu)` or `cpu`.
    pub fn device_description(&self) -> String {
        self.device_info()
            .map(|info| info.describe())
            .unwrap_or_else(|| "cpu".to_string())
    }

    /// Transcribe one audio.
    pub fn transcribe(
        &mut self,
        audio: AudioInput<'_>,
        options: &TranscribeOptions,
    ) -> Result<Transcript> {
        let mut out =
            self.transcribe_batch_with_options(&[audio], std::slice::from_ref(options))?;
        out.pop()
            .ok_or_else(|| CohereAsrError::InvalidOptions("no transcript produced".into()))
    }

    /// Transcribe several audios with one option set.
    pub fn transcribe_batch(
        &mut self,
        audios: &[AudioInput<'_>],
        options: &TranscribeOptions,
    ) -> Result<Vec<Transcript>> {
        let options: Vec<TranscribeOptions> = vec![options.clone(); audios.len()];
        self.transcribe_batch_with_options(audios, &options)
    }

    /// Transcribe several audios, each with its own options (e.g. a mixed
    /// `[en, zh]` batch).
    pub fn transcribe_batch_with_options(
        &mut self,
        audios: &[AudioInput<'_>],
        options: &[TranscribeOptions],
    ) -> Result<Vec<Transcript>> {
        ensure_len(audios.len(), options.len(), "audios and options")?;
        if audios.is_empty() {
            return Ok(Vec::new());
        }
        if self.scope == LoadScope::AlignOnly {
            return Err(CohereAsrError::InvalidOptions(
                "loaded with LoadScope::AlignOnly; transcription needs LoadScope::Full".into(),
            ));
        }
        if self.scope == LoadScope::NoTimestamps
            && options
                .iter()
                .any(|option| option.timestamps != TimestampMode::None)
        {
            return Err(CohereAsrError::InvalidOptions(
                "loaded with LoadScope::NoTimestamps; timestamp requests need LoadScope::Full"
                    .into(),
            ));
        }
        match &mut self.stages {
            Stages::Cpu(engine) => {
                let mut out = Vec::with_capacity(audios.len());
                for (audio, option) in audios.iter().zip(options) {
                    out.push(cpu_transcribe(engine, *audio, option)?);
                }
                Ok(out)
            }
            Stages::Gpu(engine) => {
                let samples = load_batch_audio(audios, options)?;
                let refs: Vec<&[f32]> = samples.iter().map(Vec::as_slice).collect();
                // A single batched decode needs one decode configuration; if
                // the callers differ, fall back to one request per audio.
                let shared = options.iter().all(|option| {
                    option.mode == options[0].mode
                        && option.num_beams == options[0].num_beams
                        && option.max_length == options[0].max_length
                        && option.length_penalty == options[0].length_penalty
                        && option.early_stopping == options[0].early_stopping
                        && option.timestamps == options[0].timestamps
                        && option.repetition_guard == options[0].repetition_guard
                });
                if shared {
                    let languages: Vec<Option<Language>> =
                        options.iter().map(|option| option.language).collect();
                    let decode = decode_options(&options[0], &self.config);
                    let timestamps = engine_timestamps(options[0].timestamps);
                    let results = engine.transcribe(&refs, &languages, &decode, timestamps)?;
                    Ok(results.into_iter().map(from_gpu).collect())
                } else {
                    let mut out = Vec::with_capacity(audios.len());
                    for (sample, option) in samples.iter().zip(options) {
                        let decode = decode_options(option, &self.config);
                        let timestamps = engine_timestamps(option.timestamps);
                        let results = engine.transcribe(
                            &[sample.as_slice()],
                            &[option.language],
                            &decode,
                            timestamps,
                        )?;
                        out.extend(results.into_iter().map(from_gpu));
                    }
                    Ok(out)
                }
            }
        }
    }

    /// Standalone forced alignment: no decoding, only the alignment blocks.
    pub fn align(
        &mut self,
        audio: AudioInput<'_>,
        text: &str,
        language: Option<Language>,
        timestamps: TimestampMode,
    ) -> Result<AlignmentResult> {
        if self.scope == LoadScope::NoTimestamps {
            return Err(CohereAsrError::InvalidOptions(
                "loaded with LoadScope::NoTimestamps; alignment needs LoadScope::Full or LoadScope::AlignOnly"
                    .into(),
            ));
        }
        let timestamps = if timestamps == TimestampMode::None {
            TimestampMode::Word
        } else {
            timestamps
        };
        match &mut self.stages {
            Stages::Cpu(engine) => {
                let samples = load_audio(audio, ChannelSelector::Average)?;
                let started = std::time::Instant::now();
                let aligned =
                    engine.align_text(&samples, text, language, engine_timestamps(timestamps))?;
                let mut result = align_result(&aligned);
                let timings = engine.last_timings();
                result.timings = Timings {
                    audio_s: samples.len() as f64 / 16_000.0,
                    preprocess_ms: timings.preprocess_ms,
                    encode_ms: timings.encode_ms,
                    align_ms: timings.align_ms,
                    total_ms: started.elapsed().as_secs_f64() * 1000.0,
                    ..Timings::default()
                }
                .finish();
                Ok(result)
            }
            Stages::Gpu(engine) => {
                let samples = load_audio(audio, ChannelSelector::Average)?;
                let aligned =
                    engine.align_text(&samples, text, language, engine_timestamps(timestamps))?;
                let mut result = align_result(&aligned);
                let timings = engine.last_timings();
                result.timings = Timings {
                    audio_s: timings.audio_s,
                    preprocess_ms: timings.preprocess_ms,
                    encode_ms: timings.encode_ms,
                    decode_ms: timings.decode_ms,
                    align_ms: timings.align_ms,
                    total_ms: timings.total_ms,
                    rtfx: timings.rtfx,
                };
                Ok(result)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn open_gpu(
    model_dir: &Path,
    selector: &DeviceSelector,
    parts: (
        CohereAsrConfig,
        crate::config::ProcessorConfig,
        Arc<Tokenizers>,
        crate::mel::FeatureExtractor,
    ),
    scope: LoadScope,
) -> Result<Stages> {
    let (config, processor_config, tokenizers, extractor) = parts;
    Ok(Stages::Gpu(Box::new(GpuEngine::load_on_with_parts(
        model_dir,
        selector,
        config,
        processor_config,
        tokenizers,
        extractor,
        scope,
    )?)))
}

fn ensure_len(a: usize, b: usize, what: &str) -> Result<()> {
    if a == b {
        Ok(())
    } else {
        Err(CohereAsrError::InvalidOptions(format!(
            "{what} disagree: {a} vs {b}"
        )))
    }
}

// Channel selection is per input, even when all items share a decode configuration.
fn load_batch_audio(
    audios: &[AudioInput<'_>],
    options: &[TranscribeOptions],
) -> Result<Vec<Vec<f32>>> {
    audios
        .iter()
        .zip(options)
        .map(|(&audio, option)| load_audio(audio, option.channel.clone()))
        .collect()
}

fn load_audio(audio: AudioInput<'_>, channel: ChannelSelector) -> Result<Vec<f32>> {
    match audio {
        AudioInput::Samples(samples) => Ok(samples.to_vec()),
        AudioInput::SamplesWithRate {
            samples,
            sample_rate,
        } => crate::audio::resample_to_16k(samples, sample_rate),
        AudioInput::Path(path) => crate::audio::load_path(path, channel),
        AudioInput::Bytes(bytes) => crate::audio::load_bytes(bytes, None, channel),
        #[cfg(feature = "url")]
        AudioInput::Url(url) => crate::audio::load_url(url, channel),
    }
}

fn engine_timestamps(mode: TimestampMode) -> EngineTimestampMode {
    match mode {
        TimestampMode::None => EngineTimestampMode::None,
        TimestampMode::Word => EngineTimestampMode::Both,
        TimestampMode::Ctc => EngineTimestampMode::Ctc,
    }
}

fn decode_options(options: &TranscribeOptions, _config: &CohereAsrConfig) -> DecodeOptions {
    DecodeOptions {
        language: options.language,
        mode: options.mode,
        beams: options.num_beams.max(1),
        length_penalty: options.length_penalty.unwrap_or(1.0),
        early_stopping: options.early_stopping.unwrap_or(false),
        max_length: options.max_length.unwrap_or(512).max(1),
        repetition_guard: options.repetition_guard,
    }
}

fn to_engine_logits(logits: &AlignmentLogits) -> EngineLogits {
    EngineLogits {
        word_timestamp: logits.word_timestamp.clone(),
        word_boundary: logits.word_boundary.clone(),
        frames: logits.frames,
        mel_frames: logits.mel_frames,
        // The public handle carries raw full-vocabulary logits only.
        active_classes: None,
    }
}

fn from_aligned(aligned: AlignedAudio) -> AlignmentResult {
    AlignmentResult {
        words: aligned
            .chunks
            .into_iter()
            .map(|word| WordTimestamp {
                word: word.word,
                start_s: word.start_s,
                end_s: word.end_s,
            })
            .collect(),
        unaligned_words: aligned
            .unaligned_words
            .into_iter()
            .map(|word| UnalignedWord {
                text: word.text,
                index: word.index,
            })
            .collect(),
        error: aligned.alignment_error,
        timings: Timings::default(),
    }
}

fn align_result(aligned: &AlignedAudio) -> AlignmentResult {
    from_aligned(aligned.clone())
}

fn cpu_transcribe(
    engine: &CpuEngine,
    audio: AudioInput<'_>,
    options: &TranscribeOptions,
) -> Result<Transcript> {
    let samples = load_audio(audio, options.channel.clone())?;
    let decode = decode_options(options, engine.config());
    let started = std::time::Instant::now();
    let audio_s = samples.len() as f64 / 16_000.0;
    let (transcription, aligned) = if options.timestamps == TimestampMode::None {
        (engine.transcribe(&samples, &decode)?, None)
    } else {
        let (transcription, aligned) = engine.transcribe_with_timestamps(
            &samples,
            &decode,
            engine_timestamps(options.timestamps),
        )?;
        (transcription, Some(aligned))
    };
    let total_ms = started.elapsed().as_secs_f64() * 1000.0;
    let stage = engine.last_timings();
    let timings = Timings {
        audio_s,
        preprocess_ms: stage.preprocess_ms,
        encode_ms: stage.encode_ms,
        decode_ms: stage.decode_ms,
        align_ms: stage.align_ms,
        total_ms,
        rtfx: 0.0,
    }
    .finish();
    Ok(Transcript {
        text: transcription.text,
        chunk_texts: transcription.chunk_texts,
        words: aligned.as_ref().map(|aligned| {
            aligned
                .chunks
                .iter()
                .map(|word| WordTimestamp {
                    word: word.word.clone(),
                    start_s: word.start_s,
                    end_s: word.end_s,
                })
                .collect()
        }),
        unaligned_words: aligned
            .as_ref()
            .map(|aligned| {
                aligned
                    .unaligned_words
                    .iter()
                    .map(|word| UnalignedWord {
                        text: word.text.clone(),
                        index: word.index,
                    })
                    .collect()
            })
            .unwrap_or_default(),
        alignment_error: aligned.and_then(|aligned| aligned.alignment_error),
        timings,
    })
}

fn from_gpu(got: crate::gpu_engine::GpuTranscription) -> Transcript {
    let aligned = got.aligned;
    let timings = got.timings;
    Transcript {
        text: got.text,
        chunk_texts: got.chunk_texts,
        words: aligned.as_ref().map(|aligned| {
            aligned
                .chunks
                .iter()
                .map(|word| WordTimestamp {
                    word: word.word.clone(),
                    start_s: word.start_s,
                    end_s: word.end_s,
                })
                .collect()
        }),
        unaligned_words: aligned
            .as_ref()
            .map(|aligned| {
                aligned
                    .unaligned_words
                    .iter()
                    .map(|word| UnalignedWord {
                        text: word.text.clone(),
                        index: word.index,
                    })
                    .collect()
            })
            .unwrap_or_default(),
        alignment_error: aligned.and_then(|aligned| aligned.alignment_error),
        timings: Timings {
            audio_s: timings.audio_s,
            preprocess_ms: timings.preprocess_ms,
            encode_ms: timings.encode_ms,
            decode_ms: timings.decode_ms,
            align_ms: timings.align_ms,
            total_ms: timings.total_ms,
            rtfx: timings.rtfx,
        },
    }
}

/// Keeps `Arc` referenced so a future API can share one engine.
#[allow(dead_code)]
type SharedTranscriber = std::sync::Arc<Transcriber>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_audio_uses_each_items_channel() {
        let mut wav = std::io::Cursor::new(Vec::new());
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::new(&mut wav, spec).unwrap();
        for sample in [8192_i16, -16384, 16384, -8192] {
            writer.write_sample(sample).unwrap();
        }
        writer.finalize().unwrap();

        let audio = AudioInput::Bytes(wav.get_ref());
        let channel = |n| TranscribeOptions::default().with_channel(ChannelSelector::Channel(n));
        let samples = load_batch_audio(&[audio, audio], &[channel(0), channel(1)]).unwrap();
        assert_eq!(samples[0], [0.25, 0.5]);
        assert_eq!(samples[1], [-0.5, -0.25]);
        assert!(load_batch_audio(&[audio, audio], &[channel(0), channel(2)]).is_err());
    }

    #[test]
    fn engine_timestamps_preserves_none_mode() {
        assert_eq!(
            engine_timestamps(TimestampMode::None),
            EngineTimestampMode::None
        );
        assert_eq!(
            engine_timestamps(TimestampMode::Ctc),
            EngineTimestampMode::Ctc
        );
        assert_eq!(
            engine_timestamps(TimestampMode::Word),
            EngineTimestampMode::Both
        );
    }
}
