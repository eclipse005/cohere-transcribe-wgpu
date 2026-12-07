//! Cohere Transcribe 2.0 (`cohere_asr_v2`) preprocessing and checkpoint loading.
//!
//! This is the foundation layer of the crate: checkpoint geometry, zero-copy
//! safetensors access, audio decoding/resampling, the exact log-Mel front end
//! (energy-based long-audio chunking included) and the two tokenizers. The
//! encoder/decoder forward pass is built on top of it.
//!
//! ```no_run
//! use cohere_transcribe_wgpu::{CohereAsrConfig, FeatureExtractor, ProcessorConfig, Tokenizers};
//!
//! # fn main() -> cohere_transcribe_wgpu::Result<()> {
//! let dir = std::path::Path::new("cohere-transcribe-2.0-nano");
//! let config = CohereAsrConfig::load(dir)?;
//! let processor = ProcessorConfig::load(dir)?;
//! let tokenizers = Tokenizers::load(dir)?;
//! let extractor = FeatureExtractor::new(&processor.feature_extractor)?;
//! let samples = cohere_transcribe_wgpu::audio::load_path(
//!     "clip.wav".as_ref(),
//!     cohere_transcribe_wgpu::audio::ChannelSelector::Average,
//! )?;
//! let features = extractor.extract(&samples)?;
//! println!("{} chunks -> {} frames", features.rows(), features.n_frames);
//! # Ok(())
//! # }
//! ```

// Helpers the later forward pass calls (but this task's surface does not yet)
// are still real code; don't report them as dead in a plain build. The
// `internals` build, which enables every tool path, still catches genuine dead
// code.
#![cfg_attr(not(feature = "internals"), allow(dead_code))]

mod error;

pub mod audio;
pub mod config;
pub mod mel;
pub mod tokenizer;

/// Safetensors loading. The engine needs it internally; it is public only for
/// this repository's tools, so a dependent crate sees just the front end.
#[cfg(feature = "internals")]
pub mod weights;
#[cfg(not(feature = "internals"))]
mod weights;

pub use audio::{AudioData, ChannelSelector, TARGET_SAMPLE_RATE};
pub use config::{
    AlignmentHeadConfig, CohereAsrConfig, DecoderConfig, EncoderConfig, FeatureExtractorConfig,
    GenerationConfig, ProcessorConfig, RopeParameters,
};
pub use error::{CohereAsrError, Result};
pub use mel::{FeatureExtractor, MelFeatures};
pub use tokenizer::{
    Language, Prompt, Tokenizers, TranscriptMode, is_chinese_or_japanese_char,
    is_chinese_or_japanese_script,
};

#[cfg(feature = "internals")]
pub use weights::{RawTensor, WeightStore};
