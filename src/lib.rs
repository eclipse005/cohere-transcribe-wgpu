//! Cohere Transcribe 2.0 (`cohere_asr_v2`) preprocessing, forced alignment and
//! a reference CPU engine.
//!
//! The public surface is the preprocessing layer: checkpoint geometry,
//! zero-copy safetensors access, audio decoding/resampling, the exact log-Mel
//! front end (energy-based long-audio chunking included) and the two
//! tokenizers.
//!
//! With the `internals` feature the crate also exposes the CPU engine used to
//! pin the numerics down against HuggingFace `transformers` in `float32`:
//!
//! * [`cpu_ops`] — BF16-resident weight matrices and the `f32` kernels
//!   (`gemm` tiles for prefill, a `rayon` BF16 GEMV for single-token decode);
//! * [`cpu_encoder`] — the Conformer encoder (subsampler, Macaron blocks,
//!   convolutional module with the BatchNorm folded into the depthwise conv);
//! * [`cpu_decoder`] — the Transformer decoder, greedy decoding and
//!   HuggingFace-compatible beam search;
//! * [`alignment`] — the CTC and word boundary heads plus the reference's
//!   Viterbi and boundary dynamic programs;
//! * [`cpu_engine`] — all of the above wired into one audio-in / text-and-times
//!   flow, which `ct-verify` drives for numerical parity checks;
//! * [`gpu`] — `wgpu 30` adapter selection, the device/queue context, pipeline
//!   cache, bounded bulk weight upload and readback helpers;
//! * [`gpu_kernels`] — the WGSL kernel library (packed-BF16 GEMM/GEMV, norms,
//!   RoPE, streaming attention, subsampler, elementwise and alignment ops) and
//!   its dispatch wrappers, each checked against the CPU reference above.
//!
//! Weights stay BF16 in the checkpoint's `mmap` and are widened to `f32` inside
//! the kernels, so the 2B checkpoint's resident weight footprint is the file's
//! own ~4.0 GiB rather than a doubled `f32` copy.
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

#[cfg(feature = "internals")]
pub mod alignment;
#[cfg(feature = "internals")]
pub mod cpu_decoder;
#[cfg(feature = "internals")]
pub mod cpu_encoder;
#[cfg(feature = "internals")]
pub mod cpu_engine;
/// CPU reference implementation (f32 math over BF16-resident weights).
#[cfg(feature = "internals")]
pub mod cpu_ops;

/// `wgpu 30` device selection, adapter enumeration and the GPU core engine
/// infrastructure (`GpuContext`, bulk upload, uniform ring, readback). Public
/// only for this repository's tools, like [`weights`]; the kernel library below
/// needs it in every build.
#[cfg(feature = "internals")]
pub mod gpu;
#[cfg(not(feature = "internals"))]
#[allow(dead_code)]
mod gpu;
/// The WGSL compute kernel library and its Rust dispatch wrappers.
#[cfg(feature = "internals")]
pub mod gpu_kernels;
#[cfg(not(feature = "internals"))]
#[allow(dead_code)]
mod gpu_kernels;

/// Reference-tensor dumps for numerical parity checks (`ct-verify`).
#[cfg(feature = "internals")]
pub mod reference;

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

#[cfg(feature = "internals")]
pub use gpu::{DeviceInfo, DeviceSelector, GpuBackend, GpuContext, list_devices};
