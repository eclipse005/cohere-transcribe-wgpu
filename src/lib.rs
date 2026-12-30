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
mod resample;

pub mod api;
pub mod audio;
pub mod config;
pub mod mel;
pub mod tokenizer;

// The engines are always compiled — the public [`api`] surface needs them in
// every build — but only the `internals` feature makes them public, so a
// dependent crate sees just the clean API.
#[cfg(feature = "internals")]
pub mod alignment;
#[cfg(not(feature = "internals"))]
mod alignment;
#[cfg(feature = "internals")]
pub mod cpu_decoder;
#[cfg(not(feature = "internals"))]
mod cpu_decoder;
#[cfg(feature = "internals")]
pub mod cpu_encoder;
#[cfg(not(feature = "internals"))]
mod cpu_encoder;
#[cfg(feature = "internals")]
pub mod cpu_engine;
#[cfg(not(feature = "internals"))]
mod cpu_engine;
#[cfg(feature = "internals")]
pub mod cpu_ops;
#[cfg(not(feature = "internals"))]
mod cpu_ops;
#[cfg(feature = "internals")]
pub mod flash_attn_wgsl;
#[cfg(not(feature = "internals"))]
mod flash_attn_wgsl;
#[cfg(feature = "internals")]
pub mod gemm_wgsl;
#[cfg(not(feature = "internals"))]
mod gemm_wgsl;
#[cfg(feature = "internals")]
pub mod gpu;
#[cfg(not(feature = "internals"))]
mod gpu;
#[cfg(feature = "internals")]
pub mod gpu_alignment;
#[cfg(not(feature = "internals"))]
mod gpu_alignment;
#[cfg(feature = "internals")]
pub mod gpu_decoder;
#[cfg(not(feature = "internals"))]
mod gpu_decoder;
#[cfg(feature = "internals")]
pub mod gpu_encoder;
#[cfg(not(feature = "internals"))]
mod gpu_encoder;
#[cfg(feature = "internals")]
pub mod gpu_engine;
#[cfg(not(feature = "internals"))]
mod gpu_engine;
#[cfg(feature = "internals")]
pub mod gpu_kernels;
#[cfg(not(feature = "internals"))]
mod gpu_kernels;
#[cfg(feature = "internals")]
pub mod punct_recovery;
#[cfg(not(feature = "internals"))]
mod punct_recovery;
#[cfg(feature = "internals")]
pub mod reference;
#[cfg(not(feature = "internals"))]
mod reference;
#[cfg(feature = "internals")]
pub mod weights;
#[cfg(not(feature = "internals"))]
mod weights;

#[cfg(feature = "cpu-quant")]
mod quant_checkpoint;
#[cfg(feature = "cpu-quant")]
mod quant_cpu;
#[cfg(feature = "cpu-quant")]
pub use quant_checkpoint::{
    PackSummary, pack_cpu_checkpoint, pack_cpu_checkpoint as pack_checkpoint,
};
#[cfg(feature = "cpu-quant")]
pub use quant_cpu::CpuQuantization as PackedQuantization;
#[cfg(feature = "cpu-quant")]
pub use quant_cpu::{CpuQuantKernel, CpuQuantOptions, CpuQuantization};

pub use api::{
    AlignmentLogits, AlignmentResult, AudioInput, Backend, LoadOptions, LoadScope, Processor,
    RepetitionGuard, TimestampMode, Timings, TranscribeOptions, Transcriber, Transcript,
    UnalignedWord, WordTimestamp,
};
pub use audio::{AudioData, ChannelSelector, TARGET_SAMPLE_RATE};
pub use config::{
    AlignmentHeadConfig, CohereAsrConfig, DecoderConfig, EncoderConfig, FeatureExtractorConfig,
    GenerationConfig, ProcessorConfig, RopeParameters,
};
pub use error::{CohereAsrError, Result};
pub use gpu::{DeviceInfo, DeviceSelector, GpuBackend, list_devices};
pub use mel::{FeatureExtractor, MelFeatures};
pub use tokenizer::{
    Language, Prompt, Tokenizers, TranscriptMode, is_chinese_or_japanese_char,
    is_chinese_or_japanese_script,
};

#[cfg(feature = "internals")]
pub use gpu::GpuContext;
#[cfg(feature = "internals")]
pub use weights::{RawTensor, WeightStore};
