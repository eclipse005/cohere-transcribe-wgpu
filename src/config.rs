//! Typed views of a Cohere Transcribe 2.0 checkpoint's JSON files.
//!
//! The three files are read independently — [`CohereAsrConfig`] from
//! `config.json`, [`ProcessorConfig`] from `processor_config.json` and
//! [`GenerationConfig`] from `generation_config.json` — so a caller can load
//! only what it needs. Every geometry value is `#[serde(default)]`ed with the
//! value `transformers.models.cohere_asr_v2.configuration_cohere_asr_v2`
//! declares; nothing here is specific to the 450M or the 2B checkpoint.

use std::path::Path;

use anyhow::Context;

use crate::error::CohereAsrError;
use crate::error::ensure_stage;
use serde::{Deserialize, Serialize};

use crate::error::Result;

/// Number of entries in a Slaney mel filter bank at 16 kHz.
pub const DEFAULT_NUM_MEL_BINS: usize = 128;

fn load_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("read {}", path.display()))
        .map_err(crate::error::CohereAsrError::config)?;
    serde_json::from_str(&text)
        .with_context(|| format!("parse {}", path.display()))
        .map_err(crate::error::CohereAsrError::config)
}

fn default_true() -> bool {
    true
}

// ---------------------------------------------------------------------------
// RoPE
// ---------------------------------------------------------------------------

/// The `rope_parameters` object shared by the encoder and decoder configs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RopeParameters {
    /// Only `"default"` (the original RoPE) is implemented by the reference.
    pub rope_type: String,
    pub rope_theta: f64,
}

impl Default for RopeParameters {
    fn default() -> Self {
        Self {
            rope_type: "default".to_string(),
            rope_theta: 10_000.0,
        }
    }
}

// ---------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------

fn default_encoder_model_type() -> String {
    "cohere_asr_v2_encoder".to_string()
}
fn default_encoder_hidden_size() -> usize {
    1280
}
fn default_encoder_layers() -> usize {
    48
}
fn default_encoder_heads() -> usize {
    8
}
fn default_encoder_ffn() -> usize {
    3840
}
fn default_silu() -> String {
    "silu".to_string()
}
fn default_conv_kernel_size() -> usize {
    9
}
fn default_subsampling_factor() -> usize {
    8
}
fn default_subsampling_channels() -> usize {
    256
}
fn default_subsampling_kernel() -> usize {
    3
}
fn default_subsampling_stride() -> usize {
    2
}
fn default_max_position_embeddings() -> usize {
    5000
}
fn default_initializer_range() -> f64 {
    0.02
}
fn default_rms_norm_eps() -> f64 {
    2.44140625e-10
}
fn default_feed_forward_residual_scale() -> f32 {
    0.5
}

/// `encoder_config` of `config.json` (`CohereAsrV2EncoderConfig`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EncoderConfig {
    #[serde(default = "default_encoder_model_type")]
    pub model_type: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    /// The reference class sets this to `num_attention_heads`; a checkpoint
    /// that writes it can use fewer key/value heads.
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    pub intermediate_size: usize,
    pub hidden_act: String,
    /// Activation of the 2-D subsampler. The checkpoint spells it
    /// `subsampling_act`; the reference class calls it `subsampler_hidden_act`.
    #[serde(alias = "subsampler_hidden_act", default = "default_silu")]
    pub subsampling_act: String,
    pub attention_bias: bool,
    pub convolution_bias: bool,
    pub conv_kernel_size: usize,
    pub subsampling_factor: usize,
    pub subsampling_conv_channels: usize,
    pub num_mel_bins: usize,
    pub subsampling_conv_kernel_size: usize,
    pub subsampling_conv_stride: usize,
    pub attention_dropout: f64,
    pub max_position_embeddings: usize,
    pub initializer_range: f64,
    /// `None` means `hidden_size / num_attention_heads`, as in the reference.
    pub head_dim: Option<usize>,
    pub mlp_bias: bool,
    pub rms_norm_eps: f64,
    pub rope_parameters: RopeParameters,
    // Checkpoint extras, kept so a round trip does not silently drop them.
    #[serde(default = "default_true")]
    pub attention_output_bias: bool,
    #[serde(default = "default_feed_forward_residual_scale")]
    pub feed_forward_residual_scale: f32,
    #[serde(default = "default_true")]
    pub qk_norm: bool,
}

impl Default for EncoderConfig {
    fn default() -> Self {
        Self {
            model_type: default_encoder_model_type(),
            hidden_size: default_encoder_hidden_size(),
            num_hidden_layers: default_encoder_layers(),
            num_attention_heads: default_encoder_heads(),
            num_key_value_heads: None,
            intermediate_size: default_encoder_ffn(),
            hidden_act: default_silu(),
            subsampling_act: default_silu(),
            attention_bias: false,
            convolution_bias: true,
            conv_kernel_size: default_conv_kernel_size(),
            subsampling_factor: default_subsampling_factor(),
            subsampling_conv_channels: default_subsampling_channels(),
            num_mel_bins: DEFAULT_NUM_MEL_BINS,
            subsampling_conv_kernel_size: default_subsampling_kernel(),
            subsampling_conv_stride: default_subsampling_stride(),
            attention_dropout: 0.0,
            max_position_embeddings: default_max_position_embeddings(),
            initializer_range: default_initializer_range(),
            head_dim: None,
            mlp_bias: true,
            rms_norm_eps: default_rms_norm_eps(),
            rope_parameters: RopeParameters::default(),
            attention_output_bias: true,
            feed_forward_residual_scale: default_feed_forward_residual_scale(),
            qk_norm: true,
        }
    }
}

impl EncoderConfig {
    /// `head_dim` when set, else `hidden_size / num_attention_heads`.
    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn rope_theta(&self) -> f64 {
        self.rope_parameters.rope_theta
    }

    /// Key/value heads of the encoder self-attention (`num_attention_heads`
    /// when the checkpoint does not say).
    pub fn num_kv_heads(&self) -> usize {
        self.num_key_value_heads
            .unwrap_or(self.num_attention_heads)
            .max(1)
    }

    /// Number of 2-D subsampling convolutions: one input conv and, per
    /// additional stride-halving stage, a depthwise and a pointwise conv.
    pub fn subsampler_conv_count(&self) -> usize {
        1 + 2 * self.subsampling_stages().saturating_sub(1)
    }

    /// `log2(subsampling_factor)`.
    pub fn subsampling_stages(&self) -> usize {
        self.subsampling_factor.trailing_zeros() as usize
    }

    /// Width of the flattened subsampler output that the linear layer consumes.
    pub fn subsampler_flat_width(&self) -> usize {
        let stride = self
            .subsampling_conv_stride
            .pow(self.subsampling_stages() as u32);
        self.subsampling_conv_channels * (self.num_mel_bins / stride)
    }
}

// ---------------------------------------------------------------------------
// Decoder
// ---------------------------------------------------------------------------

fn default_decoder_model_type() -> String {
    "cohere_asr_v2_decoder".to_string()
}
fn default_vocab_size() -> usize {
    16384
}
fn default_decoder_hidden_size() -> usize {
    1024
}
fn default_decoder_ffn() -> usize {
    3072
}
fn default_decoder_layers() -> usize {
    8
}
fn default_decoder_heads() -> usize {
    8
}
fn default_decoder_kv_heads() -> usize {
    4
}
fn default_decoder_max_positions() -> usize {
    4096
}
fn default_decoder_head_dim() -> Option<usize> {
    Some(128)
}
fn default_pad_token_id() -> Option<u32> {
    Some(2)
}
fn default_bos_token_id() -> Option<u32> {
    Some(4)
}
fn default_eos_token_id() -> Option<u32> {
    Some(3)
}

/// `decoder_config` of `config.json` (`CohereAsrV2DecoderConfig`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DecoderConfig {
    #[serde(default = "default_decoder_model_type")]
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    /// The reference defaults this to 128, not to `hidden_size / heads`.
    pub head_dim: Option<usize>,
    pub intermediate_size: usize,
    pub hidden_act: String,
    pub rms_norm_eps: f64,
    pub rope_parameters: RopeParameters,
    pub attention_bias: bool,
    pub attention_dropout: f64,
    pub mlp_bias: bool,
    pub max_position_embeddings: usize,
    pub initializer_range: f64,
    pub use_cache: bool,
    pub is_encoder_decoder: bool,
    pub pad_token_id: Option<u32>,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    /// Width of the encoder output the cross-attention/bridge consumes.
    /// Present in the checkpoint JSON; defaults to the encoder's width.
    #[serde(default)]
    pub encoder_hidden_size: Option<usize>,
}

impl Default for DecoderConfig {
    fn default() -> Self {
        Self {
            model_type: default_decoder_model_type(),
            vocab_size: default_vocab_size(),
            hidden_size: default_decoder_hidden_size(),
            num_hidden_layers: default_decoder_layers(),
            num_attention_heads: default_decoder_heads(),
            num_key_value_heads: default_decoder_kv_heads(),
            head_dim: default_decoder_head_dim(),
            intermediate_size: default_decoder_ffn(),
            hidden_act: default_silu(),
            rms_norm_eps: default_rms_norm_eps(),
            rope_parameters: RopeParameters::default(),
            attention_bias: false,
            attention_dropout: 0.0,
            mlp_bias: false,
            max_position_embeddings: default_decoder_max_positions(),
            initializer_range: default_initializer_range(),
            use_cache: true,
            is_encoder_decoder: true,
            pad_token_id: default_pad_token_id(),
            bos_token_id: default_bos_token_id(),
            eos_token_id: default_eos_token_id(),
            encoder_hidden_size: None,
        }
    }
}

impl DecoderConfig {
    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn rope_theta(&self) -> f64 {
        self.rope_parameters.rope_theta
    }

    /// `encoder_hidden_size` when present, else the encoder's width.
    pub fn encoder_hidden_size(&self, encoder: &EncoderConfig) -> usize {
        self.encoder_hidden_size.unwrap_or(encoder.hidden_size)
    }
}

// ---------------------------------------------------------------------------
// Alignment head
// ---------------------------------------------------------------------------

fn default_alignment_model_type() -> String {
    "cohere_asr_v2_alignment_head".to_string()
}
fn default_word_timestamp_layer() -> usize {
    8
}
fn default_alignment_vocab_size() -> usize {
    14965
}
fn default_word_boundary_layer() -> usize {
    24
}
fn default_alignment_hidden_size() -> usize {
    256
}
fn default_boundary_kernel_size() -> usize {
    5
}
fn default_boundary_dilations() -> Vec<usize> {
    vec![1, 2, 4, 8]
}
fn default_gelu() -> String {
    "gelu".to_string()
}

/// `alignment_head_config` of `config.json` (`CohereAsrV2AlignmentHeadConfig`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AlignmentHeadConfig {
    #[serde(default = "default_alignment_model_type")]
    pub model_type: String,
    /// Encoder block (counted from 0) the word timestamp (CTC) head reads,
    /// before the encoder's final norm.
    pub word_timestamp_layer: usize,
    /// Classes of the word timestamp head, including the blank.
    pub vocab_size: usize,
    /// Encoder block the word boundary head reads.
    pub word_boundary_layer: usize,
    /// Width of the word boundary head.
    pub hidden_size: usize,
    pub kernel_size: usize,
    pub word_boundary_dilations: Vec<usize>,
    pub hidden_act: String,
}

impl Default for AlignmentHeadConfig {
    fn default() -> Self {
        Self {
            model_type: default_alignment_model_type(),
            word_timestamp_layer: default_word_timestamp_layer(),
            vocab_size: default_alignment_vocab_size(),
            word_boundary_layer: default_word_boundary_layer(),
            hidden_size: default_alignment_hidden_size(),
            kernel_size: default_boundary_kernel_size(),
            word_boundary_dilations: default_boundary_dilations(),
            hidden_act: default_gelu(),
        }
    }
}

// ---------------------------------------------------------------------------
// Top-level model config
// ---------------------------------------------------------------------------

fn default_model_type() -> String {
    "cohere_asr_v2".to_string()
}
fn default_decoder_start_token_id() -> u32 {
    13764
}
fn default_tie_word_embeddings() -> bool {
    true
}

/// `config.json` (`CohereAsrV2Config`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CohereAsrConfig {
    #[serde(default)]
    pub architectures: Vec<String>,
    #[serde(default = "default_model_type")]
    pub model_type: String,
    /// Training dtype recorded by the exporter (`"bfloat16"` for both
    /// published checkpoints). Informational — the loader trusts safetensors.
    #[serde(default)]
    pub dtype: Option<String>,
    pub encoder_config: EncoderConfig,
    pub decoder_config: DecoderConfig,
    pub alignment_head_config: AlignmentHeadConfig,
    pub vocab_size: usize,
    #[serde(default = "default_tie_word_embeddings")]
    pub tie_word_embeddings: bool,
    #[serde(default = "default_true")]
    pub is_encoder_decoder: bool,
    #[serde(default = "default_pad_token_id")]
    pub pad_token_id: Option<u32>,
    #[serde(default = "default_bos_token_id")]
    pub bos_token_id: Option<u32>,
    #[serde(default = "default_eos_token_id")]
    pub eos_token_id: Option<u32>,
    #[serde(default = "default_decoder_start_token_id")]
    pub decoder_start_token_id: u32,
    #[serde(default = "default_true")]
    pub use_cache: bool,
    pub initializer_range: f64,
}

impl Default for CohereAsrConfig {
    fn default() -> Self {
        Self {
            architectures: Vec::new(),
            model_type: default_model_type(),
            dtype: None,
            encoder_config: EncoderConfig::default(),
            decoder_config: DecoderConfig::default(),
            alignment_head_config: AlignmentHeadConfig::default(),
            vocab_size: default_vocab_size(),
            tie_word_embeddings: default_tie_word_embeddings(),
            is_encoder_decoder: true,
            pad_token_id: default_pad_token_id(),
            bos_token_id: default_bos_token_id(),
            eos_token_id: default_eos_token_id(),
            decoder_start_token_id: default_decoder_start_token_id(),
            use_cache: true,
            initializer_range: default_initializer_range(),
        }
    }
}

impl CohereAsrConfig {
    /// `model_dir/config.json`.
    pub fn load(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("config.json");
        let cfg: Self = load_json(&path)?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn from_file(path: &Path) -> Result<Self> {
        let cfg: Self = load_json(path)?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn from_json_str(json: &str) -> Result<Self> {
        let cfg: Self = serde_json::from_str(json).map_err(crate::error::CohereAsrError::config)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// The checks `CohereAsrV2Config.validate_architecture` performs, plus the
    /// shape invariants the weight loader relies on.
    pub fn validate(&self) -> Result<()> {
        let enc = &self.encoder_config;
        let dec = &self.decoder_config;
        let align = &self.alignment_head_config;

        ensure_stage!(
            CohereAsrError::config,
            dec.vocab_size == self.vocab_size,
            "decoder vocab_size ({}) does not match the config's vocab_size ({})",
            dec.vocab_size,
            self.vocab_size
        );
        ensure_stage!(
            CohereAsrError::config,
            enc.num_attention_heads > 0 && enc.hidden_size.is_multiple_of(enc.num_attention_heads),
            "encoder hidden_size ({}) is not a multiple of num_attention_heads ({})",
            enc.hidden_size,
            enc.num_attention_heads
        );
        ensure_stage!(
            CohereAsrError::config,
            dec.num_attention_heads > 0 && dec.hidden_size.is_multiple_of(dec.num_attention_heads),
            "decoder hidden_size ({}) is not a multiple of num_attention_heads ({})",
            dec.hidden_size,
            dec.num_attention_heads
        );
        ensure_stage!(
            CohereAsrError::config,
            dec.num_key_value_heads > 0
                && dec
                    .num_attention_heads
                    .is_multiple_of(dec.num_key_value_heads),
            "decoder num_key_value_heads ({}) must divide num_attention_heads ({})",
            dec.num_key_value_heads,
            dec.num_attention_heads
        );
        ensure_stage!(
            CohereAsrError::config,
            enc.head_dim() > 0 && enc.head_dim().is_multiple_of(2),
            "encoder head_dim ({}) must be a positive even number for RoPE",
            enc.head_dim()
        );
        ensure_stage!(
            CohereAsrError::config,
            dec.head_dim() > 0 && dec.head_dim().is_multiple_of(2),
            "decoder head_dim ({}) must be a positive even number for RoPE",
            dec.head_dim()
        );
        ensure_stage!(
            CohereAsrError::config,
            align.word_timestamp_layer < enc.num_hidden_layers,
            "alignment word_timestamp_layer ({}) must be an encoder block, 0..{}",
            align.word_timestamp_layer,
            enc.num_hidden_layers
        );
        ensure_stage!(
            CohereAsrError::config,
            align.word_boundary_layer < enc.num_hidden_layers,
            "alignment word_boundary_layer ({}) must be an encoder block, 0..{}",
            align.word_boundary_layer,
            enc.num_hidden_layers
        );
        ensure_stage!(
            CohereAsrError::config,
            align.kernel_size % 2 == 1,
            "alignment kernel_size ({}) must be odd to keep the frame count",
            align.kernel_size
        );
        ensure_stage!(
            CohereAsrError::config,
            !align.word_boundary_dilations.is_empty(),
            "alignment word_boundary_dilations must not be empty"
        );
        ensure_stage!(
            CohereAsrError::config,
            enc.subsampling_factor.is_power_of_two(),
            "subsampling_factor ({}) must be a power of two",
            enc.subsampling_factor
        );
        ensure_stage!(
            CohereAsrError::config,
            enc.subsampling_stages() > 0 && enc.subsampling_conv_stride > 1,
            "subsampling conv stride ({}) must be > 1 with a factor of {}",
            enc.subsampling_conv_stride,
            enc.subsampling_factor
        );
        ensure_stage!(
            CohereAsrError::config,
            enc.subsampling_conv_stride
                .pow(enc.subsampling_stages() as u32)
                <= enc.num_mel_bins,
            "subsampling stride^{} exceeds num_mel_bins ({})",
            enc.subsampling_stages(),
            enc.num_mel_bins
        );
        ensure_stage!(
            CohereAsrError::config,
            enc.num_mel_bins.is_multiple_of(
                enc.subsampling_conv_stride
                    .pow(enc.subsampling_stages() as u32)
            ),
            "num_mel_bins ({}) is not divisible by subsampling stride^{}",
            enc.num_mel_bins,
            enc.subsampling_stages()
        );
        Ok(())
    }

    /// Check that the audio front end produces the width the encoder expects.
    pub fn validate_processor(&self, processor: &ProcessorConfig) -> Result<()> {
        let fe = &processor.feature_extractor;
        ensure_stage!(
            CohereAsrError::config,
            fe.feature_size == self.encoder_config.num_mel_bins,
            "feature extractor feature_size ({}) does not match encoder num_mel_bins ({})",
            fe.feature_size,
            self.encoder_config.num_mel_bins
        );
        ensure_stage!(
            CohereAsrError::config,
            processor.subsampling_factor == self.encoder_config.subsampling_factor,
            "processor subsampling_factor ({}) does not match encoder subsampling_factor ({})",
            processor.subsampling_factor,
            self.encoder_config.subsampling_factor
        );
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Processor / feature extractor
// ---------------------------------------------------------------------------

fn default_feature_extractor_type() -> String {
    "CohereAsrFeatureExtractor".to_string()
}
fn default_n_fft() -> usize {
    512
}
fn default_win_length() -> usize {
    400
}
fn default_hop_length() -> usize {
    160
}
fn default_preemphasis() -> f32 {
    0.97
}
fn default_dither() -> f32 {
    1e-5
}
fn default_max_audio_clip_s() -> f32 {
    35.0
}
fn default_overlap_chunk_second() -> f32 {
    5.0
}
fn default_min_energy_window_samples() -> usize {
    1600
}
fn default_padding_side() -> String {
    "right".to_string()
}

/// `feature_extractor` of `processor_config.json`
/// (`CohereAsrFeatureExtractor`'s constructor arguments).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FeatureExtractorConfig {
    #[serde(default = "default_feature_extractor_type")]
    pub feature_extractor_type: String,
    pub feature_size: usize,
    pub sampling_rate: u32,
    pub n_fft: usize,
    pub win_length: usize,
    pub hop_length: usize,
    pub preemphasis: f32,
    pub padding_value: f32,
    pub dither: f32,
    pub max_audio_clip_s: f32,
    pub overlap_chunk_second: f32,
    /// Not written by the published checkpoints; the reference defaults it to
    /// 1600.
    pub min_energy_window_samples: usize,
    pub padding_side: String,
    pub return_attention_mask: bool,
}

impl Default for FeatureExtractorConfig {
    fn default() -> Self {
        Self {
            feature_extractor_type: default_feature_extractor_type(),
            feature_size: DEFAULT_NUM_MEL_BINS,
            sampling_rate: 16_000,
            n_fft: default_n_fft(),
            win_length: default_win_length(),
            hop_length: default_hop_length(),
            preemphasis: default_preemphasis(),
            padding_value: 0.0,
            dither: default_dither(),
            max_audio_clip_s: default_max_audio_clip_s(),
            overlap_chunk_second: default_overlap_chunk_second(),
            min_energy_window_samples: default_min_energy_window_samples(),
            padding_side: default_padding_side(),
            return_attention_mask: true,
        }
    }
}

impl FeatureExtractorConfig {
    /// Duration at or below which the reference takes the fast path (one chunk,
    /// no energy search).
    pub fn fast_path_threshold_s(&self) -> f32 {
        (self.max_audio_clip_s - self.overlap_chunk_second).max(0.0)
    }

    pub fn validate(&self) -> Result<()> {
        ensure_stage!(
            CohereAsrError::config,
            self.feature_size > 0,
            "feature_size must be positive"
        );
        ensure_stage!(
            CohereAsrError::config,
            self.sampling_rate > 0,
            "sampling_rate must be positive"
        );
        ensure_stage!(
            CohereAsrError::config,
            self.n_fft > 0 && self.n_fft.is_multiple_of(2),
            "n_fft must be even and positive"
        );
        ensure_stage!(
            CohereAsrError::config,
            self.win_length > 0 && self.win_length <= self.n_fft,
            "win_length ({}) must be in 1..=n_fft ({})",
            self.win_length,
            self.n_fft
        );
        ensure_stage!(
            CohereAsrError::config,
            self.hop_length > 0,
            "hop_length must be positive"
        );
        ensure_stage!(
            CohereAsrError::config,
            self.sampling_rate as usize / 2 + 1 > self.n_fft / 2,
            "n_fft ({}) exceeds the Nyquist bin count",
            self.n_fft
        );
        ensure_stage!(
            CohereAsrError::config,
            self.dither.is_finite() && self.dither >= 0.0,
            "dither must be finite and >= 0"
        );
        ensure_stage!(
            CohereAsrError::config,
            self.max_audio_clip_s > 0.0 && self.overlap_chunk_second >= 0.0,
            "max_audio_clip_s must be positive and overlap_chunk_second non-negative"
        );
        ensure_stage!(
            CohereAsrError::config,
            self.min_energy_window_samples >= 1,
            "min_energy_window_samples must be at least 1"
        );
        Ok(())
    }
}

/// One `prompt_slots` entry.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PromptSlot {
    pub values: Vec<String>,
    #[serde(default)]
    pub default: Option<String>,
    /// Value substituted when the caller passes `None` (`"unklang"`).
    #[serde(default)]
    pub auto: Option<String>,
}

/// The two configurable prompt slots.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PromptSlots {
    pub language: PromptSlot,
    pub transcript_mode: PromptSlot,
}

impl Default for PromptSlots {
    fn default() -> Self {
        Self {
            language: PromptSlot {
                values: crate::tokenizer::LANGUAGES
                    .iter()
                    .map(|c| c.to_string())
                    .collect(),
                default: None,
                auto: Some("unklang".to_string()),
            },
            transcript_mode: PromptSlot {
                values: crate::tokenizer::TRANSCRIPT_MODES
                    .iter()
                    .map(|c| c.to_string())
                    .collect(),
                default: Some("verbatim".to_string()),
                auto: None,
            },
        }
    }
}

fn default_prompt_template() -> Vec<String> {
    [
        "▁",
        "<|startofcontext|>",
        "<|startoftranscript|>",
        "<|pnc|>",
        "<|{transcript_mode}|>",
        "<|{language}|>",
    ]
    .into_iter()
    .map(str::to_string)
    .collect()
}
fn default_processor_class() -> String {
    "CohereAsrV2Processor".to_string()
}
fn default_word_boundary_window_frames() -> usize {
    48
}
fn default_word_boundary_penalty() -> f32 {
    0.05
}
fn default_word_boundary_min_duration_frames() -> usize {
    6
}

/// `processor_config.json` (`CohereAsrV2Processor`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProcessorConfig {
    pub feature_extractor: FeatureExtractorConfig,
    #[serde(default = "default_processor_class")]
    pub processor_class: String,
    /// Spectrogram frames per encoder frame, mirroring
    /// `EncoderConfig::subsampling_factor`.
    pub subsampling_factor: usize,
    pub word_boundary_window_frames: usize,
    pub word_boundary_penalty: f32,
    pub word_boundary_min_duration_frames: usize,
    /// `▁` here is the decoder start token, not part of the prompt string.
    pub prompt_template: Vec<String>,
    pub prompt_slots: PromptSlots,
}

impl Default for ProcessorConfig {
    fn default() -> Self {
        Self {
            feature_extractor: FeatureExtractorConfig::default(),
            processor_class: default_processor_class(),
            subsampling_factor: default_subsampling_factor(),
            word_boundary_window_frames: default_word_boundary_window_frames(),
            word_boundary_penalty: default_word_boundary_penalty(),
            word_boundary_min_duration_frames: default_word_boundary_min_duration_frames(),
            prompt_template: default_prompt_template(),
            prompt_slots: PromptSlots::default(),
        }
    }
}

impl ProcessorConfig {
    /// `model_dir/processor_config.json`.
    pub fn load(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("processor_config.json");
        let cfg: Self = load_json(&path)?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn from_file(path: &Path) -> Result<Self> {
        let cfg: Self = load_json(path)?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn from_json_str(json: &str) -> Result<Self> {
        let cfg: Self = serde_json::from_str(json).map_err(crate::error::CohereAsrError::config)?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        self.feature_extractor.validate()?;
        ensure_stage!(
            CohereAsrError::config,
            self.subsampling_factor.is_power_of_two(),
            "processor subsampling_factor ({}) must be a power of two",
            self.subsampling_factor
        );
        ensure_stage!(
            CohereAsrError::config,
            self.word_boundary_window_frames > 0,
            "word_boundary_window_frames must be positive"
        );
        ensure_stage!(
            CohereAsrError::config,
            self.word_boundary_min_duration_frames > 0,
            "word_boundary_min_duration_frames must be positive"
        );

        let mut expected_languages = crate::tokenizer::LANGUAGES.to_vec();
        expected_languages.sort_unstable();
        let mut configured = self.prompt_slots.language.values.clone();
        configured.sort_unstable();
        ensure_stage!(
            CohereAsrError::config,
            configured == expected_languages,
            "prompt_slots.language.values {:?} must be the 14 supported languages {:?}",
            self.prompt_slots.language.values,
            crate::tokenizer::LANGUAGES
        );
        ensure_stage!(
            CohereAsrError::config,
            self.prompt_slots.language.auto.as_deref() == Some("unklang"),
            "prompt_slots.language.auto must be \"unklang\" (got {:?})",
            self.prompt_slots.language.auto
        );
        let mut modes = self.prompt_slots.transcript_mode.values.clone();
        modes.sort_unstable();
        let mut expected_modes: Vec<String> = crate::tokenizer::TRANSCRIPT_MODES
            .iter()
            .map(|c| c.to_string())
            .collect();
        expected_modes.sort_unstable();
        ensure_stage!(
            CohereAsrError::config,
            modes == expected_modes,
            "prompt_slots.transcript_mode.values {:?} must be {:?}",
            self.prompt_slots.transcript_mode.values,
            crate::tokenizer::TRANSCRIPT_MODES
        );
        for (slot_name, slot) in [
            ("language", &self.prompt_slots.language),
            ("transcript_mode", &self.prompt_slots.transcript_mode),
        ] {
            if let Some(default) = slot.default.as_deref() {
                ensure_stage!(
                    CohereAsrError::config,
                    slot.values.iter().any(|v| v == default),
                    "prompt_slots.{slot_name}.default ({default}) is not one of its values"
                );
            }
            if let Some(auto) = slot.auto.as_deref() {
                ensure_stage!(
                    CohereAsrError::config,
                    !auto.is_empty(),
                    "prompt_slots.{slot_name}.auto must not be empty"
                );
            }
        }
        ensure_stage!(
            CohereAsrError::config,
            self.prompt_template
                .iter()
                .any(|p| p.contains("{language}")),
            "prompt_template has no {{language}} placeholder"
        );
        ensure_stage!(
            CohereAsrError::config,
            self.prompt_template
                .iter()
                .any(|p| p.contains("{transcript_mode}")),
            "prompt_template has no {{transcript_mode}} placeholder"
        );
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Generation config
// ---------------------------------------------------------------------------

fn default_max_length() -> usize {
    512
}

/// `generation_config.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GenerationConfig {
    #[serde(rename = "_from_model_config")]
    pub from_model_config: bool,
    pub bos_token_id: Option<u32>,
    pub decoder_start_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub pad_token_id: Option<u32>,
    pub output_attentions: bool,
    pub output_hidden_states: bool,
    pub max_length: usize,
    /// The writer's `transformers` version, informational.
    #[serde(default)]
    pub transformers_version: Option<String>,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            from_model_config: true,
            bos_token_id: default_bos_token_id(),
            decoder_start_token_id: Some(default_decoder_start_token_id()),
            eos_token_id: default_eos_token_id(),
            pad_token_id: default_pad_token_id(),
            output_attentions: false,
            output_hidden_states: false,
            max_length: default_max_length(),
            transformers_version: None,
        }
    }
}

impl GenerationConfig {
    /// `model_dir/generation_config.json`, or `None` when the checkpoint does
    /// not ship one.
    pub fn load(model_dir: &Path) -> Result<Option<Self>> {
        let path = model_dir.join("generation_config.json");
        if !path.is_file() {
            return Ok(None);
        }
        Ok(Some(load_json(&path)?))
    }

    pub fn from_file(path: &Path) -> Result<Self> {
        load_json(path)
    }
}

/// Whether `dir` looks like a checkpoint that can be loaded at all.
pub fn is_checkpoint_dir(dir: &Path) -> bool {
    dir.join("config.json").is_file()
        && (dir.join("model.safetensors").is_file()
            || dir.join("model.safetensors.index.json").is_file())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
pub(crate) mod tests {
    use std::path::PathBuf;

    use super::*;

    /// The published checkpoints used by every guarded test in this crate.
    pub(crate) fn model_root() -> PathBuf {
        std::env::var_os("COHERE_ASR_TEST_MODELS")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("D:/cohere-transcribe/models"))
    }

    pub(crate) fn nano_dir() -> PathBuf {
        model_root().join("cohere-transcribe-2.0-nano")
    }

    pub(crate) fn two_b_dir() -> PathBuf {
        model_root().join("cohere-transcribe-2.0")
    }

    #[test]
    fn defaults_match_the_reference_class() {
        let cfg = CohereAsrConfig::default();
        assert_eq!(cfg.encoder_config.hidden_size, 1280);
        assert_eq!(cfg.encoder_config.num_hidden_layers, 48);
        assert_eq!(cfg.encoder_config.intermediate_size, 3840);
        assert_eq!(cfg.encoder_config.num_mel_bins, 128);
        assert_eq!(cfg.encoder_config.head_dim(), 160);
        assert_eq!(cfg.encoder_config.rope_theta(), 10_000.0);
        assert_eq!(cfg.decoder_config.num_hidden_layers, 8);
        assert_eq!(cfg.decoder_config.head_dim(), 128);
        assert_eq!(cfg.alignment_head_config.word_timestamp_layer, 8);
        assert_eq!(cfg.alignment_head_config.word_boundary_layer, 24);
        assert_eq!(cfg.decoder_start_token_id, 13764);
        assert_eq!(cfg.vocab_size, 16384);

        let fe = FeatureExtractorConfig::default();
        assert_eq!(fe.feature_size, 128);
        assert_eq!(fe.n_fft, 512);
        assert_eq!(fe.win_length, 400);
        assert_eq!(fe.hop_length, 160);
        assert_eq!(fe.dither, 1e-5);
        assert_eq!(fe.max_audio_clip_s, 35.0);
        assert_eq!(fe.fast_path_threshold_s(), 30.0);
        assert_eq!(fe.min_energy_window_samples, 1600);

        let proc = ProcessorConfig::default();
        assert_eq!(proc.subsampling_factor, 8);
        assert_eq!(proc.word_boundary_window_frames, 48);
        assert_eq!(proc.word_boundary_min_duration_frames, 6);
        assert_eq!(proc.prompt_template.first().map(String::as_str), Some("▁"));
    }

    #[test]
    fn minimal_json_falls_back_to_defaults() {
        let cfg =
            CohereAsrConfig::from_json_str(r#"{"encoder_config": {"hidden_size": 512}}"#).unwrap();
        assert_eq!(cfg.encoder_config.hidden_size, 512);
        assert_eq!(cfg.encoder_config.num_attention_heads, 8);
        assert_eq!(cfg.encoder_config.head_dim(), 64);
        // The rest still comes from the class defaults.
        assert_eq!(cfg.decoder_config.vocab_size, 16384);
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn validation_rejects_cross_file_mismatches() {
        let mut cfg = CohereAsrConfig::default();
        cfg.decoder_config.vocab_size = 16_383;
        assert!(cfg.validate().is_err());

        let mut cfg = CohereAsrConfig::default();
        cfg.alignment_head_config.word_boundary_layer = cfg.encoder_config.num_hidden_layers;
        assert!(cfg.validate().is_err());

        let mut cfg = CohereAsrConfig::default();
        cfg.alignment_head_config.kernel_size = 4;
        assert!(cfg.validate().is_err());

        let mut proc = ProcessorConfig::default();
        proc.prompt_slots.language.values.pop();
        assert!(proc.validate().is_err());

        let fe = FeatureExtractorConfig {
            hop_length: 0,
            ..FeatureExtractorConfig::default()
        };
        assert!(fe.validate().is_err());
    }

    #[test]
    fn encoder_geometry_is_checkpoint_independent() {
        // The same code must derive both published sizes without constants.
        let mut cfg = CohereAsrConfig::default();
        assert_eq!(cfg.encoder_config.subsampling_stages(), 3);
        assert_eq!(cfg.encoder_config.subsampler_conv_count(), 5);
        assert_eq!(cfg.encoder_config.subsampler_flat_width(), 4096);

        cfg.encoder_config.num_mel_bins = 80;
        cfg.encoder_config.subsampling_conv_channels = 128;
        assert_eq!(cfg.encoder_config.subsampler_flat_width(), 128 * 10);
    }

    #[test]
    fn loads_published_checkpoints_when_present() {
        if !is_checkpoint_dir(&nano_dir()) && !is_checkpoint_dir(&two_b_dir()) {
            eprintln!("skipping: no checkpoint under {}", model_root().display());
            return;
        }

        if is_checkpoint_dir(&nano_dir()) {
            let dir = nano_dir();
            let cfg = CohereAsrConfig::load(&dir).unwrap();
            assert_eq!(cfg.model_type, "cohere_asr_v2");
            assert_eq!(cfg.encoder_config.hidden_size, 768);
            assert_eq!(cfg.encoder_config.num_hidden_layers, 24);
            assert_eq!(cfg.encoder_config.intermediate_size, 2304);
            assert_eq!(cfg.encoder_config.head_dim(), 96);
            assert!(cfg.encoder_config.qk_norm);
            assert_eq!(cfg.encoder_config.feed_forward_residual_scale, 0.5);
            assert_eq!(cfg.decoder_config.num_hidden_layers, 4);
            assert_eq!(cfg.decoder_config.head_dim(), 128);
            assert_eq!(cfg.decoder_config.encoder_hidden_size, Some(768));
            assert_eq!(
                cfg.decoder_config.encoder_hidden_size(&cfg.encoder_config),
                768
            );
            assert_eq!(cfg.alignment_head_config.word_timestamp_layer, 8);
            assert_eq!(cfg.alignment_head_config.word_boundary_layer, 18);
            assert_eq!(cfg.alignment_head_config.vocab_size, 14965);
            assert_eq!(cfg.decoder_start_token_id, 13_764);

            let proc = ProcessorConfig::load(&dir).unwrap();
            assert_eq!(proc.feature_extractor.feature_size, 128);
            assert_eq!(proc.feature_extractor.dither, 1e-5);
            assert!(proc.feature_extractor.return_attention_mask);
            cfg.validate_processor(&proc).unwrap();

            let generation = GenerationConfig::load(&dir).unwrap().unwrap();
            assert_eq!(generation.decoder_start_token_id, Some(13_764));
            assert_eq!(generation.pad_token_id, Some(2));
            assert_eq!(generation.max_length, 512);
        }

        if is_checkpoint_dir(&two_b_dir()) {
            let dir = two_b_dir();
            let cfg = CohereAsrConfig::load(&dir).unwrap();
            assert_eq!(cfg.encoder_config.hidden_size, 1280);
            assert_eq!(cfg.encoder_config.num_hidden_layers, 48);
            assert_eq!(cfg.encoder_config.intermediate_size, 3840);
            assert_eq!(cfg.encoder_config.head_dim(), 160);
            assert_eq!(cfg.encoder_config.subsampler_flat_width(), 4096);
            assert_eq!(cfg.decoder_config.num_hidden_layers, 8);
            assert_eq!(
                cfg.decoder_config.encoder_hidden_size(&cfg.encoder_config),
                1280
            );
            assert_eq!(cfg.alignment_head_config.word_boundary_layer, 24);
            cfg.validate_processor(&ProcessorConfig::load(&dir).unwrap())
                .unwrap();
        }
    }
}
