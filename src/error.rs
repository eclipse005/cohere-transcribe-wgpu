//! The error type every public entry point returns.

use anyhow::Error;

/// Everything the preprocessing and loading surface can fail with.
#[non_exhaustive]
#[derive(thiserror::Error, Debug)]
pub enum CohereAsrError {
    /// A checkpoint directory could not be read or is not a Cohere Transcribe
    /// checkpoint.
    #[error("model load failed: {0:#}")]
    ModelLoad(#[source] Error),

    /// `config.json`, `processor_config.json` or `generation_config.json` is
    /// missing a required value or has shapes that cannot work together.
    #[error("invalid config: {0:#}")]
    Config(#[source] Error),

    /// A safetensors checkpoint is unreadable or a requested tensor is absent.
    #[error("weight loading failed: {0:#}")]
    Weights(#[source] Error),

    /// An audio file, container or URL could not be decoded to samples.
    #[error("audio decode failed: {0:#}")]
    AudioDecode(#[source] Error),

    /// The log-Mel / chunking pipeline rejected the input.
    #[error("feature extraction failed: {0:#}")]
    FeatureExtraction(#[source] Error),

    /// `tokenizer.json` / `alignment_tokenizer/tokenizer.json` is absent or a
    /// required token cannot be found.
    #[error("tokenizer failed: {0:#}")]
    Tokenizer(#[source] Error),

    /// A caller-supplied value is outside the supported set.
    #[error("invalid options: {0}")]
    InvalidOptions(String),

    /// A GPU adapter could not be opened, or a `wgpu` call failed.
    #[error("GPU backend failed: {0:#}")]
    Gpu(#[source] Error),
}

impl CohereAsrError {
    pub(crate) fn config(e: impl Into<Error>) -> Self {
        Self::Config(e.into())
    }

    pub(crate) fn weights(e: impl Into<Error>) -> Self {
        Self::Weights(e.into())
    }

    #[cfg(feature = "url")]
    pub(crate) fn audio(e: impl Into<Error>) -> Self {
        Self::AudioDecode(e.into())
    }

    pub(crate) fn features(e: impl Into<Error>) -> Self {
        Self::FeatureExtraction(e.into())
    }

    pub(crate) fn tokenizer(e: impl Into<Error>) -> Self {
        Self::Tokenizer(e.into())
    }

    pub(crate) fn options(e: impl Into<Error>) -> Self {
        Self::InvalidOptions(e.into().to_string())
    }

    pub(crate) fn gpu(e: impl Into<Error>) -> Self {
        Self::Gpu(e.into())
    }
}

/// [`CohereAsrError`]-typed result.
pub type Result<T> = std::result::Result<T, CohereAsrError>;

/// `anyhow::ensure!` for a [`Result`]: same condition/message syntax, but the
/// failure is tagged with the stage that owns it.
macro_rules! ensure_stage {
    ($ctor:path, $cond:expr, $($arg:tt)*) => {
        if !$cond {
            return Err($ctor(anyhow::anyhow!($($arg)*)));
        }
    };
}
pub(crate) use ensure_stage;

#[cfg(test)]
mod tests {
    use super::CohereAsrError;

    #[test]
    fn display_preserves_the_anyhow_cause_chain() {
        let chained = || {
            anyhow::anyhow!("tensor encoder.layers.0.conv.norm.running_var has 769 values")
                .context("validate encoder layer 0")
        };
        for (err, prefix) in [
            (CohereAsrError::Weights(chained()), "weight loading failed:"),
            (
                CohereAsrError::FeatureExtraction(chained()),
                "feature extraction failed:",
            ),
            (CohereAsrError::Tokenizer(chained()), "tokenizer failed:"),
            (CohereAsrError::Gpu(chained()), "GPU backend failed:"),
        ] {
            let rendered = err.to_string();
            assert!(rendered.starts_with(prefix), "got: {rendered}");
            assert!(
                rendered.contains("validate encoder layer 0"),
                "outer context missing: {rendered}"
            );
            assert!(
                rendered.contains("has 769 values"),
                "root cause dropped: {rendered}"
            );
        }
    }
}
