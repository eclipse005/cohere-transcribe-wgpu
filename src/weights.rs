//! Zero-copy safetensors loading and checkpoint-name resolution.
//!
//! The published checkpoints use the original training names
//! (`transf_decoder._decoder.*`, `aux_ctc.*`, `encoder.pre_encode.*`); the
//! `transformers` model uses canonical names (`model.decoder.*`,
//! `alignment_head.*`, `model.encoder.subsampler.*`). [`WeightStore`] accepts
//! either and hands back the same tensor, so the forward pass never needs to
//! know which spelling a checkpoint happens to use.
//!
//! Dense weights are stored as packed BF16 (`u32` words holding two BF16
//! values, low half first) for the GPU, and as `f32` for CPU-side math.

use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::path::Path;

use anyhow::{Context, anyhow, bail, ensure};
use bytes::Bytes;
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};

use crate::error::{CohereAsrError, Result, ensure_stage};

fn weights_error(error: impl Into<anyhow::Error>) -> CohereAsrError {
    CohereAsrError::Weights(error.into())
}

/// One tensor exactly as it sits in the mapped file.
#[derive(Debug, Clone)]
pub struct RawTensor {
    /// Little-endian raw elements, sliced out of the mmap (no copy).
    pub data: Bytes,
    pub shape: Vec<usize>,
    pub dtype: Dtype,
}

impl RawTensor {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// `numel * dtype.size()`; every accessor validates it first.
    pub fn expected_len(&self) -> usize {
        self.numel().saturating_mul(self.dtype.size())
    }

    fn validate(&self) -> Result<()> {
        ensure_stage!(
            CohereAsrError::weights,
            self.data.len() == self.expected_len(),
            "tensor {:?} is {} bytes for shape {:?} of {:?} ({} bytes per element)",
            self.shape,
            self.data.len(),
            self.shape,
            self.dtype,
            self.dtype.size()
        );
        Ok(())
    }

    /// The tensor's own BF16 bytes (zero-copy), requiring a BF16 checkpoint.
    pub fn as_bf16_bytes(&self) -> Result<Bytes> {
        self.validate()?;
        ensure_stage!(
            CohereAsrError::weights,
            self.dtype == Dtype::BF16,
            "expected BF16, got {:?} for shape {:?}",
            self.dtype,
            self.shape
        );
        Ok(self.data.clone())
    }

    /// Widen BF16/F16/F32 elements to `f32` (BF16 is exact: `bits << 16`).
    pub fn to_f32_vec(&self) -> Result<Vec<f32>> {
        self.validate()?;
        match self.dtype {
            Dtype::F32 => Ok(self
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()),
            Dtype::BF16 => Ok(self
                .data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from_bits((u16::from_le_bytes(*c) as u32) << 16))
                .collect()),
            Dtype::F16 => Ok(self
                .data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| half::f16::from_le_bytes(*c).to_f32())
                .collect()),
            other => Err(weights_error(anyhow!(
                "cannot widen {other:?} to f32 (shape {:?})",
                self.shape
            ))),
        }
    }

    /// Per-row dequantize an INT8 tensor: `f32(q[i, j]) * scale[i]`, where
    /// `scale` is the `F32 [shape[0]]` sibling `<name>.weight_scale` written
    /// by the INT8 exporter. This is the host-side (M2) path: the GPU still
    /// receives ordinary BF16/f32 weights, just dequantized from int8.
    pub fn dequant_i8_f32(&self, scale: &[f32]) -> Result<Vec<f32>> {
        self.validate()?;
        ensure_stage!(
            CohereAsrError::weights,
            self.dtype == Dtype::I8,
            "expected an I8 tensor for dequant_i8, got {:?} for shape {:?}",
            self.dtype,
            self.shape
        );
        let rows = *self.shape.first().unwrap_or(&0);
        ensure_stage!(
            CohereAsrError::weights,
            rows > 0 && self.numel().is_multiple_of(rows) && scale.len() == rows,
            "int8 scale has {} rows for shape {:?}",
            scale.len(),
            self.shape
        );
        let cols = self.numel() / rows;
        let mut out = Vec::with_capacity(self.numel());
        for row in 0..rows {
            let s = scale[row];
            out.extend(
                self.data[row * cols..(row + 1) * cols]
                    .iter()
                    .map(|byte| (*byte as i8) as f32 * s),
            );
        }
        Ok(out)
    }

    /// The packed `u32` word view **without copying** when the checkpoint is
    /// already BF16 with an even element count — which is the case for every
    /// dense weight, and the difference between a 4 GB `memcpy` and a refcount
    /// bump when a 2B checkpoint is streamed to the adapter.
    pub fn bf16_words_handle(&self) -> Result<Option<Bytes>> {
        self.validate()?;
        if self.dtype == Dtype::BF16 && self.numel().is_multiple_of(2) {
            Ok(Some(self.data.clone()))
        } else {
            Ok(None)
        }
    }

    /// Pack the tensor as little-endian `u32` words of two BF16 values: low half
    /// is the even element, high half the odd one. An odd element count is
    /// padded with one zero BF16, as the GPU's pair-decoding kernels expect.
    ///
    /// F16/F32 are rounded to nearest-even BF16; a BF16 tensor is copied pair
    /// by pair straight out of the file.
    pub fn bf16_words_bytes(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let mut out = Vec::with_capacity(self.numel().div_ceil(2) * 4);
        match self.dtype {
            Dtype::BF16 => {
                // Already exactly the packed layout: one bulk copy, not one
                // four-byte append per pair (which dominates a 4 GB upload).
                let (pairs, rest) = self.data.as_chunks::<4>();
                let done = pairs.len() * 4;
                out.extend_from_slice(&self.data[..done]);
                if !rest.is_empty() {
                    out.extend_from_slice(rest);
                    out.extend_from_slice(&[0, 0]);
                }
            }
            Dtype::F16 => {
                let (pairs, rest) = self.data.as_chunks::<4>();
                for pair in pairs {
                    let lo = half::bf16::from_f32(
                        half::f16::from_le_bytes(pair[0..2].try_into().unwrap()).to_f32(),
                    )
                    .to_bits();
                    let hi = half::bf16::from_f32(
                        half::f16::from_le_bytes(pair[2..4].try_into().unwrap()).to_f32(),
                    )
                    .to_bits();
                    out.extend_from_slice(&(u32::from(lo) | (u32::from(hi) << 16)).to_le_bytes());
                }
                if !rest.is_empty() {
                    let lo = half::bf16::from_f32(
                        half::f16::from_le_bytes(rest.try_into().unwrap()).to_f32(),
                    )
                    .to_bits();
                    out.extend_from_slice(&u32::from(lo).to_le_bytes());
                }
            }
            Dtype::F32 => {
                let (pairs, rest) = self.data.as_chunks::<8>();
                for pair in pairs {
                    let lo =
                        half::bf16::from_f32(f32::from_le_bytes(pair[0..4].try_into().unwrap()))
                            .to_bits();
                    let hi =
                        half::bf16::from_f32(f32::from_le_bytes(pair[4..8].try_into().unwrap()))
                            .to_bits();
                    out.extend_from_slice(&(u32::from(lo) | (u32::from(hi) << 16)).to_le_bytes());
                }
                if !rest.is_empty() {
                    let lo = half::bf16::from_f32(f32::from_le_bytes(rest.try_into().unwrap()))
                        .to_bits();
                    out.extend_from_slice(&u32::from(lo).to_le_bytes());
                }
            }
            other => {
                return Err(weights_error(anyhow!(
                    "cannot pack {other:?} as BF16 words (shape {:?})",
                    self.shape
                )));
            }
        }
        debug_assert_eq!(out.len(), self.numel().div_ceil(2) * 4);
        Ok(out)
    }
}

/// mmap one or every shard of a checkpoint.
///
/// When `model.safetensors.index.json` exists its `weight_map` names the
/// shards; otherwise the single `model.safetensors` is used. The mapping (and
/// therefore the data) stays alive for as long as any [`RawTensor`] lives.
pub fn load_tensors(model_dir: &Path) -> Result<HashMap<String, RawTensor>> {
    load_tensors_impl(model_dir).map_err(weights_error)
}

fn load_tensors_impl(model_dir: &Path) -> anyhow::Result<HashMap<String, RawTensor>> {
    let index_path = model_dir.join("model.safetensors.index.json");
    let mut tensors = HashMap::new();
    if index_path.is_file() {
        let index: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&index_path)
                .with_context(|| format!("read {}", index_path.display()))?,
        )
        .with_context(|| format!("parse {}", index_path.display()))?;
        let weight_map = index
            .get("weight_map")
            .and_then(|value| value.as_object())
            .ok_or_else(|| anyhow!("{} has no weight_map object", index_path.display()))?;
        let mut shards = BTreeSet::new();
        for shard in weight_map.values() {
            let shard = shard
                .as_str()
                .ok_or_else(|| anyhow!("{} has a non-string shard name", index_path.display()))?;
            shards.insert(shard.to_string());
        }
        for shard in shards {
            load_shard(&model_dir.join(&shard), &mut tensors)?;
        }
    } else {
        load_shard(&model_dir.join("model.safetensors"), &mut tensors)?;
    }
    Ok(tensors)
}

fn load_shard(path: &Path, out: &mut HashMap<String, RawTensor>) -> anyhow::Result<()> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    // SAFETY: the checkpoint is read-only for the lifetime of the mapping; no
    // code writes to the file through this handle.
    let mmap = unsafe { Mmap::map(&file) }.with_context(|| format!("mmap {}", path.display()))?;
    let buffer: Bytes = Bytes::from_owner(mmap);
    let tensors = SafeTensors::deserialize(&buffer)
        .with_context(|| format!("parse safetensors header of {}", path.display()))?;
    let base = buffer.as_ptr() as usize;
    for (name, view) in tensors.iter() {
        let data = view.data();
        let offset = data.as_ptr() as usize - base;
        let tensor = RawTensor {
            data: buffer.slice(offset..offset + data.len()),
            shape: view.shape().to_vec(),
            dtype: view.dtype(),
        };
        tensor.validate()?;
        if out.insert(name.to_string(), tensor).is_some() {
            bail!("tensor {name} appears in more than one shard");
        }
    }
    Ok(())
}

/// A checkpoint name in the `transformers` model's canonical spelling.
///
/// Both the original training names and the canonical names map to the same
/// result, so this function is idempotent on canonical input. The
/// `preprocessor.featurizer.*` tensors are left alone: `CohereAsrV2` ignores
/// them and computes the mel filters itself.
pub fn canonical_name(name: &str) -> String {
    let mut name = name.to_string();
    let mut rewrite = |from: &str, to: &str| {
        if let Some(rest) = name.strip_prefix(from) {
            name = format!("{to}{rest}");
        }
    };
    rewrite(
        "transf_decoder._decoder.embedding.token_embedding",
        "model.decoder.embed_tokens",
    );
    rewrite(
        "transf_decoder._decoder.encoder_bridge",
        "multi_modal_projector.linear",
    );
    rewrite("transf_decoder._decoder.final_norm", "model.decoder.norm");
    rewrite("transf_decoder._decoder.layers", "model.decoder.layers");
    rewrite(
        "encoder.pre_encode.conv.",
        "model.encoder.subsampler.layers.",
    );
    rewrite(
        "encoder.pre_encode.out.",
        "model.encoder.subsampler.linear.",
    );
    rewrite("encoder.final_norm.", "model.encoder.out_norm.");
    rewrite("encoder.layers.", "model.encoder.layers.");
    rewrite("decoder.layers.", "model.decoder.layers.");

    if name.starts_with("model.decoder.layers.") {
        name = name
            .replace(".self_norm.", ".input_layernorm.")
            .replace(".self_attention.", ".self_attn.")
            .replace(".cross_norm.", ".post_attention_layernorm.")
            .replace(".cross_attention.", ".encoder_attn.")
            .replace(".ffn_norm.", ".final_layernorm.")
            .replace(".ffn.", ".mlp.");
    }

    name = name
        .replace(".self_attn.linear_q", ".self_attn.q_proj")
        .replace(".self_attn.linear_k", ".self_attn.k_proj")
        .replace(".self_attn.linear_v", ".self_attn.v_proj")
        .replace(".self_attn.linear_out", ".self_attn.o_proj")
        .replace(".conv.batch_norm", ".conv.norm");

    if let Some(rest) = name.strip_prefix("aux_ctc.heads.")
        && let Some((layer, tail)) = rest.split_once('.')
        && let Some(tail) = tail.strip_prefix("net.1.")
    {
        name = format!("alignment_head.word_timestamp_head.{layer}.{tail}");
    }
    if let Some(rest) = name.strip_prefix("aux_ctc.boundary_head.enc_proj.") {
        name = format!("alignment_head.projector.encoder_projection.{rest}");
    }
    if let Some(rest) = name.strip_prefix("aux_ctc.boundary_head.mel_proj.") {
        name = format!("alignment_head.projector.mel_projection.{rest}");
    }
    if let Some(rest) = name.strip_prefix("aux_ctc.boundary_head.sub") {
        name = format!("alignment_head.projector.subframe_embeddings{rest}");
    }
    if let Some(rest) = name.strip_prefix("aux_ctc.boundary_head.blocks.")
        && let Some((index, tail)) = rest.split_once('.')
    {
        let tail = if let Some(tail) = tail.strip_prefix("pw.") {
            format!("pointwise_conv.{tail}")
        } else {
            tail.to_string()
        };
        name = format!("alignment_head.word_boundary_head.blocks.{index}.{tail}");
    }
    if let Some(rest) = name.strip_prefix("aux_ctc.boundary_head.out.") {
        name = format!("alignment_head.word_boundary_head.classifier.{rest}");
    }
    name
}

fn from_tensors_impl(tensors: HashMap<String, RawTensor>) -> anyhow::Result<WeightStore> {
    let mut canonical = HashMap::with_capacity(tensors.len());
    for name in tensors.keys() {
        let alias = canonical_name(name);
        if let Some(previous) = canonical.insert(alias.clone(), name.clone())
            && previous != *name
        {
            bail!("tensors {previous} and {name} both canonicalize to {alias}");
        }
    }
    Ok(WeightStore { tensors, canonical })
}

/// A safetensors checkpoint indexed by both its own names and their canonical
/// (`transformers`) equivalents.
pub struct WeightStore {
    tensors: HashMap<String, RawTensor>,
    /// canonical name -> the checkpoint name the tensor is stored under
    canonical: HashMap<String, String>,
}

impl WeightStore {
    pub fn load(model_dir: &Path) -> Result<Self> {
        Self::from_tensors(load_tensors(model_dir)?)
    }

    pub fn from_tensors(tensors: HashMap<String, RawTensor>) -> Result<Self> {
        from_tensors_impl(tensors).map_err(weights_error)
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// The checkpoint's own tensor names.
    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.tensors.keys()
    }

    /// Canonical (`model.decoder.*`, `alignment_head.*`, ...) names.
    pub fn canonical_names(&self) -> impl Iterator<Item = &String> {
        self.canonical.keys()
    }

    pub fn try_get(&self, name: &str) -> Option<&RawTensor> {
        if let Some(tensor) = self.tensors.get(name) {
            return Some(tensor);
        }
        let canonical = canonical_name(name);
        if let Some(original) = self.canonical.get(&canonical) {
            return self.tensors.get(original);
        }
        // The LM head is tied to the token embedding and is not stored.
        if canonical == "proj_out.weight" {
            return self.try_get("model.decoder.embed_tokens.weight");
        }
        None
    }

    pub fn get(&self, name: &str) -> Result<&RawTensor> {
        self.try_get(name).ok_or_else(|| {
            CohereAsrError::weights(anyhow!(
                "weight {name} not found (canonical {}) in a checkpoint of {} tensors",
                canonical_name(name),
                self.tensors.len()
            ))
        })
    }

    pub fn get_f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let tensor = self.get(name)?;
        if tensor.dtype == Dtype::I8 {
            let rows = *tensor.shape.first().unwrap_or(&0);
            let scale = self.i8_scale(name, rows)?;
            return Ok((tensor.dequant_i8_f32(&scale)?, tensor.shape.clone()));
        }
        Ok((tensor.to_f32_vec()?, tensor.shape.clone()))
    }

    /// The `F32 [rows]` scale sibling of an INT8 weight
    /// (`<name without .weight>.weight_scale`).
    fn i8_scale(&self, name: &str, rows: usize) -> Result<Vec<f32>> {
        let base = name.strip_suffix(".weight").unwrap_or(name);
        let scale_name = format!("{base}.weight_scale");
        let tensor = self.try_get(&scale_name).ok_or_else(|| {
            CohereAsrError::weights(anyhow!(
                "int8 weight {name} needs scale tensor {scale_name}"
            ))
        })?;
        let values = tensor.to_f32_vec()?;
        ensure_stage!(
            CohereAsrError::weights,
            values.len() == rows,
            "int8 scale {scale_name} has {} values for {rows} rows",
            values.len()
        );
        Ok(values)
    }

    /// The scale sibling's raw `F32 [rows]` bytes, for uploading verbatim as
    /// the resident-int8 kernel's scale buffer (no host dequantization).
    pub fn i8_scale_bytes(&self, name: &str, rows: usize) -> Result<Bytes> {
        let base = name.strip_suffix(".weight").unwrap_or(name);
        let scale_name = format!("{base}.weight_scale");
        let tensor = self.try_get(&scale_name).ok_or_else(|| {
            CohereAsrError::weights(anyhow!(
                "int8 weight {name} needs scale tensor {scale_name}"
            ))
        })?;
        tensor.validate()?;
        ensure_stage!(
            CohereAsrError::weights,
            tensor.dtype == Dtype::F32 && tensor.shape == vec![rows],
            "int8 scale {scale_name} must be F32 [{rows}], got {:?} {:?}",
            tensor.dtype,
            tensor.shape
        );
        Ok(tensor.data.clone())
    }

    /// Packed BF16 words as a cheap handle: zero-copy for a BF16 checkpoint.
    pub fn get_bf16_words_bytes(&self, name: &str) -> Result<(Bytes, Vec<usize>)> {
        let tensor = self.get(name)?;
        if tensor.dtype == Dtype::I8 {
            // Host dequantize (M2 path), then pack exactly like an F32
            // tensor would be rounded to BF16 pairs.
            let rows = *tensor.shape.first().unwrap_or(&0);
            let scale = self.i8_scale(name, rows)?;
            let values = tensor.dequant_i8_f32(&scale)?;
            let mut out = Vec::with_capacity(values.len().div_ceil(2) * 4);
            for pair in values.chunks(2) {
                let lo = half::bf16::from_f32(pair[0]).to_bits();
                let hi = if pair.len() > 1 {
                    half::bf16::from_f32(pair[1]).to_bits()
                } else {
                    0
                };
                out.extend_from_slice(&(u32::from(lo) | (u32::from(hi) << 16)).to_le_bytes());
            }
            return Ok((Bytes::from(out), tensor.shape.clone()));
        }
        if let Some(bytes) = tensor.bf16_words_handle()? {
            return Ok((bytes, tensor.shape.clone()));
        }
        Ok((
            Bytes::from(tensor.bf16_words_bytes()?),
            tensor.shape.clone(),
        ))
    }

    pub fn get_bf16_words(&self, name: &str) -> Result<(Vec<u8>, Vec<usize>)> {
        let (bytes, shape) = self.get_bf16_words_bytes(name)?;
        Ok((bytes.to_vec(), shape))
    }
}

/// Fold a `BatchNorm1d` into the depthwise `Conv1d` that precedes it, which is
/// how `encoder.layers.{i}.conv` runs on the GPU: the convolution gets a
/// per-channel scale and a combined bias.
///
/// `dw_weight` is `[channels, 1, kernel]` (or `[channels, kernel]`);
/// `dw_bias` is the depthwise conv's optional bias. Returns the folded weight
/// (same shape) and the folded bias (`[channels]`).
#[allow(clippy::too_many_arguments)]
pub fn fold_batch_norm_into_dw_conv1d(
    dw_weight: &[f32],
    dw_shape: &[usize],
    dw_bias: Option<&[f32]>,
    bn_weight: &[f32],
    bn_bias: &[f32],
    bn_running_mean: &[f32],
    bn_running_var: &[f32],
    bn_eps: f32,
) -> Result<(Vec<f32>, Vec<f32>)> {
    fold_batch_norm_into_dw_conv1d_impl(
        dw_weight,
        dw_shape,
        dw_bias,
        bn_weight,
        bn_bias,
        bn_running_mean,
        bn_running_var,
        bn_eps,
    )
    .map_err(weights_error)
}

#[allow(clippy::too_many_arguments)]
fn fold_batch_norm_into_dw_conv1d_impl(
    dw_weight: &[f32],
    dw_shape: &[usize],
    dw_bias: Option<&[f32]>,
    bn_weight: &[f32],
    bn_bias: &[f32],
    bn_running_mean: &[f32],
    bn_running_var: &[f32],
    bn_eps: f32,
) -> anyhow::Result<(Vec<f32>, Vec<f32>)> {
    let channels = match dw_shape {
        [channels, 1, _] | [channels, _] => *channels,
        other => bail!("depthwise conv weight must be [C, 1, K] or [C, K], got {other:?}"),
    };
    ensure!(
        dw_weight.len() == dw_shape.iter().product::<usize>(),
        "depthwise conv weight shape {:?} does not match its {} values",
        dw_shape,
        dw_weight.len()
    );
    ensure!(channels > 0, "depthwise conv needs at least one channel");
    for (what, values) in [
        ("bn weight", bn_weight),
        ("bn bias", bn_bias),
        ("bn running_mean", bn_running_mean),
        ("bn running_var", bn_running_var),
    ] {
        ensure!(
            values.len() == channels,
            "{what} has {} values for {channels} channels",
            values.len()
        );
    }
    if let Some(bias) = dw_bias {
        ensure!(
            bias.len() == channels,
            "depthwise conv bias has {} values for {channels} channels",
            bias.len()
        );
    }

    let per_channel = dw_weight.len() / channels;
    let mut weight = vec![0.0f32; dw_weight.len()];
    let mut bias = vec![0.0f32; channels];
    for channel in 0..channels {
        let scale = bn_weight[channel] / libm::sqrtf(bn_running_var[channel] + bn_eps);
        let base_bias = dw_bias.map_or(0.0, |bias| bias[channel]);
        bias[channel] = (base_bias - bn_running_mean[channel]) * scale + bn_bias[channel];
        for k in 0..per_channel {
            weight[channel * per_channel + k] = dw_weight[channel * per_channel + k] * scale;
        }
    }
    Ok((weight, bias))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw(shape: &[usize], dtype: Dtype, bytes: Vec<u8>) -> RawTensor {
        RawTensor {
            data: Bytes::from(bytes),
            shape: shape.to_vec(),
            dtype,
        }
    }

    #[test]
    fn canonical_names_resolve_both_spellings() {
        let cases = [
            (
                "encoder.pre_encode.conv.2.weight",
                "model.encoder.subsampler.layers.2.weight",
            ),
            (
                "encoder.pre_encode.out.bias",
                "model.encoder.subsampler.linear.bias",
            ),
            ("encoder.final_norm.weight", "model.encoder.out_norm.weight"),
            (
                "encoder.layers.3.self_attn.linear_q.weight",
                "model.encoder.layers.3.self_attn.q_proj.weight",
            ),
            (
                "encoder.layers.0.conv.batch_norm.running_var",
                "model.encoder.layers.0.conv.norm.running_var",
            ),
            (
                "transf_decoder._decoder.embedding.token_embedding.weight",
                "model.decoder.embed_tokens.weight",
            ),
            (
                "transf_decoder._decoder.encoder_bridge.weight",
                "multi_modal_projector.linear.weight",
            ),
            (
                "transf_decoder._decoder.layers.1.self_attention.q_proj.weight",
                "model.decoder.layers.1.self_attn.q_proj.weight",
            ),
            (
                "transf_decoder._decoder.layers.1.cross_norm.weight",
                "model.decoder.layers.1.post_attention_layernorm.weight",
            ),
            (
                "aux_ctc.heads.8.net.1.weight",
                "alignment_head.word_timestamp_head.8.weight",
            ),
            (
                "aux_ctc.boundary_head.enc_proj.weight",
                "alignment_head.projector.encoder_projection.weight",
            ),
            (
                "aux_ctc.boundary_head.sub",
                "alignment_head.projector.subframe_embeddings",
            ),
            (
                "aux_ctc.boundary_head.blocks.2.pw.weight",
                "alignment_head.word_boundary_head.blocks.2.pointwise_conv.weight",
            ),
            (
                "aux_ctc.boundary_head.out.bias",
                "alignment_head.word_boundary_head.classifier.bias",
            ),
        ];
        for (from, to) in cases {
            assert_eq!(canonical_name(from), to, "{from}");
            assert_eq!(canonical_name(to), to, "idempotent {to}");
        }
    }

    #[test]
    fn store_resolves_canonical_names_and_the_tied_head() {
        let embed = vec![0u8; 8];
        let mut tensors = HashMap::new();
        tensors.insert(
            "transf_decoder._decoder.embedding.token_embedding.weight".to_string(),
            raw(&[2, 2], Dtype::BF16, embed),
        );
        tensors.insert(
            "encoder.pre_encode.conv.0.weight".to_string(),
            raw(&[1, 1, 1, 1], Dtype::BF16, vec![0u8; 8]),
        );
        let store = WeightStore::from_tensors(tensors).unwrap();
        assert_eq!(store.len(), 2);
        assert_eq!(store.canonical_names().count(), 2);

        assert!(store.get("model.decoder.embed_tokens.weight").is_ok());
        assert!(
            store
                .get("transf_decoder._decoder.embedding.token_embedding.weight")
                .is_ok()
        );
        assert!(store.get("proj_out.weight").is_ok());
        assert!(
            store
                .get("model.encoder.subsampler.layers.0.weight")
                .is_ok()
        );
        assert!(store.get("encoder.pre_encode.conv.0.weight").is_ok());
        assert!(
            store
                .get("model.encoder.subsampler.layers.1.weight")
                .is_err()
        );
        assert!(store.get("proj_out.bias").is_err());
    }

    #[test]
    fn bf16_words_pack_low_half_first_and_pad_odd_counts() {
        let one_two_three = raw(
            &[1, 3],
            Dtype::BF16,
            [0x803fu16, 0x0040, 0x4040]
                .iter()
                .flat_map(|bits| bits.to_le_bytes())
                .collect(),
        );
        let words = one_two_three.bf16_words_bytes().unwrap();
        assert_eq!(
            words,
            [0x3fu8, 0x80, 0x40, 0x00, 0x40, 0x40, 0x00, 0x00].to_vec(),
            "word 0 = 0x4000_3f80 (low half 1.0, high half 2.0), word 1 = 0x0000_4040 (pad, 3.0)"
        );
        assert_eq!(words.len(), 8);

        let f32_pair = raw(
            &[2],
            Dtype::F32,
            [1.0f32, -2.0]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        );
        assert_eq!(
            f32_pair.bf16_words_bytes().unwrap(),
            0xc0003f80u32.to_le_bytes().to_vec()
        );

        let f16_pair = raw(
            &[2],
            Dtype::F16,
            [half::f16::from_f32(1.0), half::f16::from_f32(2.0)]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        );
        assert_eq!(
            f16_pair.bf16_words_bytes().unwrap(),
            0x40003f80u32.to_le_bytes().to_vec()
        );
    }

    #[test]
    fn f32_widening_is_exact_for_bf16() {
        let tensor = raw(
            &[3],
            Dtype::BF16,
            [0xBFC0u16, 0x4000, 0x0000]
                .iter()
                .flat_map(|bits| bits.to_le_bytes())
                .collect(),
        );
        assert_eq!(tensor.to_f32_vec().unwrap(), vec![-1.5, 2.0, 0.0]);
        assert!(tensor.as_bf16_bytes().is_ok());
        assert!(tensor.bf16_words_bytes().unwrap().len() == 8);
        assert!(tensor.to_f32_vec().is_ok());
        assert!(raw(&[1], Dtype::F32, vec![0; 4]).as_bf16_bytes().is_err());
    }

    #[test]
    fn int8_weights_dequantize_with_scale_sibling() {
        // Rows [-128, -64] * 0.25 and [1, 127] * -0.5 (i8 bit patterns).
        let q = vec![128u8, 192u8, 1u8, 127u8];
        let mut scale_bytes = Vec::new();
        for s in [0.25f32, -0.5] {
            scale_bytes.extend_from_slice(&s.to_le_bytes());
        }
        let mut tensors = HashMap::new();
        tensors.insert("w.weight".to_string(), raw(&[2, 2], Dtype::I8, q));
        tensors.insert(
            "w.weight_scale".to_string(),
            raw(&[2], Dtype::F32, scale_bytes),
        );
        let store = WeightStore::from_tensors(tensors).unwrap();
        let (values, shape) = store.get_f32("w.weight").unwrap();
        assert_eq!(shape, vec![2, 2]);
        assert_eq!(values, vec![-32.0, -16.0, -0.5, -63.5]);
        // The BF16-packed view decodes back to the same (bf16-exact) values.
        let (words, _) = store.get_bf16_words_bytes("w.weight").unwrap();
        let decoded: Vec<f32> = words
            .chunks(4)
            .flat_map(|c| {
                let w = u32::from_le_bytes(c.try_into().unwrap());
                [
                    half::bf16::from_bits((w & 0xffff) as u16).to_f32(),
                    half::bf16::from_bits((w >> 16) as u16).to_f32(),
                ]
            })
            .collect();
        assert_eq!(decoded, values);
    }

    #[test]
    fn batch_norm_folds_into_the_depthwise_conv() {
        // Two channels, kernel 2, no conv bias.
        let weight = vec![1.0, 2.0, 3.0, 4.0];
        let shape = [2usize, 1, 2];
        let (folded, bias) = fold_batch_norm_into_dw_conv1d(
            &weight,
            &shape,
            None,
            &[2.0, 4.0],
            &[0.5, -1.0],
            &[1.0, 2.0],
            &[3.0, 15.0],
            1.0,
        )
        .unwrap();
        // channel 0: scale 2/sqrt(4) = 1, bias (0-1)*1+0.5 = -0.5
        // channel 1: scale 4/sqrt(16) = 1, bias (0-2)*1-1 = -3
        assert_eq!(folded, vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(bias, vec![-0.5, -3.0]);

        let (folded, bias) = fold_batch_norm_into_dw_conv1d(
            &weight,
            &shape,
            Some(&[7.0, 8.0]),
            &[1.0, 1.0],
            &[0.0, 0.0],
            &[0.0, 0.0],
            &[1.0, 1.0],
            0.0,
        )
        .unwrap();
        assert_eq!(folded, weight);
        assert_eq!(bias, vec![7.0, 8.0]);

        assert!(
            fold_batch_norm_into_dw_conv1d(
                &weight,
                &shape,
                None,
                &[1.0],
                &[0.0, 0.0],
                &[0.0, 0.0],
                &[0.0, 0.0],
                0.0
            )
            .is_err()
        );
    }

    #[test]
    fn loads_published_checkpoints_when_present() {
        for (dir, expected) in [
            (
                crate::config::tests::nano_dir(),
                (768usize, 24usize, 4usize, 18usize),
            ),
            (crate::config::tests::two_b_dir(), (1280, 48, 8, 24)),
        ] {
            if !crate::config::is_checkpoint_dir(&dir) {
                eprintln!("skipping: no checkpoint at {}", dir.display());
                continue;
            }
            let cfg = crate::config::CohereAsrConfig::load(&dir).unwrap();
            let store = WeightStore::load(&dir).unwrap();
            let (hidden, enc_layers, dec_layers, boundary_layer) = expected;
            assert_eq!(cfg.encoder_config.hidden_size, hidden);
            assert_eq!(cfg.encoder_config.num_hidden_layers, enc_layers);
            assert_eq!(cfg.decoder_config.num_hidden_layers, dec_layers);
            assert_eq!(
                cfg.alignment_head_config.word_boundary_layer,
                boundary_layer
            );
            assert_eq!(store.len(), store.canonical_names().count());

            let mlp = store
                .get("model.encoder.layers.0.feed_forward1.gate_proj.weight")
                .unwrap();
            assert_eq!(mlp.dtype, Dtype::BF16);
            assert_eq!(
                mlp.shape,
                vec![cfg.encoder_config.intermediate_size, hidden]
            );

            for layer in 0..enc_layers {
                for name in [
                    format!("model.encoder.layers.{layer}.self_attn.q_proj.weight"),
                    format!("model.encoder.layers.{layer}.self_attn.k_norm.weight"),
                    format!("model.encoder.layers.{layer}.conv.norm.running_var"),
                    format!("model.encoder.layers.{layer}.conv.depthwise_conv.weight"),
                    format!("model.encoder.layers.{layer}.norm_self_att.weight"),
                ] {
                    store.get(&name).unwrap_or_else(|e| panic!("{e}"));
                }
                // Both spellings hit the same bytes.
                let a = store
                    .get(&format!("encoder.layers.{layer}.self_attn.linear_q.weight"))
                    .unwrap();
                let b = store
                    .get(&format!(
                        "model.encoder.layers.{layer}.self_attn.q_proj.weight"
                    ))
                    .unwrap();
                assert_eq!(a.data.as_ptr(), b.data.as_ptr());
            }

            for layer in 0..dec_layers {
                for name in [
                    format!("model.decoder.layers.{layer}.self_attn.q_proj.weight"),
                    format!("model.decoder.layers.{layer}.self_attn.k_norm.weight"),
                    format!("model.decoder.layers.{layer}.encoder_attn.v_proj.weight"),
                    format!("model.decoder.layers.{layer}.mlp.down_proj.weight"),
                ] {
                    store.get(&name).unwrap_or_else(|e| panic!("{e}"));
                }
            }

            let embed = store.get("model.decoder.embed_tokens.weight").unwrap();
            assert_eq!(
                embed.shape,
                vec![
                    cfg.decoder_config.vocab_size,
                    cfg.decoder_config.hidden_size
                ]
            );
            let tied = store.get("proj_out.weight").unwrap();
            assert_eq!(embed.data.as_ptr(), tied.data.as_ptr());
            assert_eq!(
                store
                    .get("transf_decoder._decoder.encoder_bridge.weight")
                    .unwrap()
                    .shape,
                vec![cfg.decoder_config.hidden_size, hidden]
            );

            let stages = cfg.encoder_config.subsampling_stages();
            let mut conv_indices = vec![0usize];
            for stage in 1..stages {
                conv_indices.push(3 * stage - 1);
                conv_indices.push(3 * stage);
            }
            for index in conv_indices {
                store
                    .get(&format!("model.encoder.subsampler.layers.{index}.weight"))
                    .unwrap_or_else(|e| panic!("{e}"));
            }
            let linear = store.get("model.encoder.subsampler.linear.weight").unwrap();
            assert_eq!(
                linear.shape,
                vec![hidden, cfg.encoder_config.subsampler_flat_width()]
            );

            let head = store
                .get(&format!(
                    "alignment_head.word_timestamp_head.{}.weight",
                    cfg.alignment_head_config.word_timestamp_layer
                ))
                .unwrap();
            assert_eq!(
                head.shape,
                vec![cfg.alignment_head_config.vocab_size, hidden, 1]
            );
            let classifier = store
                .get("alignment_head.word_boundary_head.classifier.weight")
                .unwrap();
            assert_eq!(
                classifier.shape,
                vec![2, cfg.alignment_head_config.hidden_size, 1]
            );
            let subframes = store
                .get("alignment_head.projector.subframe_embeddings")
                .unwrap();
            assert_eq!(
                subframes.shape,
                vec![
                    cfg.encoder_config.subsampling_factor,
                    cfg.alignment_head_config.hidden_size
                ]
            );
            // The reference ignores the preprocessor tensors; they are still loaded.
            assert!(store.get("preprocessor.featurizer.fb").is_ok());
            assert!(store.get("preprocessor.featurizer.window").is_ok());

            // The BN fold helper works on real shapes.
            let layer = 0usize;
            let (weight, shape) = store
                .get_f32(&format!(
                    "encoder.layers.{layer}.conv.depthwise_conv.weight"
                ))
                .unwrap();
            let (bias, _) = store
                .get_f32(&format!("encoder.layers.{layer}.conv.depthwise_conv.bias"))
                .unwrap();
            let (gamma, _) = store
                .get_f32(&format!("encoder.layers.{layer}.conv.norm.weight"))
                .unwrap();
            let (beta, _) = store
                .get_f32(&format!("encoder.layers.{layer}.conv.norm.bias"))
                .unwrap();
            let (mean, _) = store
                .get_f32(&format!("encoder.layers.{layer}.conv.norm.running_mean"))
                .unwrap();
            let (var, _) = store
                .get_f32(&format!("encoder.layers.{layer}.conv.norm.running_var"))
                .unwrap();
            let (folded, folded_bias) = fold_batch_norm_into_dw_conv1d(
                &weight,
                &shape,
                Some(&bias),
                &gamma,
                &beta,
                &mean,
                &var,
                1e-5,
            )
            .unwrap();
            assert_eq!(folded.len(), weight.len());
            assert_eq!(folded_bias.len(), hidden);
        }
    }
}
