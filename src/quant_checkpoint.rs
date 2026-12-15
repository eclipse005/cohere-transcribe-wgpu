//! Versioned, shared CPU/GPU packed safetensors bundle. The official checkpoint
//! remains independent; always re-pack from floating-point weights.
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;

use anyhow::{Context, anyhow, ensure};
use bytes::Bytes;
use safetensors::{
    Dtype,
    tensor::{View, serialize_to_file},
};
use serde::{Deserialize, Serialize};

use crate::error::{CohereAsrError, Result};
use crate::quant_cpu::{CpuQuantization, Kind, PackedMatrix, QuantPlan};
use crate::weights::{RawTensor, WeightStore, canonical_name};

use crate::weights::{PACKED_MANIFEST as MANIFEST, PACKED_PREFIX as COMPONENT_PREFIX};
// V2 carries a validated, config-derived plan. Tile layout remains V1.
const FORMAT_VERSION: u32 = 2;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct MatrixSpec {
    shape: Vec<usize>,
    kind: Kind,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Manifest {
    version: u32,
    profile: CpuQuantization,
    plan: QuantPlan,
    pub(crate) matrices: BTreeMap<String, MatrixSpec>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct PackSummary {
    pub original_tensor_bytes: u64,
    pub native_encoder_prefix: usize,
    pub stored_tensor_bytes: u64,
    pub file_bytes: u64,
    pub w4_matrices: usize,
    pub w8_matrices: usize,
    pub w4_elements: u64,
    pub w8_elements: u64,
    pub w4_code_bytes: u64,
    pub w8_code_bytes: u64,
    pub statistics_bytes: u64,
    pub untouched_tensor_bytes: u64,
}

fn dimensions(shape: &[usize]) -> Option<(usize, usize)> {
    match shape {
        [n, k] | [n, k, 1] if *n > 0 && *k > 0 => Some((*n, *k)),
        _ => None,
    }
}

fn key(name: &str, part: &str) -> String {
    format!("{COMPONENT_PREFIX}{name}.{part}")
}

impl View for RawTensor {
    fn dtype(&self) -> Dtype {
        self.dtype
    }

    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn data(&self) -> Cow<'_, [u8]> {
        Cow::Borrowed(&self.data)
    }

    fn data_len(&self) -> usize {
        self.data.len()
    }
}

fn layout(shape: &[usize], kind: Kind) -> [u64; 4] {
    [
        shape[0] as u64,
        shape[1] as u64,
        shape.len() as u64,
        if kind == Kind::W4 { 4 } else { 8 },
    ]
}

fn pack_parts(
    parts: (Bytes, Vec<f32>, Vec<i32>),
    shape: &[usize],
    kind: Kind,
) -> [(&'static str, RawTensor); 4] {
    let (codes, scales, correction) = parts;
    let n = scales.len();
    [
        (
            "codes",
            RawTensor {
                shape: vec![codes.len()],
                data: codes,
                dtype: Dtype::U8,
            },
        ),
        (
            "scales",
            RawTensor {
                shape: vec![n],
                data: Bytes::from(
                    scales
                        .into_iter()
                        .flat_map(f32::to_le_bytes)
                        .collect::<Vec<_>>(),
                ),
                dtype: Dtype::F32,
            },
        ),
        (
            "correction",
            RawTensor {
                shape: vec![n],
                data: Bytes::from(
                    correction
                        .into_iter()
                        .flat_map(i32::to_le_bytes)
                        .collect::<Vec<_>>(),
                ),
                dtype: Dtype::I32,
            },
        ),
        // Independent logical dimensions catch manifest edits that do not
        // change the padded tile sizes (e.g. K=768 edited to K=767).
        (
            "layout",
            RawTensor {
                shape: vec![4],
                data: Bytes::from(
                    layout(shape, kind)
                        .into_iter()
                        .flat_map(u64::to_le_bytes)
                        .collect::<Vec<_>>(),
                ),
                dtype: Dtype::U64,
            },
        ),
    ]
}

const REQUIRED_ASSETS: &[&str] = &[
    "config.json",
    "processor_config.json",
    "tokenizer.json",
    "alignment_tokenizer/tokenizer.json",
];

const OPTIONAL_ASSETS: &[&str] = &[
    "generation_config.json",
    "chat_template.jinja",
    "preprocessor_config.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "alignment_tokenizer/tokenizer_config.json",
    "alignment_tokenizer/special_tokens_map.json",
    "README.md",
    "LICENSE",
];

/// Build an independent packed checkpoint from original floating-point
/// weights. The destination must not already exist. This never rewrites the
/// official checkpoint.
pub fn pack_cpu_checkpoint(
    source: &Path,
    destination: &Path,
    profile: CpuQuantization,
) -> Result<PackSummary> {
    build(source, destination, profile).map_err(CohereAsrError::weights)
}

fn build(
    source: &Path,
    destination: &Path,
    profile: CpuQuantization,
) -> anyhow::Result<PackSummary> {
    ensure!(
        !crate::weights::has_packed_manifest(source)?,
        "source is already a packed checkpoint"
    );
    ensure!(
        !destination.exists(),
        "destination already exists: {}",
        destination.display()
    );
    for asset in REQUIRED_ASSETS {
        ensure!(
            source.join(asset).is_file(),
            "source checkpoint lacks {asset}"
        );
    }
    let cfg = crate::CohereAsrConfig::load(source)?;
    let plan = QuantPlan::for_config(profile, &cfg);
    let store = WeightStore::load_for_model(source, Some(&cfg))?;
    let mut tensors = HashMap::new();
    let mut manifest = Manifest {
        version: FORMAT_VERSION,
        profile,
        plan,
        matrices: BTreeMap::new(),
    };
    let mut summary = PackSummary {
        native_encoder_prefix: plan.native_prefix,
        ..Default::default()
    };
    for name in store.names() {
        ensure!(
            !name.starts_with(COMPONENT_PREFIX),
            "reserved packed tensor prefix: {name}"
        );
        let t = store.get(name)?;
        let canonical = canonical_name(name);
        summary.original_tensor_bytes += t.data.len() as u64;
        let role = plan.kind(profile, &canonical);
        let Some(kind) = role else {
            summary.untouched_tensor_bytes += t.data.len() as u64;
            tensors.insert(name.clone(), t.clone());
            continue;
        };
        let (rows, cols) =
            dimensions(&t.shape).ok_or_else(|| anyhow!("invalid projection shape for {name}"))?;
        ensure!(
            matches!(t.dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32),
            "pack floating-point checkpoints, not unsupported tensor {name}"
        );
        let values = t.to_f32_vec()?;
        let packed = PackedMatrix::pack(&values, rows, cols, kind)?;
        let (data, scales, correction) = packed.into_stored();
        summary.statistics_bytes += ((scales.len() + correction.len()) * 4 + 32) as u64;
        if kind == Kind::W4 {
            summary.w4_matrices += 1;
            summary.w4_elements += t.numel() as u64;
            summary.w4_code_bytes += data.len() as u64;
        } else {
            summary.w8_matrices += 1;
            summary.w8_elements += t.numel() as u64;
            summary.w8_code_bytes += data.len() as u64;
        }
        for (part, t) in pack_parts((data, scales, correction), &t.shape, kind) {
            tensors.insert(key(&canonical, part), t);
        }
        manifest.matrices.insert(
            canonical,
            MatrixSpec {
                shape: t.shape.clone(),
                kind,
            },
        );
    }
    ensure!(
        !manifest.matrices.is_empty(),
        "no eligible projection weights"
    );
    if profile != CpuQuantization::W8 {
        ensure!(
            summary.w4_elements > 0,
            "no W4 projection weights; use explicit W8 if intended"
        );
    }
    summary.stored_tensor_bytes = summary.w4_code_bytes
        + summary.w8_code_bytes
        + summary.statistics_bytes
        + summary.untouched_tensor_bytes;

    // Exclusive directory creation guards races, including a symlink created
    // after the checked precondition. Nothing in the source is rewritten.
    fs::create_dir(destination).with_context(|| format!("create {}", destination.display()))?;
    fs::create_dir(destination.join("alignment_tokenizer"))?;
    for asset in REQUIRED_ASSETS.iter().chain(OPTIONAL_ASSETS) {
        let path = source.join(asset);
        if path.is_file() {
            fs::copy(path, destination.join(asset))?;
        }
    }
    // safetensors serializes metadata as a randomly ordered HashMap. Keep
    // one key and put the profile in the ordered manifest, so recompiling
    // the same checkpoint with the same packer gives reproducible bytes.
    let metadata = Some(HashMap::from([(
        "format".into(),
        "cohere-packed-v2".into(),
    )]));
    let data = destination.join("model.safetensors");
    serialize_to_file(tensors, &metadata, &data)?;
    summary.file_bytes = fs::metadata(data)?.len();
    // Marker is written last. A partial output cannot be mistaken for a
    // completed versioned packed checkpoint.
    fs::write(
        destination.join(MANIFEST),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    Ok(summary)
}

impl Manifest {
    pub(crate) fn check_profile(&self, expected: CpuQuantization) -> Result<()> {
        if self.profile != expected {
            return Err(CohereAsrError::InvalidOptions(format!(
                "packed checkpoint needs profile {}, not {}; omit the override to auto-detect",
                self.profile.label(),
                expected.label()
            )));
        }
        Ok(())
    }
}

pub(crate) fn read_manifest(
    dir: &Path,
    store: &WeightStore,
    config: Option<&crate::CohereAsrConfig>,
) -> Result<Manifest> {
    let path = dir.join(MANIFEST);
    let validate = || -> anyhow::Result<Manifest> {
        // A Nano/2B manifest has only a few hundred projection names.
        let meta = fs::metadata(&path)?;
        ensure!(
            meta.is_file() && meta.len() <= 1024 * 1024,
            "invalid or oversized packed manifest"
        );
        // Read version before V2-only fields. A V1 descriptor had no
        // plan; "missing field plan" gives no usable migration advice.
        #[derive(Deserialize)]
        struct Header {
            version: u32,
        }
        let data = fs::read(&path)?;
        let header: Header = serde_json::from_slice(&data)?;
        ensure!(
            header.version == FORMAT_VERSION,
            "unsupported packed version {}; run pack-model on the original floating-point checkpoint",
            header.version
        );
        let manifest: Manifest = serde_json::from_slice(&data)?;
        let profile = manifest.profile;
        let owned;
        let cfg = match config {
            Some(cfg) => cfg,
            None => {
                owned = crate::CohereAsrConfig::load(dir)?;
                &owned
            }
        };
        ensure!(
            manifest.plan == QuantPlan::for_config(profile, cfg),
            "packed layer policy does not match model configuration"
        );
        ensure!(!manifest.matrices.is_empty(), "empty packed matrix table");
        ensure!(
            profile == CpuQuantization::W8
                || manifest.matrices.values().any(|m| m.kind == Kind::W4),
            "missing W4 projections"
        );
        for (name, spec) in &manifest.matrices {
            ensure!(
                dimensions(&spec.shape).is_some()
                    && manifest.plan.kind(profile, name) == Some(spec.kind),
                "invalid packed dimensions or role {name}"
            );
            // Validate all metadata even for a partial (ASR-only/alignment-only)
            // load. Payload pages remain lazily mapped until actually used.
            matrix_parts(store, name, spec)?;
        }
        let mut components = 0;
        for name in store.names() {
            if name.starts_with(COMPONENT_PREFIX) {
                components += 1;
            } else {
                ensure!(
                    manifest.plan.kind(profile, &canonical_name(name)).is_none(),
                    "packed checkpoint contains an unexpected native projection {name}"
                );
            }
        }
        ensure!(
            components == 4 * manifest.matrices.len(),
            "unexpected packed tensor inventory"
        );
        Ok(manifest)
    };
    validate().map_err(|e| CohereAsrError::weights(anyhow!("invalid {MANIFEST}: {e:#}")))
}

fn matrix_parts<'a>(
    store: &'a WeightStore,
    name: &str,
    spec: &MatrixSpec,
) -> anyhow::Result<(&'a RawTensor, &'a RawTensor, &'a RawTensor)> {
    let (rows, cols) =
        dimensions(&spec.shape).ok_or_else(|| anyhow!("invalid matrix shape: {name}"))?;
    let (_, side, size) = PackedMatrix::storage_sizes(rows, cols, spec.kind)?;
    let desc = store.get(&key(name, "layout"))?;
    ensure!(
        desc.dtype == Dtype::U64
            && desc.shape == [4]
            && desc.data.len() == 32
            && desc
                .data
                .as_chunks::<8>()
                .0
                .iter()
                .copied()
                .map(u64::from_le_bytes)
                .eq(layout(&spec.shape, spec.kind)),
        "packed layout does not match the manifest for {name}"
    );
    let w = store.get(&key(name, "codes"))?;
    let s = store.get(&key(name, "scales"))?;
    let b = store.get(&key(name, "correction"))?;
    ensure!(
        w.dtype == Dtype::U8
            && w.shape == [w.data.len()]
            && s.dtype == Dtype::F32
            && b.dtype == Dtype::I32
            && s.shape == b.shape
            && s.shape == [s.data.len() / 4]
            && s.data.len() % 4 == 0
            && b.data.len() == s.data.len(),
        "invalid packed tensors for {name}"
    );
    ensure!(
        s.shape == [side] && w.shape == [size],
        "invalid grouped tensor lengths for {name}"
    );
    Ok((w, s, b))
}

pub(crate) fn load_matrix(store: &WeightStore, name: &str) -> Result<Option<PackedMatrix>> {
    let Some(manifest) = store.packed_manifest.as_ref() else {
        return Ok(None);
    };
    let Some(spec) = manifest.matrices.get(name) else {
        return Ok(None);
    };
    let parse = || -> anyhow::Result<PackedMatrix> {
        let (n, k) = dimensions(&spec.shape).ok_or_else(|| anyhow!("bad packed shape {name}"))?;
        let (w, s, b) = matrix_parts(store, name, spec)?;
        let scales = s
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        let offset = b
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(i32::from_le_bytes)
            .collect();
        let matrix = PackedMatrix::from_stored(n, k, spec.kind, w.data.clone(), scales, offset)?;
        match store.cpu_quantization {
            Some((options, _)) => matrix.with_kernel(options.kernel),
            None => Ok(matrix),
        }
    };
    parse().map(Some).map_err(CohereAsrError::weights)
}

/// Logical dimensions of a native or packed projection. A packed bundle
/// intentionally has no additional full-precision tensor under this name.
#[cfg(feature = "gpu-quant")]
pub(crate) fn gpu_shape<'s>(store: &'s WeightStore, name: &str) -> Result<&'s [usize]> {
    if let Some(manifest) = &store.packed_manifest
        && let Some(spec) = manifest.matrices.get(name)
    {
        return Ok(&spec.shape);
    }
    Ok(&store.get(name)?.shape)
}

#[cfg(feature = "gpu-quant")]
type DeviceParts = (Vec<Bytes>, Option<Vec<Bytes>>);

/// Keep codes in their original interleaved layout. FP32 scales are shared
/// between CPU and GPU; signed A8 on the GPU needs no correction buffer.
#[cfg(feature = "gpu-quant")]
pub(crate) fn gpu_parts(store: &WeightStore, names: &[String]) -> Result<Option<DeviceParts>> {
    let Some(manifest) = &store.packed_manifest else {
        return Ok(None);
    };
    if !names
        .iter()
        .any(|n| manifest.plan.kind(manifest.profile, n).is_some())
    {
        return Ok(None);
    }
    let mut parts = Vec::with_capacity(names.len());
    for name in names {
        let matrix = load_matrix(store, name)?.ok_or_else(|| {
            CohereAsrError::weights(anyhow!("absent packed GPU projection: {name}"))
        })?;
        let spec = &manifest.matrices[name];
        parts.push((spec.kind, matrix));
    }
    join_for_gpu(parts)
        .map(Some)
        .map_err(CohereAsrError::weights)
}

/// Fused QKV and gate/up keep a single allocation. If any component except
/// the last ends in a partial tile, close the gaps by copying packed quads
/// between lanes. No K dimension or input weights are expanded here.
#[cfg(feature = "gpu-quant")]
fn join_for_gpu(parts: Vec<(Kind, PackedMatrix)>) -> anyhow::Result<DeviceParts> {
    const TILE: usize = crate::quant_cpu::OUT_TILE;
    const GROUP: usize = crate::quant_cpu::GROUP;
    const QUADS: usize = GROUP / crate::quant_cpu::QUAD;
    let (kind, first) = parts
        .first()
        .ok_or_else(|| anyhow!("empty fused projection"))?;
    let width = if *kind == Kind::W4 { 2 } else { 4 };
    let groups = first.cols().div_ceil(GROUP);
    ensure!(
        parts
            .iter()
            .all(|(k, m)| k == kind && m.cols() == first.cols()),
        "incompatible fused packed projection"
    );
    let aligned = parts
        .iter()
        .take(parts.len() - 1)
        .all(|(_, p)| p.rows().is_multiple_of(TILE));
    if aligned {
        let (codes, scales) = parts
            .into_iter()
            .map(|(_, p)| {
                let (w, s, _) = p.into_stored();
                (w, Bytes::copy_from_slice(bytemuck::cast_slice(&s)))
            })
            .unzip();
        return Ok((codes, Some(scales)));
    }
    let rows = parts
        .iter()
        .try_fold(0usize, |r, (_, p)| r.checked_add(p.rows()))
        .ok_or_else(|| anyhow!("fused row overflow"))?;
    let count = rows
        .div_ceil(TILE)
        .checked_mul(TILE)
        .and_then(|x| x.checked_mul(groups))
        .ok_or_else(|| anyhow!("fused scale overflow"))?;
    let mut codes = vec![
        0u8;
        count
            .checked_mul(QUADS * width)
            .ok_or_else(|| anyhow!("fused weights overflow"))?
    ];
    let mut scales = vec![1.0f32; count];
    let mut row_base = 0;
    for (_, p) in parts {
        let rows = p.rows();
        let (w, s, _) = p.into_stored();
        for row in 0..rows {
            let dest = row + row_base;
            for g in 0..groups {
                let src_group = (row / TILE) * groups + g;
                let dst_group = (dest / TILE) * groups + g;
                scales[dst_group * TILE + dest % TILE] = s[src_group * TILE + row % TILE];
                for q in 0..QUADS {
                    let src = ((src_group * QUADS + q) * TILE + row % TILE) * width;
                    let dst = ((dst_group * QUADS + q) * TILE + dest % TILE) * width;
                    codes[dst..dst + width].copy_from_slice(&w[src..src + width]);
                }
            }
        }
        row_base += rows;
    }
    Ok((
        vec![Bytes::from(codes)],
        Some(vec![Bytes::copy_from_slice(bytemuck::cast_slice(&scales))]),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(feature = "gpu-quant")]
    fn fused_device_tiles_match_one_shot_packing_for_ragged_rows() {
        for kind in [Kind::W4, Kind::W8] {
            let make = |i: usize| (((i * 29) % 539) as f32 - 220.0) * 0.005;
            let w: Vec<_> = (0..40 * 73).map(make).collect();
            let (expect, scales, _) = PackedMatrix::pack(&w, 40, 73, kind).unwrap().into_stored();
            for sizes in [[11, 17, 12], [16, 16, 8]] {
                let mut off = 0;
                let parts = sizes
                    .into_iter()
                    .map(|n| {
                        let m = PackedMatrix::pack(&w[off..off + n * 73], n, 73, kind).unwrap();
                        off += n * 73;
                        (kind, m)
                    })
                    .collect();
                let (got, s) = join_for_gpu(parts).unwrap();
                assert_eq!(got.concat(), expect.as_ref());
                assert_eq!(s.unwrap().concat(), bytemuck::cast_slice::<_, u8>(&scales));
            }
        }
    }

    #[test]
    fn persisted_bundle_keeps_original_heads_and_reloads_packed_data() {
        let root = std::env::temp_dir().join(format!(
            "ct-cpu-pack-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
        ));
        let source = root.join("before");
        let dest = root.join("persisted");
        fs::create_dir_all(source.join("alignment_tokenizer")).unwrap();
        for asset in REQUIRED_ASSETS {
            fs::write(source.join(asset), "{}").unwrap();
        }
        let layer = "model.encoder.layers.10.feed_forward1.gate_proj.weight";
        let head = "aux_ctc.boundary_head.enc_proj.weight";
        let float_data: Vec<f32> = (0..65 * 19)
            .map(|i| ((i * 73 % 129) as f32 - 64.0) * 0.02)
            .collect();
        let raw_weight = RawTensor {
            data: Bytes::from(
                float_data
                    .iter()
                    .copied()
                    .flat_map(f32::to_le_bytes)
                    .collect::<Vec<_>>(),
            ),
            shape: vec![19, 65],
            dtype: Dtype::F32,
        };
        let raw_head = RawTensor {
            dtype: Dtype::BF16,
            data: Bytes::from_static(&[0, 62, 16, 63]),
            shape: vec![1, 2],
        };
        serialize_to_file(
            [(layer, raw_weight), (head, raw_head.clone())],
            &None,
            &source.join("model.safetensors"),
        )
        .unwrap();
        let mode = CpuQuantization::MixedW4W8;
        let info = pack_cpu_checkpoint(&source, &dest, mode).unwrap();
        assert_eq!(info.w4_elements, 19 * 65);
        assert_eq!(info.w4_matrices, 1);
        assert_eq!(info.untouched_tensor_bytes, 4);
        assert!(pack_cpu_checkpoint(&source, &dest, mode).is_err());
        let duplicate = root.join("duplicate");
        pack_cpu_checkpoint(&source, &duplicate, mode).unwrap();
        for file in [MANIFEST, "model.safetensors"] {
            assert_eq!(
                fs::read(dest.join(file)).unwrap(),
                fs::read(duplicate.join(file)).unwrap()
            );
        }
        let mut store = WeightStore::load(&dest).unwrap();
        let manifest = store
            .packed_manifest
            .as_ref()
            .expect("detected packed checkpoint");
        assert!(manifest.check_profile(CpuQuantization::W8).is_err());
        assert_eq!(manifest.profile, mode);
        assert!(
            WeightStore::load(&source)
                .unwrap()
                .packed_manifest
                .is_none()
        );
        let w8 = root.join("not-a-model-name");
        pack_cpu_checkpoint(&source, &w8, CpuQuantization::W8).unwrap();
        let w8_store = WeightStore::load(&w8).unwrap();
        assert_eq!(
            w8_store.packed_manifest.as_ref().unwrap().profile,
            CpuQuantization::W8
        );
        assert!(load_matrix(&w8_store, layer).unwrap().is_some());
        drop(w8_store);
        let saved = store
            .get("alignment_head.projector.encoder_projection.weight")
            .unwrap();
        assert_eq!(raw_head.dtype, saved.dtype);
        assert_eq!(raw_head.data, saved.data);
        let marker = dest.join(MANIFEST);
        let valid = fs::read(&marker).unwrap();
        fs::write(
            &marker,
            br#"{"version":1,"profile":"mixed-w4w8","matrices":{}}"#,
        )
        .unwrap();
        let error = WeightStore::load(&dest).err().unwrap().to_string();
        assert!(error.contains("run pack-model"));
        let mut bad: serde_json::Value = serde_json::from_slice(&valid).unwrap();
        bad["plan"]["native_prefix"] = 0.into();
        fs::write(&marker, serde_json::to_vec(&bad).unwrap()).unwrap();
        assert!(WeightStore::load(&dest).is_err());
        fs::remove_file(&marker).unwrap();
        assert!(
            WeightStore::load(&dest)
                .err()
                .unwrap()
                .to_string()
                .contains(MANIFEST)
        );
        for mutation in ["profile", "shape", "missing", "extra"] {
            let mut changed: serde_json::Value = serde_json::from_slice(&valid).unwrap();
            match mutation {
                "profile" => changed["profile"] = "w8".into(),
                "shape" => changed["matrices"][layer]["shape"][1] = 66.into(),
                "missing" => changed["matrices"] = serde_json::json!({}),
                "extra" => {
                    changed["matrices"]["model.encoder.layers.10.feed_forward2.gate_proj.weight"] =
                        changed["matrices"][layer].clone();
                }
                _ => unreachable!(),
            }
            fs::write(&marker, serde_json::to_vec(&changed).unwrap()).unwrap();
            assert!(WeightStore::load(&dest).is_err(), "accepted {mutation}");
        }
        fs::write(source.join(MANIFEST), &valid).unwrap();
        assert!(WeightStore::load(&source).is_err());
        fs::write(&marker, &valid).unwrap();
        let disk = load_matrix(&store, layer).unwrap().unwrap();
        let memory = PackedMatrix::pack(&float_data, 19, 65, Kind::W4).unwrap();
        let x = vec![0.42; 65];
        let (mut from_disk, mut from_memory) = (vec![0.; 19], vec![0.; 19]);
        disk.linear_with(&x, 1, &mut from_disk, None, 0.0, 1.0);
        memory.linear_with(&x, 1, &mut from_memory, None, 0.0, 1.0);
        assert_eq!(from_disk, from_memory);
        // K=65 and K=66 both pad to 128; matching buffer lengths alone
        // must never accept a malformed logical shape.
        store
            .packed_manifest
            .as_mut()
            .unwrap()
            .matrices
            .get_mut(layer)
            .unwrap()
            .shape[1] = 66;
        assert!(load_matrix(&store, layer).is_err());
        drop(store);
        drop(disk);
        fs::remove_dir_all(root).unwrap();
    }
}
