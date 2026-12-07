//! Reader for the Python reference dumps that `ct-verify layers` and the
//! numerical tests compare against: one `tensors.bin` of `f32` little-endian
//! data plus an `index.json` of `name -> {offset, shape}`.
//!
//! A dump is produced by `tools/reference_dump.py` from the `transformers`
//! model in `float32` on CPU.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde_json::Value;

/// One named reference tensor.
#[derive(Clone, Debug)]
pub struct Tensor {
    pub data: Vec<f32>,
    pub shape: Vec<usize>,
}

impl Tensor {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

/// How far two tensors are apart.
#[derive(Clone, Copy, Debug)]
pub struct Diff {
    pub max_abs: f32,
    pub mean_abs: f32,
    pub cosine: f64,
    /// `max_abs` over the reference tensor's largest magnitude: the number that
    /// decides whether a deep stack's `f32` accumulation noise is acceptable.
    pub max_rel: f32,
    /// The largest magnitude in the reference tensor.
    pub scale: f32,
}

impl std::fmt::Display for Diff {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "max_abs={:.3e} max_rel={:.3e} mean_abs={:.3e} cosine={:.8}",
            self.max_abs, self.max_rel, self.mean_abs, self.cosine
        )
    }
}

/// Every tensor of one reference dump plus its decode metadata.
pub struct Reference {
    tensors: HashMap<String, Tensor>,
    meta: Value,
}

impl Reference {
    /// The dump directory: `$COHERE_ASR_REF_DIR/<tag>`, defaulting to
    /// `D:/cohere-transcribe-wgpu/.tmp/ref`.
    pub fn root() -> PathBuf {
        std::env::var_os("COHERE_ASR_REF_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("D:/cohere-transcribe-wgpu/.tmp/ref"))
    }

    /// The 450M checkpoint's dumps: `<root>/nano/<tag>`.
    pub fn nano_dir(tag: &str) -> PathBuf {
        Self::root().join("nano").join(tag)
    }

    /// The 2B checkpoint's dumps: `<root>/2b/<tag>`.
    pub fn two_b_dir(tag: &str) -> PathBuf {
        Self::root().join("2b").join(tag)
    }

    /// Load the directory `dir`; `None` when it has not been generated.
    pub fn load(dir: &std::path::Path) -> Option<Self> {
        if !dir.join("tensors.bin").is_file() {
            eprintln!(
                "skipping: no reference dump at {} (run tools/reference_dump.py)",
                dir.display()
            );
            return None;
        }
        Some(Self::from_dir(dir).expect("reference dump"))
    }

    pub fn from_dir(dir: &Path) -> anyhow::Result<Self> {
        let index: HashMap<String, Value> =
            serde_json::from_str(&std::fs::read_to_string(dir.join("index.json"))?)?;
        let bytes = std::fs::read(dir.join("tensors.bin"))?;
        let mut tensors = HashMap::with_capacity(index.len());
        for (name, entry) in index {
            let offset = entry["offset"].as_u64().unwrap_or(0) as usize;
            let shape: Vec<usize> = entry["shape"]
                .as_array()
                .map(|values| {
                    values
                        .iter()
                        .map(|v| v.as_u64().unwrap_or(0) as usize)
                        .collect()
                })
                .unwrap_or_default();
            let numel: usize = shape.iter().product();
            let (words, _) = bytes[offset..offset + numel * 4].as_chunks::<4>();
            let data = words
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            tensors.insert(name, Tensor { data, shape });
        }
        let meta = serde_json::from_str(&std::fs::read_to_string(dir.join("meta.json"))?)?;
        Ok(Self { tensors, meta })
    }

    pub fn get(&self, name: &str) -> &Tensor {
        self.tensors
            .get(name)
            .unwrap_or_else(|| panic!("reference has no tensor {name}"))
    }

    pub fn meta(&self) -> &Value {
        &self.meta
    }

    /// The metadata field `results.<name>`.
    pub fn result(&self, name: &str) -> &Value {
        &self.meta["results"][name]
    }

    /// The WAV the dump was made from.
    pub fn wav(&self) -> String {
        self.meta["wav"].as_str().unwrap_or("").to_string()
    }

    /// Language code, `None` for auto detection.
    pub fn language(&self) -> Option<String> {
        self.meta["language"].as_str().map(str::to_string)
    }

    pub fn mask_sum(&self) -> usize {
        self.meta["mask_sum"].as_u64().unwrap_or(0) as usize
    }

    /// The dump's `input_features` trimmed to its valid frames.
    pub fn features(&self) -> (Vec<f32>, usize) {
        let tensor = self.get("input_features");
        let rows = self.mask_sum();
        let bins = *tensor.shape.last().unwrap();
        (tensor.data[..rows * bins].to_vec(), rows)
    }

    pub fn diff(&self, name: &str, actual: &[f32]) -> Diff {
        diff(&self.get(name).data, actual)
    }
}

/// `diff` against a flat reference slice.
pub fn diff(expected: &[f32], actual: &[f32]) -> Diff {
    assert_eq!(
        expected.len(),
        actual.len(),
        "tensor length mismatch: {} vs {}",
        expected.len(),
        actual.len()
    );
    let mut max_abs = 0.0f32;
    let mut sum_abs = 0.0f64;
    let mut dot = 0.0f64;
    let mut norm_e = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut scale = 0.0f32;
    for (e, a) in expected.iter().zip(actual) {
        let e = f64::from(*e);
        let a = f64::from(*a);
        let delta = (e - a).abs();
        max_abs = max_abs.max(delta as f32);
        scale = scale.max(e.abs() as f32);
        sum_abs += delta;
        dot += e * a;
        norm_e += e * e;
        norm_a += a * a;
    }
    Diff {
        max_abs,
        mean_abs: (sum_abs / expected.len().max(1) as f64) as f32,
        cosine: dot / (norm_e.sqrt() * norm_a.sqrt()).max(1e-30),
        max_rel: max_abs / scale.max(1e-6),
        scale,
    }
}

/// Assert a tensor matches within `tolerance`, naming the tensor on failure.
#[track_caller]
pub fn assert_close(reference: &Reference, name: &str, actual: &[f32], tolerance: f32) -> Diff {
    let diff = reference.diff(name, actual);
    eprintln!("{name}: {diff}");
    assert!(
        diff.max_abs <= tolerance,
        "{name} is off by {} (tolerance {tolerance:.1e})",
        diff.max_abs
    );
    diff
}
