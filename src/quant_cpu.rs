//! Opt-in CPU kernels for native and persisted group-quantized weights.
//!
//! Each input group has its own FP32 scale. A dot product uses an A8 row and
//! W8 or W4 weights; integer sums are corrected for the unsigned A8 storage
//! before the two scales are applied. W4 uses an orthonormal Walsh-Hadamard
//! transform on each group of both operands (including any padded tail).
//! Orthogonality preserves the unquantized dot product. No imported weights,
//! codebooks, or third-party quantized container are needed.

use anyhow::{anyhow, ensure};
use bytes::Bytes;
use rayon::prelude::*;

pub(crate) const GROUP: usize = 64;
pub(crate) const OUT_TILE: usize = 16;
pub(crate) const QUAD: usize = 4;
const A_OFFSET: i32 = 128;

/// Weight policy shared by the CPU kernels and the optional GPU path.
/// Floating-point checkpoints remain the default.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum CpuQuantization {
    /// Grouped W8 with dynamic activation quantization.
    #[serde(rename = "w8")]
    W8,
    /// Rotated W4 in the encoder's dense attention/FFN blocks, W8 for
    /// selected remaining dense projections. Alignment weights stay native.
    #[serde(rename = "mixed-w4w8")]
    MixedW4W8,
    /// Keep every block through both alignment taps at original precision.
    /// Only the remaining encoder blocks and decoder use mixed W4/W8.
    /// Exact comparisons require the same text, input, original and backend.
    #[serde(rename = "native-timing")]
    NativeTiming,
}

impl CpuQuantization {
    pub fn label(self) -> &'static str {
        match self {
            Self::W8 => "w8",
            Self::MixedW4W8 => "mixed-w4w8",
            Self::NativeTiming => "native-timing",
        }
    }

    /// Restrict compression to the backbone. Leave the acoustic front end,
    /// encoder-decoder bridge, every auxiliary head, norm, non-pointwise
    /// convolution and bias at checkpoint precision. Early acoustic errors
    /// propagate to both the timing heads and every subsequent layer.
    pub(crate) fn weight_kind(self, name: &str) -> Option<Kind> {
        let encoder = name.strip_prefix("model.encoder.layers.");
        let decoder = name.strip_prefix("model.decoder.layers.");
        let block_path = |name: &str, suffix: &str| {
            name.split_once('.')
                .is_some_and(|(index, rest)| index.parse::<usize>().is_ok() && rest == suffix)
        };
        let projections = ["q_proj", "k_proj", "v_proj", "o_proj"];
        let ffn = ["gate_proj", "up_proj", "down_proj"];
        let attention = |name: &str, prefix: &str| {
            projections
                .iter()
                .any(|p| block_path(name, &format!("{prefix}.{p}.weight")))
        };
        let mlp = |name: &str, prefix: &str| {
            ffn.iter()
                .any(|p| block_path(name, &format!("{prefix}.{p}.weight")))
        };
        if encoder.is_some_and(|n| {
            attention(n, "self_attn") || mlp(n, "feed_forward1") || mlp(n, "feed_forward2")
        }) {
            Some(if self != Self::W8 { Kind::W4 } else { Kind::W8 })
        } else if encoder.is_some_and(|n| {
            block_path(n, "conv.pointwise_conv1.weight")
                || block_path(n, "conv.pointwise_conv2.weight")
        }) || decoder.is_some_and(|n| {
            attention(n, "self_attn") || attention(n, "encoder_attn") || mlp(n, "mlp")
        }) || name == "model.decoder.embed_tokens.weight"
        {
            Some(Kind::W8)
        } else {
            None
        }
    }
}

/// Derived from the actual encoder taps. This is part of the checkpoint:
/// the disk packer, the CPU-on-load packer, and the GPU all consult one plan.
/// Full-precision blocks are retained in place, never kept as an extra model.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct QuantPlan {
    pub(crate) native_prefix: usize,
    pub(crate) ctc_prefix: usize,
}

impl QuantPlan {
    pub(crate) fn for_config(profile: CpuQuantization, cfg: &crate::CohereAsrConfig) -> Self {
        let taps = &cfg.alignment_head_config;
        let ctc_prefix = taps.word_timestamp_layer + 1;
        let native_prefix = match profile {
            CpuQuantization::NativeTiming => ctc_prefix.max(taps.word_boundary_layer + 1),
            // Preserve the first two acoustic blocks. On low-level speech
            // onset quantizing this stem can move a forced word to silence,
            // even when later projections run at higher precision.
            CpuQuantization::W8 | CpuQuantization::MixedW4W8 => ctc_prefix.min(2),
        };
        Self {
            native_prefix,
            ctc_prefix,
        }
    }

    pub(crate) fn kind(self, profile: CpuQuantization, name: &str) -> Option<Kind> {
        let kind = profile.weight_kind(name)?;
        if let Some(path) = name.strip_prefix("model.encoder.layers.") {
            let (layer, _) = path.split_once('.')?;
            let index = layer.parse::<usize>().ok()?;
            if index < self.native_prefix {
                return None;
            }
            // Early acoustic errors affect the entire encoder, and the CTC
            // Viterbi path can jump to another word even with identical text.
            if index < self.ctc_prefix {
                return Some(Kind::W8);
            }
        }
        Some(kind)
    }
}

/// Which implementation of the same packed arithmetic to run. Automatic
/// selection never widens a resident model back to BF16 or changes backends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuQuantKernel {
    /// Reference implementation for every Rust target. Intended for
    /// compatibility and verification rather than throughput.
    Portable,
    /// Non-saturating 256-bit byte dot products on x86-64.
    Avx2,
    /// 512-bit VNNI integer dot products on x86-64.
    Avx512Vnni,
}

impl CpuQuantKernel {
    pub fn label(self) -> &'static str {
        match self {
            Self::Portable => "portable",
            Self::Avx2 => "avx2",
            Self::Avx512Vnni => "avx512-vnni",
        }
    }

    pub fn available(self) -> bool {
        match self {
            Self::Portable => true,
            Self::Avx2 => avx2_available(),
            Self::Avx512Vnni => fast_available(),
        }
    }

    fn choose(vnni: bool, avx2: bool) -> Self {
        if vnni {
            Self::Avx512Vnni
        } else if avx2 {
            Self::Avx2
        } else {
            Self::Portable
        }
    }
}

impl Default for CpuQuantKernel {
    fn default() -> Self {
        Self::choose(fast_available(), avx2_available())
    }
}

/// Explicit options for compatibility testing or tuning. Passing just a
/// [CpuQuantization] to the loader selects the fastest supported kernel.
#[derive(Clone, Copy, Debug)]
pub struct CpuQuantOptions {
    pub profile: CpuQuantization,
    pub kernel: CpuQuantKernel,
}

impl From<CpuQuantization> for CpuQuantOptions {
    fn from(profile: CpuQuantization) -> Self {
        Self {
            profile,
            kernel: CpuQuantKernel::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Kind {
    W4,
    W8,
}

impl Kind {
    fn width(self) -> usize {
        if self == Self::W4 { 2 } else { 4 }
    }

    fn qmax(self) -> f32 {
        if self == Self::W4 { 7.0 } else { 127.0 }
    }
}

/// Layout: [16-output tile][64-input group][K quad][output row][packed quad].
#[derive(Clone, Debug)]
pub struct PackedMatrix {
    rows: usize,
    cols: usize,
    groups: usize,
    kind: Kind,
    kernel: CpuQuantKernel,
    weights: Bytes,
    scale: Vec<f32>,
    correction: Vec<i32>,
}

impl PackedMatrix {
    pub(crate) fn pack(
        input: &[f32],
        rows: usize,
        cols: usize,
        kind: Kind,
    ) -> anyhow::Result<Self> {
        ensure!(
            rows != 0 && cols != 0 && rows.checked_mul(cols) == Some(input.len()),
            "invalid packed matrix shape {rows}x{cols}"
        );
        // Check before transformation so non-finite data is never cast to integers.
        ensure!(
            input.par_iter().all(|x| x.is_finite()),
            "non-finite packed weight"
        );
        let tiles = rows.div_ceil(OUT_TILE);
        let groups = cols.div_ceil(GROUP);
        let width = kind.width();
        let group_bytes = (GROUP / QUAD) * OUT_TILE * width;
        let tile_bytes = groups
            .checked_mul(group_bytes)
            .ok_or_else(|| anyhow!("packed matrix size overflow"))?;
        let mut weights = vec![
            0;
            tiles
                .checked_mul(tile_bytes)
                .ok_or_else(|| anyhow!("packed matrix size overflow"))?
        ];
        let tile_scales = groups * OUT_TILE;
        let mut scale = vec![1.0; tiles * tile_scales];
        let mut correction = vec![0; tiles * tile_scales];

        weights
            .par_chunks_mut(tile_bytes)
            .zip(scale.par_chunks_mut(tile_scales))
            .zip(correction.par_chunks_mut(tile_scales))
            .enumerate()
            .for_each(|(tile, ((dst, scales), offsets))| {
                for lane in 0..OUT_TILE.min(rows - tile * OUT_TILE) {
                    let row = (tile * OUT_TILE + lane) * cols;
                    for g in 0..groups {
                        let start = g * GROUP;
                        let source = &input[row + start..row + cols.min(start + GROUP)];
                        let mut values = [0.0; GROUP];
                        values[..source.len()].copy_from_slice(source);
                        if kind == Kind::W4 {
                            rotate_group(&mut values);
                        }
                        let step = fit_weight_step(&values, kind);
                        let codes = values.map(|v| quant(v, step, kind.qmax()));
                        scales[g * OUT_TILE + lane] = step;
                        offsets[g * OUT_TILE + lane] =
                            -A_OFFSET * codes.iter().map(|&x| i32::from(x)).sum::<i32>();
                        for q in 0..GROUP / QUAD {
                            let at = g * group_bytes + (q * OUT_TILE + lane) * width;
                            let k = q * QUAD;
                            if kind == Kind::W4 {
                                dst[at] = nibble(codes[k]) | (nibble(codes[k + 1]) << 4);
                                dst[at + 1] = nibble(codes[k + 2]) | (nibble(codes[k + 3]) << 4);
                            } else {
                                for j in 0..QUAD {
                                    dst[at + j] = codes[k + j] as u8;
                                }
                            }
                        }
                    }
                }
            });
        Self::from_stored(rows, cols, kind, Bytes::from(weights), scale, correction)
    }

    pub(crate) fn storage_sizes(
        rows: usize,
        cols: usize,
        kind: Kind,
    ) -> anyhow::Result<(usize, usize, usize)> {
        ensure!(
            rows != 0 && cols != 0,
            "invalid packed matrix shape {rows}x{cols}"
        );
        let groups = cols.div_ceil(GROUP);
        let side = rows
            .div_ceil(OUT_TILE)
            .checked_mul(groups)
            .and_then(|n| n.checked_mul(OUT_TILE))
            .ok_or_else(|| anyhow!("packed shape overflow"))?;
        let weight_size = side
            .checked_mul((GROUP / QUAD) * kind.width())
            .ok_or_else(|| anyhow!("packed shape overflow"))?;
        Ok((groups, side, weight_size))
    }

    pub(crate) fn from_stored(
        rows: usize,
        cols: usize,
        kind: Kind,
        weights: Bytes,
        scale: Vec<f32>,
        correction: Vec<i32>,
    ) -> anyhow::Result<Self> {
        let (groups, side, weight_size) = Self::storage_sizes(rows, cols, kind)?;
        ensure!(
            weights.len() == weight_size && scale.len() == side && correction.len() == side,
            "invalid lengths for a {rows}x{cols} packed matrix"
        );
        ensure!(
            scale.iter().all(|s| s.is_finite() && *s > 0.0)
                && correction
                    .iter()
                    .all(|o| o.unsigned_abs() <= (A_OFFSET * GROUP as i32 * 127) as u32),
            "invalid packed scales or zero-point corrections"
        );
        Ok(Self {
            rows,
            cols,
            groups,
            kind,
            weights,
            scale,
            correction,
            kernel: CpuQuantKernel::default(),
        })
    }

    pub(crate) fn with_kernel(mut self, kernel: CpuQuantKernel) -> anyhow::Result<Self> {
        // All SIMD dispatch below relies on this gate and the private field.
        ensure!(
            kernel.available(),
            "CPU kernel {} not available",
            kernel.label()
        );
        self.kernel = kernel;
        Ok(self)
    }

    pub(crate) fn into_stored(self) -> (Bytes, Vec<f32>, Vec<i32>) {
        (self.weights, self.scale, self.correction)
    }

    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    pub(crate) fn cols(&self) -> usize {
        self.cols
    }

    #[inline]
    fn code(&self, tile_group: usize, lane: usize, k: usize) -> i32 {
        let width = self.kind.width();
        let at = (tile_group * (GROUP / QUAD) * OUT_TILE + (k / QUAD) * OUT_TILE + lane) * width;
        if self.kind == Kind::W4 {
            let x = (self.weights[at + (k % QUAD) / 2] >> ((k % 2) * 4)) & 15;
            i32::from((x as i8) << 4 >> 4)
        } else {
            i32::from(self.weights[at + k % QUAD] as i8)
        }
    }

    pub(crate) fn widen_row_into(&self, row: usize, output: &mut [f32]) {
        assert_eq!(output.len(), self.cols);
        assert!(row < self.rows);
        let lane = row % OUT_TILE;
        let tile = row / OUT_TILE;
        for (g, chunk) in output.chunks_mut(GROUP).enumerate() {
            let tg = tile * self.groups + g;
            let scale = self.scale[tg * OUT_TILE + lane];
            let mut values = std::array::from_fn(|k| self.code(tg, lane, k) as f32 * scale);
            if self.kind == Kind::W4 {
                rotate_group(&mut values);
            }
            chunk.copy_from_slice(&values[..chunk.len()]);
        }
    }

    pub(crate) fn linear_with(
        &self,
        x: &[f32],
        m: usize,
        out: &mut [f32],
        bias: Option<&[f32]>,
        dst_scale: f32,
        product_scale: f32,
    ) {
        assert_eq!(x.len(), m * self.cols);
        assert_eq!(out.len(), m * self.rows);
        let a = self.prepare(x);
        self.linear_prepared(&a, m, out, bias, dst_scale, product_scale);
    }

    pub(crate) fn kind(&self) -> Kind {
        self.kind
    }

    pub(crate) fn prepare(&self, x: &[f32]) -> Inputs {
        Inputs::pack(x, self.cols, self.groups, self.kind, self.kernel)
    }

    pub(crate) fn linear_prepared(
        &self,
        a: &Inputs,
        m: usize,
        out: &mut [f32],
        bias: Option<&[f32]>,
        dst_scale: f32,
        product_scale: f32,
    ) {
        assert_eq!((a.cols, a.kind), (self.cols, self.kind));
        assert_eq!(a.scale.len(), m * self.groups);
        assert_eq!(out.len(), m * self.rows);
        assert!(bias.is_none_or(|b| b.len() == self.rows));
        let ep = Epilogue {
            bias,
            dst_scale,
            product_scale,
        };
        #[cfg(target_arch = "x86_64")]
        match self.kernel {
            CpuQuantKernel::Avx512Vnni => {
                // Wider tiles give a large prefill more reuse of mmapped
                // weight lines, but small batches need enough parallel jobs.
                let wide =
                    self.kind == Kind::W8 && m >= rayon::current_num_threads().saturating_mul(24);
                if wide {
                    return self.apply_tiled::<12>(a, m, out, ep);
                }
                return self.apply_tiled::<8>(a, m, out, ep);
            }
            CpuQuantKernel::Avx2 => return self.apply_tiled::<4>(a, m, out, ep),
            CpuQuantKernel::Portable => {}
        }
        if self.kind == Kind::W4 {
            self.apply_portable::<true>(a, m, out, ep);
        } else {
            self.apply_portable::<false>(a, m, out, ep);
        }
    }

    /// Walk the same contiguous 16-output quads as the SIMD paths. Decode
    /// directly into integer accumulators instead of materializing an
    /// expanded matrix or indexing each output weight with a division.
    fn apply_portable<const W4: bool>(
        &self,
        a: &Inputs,
        m: usize,
        out: &mut [f32],
        ep: Epilogue<'_>,
    ) {
        let task = |i: usize, first: usize, y: &mut [f32]| {
            let width = if W4 { 2 } else { 4 };
            let quad_bytes = OUT_TILE * width;
            let group_bytes = quad_bytes * (GROUP / QUAD);
            for (index, target) in y.chunks_mut(OUT_TILE).enumerate() {
                let n = first + index;
                let mut sum = [0.0; OUT_TILE];
                for g in 0..self.groups {
                    let ag = i * self.groups + g;
                    let tg = n * self.groups + g;
                    let sg = tg * OUT_TILE;
                    let mut dot = [0_i32; OUT_TILE];
                    dot.copy_from_slice(&self.correction[sg..sg + OUT_TILE]);
                    let x = &a.bytes[ag * GROUP..(ag + 1) * GROUP];
                    let codes = &self.weights[tg * group_bytes..(tg + 1) * group_bytes];
                    for (q, w) in codes.chunks_exact(quad_bytes).enumerate() {
                        let [a0, a1, a2, a3] = std::array::from_fn(|k| i32::from(x[q * QUAD + k]));
                        if W4 {
                            for (acc, pair) in dot.iter_mut().zip(w.as_chunks::<2>().0) {
                                let low = |v: u8| i32::from((v as i8) << 4 >> 4);
                                let high = |v: u8| i32::from((v as i8) >> 4);
                                *acc += a0 * low(pair[0])
                                    + a1 * high(pair[0])
                                    + a2 * low(pair[1])
                                    + a3 * high(pair[1]);
                            }
                        } else {
                            for (acc, values) in dot.iter_mut().zip(w.as_chunks::<4>().0) {
                                *acc += a0 * i32::from(values[0] as i8)
                                    + a1 * i32::from(values[1] as i8)
                                    + a2 * i32::from(values[2] as i8)
                                    + a3 * i32::from(values[3] as i8);
                            }
                        }
                    }
                    for j in 0..OUT_TILE {
                        sum[j] += (dot[j] as f32) * (a.scale[ag] * self.scale[sg + j]);
                    }
                }
                for (j, t) in target.iter_mut().enumerate() {
                    ep.store(n * OUT_TILE + j, t, sum[j]);
                }
            }
        };
        if m == 1 {
            out.par_chunks_mut(OUT_TILE * 4)
                .enumerate()
                .for_each(|(n, y)| task(0, n * 4, y));
        } else {
            out.par_chunks_mut(self.rows)
                .enumerate()
                .for_each(|(i, y)| task(i, 0, y));
        }
    }

    #[cfg(test)]
    fn apply_scalar(&self, a: &Inputs, out: &mut [f32], ep: Epilogue<'_>) {
        out.par_chunks_mut(self.rows)
            .enumerate()
            .for_each(|(i, y)| {
                for (j, target) in y.iter_mut().enumerate() {
                    let lane = j % OUT_TILE;
                    let mut sum = 0.0;
                    for g in 0..self.groups {
                        let ag = i * self.groups + g;
                        let tg = (j / OUT_TILE) * self.groups + g;
                        let sg = tg * OUT_TILE + lane;
                        let mut dot = self.correction[sg];
                        for k in 0..GROUP {
                            dot += i32::from(a.bytes[ag * GROUP + k]) * self.code(tg, lane, k);
                        }
                        sum += (dot as f32) * (a.scale[ag] * self.scale[sg]);
                    }
                    ep.store(j, target, sum);
                }
            });
    }

    #[cfg(target_arch = "x86_64")]
    fn apply_tiled<const ROW_TILE: usize>(
        &self,
        a: &Inputs,
        m: usize,
        out: &mut [f32],
        ep: Epilogue<'_>,
    ) {
        if m == 1 {
            // Single-token calls expose parallelism along output rows.
            out.par_chunks_mut(OUT_TILE * 4)
                .enumerate()
                .for_each(|(task, rows)| {
                    for (index, chunk) in rows.chunks_mut(OUT_TILE).enumerate() {
                        self.tile::<1>(a, 0, task * 4 + index, &mut [chunk], 0, ep);
                    }
                });
            return;
        }

        // A shrinking wave of decoder lanes may fit in just one row tile.
        // Split N as well when M alone cannot occupy the Rayon pool.
        // Keep long prefills row-parallel and retain their wide tiles.
        let row_tiles = m.div_ceil(ROW_TILE);
        let workers = rayon::current_num_threads();
        let tiles = self.rows.div_ceil(OUT_TILE);
        let grain = if row_tiles >= workers {
            tiles
        } else {
            tiles.div_ceil((2 * workers).div_ceil(row_tiles))
        };
        out.par_chunks_mut(self.rows * ROW_TILE)
            .enumerate()
            .for_each(|(task, rows)| {
                let first = task * ROW_TILE;
                if rows.len() == self.rows * ROW_TILE {
                    let mut lanes = rows.chunks_exact_mut(self.rows);
                    self.columns::<ROW_TILE>(
                        a,
                        first,
                        0,
                        std::array::from_fn(|_| lanes.next().unwrap()),
                        grain,
                        ep,
                    );
                    return;
                }
                // Tail rows still share each weight load. In particular,
                // three active chunks no longer run three separate GEMVs.
                for (block, tail) in rows.chunks_mut(4 * self.rows).enumerate() {
                    let start = first + block * 4;
                    let mut lanes = tail.chunks_exact_mut(self.rows);
                    macro_rules! run {
                        ($count:literal) => {
                            self.columns::<$count>(
                                a,
                                start,
                                0,
                                std::array::from_fn(|_| lanes.next().unwrap()),
                                grain,
                                ep,
                            )
                        };
                    }
                    match lanes.len() {
                        1 => run!(1),
                        2 => run!(2),
                        3 => run!(3),
                        4 => run!(4),
                        _ => unreachable!(),
                    }
                }
            });
    }

    // Split every lane at the same tile boundary. Both jobs own disjoint
    // mutable slices; they share read-only inputs and never reduce across
    // threads. Keep global N for weights/bias, local offsets for outputs.
    #[cfg(target_arch = "x86_64")]
    fn columns<const M: usize>(
        &self,
        a: &Inputs,
        m: usize,
        n: usize,
        mut y: [&mut [f32]; M],
        grain: usize,
        ep: Epilogue<'_>,
    ) {
        let tiles = y[0].len().div_ceil(OUT_TILE);
        if tiles <= grain {
            for i in 0..tiles {
                self.tile(a, m, n + i, &mut y, i * OUT_TILE, ep);
            }
            return;
        }
        let mid = tiles / 2;
        let right = y.each_mut().map(|row| {
            let (left, right) = std::mem::take(row).split_at_mut(mid * OUT_TILE);
            *row = left;
            right
        });
        rayon::join(
            || self.columns(a, m, n, y, grain, ep),
            || self.columns(a, m, n + mid, right, grain, ep),
        );
    }

    #[cfg(target_arch = "x86_64")]
    fn tile<const M: usize>(
        &self,
        a: &Inputs,
        m: usize,
        n: usize,
        y: &mut [&mut [f32]; M],
        offset: usize,
        ep: Epilogue<'_>,
    ) {
        // SAFETY: the private kernel is selected by runtime detection in
        // from_stored/with_kernel. Tiles own 16 scales and corrections per
        // group, followed by complete 32/64 byte quads; A is padded to K=64.
        unsafe {
            match (self.kernel, self.kind) {
                (CpuQuantKernel::Avx512Vnni, Kind::W4) => {
                    self.vnni::<M, true>(a, m, n, y, offset, ep)
                }
                (CpuQuantKernel::Avx512Vnni, Kind::W8) => {
                    self.vnni::<M, false>(a, m, n, y, offset, ep)
                }
                (CpuQuantKernel::Avx2, Kind::W4) => self.avx2::<M, true>(a, m, n, y, offset, ep),
                (CpuQuantKernel::Avx2, Kind::W8) => self.avx2::<M, false>(a, m, n, y, offset, ep),
                (CpuQuantKernel::Portable, _) => unreachable!(),
            }
        }
    }

    /// The two halves of each output tile use the same file layout as VNNI.
    /// For W4 the conventional u8*s8 pair sum cannot saturate: 2*255*8.
    /// For W8 that is NOT true. Instead move W's sign to the signed
    /// activation (whose range is -127..=127), so maddubs computes
    /// |W| * signed(A) and the pair magnitude is at most 2*128*127.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn avx2<const M: usize, const W4: bool>(
        &self,
        a: &Inputs,
        m: usize,
        n: usize,
        y: &mut [&mut [f32]; M],
        offset: usize,
        ep: Epilogue<'_>,
    ) {
        use std::arch::x86_64::*;
        let live = OUT_TILE.min(self.rows - n * OUT_TILE);
        let weight_bytes = if W4 { 2 } else { 4 };
        let ones = _mm256_set1_epi16(1);
        for half in (0..live).step_by(8) {
            let mut sum = [_mm256_setzero_ps(); M];
            for g in 0..self.groups {
                let tg = n * self.groups + g;
                let sg = tg * OUT_TILE + half;
                // SAFETY: only a lower or upper half of a complete tile.
                let sw = unsafe { _mm256_loadu_ps(self.scale.as_ptr().add(sg)) };
                let correction = if W4 {
                    // SAFETY: 8 i32 corrections remain in this padded tile.
                    unsafe { _mm256_loadu_si256(self.correction.as_ptr().add(sg).cast()) }
                } else {
                    _mm256_setzero_si256()
                };
                let mut dot = [correction; M];
                for q in 0..GROUP / QUAD {
                    let k = ((tg * (GROUP / QUAD) + q) * OUT_TILE + half) * weight_bytes;
                    // SAFETY: a half tile is 16 bytes of W4 or 32 of W8.
                    let w = unsafe {
                        if W4 {
                            let bits = _mm_loadu_si128(self.weights.as_ptr().add(k).cast());
                            let v = _mm256_cvtepu8_epi16(bits);
                            let lo = _mm256_and_si256(v, _mm256_set1_epi16(0x000f));
                            let hi = _mm256_and_si256(
                                _mm256_slli_epi16(v, 4),
                                _mm256_set1_epi16(0x0f00),
                            );
                            let sign = _mm256_set1_epi16(0x0808);
                            _mm256_sub_epi8(_mm256_xor_si256(_mm256_or_si256(lo, hi), sign), sign)
                        } else {
                            _mm256_loadu_si256(self.weights.as_ptr().add(k).cast())
                        }
                    };
                    for (slot, acc) in dot.iter_mut().enumerate() {
                        let start = ((m + slot) * self.groups + g) * GROUP + q * QUAD;
                        // SAFETY: the prepared rows pad to full groups, and
                        // start addresses a complete quad of a live row.
                        let a4 = i32::from_le(unsafe {
                            a.bytes.as_ptr().add(start).cast::<i32>().read_unaligned()
                        });
                        let pairs = if W4 {
                            _mm256_maddubs_epi16(_mm256_set1_epi32(a4), w)
                        } else {
                            let signed = _mm256_set1_epi32(a4 ^ (0x80808080u32 as i32));
                            _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(signed, w))
                        };
                        *acc = _mm256_add_epi32(*acc, _mm256_madd_epi16(pairs, ones));
                    }
                }
                for (slot, dest) in sum.iter_mut().enumerate() {
                    let sx = _mm256_set1_ps(a.scale[(m + slot) * self.groups + g]);
                    let f = _mm256_cvtepi32_ps(dot[slot]);
                    *dest = _mm256_add_ps(*dest, _mm256_mul_ps(f, _mm256_mul_ps(sw, sx)));
                }
            }
            for (slot, value) in sum.into_iter().enumerate() {
                let mut values = [0.0; 8];
                // SAFETY: values is a full 8-float array.
                unsafe { _mm256_storeu_ps(values.as_mut_ptr(), value) };
                for (j, &v) in values.iter().take(live - half).enumerate() {
                    ep.store(n * OUT_TILE + half + j, &mut y[slot][offset + half + j], v);
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni,fma")]
    unsafe fn vnni<const M: usize, const W4: bool>(
        &self,
        a: &Inputs,
        m: usize,
        n: usize,
        y: &mut [&mut [f32]; M],
        offset: usize,
        ep: Epilogue<'_>,
    ) {
        use std::arch::x86_64::*;
        let mut sum = [_mm512_setzero_ps(); M];
        let weights_per_quad = if W4 { 32 } else { 64 };
        for g in 0..self.groups {
            let tg = n * self.groups + g;
            let sg = tg * OUT_TILE;
            // SAFETY: these fixed-size arrays are padded to complete output tiles.
            let (sw, corr) = unsafe {
                (
                    _mm512_loadu_ps(self.scale.as_ptr().add(sg)),
                    _mm512_loadu_si512(self.correction.as_ptr().add(sg).cast()),
                )
            };
            let mut dot = [corr; M];
            for q in 0..GROUP / QUAD {
                let k = (tg * (GROUP / QUAD) + q) * weights_per_quad;
                // SAFETY: q advances over in-bounds packed quads.
                let w = unsafe {
                    if W4 {
                        let u = _mm256_loadu_si256(self.weights.as_ptr().add(k).cast());
                        let v = _mm512_cvtepu8_epi16(u);
                        let lo = _mm512_and_si512(v, _mm512_set1_epi16(0x000f));
                        let hi =
                            _mm512_and_si512(_mm512_slli_epi16(v, 4), _mm512_set1_epi16(0x0f00));
                        let signed = _mm512_set1_epi16(0x0808);
                        _mm512_sub_epi8(_mm512_xor_si512(_mm512_or_si512(lo, hi), signed), signed)
                    } else {
                        _mm512_loadu_si512(self.weights.as_ptr().add(k).cast())
                    }
                };
                for (slot, acc) in dot.iter_mut().enumerate() {
                    let start = ((m + slot) * self.groups + g) * GROUP + q * QUAD;
                    // SAFETY: start addresses a complete quad of a live row.
                    let a4 = i32::from_le(unsafe {
                        a.bytes.as_ptr().add(start).cast::<i32>().read_unaligned()
                    });
                    *acc = _mm512_dpbusd_epi32(*acc, _mm512_set1_epi32(a4), w);
                }
            }
            for (slot, dest) in sum.iter_mut().enumerate() {
                let sx = _mm512_set1_ps(a.scale[(m + slot) * self.groups + g]);
                *dest =
                    _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot[slot]), _mm512_mul_ps(sw, sx), *dest);
            }
        }
        let live = OUT_TILE.min(self.rows - n * OUT_TILE);
        if live == OUT_TILE {
            let bias = ep.bias.map_or(_mm512_setzero_ps(), |b| {
                // SAFETY: linear_prepared checks the full bias width.
                unsafe { _mm512_loadu_ps(b.as_ptr().add(n * OUT_TILE)) }
            });
            let alpha = _mm512_set1_ps(ep.product_scale);
            let beta = _mm512_set1_ps(ep.dst_scale);
            for (slot, value) in sum.into_iter().enumerate() {
                let dest = &mut y[slot][offset..][..OUT_TILE];
                let value = _mm512_mul_ps(alpha, _mm512_add_ps(value, bias));
                // SAFETY: dest holds a full tile; beta == 0 does not read it.
                unsafe {
                    let result = if ep.dst_scale == 0.0 {
                        value
                    } else {
                        _mm512_fmadd_ps(beta, _mm512_loadu_ps(dest.as_ptr()), value)
                    };
                    _mm512_storeu_ps(dest.as_mut_ptr(), result);
                }
            }
            return;
        }
        for (slot, value) in sum.into_iter().enumerate() {
            let mut values = [0.0; OUT_TILE];
            // SAFETY: values holds 16 floats.
            unsafe { _mm512_storeu_ps(values.as_mut_ptr(), value) };
            for j in 0..live {
                ep.store(n * OUT_TILE + j, &mut y[slot][offset + j], values[j]);
            }
        }
    }
}

pub(crate) struct Inputs {
    bytes: Vec<u8>,
    scale: Vec<f32>,
    cols: usize,
    kind: Kind,
}

impl Inputs {
    fn pack(input: &[f32], cols: usize, groups: usize, kind: Kind, kernel: CpuQuantKernel) -> Self {
        #[cfg(not(target_arch = "x86_64"))]
        let _ = kernel;
        let len = input.len() / cols * groups;
        let mut bytes = vec![A_OFFSET as u8; len * GROUP];
        let mut scale = vec![1.0; len];
        let encode = |row: &[f32], dst: &mut [u8], scales: &mut [f32]| {
            for (g, source) in row.chunks(GROUP).enumerate() {
                let dst = &mut dst[g * GROUP..(g + 1) * GROUP];
                #[cfg(target_arch = "x86_64")]
                if kind == Kind::W8 && source.len() == GROUP && kernel != CpuQuantKernel::Portable {
                    // SAFETY: both non-portable kernels are runtime-checked
                    // to support AVX2; these slices have exactly 64 entries.
                    scales[g] = unsafe { pack_a8_avx2(source, dst) };
                    continue;
                }
                let mut values = [0.0; GROUP];
                values[..source.len()].copy_from_slice(source);
                if kind == Kind::W4 {
                    rotate_group(&mut values);
                }
                scales[g] = pack_a8_scalar(&values, dst);
            }
        };
        // Never fan out token-at-a-time decoding. Large encoder batches
        // benefit from parallel activation transforms and range reductions.
        if input.len() >= 32 * 1024 && input.len() / cols >= 16 {
            input
                .par_chunks_exact(cols)
                .zip(bytes.par_chunks_exact_mut(groups * GROUP))
                .zip(scale.par_chunks_exact_mut(groups))
                .with_min_len(4)
                .for_each(|((row, dst), scales)| encode(row, dst, scales));
        } else {
            input
                .chunks_exact(cols)
                .zip(bytes.chunks_exact_mut(groups * GROUP))
                .zip(scale.chunks_exact_mut(groups))
                .for_each(|((row, dst), scales)| encode(row, dst, scales));
        }
        Self {
            bytes,
            scale,
            cols,
            kind,
        }
    }
}

fn pack_a8_scalar(values: &[f32; GROUP], dst: &mut [u8]) -> f32 {
    if !values.iter().all(|v| v.is_finite()) {
        return f32::NAN;
    }
    let step = quant_step(values, 127.0);
    for (target, &v) in dst.iter_mut().zip(values) {
        *target = (A_OFFSET + i32::from(quant(v, step, 127.0))) as u8;
    }
    step
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_a8_avx2(source: &[f32], dst: &mut [u8]) -> f32 {
    use std::arch::x86_64::*;
    let sign = _mm256_set1_ps(-0.0);
    let inf = _mm256_set1_ps(f32::INFINITY);
    let mut max_vec = _mm256_setzero_ps();
    let mut values = [_mm256_setzero_ps(); GROUP / 8];
    for (i, block) in values.iter_mut().enumerate() {
        // SAFETY: the caller supplies one full 64-value group to this private routine.
        *block = unsafe { _mm256_loadu_ps(source.as_ptr().add(i * 8)) };
        let abs = _mm256_andnot_ps(sign, *block);
        if _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(abs, inf)) != 255 {
            return f32::NAN;
        }
        max_vec = _mm256_max_ps(max_vec, abs);
    }
    let mut maxima = [0.0; 8];
    // SAFETY: maxima contains eight elements.
    unsafe { _mm256_storeu_ps(maxima.as_mut_ptr(), max_vec) };
    let largest = maxima.into_iter().fold(0.0_f32, f32::max);
    let step = (largest / 127.0).max(f32::MIN_POSITIVE);
    let denom = _mm256_set1_ps(step);
    let limit = _mm256_set1_ps(127.0);
    let half = _mm256_set1_ps(0.5);
    let one = _mm256_set1_epi32(1);
    let offset = _mm256_set1_epi32(A_OFFSET);
    for (i, values) in values.into_iter().enumerate() {
        let scaled = _mm256_div_ps(values, denom);
        let abs = _mm256_min_ps(_mm256_andnot_ps(sign, scaled), limit);
        let n = _mm256_cvttps_epi32(abs);
        // Exactly ties-away-from-zero, including the float immediately
        // below 0.5 which would round up with floor(abs + 0.5).
        let frac = _mm256_sub_ps(abs, _mm256_cvtepi32_ps(n));
        let inc = _mm256_and_si256(
            _mm256_castps_si256(_mm256_cmp_ps::<_CMP_GE_OQ>(frac, half)),
            one,
        );
        let code = _mm256_add_epi32(
            offset,
            _mm256_sign_epi32(_mm256_add_epi32(n, inc), _mm256_castps_si256(scaled)),
        );
        let halves = _mm_packus_epi32(
            _mm256_castsi256_si128(code),
            _mm256_extracti128_si256::<1>(code),
        );
        let bytes = _mm_packus_epi16(halves, halves);
        // SAFETY: each destination contains the entire eight-byte block.
        unsafe { _mm_storel_epi64(dst.as_mut_ptr().add(i * 8).cast(), bytes) };
    }
    step
}

#[derive(Clone, Copy)]
struct Epilogue<'a> {
    bias: Option<&'a [f32]>,
    dst_scale: f32,
    product_scale: f32,
}
impl Epilogue<'_> {
    #[inline]
    fn store(self, j: usize, to: &mut f32, value: f32) {
        let add = self.bias.map_or(0.0, |b| b[j]);
        let value = self.product_scale * (value + add);
        *to = if self.dst_scale == 0.0 {
            value
        } else {
            self.dst_scale.mul_add(*to, value)
        };
    }
}

/// Three alternating least-squares updates fit each W4 group's rounded
/// codes, starting at its full dynamic range. W8 already has enough levels
/// for a direct range fit. Neither path needs calibration audio.
fn fit_weight_step(group: &[f32; GROUP], kind: Kind) -> f32 {
    let max_code = kind.qmax();
    let mut step = quant_step(group, max_code);
    if kind == Kind::W4 {
        for _ in 0..3 {
            let (mut num, mut den) = (0.0, 0.0);
            for &v in group {
                let q = f32::from(quant(v, step, max_code));
                num += v * q;
                den += q * q;
            }
            if den == 0.0 {
                break;
            }
            let next = (num / den).max(f32::MIN_POSITIVE);
            if next == step || !next.is_finite() {
                break;
            }
            step = next;
        }
    }
    step
}

fn quant_step(group: &[f32; GROUP], max_code: f32) -> f32 {
    (group.iter().fold(0.0_f32, |max, v| max.max(v.abs())) / max_code).max(f32::MIN_POSITIVE)
}

#[inline]
fn quant(value: f32, step: f32, max_code: f32) -> i8 {
    (value / step).round().clamp(-max_code, max_code) as i8
}

#[inline]
fn nibble(x: i8) -> u8 {
    (x as u8) & 15
}

fn rotate_group(x: &mut [f32; GROUP]) {
    let mut gap = 1;
    while gap < GROUP {
        for part in x.chunks_exact_mut(2 * gap) {
            let (a, b) = part.split_at_mut(gap);
            for (x, y) in a.iter_mut().zip(b) {
                let (u, v) = (*x, *y);
                *x = u + v;
                *y = u - v;
            }
        }
        gap *= 2;
    }
    for v in x {
        *v *= 0.125; // 1 / sqrt(64)
    }
}

#[cfg(target_arch = "x86_64")]
fn avx2_available() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
}

#[cfg(not(target_arch = "x86_64"))]
fn avx2_available() -> bool {
    false
}

#[cfg(target_arch = "x86_64")]
fn fast_available() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vnni")
        && std::arch::is_x86_feature_detected!("fma")
}
#[cfg(not(target_arch = "x86_64"))]
fn fast_available() -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn timing_policy_follows_model_taps_and_keeps_native_blocks_whole() {
        let mut cfg = crate::CohereAsrConfig::default();
        cfg.alignment_head_config.word_timestamp_layer = 4;
        cfg.alignment_head_config.word_boundary_layer = 6;
        let mixed = CpuQuantization::MixedW4W8;
        let strict = CpuQuantization::NativeTiming;
        let plan = QuantPlan::for_config(mixed, &cfg);
        let native = QuantPlan::for_config(strict, &cfg);
        let name = |i| format!("model.encoder.layers.{i}.feed_forward1.gate_proj.weight");
        assert_eq!(plan.native_prefix, 2);
        assert_eq!(plan.ctc_prefix, 5);
        assert_eq!(plan.kind(mixed, &name(0)), None);
        for i in 2..5 {
            assert_eq!(plan.kind(mixed, &name(i)), Some(Kind::W8));
            assert_eq!(
                plan.kind(
                    mixed,
                    &format!("model.encoder.layers.{i}.feed_forward2.down_proj.weight")
                ),
                Some(Kind::W8)
            );
        }
        assert_eq!(plan.kind(mixed, &name(5)), Some(Kind::W4));
        assert_eq!(native.native_prefix, 7);
        for i in 0..7 {
            assert_eq!(native.kind(strict, &name(i)), None);
            assert_eq!(
                native.kind(
                    strict,
                    &format!("model.encoder.layers.{i}.conv.pointwise_conv1.weight")
                ),
                None
            );
        }
        assert_eq!(native.kind(strict, &name(7)), Some(Kind::W4));
        assert_eq!(
            native.kind(strict, "model.decoder.embed_tokens.weight"),
            Some(Kind::W8)
        );
        cfg.alignment_head_config.word_timestamp_layer = 8;
        assert_eq!(QuantPlan::for_config(strict, &cfg).native_prefix, 9);
    }
    #[test]
    fn fitted_weight_scales_never_increase_reconstruction_error() {
        for kind in [Kind::W4, Kind::W8] {
            for n in 0..64 {
                let mut w = std::array::from_fn(|i| ((i * 173 + n * 29) % 233) as f32 / 37.0 - 3.1);
                if n == 0 {
                    w.fill(0.0);
                } else {
                    w[n] *= 10.0;
                }
                let base = quant_step(&w, kind.qmax());
                let fitted = fit_weight_step(&w, kind);
                let error = |step: f32| {
                    w.iter()
                        .map(|v| {
                            let d = v - step * f32::from(quant(*v, step, kind.qmax()));
                            d * d
                        })
                        .sum::<f32>()
                };
                assert!(fitted.is_finite() && fitted > 0.0);
                assert!(error(fitted) <= error(base));
            }
        }
    }

    #[test]
    fn orthonormal_transform_round_trips_and_preserves_dot() {
        let a = std::array::from_fn(|i| (i as f32 - 16.0) * 0.25);
        let b = std::array::from_fn(|i| (i as f32 - 32.0) * 0.125);
        let (mut x, mut y) = (a, b);
        rotate_group(&mut x);
        rotate_group(&mut y);
        let dot = |x: [f32; GROUP], y| x.into_iter().zip(y).map(|(u, v)| u * v).sum::<f32>();
        assert_eq!(dot(a, b), dot(x, y));
        rotate_group(&mut x);
        assert_eq!(a, x);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn activation_both_encoders_agree_on_rounding_and_nonfinite() {
        if !avx2_available() {
            return;
        }
        let test_group = |values: [f32; GROUP]| {
            let mut scalar = [128; GROUP];
            let mut simd = [128; GROUP];
            let expected = pack_a8_scalar(&values, &mut scalar);
            // SAFETY: runtime check enabled AVX2 and these are full groups.
            let got = unsafe { pack_a8_avx2(&values, &mut simd) };
            assert_eq!(scalar, simd);
            if expected.is_nan() {
                assert!(got.is_nan());
            } else {
                assert_eq!(expected.to_bits(), got.to_bits());
            }
        };
        let mut rng = 0x0232f47au32;
        for i in 0..1200 {
            test_group(std::array::from_fn(|_| {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                (rng as i32 as f32) * (2.0f32).powi(i % 236 - 118)
            }));
        }
        let half_down = f32::from_bits(0.5f32.to_bits() - 1);
        for maximum in [127.0, f32::MIN_POSITIVE, f32::MAX / 2.0] {
            test_group(std::array::from_fn(|i| match i % 8 {
                0 => maximum,
                1 => half_down,
                2 => -half_down,
                3 => 0.5,
                4 => -0.5,
                5 => -0.0,
                6 => 1.5,
                _ => -1.5,
            }));
        }
        test_group([0.0; GROUP]);
        test_group([f32::from_bits(1); GROUP]);
        for v in [f32::NAN, -f32::INFINITY, f32::INFINITY] {
            let mut group = [1.0; GROUP];
            group[GROUP - 1] = v;
            test_group(group);
        }
    }

    #[test]
    fn packed_dot_matches_scalar_for_tails_both_formats_and_residual() {
        let (n, k) = (83, 79);
        let weights: Vec<f32> = (0..n * k)
            .map(|i| ((i * 37 % 113) as f32 - 56.0) / 90.0)
            .collect();
        let bias: Vec<f32> = (0..n).map(|i| -(i as f32) * 0.01).collect();
        for kind in [Kind::W4, Kind::W8] {
            let matrix = PackedMatrix::pack(&weights, n, k, kind).unwrap();
            for m in [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17] {
                let x: Vec<f32> = (0..m * k)
                    .map(|i| ((i * 17 % 53) as f32 - 26.0) * 0.04)
                    .collect();
                let mut reference = vec![0.4; n * m];
                let mut actual = reference.clone();
                let a = Inputs::pack(&x, k, matrix.groups, kind, CpuQuantKernel::Portable);
                matrix.apply_scalar(
                    &a,
                    &mut reference,
                    Epilogue {
                        bias: Some(&bias),
                        dst_scale: 0.5,
                        product_scale: 0.8,
                    },
                );
                for kernel in [
                    CpuQuantKernel::Portable,
                    CpuQuantKernel::Avx2,
                    CpuQuantKernel::Avx512Vnni,
                ] {
                    if !kernel.available() {
                        assert!(matrix.clone().with_kernel(kernel).is_err());
                        continue;
                    }
                    actual.fill(0.4);
                    matrix.clone().with_kernel(kernel).unwrap().linear_with(
                        &x,
                        m,
                        &mut actual,
                        Some(&bias),
                        0.5,
                        0.8,
                    );
                    for (e, g) in reference.iter().zip(&actual) {
                        assert!(
                            (e - g).abs() < 0.00002,
                            "{kernel:?} {kind:?} m={m}: {e} != {g}"
                        );
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn decoder_waves_match_individual_lanes_bit_for_bit() {
        // Exercise column splits, a ragged final tile, shrinking active
        // lanes and nonzero residuals. No tolerance for a changed reduction.
        let (n, k) = (269, 137);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let weights: Vec<_> = (0..n * k).map(|i| (i % 61) as f32 * 0.01 - 0.31).collect();
        let bias: Vec<_> = (0..n).map(|i| i as f32 * 0.001).collect();
        for kind in [Kind::W4, Kind::W8] {
            let matrix = PackedMatrix::pack(&weights, n, k, kind).unwrap();
            for kernel in [CpuQuantKernel::Avx2, CpuQuantKernel::Avx512Vnni] {
                if !kernel.available() {
                    continue;
                }
                let matrix = matrix.clone().with_kernel(kernel).unwrap();
                pool.install(|| {
                    for m in [2, 3, 4, 5, 7, 8, 11, 16, 17, 32] {
                        let x: Vec<_> = (0..m * k).map(|i| (i % 53) as f32 * 0.03 - 0.76).collect();
                        let mut expected: Vec<_> =
                            (0..m * n).map(|i| (i % 71) as f32 * 0.07).collect();
                        let mut actual = expected.clone();
                        for (lane, dst) in x.chunks_exact(k).zip(expected.chunks_exact_mut(n)) {
                            matrix.linear_with(lane, 1, dst, Some(&bias), 0.87, 0.54);
                        }
                        matrix.linear_with(&x, m, &mut actual, Some(&bias), 0.87, 0.54);
                        assert!(
                            expected
                                .iter()
                                .zip(&actual)
                                .all(|(a, b)| a.to_bits() == b.to_bits()),
                            "{kernel:?} {kind:?} m={m}"
                        );
                    }
                });
            }
        }
    }

    #[test]
    fn runtime_selects_only_available_kernels() {
        assert_eq!(
            CpuQuantKernel::choose(false, false),
            CpuQuantKernel::Portable
        );
        assert_eq!(CpuQuantKernel::choose(false, true), CpuQuantKernel::Avx2);
        assert_eq!(
            CpuQuantKernel::choose(true, true),
            CpuQuantKernel::Avx512Vnni
        );
        assert!(CpuQuantKernel::default().available());
    }

    #[test]
    fn signed_byte_extremes_do_not_saturate() {
        for kind in [Kind::W4, Kind::W8] {
            let w: Vec<_> = (0..17)
                .flat_map(|n| std::iter::repeat_n(if n % 2 == 0 { 1.0 } else { -1.0 }, 64))
                .collect();
            let weights = PackedMatrix::pack(&w, 17, 64, kind).unwrap();
            let v: Vec<_> = (0..9)
                .flat_map(|i| std::iter::repeat_n(if i % 2 == 0 { 1.0 } else { -1.0 }, 64))
                .collect();
            for kernel in [
                CpuQuantKernel::Portable,
                CpuQuantKernel::Avx2,
                CpuQuantKernel::Avx512Vnni,
            ] {
                if !kernel.available() {
                    continue;
                }
                let mut out = [0.0; 17 * 9];
                weights
                    .clone()
                    .with_kernel(kernel)
                    .unwrap()
                    .linear_with(&v, 9, &mut out, None, 0., 1.);
                for (ix, val) in out.iter().enumerate() {
                    let expected = if ix % 2 == 0 { 64.0 } else { -64.0 };
                    assert!(
                        (val - expected).abs() < 0.0001,
                        "{kind:?} {kernel:?}: {val}"
                    );
                }
            }
        }
    }

    #[test]
    fn mixed_policy_keeps_auxiliary_heads_and_unknown_names_native() {
        let policy = CpuQuantization::MixedW4W8;
        assert_eq!(
            policy.weight_kind("model.encoder.layers.0.self_attn.q_proj.weight"),
            Some(Kind::W4)
        );
        assert_eq!(
            policy.weight_kind("model.decoder.layers.0.encoder_attn.k_proj.weight"),
            Some(Kind::W8)
        );
        assert_eq!(
            policy.weight_kind("model.encoder.layers.0.conv.pointwise_conv2.weight"),
            Some(Kind::W8)
        );
        assert_eq!(
            policy.weight_kind("model.decoder.embed_tokens.weight"),
            Some(Kind::W8)
        );
        for other in [
            "alignment_head.projector.encoder_projection.weight",
            "model.encoder.subsampler.linear.weight",
            "multi_modal_projector.linear.weight",
            "aux_ctc.boundary_head.blocks.0.pw.weight",
            "unknown.weight",
        ] {
            assert_eq!(policy.weight_kind(other), None);
        }
    }
}
