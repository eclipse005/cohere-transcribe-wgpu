//! CPU math primitives and compact weight storage for the `cohere_asr_v2`
//! forward pass.
//!
//! # Weight residency
//!
//! Both published checkpoints store BF16. A 2B checkpoint is ~4.0 GiB, so the
//! dense matrices are **not** widened in place: `Dense` keeps a zero-copy
//! `Bytes` slice of the `mmap`'d safetensors file (2 bytes per element) and
//! widens BF16 to `f32` only inside the kernel (`(bits as u32) << 16`, exact).
//! Biases, RMSNorm weights, folded BatchNorm parameters and the handful of
//! small convolutions of the alignment head are the only persistent `f32`
//! tensors, so the 2B footprint stays near the file size instead of doubling.
//!
//! # Kernels
//!
//! * prefill (`M > 1`): widen an L2-sized tile of `[block_n, K]` rows into a
//!   thread-local buffer, then call `gemm::gemm` on it;
//! * single-token decode (`M == 1`): a `rayon`-parallel BF16 GEMV that widens
//!   in registers, with no temporary weight buffer at all.
//!
//! All arithmetic is `f32`, matching PyTorch's `float32` reference.
//!
//! Every activation tensor of this engine is **time-major**: `[frames,
//! channels]` (row-major), which is the layout `gemm` wants for the `M` axis.

use anyhow::anyhow;
use bytes::Bytes;
use gemm::Parallelism;
use rayon::prelude::*;

use crate::error::{CohereAsrError, Result, ensure_stage};
use crate::weights::{RawTensor, WeightStore};

/// Target byte size of one widened weight tile in the prefill path (L2-ish).
const PREFILL_TILE_BYTES: usize = 256 * 1024;
/// Rows per rayon task in the decode GEMV.
const GEMV_ROWS_PER_TASK: usize = 32;

/// Widen one BF16 bit pattern exactly (`f32::from_bits(bits << 16)`).
#[inline(always)]
pub fn widen_bf16(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Round to nearest-even BF16, as `half::bf16::from_f32`.
#[inline]
pub fn narrow_f32(value: f32) -> u16 {
    half::bf16::from_f32(value).to_bits()
}

#[inline(always)]
fn bf16_at(bytes: &[u8], index: usize) -> f32 {
    widen_bf16(u16::from_le_bytes([bytes[2 * index], bytes[2 * index + 1]]))
}

// ---------------------------------------------------------------------------
// Dense matrices
// ---------------------------------------------------------------------------

/// A row-major `[rows, cols]` matrix still resident as BF16 in the checkpoint.
#[derive(Clone, Debug)]
pub struct Bf16Matrix {
    bytes: Bytes,
    rows: usize,
    cols: usize,
}

impl Bf16Matrix {
    /// Wrap a zero-copy BF16 slice of `[rows, cols]` elements.
    pub fn new(bytes: Bytes, rows: usize, cols: usize) -> Result<Self> {
        ensure_stage!(
            CohereAsrError::weights,
            bytes.len() == rows * cols * 2,
            "BF16 matrix [{}x{}] needs {} bytes, got {}",
            rows,
            cols,
            rows * cols * 2,
            bytes.len()
        );
        Ok(Self { bytes, rows, cols })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    /// The raw little-endian BF16 bytes of one row.
    #[inline]
    pub fn row(&self, row: usize) -> &[u8] {
        &self.bytes[row * self.cols * 2..(row + 1) * self.cols * 2]
    }

    /// Widen one row into `out` (exact).
    pub fn widen_row_into(&self, row: usize, out: &mut [f32]) {
        widen_row(self.row(row), out);
    }

    /// One element, widened (exact). For inspection, not hot loops.
    pub fn get(&self, row: usize, col: usize) -> f32 {
        bf16_at(self.row(row), col)
    }

    /// Exact widening of the whole matrix. Only for small tensors/tests.
    pub fn to_f32(&self) -> Vec<f32> {
        let mut out = vec![0.0; self.rows * self.cols];
        for row in 0..self.rows {
            self.widen_row_into(row, &mut out[row * self.cols..(row + 1) * self.cols]);
        }
        out
    }
}

/// An owned `f32` row-major `[rows, cols]` matrix (small tensors only).
#[derive(Clone, Debug)]
pub struct F32Matrix {
    data: Vec<f32>,
    rows: usize,
    cols: usize,
}

impl F32Matrix {
    pub fn new(data: Vec<f32>, rows: usize, cols: usize) -> Result<Self> {
        ensure_stage!(
            CohereAsrError::weights,
            data.len() == rows * cols,
            "f32 matrix [{}x{}] needs {} values, got {}",
            rows,
            cols,
            rows * cols,
            data.len()
        );
        Ok(Self { data, rows, cols })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn data(&self) -> &[f32] {
        &self.data
    }
}

/// A linear layer's weight matrix, `[out_features, in_features]` row-major.
#[derive(Clone, Debug)]
pub enum Dense {
    Bf16(Bf16Matrix),
    F32(F32Matrix),
}

impl Dense {
    /// Load a 2-D weight, or a 3-D `Conv1d` weight whose kernel is 1.
    pub fn from_store(store: &WeightStore, name: &str) -> Result<Self> {
        let tensor = store.get(name)?;
        Self::from_tensor(tensor, name)
    }

    /// As [`Self::from_store`], but returning `None` when the tensor is absent.
    pub fn optional(store: &WeightStore, name: &str) -> Result<Option<Self>> {
        match store.try_get(name) {
            Some(tensor) => Ok(Some(Self::from_tensor(tensor, name)?)),
            None => Ok(None),
        }
    }

    fn from_tensor(tensor: &RawTensor, name: &str) -> Result<Self> {
        let (rows, cols) = match tensor.shape.as_slice() {
            [rows, cols] => (*rows, *cols),
            [rows, cols, 1] => (*rows, *cols),
            other => {
                return Err(CohereAsrError::weights(anyhow!(
                    "{name}: expected [out, in] or [out, in, 1], got {other:?}"
                )));
            }
        };
        match tensor.dtype {
            safetensors::Dtype::BF16 | safetensors::Dtype::F16 => Ok(Dense::Bf16(Bf16Matrix::new(
                bf16_bytes(tensor)?,
                rows,
                cols,
            )?)),
            _ => {
                let data = tensor.to_f32_vec()?;
                Ok(Dense::F32(F32Matrix::new(data, rows, cols)?))
            }
        }
    }

    pub fn rows(&self) -> usize {
        match self {
            Dense::Bf16(matrix) => matrix.rows(),
            Dense::F32(matrix) => matrix.rows(),
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Dense::Bf16(matrix) => matrix.cols(),
            Dense::F32(matrix) => matrix.cols(),
        }
    }

    /// `y[m, rows] = x[m, cols] * weight^T + bias`.
    ///
    /// `x` is `m * cols` row-major, `y` is `m * rows` row-major and is
    /// overwritten.
    pub fn linear(&self, x: &[f32], m: usize, y: &mut [f32], bias: Option<&[f32]>) {
        let (n, k) = (self.rows(), self.cols());
        assert_eq!(x.len(), m * k, "linear lhs shape");
        assert_eq!(y.len(), m * n, "linear dst shape");
        if let Some(bias) = bias {
            assert_eq!(bias.len(), n, "linear bias shape");
        }
        if m == 0 || n == 0 || k == 0 {
            y.fill(0.0);
            if let Some(bias) = bias {
                for row in y.chunks_exact_mut(n) {
                    row.copy_from_slice(bias);
                }
            }
            return;
        }
        match self {
            Dense::Bf16(weight) => {
                if m == 1 {
                    gemv_bf16(weight, x, y);
                } else {
                    prefill_bf16(weight, x, m, y);
                }
            }
            Dense::F32(weight) => {
                if m == 1 {
                    gemv_f32(&weight.data, x, y);
                } else {
                    prefill_f32(&weight.data, x, m, y);
                }
            }
        }
        if let Some(bias) = bias {
            for row in y.chunks_exact_mut(n) {
                for (value, bias) in row.iter_mut().zip(bias) {
                    *value += bias;
                }
            }
        }
    }

    /// Allocate and run [`Self::linear`] with `m` rows.
    pub fn linear_alloc(&self, x: &[f32], m: usize, bias: Option<&[f32]>) -> Vec<f32> {
        let mut y = vec![0.0; m * self.rows()];
        self.linear(x, m, &mut y, bias);
        y
    }

    /// Widen one row into `out` (the embedding lookup).
    pub fn widen_row_into(&self, row: usize, out: &mut [f32]) {
        match self {
            Dense::Bf16(matrix) => matrix.widen_row_into(row, out),
            Dense::F32(matrix) => {
                out.copy_from_slice(&matrix.data[row * matrix.cols..][..matrix.cols])
            }
        }
    }
}

/// Zero-copy BF16 bytes of a tensor, converting F16/F32 exactly on the way.
fn bf16_bytes(tensor: &RawTensor) -> Result<Bytes> {
    match tensor.dtype {
        safetensors::Dtype::BF16 => tensor.as_bf16_bytes(),
        _ => Ok(Bytes::from(
            tensor.bf16_words_bytes()?.into_iter().collect::<Vec<u8>>(),
        )),
    }
}

/// `true` when this CPU has AVX2, detected once.
#[cfg(target_arch = "x86_64")]
fn have_avx2() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Ordering::Relaxed) {
        0 => {
            let found = std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma");
            STATE.store(if found { 2 } else { 1 }, Ordering::Relaxed);
            found
        }
        2 => true,
        _ => false,
    }
}

fn widen_row(row: &[u8], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if have_avx2() {
        // SAFETY: `have_avx2` just proved the CPU (and OS) support AVX2/FMA.
        unsafe { widen_row_avx2(row, out) };
        return;
    }
    widen_row_scalar(row, out)
}

fn widen_row_scalar(row: &[u8], out: &mut [f32]) {
    let (pairs, tail) = out.as_chunks_mut::<2>();
    let (chunks, rest) = row.as_chunks::<4>();
    for (pair, chunk) in pairs.iter_mut().zip(chunks) {
        pair[0] = widen_bf16(u16::from_le_bytes([chunk[0], chunk[1]]));
        pair[1] = widen_bf16(u16::from_le_bytes([chunk[2], chunk[3]]));
    }
    if let (Some(rest), Some(last)) = (rest.first_chunk::<2>(), tail.first_mut()) {
        *last = widen_bf16(u16::from_le_bytes(*rest));
    }
}

/// Widens eight BF16 values per iteration: one `__m128i` load, `cvtepu16`
/// to eight `i32` and a 16-bit shift into the `f32` exponent, i.e. exactly
/// `bits << 16`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn widen_row_avx2(row: &[u8], out: &mut [f32]) {
    use std::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm256_castsi256_ps, _mm256_cvtepu16_epi32, _mm256_slli_epi32,
        _mm256_storeu_ps,
    };
    let count = out.len();
    let mut index = 0usize;
    // SAFETY: the loop reads `16 * n` bytes and writes `8 * n` floats, both
    // inside the two slices for every iteration it runs.
    unsafe {
        let mut src = row.as_ptr();
        let mut dst = out.as_mut_ptr();
        while index + 8 <= count {
            let packed = _mm_loadu_si128(src as *const __m128i);
            let widened = _mm256_slli_epi32(_mm256_cvtepu16_epi32(packed), 16);
            _mm256_storeu_ps(dst, _mm256_castsi256_ps(widened));
            index += 8;
            src = src.add(16);
            dst = dst.add(8);
        }
    }
    for (value, pair) in out[index..]
        .iter_mut()
        .zip(row[index * 2..].as_chunks::<2>().0)
    {
        *value = widen_bf16(u16::from_le_bytes(*pair));
    }
}

/// `y[n] = sum_k x[k] * W[n, k]` over a BF16 row.
#[inline]
fn dot_bf16_row(row: &[u8], x: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let (x_chunks, x_rest) = x.as_chunks::<8>();
    let (w_chunks, w_rest) = row.as_chunks::<16>();
    for (x, w) in x_chunks.iter().zip(w_chunks) {
        for lane in 0..8 {
            acc[lane] += bf16_at(w, lane) * x[lane];
        }
    }
    let mut sum = acc.iter().sum::<f32>();
    let (pairs, _) = w_rest.as_chunks::<2>();
    for (x, w) in x_rest.iter().zip(pairs) {
        sum += widen_bf16(u16::from_le_bytes(*w)) * x;
    }
    sum
}

fn gemv_bf16(weight: &Bf16Matrix, x: &[f32], y: &mut [f32]) {
    let rows = weight.rows();
    #[cfg(target_arch = "x86_64")]
    if have_avx2() {
        // SAFETY: `have_avx2` just proved AVX2/FMA support; every row index
        // passed is `< weight.rows()`.
        unsafe { gemv_bf16_avx2(weight, x, y, rows) };
        return;
    }
    let _ = rows;
    y.par_chunks_mut(GEMV_ROWS_PER_TASK)
        .enumerate()
        .for_each(|(block, out)| {
            let base = block * GEMV_ROWS_PER_TASK;
            for (offset, value) in out.iter_mut().enumerate() {
                *value = dot_bf16_row(weight.row(base + offset), x);
            }
        });
}

/// Four output rows per pass over `x`: the activation streams through the
/// registers once and feeds four `f32x8` FMA chains, which is what makes a
/// single-token decode weight-bandwidth-bound instead of load-bound.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn gemv_bf16_avx2(weight: &Bf16Matrix, x: &[f32], y: &mut [f32], rows: usize) {
    y.par_chunks_mut(4).enumerate().for_each(|(block, out)| {
        let base = block * 4;
        let live = rows.saturating_sub(base).min(out.len());
        if live == 0 {
            return;
        }
        let mut row_slices: [&[u8]; 4] = [&[]; 4];
        for (offset, slice) in row_slices.iter_mut().enumerate().take(live) {
            *slice = weight.row(base + offset);
        }
        let sums = unsafe { dot_bf16_4rows_avx2(&row_slices, x, live) };
        for (offset, value) in out.iter_mut().enumerate().take(live) {
            *value = sums[offset];
        }
    });
}

/// `sums[r] = dot(row_slices[r], x)` for `r < live`.
///
/// Four rows per pass over `x` and **four vectors per row per iteration**: the
/// twenty independent loads in flight are what turns a latency-bound single-core
/// stream (~2 GB/s) into a bandwidth-bound one. BF16 is widened eight values at
/// a time and accumulated in `f32`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_bf16_4rows_avx2(rows: &[&[u8]; 4], x: &[f32], live: usize) -> [f32; 4] {
    use std::arch::x86_64::{
        __m128i, __m256, _mm_loadu_si128, _mm256_castsi256_ps, _mm256_cvtepu16_epi32,
        _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps, _mm256_slli_epi32, _mm256_storeu_ps,
    };
    let count = x.len();
    let mut accumulators: [[__m256; 4]; 4] = [[_mm256_setzero_ps(); 4]; 4];
    let mut index = 0usize;
    // SAFETY: `index + 32 <= count` bounds every activation load, and each row
    // load reads the matching 16 bytes per 8 floats, inside `row.len()`.
    unsafe {
        while index + 32 <= count {
            let a0 = _mm256_loadu_ps(x.as_ptr().add(index));
            let a1 = _mm256_loadu_ps(x.as_ptr().add(index + 8));
            let a2 = _mm256_loadu_ps(x.as_ptr().add(index + 16));
            let a3 = _mm256_loadu_ps(x.as_ptr().add(index + 24));
            for lane in 0..live {
                let row = rows[lane].as_ptr().add(index * 2);
                let w0 = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(row as *const __m128i)),
                    16,
                ));
                let w1 = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(row.add(16) as *const __m128i)),
                    16,
                ));
                let w2 = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(row.add(32) as *const __m128i)),
                    16,
                ));
                let w3 = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(row.add(48) as *const __m128i)),
                    16,
                ));
                accumulators[lane][0] = _mm256_fmadd_ps(w0, a0, accumulators[lane][0]);
                accumulators[lane][1] = _mm256_fmadd_ps(w1, a1, accumulators[lane][1]);
                accumulators[lane][2] = _mm256_fmadd_ps(w2, a2, accumulators[lane][2]);
                accumulators[lane][3] = _mm256_fmadd_ps(w3, a3, accumulators[lane][3]);
            }
            index += 32;
        }
        while index + 8 <= count {
            let activation = _mm256_loadu_ps(x.as_ptr().add(index));
            for (lane, row_vecs) in accumulators.iter_mut().enumerate().take(live) {
                let packed = _mm_loadu_si128(rows[lane].as_ptr().add(index * 2) as *const __m128i);
                let widened =
                    _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(packed), 16));
                row_vecs[0] = _mm256_fmadd_ps(widened, activation, row_vecs[0]);
            }
            index += 8;
        }
    }
    let mut sums = [0.0f32; 4];
    for lane in 0..4 {
        let mut lanes = [0.0f32; 8];
        for vector in &accumulators[lane] {
            // SAFETY: `lanes` holds exactly the eight floats a vector stores.
            unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), *vector) };
            sums[lane] += lanes.iter().sum::<f32>();
        }
    }
    for (lane, sum) in sums.iter_mut().enumerate().take(live) {
        let row = rows[lane];
        for (pair, value) in row[index * 2..].as_chunks::<2>().0.iter().zip(&x[index..]) {
            *sum = widen_bf16(u16::from_le_bytes(*pair)).mul_add(*value, *sum);
        }
    }
    sums
}

fn gemv_f32(weight: &[f32], x: &[f32], y: &mut [f32]) {
    let k = x.len();
    y.par_chunks_mut(GEMV_ROWS_PER_TASK)
        .enumerate()
        .for_each(|(block, out)| {
            let base = block * GEMV_ROWS_PER_TASK;
            for (offset, value) in out.iter_mut().enumerate() {
                let row = &weight[(base + offset) * k..(base + offset + 1) * k];
                *value = row.iter().zip(x).map(|(w, x)| w * x).sum();
            }
        });
}

/// `gemm` wrapper for the `y[m, n] = x[m, k] * weight[n, k]^T` shape.
///
/// `gemm`'s own last two scalars read `dst := dst_scale * dst + product_scale *
/// lhs * rhs` (its documentation calls them `alpha` and `beta` the other way
/// round), and its `rhs_cs`/`rhs_rs` are the strides along `k` and along `n`
/// respectively.
#[allow(clippy::too_many_arguments)]
fn gemm_rows(
    m: usize,
    n: usize,
    k: usize,
    dst: *mut f32,
    dst_cs: isize,
    dst_rs: isize,
    read_dst: bool,
    lhs: *const f32,
    lhs_cs: isize,
    lhs_rs: isize,
    rhs: *const f32,
    rhs_cs: isize,
    rhs_rs: isize,
    dst_scale: f32,
    product_scale: f32,
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    // SAFETY: the caller passes slices at least `m*k` / `n*k` / `m*n` long, with
    // strides that stay inside them; `gemm` only reads `lhs`/`rhs` and writes
    // `dst` through those offsets.
    unsafe {
        gemm::gemm(
            m,
            n,
            k,
            dst,
            dst_cs,
            dst_rs,
            read_dst,
            lhs,
            lhs_cs,
            lhs_rs,
            rhs,
            rhs_cs,
            rhs_rs,
            dst_scale,
            product_scale,
            false,
            false,
            false,
            Parallelism::Rayon(0),
        );
    }
}

fn tile_rows(k: usize) -> usize {
    (PREFILL_TILE_BYTES / (k * 4).max(1)).max(8)
}

fn prefill_bf16(weight: &Bf16Matrix, x: &[f32], m: usize, y: &mut [f32]) {
    let (n, k) = (weight.rows(), weight.cols());
    let block = tile_rows(k).min(n);
    // One Rayon task per tile of output columns. Each task widens its own
    // L2-sized tile and multiplies it, so the widening is spread over every core
    // and the widened weights stay cache-resident instead of streaming from
    // DRAM. The tasks write disjoint column bands of `y`.
    let dst = y.as_mut_ptr() as usize;
    let src = x.as_ptr() as usize;
    (0..n)
        .into_par_iter()
        .step_by(block)
        .for_each_init(Vec::new, |tile, start| {
            let rows = block.min(n - start);
            tile.resize(rows * k, 0.0);
            for row in 0..rows {
                widen_row(weight.row(start + row), &mut tile[row * k..(row + 1) * k]);
            }
            // SAFETY: `y` holds `m * n` values and every task owns a disjoint
            // `rows`-wide column band, so the pointers never alias; `gemm` only
            // reads `x` and the tile.
            unsafe {
                gemm_rows(
                    m,
                    rows,
                    k,
                    (dst as *mut f32).add(start),
                    1,
                    n as isize,
                    false,
                    src as *const f32,
                    1,
                    k as isize,
                    tile.as_ptr(),
                    k as isize,
                    1,
                    0.0,
                    1.0,
                );
            }
        });
}

fn prefill_f32(weight: &[f32], x: &[f32], m: usize, y: &mut [f32]) {
    let k = x.len() / m;
    let n = weight.len() / k;
    let block = tile_rows(k).min(n);
    for start in (0..n).step_by(block) {
        let rows = block.min(n - start);
        // SAFETY: rows `start..start+rows` of the row-major weight start at
        // `start * k` and hold `rows * k` values.
        unsafe {
            gemm_rows(
                m,
                rows,
                k,
                y.as_mut_ptr().add(start),
                1,
                n as isize,
                false,
                x.as_ptr(),
                1,
                k as isize,
                weight.as_ptr().add(start * k),
                k as isize,
                1,
                0.0,
                1.0,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 1-D tensors
// ---------------------------------------------------------------------------

/// A 1-D tensor widened to `f32` (`RawTensor` in file order).
#[derive(Clone, Debug, Default)]
pub struct Vector {
    pub data: Vec<f32>,
}

impl Vector {
    pub fn from_store(store: &WeightStore, name: &str) -> Result<Self> {
        let (data, shape) = store.get_f32(name)?;
        ensure_stage!(
            CohereAsrError::weights,
            shape.len() == 1,
            "{name}: expected a 1-D tensor, got {shape:?}"
        );
        Ok(Self { data })
    }

    pub fn optional(store: &WeightStore, name: &str) -> Result<Option<Self>> {
        match store.try_get(name) {
            Some(_) => Ok(Some(Self::from_store(store, name)?)),
            None => Ok(None),
        }
    }

    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
}

// ---------------------------------------------------------------------------
// Activations, norms, softmax
// ---------------------------------------------------------------------------

/// The logistic function.
#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `x * sigmoid(x)` (PyTorch `silu`).
#[inline]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// The exact (`erf`-based) GELU PyTorch uses by default.
#[inline]
pub fn gelu_exact(x: f32) -> f32 {
    0.5 * x * (1.0 + libm::erff(x * std::f32::consts::FRAC_1_SQRT_2))
}

/// The activation named by a config's `hidden_act` / `subsampling_act`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    Silu,
    Gelu,
    GeluTanh,
    Relu,
}

impl Activation {
    pub fn from_name(name: &str, context: &str) -> Result<Self> {
        match name {
            "silu" | "swish" => Ok(Activation::Silu),
            "gelu" | "gelu_pytorch_tanh" => Ok(Activation::Gelu),
            "gelu_new" => Ok(Activation::GeluTanh),
            "relu" => Ok(Activation::Relu),
            other => Err(CohereAsrError::config(anyhow!(
                "{context}: unsupported activation {other:?}"
            ))),
        }
    }

    #[inline]
    pub fn apply(self, x: f32) -> f32 {
        match self {
            Activation::Silu => silu(x),
            Activation::Gelu => gelu_exact(x),
            Activation::GeluTanh => {
                0.5 * x * (1.0 + libm::tanhf(0.797_884_6 * (x + 0.044_715 * x * x * x)))
            }
            Activation::Relu => x.max(0.0),
        }
    }

    pub fn apply_slice(self, values: &mut [f32]) {
        for value in values {
            *value = self.apply(*value);
        }
    }
}

/// `CohereAsrV2RMSNorm`: `weight * x / sqrt(mean(x^2) + eps)` in `f32`.
///
/// `rows` is the number of inner vectors (`x.len() / weight.len()`).
pub fn rms_norm_rows(x: &mut [f32], rows: usize, weight: &[f32], eps: f32) {
    let width = weight.len();
    assert_eq!(x.len(), rows * width, "rms_norm shape");
    x.par_chunks_mut(width.max(1)).take(rows).for_each(|row| {
        rms_norm_inplace(row, weight, eps);
    });
}

/// One vector's RMSNorm in place.
pub fn rms_norm_inplace(x: &mut [f32], weight: &[f32], eps: f32) {
    debug_assert_eq!(x.len(), weight.len());
    let sum = x.iter().map(|value| value * value).sum::<f32>();
    let scale = 1.0 / (sum / x.len() as f32 + eps).sqrt();
    for (value, weight) in x.iter_mut().zip(weight) {
        *value = weight * (*value * scale);
    }
}

/// Allocate the RMSNorm of `x` without touching the input.
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let mut out = x.to_vec();
    rms_norm_rows(&mut out, x.len() / weight.len(), weight, eps);
    out
}

/// `CohereAsrV2MaskedGroupNorm` over time-major `[frames, channels]` data.
///
/// The mean and (biased) variance run over every valid `(channel, frame)`
/// element of the group, exactly like `torch.masked.mean/var` on the
/// reference's `[batch, channels, frames]` layout; `mask == None` normalizes
/// over all frames. Invalid frames are zero afterwards, matching the
/// reference's `x_norm * padding_mask`.
#[allow(clippy::too_many_arguments)]
pub fn masked_group_norm(
    x: &mut [f32],
    frames: usize,
    channels: usize,
    groups: usize,
    mask: Option<&[bool]>,
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    eps: f32,
) -> Result<()> {
    let invalid =
        |message: String| CohereAsrError::InvalidOptions(format!("group norm: {message}"));
    if groups == 0 || !channels.is_multiple_of(groups) {
        return Err(invalid(format!(
            "channels={channels} do not split into {groups} groups"
        )));
    }
    if x.len() != frames * channels {
        return Err(invalid(format!(
            "got {} values for [{frames}, {channels}]",
            x.len()
        )));
    }
    if let Some(mask) = mask
        && mask.len() != frames
    {
        return Err(invalid(format!(
            "mask has {} frames, expected {frames}",
            mask.len()
        )));
    }
    let group_channels = channels / groups;
    let valid = mask.map_or(frames, |mask| mask.iter().filter(|v| **v).count());
    if valid == 0 {
        x.fill(0.0);
        return Ok(());
    }
    let mut stats = vec![(0.0f32, 0.0f32); groups];
    for (group, stats) in stats.iter_mut().enumerate() {
        let mut sum = 0.0f64;
        let mut sum_sq = 0.0f64;
        for frame in 0..frames {
            if mask.is_some_and(|mask| !mask[frame]) {
                continue;
            }
            let base = frame * channels + group * group_channels;
            for value in &x[base..base + group_channels] {
                let value = f64::from(*value);
                sum += value;
                sum_sq += value * value;
            }
        }
        let count = (valid * group_channels) as f64;
        let mean = sum / count;
        let variance = (sum_sq / count - mean * mean).max(0.0);
        *stats = (
            mean as f32,
            (1.0 / (variance + f64::from(eps)).sqrt()) as f32,
        );
    }
    for frame in 0..frames {
        let keep = mask.is_none_or(|mask| mask[frame]);
        let base = frame * channels;
        for channel in 0..channels {
            let (mean, inv_std) = stats[channel / group_channels];
            let mut value = (x[base + channel] - mean) * inv_std;
            if let Some(weight) = weight {
                value *= weight[channel];
            }
            if let Some(bias) = bias {
                value += bias[channel];
            }
            x[base + channel] = if keep { value } else { 0.0 };
        }
    }
    Ok(())
}

/// Numerically stable softmax of one row, in place.
pub fn softmax_inplace(row: &mut [f32]) {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for value in row.iter_mut() {
        *value = (*value - max).exp();
        sum += *value;
    }
    let inv = 1.0 / sum;
    for value in row.iter_mut() {
        *value *= inv;
    }
}

/// `log_softmax(-1)` of `rows` rows of `cols` values, in place.
///
/// Computed as `x - max - ln(sum(exp(x - max)))`; never round-tripped through
/// `exp`, which would flush every value below `exp(-104)` to `-inf`.
pub fn log_softmax_rows(x: &mut [f32], cols: usize) {
    x.par_chunks_mut(cols.max(1)).for_each(|row| {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for value in row.iter() {
            sum += (*value - max).exp();
        }
        let log_sum = sum.ln();
        for value in row.iter_mut() {
            *value = *value - max - log_sum;
        }
    });
}

/// `softmax(-1)` of `rows` rows of `cols` values, in place.
pub fn softmax_rows(x: &mut [f32], cols: usize) {
    x.par_chunks_mut(cols.max(1)).for_each(softmax_inplace);
}

/// `log_sigmoid(x)` — `torch.nn.functional.logsigmoid`'s
/// `min(0, x) - log1p(exp(-|x|))`, stable for both signs.
#[inline]
pub fn log_sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        -((-x).exp()).ln_1p()
    } else {
        x - x.exp().ln_1p()
    }
}

// ---------------------------------------------------------------------------
// Attention
// ---------------------------------------------------------------------------

/// Scaled dot-product attention over per-head contiguous K/V.
///
/// `query` is `[queries, heads, head_dim]`, `key`/`value` are `[heads, keys,
/// head_dim]` (transposed so each head's frames are contiguous), `out` is
/// `[queries, heads, head_dim]`.
///
/// A masked key adds `f32::MIN` to its score before the `f32` softmax, exactly
/// like the reference's additive mask; a query whose keys are all masked gets
/// the uniform average, as PyTorch's `softmax` does.
#[allow(clippy::too_many_arguments)]
pub fn attention(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    queries: usize,
    keys: usize,
    heads: usize,
    head_dim: usize,
    scale: f32,
    causal: bool,
    query_offset: usize,
    key_mask: Option<&[bool]>,
    out: &mut [f32],
) {
    assert_eq!(query.len(), queries * heads * head_dim, "attention query");
    assert_eq!(key.len(), heads * keys * head_dim, "attention key");
    assert_eq!(value.len(), heads * keys * head_dim, "attention value");
    assert_eq!(out.len(), queries * heads * head_dim, "attention out");
    if queries == 0 || heads == 0 || head_dim == 0 || keys == 0 {
        out.fill(0.0);
        return;
    }
    let width = heads * head_dim;
    out.par_chunks_mut(width).enumerate().for_each(|(t, dst)| {
        let q = &query[t * width..(t + 1) * width];
        // The number of keys a causal query may see.
        let limit = if causal {
            (query_offset + t + 1).min(keys)
        } else {
            keys
        };
        let mut scores = vec![0.0f32; limit];
        for head in 0..heads {
            let q = &q[head * head_dim..(head + 1) * head_dim];
            let k = &key[head * keys * head_dim..(head + 1) * keys * head_dim];
            for (index, score) in scores[..limit].iter_mut().enumerate() {
                let mut dot = 0.0f32;
                for (q, k) in q
                    .iter()
                    .zip(&k[index * head_dim..index * head_dim + head_dim])
                {
                    dot += q * k;
                }
                *score = if key_mask.is_some_and(|mask| !mask[index]) {
                    f32::MIN
                } else {
                    dot * scale
                };
            }
            softmax_inplace(&mut scores[..limit]);
            let dst = &mut dst[head * head_dim..(head + 1) * head_dim];
            dst.fill(0.0);
            for (index, weight) in scores[..limit].iter().enumerate() {
                if *weight == 0.0 {
                    continue;
                }
                let v = &value[head * keys * head_dim + index * head_dim..][..head_dim];
                for (dst, v) in dst.iter_mut().zip(v) {
                    *dst += weight * v;
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Rotary position embeddings (NeoX half-rotation)
// ---------------------------------------------------------------------------

/// Precomputed `cos`/`sin` table of `emb = cat(pos * inv_freq, pos * inv_freq)`
/// with `inv_freq[i] = theta^(-2i/head_dim)` and no attention scaling, exactly
/// as `CohereAsrV2EncoderRotaryEmbedding` computes them.
#[derive(Clone, Debug)]
pub struct RopeTable {
    head_dim: usize,
    /// `max_positions * head_dim`, `cos(emb)`.
    cos: Vec<f32>,
    /// `max_positions * head_dim`, `sin(emb)`.
    sin: Vec<f32>,
}

impl RopeTable {
    pub fn new(head_dim: usize, theta: f64, max_positions: usize) -> Result<Self> {
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(CohereAsrError::config(anyhow!(
                "rope head_dim ({head_dim}) must be positive and even"
            )));
        }
        let half = head_dim / 2;
        let mut inv_freq = Vec::with_capacity(half);
        for index in 0..half {
            let exponent = (2 * index) as f64 / head_dim as f64;
            inv_freq.push((1.0 / theta.powf(exponent)) as f32);
        }
        let mut cos = vec![0.0f32; max_positions * head_dim];
        let mut sin = vec![0.0f32; max_positions * head_dim];
        for position in 0..max_positions {
            for index in 0..half {
                let angle = position as f32 * inv_freq[index];
                cos[position * head_dim + index] = angle.cos();
                cos[position * head_dim + index + half] = angle.cos();
                sin[position * head_dim + index] = angle.sin();
                sin[position * head_dim + index + half] = angle.sin();
            }
        }
        Ok(Self { head_dim, cos, sin })
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub fn max_positions(&self) -> usize {
        self.cos.len() / self.head_dim
    }

    /// Rotate every head of one frame (`x` is `heads * head_dim` wide).
    pub fn apply_frame(&self, x: &mut [f32], heads: usize, position: usize) {
        let dim = self.head_dim;
        debug_assert_eq!(x.len(), heads * dim);
        let base = position * dim;
        let cos = &self.cos[base..base + dim];
        let sin = &self.sin[base..base + dim];
        let half = dim / 2;
        for head in 0..heads {
            let vector = &mut x[head * dim..(head + 1) * dim];
            for index in 0..half {
                let first = vector[index];
                let second = vector[index + half];
                vector[index] = first * cos[index] - second * sin[index];
                vector[index + half] = second * cos[index + half] + first * sin[index + half];
            }
        }
    }

    /// Rotate `frames` frames of `[frames, heads * head_dim]` data starting at
    /// `position0`.
    pub fn apply(&self, x: &mut [f32], frames: usize, heads: usize, position0: usize) {
        let width = heads * self.head_dim;
        debug_assert_eq!(x.len(), frames * width);
        for frame in 0..frames {
            self.apply_frame(
                &mut x[frame * width..(frame + 1) * width],
                heads,
                position0 + frame,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Convolutions
// ---------------------------------------------------------------------------

/// A grouped 2-D convolution kept in `f32` (the encoder subsampler's weights
/// total a few hundred KiB, so compact storage buys nothing here).
///
/// Activations use `[time, channel, freq]` (row-major), so the flattened
/// `[time, channel * freq]` view is already the `(channel, freq)` order the
/// reference's `transpose(1, 2).reshape(...)` produces.
#[derive(Clone, Debug)]
pub struct Conv2d {
    /// `[out_channels, in_channels / groups, kh, kw]` re-laid as
    /// `[group, out_in_group, in_in_group, kh, kw]`.
    weight: Vec<f32>,
    bias: Vec<f32>,
    out_channels: usize,
    in_channels: usize,
    groups: usize,
    kernel: (usize, usize),
    stride: (usize, usize),
    padding: (usize, usize),
}

impl Conv2d {
    /// Load from a checkpoint tensor of shape `[out, in/groups, kh, kw]`.
    pub fn from_store(
        store: &WeightStore,
        name: &str,
        groups: usize,
        stride: usize,
        padding: usize,
    ) -> Result<Self> {
        let (weight, shape) = store.get_f32(name)?;
        ensure_stage!(
            CohereAsrError::weights,
            shape.len() == 4,
            "{name}: expected a 4-D conv weight, got {shape:?}"
        );
        let (out_channels, in_per_group, kh, kw) = (shape[0], shape[1], shape[2], shape[3]);
        ensure_stage!(
            CohereAsrError::weights,
            groups > 0 && out_channels.is_multiple_of(groups),
            "{name}: {out_channels} output channels do not split into {groups} groups"
        );
        let bias = match Vector::optional(store, &name.replace(".weight", ".bias"))? {
            Some(bias) => bias.data,
            None => vec![0.0; out_channels],
        };
        ensure_stage!(
            CohereAsrError::weights,
            bias.len() == out_channels,
            "{name}: bias has {} values for {out_channels} channels",
            bias.len()
        );
        Ok(Self {
            weight,
            bias,
            out_channels,
            in_channels: in_per_group * groups,
            groups,
            kernel: (kh, kw),
            stride: (stride, stride),
            padding: (padding, padding),
        })
    }

    pub fn out_channels(&self) -> usize {
        self.out_channels
    }

    pub fn in_channels(&self) -> usize {
        self.in_channels
    }

    pub fn groups(&self) -> usize {
        self.groups
    }

    pub fn kernel(&self) -> (usize, usize) {
        self.kernel
    }

    pub fn stride(&self) -> (usize, usize) {
        self.stride
    }

    pub fn padding(&self) -> (usize, usize) {
        self.padding
    }

    /// Build from explicit values (only used by this module's tests).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn from_values(
        channels: &[Vec<f32>],
        bias: &[f32],
        groups: usize,
        in_channels: usize,
        out_channels: usize,
        kh: usize,
        kw: usize,
        stride: usize,
        padding: usize,
    ) -> Self {
        let weight = channels.concat();
        assert_eq!(
            weight.len(),
            out_channels * (in_channels / groups) * kh * kw
        );
        Self {
            weight,
            bias: bias.to_vec(),
            out_channels,
            in_channels,
            groups,
            kernel: (kh, kw),
            stride: (stride, stride),
            padding: (padding, padding),
        }
    }

    #[cfg(test)]
    fn bias_for_test(&self, channel: usize) -> f32 {
        self.bias[channel]
    }

    /// Output shape for a `[time, in_channels, freq]` input.
    pub fn output_shape(&self, time: usize, freq: usize) -> (usize, usize) {
        fn out_len(len: usize, pad: usize, kernel: usize, stride: usize) -> usize {
            (len + 2 * pad).saturating_sub(kernel) / stride + 1
        }
        (
            out_len(time, self.padding.0, self.kernel.0, self.stride.0),
            out_len(freq, self.padding.1, self.kernel.1, self.stride.1),
        )
    }

    /// Run the convolution: `x` is `[time, in_channels, freq]`, the result is
    /// `[time', out_channels, freq']`.
    pub fn forward(&self, x: &[f32], time: usize, freq: usize) -> Vec<f32> {
        let (out_time, out_freq) = self.output_shape(time, freq);
        let (kh, kw) = self.kernel;
        let (sh, sw) = self.stride;
        let (ph, pw) = self.padding;
        let in_per_group = self.in_channels / self.groups;
        let out_per_group = self.out_channels / self.groups;
        let mut out = vec![0.0f32; out_time * self.out_channels * out_freq];
        let plan: Vec<usize> = (0..out_time).collect();
        let rows: Vec<(Vec<f32>, usize)> = plan
            .par_iter()
            .map(|&to| {
                let mut row = vec![0.0f32; self.out_channels * out_freq];
                for group in 0..self.groups {
                    for out_index in 0..out_per_group {
                        let oc = group * out_per_group + out_index;
                        let weight = &self.weight
                            [(group * out_per_group + out_index) * in_per_group * kh * kw..]
                            [..in_per_group * kh * kw];
                        let dst = &mut row[oc * out_freq..(oc + 1) * out_freq];
                        dst.fill(self.bias[oc]);
                        for ic in 0..in_per_group {
                            let channel = group * in_per_group + ic;
                            for ky in 0..kh {
                                let y = to * sh + ky;
                                if y < ph || y - ph >= time {
                                    continue;
                                }
                                let y = y - ph;
                                for kx in 0..kw {
                                    let weight = weight[(ic * kh + ky) * kw + kx];
                                    let src = &x[(y * self.in_channels + channel) * freq..][..freq];
                                    for (xo, value) in dst.iter_mut().enumerate() {
                                        let x_pos = xo * sw + kx;
                                        if x_pos < pw || x_pos - pw >= freq {
                                            continue;
                                        }
                                        *value += weight * src[x_pos - pw];
                                    }
                                }
                            }
                        }
                    }
                }
                (row, to)
            })
            .collect();
        for (row, to) in rows {
            let dst = &mut out[to * self.out_channels * out_freq..][..self.out_channels * out_freq];
            dst.copy_from_slice(&row);
        }
        out
    }
}

/// A depthwise `Conv1d` (`groups == channels`) on time-major `[frames,
/// channels]` data, with the weight re-laid as `[tap, channel]` so the inner
/// loop is contiguous.
#[derive(Clone, Debug)]
pub struct DepthwiseConv1d {
    /// `[kernel, channels]`.
    weight: Vec<f32>,
    bias: Vec<f32>,
    kernel: usize,
    padding: usize,
    channels: usize,
}

impl DepthwiseConv1d {
    /// Build from a `[channels, 1, kernel]` (or `[channels, kernel]`) weight and
    /// an explicit bias, transposing to `[kernel, channels]`.
    pub fn new(
        weight: &[f32],
        shape: &[usize],
        bias: &[f32],
        kernel: usize,
        padding: usize,
    ) -> Result<Self> {
        let channels = match shape {
            [channels, 1, _] | [channels, _] => *channels,
            other => {
                return Err(CohereAsrError::weights(anyhow!(
                    "depthwise conv weight must be [C, 1, K] or [C, K], got {other:?}"
                )));
            }
        };
        ensure_stage!(
            CohereAsrError::weights,
            weight.len() == channels * kernel && bias.len() == channels,
            "depthwise conv needs {} weights and {channels} biases",
            channels * kernel
        );
        let mut transposed = vec![0.0f32; channels * kernel];
        for channel in 0..channels {
            for tap in 0..kernel {
                transposed[tap * channels + channel] = weight[channel * kernel + tap];
            }
        }
        Ok(Self {
            weight: transposed,
            bias: bias.to_vec(),
            kernel,
            padding,
            channels,
        })
    }

    /// Load `...depthwise_conv.weight`/`.bias` from a checkpoint.
    pub fn from_store(
        store: &WeightStore,
        weight_name: &str,
        bias_name: &str,
        kernel: usize,
        padding: usize,
    ) -> Result<Self> {
        let (weight, shape) = store.get_f32(weight_name)?;
        let bias = Vector::from_store(store, bias_name)?.data;
        Self::new(&weight, &shape, &bias, kernel, padding)
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    /// `y[t, c] = bias[c] + sum_k weight[k, c] * x[t + k - padding, c]`.
    pub fn forward(&self, x: &[f32], frames: usize) -> Vec<f32> {
        let channels = self.channels;
        assert_eq!(x.len(), frames * channels, "depthwise conv input");
        let mut out = vec![0.0f32; frames * channels];
        const FRAMES_PER_TASK: usize = 32;
        out.par_chunks_mut(FRAMES_PER_TASK * channels)
            .enumerate()
            .for_each(|(block, dst)| {
                let first = block * FRAMES_PER_TASK;
                for (offset, row) in dst.chunks_exact_mut(channels).enumerate() {
                    row.copy_from_slice(&self.bias);
                    let time = first + offset;
                    for tap in 0..self.kernel {
                        let source = time as isize + tap as isize - self.padding as isize;
                        if source < 0 || source as usize >= frames {
                            continue;
                        }
                        let weight = &self.weight[tap * channels..(tap + 1) * channels];
                        let src = &x[source as usize * channels..][..channels];
                        for ((value, weight), src) in row.iter_mut().zip(weight).zip(src) {
                            *value += weight * src;
                        }
                    }
                }
            });
        out
    }
}

/// A general `Conv1d` with dilation, used by the word boundary head.
///
/// The weight is re-laid as `[tap, out_channel, in_channel]` in `f32` and the
/// convolution runs as one `gemm` per tap over a zero-padded copy of the input,
/// accumulating into the output.
#[derive(Clone, Debug)]
pub struct Conv1d {
    /// `[kernel * out_channels, in_channels]`.
    weight: Vec<f32>,
    bias: Vec<f32>,
    out_channels: usize,
    in_channels: usize,
    kernel: usize,
    dilation: usize,
    padding: usize,
}

impl Conv1d {
    /// Load from a checkpoint `[out, in, kernel]` tensor.
    pub fn from_store(
        store: &WeightStore,
        weight_name: &str,
        bias_name: &str,
        kernel: usize,
        dilation: usize,
    ) -> Result<Self> {
        let (weight, shape) = store.get_f32(weight_name)?;
        ensure_stage!(
            CohereAsrError::weights,
            shape.len() == 3 && shape[2] == kernel,
            "{weight_name}: expected [out, in, {kernel}], got {shape:?}"
        );
        let (out_channels, in_channels) = (shape[0], shape[1]);
        let bias = Vector::from_store(store, bias_name)?.data;
        ensure_stage!(
            CohereAsrError::weights,
            bias.len() == out_channels,
            "{weight_name}: bias has {} values for {out_channels} channels",
            bias.len()
        );
        let mut relaid = vec![0.0f32; kernel * out_channels * in_channels];
        for out_channel in 0..out_channels {
            for in_channel in 0..in_channels {
                for tap in 0..kernel {
                    relaid[(tap * out_channels + out_channel) * in_channels + in_channel] =
                        weight[(out_channel * in_channels + in_channel) * kernel + tap];
                }
            }
        }
        Ok(Self {
            weight: relaid,
            bias,
            out_channels,
            in_channels,
            kernel,
            dilation,
            padding: dilation * (kernel / 2),
        })
    }

    pub fn out_channels(&self) -> usize {
        self.out_channels
    }

    /// `y[t, o] = bias[o] + sum_k sum_c weight[o, c, k] * x[t + d*(k - k/2), c]`.
    pub fn forward(&self, x: &[f32], frames: usize) -> Vec<f32> {
        let in_channels = self.in_channels;
        let out_channels = self.out_channels;
        assert_eq!(x.len(), frames * in_channels, "conv1d input");
        let mut out = vec![0.0f32; frames * out_channels];
        let pad = self.padding;
        let mut padded = vec![0.0f32; (frames + 2 * pad) * in_channels];
        padded[pad * in_channels..(pad + frames) * in_channels].copy_from_slice(x);
        for tap in 0..self.kernel {
            // Output row `t` reads padded row `t + tap * dilation`, because the
            // padded copy already shifts by `padding = dilation * (kernel / 2)`.
            let lhs = &padded[tap * self.dilation * in_channels..][..frames * in_channels];
            let weight = &self.weight
                [tap * out_channels * in_channels..(tap + 1) * out_channels * in_channels];
            gemm_rows(
                frames,
                out_channels,
                in_channels,
                out.as_mut_ptr(),
                1,
                out_channels as isize,
                tap > 0,
                lhs.as_ptr(),
                1,
                in_channels as isize,
                weight.as_ptr(),
                in_channels as isize,
                1,
                if tap > 0 { 1.0 } else { 0.0 },
                1.0,
            );
        }
        for frame in 0..frames {
            for (value, bias) in out[frame * out_channels..][..out_channels]
                .iter_mut()
                .zip(&self.bias)
            {
                *value += bias;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytes::Bytes;

    fn naive_linear(w: &[f32], n: usize, k: usize, x: &[f32], m: usize) -> Vec<f32> {
        let mut y = vec![0.0f32; m * n];
        for row in 0..m {
            for col in 0..n {
                let mut sum = 0.0f32;
                for inner in 0..k {
                    sum += x[row * k + inner] * w[col * k + inner];
                }
                y[row * n + col] = sum;
            }
        }
        y
    }

    fn bf16_matrix(values: &[f32], rows: usize, cols: usize) -> Bf16Matrix {
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| narrow_f32(*value).to_le_bytes())
            .collect();
        Bf16Matrix::new(Bytes::from(bytes), rows, cols).unwrap()
    }

    #[test]
    fn linear_matches_the_naive_product_for_every_shape() {
        for (n, k) in [(1, 1), (3, 4), (7, 5), (13, 13), (64, 40)] {
            let values: Vec<f32> = (0..n * k)
                .map(|i| ((i * 17) % 23) as f32 / 7.0 - 1.5)
                .collect();
            let weight = &values[..];
            let dense_f32 = Dense::F32(F32Matrix::new(weight.to_vec(), n, k).unwrap());
            let dense_bf16 = Dense::Bf16(bf16_matrix(weight, n, k));
            let narrowed: Vec<f32> = weight
                .iter()
                .map(|value| widen_bf16(narrow_f32(*value)))
                .collect();
            for m in [1, 2, 3, 17] {
                let x: Vec<f32> = (0..m * k).map(|i| (i as f32 % 11.0) - 5.0).collect();
                for (dense, expected_weights) in [
                    (&dense_f32, weight.to_vec()),
                    (&dense_bf16, narrowed.clone()),
                ] {
                    let expected = naive_linear(&expected_weights, n, k, &x, m);
                    let mut y = vec![0.0; m * n];
                    dense.linear(&x, m, &mut y, None);
                    let diff = crate::reference::diff(&expected, &y);
                    if diff.max_abs >= 1e-5 {
                        eprintln!("[{n}x{k}] m={m}: {diff} expected={expected:?} got={y:?}");
                    }
                    assert!(diff.max_abs < 1e-5, "[{n}x{k}] m={m}: {diff}");
                }
            }
        }
    }

    #[test]
    fn attention_matches_a_reference_loop() {
        let (queries, keys, heads, dim) = (3, 4, 2, 3);
        let query: Vec<f32> = (0..queries * heads * dim)
            .map(|i| (i as f32) * 0.1 - 0.5)
            .collect();
        let key: Vec<f32> = (0..heads * keys * dim)
            .map(|i| ((i * 7) as f32).sin())
            .collect();
        // `value` is per-head contiguous: `[heads, keys, dim]`.
        let value: Vec<f32> = (0..heads * keys * dim)
            .map(|i| ((i * 3) as f32).cos())
            .collect();
        let mut out = vec![0.0f32; queries * heads * dim];
        attention(
            &query, &key, &value, queries, keys, heads, dim, 0.5, false, 0, None, &mut out,
        );
        let mut expected = vec![0.0f32; queries * heads * dim];
        for t in 0..queries {
            for head in 0..heads {
                let mut scores = vec![0.0f32; keys];
                for (index, score) in scores.iter_mut().enumerate() {
                    let mut dot = 0.0f32;
                    for d in 0..dim {
                        dot += query[(t * heads + head) * dim + d]
                            * key[(head * keys + index) * dim + d];
                    }
                    *score = dot * 0.5;
                }
                softmax_inplace(&mut scores);
                for index in 0..keys {
                    for d in 0..dim {
                        expected[(t * heads + head) * dim + d] +=
                            scores[index] * value[(head * keys + index) * dim + d];
                    }
                }
            }
        }
        let diff = crate::reference::diff(&expected, &out);
        assert!(diff.max_abs < 1e-5, "{diff}");
    }

    #[test]
    fn rope_matches_the_half_rotation() {
        let table = RopeTable::new(4, 10_000.0, 8).unwrap();
        let position = 3usize;
        let original = [1.0f32, 2.0, 3.0, 4.0];
        let mut x = original.to_vec();
        table.apply_frame(&mut x, 1, position);
        let half = 2;
        let mut expected = vec![0.0f32; 4];
        for index in 0..half {
            let angle = position as f32 * (1.0 / 10_000.0f32.powf((2 * index) as f32 / 4.0));
            let (cos, sin) = (angle.cos(), angle.sin());
            expected[index] = original[index] * cos - original[index + half] * sin;
            expected[index + half] = original[index + half] * cos + original[index] * sin;
        }
        assert!((x[0] - expected[0]).abs() < 1e-6, "{x:?} vs {expected:?}");
        assert!((x[1] - expected[1]).abs() < 1e-6, "{x:?} vs {expected:?}");
        assert!((x[2] - expected[2]).abs() < 1e-6, "{x:?} vs {expected:?}");
        assert!((x[3] - expected[3]).abs() < 1e-6, "{x:?} vs {expected:?}");
    }

    #[test]
    fn masked_group_norm_ignores_masked_frames() {
        let frames = 3;
        let channels = 4;
        let mut x = vec![
            1.0, 2.0, 3.0, 4.0, 10.0, 10.0, 10.0, 10.0, 5.0, 6.0, 7.0, 8.0,
        ];
        let mask = [true, false, true];
        masked_group_norm(&mut x, frames, channels, 1, Some(&mask), None, None, 1e-5).unwrap();
        // Frames 0 and 2 normalized together, frame 1 zeroed.
        let valid = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let mean = valid.iter().sum::<f32>() / 8.0;
        let var = valid.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / 8.0;
        for (index, value) in valid.iter().enumerate() {
            let position = if index < channels {
                index
            } else {
                index + channels
            };
            let frame = position / channels;
            let channel = position % channels;
            let expected = (value - mean) / (var + 1e-5).sqrt();
            let actual = x[frame * channels + channel];
            assert!(
                (expected - actual).abs() < 1e-5,
                "{index}: {expected} vs {actual}"
            );
        }
        assert!(x[4..8].iter().all(|value| *value == 0.0));
    }

    #[test]
    fn depthwise_conv1d_pads_and_shifts() {
        // One channel, kernel 3, padding 1, weights [1, 1, 3] = [1, 2, 3].
        let conv = DepthwiseConv1d::new(&[1.0, 2.0, 3.0], &[1, 1, 3], &[0.0], 3, 1).unwrap();
        let out = conv.forward(&[1.0, 10.0, 100.0], 3);
        assert_eq!(
            out,
            vec![
                2.0 * 1.0 + 3.0 * 10.0,
                1.0 * 1.0 + 2.0 * 10.0 + 3.0 * 100.0,
                1.0 * 10.0 + 2.0 * 100.0
            ]
        );
    }

    #[test]
    fn dilating_conv1d_matches_a_reference_loop() {
        let (frames, channels, kernel, dilation) = (6usize, 2usize, 3usize, 2usize);
        let weight: Vec<f32> = (0..channels * channels * kernel)
            .map(|i| (i as f32) * 0.25 - 1.0)
            .collect();
        let bias = vec![0.5f32, -0.5];
        // Build from a fake store-free path: relaid layout is [tap, out, in].
        let mut relaid = vec![0.0f32; kernel * channels * channels];
        for out in 0..channels {
            for input in 0..channels {
                for tap in 0..kernel {
                    relaid[(tap * channels + out) * channels + input] =
                        weight[(out * channels + input) * kernel + tap];
                }
            }
        }
        let conv = Conv1d {
            weight: relaid,
            bias: bias.clone(),
            out_channels: channels,
            in_channels: channels,
            kernel,
            dilation,
            padding: dilation * (kernel / 2),
        };
        let x: Vec<f32> = (0..frames * channels).map(|i| (i as f32) * 0.5).collect();
        let out = conv.forward(&x, frames);
        for t in 0..frames {
            for o in 0..channels {
                let mut expected = bias[o];
                for tap in 0..kernel {
                    let source =
                        t as isize + dilation as isize * (tap as isize - (kernel / 2) as isize);
                    if source < 0 || source as usize >= frames {
                        continue;
                    }
                    for c in 0..channels {
                        expected += weight[(o * channels + c) * kernel + tap]
                            * x[source as usize * channels + c];
                    }
                }
                let actual = out[t * channels + o];
                if (expected - actual).abs() >= 1e-5 {
                    eprintln!("t={t} o={o}: expected={expected} actual={actual}");
                }
                assert!(
                    (expected - actual).abs() < 1e-5,
                    "t={t} o={o}: {expected} vs {actual}"
                );
            }
        }
    }

    #[test]
    fn conv2d_matches_a_reference_loop() {
        // One input channel, two output channels, 3x3, stride 2, padding 1.
        let conv = Conv2d::from_values(
            &[
                (0..9).map(|i| i as f32).collect::<Vec<_>>(),
                (0..9).map(|i| 9.0 - i as f32).collect::<Vec<_>>(),
            ],
            &[0.0, 1.0],
            1,
            1,
            2,
            3,
            3,
            2,
            1,
        );
        let (time, freq) = (5, 4);
        let x: Vec<f32> = (0..time * freq).map(|i| (i as f32) * 0.1).collect();
        let (out_time, out_freq) = conv.output_shape(time, freq);
        let out = conv.forward(&x, time, freq);
        for to in 0..out_time {
            for oc in 0..2 {
                for fo in 0..out_freq {
                    let mut expected = 0.0f32;
                    for ky in 0..3 {
                        for kx in 0..3 {
                            let y = to as isize * 2 + ky as isize - 1;
                            let xx = fo as isize * 2 + kx as isize - 1;
                            if y < 0 || y >= time as isize || xx < 0 || xx >= freq as isize {
                                continue;
                            }
                            let weight = if oc == 0 {
                                (ky * 3 + kx) as f32
                            } else {
                                9.0 - (ky * 3 + kx) as f32
                            };
                            expected += weight * x[y as usize * freq + xx as usize];
                        }
                    }
                    let expected = expected + conv.bias_for_test(oc);
                    let actual = out[(to * 2 + oc) * out_freq + fo];
                    assert!(
                        (expected - actual).abs() < 1e-5,
                        "{to} {oc} {fo}: {expected} vs {actual}"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod gemm_convention_tests {
    use super::{gemm_rows, widen_bf16};

    #[test]
    fn gemm_writes_the_row_major_product() {
        let (m, n, k) = (2usize, 3usize, 2usize);
        let lhs = [1.0f32, 2.0, 3.0, 4.0];
        // A weight matrix of `[n, k]` rows: [[1, 2], [3, 4], [5, 6]].
        let rhs = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut y = vec![0.0f32; m * n];
        gemm_rows(
            m,
            n,
            k,
            y.as_mut_ptr(),
            1,
            n as isize,
            false,
            lhs.as_ptr(),
            1,
            k as isize,
            rhs.as_ptr(),
            k as isize,
            1,
            0.0,
            1.0,
        );
        let diff = crate::reference::diff(&[5.0, 11.0, 17.0, 11.0, 25.0, 39.0], &y);
        assert!(diff.max_abs < 1e-6, "{y:?} {diff}");
    }

    #[test]
    fn gemm_accumulates_into_the_destination() {
        let (m, n, k) = (1usize, 2usize, 2usize);
        let lhs = [1.0f32, 1.0];
        let rhs = [1.0f32, 2.0, 3.0, 4.0];
        let mut y = vec![10.0f32, 20.0];
        gemm_rows(
            m,
            n,
            k,
            y.as_mut_ptr(),
            1,
            n as isize,
            true,
            lhs.as_ptr(),
            1,
            k as isize,
            rhs.as_ptr(),
            n as isize,
            1,
            1.0,
            1.0,
        );
        assert_eq!(y, vec![13.0, 27.0], "accumulation");
    }

    #[test]
    fn widening_bf16_is_exact() {
        assert_eq!(widen_bf16(0x3f80), 1.0);
        assert_eq!(widen_bf16(0xbfc0), -1.5);
        assert_eq!(widen_bf16(0x0000), 0.0);
    }
}
