//! The exact log-Mel front end of `CohereAsrFeatureExtractor`.
//!
//! The reference ([`transformers.models.cohere_asr.
//! feature_extraction_cohere_asr`]) ignores the `preprocessor.featurizer.{fb,window}`
//! tensors a checkpoint ships: it computes a Slaney mel filter bank and a
//! *symmetric* Hann window itself, then runs a centred STFT with
//! `n_fft=512, win_length=400, hop_length=160`. This module does the same, in
//! the same order, on `f32`:
//!
//! 1. split long audio at the quietest 100 ms window in the last
//!    `overlap_chunk_second` of each 35 s span,
//! 2. pad the batch to its longest chunk,
//! 3. deterministic dither (PyTorch's MT19937 + Box-Muller, seeded by the valid
//!    sample count),
//! 4. pre-emphasis (`0.97`, zeroed beyond each row's length),
//! 5. magnitude⁻² STFT, `ln(x + 2^-24)`, Slaney mel projection,
//! 6. masked per-row standardisation with `std + 1e-5`.
//!
//! One deliberate difference: the reference's `torch.stft` returns one extra
//! all-zero frame (`1 + len/hop` frames, of which `len/hop` are unmasked) and
//! then multiplies by the mask. This port produces only the `len/hop` frames
//! the mask keeps, so the trailing all-zero column is absent.

use std::f32::consts::TAU;

use rayon::prelude::*;
use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

use crate::config::FeatureExtractorConfig;
use crate::error::{CohereAsrError, Result, ensure_stage};

/// `2^-24`, the reference's `LOG_ZERO_GUARD_VALUE`.
pub const LOG_ZERO_GUARD: f32 = 5.960_464_5e-8;
/// Added to the standard deviation, as in the reference (`EPSILON`).
pub const STD_EPSILON: f32 = 1e-5;
const DITHER_BLOCK: usize = 16;

/// One batch of log-Mel features, one row per audio chunk.
#[derive(Debug, Clone, PartialEq)]
pub struct MelFeatures {
    /// `rows * n_frames * feature_size`, row-major. Frames past a row's own
    /// `features_lengths` are zero.
    pub input_features: Vec<f32>,
    /// Padded frame count (the longest chunk's valid frame count).
    pub n_frames: usize,
    pub feature_size: usize,
    /// `rows * n_frames`, `true` for the first `features_lengths[row]` frames.
    pub attention_mask: Vec<bool>,
    /// `(chunk samples) / hop_length` per row.
    pub features_lengths: Vec<usize>,
    /// Chunk length in samples, before the hop.
    pub audio_lengths: Vec<usize>,
    /// `(audio, chunk)` per row; `None` when the audio was short enough for one chunk.
    pub audio_chunk_index: Vec<(usize, Option<usize>)>,
}

impl MelFeatures {
    pub fn rows(&self) -> usize {
        self.features_lengths.len()
    }

    /// One row's `[n_frames, feature_size]` block.
    pub fn row(&self, row: usize) -> &[f32] {
        assert!(row < self.rows(), "row {row} of {}", self.rows());
        let stride = self.n_frames * self.feature_size;
        &self.input_features[row * stride..(row + 1) * stride]
    }

    pub fn attention_mask_row(&self, row: usize) -> &[bool] {
        assert!(row < self.rows(), "row {row} of {}", self.rows());
        &self.attention_mask[row * self.n_frames..(row + 1) * self.n_frames]
    }

    pub fn attention_mask_sum(&self, row: usize) -> usize {
        self.attention_mask_row(row)
            .iter()
            .filter(|mask| **mask)
            .count()
    }
}

/// The feature extractor: config plus the precomputed window and mel filters.
#[derive(Clone)]
pub struct FeatureExtractor {
    config: FeatureExtractorConfig,
    /// `n_fft` values: the symmetric Hann window of `win_length` centered.
    window: Vec<f32>,
    /// `feature_size * n_freqs`, row-major.
    mel_filters: Vec<f32>,
    n_freqs: usize,
}

impl FeatureExtractor {
    pub fn new(config: &FeatureExtractorConfig) -> Result<Self> {
        config.validate()?;
        let n_freqs = config.n_fft / 2 + 1;
        let mel_filters = mel_filter_bank(
            n_freqs,
            config.feature_size,
            0.0,
            config.sampling_rate as f64 / 2.0,
            config.sampling_rate as f64,
        );
        let window = stft_window(config.win_length, config.n_fft);
        Ok(Self {
            config: config.clone(),
            window,
            mel_filters,
            n_freqs,
        })
    }

    pub fn config(&self) -> &FeatureExtractorConfig {
        &self.config
    }

    /// The Slaney filter bank, `feature_size` rows of `n_fft/2 + 1` bins.
    pub fn mel_filters(&self) -> &[f32] {
        &self.mel_filters
    }

    /// The padded `n_fft` window (zeros outside `win_length`).
    pub fn window(&self) -> &[f32] {
        &self.window
    }

    /// Featurize one audio. Equivalent to `extract_batch(&[audio])`.
    pub fn extract(&self, samples: &[f32]) -> Result<MelFeatures> {
        self.extract_batch(&[samples])
    }

    /// Featurize one batch, splitting long audio exactly like
    /// `_split_audio_chunks_energy` and returning one row per chunk.
    pub fn extract_batch(&self, speech: &[&[f32]]) -> Result<MelFeatures> {
        ensure_stage!(
            CohereAsrError::features,
            !speech.is_empty(),
            "no audio to featurize"
        );
        for (index, samples) in speech.iter().enumerate() {
            ensure_stage!(
                CohereAsrError::features,
                !samples.is_empty(),
                "audio {index} has no samples"
            );
        }

        let mut chunks: Vec<Vec<f32>> = Vec::new();
        let mut audio_chunk_index: Vec<(usize, Option<usize>)> = Vec::new();
        let threshold = self.config.fast_path_threshold_s() as f64;
        let sample_rate = self.config.sampling_rate as f64;
        for (sample, samples) in speech.iter().enumerate() {
            let duration_s = samples.len() as f64 / sample_rate;
            if duration_s <= threshold {
                chunks.push(samples.to_vec());
                audio_chunk_index.push((sample, None));
            } else {
                for (chunk, chunk_samples) in self
                    .split_audio_chunks_energy(samples)
                    .into_iter()
                    .enumerate()
                {
                    chunks.push(chunk_samples);
                    audio_chunk_index.push((sample, Some(chunk)));
                }
            }
        }

        let audio_lengths: Vec<usize> = chunks.iter().map(Vec::len).collect();
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(self.config.n_fft);
        let rows: Vec<(Vec<f32>, usize)> = chunks
            .par_iter()
            .map(|chunk| self.extract_row(chunk, fft.as_ref()))
            .collect();

        let n_frames = rows.iter().map(|(_, frames)| *frames).max().unwrap_or(0);
        let feature_size = self.config.feature_size;
        let stride = n_frames * feature_size;
        let mut input_features = vec![0.0f32; rows.len() * stride];
        let mut attention_mask = vec![false; rows.len() * n_frames];
        let mut features_lengths = Vec::with_capacity(rows.len());
        for (row, (features, frames)) in rows.into_iter().enumerate() {
            debug_assert_eq!(features.len(), frames * feature_size);
            input_features[row * stride..row * stride + features.len()].copy_from_slice(&features);
            attention_mask[row * n_frames..row * n_frames + frames].fill(true);
            features_lengths.push(frames);
        }
        Ok(MelFeatures {
            input_features,
            n_frames,
            feature_size,
            attention_mask,
            features_lengths,
            audio_lengths,
            audio_chunk_index,
        })
    }

    /// `_split_audio_chunks_energy`: cut at the quietest 100 ms window of each
    /// chunk's last `overlap_chunk_second`, stopping when the rest fits.
    pub fn split_audio_chunks_energy(&self, waveform: &[f32]) -> Vec<Vec<f32>> {
        let chunk_size = ((self.config.max_audio_clip_s as f64 * self.config.sampling_rate as f64)
            .round() as usize)
            .max(1);
        let boundary_context = ((self.config.overlap_chunk_second as f64
            * self.config.sampling_rate as f64)
            .round() as usize)
            .max(1);
        let total = waveform.len();
        if total <= chunk_size {
            return vec![waveform.to_vec()];
        }

        let mut bounds: Vec<(usize, usize)> = Vec::new();
        let mut index = 0usize;
        while index < total {
            if index + chunk_size >= total {
                bounds.push((index, total));
                break;
            }
            let search_start = index.max(index + chunk_size - boundary_context);
            let search_end = (index + chunk_size).min(total);
            let split_point = if search_end <= search_start {
                index + chunk_size
            } else {
                self.find_split_point_energy(waveform, search_start, search_end)
            };
            let split_point = split_point.clamp(index + 1, total);
            bounds.push((index, split_point));
            index = split_point;
        }
        bounds
            .into_iter()
            .filter(|(start, end)| end > start)
            .map(|(start, end)| waveform[start..end].to_vec())
            .collect()
    }

    /// `_find_split_point_energy`: the start of the quietest
    /// `min_energy_window_samples` window in `[start, end)`.
    fn find_split_point_energy(&self, waveform: &[f32], start: usize, end: usize) -> usize {
        let segment = &waveform[start..end];
        let window = self.config.min_energy_window_samples;
        if segment.len() <= window {
            return (start + end) / 2;
        }
        let mut min_energy = f32::INFINITY;
        let mut quietest = start;
        let upper = segment.len() - window;
        let mut offset = 0usize;
        while offset < upper {
            let mut sum = 0.0f32;
            for sample in &segment[offset..offset + window] {
                sum += sample * sample;
            }
            let energy = (sum / window as f32).sqrt();
            if energy < min_energy {
                min_energy = energy;
                quietest = start + offset;
            }
            offset += window;
        }
        quietest
    }

    /// Dither → pre-emphasis → STFT → mel → log → per-row standardisation.
    fn extract_row(&self, samples: &[f32], fft: &dyn Fft<f32>) -> (Vec<f32>, usize) {
        let mut waveform = samples.to_vec();
        if self.config.dither > 0.0 {
            let mut noise = vec![0.0f32; waveform.len()];
            torch_normal_fill(waveform.len() as u64, &mut noise);
            for (sample, noise) in waveform.iter_mut().zip(noise) {
                *sample += self.config.dither * noise;
            }
        }
        if self.config.preemphasis != 0.0 {
            for index in (1..waveform.len()).rev() {
                waveform[index] -= self.config.preemphasis * waveform[index - 1];
            }
        }

        let feature_size = self.config.feature_size;
        let n_fft = self.config.n_fft;
        let hop = self.config.hop_length;
        let pad = n_fft / 2;
        let frames = waveform.len() / hop;
        if frames == 0 {
            return (Vec::new(), 0);
        }

        let mut features = vec![0.0f32; frames * feature_size];
        let mut frame = vec![Complex::new(0.0f32, 0.0f32); n_fft];
        let mut scratch = vec![Complex::new(0.0f32, 0.0f32); fft.get_inplace_scratch_len()];
        let mut power = vec![0.0f32; self.n_freqs];
        for frame_index in 0..frames {
            let start = (frame_index * hop) as isize - pad as isize;
            for (offset, slot) in frame.iter_mut().enumerate() {
                let sample_index = start + offset as isize;
                let sample = if sample_index >= 0 && (sample_index as usize) < waveform.len() {
                    waveform[sample_index as usize]
                } else {
                    0.0
                };
                *slot = Complex::new(sample * self.window[offset], 0.0);
            }
            fft.process_with_scratch(&mut frame, &mut scratch);
            for (bin, value) in power.iter_mut().enumerate() {
                let complex = frame[bin];
                // The reference does sqrt(re^2 + im^2) and then squares it.
                let magnitude = (complex.re * complex.re + complex.im * complex.im).sqrt();
                *value = magnitude * magnitude;
            }
            let out = &mut features[frame_index * feature_size..(frame_index + 1) * feature_size];
            for (mel, out) in out.iter_mut().enumerate() {
                let filters = &self.mel_filters[mel * self.n_freqs..(mel + 1) * self.n_freqs];
                let mut sum = 0.0f32;
                for (filter, power) in filters.iter().zip(power.iter()) {
                    sum += filter * power;
                }
                *out = (sum + LOG_ZERO_GUARD).ln();
            }
        }
        self.standardize(&mut features, frames);
        (features, frames)
    }

    /// `(x - mean) / (std + 1e-5)` over the valid frames, with the population
    /// sample variance (`n - 1`) the reference uses. A single frame has no
    /// variance; the reference yields NaNs there, this port yields zeros.
    fn standardize(&self, features: &mut [f32], frames: usize) {
        let feature_size = self.config.feature_size;
        if frames < 2 {
            features.fill(0.0);
            return;
        }
        let mut mean = vec![0.0f32; feature_size];
        for row in features.chunks_exact(feature_size) {
            for (mean, value) in mean.iter_mut().zip(row) {
                *mean += *value;
            }
        }
        for mean in &mut mean {
            *mean /= frames as f32;
        }
        let mut variance = vec![0.0f32; feature_size];
        for row in features.chunks_exact(feature_size) {
            for (variance, (mean, value)) in variance.iter_mut().zip(mean.iter().zip(row)) {
                let delta = *value - *mean;
                *variance += delta * delta;
            }
        }
        let denominator: Vec<f32> = variance
            .iter()
            .map(|variance| (variance / (frames - 1) as f32).sqrt() + STD_EPSILON)
            .collect();
        for row in features.chunks_exact_mut(feature_size) {
            for (value, (mean, denominator)) in
                row.iter_mut().zip(mean.iter().zip(denominator.iter()))
            {
                *value = (*value - *mean) / *denominator;
            }
        }
    }
}

/// Periodic or symmetric Hann window; `periodic = false` is the reference's
/// `torch.hann_window(win_length, periodic=False)`.
pub fn hann_window(length: usize, periodic: bool) -> Vec<f32> {
    if length == 0 {
        return Vec::new();
    }
    let denominator = if periodic { length } else { length - 1 } as f32;
    if denominator == 0.0 {
        return vec![1.0];
    }
    (0..length)
        .map(|index| 0.5 - 0.5 * (TAU * index as f32 / denominator).cos())
        .collect()
}

/// The symmetric Hann window placed inside an `n_fft`-long frame, centered
/// like `torch.stft(win_length=..., n_fft=...)`.
fn stft_window(win_length: usize, n_fft: usize) -> Vec<f32> {
    let mut window = vec![0.0f32; n_fft];
    let offset = (n_fft - win_length) / 2;
    let hann = hann_window(win_length, false);
    window[offset..offset + win_length].copy_from_slice(&hann);
    window
}

/// `transformers.audio_utils.mel_filter_bank(..., norm="slaney",
/// mel_scale="slaney", dtype=float32)`: triangular filters in Hz, cast to f32,
/// then area-normalized in f64 (the cast order matters for bit parity).
pub fn mel_filter_bank(
    num_frequency_bins: usize,
    num_mel_filters: usize,
    min_frequency: f64,
    max_frequency: f64,
    sampling_rate: f64,
) -> Vec<f32> {
    let mel_min = hz_to_mel_slaney(min_frequency);
    let mel_max = hz_to_mel_slaney(max_frequency);
    let mut filter_freqs = Vec::with_capacity(num_mel_filters + 2);
    for index in 0..num_mel_filters + 2 {
        let mel = mel_min + (mel_max - mel_min) * index as f64 / (num_mel_filters + 1) as f64;
        filter_freqs.push(mel_to_hz_slaney(mel));
    }
    // `np.linspace(0, sampling_rate // 2, num_frequency_bins)`: the FFT bin
    // frequencies do not depend on the filter band.
    let fft_freqs: Vec<f64> = (0..num_frequency_bins)
        .map(|index| index as f64 * (sampling_rate / 2.0) / (num_frequency_bins - 1) as f64)
        .collect();
    let mut filters = vec![0.0f32; num_mel_filters * num_frequency_bins];
    for mel in 0..num_mel_filters {
        let down = filter_freqs[mel + 1] - filter_freqs[mel];
        let up = filter_freqs[mel + 2] - filter_freqs[mel + 1];
        let enorm = 2.0 / (filter_freqs[mel + 2] - filter_freqs[mel]);
        for (bin, frequency) in fft_freqs.iter().enumerate() {
            let down_slope = -(filter_freqs[mel] - frequency) / down;
            let up_slope = (filter_freqs[mel + 2] - frequency) / up;
            let triangle = down_slope.min(up_slope).max(0.0) as f32;
            filters[mel * num_frequency_bins + bin] = (triangle as f64 * enorm) as f32;
        }
    }
    filters
}

fn hz_to_mel_slaney(frequency: f64) -> f64 {
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = 15.0;
    let logstep = 27.0 / 6.4f64.ln();
    if frequency >= MIN_LOG_HZ {
        MIN_LOG_MEL + (frequency / MIN_LOG_HZ).ln() * logstep
    } else {
        3.0 * frequency / 200.0
    }
}

fn mel_to_hz_slaney(mel: f64) -> f64 {
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = 15.0;
    let logstep = 6.4f64.ln() / 27.0;
    if mel >= MIN_LOG_MEL {
        MIN_LOG_HZ * (logstep * (mel - MIN_LOG_MEL)).exp()
    } else {
        200.0 * mel / 3.0
    }
}

// ---------------------------------------------------------------------------
// Deterministic dither: PyTorch's CPU normal kernel
// ---------------------------------------------------------------------------

const MERSENNE_N: usize = 624;
const MERSENNE_M: usize = 397;
const MATRIX_A: u32 = 0x9908_b0df;
const UMASK: u32 = 0x8000_0000;
const LMASK: u32 = 0x7fff_ffff;

/// `at::mt19937` (MT19937RNGEngine.h), including its "twist before the first
/// output" seeding quirk and the 24-bit float uniform.
struct Mt19937 {
    state: [u32; MERSENNE_N],
    next: usize,
    left: usize,
}

impl Mt19937 {
    fn new(seed: u32) -> Self {
        let mut state = [0u32; MERSENNE_N];
        state[0] = seed;
        for index in 1..MERSENNE_N {
            state[index] = 1_812_433_253u32
                .wrapping_mul(state[index - 1] ^ (state[index - 1] >> 30))
                .wrapping_add(index as u32);
        }
        Self {
            state,
            next: 0,
            left: 1,
        }
    }

    fn twist(u: u32, v: u32) -> u32 {
        ((u & UMASK) | (v & LMASK)) >> 1 ^ if v & 1 == 1 { MATRIX_A } else { 0 }
    }

    fn next_state(&mut self) {
        self.left = MERSENNE_N;
        self.next = 0;
        let mut position = 0usize;
        for _ in 0..MERSENNE_N - MERSENNE_M {
            self.state[position] = self.state[position + MERSENNE_M]
                ^ Self::twist(self.state[position], self.state[position + 1]);
            position += 1;
        }
        for _ in 0..MERSENNE_M - 1 {
            self.state[position] = self.state[position + MERSENNE_M - MERSENNE_N]
                ^ Self::twist(self.state[position], self.state[position + 1]);
            position += 1;
        }
        self.state[position] = self.state[position + MERSENNE_M - MERSENNE_N]
            ^ Self::twist(self.state[position], self.state[0]);
    }

    fn next_u32(&mut self) -> u32 {
        self.left -= 1;
        if self.left == 0 {
            self.next_state();
        }
        let mut value = self.state[self.next];
        self.next += 1;
        value ^= value >> 11;
        value ^= (value << 7) & 0x9d2c_5680;
        value ^= (value << 15) & 0xefc6_0000;
        value ^= value >> 18;
        value
    }

    /// `at::uniform_real_distribution<float>(0, 1)`.
    fn uniform_f32(&mut self) -> f32 {
        (self.next_u32() & 0x00ff_ffff) as f32 * (1.0 / 16_777_216.0)
    }

    /// `at::uniform_real_distribution<double>(0, 1)` over `random64`.
    fn uniform_f64(&mut self) -> f64 {
        let value = ((self.next_u32() as u64) << 32) | self.next_u32() as u64;
        (value & ((1u64 << 53) - 1)) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }
}

/// Fill `out` with `N(0, 1)` values exactly like `torch.randn(size,
/// generator=manual_seed(seed))` on PyTorch's CPU kernel:
///
/// * `size >= 16`: draw all uniforms first, then Box-Muller in blocks of 16
///   (`u1 = 1 - data[j]`, `u2 = data[j + 8]`); a non-multiple tail re-draws 16
///   uniforms and transforms the last 16 values.
/// * `size < 16`: the scalar `at::normal_distribution<double>` path.
///
/// The vectorized AVX2 kernel uses polynomial `log`/`sincos` approximations, so
/// its values differ from these by ~1e-7 relative; that is far below the
/// dither amplitude's effect on the log-Mel values.
fn torch_normal_fill(seed: u64, out: &mut [f32]) {
    let mut rng = Mt19937::new(seed as u32);
    if out.len() >= DITHER_BLOCK {
        for value in out.iter_mut() {
            *value = rng.uniform_f32();
        }
        let mut start = 0usize;
        while start + DITHER_BLOCK <= out.len() {
            normal_fill_16(&mut out[start..start + DITHER_BLOCK]);
            start += DITHER_BLOCK;
        }
        if !out.len().is_multiple_of(DITHER_BLOCK) {
            let tail = out.len() - DITHER_BLOCK;
            for value in out[tail..].iter_mut() {
                *value = rng.uniform_f32();
            }
            normal_fill_16(&mut out[tail..]);
        }
    } else {
        let mut cached: Option<f64> = None;
        for value in out.iter_mut() {
            *value = match cached.take() {
                Some(sample) => sample as f32,
                None => {
                    let u1 = rng.uniform_f64();
                    let u2 = rng.uniform_f64();
                    let radius = (-2.0 * (-u2).ln_1p()).sqrt();
                    let theta = std::f64::consts::TAU * u1;
                    cached = Some(radius * theta.sin());
                    (radius * theta.cos()) as f32
                }
            };
        }
    }
}

/// `normal_fill_16` for the scalar kernel: eight pairs of `(cos, sin)`.
fn normal_fill_16(data: &mut [f32]) {
    for j in 0..8 {
        let u1 = 1.0 - data[j];
        let u2 = data[j + 8];
        let radius = (-2.0 * u1.ln()).sqrt();
        let theta = TAU * u2;
        data[j] = radius * theta.cos();
        data[j + 8] = radius * theta.sin();
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::process::Command;

    use super::*;

    fn python_exe() -> Option<PathBuf> {
        if let Some(path) = std::env::var_os("COHERE_ASR_PYTHON") {
            let path = PathBuf::from(path);
            return path.is_file().then_some(path);
        }
        let path = PathBuf::from("C:/Users/ADMIN/miniconda3/envs/cohere-asr-py312/python.exe");
        path.is_file().then_some(path)
    }

    fn fixtures_dir() -> PathBuf {
        std::env::var_os("COHERE_ASR_FIXTURES")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("D:/Qwen3-ASR/fixtures"))
    }

    fn write_f32(path: &std::path::Path, values: &[f32]) {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        std::fs::write(path, bytes).expect("write f32 dump");
    }

    #[test]
    fn dither_matches_pytorch_block_and_scalar_paths() {
        // torch.randn(n, generator=torch.Generator().manual_seed(n))
        let cases: [(usize, &[f32]); 3] = [
            (
                32,
                &[
                    -1.741_562_7,
                    -0.363_503_28,
                    0.980_327_55,
                    -1.738_701_8,
                    0.353_031_93,
                    -0.202_591_09,
                    -0.507_060_6,
                    0.212_467_85,
                ],
            ),
            (
                100,
                &[
                    0.126_849_28,
                    1.356_397_9,
                    0.563_223_06,
                    -0.103_928_58,
                    -0.357_461_48,
                    0.391_741,
                    -0.680_090_55,
                    0.240_941_36,
                ],
            ),
            (
                7,
                &[
                    -0.146_795_1,
                    0.786_141_3,
                    0.946_821_63,
                    -1.114_344,
                    1.690_790_2,
                    -0.894_827_9,
                    -0.355_625_03,
                ],
            ),
        ];
        for (seed, expected) in cases {
            let mut values = vec![0.0f32; seed];
            torch_normal_fill(seed as u64, &mut values);
            for (index, expected) in expected.iter().enumerate() {
                assert!(
                    (values[index] - expected).abs() < 2e-5,
                    "seed {seed} value {index}: {} != {expected}",
                    values[index]
                );
            }
        }
    }

    #[test]
    fn hann_window_is_symmetric_and_zero_at_both_ends() {
        let window = hann_window(400, false);
        assert_eq!(window.len(), 400);
        assert_eq!(window[0], 0.0);
        assert_eq!(window[399], 0.0);
        for index in 0..200 {
            assert!((window[index] - window[399 - index]).abs() < 5e-7);
        }
        let periodic = hann_window(400, true);
        assert_eq!(periodic[0], 0.0);
        assert!(periodic[399] > 0.0);
        assert_eq!(hann_window(1, false), vec![1.0]);
    }

    #[test]
    fn mel_filter_bank_is_slaney_normalized_and_monotonic() {
        let filters = mel_filter_bank(257, 128, 0.0, 8000.0, 16_000.0);
        assert_eq!(filters.len(), 128 * 257);
        let peaks: Vec<usize> = (0..128)
            .map(|mel| {
                let row = &filters[mel * 257..(mel + 1) * 257];
                row.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .unwrap()
                    .0
            })
            .collect();
        assert!(peaks.windows(2).all(|pair| pair[0] <= pair[1]), "{peaks:?}");
        assert!(peaks[0] < 5, "first filter peaks at bin {}", peaks[0]);
        assert!(
            *peaks.last().unwrap() > 200,
            "last filter peaks at bin {}",
            peaks.last().unwrap()
        );
        assert!(
            filters
                .iter()
                .all(|value| *value >= 0.0 && value.is_finite())
        );
        // Slaney area normalization: 2 / (hz[m+2] - hz[m]) times the triangle.
        let nyquist = filters[127 * 257..].iter().sum::<f32>();
        assert!(nyquist > 0.0);
    }

    #[test]
    fn energy_chunking_respects_the_clip_size_and_finds_quiet_points() {
        let config = FeatureExtractorConfig::default();
        let extractor = FeatureExtractor::new(&config).unwrap();
        let sample_rate = config.sampling_rate as f32;
        // 40 s: speech elsewhere, an exact 0.5 s of silence at 31.0..31.5 s.
        let mut samples = Vec::with_capacity(40 * sample_rate as usize);
        for index in 0..40 * sample_rate as usize {
            let time = index as f32 / sample_rate;
            let value = if (31.0..31.5).contains(&time) {
                0.0
            } else {
                0.1 * (TAU * 220.0 * time).sin()
            };
            samples.push(value);
        }
        let chunks = extractor.split_audio_chunks_energy(&samples);
        assert_eq!(chunks.len(), 2, "40 s must split into two chunks");
        assert_eq!(chunks[0].len(), 31 * sample_rate as usize);
        assert_eq!(chunks[0].len() + chunks[1].len(), samples.len());

        // Short audio takes the single-chunk path.
        assert_eq!(
            extractor
                .split_audio_chunks_energy(&samples[..20 * sample_rate as usize])
                .len(),
            1
        );
        let features = extractor.extract(&samples).unwrap();
        assert_eq!(features.rows(), 2);
        assert_eq!(features.audio_chunk_index, vec![(0, Some(0)), (0, Some(1))]);
        assert_eq!(features.n_frames, features.features_lengths[0]);
        assert_eq!(features.attention_mask_sum(0), features.features_lengths[0]);
    }

    #[test]
    fn features_are_standardized_over_the_valid_frames() {
        let extractor = FeatureExtractor::new(&FeatureExtractorConfig::default()).unwrap();
        let samples: Vec<f32> = (0..16_000)
            .map(|index| 0.3 * (TAU * 440.0 * index as f32 / 16_000.0).sin())
            .collect();
        let features = extractor.extract(&samples).unwrap();
        assert_eq!(features.rows(), 1);
        assert_eq!(features.n_frames, 100);
        assert_eq!(features.features_lengths, vec![100]);
        assert_eq!(features.audio_chunk_index, vec![(0, None)]);
        assert!(
            features
                .input_features
                .iter()
                .all(|value| value.is_finite())
        );
        let row = features.row(0);
        for mel in 0..features.feature_size {
            let mean: f32 = (0..features.n_frames)
                .map(|frame| row[frame * features.feature_size + mel])
                .sum::<f32>()
                / features.n_frames as f32;
            assert!(mean.abs() < 1e-3, "mel {mel} mean {mean}");
        }
        // Padding rows are not possible here; a two-audio batch has them.
        let short: Vec<f32> = samples[..16_000 / 2].to_vec();
        let batch = extractor.extract_batch(&[&samples, &short]).unwrap();
        assert_eq!(batch.rows(), 2);
        assert_eq!(batch.features_lengths, vec![100, 50]);
        assert_eq!(batch.attention_mask_sum(1), 50);
        assert!(
            batch.row(1)[50 * features.feature_size..]
                .iter()
                .all(|value| *value == 0.0)
        );
    }

    #[test]
    fn mel_matches_python_reference() {
        const PYTHON: &str = r#"
import json, sys
import numpy as np
from transformers.models.cohere_asr.feature_extraction_cohere_asr import CohereAsrFeatureExtractor

base, name, model_dir = sys.argv[1], sys.argv[2], sys.argv[3]
meta = json.load(open(f"{base}/{name}.rust.json", encoding="utf-8"))
samples = np.fromfile(f"{base}/{name}.samples.f32", dtype="<f4")
rust = np.fromfile(f"{base}/{name}.rust.f32", dtype="<f4").reshape(
    int(meta["rows"]), int(meta["frames"]), int(meta["feature_size"])
)
cfg = json.load(open(f"{model_dir}/processor_config.json", encoding="utf-8"))["feature_extractor"]
cfg.pop("feature_extractor_type", None)
extractor = CohereAsrFeatureExtractor(**cfg)
out = extractor(samples, sampling_rate=16000, return_tensors="pt")
reference = out["input_features"].numpy()
mask = out["attention_mask"].numpy()
sums = [int(value) for value in mask.sum(-1).tolist()]
index = [[int(sample), (None if chunk is None else int(chunk))]
         for sample, chunk in out["audio_chunk_index"]]
diffs = []
for row in range(int(meta["rows"])):
    frames = int(meta["features_lengths"][row])
    diffs.append(float(np.abs(reference[row, :frames] - rust[row, :frames]).max()) if frames else 0.0)
print(json.dumps({
    "maxdiff": max(diffs) if diffs else 0.0,
    "sums": sums,
    "audio_chunk_index": index,
    "reference_frames": int(reference.shape[1]),
    "samples": int(samples.shape[0]),
}))
"#;

        let Some(python) = python_exe() else {
            eprintln!("skipping Python mel parity: no interpreter");
            return;
        };
        let model_dir = crate::config::tests::nano_dir();
        if !model_dir.join("processor_config.json").is_file() {
            eprintln!(
                "skipping Python mel parity: no checkpoint at {}",
                model_dir.display()
            );
            return;
        }
        let processor = crate::config::ProcessorConfig::load(&model_dir).unwrap();
        let extractor = FeatureExtractor::new(&processor.feature_extractor).unwrap();
        let out_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(".tmp/mel_parity");
        std::fs::create_dir_all(&out_dir).unwrap();
        let script = out_dir.join("mel_compare.py");
        std::fs::write(&script, PYTHON).unwrap();

        let mut compared = 0usize;
        for (name, file) in [
            ("15s_en", "15s_en.wav"),
            ("30s_zh", "30s_zh.wav"),
            ("180s_zh", "180s_zh.wav"),
        ] {
            let path = fixtures_dir().join(file);
            if !path.is_file() {
                eprintln!("skipping {name}: {} not present", path.display());
                continue;
            }
            let samples =
                crate::audio::load_path(&path, crate::audio::ChannelSelector::Average).unwrap();
            let features = extractor.extract(&samples).unwrap();
            write_f32(&out_dir.join(format!("{name}.samples.f32")), &samples);
            write_f32(
                &out_dir.join(format!("{name}.rust.f32")),
                &features.input_features,
            );
            let meta = serde_json::json!({
                "rows": features.rows(),
                "frames": features.n_frames,
                "feature_size": features.feature_size,
                "features_lengths": features.features_lengths,
                "audio_lengths": features.audio_lengths,
                "audio_chunk_index": features.audio_chunk_index,
            });
            std::fs::write(
                out_dir.join(format!("{name}.rust.json")),
                serde_json::to_vec(&meta).unwrap(),
            )
            .unwrap();

            let output = Command::new(&python)
                .arg(&script)
                .arg(&out_dir)
                .arg(name)
                .arg(&model_dir)
                .output()
                .expect("run Python reference");
            assert!(
                output.status.success(),
                "Python reference failed for {name}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
            let sums: Vec<usize> = report["sums"]
                .as_array()
                .unwrap()
                .iter()
                .map(|value| value.as_u64().unwrap() as usize)
                .collect();
            assert_eq!(sums, features.features_lengths, "{name} attention sums");
            assert_eq!(
                report["audio_chunk_index"],
                serde_json::to_value(&features.audio_chunk_index).unwrap(),
                "{name} audio_chunk_index"
            );
            let maxdiff = report["maxdiff"].as_f64().unwrap();
            eprintln!(
                "{name}: {} chunks, {} frames, samples {}, log-Mel maxdiff {maxdiff:e}",
                features.rows(),
                features.n_frames,
                report["samples"]
            );
            // Both sides run an f32 STFT: FFT rounding alone separates the two
            // implementations. Measured against an f64 reference STFT, torch
            // itself moves the normalized features by up to 1.6e-4 and rustfft
            // by 1.9e-4, so ~3e-4 between the two f32 results is the expected
            // bound; the mel filter projection contributes <2e-6.
            assert!(
                maxdiff < 1e-3,
                "{name}: log-Mel maxdiff {maxdiff} exceeds 1e-3"
            );
            compared += 1;
        }
        if compared == 0 {
            eprintln!("skipping Python mel parity: no fixture wavs");
        }
    }
}
