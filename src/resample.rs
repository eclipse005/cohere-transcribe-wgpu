//! Pure-Rust polyphase windowed-sinc resampler (Kaiser window).
//!
//! Filter design (ported from quickasr's resampler): with `out:in = L:M` in
//! lowest terms, output `i` lies at input position `i * M / L`, so only `L`
//! fractional phases occur and the Kaiser-windowed sinc filter for each phase
//! is precomputed once. A phase's row is normalised to sum to 1.
//!
//! Band shaping for speech: 48 zero crossings on each side and Kaiser beta 6.8
//! keep the passband flat to 7.6 kHz (for a 16 kHz target), -2.4 dB at 7.9 kHz
//! (the top mel bins stay populated) and attenuate above 8.45 kHz by > 75 dB.
//! Unlike a brickwall Nyquist filter, it trades a small amount of aliasing near
//! 8 kHz for keeping the 7.6-8 kHz mel bands intact.

use std::fmt;

pub const MIN_RATE: u32 = 4_000;
pub const MAX_RATE: u32 = 384_000;

const ZEROS: f64 = 48.0;
const BETA: f64 = 6.8;

/// Maximum size of a precomputed polyphase filter table (64 MiB). Common rates
/// are tiny (48k->16k: 1 KiB, 44.1k->16k: 166 KiB, 44099->16k: 16 MiB), while
/// pathological coprime pairs like 384000->383999 would exceed 140 MiB.
const MAX_TABLE_BYTES: usize = 64 * 1024 * 1024;

/// Sample-rate or filter-table error from [`Resampler`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResampleError {
    /// Sample rate outside `4000..=384000` Hz.
    InvalidSampleRate(u32),
    /// Precomputed polyphase filter table would exceed [`MAX_TABLE_BYTES`].
    TableTooLarge {
        in_rate: u32,
        out_rate: u32,
        bytes: usize,
    },
}

impl fmt::Display for ResampleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidSampleRate(rate) => write!(
                f,
                "sample rate {rate} Hz out of supported range {MIN_RATE}..={MAX_RATE} Hz"
            ),
            Self::TableTooLarge {
                in_rate,
                out_rate,
                bytes,
            } => write!(
                f,
                "resampler filter table for {in_rate}->{out_rate} Hz needs {bytes} bytes (limit {MAX_TABLE_BYTES})"
            ),
        }
    }
}

impl std::error::Error for ResampleError {}

/// Stateful mono resampler. However input is cut into `process` calls, the
/// concatenated `process` + `finish` output is bit-identical to converting it
/// all at once and has exactly `floor(total * out_rate / in_rate)` samples.
pub struct Resampler {
    passthrough: bool,
    l: u64,
    m: u64,
    half: usize,
    taps: usize,
    table: Vec<f32>,
    /// Buffered input still reachable by future outputs; `in_base` is the
    /// absolute input sample index of `in_buf[0]`.
    in_buf: Vec<f32>,
    in_base: i64,
    total: u64,
    next: u64,
}

impl Resampler {
    pub fn new(in_rate: u32, out_rate: u32) -> Result<Self, ResampleError> {
        for r in [in_rate, out_rate] {
            if !(MIN_RATE..=MAX_RATE).contains(&r) {
                return Err(ResampleError::InvalidSampleRate(r));
            }
        }
        if in_rate == out_rate {
            return Ok(Self {
                passthrough: true,
                l: 1,
                m: 1,
                half: 0,
                taps: 0,
                table: Vec::new(),
                in_buf: Vec::new(),
                in_base: 0,
                total: 0,
                next: 0,
            });
        }
        let gcd = gcd(in_rate, out_rate);
        let l = (out_rate / gcd) as u64;
        let m = (in_rate / gcd) as u64;
        let scale = if in_rate > out_rate {
            out_rate as f64 / in_rate as f64
        } else {
            1.0
        };
        let half = (ZEROS / scale).ceil() as usize;
        let taps = 2 * half;
        let table_elems = (l as usize)
            .checked_mul(taps)
            .ok_or(ResampleError::TableTooLarge {
                in_rate,
                out_rate,
                bytes: usize::MAX,
            })?;
        let table_bytes =
            table_elems
                .checked_mul(std::mem::size_of::<f32>())
                .ok_or(ResampleError::TableTooLarge {
                    in_rate,
                    out_rate,
                    bytes: usize::MAX,
                })?;
        if table_bytes > MAX_TABLE_BYTES {
            return Err(ResampleError::TableTooLarge {
                in_rate,
                out_rate,
                bytes: table_bytes,
            });
        }
        let mut table = Vec::with_capacity(table_elems);
        for p in 0..l {
            let frac = p as f64 / l as f64;
            let mut row = Vec::with_capacity(taps);
            let mut sum = 0.0f64;
            for k in 0..taps {
                let d = k as f64 - half as f64 + 1.0 - frac;
                let x = std::f64::consts::PI * d * scale;
                let u = d / half as f64;
                let sinc = if x.abs() < 1e-9 { 1.0 } else { x.sin() / x };
                let window = if u * u < 1.0 {
                    bessel_i0(BETA * (1.0 - u * u).sqrt())
                } else {
                    0.0
                };
                let v = sinc * window;
                row.push(v);
                sum += v;
            }
            table.extend(row.into_iter().map(|v| (v / sum) as f32));
        }

        // Silence before the start of the stream.
        Ok(Self {
            passthrough: false,
            l,
            m,
            half,
            taps,
            table,
            in_buf: vec![0.0f32; half],
            in_base: -(half as i64),
            total: 0,
            next: 0,
        })
    }

    /// Feed the next input samples; returns all outputs computable so far.
    pub fn process(&mut self, input: &[f32]) -> Vec<f32> {
        if self.passthrough {
            self.total += input.len() as u64;
            return input.to_vec();
        }
        self.run(input, false)
    }

    /// Flush the remaining tail of the signal. Consumes the resampler.
    pub fn finish(mut self) -> Vec<f32> {
        if self.passthrough {
            return Vec::new();
        }
        self.run(&[], true)
    }

    #[cfg(test)]
    fn convert_whole(&mut self, input: &[f32]) -> Vec<f32> {
        self.in_buf.clear();
        self.in_buf.resize(self.half, 0.0);
        self.in_base = -(self.half as i64);
        self.total = 0;
        self.next = 0;
        let mut out = self.process(input);
        if !self.passthrough {
            out.extend(self.run(&[], true));
        }
        out
    }

    fn run(&mut self, input: &[f32], end: bool) -> Vec<f32> {
        let pad = if end { self.half } else { 0 };
        self.in_buf.reserve(input.len() + pad);
        self.in_buf.extend_from_slice(input);
        if pad != 0 {
            self.in_buf.resize(self.in_buf.len() + pad, 0.0);
        }
        self.total += input.len() as u64;

        // Output i needs input up to floor(i * M / L) + half.
        let avail = self.in_base + (self.in_buf.len() as i64) - self.half as i64;
        let mut stop = if avail <= 0 {
            0
        } else {
            ((avail as u64) * self.l).div_ceil(self.m)
        };
        if end {
            stop = self.total * self.l / self.m;
        }
        let count = stop.saturating_sub(self.next) as usize;
        let mut out = Vec::with_capacity(count);

        for _ in 0..count {
            let at = self.next * self.m;
            let pos = (at / self.l) as i64;
            let phase = (at % self.l) as usize;
            let row = &self.table[phase * self.taps..(phase + 1) * self.taps];
            let start = (pos - self.half as i64 + 1 - self.in_base) as usize;
            let x = &self.in_buf[start..start + self.taps];
            // Fixed summation order for a given output index: results do not
            // depend on how the input was cut into process() calls.
            let mut acc = [0.0f32; 4];
            let mut idx = 0;
            while idx + 4 <= self.taps {
                acc[0] += row[idx] * x[idx];
                acc[1] += row[idx + 1] * x[idx + 1];
                acc[2] += row[idx + 2] * x[idx + 2];
                acc[3] += row[idx + 3] * x[idx + 3];
                idx += 4;
            }
            let mut y = (acc[0] + acc[1]) + (acc[2] + acc[3]);
            while idx < self.taps {
                y += row[idx] * x[idx];
                idx += 1;
            }
            out.push(y);
            self.next += 1;
        }

        // Drop input samples no later output reaches.
        let keep = (self.next * self.m / self.l) as i64 - self.half as i64 + 1 - self.in_base;
        let keep = keep.clamp(0, self.in_buf.len() as i64) as usize;
        if keep > 0 {
            self.in_buf.drain(..keep);
            self.in_base += keep as i64;
        }
        out
    }
}

/// Resample a whole mono clip. Both rates must be in `4000..=384000` Hz.
/// Output length is `floor(len * to / from)` (or `samples` unchanged when
/// `from == to` or empty).
pub fn resample(samples: &[f32], from: u32, to: u32) -> Result<Vec<f32>, ResampleError> {
    if from == to || samples.is_empty() {
        // Validate rates even on the passthrough path.
        Resampler::new(from, to)?;
        return Ok(samples.to_vec());
    }
    let mut r = Resampler::new(from, to)?;
    let mut out = Vec::with_capacity((samples.len() as u64 * to as u64 / from as u64 + 16) as usize);
    out.extend(r.process(samples));
    out.extend(r.finish());
    Ok(out)
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0f64;
    let mut term = 1.0f64;
    for k in 1..=30 {
        term *= x * x / (4.0 * (k as f64) * (k as f64));
        sum += term;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    fn convert(in_rate: u32, out_rate: u32, x: &[f32], max_piece: usize) -> Vec<f32> {
        let mut r = Resampler::new(in_rate, out_rate).unwrap();
        let mut out = Vec::with_capacity(x.len() * out_rate as usize / in_rate as usize + 16);
        let mut i = 0usize;
        let mut seed = 0x1234_5678u32;
        while i < x.len() {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let piece = if max_piece == 0 {
                x.len()
            } else {
                1 + (seed >> 16) as usize % max_piece
            }
            .min(x.len() - i);
            out.extend(r.process(&x[i..i + piece]));
            i += piece;
        }
        out.extend(r.finish());
        out
    }

    fn sine(in_rate: u32, hz: f64, seconds: f64) -> Vec<f32> {
        let n = (in_rate as f64 * seconds) as usize;
        (0..n)
            .map(|i| (0.5 * (2.0 * std::f64::consts::PI * hz * i as f64 / in_rate as f64).sin()) as f32)
            .collect()
    }

    /// Gain in dB of a sine and the max deviation from the ideal sine in the
    /// steady middle of the output, reusing a prebuilt resampler table.
    fn gain(r: &mut Resampler, in_rate: u32, hz: f64, check_error: bool) -> (f64, f64) {
        let x = sine(in_rate, hz, 1.0);
        let y = r.convert_whole(&x);
        let m = y.len();
        let skip = 1000.min(m / 4);
        let mut energy = 0.0f64;
        let mut max_err = 0.0f64;
        for (j, &v) in y[skip..m - skip].iter().enumerate() {
            let i = j + skip;
            let want = 0.5 * (2.0 * std::f64::consts::PI * hz * i as f64 / 16_000.0).sin();
            energy += v as f64 * v as f64;
            if check_error {
                max_err = max_err.max((v as f64 - want).abs());
            }
        }
        let count = (m - 2 * skip) as f64;
        let db = 10.0 * (energy / count / 0.125 + 1e-20).log10();
        (db, max_err)
    }

    #[test]
    fn output_is_bit_identical_however_input_is_cut() {
        for rate in [
            8000u32, 11025, 16000, 22050, 24000, 32000, 44100, 44099, 48000, 96000, 192000,
        ] {
            let n = (2 * rate + 123) as usize;
            let x: Vec<f32> = (0..n)
                .map(|i| (((i * 7919) % 1013) as f32 / 506.5 - 1.0) * 0.8)
                .collect();
            let whole = convert(rate, 16_000, &x, 0);
            let tiny = convert(rate, 16_000, &x, 7);
            let big = convert(rate, 16_000, &x, 5000);
            let expected_len = (n as u64 * 16_000 / rate as u64) as usize;
            assert_eq!(whole.len(), expected_len, "length at {rate} Hz");
            assert_eq!(whole, tiny, "tiny pieces differ at {rate} Hz");
            assert_eq!(whole, big, "big pieces differ at {rate} Hz");
        }
    }

    #[test]
    fn frequency_response_keeps_top_mel_bands_and_blocks_aliasing() {
        for rate in [
            8000u32, 11025, 16000, 22050, 24000, 32000, 44100, 44099, 48000, 96000, 192000,
        ] {
            let mut r = Resampler::new(rate, 16_000).unwrap();
            let (low, err) = gain(&mut r, rate, 1000.0, true);
            assert!(low.abs() < 0.01, "{rate} Hz: 1 kHz gain {low:.4} dB");
            assert!(err < 1e-3, "{rate} Hz: 1 kHz waveform error {err}");

            let nyq = (rate.min(16_000) as f64) / 2.0;
            let (edge, _) = gain(&mut r, rate, nyq * 0.92, false);
            assert!(edge.abs() < 0.5, "{rate} Hz: edge gain {edge:.3} dB");

            if rate > 16_000 {
                let (top, _) = gain(&mut r, rate, 7900.0, false);
                assert!(top > -6.0, "{rate} Hz: 7.9 kHz gain {top:.2} dB");
            }
            if rate > 20_000 {
                let mut worst = -200.0f64;
                let mut hz = 8450.0;
                while hz < rate as f64 / 2.0 && hz < 40_000.0 {
                    worst = worst.max(gain(&mut r, rate, hz, false).0);
                    hz += 1187.0;
                }
                assert!(worst < -60.0, "{rate} Hz: aliasing up to {worst:.1} dB");
            }
        }
    }

    #[test]
    fn impulse_and_dc_and_passthrough_behave() {
        let mut x = vec![0.0f32; 24_000];
        x[4_800] = 1.0;
        let y = resample(&x, 48_000, 16_000).unwrap();
        let peak = y
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;
        assert!((peak as isize - 1_600).abs() <= 1, "impulse peak at {peak}");

        // DC steady state equals the input level.
        let dc = vec![0.25f32; 48_000];
        let y = resample(&dc, 48_000, 16_000).unwrap();
        for &v in &y[500..y.len() - 500] {
            assert!((v - 0.25).abs() < 1e-5, "DC out {v}");
        }

        let same: Vec<f32> = (0..1000).map(|i| (i as f32 * 0.1).sin()).collect();
        assert_eq!(resample(&same, 16_000, 16_000).unwrap(), same);
        let mut r = Resampler::new(16_000, 16_000).unwrap();
        let mut pieces = r.process(&same[..333]);
        pieces.extend(r.process(&same[333..]));
        pieces.extend(r.finish());
        assert_eq!(pieces, same);
    }

    #[test]
    fn invalid_and_empty_inputs() {
        assert_eq!(resample(&[], 48_000, 16_000).unwrap(), Vec::<f32>::new());
        assert_eq!(
            resample(&[], 0, 16_000),
            Err(ResampleError::InvalidSampleRate(0))
        );
        assert!(Resampler::new(3999, 16_000).is_err());
        assert!(Resampler::new(48_000, 400_000).is_err());
        assert!(Resampler::new(48_000, 0).is_err());
        assert!(Resampler::new(4_000, 384_000).is_ok());
        assert!(matches!(
            Resampler::new(384_000, 383_999),
            Err(ResampleError::TableTooLarge { .. })
        ));
    }
}
