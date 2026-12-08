//! Audio loading, channel selection and resampling to 16 kHz.
//!
//! WAV goes through `hound` (all integer widths and 32-bit float) because it is
//! the common case and needs no container probing; FLAC/MP3/OGG go through
//! `symphonia`; anything else (`.mp4`/`.m4a`/video containers) falls back to an
//! `ffmpeg` child process when one is on `PATH`. With the `url` feature,
//! `load_url` fetches the bytes and decodes those through the same paths.

use std::io::{Cursor, ErrorKind, Read};
use std::path::Path;
use std::process::{Command, Stdio};

use anyhow::{Context, anyhow, bail, ensure};
use rubato::{
    Resampler as _, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;
use symphonia::default::{get_codecs, get_probe};

use crate::error::{CohereAsrError, Result, ensure_stage};

/// The rate the model and the feature extractor expect.
pub const TARGET_SAMPLE_RATE: u32 = 16_000;

fn audio_error(error: impl Into<anyhow::Error>) -> CohereAsrError {
    CohereAsrError::AudioDecode(error.into())
}

/// How multi-channel audio becomes mono before resampling.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ChannelSelector {
    /// Mean of every channel (the reference loader's behaviour).
    #[default]
    Average,
    /// One channel by index.
    Channel(usize),
    /// Mean of the listed channels, in the given order.
    Channels(Vec<usize>),
}

/// Mono samples at their source rate.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioData {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

impl AudioData {
    pub fn duration_s(&self) -> f64 {
        if self.sample_rate == 0 {
            0.0
        } else {
            self.samples.len() as f64 / self.sample_rate as f64
        }
    }
}

/// Decode `path` to mono at its source rate.
pub fn decode_path(path: &Path, selector: ChannelSelector) -> Result<AudioData> {
    decode_path_impl(path, selector).map_err(audio_error)
}

/// Decode `path` and resample it to [`TARGET_SAMPLE_RATE`].
pub fn load_path(path: &Path, selector: ChannelSelector) -> Result<Vec<f32>> {
    let audio = decode_path(path, selector)?;
    resample(&audio.samples, audio.sample_rate, TARGET_SAMPLE_RATE)
}

/// Decode an in-memory file. `extension` is only a codec hint.
pub fn decode_bytes(
    bytes: &[u8],
    extension: Option<&str>,
    selector: ChannelSelector,
) -> Result<AudioData> {
    decode_bytes_impl(bytes, extension, selector).map_err(audio_error)
}

/// Decode an in-memory file and resample it to [`TARGET_SAMPLE_RATE`].
pub fn load_bytes(
    bytes: &[u8],
    extension: Option<&str>,
    selector: ChannelSelector,
) -> Result<Vec<f32>> {
    let audio = decode_bytes(bytes, extension, selector)?;
    resample(&audio.samples, audio.sample_rate, TARGET_SAMPLE_RATE)
}

/// Fetch `url` and return 16 kHz mono samples.
#[cfg(feature = "url")]
pub fn load_url(url: &str, selector: ChannelSelector) -> Result<Vec<f32>> {
    let response = reqwest::blocking::get(url)
        .with_context(|| format!("GET {url}"))
        .map_err(audio_error)?;
    let status = response.status();
    ensure_stage!(
        CohereAsrError::audio,
        status.is_success(),
        "GET {url} returned HTTP {status}"
    );
    let bytes = response.bytes().map_err(audio_error)?;
    let extension = url
        .split(['?', '#'])
        .next()
        .and_then(|url| url.rsplit_once('.'))
        .map(|(_, extension)| extension.to_ascii_lowercase());
    load_bytes(&bytes, extension.as_deref(), selector)
}

fn decode_path_impl(path: &Path, selector: ChannelSelector) -> anyhow::Result<AudioData> {
    ensure!(path.is_file(), "audio file not found: {}", path.display());
    let extension = path
        .extension()
        .and_then(|extension| extension.to_str())
        .map(str::to_ascii_lowercase);
    let mut errors = Vec::new();

    if extension.as_deref() == Some("wav")
        || extension.as_deref() == Some("wave")
        || sniff_wav(path)
    {
        match hound_decode_file(path, selector.clone()) {
            Ok(audio) => return Ok(audio),
            Err(error) => errors.push(format!("wav: {error:#}")),
        }
    }

    if !prefers_ffmpeg(extension.as_deref()) {
        match std::fs::read(path) {
            Ok(bytes) => match decode_symphonia(&bytes, extension.as_deref(), &selector) {
                Ok(audio) => return Ok(audio),
                Err(error) => errors.push(format!("symphonia: {error:#}")),
            },
            Err(error) => errors.push(format!("read: {error}")),
        }
    }

    match ffmpeg_decode(path) {
        Ok(audio) => Ok(audio),
        Err(error) => {
            errors.push(format!("ffmpeg: {error:#}"));
            bail!("could not decode {}: {}", path.display(), errors.join("; "))
        }
    }
}

fn decode_bytes_impl(
    bytes: &[u8],
    extension: Option<&str>,
    selector: ChannelSelector,
) -> anyhow::Result<AudioData> {
    ensure!(!bytes.is_empty(), "audio bytes are empty");
    if is_riff_wave(bytes) || extension.is_some_and(|e| e.eq_ignore_ascii_case("wav")) {
        match hound_decode(Cursor::new(bytes), selector.clone()) {
            Ok(audio) => return Ok(audio),
            Err(error)
                if is_riff_wave(bytes)
                    && extension.is_some_and(|e| e.eq_ignore_ascii_case("wav")) =>
            {
                // Fall through to symphonia with the hound error attached.
                let symphonia = decode_symphonia(bytes, extension, &selector);
                return symphonia.with_context(|| format!("wav (hound): {error:#}"));
            }
            Err(_) => {}
        }
    }
    decode_symphonia(bytes, extension, &selector)
}

fn sniff_wav(path: &Path) -> bool {
    let mut header = [0u8; 12];
    match std::fs::File::open(path).and_then(|mut file| file.read_exact(&mut header)) {
        Ok(()) => is_riff_wave(&header),
        Err(_) => false,
    }
}

fn is_riff_wave(bytes: &[u8]) -> bool {
    bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE"
}

/// Containers `symphonia` is not built to demux here; `ffmpeg` handles them.
fn prefers_ffmpeg(extension: Option<&str>) -> bool {
    matches!(
        extension,
        Some(
            "mp4"
                | "m4a"
                | "m4v"
                | "mov"
                | "3gp"
                | "mkv"
                | "webm"
                | "avi"
                | "flv"
                | "wmv"
                | "mpeg"
                | "mpg"
                | "ts"
                | "m2ts"
        )
    )
}

fn hound_decode_file(path: &Path, selector: ChannelSelector) -> anyhow::Result<AudioData> {
    let file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    hound_decode(std::io::BufReader::with_capacity(64 * 1024, file), selector)
}

fn hound_decode<R: Read>(reader: R, selector: ChannelSelector) -> anyhow::Result<AudioData> {
    let mut wav = hound::WavReader::new(reader).context("read WAV header")?;
    let spec = wav.spec();
    ensure!(spec.channels > 0, "WAV has no channels");
    let channels = spec.channels as usize;
    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => wav
            .samples::<f32>()
            .collect::<std::result::Result<Vec<_>, _>>()
            .context("read float WAV samples")?,
        hound::SampleFormat::Int => {
            ensure!(
                (1..=32).contains(&spec.bits_per_sample),
                "unsupported WAV integer width {}",
                spec.bits_per_sample
            );
            let scale = 1.0f32 / (1u64 << (spec.bits_per_sample - 1)) as f32;
            wav.samples::<i32>()
                .map(|sample| sample.map(|value| value as f32 * scale))
                .collect::<std::result::Result<Vec<_>, _>>()
                .context("read integer WAV samples")?
        }
    };
    let mono = select_channels(&interleaved, channels, &selector)?;
    Ok(AudioData {
        samples: mono,
        sample_rate: spec.sample_rate,
    })
}

fn select_channels(
    interleaved: &[f32],
    channels: usize,
    selector: &ChannelSelector,
) -> anyhow::Result<Vec<f32>> {
    ensure!(channels > 0, "audio has no channels");
    match selector {
        ChannelSelector::Average => {
            let frames = interleaved.len() / channels;
            let mut mono = Vec::with_capacity(frames);
            for frame in interleaved.chunks_exact(channels) {
                mono.push(frame.iter().sum::<f32>() / channels as f32);
            }
            Ok(mono)
        }
        ChannelSelector::Channel(channel) => {
            ensure!(
                *channel < channels,
                "channel {channel} does not exist (audio has {channels})"
            );
            Ok(interleaved
                .iter()
                .skip(*channel)
                .step_by(channels)
                .copied()
                .collect())
        }
        ChannelSelector::Channels(selected) => {
            ensure!(
                !selected.is_empty(),
                "ChannelSelector::Channels needs at least one channel"
            );
            for channel in selected {
                ensure!(
                    *channel < channels,
                    "channel {channel} does not exist (audio has {channels})"
                );
            }
            let frames = interleaved.len() / channels;
            let mut mono = Vec::with_capacity(frames);
            for frame in 0..frames {
                let mut sum = 0.0f32;
                for channel in selected {
                    sum += interleaved[frame * channels + channel];
                }
                mono.push(sum / selected.len() as f32);
            }
            Ok(mono)
        }
    }
}

fn decode_symphonia(
    bytes: &[u8],
    extension: Option<&str>,
    selector: &ChannelSelector,
) -> anyhow::Result<AudioData> {
    let stream = MediaSourceStream::new(Box::new(Cursor::new(bytes.to_vec())), Default::default());
    let mut hint = Hint::new();
    if let Some(extension) = extension {
        hint.with_extension(extension);
    }
    let probed = get_probe()
        .format(
            &hint,
            stream,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .context("probe container")?;
    let mut format = probed.format;
    let track = format
        .default_track()
        .ok_or_else(|| anyhow!("container has no default audio track"))?;
    let track_id = track.id;
    let sample_rate = track
        .codec_params
        .sample_rate
        .ok_or_else(|| anyhow!("track has no sample rate"))?;
    let mut decoder = get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .context("create decoder")?;

    let mut interleaved: Vec<f32> = Vec::new();
    let mut channels = 0usize;
    let mut buffer: Option<SampleBuffer<f32>> = None;
    loop {
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(SymphoniaError::IoError(error)) if error.kind() == ErrorKind::UnexpectedEof => {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                bail!("container format needs a decoder reset")
            }
            Err(error) => return Err(error).context("read packet"),
        };
        if packet.track_id() != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(decoded) => {
                let spec = *decoded.spec();
                if channels == 0 {
                    channels = spec.channels.count();
                }
                let needed = decoded.capacity() as u64;
                if buffer
                    .as_ref()
                    .is_none_or(|buffer| buffer.capacity() < decoded.capacity())
                {
                    buffer = Some(SampleBuffer::<f32>::new(needed, spec));
                }
                let buffer = buffer.as_mut().expect("sample buffer");
                buffer.copy_interleaved_ref(decoded);
                interleaved.extend_from_slice(buffer.samples());
            }
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(SymphoniaError::IoError(error)) if error.kind() == ErrorKind::UnexpectedEof => {
                break;
            }
            Err(error) => return Err(error).context("decode packet"),
        }
    }
    ensure!(channels > 0, "decoded no audio frames");
    ensure!(!interleaved.is_empty(), "decoded no samples");
    let mono = select_channels(&interleaved, channels, selector)?;
    Ok(AudioData {
        samples: mono,
        sample_rate,
    })
}

fn ffmpeg_decode(path: &Path) -> anyhow::Result<AudioData> {
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-nostdin", "-i"])
        .arg(path)
        .args([
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-",
        ])
        .stdin(Stdio::null())
        .output()
        .context("run ffmpeg (is it on PATH?)")?;
    ensure!(
        output.status.success(),
        "ffmpeg failed: {}",
        String::from_utf8_lossy(&output.stderr).trim()
    );
    ensure!(
        output.stdout.len() % 4 == 0,
        "ffmpeg produced {} bytes, not whole f32 samples",
        output.stdout.len()
    );
    let samples = output
        .stdout
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect();
    Ok(AudioData {
        samples,
        sample_rate: TARGET_SAMPLE_RATE,
    })
}

/// Resample mono samples from `from` to `to` Hz with a windowed-sinc
/// resampler (rubato, Blackman-Harris window, 192-tap filter), compensating
/// the resampler delay and returning exactly `round(len * to / from)` samples.
pub fn resample(samples: &[f32], from: u32, to: u32) -> Result<Vec<f32>> {
    ensure_stage!(
        CohereAsrError::audio,
        from > 0 && to > 0,
        "sample rates must be positive (from {from} to {to})"
    );
    if from == to {
        return Ok(samples.to_vec());
    }
    if samples.is_empty() {
        return Ok(Vec::new());
    }
    let ratio = to as f64 / from as f64;
    let parameters = SincInterpolationParameters {
        sinc_len: 192,
        f_cutoff: 0.95,
        oversampling_factor: 256,
        interpolation: SincInterpolationType::Linear,
        window: WindowFunction::BlackmanHarris2,
    };
    let mut resampler = SincFixedIn::<f32>::new(ratio, 1.1, parameters, 1024, 1)
        .map_err(|error| audio_error(anyhow!("build resampler: {error}")))?;
    // `process` already drops the filter's startup delay (the first call returns
    // fewer frames); do not trim `output_delay()` again, that would shift the
    // audio earlier. Only the filter tail is cut by the length below.
    let expected = (samples.len() as f64 * ratio).round() as usize;
    let mut output = Vec::with_capacity(expected + 64);
    let mut position = 0;
    while position < samples.len() {
        let next = resampler.input_frames_next();
        let take = next.min(samples.len() - position);
        let chunk = &samples[position..position + take];
        let produced = if take < next {
            let input: [&[f32]; 1] = [chunk];
            resampler
                .process_partial(Some(&input), None)
                .map_err(|error| audio_error(anyhow!("resample tail: {error}")))?
        } else {
            resampler
                .process(&[chunk], None)
                .map_err(|error| audio_error(anyhow!("resample: {error}")))?
        };
        output.extend_from_slice(&produced[0]);
        position += take;
    }
    output.resize(expected, 0.0);
    Ok(output)
}

/// [`resample`] to [`TARGET_SAMPLE_RATE`].
pub fn resample_to_16k(samples: &[f32], from: u32) -> Result<Vec<f32>> {
    resample(samples, from, TARGET_SAMPLE_RATE)
}

#[cfg(test)]
mod tests {
    use std::f32::consts::TAU;
    use std::path::PathBuf;

    use hound::{SampleFormat, WavSpec, WavWriter};

    use super::*;

    fn tmp_dir() -> PathBuf {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(".tmp/audio");
        std::fs::create_dir_all(&dir).expect("create .tmp/audio");
        dir
    }

    fn write_wav(path: &Path, spec: WavSpec, samples: &[i32]) {
        let mut writer = WavWriter::create(path, spec).unwrap();
        for sample in samples {
            writer.write_sample(*sample).unwrap();
        }
        writer.finalize().unwrap();
    }

    fn write_float_wav(path: &Path, spec: WavSpec, samples: &[f32]) {
        let mut writer = WavWriter::create(path, spec).unwrap();
        for sample in samples {
            writer.write_sample(*sample).unwrap();
        }
        writer.finalize().unwrap();
    }

    #[test]
    fn reads_integer_wav_widths_and_selects_channels() {
        let dir = tmp_dir();
        let path = dir.join("stereo_16.wav");
        write_wav(
            &path,
            WavSpec {
                channels: 2,
                sample_rate: 16_000,
                bits_per_sample: 16,
                sample_format: SampleFormat::Int,
            },
            &[1000, -1000, 2000, -2000],
        );
        let averaged = decode_path(&path, ChannelSelector::Average).unwrap();
        assert_eq!(averaged.sample_rate, 16_000);
        assert_eq!(averaged.samples, vec![0.0, 0.0]);
        let right = decode_path(&path, ChannelSelector::Channel(1)).unwrap();
        assert!((right.samples[0] + 1000.0 / 32768.0).abs() < 1e-7);
        assert!((right.samples[1] + 2000.0 / 32768.0).abs() < 1e-7);
        let bytes = std::fs::read(&path).unwrap();
        assert!(decode_bytes(&bytes, Some("wav"), ChannelSelector::Channel(2)).is_err());

        let path = dir.join("stereo_24.wav");
        write_wav(
            &path,
            WavSpec {
                channels: 2,
                sample_rate: 16_000,
                bits_per_sample: 24,
                sample_format: SampleFormat::Int,
            },
            &[1 << 22, -(1 << 22), (1 << 23) - 1, -(1 << 23)],
        );
        let left = decode_path(&path, ChannelSelector::Channel(0)).unwrap();
        assert!((left.samples[0] - 0.5).abs() < 1e-7);
        assert!((left.samples[1] - 0.9999999).abs() < 1e-6);

        let path = dir.join("stereo_32.wav");
        write_wav(
            &path,
            WavSpec {
                channels: 2,
                sample_rate: 16_000,
                bits_per_sample: 32,
                sample_format: SampleFormat::Int,
            },
            &[1 << 30, -(1 << 30), i32::MAX, i32::MIN],
        );
        let both = decode_path(&path, ChannelSelector::Channels(vec![0, 1])).unwrap();
        // Frames: (1<<30, -(1<<30)) averages to 0; (i32::MAX, i32::MIN) to ~0.
        assert!(both.samples[0].abs() < 1e-7);
        assert!(both.samples[1].abs() < 1e-8);

        let path = dir.join("float_32.wav");
        write_float_wav(
            &path,
            WavSpec {
                channels: 1,
                sample_rate: 16_000,
                bits_per_sample: 32,
                sample_format: SampleFormat::Float,
            },
            &[0.25, -0.5, 0.75],
        );
        let floats = decode_path(&path, ChannelSelector::Average).unwrap();
        assert_eq!(floats.samples, vec![0.25, -0.5, 0.75]);
    }

    #[test]
    fn channel_selector_averages_only_the_requested_channels() {
        let interleaved = [1.0, 3.0, 5.0, 2.0, 4.0, 6.0];
        assert_eq!(
            select_channels(&interleaved, 3, &ChannelSelector::Average).unwrap(),
            vec![3.0, 4.0]
        );
        assert_eq!(
            select_channels(&interleaved, 3, &ChannelSelector::Channel(1)).unwrap(),
            vec![3.0, 4.0]
        );
        assert_eq!(
            select_channels(&interleaved, 3, &ChannelSelector::Channels(vec![0, 2])).unwrap(),
            vec![3.0, 4.0]
        );
        assert!(select_channels(&interleaved, 3, &ChannelSelector::Channels(vec![])).is_err());
        assert!(select_channels(&interleaved, 3, &ChannelSelector::Channels(vec![0, 3])).is_err());
    }

    #[test]
    fn resampling_keeps_the_signal_and_the_length() {
        let from = 48_000u32;
        let seconds = 0.5f32;
        let samples: Vec<f32> = (0..(from as f32 * seconds) as usize)
            .map(|index| (TAU * 440.0 * index as f32 / from as f32).sin())
            .collect();
        let resampled = resample(&samples, from, 16_000).unwrap();
        assert_eq!(resampled.len(), 8_000);
        let reference: Vec<f32> = (0..8_000)
            .map(|index| (TAU * 440.0 * index as f32 / 16_000.0).sin())
            .collect();
        // Ignore the filter's edges, compare the steady part.
        let start = 400;
        let end = 7_600;
        let dot: f32 = resampled[start..end]
            .iter()
            .zip(&reference[start..end])
            .map(|(a, b)| a * b)
            .sum();
        let norm_a: f32 = resampled[start..end]
            .iter()
            .map(|v| v * v)
            .sum::<f32>()
            .sqrt();
        let norm_b: f32 = reference[start..end]
            .iter()
            .map(|v| v * v)
            .sum::<f32>()
            .sqrt();
        let correlation = dot / (norm_a * norm_b);
        // The resampler is time-aligned to within a fraction of a sample; an
        // exact phase match with a separately generated sine is not expected.
        assert!(
            correlation > 0.99,
            "resampled sine correlation {correlation}"
        );
        let crossings = resampled
            .windows(2)
            .filter(|pair| (pair[0] < 0.0) != (pair[1] < 0.0))
            .count();
        let frequency = crossings as f32 / 2.0 / seconds;
        assert!(
            (frequency - 440.0).abs() < 3.0,
            "resampled frequency {frequency}"
        );

        // An impulse at 0.1 s stays at 0.1 s (1600 samples at 16 kHz).
        let mut impulse = vec![0.0f32; 24_000];
        impulse[4_800] = 1.0;
        let resampled = resample(&impulse, 48_000, 16_000).unwrap();
        let peak = resampled
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
            .unwrap()
            .0;
        assert!((peak as isize - 1600).abs() <= 2, "impulse peak at {peak}");

        assert_eq!(resample(&samples, 16_000, 16_000).unwrap(), samples);
        assert!(resample(&samples, 0, 16_000).is_err());
        assert_eq!(resample(&[], 48_000, 16_000).unwrap(), Vec::<f32>::new());
    }

    /// Encode a generated WAV with `ffmpeg`, then check each decoder path.
    #[test]
    fn symphonia_and_ffmpeg_fallbacks_decode_real_containers() {
        let dir = tmp_dir();
        let wav = dir.join("tone.wav");
        let sample_rate = 16_000u32;
        let samples: Vec<f32> = (0..sample_rate)
            .map(|index| 0.4 * (TAU * 220.0 * index as f32 / sample_rate as f32).sin())
            .collect();
        write_float_wav(
            &wav,
            WavSpec {
                channels: 1,
                sample_rate,
                bits_per_sample: 32,
                sample_format: SampleFormat::Float,
            },
            &samples,
        );

        let ffmpeg = Command::new("ffmpeg").arg("-version").output();
        if ffmpeg.map(|out| !out.status.success()).unwrap_or(true) {
            eprintln!("skipping codec round trips: ffmpeg is not on PATH");
            return;
        }

        for (extension, extra) in [
            ("flac", vec![]),
            ("mp3", vec!["-q:a", "4"]),
            ("ogg", vec!["-c:a", "libvorbis", "-q:a", "5"]),
            ("m4a", vec!["-c:a", "aac", "-ac", "2", "-b:a", "96k"]),
        ] {
            let encoded = dir.join(format!("tone.{extension}"));
            let status = Command::new("ffmpeg")
                .args(["-v", "error", "-y", "-i"])
                .arg(&wav)
                .args(&extra)
                .arg(&encoded)
                .status()
                .unwrap();
            assert!(status.success(), "ffmpeg could not write {extension}");

            let decoded = decode_path(&encoded, ChannelSelector::Average)
                .unwrap_or_else(|error| panic!("decode {extension}: {error:#}"));
            assert_eq!(decoded.sample_rate, sample_rate, "{extension}");
            let duration = decoded.duration_s();
            assert!(
                (duration - 1.0).abs() < 0.15,
                "{extension} duration {duration}"
            );
            let energy: f32 =
                decoded.samples.iter().map(|v| v * v).sum::<f32>() / decoded.samples.len() as f32;
            assert!(
                energy > 0.01,
                "{extension} decoded silence (energy {energy})"
            );
        }

        // `.m4a` must have gone through ffmpeg (symphonia is not built with the
        // MP4 demuxer); the bytes path covers symphonia.
        let flac_bytes = std::fs::read(dir.join("tone.flac")).unwrap();
        let decoded = decode_bytes(&flac_bytes, Some("flac"), ChannelSelector::Average).unwrap();
        assert_eq!(decoded.sample_rate, sample_rate);
        assert!(decoded.duration_s() > 0.9);
    }
}
