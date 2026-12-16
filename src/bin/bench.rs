//! `ct-bench`: RTFx, load-time, peak-VRAM and peak-RSS benchmarks for the
//! `wgpu` and CPU engines, plus a micro-benchmark mode that times one dispatch
//! shape at a time.
//!
//! ```text
//! ct-bench --model DIR [--backend gpu|cpu] [--device SELECTOR]
//!          [--suite standard|long|all|cpu] [--warmup N] [--iters N]
//!          [--audio PATH [--language CODE] [--timestamps none|80ms|10ms]]
//!          [--json] [--micro]
//! ```
//!
//! The workloads mirror `D:/cohere-transcribe/scripts/benchmark.py` so the
//! printed numbers can be compared with the Python/PyTorch baselines directly:
//! `short_en` (15 s), `short_zh` (30 s), `batch_2` (15 s + 30 s),
//! `long_en_180s`, `long_zh_180s`, `long_878s_transcribe` and
//! `long_878s_align`.
//!
//! Every case reports the engine's own stage split (`preprocess` / `encode` /
//! `decode` / `align`), the median and minimum wall clock over `--iters` timed
//! runs, the resulting RTFx, the peak host working set (Windows
//! `GetProcessMemoryInfo`, `/proc/self/status` elsewhere) and the peak GPU
//! footprint sampled from `nvidia-smi` in a background thread. The trailing
//! JSON array includes the paired wall/stage samples in measurement order.
//! Stage medians are independent, not additive. Use `CT_DECODER_REUSE=0`
//! to compare with uncached greedy decoding on the same build.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use cohere_transcribe_wgpu::audio;
use cohere_transcribe_wgpu::cpu_engine::{CpuEngine, DecodeOptions, TimestampMode};
use cohere_transcribe_wgpu::gpu::DeviceSelector;
use cohere_transcribe_wgpu::gpu_engine::GpuEngine;
use cohere_transcribe_wgpu::tokenizer::Language;
use serde::Serialize;

// ---------------------------------------------------------------------------
// Host memory
// ---------------------------------------------------------------------------

#[cfg(windows)]
mod host_mem {
    #[repr(C)]
    #[derive(Default)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
    }

    #[link(name = "psapi")]
    unsafe extern "system" {
        fn GetProcessMemoryInfo(
            process: *mut core::ffi::c_void,
            counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }

    /// `(working set, peak working set)` in bytes.
    pub fn working_set() -> (u64, u64) {
        let mut counters = ProcessMemoryCounters {
            cb: std::mem::size_of::<ProcessMemoryCounters>() as u32,
            ..Default::default()
        };
        // SAFETY: the handle is the current process (never closed here) and the
        // counter block is a correctly sized, writable `PROCESS_MEMORY_COUNTERS`.
        let ok = unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
        if ok == 0 {
            return (0, 0);
        }
        (
            counters.working_set_size as u64,
            counters.peak_working_set_size as u64,
        )
    }
}

#[cfg(not(windows))]
mod host_mem {
    fn read_kb(field: &str) -> u64 {
        let Ok(text) = std::fs::read_to_string("/proc/self/status") else {
            return 0;
        };
        text.lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                (name == field).then(|| value.trim().trim_end_matches("kB").trim().parse().ok())?
            })
            .map(|kb: u64| kb * 1024)
            .unwrap_or(0)
    }

    pub fn working_set() -> (u64, u64) {
        (read_kb("VmRSS"), read_kb("VmHWM"))
    }
}

/// Resets the high-water mark where the platform allows it.
fn reset_peak_working_set() {
    // Neither Windows nor Linux lets a process lower its own high-water mark, so
    // the reported peak is the process's lifetime peak. `bench` reports it as
    // "peak RSS since process start", which is what the Python script's
    // `psutil` sample also captures.
}

fn rss_mb(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

// ---------------------------------------------------------------------------
// GPU memory (nvidia-smi sampling)
// ---------------------------------------------------------------------------

fn nvidia_smi_used_mib() -> Option<u64> {
    let output = Command::new("nvidia-smi")
        .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    text.lines().next()?.trim().parse::<u64>().ok()
}

/// Samples `nvidia-smi`'s `memory.used` in a background thread and records the
/// highest value it saw.
struct VramSampler {
    stop: Arc<AtomicBool>,
    peak: Arc<AtomicU64>,
    baseline: u64,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl VramSampler {
    fn start() -> Self {
        let enabled = std::env::var_os("CT_BENCH_NO_VRAM").is_none();
        let baseline = if enabled { nvidia_smi_used_mib() } else { None };
        let stop = Arc::new(AtomicBool::new(false));
        let peak = Arc::new(AtomicU64::new(baseline.unwrap_or(0)));
        let handle = if baseline.is_none() {
            None
        } else {
            let stop = Arc::clone(&stop);
            let peak = Arc::clone(&peak);
            Some(std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    if let Some(used) = nvidia_smi_used_mib() {
                        peak.fetch_max(used, Ordering::Relaxed);
                    }
                    std::thread::sleep(Duration::from_millis(25));
                }
            }))
        };
        Self {
            stop,
            peak,
            baseline: baseline.unwrap_or(0),
            handle,
        }
    }

    fn peak_above_baseline_mib(&self) -> u64 {
        self.peak
            .load(Ordering::Relaxed)
            .saturating_sub(self.baseline)
    }

    fn reset(&self) {
        if self.handle.is_none() {
            return;
        }
        self.peak.store(
            nvidia_smi_used_mib().unwrap_or(self.baseline),
            Ordering::Relaxed,
        );
    }
}

impl Drop for VramSampler {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

// ---------------------------------------------------------------------------
// Arguments
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Suite {
    Standard,
    Long,
    All,
    Cpu,
}

impl Suite {
    fn parse(text: &str) -> Option<Self> {
        match text {
            "standard" => Some(Suite::Standard),
            "long" => Some(Suite::Long),
            "all" => Some(Suite::All),
            "cpu" => Some(Suite::Cpu),
            _ => None,
        }
    }
}

struct Args {
    model: PathBuf,
    backend: String,
    device: Option<DeviceSelector>,
    suite: Suite,
    warmup: usize,
    iters: usize,
    json: bool,
    micro: bool,
    fixtures: PathBuf,
    audio: Option<String>,
    language: Option<Language>,
    timestamps: Option<TimestampMode>,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            model: PathBuf::from("D:/cohere-transcribe/models/cohere-transcribe-2.0-nano"),
            backend: "gpu".to_string(),
            device: None,
            suite: Suite::Standard,
            warmup: 0,
            iters: 1,
            json: false,
            micro: false,
            fixtures: PathBuf::from("D:/Qwen3-ASR/fixtures"),
            audio: None,
            language: None,
            timestamps: None,
        }
    }
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args::default();
    let mut argv = std::env::args().skip(1);
    while let Some(flag) = argv.next() {
        let mut value = || argv.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--model" => args.model = PathBuf::from(value()?),
            "--backend" => args.backend = value()?,
            "--device" => {
                let spec = value()?;
                args.device = Some(DeviceSelector::parse(&spec).map_err(|e| e.to_string())?);
            }
            "--suite" => {
                let text = value()?;
                args.suite = Suite::parse(&text)
                    .ok_or_else(|| format!("unknown suite {text:?} (standard|long|all|cpu)"))?;
            }
            "--warmup" => args.warmup = value()?.parse().map_err(|e| format!("{e}"))?,
            "--iters" => args.iters = value()?.parse().map_err(|e| format!("{e}"))?,
            "--fixtures" => args.fixtures = PathBuf::from(value()?),
            "--audio" => args.audio = Some(value()?),
            "--language" => {
                let code = value()?;
                args.language = Some(
                    Language::from_code(&code)
                        .ok_or_else(|| format!("unknown language {code:?}"))?,
                );
            }
            "--timestamps" => {
                args.timestamps = Some(match value()?.as_str() {
                    "none" => TimestampMode::None,
                    "80ms" => TimestampMode::Ctc,
                    "10ms" => TimestampMode::Both,
                    _ => return Err("--timestamps must be none, 80ms or 10ms".into()),
                });
            }
            "--json" => args.json = true,
            "--micro" => args.micro = true,
            "--help" | "-h" => {
                println!(
                    "ct-bench --model DIR [--backend gpu|cpu] [--device SELECTOR]\n\
                     \x20        [--suite standard|long|all|cpu] [--warmup N] [--iters N]\n\
                     \x20        [--fixtures DIR] [--json] [--micro]\n\
                     \x20        [--audio PATH [--language CODE] [--timestamps none|80ms|10ms]]\n\
                     --audio replaces the suite with one transcription (absolute or relative to --fixtures).\n\
                     CT_DECODER_REUSE=0: uncached GPU greedy decoding. CT_BENCH_NO_VRAM=1: skip the nvidia-smi probe.\n\
                     --json appends a single-line array with ordered timed samples (warmups excluded)."
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown flag {other:?}")),
        }
    }
    if args.iters == 0 {
        return Err("--iters must be at least 1".to_string());
    }
    if args.audio.is_none() && (args.language.is_some() || args.timestamps.is_some()) {
        return Err("--language and --timestamps require --audio".into());
    }
    Ok(args)
}

// ---------------------------------------------------------------------------
// Cases
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Transcribe,
    Align,
}

struct Case<'a> {
    name: &'static str,
    kind: Kind,
    files: &'a [&'a str],
    languages: &'a [Option<Language>],
    timestamps: TimestampMode,
}

const EN: Option<Language> = Some(Language::En);
const ZH: Option<Language> = Some(Language::Zh);

fn suite_cases(suite: Suite) -> Vec<Case<'static>> {
    let standard = vec![
        Case {
            name: "short_en",
            kind: Kind::Transcribe,
            files: &["15s_en.wav"],
            languages: &[EN],
            timestamps: TimestampMode::None,
        },
        Case {
            name: "short_zh",
            kind: Kind::Transcribe,
            files: &["30s_zh.wav"],
            languages: &[ZH],
            timestamps: TimestampMode::None,
        },
        Case {
            name: "batch_2",
            kind: Kind::Transcribe,
            files: &["15s_en.wav", "30s_zh.wav"],
            languages: &[EN, ZH],
            timestamps: TimestampMode::None,
        },
        Case {
            name: "long_en_180s",
            kind: Kind::Transcribe,
            files: &["180s_en.wav"],
            languages: &[EN],
            timestamps: TimestampMode::None,
        },
        Case {
            name: "long_zh_180s",
            kind: Kind::Transcribe,
            files: &["180s_zh.wav"],
            languages: &[ZH],
            timestamps: TimestampMode::None,
        },
    ];
    let long = vec![
        Case {
            name: "long_878s_transcribe",
            kind: Kind::Transcribe,
            files: &["D:/cohere-transcribe/artifacts/frankenstein_02_16k.wav"],
            languages: &[ZH],
            timestamps: TimestampMode::None,
        },
        Case {
            name: "long_878s_align",
            kind: Kind::Align,
            files: &["D:/cohere-transcribe/artifacts/frankenstein_02_16k.wav"],
            languages: &[ZH],
            timestamps: TimestampMode::Both,
        },
    ];
    let cpu = vec![
        Case {
            name: "short_en",
            kind: Kind::Transcribe,
            files: &["15s_en.wav"],
            languages: &[EN],
            timestamps: TimestampMode::None,
        },
        Case {
            name: "long_zh_180s",
            kind: Kind::Transcribe,
            files: &["180s_zh.wav"],
            languages: &[ZH],
            timestamps: TimestampMode::None,
        },
    ];
    match suite {
        Suite::Standard => standard,
        Suite::Long => long,
        Suite::Cpu => cpu,
        Suite::All => standard.into_iter().chain(long).collect(),
    }
}

fn resolve(fixtures: &Path, file: &str) -> PathBuf {
    let path = PathBuf::from(file);
    if path.is_absolute() {
        path
    } else {
        fixtures.join(file)
    }
}

fn load_wav(path: &Path) -> Result<(Vec<f32>, f64), String> {
    let samples = audio::load_path(path, audio::ChannelSelector::Average)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    let seconds = samples.len() as f64 / 16_000.0;
    Ok((samples, seconds))
}

// ---------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------

#[derive(Default, Clone, Copy, Serialize)]
struct Stages {
    preprocess_ms: f64,
    encode_ms: f64,
    decode_ms: f64,
    align_ms: f64,
}

#[derive(Clone, Copy, Serialize)]
struct Sample {
    wall_ms: f64,
    #[serde(flatten)]
    stages: Stages,
    peak_vram_mib: u64,
}

#[derive(Serialize)]
struct Measurement {
    name: &'static str,
    audio_s: f64,
    min_ms: f64,
    median_ms: f64,
    rtfx: f64,
    #[serde(flatten)]
    stages: Stages,
    #[serde(rename = "peak_rss_mib")]
    peak_rss_mb: f64,
    #[serde(rename = "peak_vram_mib")]
    peak_vram_mb: u64,
    vram_sampled: bool,
    samples: Vec<Sample>,
    #[serde(skip)]
    text_head: String,
}

fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len().is_multiple_of(2) {
        (values[mid - 1] + values[mid]) * 0.5
    } else {
        values[mid]
    }
}

fn summarize(
    name: &'static str,
    audio_s: f64,
    samples: Vec<Sample>,
    text_head: String,
    vram_sampled: bool,
) -> Measurement {
    // Keep each wall time paired with its own stages; sort separate copies.
    let middle =
        |select: fn(&Sample) -> f64| median(&mut samples.iter().map(select).collect::<Vec<_>>());
    let median_ms = middle(|s| s.wall_ms);
    let (_, peak_rss) = host_mem::working_set();
    Measurement {
        name,
        audio_s,
        min_ms: samples
            .iter()
            .map(|s| s.wall_ms)
            .fold(f64::INFINITY, f64::min),
        median_ms,
        rtfx: audio_s / (median_ms / 1000.0),
        stages: Stages {
            preprocess_ms: middle(|s| s.stages.preprocess_ms),
            encode_ms: middle(|s| s.stages.encode_ms),
            decode_ms: middle(|s| s.stages.decode_ms),
            align_ms: middle(|s| s.stages.align_ms),
        },
        peak_rss_mb: rss_mb(peak_rss),
        peak_vram_mb: samples.iter().map(|s| s.peak_vram_mib).max().unwrap_or(0),
        vram_sampled,
        samples,
        text_head,
    }
}

// ---------------------------------------------------------------------------
// Running
// ---------------------------------------------------------------------------

fn decode_options(language: Option<Language>) -> DecodeOptions {
    DecodeOptions {
        language,
        ..DecodeOptions::default()
    }
}

fn run_cpu_case(
    engine: &CpuEngine,
    case: &Case<'_>,
    args: &Args,
    sampler: &VramSampler,
) -> Result<Measurement, String> {
    let mut audios = Vec::with_capacity(case.files.len());
    let mut seconds = 0.0;
    for file in case.files {
        let (samples, audio_s) = load_wav(&resolve(&args.fixtures, file))?;
        seconds += audio_s;
        audios.push(samples);
    }
    let text = if case.kind == Kind::Align {
        engine
            .transcribe(&audios[0], &decode_options(case.languages[0]))
            .map_err(|error| format!("{error}"))?
            .text
    } else {
        String::new()
    };
    let mut samples = Vec::with_capacity(args.iters);
    let mut text_head = String::new();
    for iteration in 0..(args.warmup + args.iters) {
        sampler.reset();
        let started = Instant::now();
        // The engine records its own stage split, so a `cpu` row reports the same
        // `pre / enc / dec / align` columns as a GPU row.
        let mut stages = Stages::default();
        match case.kind {
            Kind::Transcribe => {
                for (audio, language) in audios.iter().zip(case.languages) {
                    let options = decode_options(*language);
                    let out = match case.timestamps {
                        TimestampMode::None => engine.transcribe(audio, &options),
                        mode => engine
                            .transcribe_with_timestamps(audio, &options, mode)
                            .map(|(out, _)| out),
                    }
                    .map_err(|error| format!("{error}"))?;
                    if iteration == 0 {
                        text_head = head(&out.text);
                    }
                    let t = engine.last_timings();
                    stages.preprocess_ms += t.preprocess_ms;
                    stages.encode_ms += t.encode_ms;
                    stages.decode_ms += t.decode_ms;
                    stages.align_ms += t.align_ms;
                }
            }
            Kind::Align => {
                let out = engine
                    .align_text(&audios[0], &text, case.languages[0], case.timestamps)
                    .map_err(|error| format!("{error}"))?;
                if iteration == 0 {
                    text_head = format!("{} words", out.chunks.len());
                }
                let t = engine.last_timings();
                stages = Stages {
                    preprocess_ms: t.preprocess_ms,
                    encode_ms: t.encode_ms,
                    decode_ms: t.decode_ms,
                    align_ms: t.align_ms,
                };
            }
        }
        let elapsed = started.elapsed().as_secs_f64() * 1000.0;
        if iteration >= args.warmup {
            samples.push(Sample {
                wall_ms: elapsed,
                stages,
                peak_vram_mib: sampler.peak_above_baseline_mib(),
            });
        }
    }
    Ok(summarize(
        case.name,
        seconds,
        samples,
        text_head,
        sampler.handle.is_some(),
    ))
}

fn run_gpu_case(
    engine: &mut GpuEngine,
    case: &Case<'_>,
    args: &Args,
    sampler: &VramSampler,
) -> Result<Measurement, String> {
    let mut audios = Vec::with_capacity(case.files.len());
    let mut seconds = 0.0;
    for file in case.files {
        let (samples, audio_s) = load_wav(&resolve(&args.fixtures, file))?;
        seconds += audio_s;
        audios.push(samples);
    }
    let refs: Vec<&[f32]> = audios.iter().map(|audio| audio.as_slice()).collect();
    // The align case needs a transcript to align to: one untimed pass.
    let text = if case.kind == Kind::Align {
        engine
            .transcribe(
                &refs[..1],
                &case.languages[..1],
                &decode_options(case.languages[0]),
                TimestampMode::None,
            )
            .map_err(|error| format!("{error}"))?[0]
            .text
            .clone()
    } else {
        String::new()
    };
    let mut samples = Vec::with_capacity(args.iters);
    let mut text_head = String::new();
    for iteration in 0..(args.warmup + args.iters) {
        sampler.reset();
        let started = Instant::now();
        let timings = match case.kind {
            Kind::Transcribe => {
                let out = engine
                    .transcribe(
                        &refs,
                        case.languages,
                        &decode_options(case.languages[0]),
                        case.timestamps,
                    )
                    .map_err(|error| format!("{error}"))?;
                if iteration == 0 {
                    text_head = head(&out[0].text);
                }
                out[0].timings
            }
            Kind::Align => {
                let out = engine
                    .align_text(&audios[0], &text, case.languages[0], case.timestamps)
                    .map_err(|error| format!("{error}"))?;
                if iteration == 0 {
                    text_head = format!("{} words", out.chunks.len());
                }
                engine.last_timings()
            }
        };
        let elapsed = started.elapsed().as_secs_f64() * 1000.0;
        if iteration >= args.warmup {
            samples.push(Sample {
                wall_ms: elapsed,
                stages: Stages {
                    preprocess_ms: timings.preprocess_ms,
                    encode_ms: timings.encode_ms,
                    decode_ms: timings.decode_ms,
                    align_ms: timings.align_ms,
                },
                peak_vram_mib: sampler.peak_above_baseline_mib(),
            });
        }
    }
    Ok(summarize(
        case.name,
        seconds,
        samples,
        text_head,
        sampler.handle.is_some(),
    ))
}

fn head(text: &str) -> String {
    let trimmed: String = text.chars().take(48).collect();
    if trimmed.len() < text.len() {
        format!("{trimmed}…")
    } else {
        trimmed
    }
}

fn print_table(label: &str, rows: &[Measurement]) {
    println!();
    println!("{label}");
    println!(
        "{:<20} {:>7} {:>8} {:>8} {:>7} {:>6} {:>7} {:>7} {:>7} {:>8}",
        "case", "audio_s", "min_ms", "med_ms", "RTFx", "pre", "enc", "dec", "align", "peak_MiB"
    );
    for row in rows {
        println!(
            "{:<20} {:>7.1} {:>8.1} {:>8.1} {:>7.2} {:>6.0} {:>7.0} {:>7.0} {:>7.0} {:>8}",
            row.name,
            row.audio_s,
            row.min_ms,
            row.median_ms,
            row.rtfx,
            row.stages.preprocess_ms,
            row.stages.encode_ms,
            row.stages.decode_ms,
            row.stages.align_ms,
            row.peak_vram_mb
        );
    }
    println!();
    println!("{:<20} {:>12} {:>12}", "case", "peak_RSS_MiB", "head");
    for row in rows {
        println!(
            "{:<20} {:>12.0} {:>12}",
            row.name, row.peak_rss_mb, row.text_head
        );
    }
}

// ---------------------------------------------------------------------------
// Micro benchmarks
// ---------------------------------------------------------------------------

#[path = "bench/micro.rs"]
mod micro;

fn main() {
    let args = match parse_args() {
        Ok(args) => args,
        Err(error) => {
            eprintln!("ct-bench: {error}");
            std::process::exit(2);
        }
    };
    reset_peak_working_set();
    let sampler = VramSampler::start();
    let load_started = Instant::now();
    let mut rows = Vec::new();
    let single = args.audio.as_deref().map(|path| [path]);
    let cases = if let Some(files) = &single {
        vec![Case {
            name: "single",
            kind: Kind::Transcribe,
            files,
            languages: std::slice::from_ref(&args.language),
            timestamps: args.timestamps.unwrap_or(TimestampMode::None),
        }]
    } else {
        suite_cases(args.suite)
    };
    match args.backend.as_str() {
        "cpu" => {
            let engine = match CpuEngine::load(&args.model) {
                Ok(engine) => engine,
                Err(error) => {
                    eprintln!("ct-bench: cannot load {}: {error}", args.model.display());
                    std::process::exit(1);
                }
            };
            let load_s = load_started.elapsed().as_secs_f64();
            let (rss, peak) = host_mem::working_set();
            println!(
                "load: {load_s:.3} s  backend=cpu  rss={:.0} MiB  peak_rss={:.0} MiB",
                rss_mb(rss),
                rss_mb(peak)
            );
            let mut failures = 0usize;
            for case in &cases {
                match run_cpu_case(&engine, case, &args, &sampler) {
                    Ok(row) => rows.push(row),
                    Err(error) => {
                        eprintln!("{}: {error}", case.name);
                        failures += 1;
                    }
                }
            }
            print_table("cpu", &rows);
            if failures > 0 {
                std::process::exit(1);
            }
        }
        backend @ ("gpu" | "auto") => {
            let selector = args
                .device
                .clone()
                .unwrap_or_else(|| DeviceSelector::from_env().unwrap_or_default());
            let engine = match GpuEngine::load_on(&args.model, &selector) {
                Ok(engine) => engine,
                Err(error) => {
                    eprintln!("ct-bench: cannot load {}: {error}", args.model.display());
                    std::process::exit(1);
                }
            };
            let load_s = load_started.elapsed().as_secs_f64();
            let (rss, peak) = host_mem::working_set();
            println!(
                "load: {load_s:.3} s  backend={backend}  adapter={}  rss={:.0} MiB  peak_rss={:.0} MiB  vram={} MiB",
                engine.adapter_description(),
                rss_mb(rss),
                rss_mb(peak),
                sampler.peak_above_baseline_mib()
            );
            if args.micro
                && let Err(error) = micro::run(&engine, &args)
            {
                eprintln!("ct-bench micro: {error}");
                std::process::exit(1);
            }
            let mut engine = engine;
            let mut failures = 0usize;
            for case in &cases {
                match run_gpu_case(&mut engine, case, &args, &sampler) {
                    Ok(row) => rows.push(row),
                    Err(error) => {
                        eprintln!("{}: {error}", case.name);
                        failures += 1;
                    }
                }
            }
            print_table("gpu", &rows);
            if args.json {
                print_json(&rows);
            }
            if failures > 0 {
                std::process::exit(1);
            }
        }
        other => {
            eprintln!("ct-bench: --backend must be gpu, auto or cpu (got {other:?})");
            std::process::exit(2);
        }
    }
    if args.json && args.backend == "cpu" {
        print_json(&rows);
    }
}

fn print_json(rows: &[Measurement]) {
    println!(
        "{}",
        serde_json::to_string(rows).expect("serialize benchmark results")
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retains_pairs_and_uses_all_timed_samples() {
        let samples = [(20.0, 9.0, 7), (10.0, 1.0, 19), (30.0, 3.0, 4)].map(
            |(wall_ms, decode_ms, peak_vram_mib)| Sample {
                wall_ms,
                stages: Stages {
                    decode_ms,
                    ..Default::default()
                },
                peak_vram_mib,
            },
        );
        let out = summarize("test", 1.0, samples.to_vec(), String::new(), true);
        assert_eq!(out.median_ms, 20.0);
        assert_eq!(out.rtfx, 50.0);
        assert_eq!(out.min_ms, 10.0);
        assert_eq!(out.stages.decode_ms, 3.0);
        assert_eq!(out.peak_vram_mb, 19);
        let json = serde_json::to_value(out).unwrap();
        assert_eq!(json["samples"][0]["wall_ms"], 20.0);
        assert_eq!(json["samples"][0]["decode_ms"], 9.0);
        assert_eq!(json["samples"][1]["peak_vram_mib"], 19);
        assert_eq!(json["decode_ms"], 3.0);
        assert_eq!(median(&mut [50.0, 30.0]), 40.0);
    }
}
