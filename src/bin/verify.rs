//! `ct-verify`: numerical parity and regression checks for the CPU engine.
//!
//! Every subcommand loads a real checkpoint from disk, so this binary is only
//! built with the `internals` feature:
//!
//! ```text
//! ct-verify layers     --model DIR --ref DIR [--wav FILE]
//! ct-verify transcribe --model DIR --wav FILE [--language en] [--mode verbatim] [--beams 1] [--ref DIR]
//! ct-verify timestamps --model DIR --wav FILE [--language en] [--ctc] [--ref DIR]
//! ct-verify align      --model DIR --wav FILE (--text FILE | --text-string STR) [--language en] [--ref DIR]
//! ct-verify samples    --model DIR [--samples FILE] [--limit N]
//! ct-verify all        --model DIR [--ref DIR]
//! ```
//!
//! `transcribe`, `timestamps`, `align` and `samples` run on the CPU engine by
//! default; `--gpu` (optionally `--device SELECTOR`) drives the same checks on
//! the `wgpu` engine, so `ct-verify samples --gpu --model DIR` is the GPU
//! counterpart of `D:/cohere-transcribe/scripts/run_checks.py`. `layers` is
//! CPU-only because it compares intermediate tensors.
//!
//! `--ref` points at a directory dumped by `tools/reference_dump.py` (one
//! `tensors.bin` + `index.json` + `meta.json` per audio). Without it the tool
//! still prints what it computed, with timings.

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use serde_json::{Value, json};

use cohere_transcribe_wgpu::alignment::AlignedAudio;
use cohere_transcribe_wgpu::cpu_engine::{CpuEngine, DecodeOptions, TimestampMode, Transcription};
use cohere_transcribe_wgpu::gpu::{DeviceSelector, GpuContext};
use cohere_transcribe_wgpu::gpu_engine::GpuEngine;
use cohere_transcribe_wgpu::reference::{Diff, Reference, diff};
use cohere_transcribe_wgpu::tokenizer::{Language, TranscriptMode};

/// Which engine `ct-verify` drives.
enum Engine {
    Cpu(Box<CpuEngine>),
    Gpu(Box<GpuEngine>),
}

impl Engine {
    fn features(
        &self,
        samples: &[f32],
    ) -> cohere_transcribe_wgpu::Result<cohere_transcribe_wgpu::MelFeatures> {
        match self {
            Engine::Cpu(engine) => engine.features(samples),
            Engine::Gpu(engine) => engine.features(&[samples]),
        }
    }

    fn transcribe(
        &mut self,
        samples: &[f32],
        options: &DecodeOptions,
    ) -> cohere_transcribe_wgpu::Result<Transcription> {
        match self {
            Engine::Cpu(engine) => engine.transcribe(samples, options),
            Engine::Gpu(engine) => {
                let got = engine.transcribe(
                    &[samples],
                    &[options.language],
                    options,
                    TimestampMode::Ctc,
                )?;
                let got = got.into_iter().next().unwrap_or_default();
                Ok(Transcription {
                    text: got.text,
                    chunk_texts: got.chunk_texts,
                    token_ids: got.token_ids,
                })
            }
        }
    }

    fn transcribe_with_timestamps(
        &mut self,
        samples: &[f32],
        options: &DecodeOptions,
        mode: TimestampMode,
    ) -> cohere_transcribe_wgpu::Result<(Transcription, AlignedAudio)> {
        match self {
            Engine::Cpu(engine) => engine.transcribe_with_timestamps(samples, options, mode),
            Engine::Gpu(engine) => {
                let got = engine
                    .transcribe(&[samples], &[options.language], options, mode)?
                    .into_iter()
                    .next()
                    .unwrap_or_default();
                let aligned = got.aligned.unwrap_or_default();
                Ok((
                    Transcription {
                        text: got.text,
                        chunk_texts: got.chunk_texts,
                        token_ids: got.token_ids,
                    },
                    aligned,
                ))
            }
        }
    }

    fn align_text(
        &mut self,
        samples: &[f32],
        text: &str,
        language: Option<Language>,
        mode: TimestampMode,
    ) -> cohere_transcribe_wgpu::Result<AlignedAudio> {
        match self {
            Engine::Cpu(engine) => engine.align_text(samples, text, language, mode),
            Engine::Gpu(engine) => engine.align_text(samples, text, language, mode),
        }
    }

    fn config(&self) -> &cohere_transcribe_wgpu::CohereAsrConfig {
        match self {
            Engine::Cpu(engine) => engine.config(),
            Engine::Gpu(engine) => engine.config(),
        }
    }

    fn processor(&self) -> &cohere_transcribe_wgpu::ProcessorConfig {
        match self {
            Engine::Cpu(engine) => engine.processor(),
            Engine::Gpu(engine) => engine.processor(),
        }
    }
}

fn main() {
    let args = match Args::parse(std::env::args().skip(1).collect()) {
        Ok(args) => args,
        Err(message) => {
            eprintln!("ct-verify: {message}\n\n{}", Args::usage());
            std::process::exit(2);
        }
    };
    let result = match args.command.as_str() {
        "layers" => run_layers(&args),
        "transcribe" => run_transcribe(&args),
        "timestamps" => run_timestamps(&args),
        "align" => run_align(&args),
        "samples" => run_samples(&args),
        "all" => run_all(&args),
        other => Err(format!("unknown command {other:?}\n\n{}", Args::usage())),
    };
    match result {
        Ok(failures) => {
            println!(
                "{}",
                json!({
                    "event": "summary",
                    "model": args.model.display().to_string(),
                    "failures": failures,
                    "peak_rss_bytes": rss::peak_working_set(),
                })
            );
            if !failures.is_empty() {
                std::process::exit(1);
            }
        }
        Err(message) => {
            eprintln!("ct-verify: {message}");
            std::process::exit(2);
        }
    }
}

// ---------------------------------------------------------------------------
// Commands
// ---------------------------------------------------------------------------

fn run_layers(args: &Args) -> std::result::Result<Vec<String>, String> {
    let reference = args.reference()?;
    let mut engine = args.engine()?;
    let Engine::Cpu(cpu_engine) = &mut engine else {
        return Err("`layers` runs on the CPU engine only".to_string());
    };
    let cpu_engine = &mut **cpu_engine;
    let wav = args.wav_or_reference(&reference)?;
    let samples = cohere_transcribe_wgpu::audio::load_path(
        wav.as_path(),
        cohere_transcribe_wgpu::ChannelSelector::Average,
    )
    .map_err(|error| error.to_string())?;
    let mut failures = Vec::new();
    // Accept a tensor when it is close in absolute terms or within a tenth of a
    // percent of the reference's own magnitude, which is what an `f32` stack of
    // 48 blocks can promise against PyTorch's summation order.
    let report = |failures: &mut Vec<String>,
                  name: &str,
                  expected: &[f32],
                  actual: &[f32],
                  tolerance: f32| {
        let diff = compare(name, expected, actual);
        if diff.max_abs > tolerance && diff.max_rel > 1e-3 {
            failures.push(format!("{name} ({diff})"));
        }
    };
    let started = Instant::now();
    let features = cpu_engine
        .features(&samples)
        .map_err(|error| error.to_string())?;
    let dumped = reference.get("input_features");
    let valid = reference.mask_sum();
    let bins = features.feature_size;
    report(
        &mut failures,
        "input_features",
        &dumped.data[..valid * bins],
        &features.input_features[..valid * bins],
        1e-3,
    );
    let (_, blocks) = cpu_engine
        .encoder_layers(&samples)
        .map_err(|error| error.to_string())?;
    for (layer, hidden) in &blocks {
        report(
            &mut failures,
            &format!("enc_layer_{layer}"),
            &reference.get(&format!("enc_layer_{layer}")).data,
            hidden,
            4e-3,
        );
    }
    let last = cpu_engine
        .encoder_layers_output(&samples)
        .map_err(|error| error.to_string())?;
    report(
        &mut failures,
        "enc_last_hidden_state",
        &reference.get("enc_last_hidden_state").data,
        &last,
        2e-4,
    );
    // The alignment heads, and the decoder's prefill on its own prompt.
    let logits = cpu_engine
        .alignment_logits(&features)
        .map_err(|error| error.to_string())?;
    report(
        &mut failures,
        "word_timestamp_logits",
        &reference.get("word_timestamp_logits").data,
        &logits[0].word_timestamp,
        2e-1,
    );
    // This port drops the feature extractor's trailing all-zero frame, so the
    // boundary head runs on one frame less than the reference's padded batch.
    let expected = reference.get("word_boundary_logits");
    let frames = logits[0].word_boundary.len().min(expected.data.len());
    report(
        &mut failures,
        "word_boundary_logits",
        &expected.data[..frames],
        &logits[0].word_boundary[..frames],
        1e-2,
    );
    let prompt: Vec<u32> = reference
        .get("decoder_input_ids")
        .data
        .iter()
        .map(|value| *value as u32)
        .collect();
    let (bridge, hidden) = cpu_engine
        .decoder_prefill(&samples, &prompt)
        .map_err(|error| error.to_string())?;
    report(
        &mut failures,
        "bridge",
        &reference.get("bridge").data,
        &bridge,
        5e-3,
    );
    report(
        &mut failures,
        "dec_last_hidden_state",
        &reference.get("dec_last_hidden_state").data,
        &hidden,
        5e-3,
    );
    let logits = cpu_engine
        .decoder()
        .expect("decoder loaded (Full scope)")
        .logits(&hidden, prompt.len());
    report(
        &mut failures,
        "dec_logits",
        &reference.get("dec_logits").data,
        &logits,
        5e-2,
    );
    println!(
        "layers: {} tensors in {:.2?}",
        6 + blocks.len(),
        started.elapsed()
    );
    Ok(failures)
}

fn run_transcribe(args: &Args) -> std::result::Result<Vec<String>, String> {
    let mut engine = args.engine()?;
    let samples = args.wav_samples()?;
    let options = args.decode_options();
    let started = Instant::now();
    let transcription = engine
        .transcribe(&samples, &options)
        .map_err(|error| error.to_string())?;
    let elapsed = started.elapsed();
    println!(
        "{}",
        json!({
            "event": "transcribe",
            "audio_s": samples.len() as f64 / 16_000.0,
            "beams": options.beams,
            "mode": options.mode.as_str(),
            "language": options.language.map(Language::code),
            "seconds": elapsed.as_secs_f64(),
            "rtfx": (samples.len() as f64 / 16_000.0) / elapsed.as_secs_f64(),
            "text": transcription.text,
            "tokens": transcription.token_ids.first().map(Vec::len),
        })
    );
    let mut failures = Vec::new();
    if let Ok(reference) = args.reference() {
        let beams = options.beams;
        // `greedy_ids` / `beam{beams}_ids` hold one row per audio chunk.
        let expected_ids = |key: &str| -> Vec<Vec<u32>> {
            reference
                .result(key)
                .as_array()
                .map(|rows| {
                    rows.iter()
                        .map(|row| {
                            row.as_array()
                                .map(|values| {
                                    values
                                        .iter()
                                        .map(|value| value.as_u64().unwrap_or(0) as u32)
                                        .collect()
                                })
                                .unwrap_or_default()
                        })
                        .collect()
                })
                .unwrap_or_default()
        };
        let ids_key = if beams == 1 {
            "greedy_ids".to_string()
        } else {
            format!("beam{beams}_ids")
        };
        // A batched `generate` keeps appending the pad token to chunks that
        // finished early; this engine decodes one chunk at a time and stops each
        // at its own end-of-text, so trailing pads are stripped on both sides.
        let pad = engine.config().decoder_config.pad_token_id.unwrap_or(2);
        let trim = |row: &Vec<u32>| -> Vec<u32> {
            let mut row = row.clone();
            while row.last() == Some(&pad) {
                row.pop();
            }
            row
        };
        let ids: Vec<Vec<u32>> = expected_ids(&ids_key).iter().map(trim).collect();
        let actual: Vec<Vec<u32>> = transcription.token_ids.iter().map(trim).collect();
        let rows_equal = ids.len() == actual.len()
            && ids
                .iter()
                .zip(&actual)
                .all(|(expected, actual)| expected == actual);
        println!("token ids equal: {rows_equal} ({} rows)", ids.len());
        if !rows_equal {
            for (row, (expected, actual)) in ids.iter().zip(&actual).enumerate() {
                if expected == actual {
                    continue;
                }
                let first = expected
                    .iter()
                    .zip(actual)
                    .position(|(expected, actual)| expected != actual)
                    .unwrap_or(expected.len().min(actual.len()));
                println!(
                    "  row {row}: {} tokens vs {}; first difference at {first}: {:?} vs {:?}",
                    actual.len(),
                    expected.len(),
                    actual.get(first),
                    expected.get(first)
                );
            }
            failures.push(format!("{ids_key} differ"));
        }
        if beams == 1 {
            let texts: Vec<String> = reference
                .result("greedy_text")
                .as_array()
                .map(|rows| {
                    rows.iter()
                        .filter_map(|row| row.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            if texts.len() > 1 {
                // Long audio: one reference text per chunk, and the joined text
                // is only defined by `processor.decode(audio_chunk_index=...)`.
                println!("chunk texts equal: {}", texts == transcription.chunk_texts);
                if texts != transcription.chunk_texts {
                    failures.push("per-chunk transcripts differ".to_string());
                }
            } else if transcription.text != texts.first().cloned().unwrap_or_default() {
                failures.push("transcript differs from the reference".to_string());
            }
        }
    }
    println!("text: {}", transcription.text);
    Ok(failures)
}

fn run_timestamps(args: &Args) -> std::result::Result<Vec<String>, String> {
    let mut engine = args.engine()?;
    let samples = args.wav_samples()?;
    let options = args.decode_options();
    let mode = if args.flag("--ctc") {
        TimestampMode::Ctc
    } else {
        TimestampMode::Both
    };
    let started = Instant::now();
    let (transcription, aligned) = engine
        .transcribe_with_timestamps(&samples, &options, mode)
        .map_err(|error| error.to_string())?;
    let elapsed = started.elapsed();
    println!(
        "{}",
        json!({
            "event": "timestamps",
            "mode": if mode == TimestampMode::Both { "10ms" } else { "80ms" },
            "seconds": elapsed.as_secs_f64(),
            "words": aligned.chunks.len(),
            "unaligned": aligned.unaligned_words.len(),
            "alignment_error": aligned.alignment_error,
            "text": transcription.text,
            "first_words": aligned.chunks.iter().take(5).map(|word| json!({
                "text": word.word, "start": word.start_s, "end": word.end_s,
            })).collect::<Vec<_>>(),
        })
    );
    let mut failures = Vec::new();
    if let Ok(reference) = args.reference() {
        let key = if mode == TimestampMode::Both {
            "aligned"
        } else {
            "ctc_aligned"
        };
        // The reference dump aligns every chunk on its own row, so its words
        // carry no offset; this engine joins the chunks into one timeline.
        let rows = reference
            .result(key)
            .as_array()
            .cloned()
            .unwrap_or_default();
        let features = engine
            .features(&samples)
            .map_err(|error| error.to_string())?;
        let hop = engine.processor().feature_extractor.hop_length as f64
            / engine.processor().feature_extractor.sampling_rate as f64;
        let mut offset = 0.0f64;
        let mut cursor = 0usize;
        for (row, expected) in rows.iter().enumerate() {
            let expected_words = expected_words(expected);
            let end = (cursor + expected_words.len()).min(aligned.chunks.len());
            let shifted = AlignedAudio {
                text: aligned.text.clone(),
                chunks: aligned.chunks[cursor..end]
                    .iter()
                    .map(|word| cohere_transcribe_wgpu::alignment::WordTimestamp {
                        word: word.word.clone(),
                        start_s: word.start_s - offset,
                        end_s: word.end_s - offset,
                    })
                    .collect(),
                unaligned_words: Vec::new(),
                alignment_error: None,
            };
            failures.extend(compare_words(
                &format!("{key} chunk {row}"),
                expected,
                &shifted,
                1,
            ));
            cursor += expected_words.len();
            offset += features.attention_mask_sum(row) as f64 * hop;
        }
        if cursor != aligned.chunks.len() {
            failures.push(format!(
                "{key}: {} words across {} chunks, reference rows cover {cursor}",
                aligned.chunks.len(),
                rows.len()
            ));
        }
    }
    Ok(failures)
}

fn run_align(args: &Args) -> std::result::Result<Vec<String>, String> {
    let mut engine = args.engine()?;
    let samples = args.wav_samples()?;
    let text = match (&args.text_string, &args.text) {
        (Some(text), _) => text.clone(),
        (None, Some(path)) => std::fs::read_to_string(path)
            .map_err(|error| format!("read {}: {error}", path.display()))?,
        _ => return Err("align needs --text FILE or --text-string STR".to_string()),
    };
    let mode = if args.flag("--ctc") {
        TimestampMode::Ctc
    } else {
        TimestampMode::Both
    };
    let started = Instant::now();
    let aligned = engine
        .align_text(&samples, text.trim(), args.decode_options().language, mode)
        .map_err(|error| error.to_string())?;
    let elapsed = started.elapsed();
    println!(
        "{}",
        json!({
            "event": "align",
            "seconds": elapsed.as_secs_f64(),
            "rtfx": (samples.len() as f64 / 16_000.0) / elapsed.as_secs_f64(),
            "words": aligned.chunks.len(),
            "unaligned": aligned.unaligned_words.len(),
            "alignment_error": aligned.alignment_error,
            "text": aligned.text,
            "first_words": aligned.chunks.iter().take(5).map(|word| json!({
                "text": word.word, "start": word.start_s, "end": word.end_s,
            })).collect::<Vec<_>>(),
        })
    );
    let mut failures = Vec::new();
    if let Ok(reference) = args.reference() {
        failures.extend(compare_words(
            "forced",
            reference.result("forced"),
            &aligned,
            1,
        ));
    }
    Ok(failures)
}

fn run_samples(args: &Args) -> std::result::Result<Vec<String>, String> {
    let mut engine = args.engine()?;
    let path = args
        .samples
        .clone()
        .unwrap_or_else(|| args.model.join("tests/samples.json"));
    let text = std::fs::read_to_string(&path)
        .map_err(|error| format!("read {}: {error}", path.display()))?;
    let samples: Value = serde_json::from_str(&text).map_err(|error| error.to_string())?;
    let entries = samples["samples"]
        .as_array()
        .ok_or_else(|| format!("{} has no `samples` array", path.display()))?;
    let limit = args.limit.unwrap_or(entries.len()).min(entries.len());
    let mut failures = Vec::new();
    let mut checked_words = 0usize;
    let mut word_frames_off = 0usize;
    for entry in entries.iter().take(limit) {
        let id = entry["sample_id"].as_str().unwrap_or("?");
        let relative = entry["audio"].as_str().unwrap_or("");
        let audio = [
            args.model.join("tests").join(relative),
            args.model.join(relative),
        ]
        .into_iter()
        .find(|path| path.is_file())
        .unwrap_or_else(|| args.model.join("tests").join(relative));
        let language = entry["language"]
            .as_str()
            .and_then(Language::from_code)
            .ok_or_else(|| format!("{id}: unknown language"))?;
        let samples = if audio.is_file() {
            cohere_transcribe_wgpu::audio::load_path(
                audio.as_path(),
                cohere_transcribe_wgpu::ChannelSelector::Average,
            )
            .map_err(|error| error.to_string())?
        } else {
            eprintln!("skipping {id}: no {}", audio.display());
            continue;
        };
        for mode in [TranscriptMode::Verbatim, TranscriptMode::Clean] {
            let expected = &entry["outputs"][mode.as_str()];
            let expected_text = expected["transcript"].as_str().unwrap_or("");
            let mut options = args.decode_options();
            options.language = Some(language);
            options.mode = mode;
            let started = Instant::now();
            let (transcription, aligned) = engine
                .transcribe_with_timestamps(&samples, &options, TimestampMode::Both)
                .map_err(|error| error.to_string())?;
            let elapsed = started.elapsed();
            let text_ok = transcription.text == expected_text;
            let words = compare_words(&format!("{id} {}", mode.as_str()), expected, &aligned, 1);
            checked_words += aligned.chunks.len();
            word_frames_off += words.len();
            // The 80 ms CTC times are recorded too; they need a second,
            // CTC-only head pass, so they are opt-in.
            let ctc = if args.flag("--ctc-words") {
                let (_, ctc_aligned) = engine
                    .transcribe_with_timestamps(&samples, &options, TimestampMode::Ctc)
                    .map_err(|error| error.to_string())?;
                compare_words(
                    &format!("{id} {} ctc", mode.as_str()),
                    &serde_json::json!({ "words": expected["ctc_words"] }),
                    &ctc_aligned,
                    0,
                )
            } else {
                Vec::new()
            };
            println!(
                "{}",
                json!({
                    "event": "sample",
                    "id": id,
                    "language": language.code(),
                    "mode": mode.as_str(),
                    "seconds": elapsed.as_secs_f64(),
                    "text_equal": text_ok,
                    "words": aligned.chunks.len(),
                    "words_off_by_one_frame": words.len(),
                    "ctc_words_off": ctc.len(),
                    "first_mismatch": words.first(),
                    "first_ctc_mismatch": ctc.first(),
                })
            );
            if !text_ok {
                failures.push(format!(
                    "{id} {} transcript: {:?}",
                    mode.as_str(),
                    transcription.text
                ));
            }
            failures.extend(words);
            failures.extend(ctc);
        }
    }
    println!(
        "{}",
        json!({"event": "samples", "count": limit, "words": checked_words, "words_off_by_one_frame": word_frames_off})
    );
    Ok(failures)
}

fn run_all(args: &Args) -> std::result::Result<Vec<String>, String> {
    let mut failures = Vec::new();
    for wav in args.wavs() {
        let mut sub = args.clone();
        sub.wav = Some(wav.clone());
        println!("== {}", wav.display());
        failures.extend(run_transcribe(&sub)?);
        sub.beams = 2;
        failures.extend(run_transcribe(&sub)?);
        sub.beams = 1;
        failures.extend(run_timestamps(&sub)?);
        sub.ctc = true;
        failures.extend(run_timestamps(&sub)?);
        sub.ctc = false;
        if let Ok(reference) = args.reference() {
            let forced = reference.result("forced_reference").as_str().unwrap_or("");
            if !forced.is_empty() {
                let mut align = sub.clone();
                align.text_string = Some(forced.to_string());
                failures.extend(run_align(&align)?);
            }
        }
    }
    Ok(failures)
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn compare(name: &str, expected: &[f32], actual: &[f32]) -> Diff {
    let diff = diff(expected, actual);
    println!("{name}: {diff}");
    diff
}

/// The reference words of `value`, from either a dump's `chunks`
/// (`{"text", "timestamp": [start, end]}`) or `samples.json`'s `words`
/// (`[text, start, end]`).
fn expected_words(value: &Value) -> Vec<(String, f64, f64)> {
    if let Some(chunks) = value["chunks"].as_array() {
        return chunks
            .iter()
            .map(|chunk| {
                (
                    chunk["text"].as_str().unwrap_or("").to_string(),
                    chunk["timestamp"][0].as_f64().unwrap_or(f64::NAN),
                    chunk["timestamp"][1].as_f64().unwrap_or(f64::NAN),
                )
            })
            .collect();
    }
    value["words"]
        .as_array()
        .map(|words| {
            words
                .iter()
                .map(|word| {
                    (
                        word[0].as_str().unwrap_or("").to_string(),
                        word[1].as_f64().unwrap_or(f64::NAN),
                        word[2].as_f64().unwrap_or(f64::NAN),
                    )
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Compare word times, returning one message per word off by more than
/// `frames` 10 ms frames.
fn compare_words(name: &str, expected: &Value, actual: &AlignedAudio, frames: i64) -> Vec<String> {
    let expected = expected_words(expected);
    if expected.is_empty() {
        return Vec::new();
    }
    let mut failures = Vec::new();
    if expected.len() != actual.chunks.len() {
        failures.push(format!(
            "{name}: {} words vs {}",
            actual.chunks.len(),
            expected.len()
        ));
        return failures;
    }
    for (index, (word, (expected_text, start, end))) in
        actual.chunks.iter().zip(&expected).enumerate()
    {
        let off = ((word.start_s - start).abs() * 100.0).round() as i64;
        let off_end = ((word.end_s - end).abs() * 100.0).round() as i64;
        if &word.word != expected_text || off > frames || off_end > frames {
            failures.push(format!(
                "{name} word {index}: {:?} ({:.2}, {:.2}) vs {expected_text:?} ({start:.2}, {end:.2})",
                word.word, word.start_s, word.end_s
            ));
        }
    }
    failures
}

/// Peak working set of this process, for the memory report.
mod rss {
    #[cfg(windows)]
    #[repr(C)]
    #[allow(non_snake_case)]
    struct ProcessMemoryCounters {
        cb: u32,
        PageFaultCount: u32,
        PeakWorkingSetSize: usize,
        WorkingSetSize: usize,
        QuotaPeakPagedPoolUsage: usize,
        QuotaPagedPoolUsage: usize,
        QuotaPeakNonPagedPoolUsage: usize,
        QuotaNonPagedPoolUsage: usize,
        PagefileUsage: usize,
        PeakPagefileUsage: usize,
    }

    #[cfg(windows)]
    pub fn peak_working_set() -> Option<u64> {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn K32GetProcessMemoryInfo(
                process: *mut core::ffi::c_void,
                counters: *mut ProcessMemoryCounters,
                size: u32,
            ) -> i32;
        }
        let mut counters: ProcessMemoryCounters = unsafe { std::mem::zeroed() };
        counters.cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
        // SAFETY: the handle is this process and the structure is sized by `cb`.
        let ok =
            unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
        (ok != 0).then_some(counters.PeakWorkingSetSize as u64)
    }

    #[cfg(not(windows))]
    pub fn peak_working_set() -> Option<u64> {
        None
    }
}

// ---------------------------------------------------------------------------
// Arguments
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Args {
    command: String,
    model: PathBuf,
    wav: Option<PathBuf>,
    reference: Option<PathBuf>,
    language: Option<String>,
    mode: TranscriptMode,
    beams: usize,
    text: Option<PathBuf>,
    text_string: Option<String>,
    samples: Option<PathBuf>,
    limit: Option<usize>,
    ctc: bool,
    gpu: bool,
    device: Option<String>,
    flags: HashMap<String, bool>,
}

impl Args {
    fn usage() -> &'static str {
        "ct-verify <layers|transcribe|timestamps|align|samples|all> --model DIR [options]"
    }

    fn parse(tokens: Vec<String>) -> std::result::Result<Self, String> {
        let mut iter = tokens.into_iter();
        let command = iter.next().ok_or_else(|| "no command".to_string())?;
        let mut args = Args {
            command,
            model: PathBuf::new(),
            wav: None,
            reference: None,
            language: Some("en".to_string()),
            mode: TranscriptMode::Verbatim,
            beams: 1,
            text: None,
            text_string: None,
            samples: None,
            limit: None,
            ctc: false,
            gpu: false,
            device: None,
            flags: HashMap::new(),
        };
        while let Some(token) = iter.next() {
            let mut take = |name: &str| -> std::result::Result<String, String> {
                iter.next().ok_or_else(|| format!("{name} needs a value"))
            };
            match token.as_str() {
                "--model" | "--model-dir" => args.model = PathBuf::from(take("--model")?),
                "--wav" | "--audio" => args.wav = Some(PathBuf::from(take("--wav")?)),
                "--ref" | "--reference" => args.reference = Some(PathBuf::from(take("--ref")?)),
                "--language" | "--lang" => {
                    let language = take("--language")?;
                    args.language = if language == "none" || language == "auto" {
                        None
                    } else {
                        Some(language)
                    };
                }
                "--mode" => {
                    let mode = take("--mode")?;
                    args.mode = TranscriptMode::from_code(&mode)
                        .ok_or_else(|| format!("unknown transcript mode {mode:?}"))?;
                }
                "--beams" | "--num-beams" => {
                    args.beams = take("--beams")?
                        .parse()
                        .map_err(|_| "bad --beams".to_string())?;
                }
                "--text" => args.text = Some(PathBuf::from(take("--text")?)),
                "--text-string" => args.text_string = Some(take("--text-string")?),
                "--samples" => args.samples = Some(PathBuf::from(take("--samples")?)),
                "--limit" => {
                    args.limit = Some(
                        take("--limit")?
                            .parse()
                            .map_err(|_| "bad --limit".to_string())?,
                    );
                }
                "--gpu" => args.gpu = true,
                "--device" | "--gpu-device" => {
                    args.device = Some(take("--device")?);
                    args.gpu = true;
                }
                "--ctc" => args.ctc = true,
                flag if flag.starts_with("--") => {
                    args.flags.insert(flag.to_string(), true);
                }
                other => return Err(format!("unexpected argument {other:?}")),
            }
        }
        if args.model.as_os_str().is_empty() {
            return Err("--model DIR is required".to_string());
        }
        Ok(args)
    }

    fn flag(&self, name: &str) -> bool {
        self.ctc && name == "--ctc" || self.flags.contains_key(name)
    }

    fn engine(&self) -> std::result::Result<Engine, String> {
        if self.gpu {
            let selector = match &self.device {
                Some(spec) => DeviceSelector::parse(spec).map_err(|error| error.to_string())?,
                None => DeviceSelector::from_env().unwrap_or_default(),
            };
            // Compile the kernels first so the load is warmed the same way the
            // `cohere-transcribe` binary does it.
            let _ = GpuContext::new_on(&selector).map_err(|error| error.to_string())?;
            GpuEngine::load_on(&self.model, &selector)
                .map(|engine| Engine::Gpu(Box::new(engine)))
                .map_err(|error| error.to_string())
        } else {
            CpuEngine::load(&self.model)
                .map(|engine| Engine::Cpu(Box::new(engine)))
                .map_err(|error| error.to_string())
        }
    }

    fn reference(&self) -> std::result::Result<Reference, String> {
        let dir = self
            .reference
            .clone()
            .ok_or_else(|| "this check needs --ref DIR".to_string())?;
        Reference::from_dir(&dir).map_err(|error| format!("{}: {error}", dir.display()))
    }

    fn wav_samples(&self) -> std::result::Result<Vec<f32>, String> {
        let wav = self
            .wav
            .clone()
            .ok_or_else(|| "--wav FILE is required".to_string())?;
        cohere_transcribe_wgpu::audio::load_path(
            wav.as_path(),
            cohere_transcribe_wgpu::ChannelSelector::Average,
        )
        .map_err(|error| error.to_string())
    }

    fn wav_or_reference(&self, reference: &Reference) -> std::result::Result<PathBuf, String> {
        if let Some(wav) = &self.wav {
            return Ok(wav.clone());
        }
        let wav = reference.wav();
        if wav.is_empty() {
            return Err("--wav FILE is required".to_string());
        }
        Ok(PathBuf::from(wav))
    }

    fn decode_options(&self) -> DecodeOptions {
        DecodeOptions {
            language: self.language.as_deref().and_then(Language::from_code),
            mode: self.mode,
            beams: self.beams,
            ..DecodeOptions::default()
        }
    }

    fn wavs(&self) -> Vec<PathBuf> {
        if let Some(wav) = &self.wav {
            return vec![wav.clone()];
        }
        self.reference
            .as_ref()
            .and_then(|dir| Reference::from_dir(dir).ok())
            .map(|reference| vec![PathBuf::from(reference.wav())])
            .unwrap_or_default()
    }
}
