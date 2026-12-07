//! End-to-end checks of the CPU engine against the transcripts and word times
//! each published checkpoint ships in its own `tests/samples.json`.
//!
//! These run the whole pipeline — WAV decoding, log-Mel, 24/48 encoder blocks,
//! greedy decoding, both alignment heads and the timestamp dynamic programs —
//! and compare with the reference outputs recorded next to the checkpoint. The
//! samples are 16 kHz mono, so no resampling sits between the two.
//!
//! Everything is skipped when the checkpoints are absent, so `cargo test` works
//! on a machine without them.
#![cfg(feature = "internals")]

use std::path::PathBuf;

use cohere_transcribe_wgpu::ChannelSelector;
use cohere_transcribe_wgpu::audio;
use cohere_transcribe_wgpu::cpu_engine::{CpuEngine, DecodeOptions, TimestampMode};
use cohere_transcribe_wgpu::tokenizer::{Language, TranscriptMode};
use serde_json::Value;

fn model_root() -> PathBuf {
    std::env::var_os("COHERE_ASR_TEST_MODELS")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("D:/cohere-transcribe/models"))
}

/// `(checkpoint directory, samples)` for every published checkpoint present.
fn checkpoints() -> Vec<(PathBuf, CpuEngine, Vec<Value>)> {
    ["cohere-transcribe-2.0-nano", "cohere-transcribe-2.0"]
        .into_iter()
        .filter_map(|name| {
            let dir = model_root().join(name);
            let text = std::fs::read_to_string(dir.join("tests/samples.json")).ok()?;
            let value: Value = serde_json::from_str(&text).expect("samples.json");
            let engine = CpuEngine::load(&dir).expect("load checkpoint");
            Some((
                dir,
                engine,
                value["samples"].as_array().cloned().unwrap_or_default(),
            ))
        })
        .collect()
}

#[test]
fn transcripts_match_the_checkpoint_samples() {
    let checkpoints = checkpoints();
    if checkpoints.is_empty() {
        eprintln!(
            "skipping: no checkpoint with tests/samples.json under {}",
            model_root().display()
        );
        return;
    }
    for (dir, engine, samples) in &checkpoints {
        for sample in samples.iter().take(2) {
            let id = sample["sample_id"].as_str().unwrap_or("?");
            let audio_path = dir
                .join("tests")
                .join(sample["audio"].as_str().unwrap_or(""));
            if !audio_path.is_file() {
                eprintln!("skipping {id}: no {}", audio_path.display());
                continue;
            }
            let language = sample["language"]
                .as_str()
                .and_then(Language::from_code)
                .expect("language");
            let waveform =
                audio::load_path(audio_path.as_path(), ChannelSelector::Average).expect("audio");
            for mode in [TranscriptMode::Verbatim, TranscriptMode::Clean] {
                let options = DecodeOptions {
                    language: Some(language),
                    mode,
                    ..DecodeOptions::default()
                };
                let transcription = engine.transcribe(&waveform, &options).expect("transcribe");
                assert_eq!(
                    transcription.text,
                    sample["outputs"][mode.as_str()]["transcript"]
                        .as_str()
                        .unwrap_or(""),
                    "{id} ({}) {}",
                    dir.display(),
                    mode.as_str()
                );
            }
        }
    }
}

#[test]
fn word_times_match_the_checkpoint_samples() {
    let checkpoints = checkpoints();
    if checkpoints.is_empty() {
        return;
    }
    for (dir, engine, samples) in &checkpoints {
        for sample in samples.iter().take(1) {
            let id = sample["sample_id"].as_str().unwrap_or("?");
            let audio_path = dir
                .join("tests")
                .join(sample["audio"].as_str().unwrap_or(""));
            if !audio_path.is_file() {
                continue;
            }
            let language = sample["language"]
                .as_str()
                .and_then(Language::from_code)
                .expect("language");
            let waveform =
                audio::load_path(audio_path.as_path(), ChannelSelector::Average).expect("audio");
            let options = DecodeOptions {
                language: Some(language),
                ..DecodeOptions::default()
            };
            let (_, aligned) = engine
                .transcribe_with_timestamps(&waveform, &options, TimestampMode::Both)
                .expect("timestamps");
            let expected = sample["outputs"]["verbatim"]["words"]
                .as_array()
                .cloned()
                .unwrap_or_default();
            assert_eq!(aligned.chunks.len(), expected.len(), "{id}: word count");
            for (index, (word, expected)) in aligned.chunks.iter().zip(&expected).enumerate() {
                assert_eq!(
                    word.word,
                    expected[0].as_str().unwrap_or(""),
                    "{id} word {index}"
                );
                let start = expected[1].as_f64().unwrap_or(f64::NAN);
                let end = expected[2].as_f64().unwrap_or(f64::NAN);
                // `10 ms` frames: PyTorch's vectorised log-sigmoid differs from
                // libm by one ulp, which can move a near-tie by one frame.
                assert!(
                    (word.start_s - start).abs() < 1.5e-2 && (word.end_s - end).abs() < 1.5e-2,
                    "{id} word {index} {:?}: ({}, {}) vs ({start}, {end})",
                    word.word,
                    word.start_s,
                    word.end_s
                );
            }
        }
    }
}
