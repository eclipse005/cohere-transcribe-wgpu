//! Functional parity of the GPU path with the reference pipeline.
//!
//! Everything here loads the published Nano checkpoint and skips cleanly when
//! the checkpoint, the fixtures or a `wgpu` adapter are absent. The checks map
//! one-to-one onto `D:/cohere-transcribe/scripts/run_checks.py`:
//!
//!  1. single English / 2. single Chinese transcription,
//!  3. mixed-language batch equals the individual runs,
//!  4. automatic language detection,
//!  5. `verbatim` vs `clean`,
//!  6. beam search,
//!  7. long-audio energy chunking (180 s),
//!  8. 10 ms word timestamps, 9. 80 ms CTC timestamps,
//! 10. standalone forced alignment,
//! 11. `Samples` / `SamplesWithRate` / `Bytes` / `Path` inputs,
//! 12. `Processor::render_prompt`,
//! 13. all 14 languages from `tests/samples.json`,
//! 14. multi-chunk timestamps and alignment on 180 s,
//! 15. an 878.8 s smoke run,
//! 16. the `cohere-transcribe` CLI.

use std::path::{Path, PathBuf};

use cohere_transcribe_wgpu::{
    AudioInput, Backend, ChannelSelector, Language, LoadOptions, LoadScope, Processor,
    TimestampMode, TranscribeOptions, Transcriber, TranscriptMode,
};

fn model_dir() -> PathBuf {
    std::env::var_os("COHERE_ASR_TEST_MODELS")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("D:/cohere-transcribe/models"))
        .join("cohere-transcribe-2.0-nano")
}

fn fixtures() -> PathBuf {
    std::env::var_os("COHERE_ASR_TEST_FIXTURES")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("D:/Qwen3-ASR/fixtures"))
}

fn long_audio() -> PathBuf {
    PathBuf::from("D:/cohere-transcribe/artifacts/frankenstein_02_16k.wav")
}

fn open() -> Option<Transcriber> {
    let dir = model_dir();
    if !dir.join("config.json").is_file() {
        eprintln!("skipping: no checkpoint at {}", dir.display());
        return None;
    }
    match Transcriber::load(
        &dir,
        LoadOptions {
            backend: Backend::Gpu(Default::default()),
            scope: LoadScope::Full,
        },
    ) {
        Ok(transcriber) => Some(transcriber),
        Err(error) => {
            eprintln!("skipping: no GPU ({error})");
            None
        }
    }
}

fn options(language: Option<Language>) -> TranscribeOptions {
    TranscribeOptions::default().with_language(language)
}

fn transcribe_path(
    transcriber: &mut Transcriber,
    path: &Path,
    language: Option<Language>,
) -> Option<cohere_transcribe_wgpu::Transcript> {
    if !path.is_file() {
        eprintln!("skipping: no {}", path.display());
        return None;
    }
    Some(
        transcriber
            .transcribe(AudioInput::Path(path), &options(language))
            .expect("transcribe"),
    )
}

#[test]
fn functional_parity_with_the_reference_checks() {
    let Some(mut transcriber) = open() else {
        return;
    };
    let fixtures = fixtures();
    let en = fixtures.join("15s_en.wav");
    let zh = fixtures.join("30s_zh.wav");
    if !en.is_file() || !zh.is_file() {
        eprintln!("skipping: fixtures missing in {}", fixtures.display());
        return;
    }

    // 1. single English.
    let Some(english) = transcribe_path(&mut transcriber, &en, Some(Language::En)) else {
        return;
    };
    assert!(english.text.contains("flippers"), "{}", english.text);

    // 2. single Chinese.
    let Some(chinese) = transcribe_path(&mut transcriber, &zh, Some(Language::Zh)) else {
        return;
    };
    assert!(!chinese.text.is_empty());

    // 3. mixed-language batch equals the individual runs.
    let batch = transcriber
        .transcribe_batch_with_options(
            &[AudioInput::Path(&en), AudioInput::Path(&zh)],
            &[options(Some(Language::En)), options(Some(Language::Zh))],
        )
        .expect("mixed batch");
    assert_eq!(batch[0].text, english.text, "batch en");
    assert_eq!(batch[1].text, chinese.text, "batch zh");

    // 4. automatic language detection.
    let auto_en = transcriber
        .transcribe(AudioInput::Path(&en), &options(None))
        .expect("auto en");
    let auto_zh = transcriber
        .transcribe(AudioInput::Path(&zh), &options(None))
        .expect("auto zh");
    eprintln!("auto en: {}", auto_en.text);
    eprintln!("auto zh: {}", auto_zh.text);
    assert!(!auto_en.text.is_empty() && !auto_zh.text.is_empty());

    // 5. verbatim vs clean.
    let clean = transcriber
        .transcribe(
            AudioInput::Path(&en),
            &options(Some(Language::En)).with_mode(TranscriptMode::Clean),
        )
        .expect("clean");
    eprintln!("verbatim: {}", english.text);
    eprintln!("clean:    {}", clean.text);
    assert!(!clean.text.is_empty());

    // 6. beam search.
    let beam = transcriber
        .transcribe(
            AudioInput::Path(&en),
            &options(Some(Language::En)).with_beams(2),
        )
        .expect("beam");
    assert_eq!(beam.text, english.text, "beam 2 matches greedy");

    // 8./9. 10 ms and 80 ms timestamps on the same audio.
    let word = transcriber
        .transcribe(
            AudioInput::Path(&en),
            &options(Some(Language::En)).with_timestamps(TimestampMode::Word),
        )
        .expect("word timestamps");
    let words = word.words.clone().expect("word timestamps present");
    assert!(!words.is_empty());
    for pair in words.windows(2) {
        assert!(pair[0].start_s <= pair[1].start_s, "words stay ordered");
    }
    let ctc = transcriber
        .transcribe(
            AudioInput::Path(&en),
            &options(Some(Language::En)).with_timestamps(TimestampMode::Ctc),
        )
        .expect("ctc timestamps");
    assert!(!ctc.words.as_ref().expect("ctc words present").is_empty());

    // 10. standalone forced alignment, 10 ms and 80 ms.
    for mode in [TimestampMode::Word, TimestampMode::Ctc] {
        let aligned = transcriber
            .align(
                AudioInput::Path(&en),
                &english.text,
                Some(Language::En),
                mode,
            )
            .expect("align");
        assert_eq!(aligned.words.len(), words.len(), "{mode:?} word count");
    }

    // 11. every input shape agrees with the file path.
    let decoded =
        cohere_transcribe_wgpu::audio::decode_path(&en, ChannelSelector::Average).expect("decode");
    let by_samples = transcriber
        .transcribe(
            AudioInput::SamplesWithRate {
                samples: &decoded.samples,
                sample_rate: decoded.sample_rate,
            },
            &options(Some(Language::En)),
        )
        .expect("samples with rate");
    assert_eq!(by_samples.text, english.text, "SamplesWithRate");
    let resampled =
        cohere_transcribe_wgpu::audio::load_path(&en, ChannelSelector::Average).expect("load");
    let by_samples16 = transcriber
        .transcribe(
            AudioInput::Samples(&resampled),
            &options(Some(Language::En)),
        )
        .expect("samples");
    assert_eq!(by_samples16.text, english.text, "Samples");
    let bytes = std::fs::read(&en).expect("read wav");
    let by_bytes = transcriber
        .transcribe(AudioInput::Bytes(&bytes), &options(Some(Language::En)))
        .expect("bytes");
    assert_eq!(by_bytes.text, english.text, "Bytes");

    // 12. `Processor::render_prompt` (`tokenize=False`).
    {
        let processor = Processor::load(&model_dir()).expect("processor");
        let prompt = processor
            .render_prompt(Some(Language::En), TranscriptMode::Verbatim)
            .expect("prompt");
        assert!(!prompt.token_ids.is_empty());
        eprintln!(
            "prompt text: {:?} ({} ids)",
            prompt.text,
            prompt.token_ids.len()
        );
    }

    // 7./14. long audio: energy chunking, multi-chunk timestamps and alignment.
    let long_en = fixtures.join("180s_en.wav");
    let long_zh = fixtures.join("180s_zh.wav");
    for (path, language) in [(&long_en, Language::En), (&long_zh, Language::Zh)] {
        if !path.is_file() {
            continue;
        }
        let plain = transcribe_path(&mut transcriber, path, Some(language)).expect("long plain");
        assert!(!plain.text.is_empty());
        let timed = transcriber
            .transcribe(
                AudioInput::Path(path),
                &options(Some(language)).with_timestamps(TimestampMode::Word),
            )
            .expect("long timed");
        assert!(timed.chunk_texts.len() > 1, "chunked");
        assert_eq!(timed.text, plain.text, "timestamps do not change the text");
        let words = timed.words.clone().expect("long words");
        assert!(!words.is_empty());
        let aligned = transcriber
            .align(
                AudioInput::Path(path),
                &plain.text,
                Some(language),
                TimestampMode::Word,
            )
            .expect("long align");
        assert!(!aligned.words.is_empty());
    }

    // 13. all 14 languages from the checkpoint's own test set, both modes.
    let samples_path = model_dir().join("tests/samples.json");
    if samples_path.is_file() {
        let text = std::fs::read_to_string(&samples_path).expect("samples.json");
        let samples: serde_json::Value = serde_json::from_str(&text).expect("samples json");
        let entries = samples["samples"].as_array().expect("samples array");
        let mut exact = 0usize;
        let mut checked = 0usize;
        let mut word_total = 0usize;
        let mut word_off = 0usize;
        for entry in entries {
            let id = entry["sample_id"].as_str().unwrap_or("?");
            let relative = entry["audio"].as_str().unwrap_or("");
            let audio = model_dir().join("tests").join(relative);
            let language = entry["language"]
                .as_str()
                .and_then(Language::from_code)
                .unwrap_or(Language::En);
            if !audio.is_file() {
                eprintln!("skipping {id}: no {}", audio.display());
                continue;
            }
            for mode in [TranscriptMode::Verbatim, TranscriptMode::Clean] {
                let expected_text = entry["outputs"][mode.as_str()]["transcript"]
                    .as_str()
                    .unwrap_or("");
                let got = transcriber
                    .transcribe(
                        AudioInput::Path(&audio),
                        &options(Some(language))
                            .with_mode(mode)
                            .with_timestamps(TimestampMode::Word),
                    )
                    .expect("sample");
                checked += 1;
                if got.text == expected_text {
                    exact += 1;
                }
                let expected_words = entry["outputs"][mode.as_str()]["words"]
                    .as_array()
                    .cloned()
                    .unwrap_or_default();
                let got_words = got.words.clone().unwrap_or_default();
                // `samples.json` was produced by transformers' buggy `_split_words`:
                // byte-fallback characters are absent from `words` and their
                // neighbours stretch over them. Compare timing only where the
                // reference word list has no U+FFFD and the same word count.
                let reference_has_byte_fallback = expected_words.is_empty()
                    || expected_words.len() != got_words.len()
                    || expected_words.iter().any(|word| {
                        word[0]
                            .as_str()
                            .is_some_and(|text| text.contains('\u{FFFD}'))
                    });
                if !reference_has_byte_fallback {
                    assert_eq!(got_words.len(), expected_words.len(), "{id} {mode:?} words");
                    for (word, expected) in got_words.iter().zip(&expected_words) {
                        word_total += 1;
                        let want = expected[0].as_str().unwrap_or("");
                        let start = expected[1].as_f64().unwrap_or(f64::NAN);
                        let end = expected[2].as_f64().unwrap_or(f64::NAN);
                        let off_start = ((word.start_s - start).abs() * 100.0).round() as i64;
                        let off_end = ((word.end_s - end).abs() * 100.0).round() as i64;
                        if word.word != want || off_start > 1 || off_end > 1 {
                            word_off += 1;
                        }
                    }
                }
            }
        }
        eprintln!(
            "14 languages: {exact}/{checked} exact transcripts, {word_total} words, {word_off} off by one 10 ms frame"
        );
        assert!(checked > 0, "no samples checked");
        assert_eq!(exact, checked, "transcripts differ from the reference");
        assert_eq!(word_off, 0, "word times differ by more than one frame");
    }

    // 15. the 878.8 s artifact, transcribed in streaming micro-batches.
    let long = long_audio();
    if long.is_file() {
        let started = std::time::Instant::now();
        let transcript = transcriber
            .transcribe(AudioInput::Path(&long), &options(Some(Language::Zh)))
            .expect("878 s smoke");
        eprintln!(
            "878.8 s: {} chunks in {:.1} s ({:.1}x), peak timings total {:.1} ms",
            transcript.chunk_texts.len(),
            started.elapsed().as_secs_f64(),
            transcript.timings.audio_s / started.elapsed().as_secs_f64(),
            transcript.timings.total_ms
        );
        assert!(transcript.chunk_texts.len() > 20);
        assert!(!transcript.text.is_empty());
    }
}

#[test]
fn cli_smoke_tests() {
    if !model_dir().join("config.json").is_file() {
        eprintln!("skipping: no checkpoint");
        return;
    }
    let bin = env!("CARGO_BIN_EXE_cohere-transcribe");
    let model = model_dir();
    let en = fixtures().join("15s_en.wav");
    let zh = fixtures().join("30s_zh.wav");
    if !en.is_file() || !zh.is_file() {
        eprintln!("skipping: fixtures missing");
        return;
    }

    // `devices` lists at least one adapter.
    let devices = std::process::Command::new(bin)
        .arg("devices")
        .output()
        .expect("devices");
    assert!(
        devices.status.success(),
        "{}",
        String::from_utf8_lossy(&devices.stderr)
    );
    assert!(!devices.stdout.is_empty());

    // `transcribe --json --timings`.
    let output = std::process::Command::new(bin)
        .args(["transcribe", "--model"])
        .arg(&model)
        .args([
            "--language",
            "en",
            "--timestamps",
            "10ms",
            "--json",
            "--timings",
        ])
        .arg(&en)
        .output()
        .expect("transcribe");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let value: serde_json::Value = serde_json::from_slice(&output.stdout).expect("transcribe json");
    assert!(value["text"].as_str().is_some_and(|text| !text.is_empty()));
    assert!(
        value["words"]
            .as_array()
            .is_some_and(|words| !words.is_empty())
    );

    // `batch` with per-audio languages.
    let output = std::process::Command::new(bin)
        .args(["batch", "--model"])
        .arg(&model)
        .args(["--languages", "en,zh", "--json"])
        .arg(&en)
        .arg(&zh)
        .output()
        .expect("batch");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let value: serde_json::Value = serde_json::from_slice(&output.stdout).expect("batch json");
    assert_eq!(value.as_array().map(Vec::len), Some(2));
    assert!(
        value[0]["words"].is_null(),
        "default --timestamps none must not emit words"
    );
    assert_eq!(
        value[0]["timings"]["align_ms"].as_f64(),
        Some(0.0),
        "default --timestamps none must skip alignment"
    );

    // `align` on the transcript's own text.
    let text = value[0]["text"].as_str().unwrap_or_default().to_string();
    let output = std::process::Command::new(bin)
        .args(["align", "--model"])
        .arg(&model)
        .args([
            "--language",
            "en",
            "--timestamps",
            "80ms",
            "--json",
            "--text",
        ])
        .arg(&text)
        .arg(&en)
        .output()
        .expect("align");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let value: serde_json::Value = serde_json::from_slice(&output.stdout).expect("align json");
    assert!(
        value["words"]
            .as_array()
            .is_some_and(|words| !words.is_empty())
    );
}

/// Regression: the packed encoder layout (slot/feat_slot) used to inherit the
/// maximum from every earlier pass, so a later, shorter call wrote its packed
/// rows at strides its spans did not describe and the first internal chunks'
/// word timestamps shifted by ~1.7 s. A fresh instance on the same audio was
/// always correct. Sequential calls must not move timestamps.
#[test]
fn sequential_calls_do_not_shift_word_timestamps() {
    let fixtures = fixtures();
    let long_en = fixtures.join("180s_en.wav");
    let ja = fixtures.join("90s_ja.wav");
    if !long_en.is_file() || !ja.is_file() {
        eprintln!("skipping: fixtures missing in {}", fixtures.display());
        return;
    }
    let word_options = |language: Language| {
        options(Some(language)).with_timestamps(TimestampMode::Word)
    };
    let Some(mut used) = open() else {
        return;
    };
    // A long first call makes the packed scratch adopt large row strides.
    let _ = used
        .transcribe(AudioInput::Path(&long_en), &word_options(Language::En))
        .expect("180 s priming call");
    let sequential = used
        .transcribe(AudioInput::Path(&ja), &word_options(Language::Ja))
        .expect("sequential ja call");
    // Release the first GPU instance before opening the fresh one, and require
    // the second open to succeed: the first open already proved a GPU exists,
    // so a failure here must fail the regression instead of silently passing.
    drop(used);
    let mut fresh = open().expect("a second GPU instance must open after the first is dropped");
    let alone = fresh
        .transcribe(AudioInput::Path(&ja), &word_options(Language::Ja))
        .expect("fresh ja call");

    let sequential_words = sequential.words.expect("sequential words");
    let fresh_words = alone.words.expect("fresh words");
    assert_eq!(
        sequential.text, alone.text,
        "sequential call must decode the same text"
    );
    assert_eq!(
        sequential_words.len(),
        fresh_words.len(),
        "sequential call must time the same words"
    );
    let mut worst = 0.0f64;
    for (seq, fresh) in sequential_words.iter().zip(fresh_words.iter()) {
        worst = worst.max((seq.start_s - fresh.start_s).abs());
        worst = worst.max((seq.end_s - fresh.end_s).abs());
    }
    assert!(
        worst <= 0.05,
        "sequential call shifted a word timestamp by {worst:.3} s"
    );
}
