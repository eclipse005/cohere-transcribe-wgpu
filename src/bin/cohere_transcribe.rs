//! `cohere-transcribe` — transcribe and align audio with Cohere Transcribe 2.0.
//!
//! This binary only uses the crate's public `api`, so it builds without the
//! `internals` feature (and with URL input when built `--features url`).
//!
//! ```text
//! cohere-transcribe devices
//! cohere-transcribe transcribe --model DIR <AUDIO> [options]
//! cohere-transcribe batch      --model DIR <AUDIO...> [options]
//! cohere-transcribe align      --model DIR <AUDIO> (--text STR | --text-file FILE) [options]
//! ```

use std::path::{Path, PathBuf};

use cohere_transcribe_wgpu::{
    AlignmentResult, AudioInput, Backend, ChannelSelector, CohereAsrError, DeviceSelector,
    Language, LoadOptions, LoadScope, RepetitionGuard, Result, TimestampMode, TranscribeOptions,
    Transcriber, Transcript, TranscriptMode, list_devices,
};

fn main() {
    match run() {
        Ok(()) => {}
        Err(error) => {
            eprintln!("cohere-transcribe: {error}");
            std::process::exit(exit_code(&error));
        }
    }
}

fn exit_code(error: &CohereAsrError) -> i32 {
    match error {
        CohereAsrError::InvalidOptions(_) => 2,
        _ => 1,
    }
}

fn usage() -> &'static str {
    "\
usage:
  cohere-transcribe devices
  cohere-transcribe pack-model --model DIR --output NEW_DIR --quant w8|mixed-w4w8|native-timing
      Create a new checkpoint shared by CPU and GPU (standard build).
      native-timing keeps the encoder through both timing taps at original precision.
      Pack from the original float checkpoint, not a legacy row-I8 export.
  cohere-transcribe transcribe --model DIR <AUDIO> [--language CODE] [--mode verbatim|clean]
      [--beams N] [--timestamps none|10ms|80ms] [--no-repetition-guard]
      [--backend auto|gpu|cpu] [--device SELECTOR] [--channel average|N] [--json] [--timings]
  cohere-transcribe batch --model DIR <AUDIO...> [--languages en,zh,...] [same options]
  cohere-transcribe align --model DIR <AUDIO> (--text STR | --text-file FILE)
      [--language CODE] [--timestamps 10ms|80ms] [same options]

Model format and precision are detected from DIR. Use the same packed directory for CPU and GPU.
AUDIO is a file path, or an http(s) URL when built with `--features url`."
}

fn run() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let Some(command) = args.next() else {
        eprintln!("{}", usage());
        return Err(CohereAsrError::InvalidOptions("no command".into()));
    };
    let rest: Vec<String> = args.collect();
    match command.as_str() {
        "devices" | "list-devices" => devices(&rest),
        "pack-model" | "pack-cpu" => pack_cpu(&rest),
        "transcribe" => transcribe(&rest, false),
        "batch" => transcribe(&rest, true),
        "align" => align(&rest),
        "-h" | "--help" | "help" => {
            println!("{}", usage());
            Ok(())
        }
        other => Err(CohereAsrError::InvalidOptions(format!(
            "unknown command {other:?}\n{}",
            usage()
        ))),
    }
}

#[cfg(feature = "cpu-quant")]
fn parse_quant(value: &str) -> Result<cohere_transcribe_wgpu::CpuQuantization> {
    use cohere_transcribe_wgpu::CpuQuantization;
    match value {
        "w8" => Ok(CpuQuantization::W8),
        "mixed-w4w8" => Ok(CpuQuantization::MixedW4W8),
        "native-timing" => Ok(CpuQuantization::NativeTiming),
        _ => Err(CohereAsrError::InvalidOptions(
            "quantization expects w8, mixed-w4w8 or native-timing".into(),
        )),
    }
}

#[cfg(not(feature = "cpu-quant"))]
fn pack_cpu(_rest: &[String]) -> Result<()> {
    Err(CohereAsrError::InvalidOptions(
        "pack-model requires a build with cpu-quant or gpu-quant".into(),
    ))
}

#[cfg(feature = "cpu-quant")]
fn pack_cpu(rest: &[String]) -> Result<()> {
    let mut model = None;
    let mut output = None;
    let mut profile = None;
    let mut it = rest.iter();
    while let Some(flag) = it.next() {
        let value = it
            .next()
            .ok_or_else(|| CohereAsrError::InvalidOptions(format!("{flag} needs a value")))?;
        match flag.as_str() {
            "--model" => model = Some(PathBuf::from(value)),
            "--output" => output = Some(PathBuf::from(value)),
            "--quant" | "--cpu-quant" => profile = Some(parse_quant(value)?),
            _ => {
                return Err(CohereAsrError::InvalidOptions(format!(
                    "unknown pack-model option {flag}"
                )));
            }
        }
    }
    let missing = || {
        CohereAsrError::InvalidOptions(
            "pack-model needs --model, --output NEW_DIR, and --quant w8|mixed-w4w8|native-timing"
                .into(),
        )
    };
    let summary = cohere_transcribe_wgpu::pack_cpu_checkpoint(
        &model.ok_or_else(missing)?,
        &output.ok_or_else(missing)?,
        profile.ok_or_else(missing)?,
    )?;
    println!(
        "{}",
        serde_json::to_string(&summary).map_err(|e| {
            CohereAsrError::InvalidOptions(format!("serialize packed model statistics: {e}"))
        })?
    );
    Ok(())
}

fn devices(rest: &[String]) -> Result<()> {
    if !rest.is_empty() {
        return Err(CohereAsrError::InvalidOptions(
            "`devices` takes no arguments".into(),
        ));
    }
    for device in list_devices()? {
        println!("{}", device.describe());
    }
    Ok(())
}

struct Common {
    model: PathBuf,
    backend: Backend,
    #[cfg(feature = "cpu-quant")]
    cpu_quant: Option<cohere_transcribe_wgpu::CpuQuantOptions>,
    #[cfg(feature = "gpu-quant")]
    gpu_quant: Option<cohere_transcribe_wgpu::PackedQuantization>,
    json: bool,
    timings: bool,
    options: TranscribeOptions,
}

fn parse_common(rest: &[String], positional: &mut Vec<String>) -> Result<Common> {
    let mut model = None;
    let mut backend = Backend::Auto;
    #[cfg(feature = "cpu-quant")]
    let mut cpu_quant = None;
    #[cfg(feature = "gpu-quant")]
    let mut gpu_quant = None;
    #[cfg(feature = "cpu-quant")]
    let mut cpu_kernel = None;
    let mut json = false;
    let mut timings = false;
    let mut options = TranscribeOptions::default();
    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        let mut value = |name: &str| -> Result<String> {
            iter.next()
                .cloned()
                .ok_or_else(|| CohereAsrError::InvalidOptions(format!("{name} needs a value")))
        };
        match arg.as_str() {
            "--model" | "--model-dir" => model = Some(PathBuf::from(value("--model")?)),
            "--backend" => {
                let spec = value("--backend")?;
                backend = match spec.as_str() {
                    "auto" => Backend::Auto,
                    "cpu" => Backend::Cpu,
                    "gpu" => Backend::Gpu(DeviceSelector::Auto),
                    other => Backend::Gpu(DeviceSelector::parse(other)?),
                };
            }
            "--device" | "--gpu" => {
                backend = Backend::Gpu(DeviceSelector::parse(&value("--device")?)?);
            }
            "--gpu-quant" => {
                #[cfg(feature = "gpu-quant")]
                {
                    gpu_quant = Some(parse_quant(&value("--gpu-quant")?)?);
                }
                #[cfg(not(feature = "gpu-quant"))]
                return Err(CohereAsrError::InvalidOptions(
                    "--gpu-quant requires a build with the gpu-quant feature".into(),
                ));
            }
            "--cpu-kernel" => {
                #[cfg(feature = "cpu-quant")]
                {
                    use cohere_transcribe_wgpu::CpuQuantKernel;
                    cpu_kernel = Some(match value("--cpu-kernel")?.as_str() {
                        "auto" => CpuQuantKernel::default(),
                        "avx512-vnni" => CpuQuantKernel::Avx512Vnni,
                        "avx2" => CpuQuantKernel::Avx2,
                        "portable" => CpuQuantKernel::Portable,
                        other => {
                            return Err(CohereAsrError::InvalidOptions(format!(
                                "unknown packed CPU kernel {other:?}"
                            )));
                        }
                    });
                }
                #[cfg(not(feature = "cpu-quant"))]
                return Err(CohereAsrError::InvalidOptions(
                    "--cpu-kernel requires a build with the cpu-quant feature".into(),
                ));
            }
            "--cpu-quant" => {
                #[cfg(feature = "cpu-quant")]
                {
                    cpu_quant = Some(parse_quant(&value("--cpu-quant")?)?);
                }
                #[cfg(not(feature = "cpu-quant"))]
                return Err(CohereAsrError::InvalidOptions(
                    "--cpu-quant requires a build with the cpu-quant feature".into(),
                ));
            }
            "--json" => json = true,
            "--timings" => timings = true,
            "--language" | "--lang" => options.language = parse_language(&value("--language")?)?,
            // Consumed by `take_languages` for `batch`; parsed here so it is
            // not reported as an unknown option.
            "--languages" => {
                let _ = value("--languages")?;
            }
            // Consumed by `align`.
            "--text" | "--text-file" => {
                let _ = value("--text")?;
            }
            "--mode" => options.mode = parse_mode(&value("--mode")?)?,
            "--beams" | "--num-beams" => {
                options.num_beams = value("--beams")?
                    .parse()
                    .map_err(|_| CohereAsrError::InvalidOptions("bad --beams".into()))?;
                if options.num_beams == 0 {
                    return Err(CohereAsrError::InvalidOptions(
                        "--beams must be at least 1".into(),
                    ));
                }
            }
            "--timestamps" => options.timestamps = TimestampMode::parse(&value("--timestamps")?)?,
            "--max-length" => {
                options.max_length = Some(
                    value("--max-length")?
                        .parse()
                        .map_err(|_| CohereAsrError::InvalidOptions("bad --max-length".into()))?,
                );
            }
            "--length-penalty" => {
                options.length_penalty =
                    Some(value("--length-penalty")?.parse().map_err(|_| {
                        CohereAsrError::InvalidOptions("bad --length-penalty".into())
                    })?);
            }
            "--early-stopping" => options.early_stopping = Some(true),
            "--no-repetition-guard" => options.repetition_guard = RepetitionGuard::OFF,
            "--channel" => options.channel = parse_channel(&value("--channel")?)?,
            flag if flag.starts_with("--") => {
                return Err(CohereAsrError::InvalidOptions(format!(
                    "unknown option {flag}"
                )));
            }
            other => positional.push(other.to_string()),
        }
    }
    let model =
        model.ok_or_else(|| CohereAsrError::InvalidOptions("--model DIR is required".into()))?;
    #[cfg(feature = "cpu-quant")]
    if cpu_kernel.is_some() && cpu_quant.is_none() {
        return Err(CohereAsrError::InvalidOptions(
            "--cpu-kernel requires --cpu-quant".into(),
        ));
    }
    #[cfg(feature = "gpu-quant")]
    if gpu_quant.is_some() && cpu_quant.is_some() {
        return Err(CohereAsrError::InvalidOptions(
            "--cpu-quant and --gpu-quant are mutually exclusive".into(),
        ));
    }
    #[cfg(feature = "cpu-quant")]
    let cpu_quant = cpu_quant.map(|profile| cohere_transcribe_wgpu::CpuQuantOptions {
        profile,
        kernel: cpu_kernel.unwrap_or_default(),
    });
    Ok(Common {
        model,
        backend,
        #[cfg(feature = "cpu-quant")]
        cpu_quant,
        #[cfg(feature = "gpu-quant")]
        gpu_quant,
        json,
        timings,
        options,
    })
}

fn parse_language(value: &str) -> Result<Option<Language>> {
    if value.eq_ignore_ascii_case("auto") || value.eq_ignore_ascii_case("none") || value.is_empty()
    {
        return Ok(None);
    }
    Language::from_code(value).map(Some).ok_or_else(|| {
        CohereAsrError::InvalidOptions(format!(
            "unknown language {value:?}; use one of {} or auto",
            Language::ALL
                .iter()
                .map(|language| language.code())
                .collect::<Vec<_>>()
                .join(",")
        ))
    })
}

fn parse_mode(value: &str) -> Result<TranscriptMode> {
    TranscriptMode::from_code(value)
        .ok_or_else(|| CohereAsrError::InvalidOptions(format!("unknown mode {value:?}")))
}

fn parse_channel(value: &str) -> Result<ChannelSelector> {
    if value.eq_ignore_ascii_case("average") || value == "avg" {
        return Ok(ChannelSelector::Average);
    }
    if let Some(list) = value.strip_prefix('[').and_then(|v| v.strip_suffix(']')) {
        let channels: std::result::Result<Vec<usize>, _> =
            list.split(',').map(|part| part.trim().parse()).collect();
        return Ok(ChannelSelector::Channels(channels.map_err(|_| {
            CohereAsrError::InvalidOptions("bad --channel list".into())
        })?));
    }
    value
        .parse()
        .map(ChannelSelector::Channel)
        .map_err(|_| CohereAsrError::InvalidOptions(format!("unknown channel {value:?}")))
}

fn audio_input(arg: &str) -> Result<AudioInput<'_>> {
    if arg.starts_with("http://") || arg.starts_with("https://") {
        #[cfg(feature = "url")]
        {
            return Ok(AudioInput::Url(arg));
        }
        #[cfg(not(feature = "url"))]
        {
            return Err(CohereAsrError::InvalidOptions(
                "this build has no URL input support; rebuild with `--features url`".into(),
            ));
        }
    }
    Ok(AudioInput::Path(Path::new(arg)))
}

fn open(common: &Common, scope: LoadScope) -> Result<Transcriber> {
    #[cfg(feature = "gpu-quant")]
    if let Some(profile) = common.gpu_quant {
        let Backend::Gpu(ref selector) = common.backend else {
            return Err(CohereAsrError::InvalidOptions(
                "--gpu-quant requires --backend gpu or an explicit adapter".into(),
            ));
        };
        return Transcriber::load_quantized_gpu(&common.model, selector.clone(), scope, profile);
    }
    #[cfg(feature = "cpu-quant")]
    if let Some(quantization) = common.cpu_quant {
        if common.backend != Backend::Cpu {
            return Err(CohereAsrError::InvalidOptions(
                "--cpu-quant requires --backend cpu".into(),
            ));
        }
        if common.timings || quantization.kernel == cohere_transcribe_wgpu::CpuQuantKernel::Portable
        {
            eprintln!(
                "packed CPU: {} kernel={}",
                quantization.profile.label(),
                quantization.kernel.label()
            );
        }
        return Transcriber::load_quantized_cpu(&common.model, scope, quantization);
    }
    Transcriber::load(
        &common.model,
        LoadOptions {
            backend: common.backend.clone(),
            scope,
        },
    )
}

fn print_timings(what: &str, timings: &cohere_transcribe_wgpu::Timings) {
    eprintln!(
        "{what}: audio {:.2} s, preprocess {:.1} ms, encode {:.1} ms, decode {:.1} ms, align {:.1} ms, total {:.1} ms, {:.1}x realtime",
        timings.audio_s,
        timings.preprocess_ms,
        timings.encode_ms,
        timings.decode_ms,
        timings.align_ms,
        timings.total_ms,
        timings.rtfx
    );
}

fn transcript_json(transcript: &Transcript) -> serde_json::Value {
    let words = transcript.words.as_ref().map(|words| {
        words
            .iter()
            .map(|word| {
                serde_json::json!({
                    "word": word.word,
                    "start": word.start_s,
                    "end": word.end_s,
                })
            })
            .collect::<Vec<_>>()
    });
    let mut value = serde_json::json!({
        "text": transcript.text,
        "chunk_texts": transcript.chunk_texts,
        "unaligned_words": transcript.unaligned_words.iter().map(|word| {
            serde_json::json!({"text": word.text, "index": word.index})
        }).collect::<Vec<_>>(),
        "alignment_error": transcript.alignment_error,
        "timings": {
            "audio_s": transcript.timings.audio_s,
            "preprocess_ms": transcript.timings.preprocess_ms,
            "encode_ms": transcript.timings.encode_ms,
            "decode_ms": transcript.timings.decode_ms,
            "align_ms": transcript.timings.align_ms,
            "total_ms": transcript.timings.total_ms,
            "rtfx": transcript.timings.rtfx,
        },
    });
    if let Some(words) = words {
        value["words"] = serde_json::Value::Array(words);
    }
    value
}

fn alignment_json(result: &AlignmentResult) -> serde_json::Value {
    serde_json::json!({
        "text": result.words.iter().map(|word| word.word.as_str()).collect::<Vec<_>>().join(" "),
        "words": result.words.iter().map(|word| serde_json::json!({
            "word": word.word,
            "start": word.start_s,
            "end": word.end_s,
        })).collect::<Vec<_>>(),
        "unaligned_words": result.unaligned_words.iter().map(|word| {
            serde_json::json!({"text": word.text, "index": word.index})
        }).collect::<Vec<_>>(),
        "alignment_error": result.error,
        "timings": {
            "audio_s": result.timings.audio_s,
            "preprocess_ms": result.timings.preprocess_ms,
            "encode_ms": result.timings.encode_ms,
            "decode_ms": result.timings.decode_ms,
            "align_ms": result.timings.align_ms,
            "total_ms": result.timings.total_ms,
            "rtfx": result.timings.rtfx,
        },
    })
}

fn transcribe(rest: &[String], batch: bool) -> Result<()> {
    let mut positional = Vec::new();
    let mut common = parse_common(rest, &mut positional)?;
    let languages: Option<Vec<Option<Language>>> = take_languages(rest)?;
    if positional.is_empty() {
        return Err(CohereAsrError::InvalidOptions("<AUDIO> is required".into()));
    }
    if !batch && positional.len() > 1 {
        return Err(CohereAsrError::InvalidOptions(
            "`transcribe` takes one audio; use `batch` for several".into(),
        ));
    }
    // A one-shot CLI process only ever makes the requests its flags ask
    // for, so don't upload weights those flags cannot use.
    let scope = if common.options.timestamps == TimestampMode::None {
        LoadScope::NoTimestamps
    } else {
        LoadScope::Full
    };
    let mut transcriber = open(&common, scope)?;
    let inputs: Vec<AudioInput<'_>> = positional
        .iter()
        .map(|arg| audio_input(arg))
        .collect::<Result<_>>()?;
    let options: Vec<TranscribeOptions> = match &languages {
        Some(languages) if languages.len() == inputs.len() => languages
            .iter()
            .map(|language| {
                let mut option = common.options.clone();
                option.language = *language;
                option
            })
            .collect(),
        Some(_) => {
            return Err(CohereAsrError::InvalidOptions(format!(
                "--languages has {} entries for {} audios",
                languages.as_ref().map_or(0, Vec::len),
                inputs.len()
            )));
        }
        None => vec![common.options.clone(); inputs.len()],
    };
    if languages.is_some() {
        common.options.language = options[0].language;
    }
    let transcripts = transcriber.transcribe_batch_with_options(&inputs, &options)?;
    if common.json {
        let value = if batch {
            serde_json::Value::Array(transcripts.iter().map(transcript_json).collect())
        } else {
            transcript_json(&transcripts[0])
        };
        println!("{}", serde_json::to_string_pretty(&value).unwrap());
    } else {
        for (audio, transcript) in positional.iter().zip(&transcripts) {
            if batch {
                println!("== {audio}");
            }
            println!("{}", transcript.text);
            if let Some(words) = &transcript.words {
                for word in words {
                    println!("{:.2}\t{:.2}\t{}", word.start_s, word.end_s, word.word);
                }
            }
        }
        if common.timings {
            for transcript in &transcripts {
                print_timings("timings", &transcript.timings);
            }
        }
    }
    Ok(())
}

fn take_languages(rest: &[String]) -> Result<Option<Vec<Option<Language>>>> {
    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        if arg == "--languages" {
            let value = iter.next().ok_or_else(|| {
                CohereAsrError::InvalidOptions("--languages needs a value".into())
            })?;
            return Ok(Some(
                value
                    .split(',')
                    .map(parse_language)
                    .collect::<Result<Vec<_>>>()?,
            ));
        }
    }
    Ok(None)
}

fn align(rest: &[String]) -> Result<()> {
    let mut positional = Vec::new();
    let common = parse_common(rest, &mut positional)?;
    let mut text = None;
    let mut text_file = None;
    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--text" => {
                text = Some(iter.next().cloned().ok_or_else(|| {
                    CohereAsrError::InvalidOptions("--text needs a value".into())
                })?);
            }
            "--text-file" => {
                text_file = Some(PathBuf::from(iter.next().cloned().ok_or_else(|| {
                    CohereAsrError::InvalidOptions("--text-file needs a value".into())
                })?));
            }
            _ => {}
        }
    }
    let text = match (text, text_file) {
        (Some(text), _) => text,
        (None, Some(path)) => std::fs::read_to_string(&path).map_err(|error| {
            CohereAsrError::InvalidOptions(format!("read {}: {error}", path.display()))
        })?,
        (None, None) => {
            return Err(CohereAsrError::InvalidOptions(
                "align needs --text STR or --text-file FILE".into(),
            ));
        }
    };
    if positional.len() != 1 {
        return Err(CohereAsrError::InvalidOptions(
            "align takes exactly one audio".into(),
        ));
    }
    let mut transcriber = open(&common, LoadScope::AlignOnly)?;
    let timestamps = if common.options.timestamps == TimestampMode::None {
        TimestampMode::Word
    } else {
        common.options.timestamps
    };
    let result = transcriber.align(
        audio_input(&positional[0])?,
        text.trim(),
        common.options.language,
        timestamps,
    )?;
    if common.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&alignment_json(&result)).unwrap()
        );
    } else {
        for word in &result.words {
            println!("{:.2}\t{:.2}\t{}", word.start_s, word.end_s, word.word);
        }
        if let Some(error) = &result.error {
            eprintln!("alignment error: {error}");
        }
        if common.timings {
            print_timings("timings", &result.timings);
        }
    }
    Ok(())
}
