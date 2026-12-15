//! The two tokenizers, prompt rendering, chunk reassembly and CTC labels.
//!
//! `tokenizer.json` is the decoder vocabulary (16 384 ids); its `▁` is the
//! decoder start token (`13764`). `alignment_tokenizer/tokenizer.json` is the
//! word timestamp (CTC) vocabulary; its `▁` sits after the classes and is the
//! blank. Both `▁` ids are read from the files — only the *symbol* is fixed.

use std::collections::HashMap;
use std::path::Path;

use anyhow::anyhow;
use tokenizers::pre_tokenizers::metaspace::{Metaspace, PrependScheme};
use tokenizers::{
    Decoder as _, Normalizer as _, OffsetReferential, OffsetType, PreTokenizedString,
    PreTokenizer as _, Tokenizer,
};

use crate::config::ProcessorConfig;
use crate::error::{CohereAsrError, Result, ensure_stage};

/// SentencePiece's word-start marker: the decoder start token and the CTC blank.
pub const WORD_START_TOKEN: &str = "▁";

/// The prompt token for `language = None` (the model detects the language).
pub const UNKNOWN_LANGUAGE_TOKEN: &str = "<|unklang|>";

/// The 14 languages the checkpoint was trained to transcribe.
pub const LANGUAGES: [&str; 14] = [
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
];

/// The two transcript styles the prompt accepts.
pub const TRANSCRIPT_MODES: [&str; 2] = ["verbatim", "clean"];

/// A language code the model accepts in the prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Language {
    Ar,
    De,
    El,
    En,
    Es,
    Fr,
    It,
    Ja,
    Ko,
    Nl,
    Pl,
    Pt,
    Vi,
    Zh,
}

impl Language {
    pub const ALL: [Language; 14] = [
        Language::Ar,
        Language::De,
        Language::El,
        Language::En,
        Language::Es,
        Language::Fr,
        Language::It,
        Language::Ja,
        Language::Ko,
        Language::Nl,
        Language::Pl,
        Language::Pt,
        Language::Vi,
        Language::Zh,
    ];

    pub fn code(self) -> &'static str {
        match self {
            Language::Ar => "ar",
            Language::De => "de",
            Language::El => "el",
            Language::En => "en",
            Language::Es => "es",
            Language::Fr => "fr",
            Language::It => "it",
            Language::Ja => "ja",
            Language::Ko => "ko",
            Language::Nl => "nl",
            Language::Pl => "pl",
            Language::Pt => "pt",
            Language::Vi => "vi",
            Language::Zh => "zh",
        }
    }

    /// The prompt token, e.g. `<|en|>`.
    pub fn token(self) -> String {
        format!("<|{}|>", self.code())
    }

    pub fn from_code(code: &str) -> Option<Self> {
        Language::ALL.into_iter().find(|l| l.code() == code)
    }

    /// Chinese and Japanese write without spaces between words; their chunk
    /// texts are joined with `""`, every other language with `" "`.
    pub fn is_no_space(self) -> bool {
        matches!(self, Language::Ja | Language::Zh)
    }
}

impl std::fmt::Display for Language {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.code())
    }
}

/// The transcript style token: `<|verbatim|>` or `<|clean|>`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TranscriptMode {
    #[default]
    Verbatim,
    Clean,
}

impl TranscriptMode {
    pub fn as_str(self) -> &'static str {
        match self {
            TranscriptMode::Verbatim => "verbatim",
            TranscriptMode::Clean => "clean",
        }
    }

    pub fn from_code(code: &str) -> Option<Self> {
        match code {
            "verbatim" => Some(TranscriptMode::Verbatim),
            "clean" => Some(TranscriptMode::Clean),
            _ => None,
        }
    }
}

/// A rendered decoder prompt: the string `tokenize=False` returns and the ids
/// `decoder_input_ids` starts with (decoder start token included, once).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Prompt {
    pub text: String,
    pub token_ids: Vec<u32>,
}

impl Prompt {
    /// Repeat this prompt for every chunk of a long audio, as the reference's
    /// `__call__` does (`input_ids[[sample for sample, _ in audio_chunk_index]]`).
    pub fn repeat_for_chunks(
        &self,
        audio_chunk_index: &[(usize, Option<usize>)],
    ) -> Result<Vec<Vec<u32>>> {
        ensure_stage!(
            CohereAsrError::tokenizer,
            !audio_chunk_index.is_empty(),
            "audio_chunk_index must describe at least one row"
        );
        let samples: std::collections::HashSet<usize> =
            audio_chunk_index.iter().map(|(s, _)| *s).collect();
        ensure_stage!(
            CohereAsrError::tokenizer,
            samples.len() == 1,
            "one prompt covers one audio, got rows for {} audios",
            samples.len()
        );
        Ok(vec![self.token_ids.clone(); audio_chunk_index.len()])
    }
}

/// The decoder and alignment tokenizers of one checkpoint.
pub struct Tokenizers {
    pub main: Tokenizer,
    pub alignment: Tokenizer,
    /// The id the decoder input starts with (`13764`, the main `▁`).
    pub decoder_start_token_id: u32,
}

impl Tokenizers {
    /// Load `tokenizer.json` and `alignment_tokenizer/tokenizer.json` from a
    /// checkpoint directory and validate every prompt token.
    pub fn load(model_dir: &Path) -> Result<Self> {
        let main = load_tokenizer(&model_dir.join("tokenizer.json"))?;
        let alignment = load_tokenizer(&model_dir.join("alignment_tokenizer/tokenizer.json"))?;
        let id = main.token_to_id(WORD_START_TOKEN).ok_or_else(|| {
            CohereAsrError::tokenizer(anyhow!(
                "{} has no {WORD_START_TOKEN:?} token",
                model_dir.join("tokenizer.json").display()
            ))
        })?;
        let this = Self {
            main,
            alignment,
            decoder_start_token_id: id,
        };
        this.validate()?;
        Ok(this)
    }

    /// As [`Self::load`], but with a caller-chosen decoder start token (a
    /// checkpoint whose prompt does not open with `▁`).
    pub fn load_with_decoder_start(model_dir: &Path, decoder_start_token_id: u32) -> Result<Self> {
        let main = load_tokenizer(&model_dir.join("tokenizer.json"))?;
        let alignment = load_tokenizer(&model_dir.join("alignment_tokenizer/tokenizer.json"))?;
        let this = Self {
            main,
            alignment,
            decoder_start_token_id,
        };
        this.validate()?;
        Ok(this)
    }

    pub fn from_tokenizers(
        main: Tokenizer,
        alignment: Tokenizer,
        decoder_start_token_id: u32,
    ) -> Result<Self> {
        let this = Self {
            main,
            alignment,
            decoder_start_token_id,
        };
        this.validate()?;
        Ok(this)
    }

    /// Check every token a prompt or a CTC label can contain.
    pub fn validate(&self) -> Result<()> {
        let mut missing = Vec::new();
        if self.main.token_to_id(WORD_START_TOKEN).is_none() {
            missing.push(WORD_START_TOKEN.to_string());
        }
        if self.main.token_to_id(UNKNOWN_LANGUAGE_TOKEN).is_none() {
            missing.push(UNKNOWN_LANGUAGE_TOKEN.to_string());
        }
        for language in Language::ALL {
            let token = language.token();
            if self.main.token_to_id(&token).is_none() {
                missing.push(token);
            }
        }
        for mode in TRANSCRIPT_MODES {
            let token = format!("<|{mode}|>");
            if self.main.token_to_id(&token).is_none() {
                missing.push(token);
            }
        }
        ensure_stage!(
            CohereAsrError::tokenizer,
            missing.is_empty(),
            "decoder tokenizer is missing prompt tokens: {missing:?}"
        );
        ensure_stage!(
            CohereAsrError::tokenizer,
            self.alignment.token_to_id(WORD_START_TOKEN).is_some(),
            "alignment tokenizer has no {WORD_START_TOKEN:?} (blank) token"
        );
        Ok(())
    }

    /// The CTC blank: the alignment tokenizer's `▁`, placed after its classes.
    pub fn alignment_blank_id(&self) -> Result<u32> {
        self.alignment.token_to_id(WORD_START_TOKEN).ok_or_else(|| {
            CohereAsrError::tokenizer(anyhow!(
                "alignment tokenizer has no {WORD_START_TOKEN:?} (blank) token"
            ))
        })
    }

    /// Render the decoder prompt from `processor.prompt_template`.
    ///
    /// The template's `▁` entry is the decoder start token: it is not part of
    /// the prompt text but is prepended to `token_ids`, exactly like
    /// `CohereAsrV2Processor.__call__` prepends `decoder_start_token_id` to
    /// the tokenized prompt.
    pub fn render_prompt(
        &self,
        processor: &ProcessorConfig,
        mode: TranscriptMode,
        language: Option<Language>,
    ) -> Result<Prompt> {
        let language_value = match language {
            Some(language) => language.code().to_string(),
            None => processor
                .prompt_slots
                .language
                .auto
                .clone()
                .ok_or_else(|| {
                    CohereAsrError::config(anyhow!(
                        "prompt_slots.language.auto is unset, so language=None cannot be rendered"
                    ))
                })?,
        };
        if let Some(language) = language {
            ensure_stage!(
                CohereAsrError::tokenizer,
                processor
                    .prompt_slots
                    .language
                    .values
                    .iter()
                    .any(|value| value == language.code()),
                "language {language} is not in prompt_slots.language.values"
            );
        }
        ensure_stage!(
            CohereAsrError::tokenizer,
            processor
                .prompt_slots
                .transcript_mode
                .values
                .iter()
                .any(|value| value == mode.as_str()),
            "transcript mode {} is not in prompt_slots.transcript_mode.values",
            mode.as_str()
        );

        let mut text = String::new();
        for part in &processor.prompt_template {
            if part == WORD_START_TOKEN {
                continue;
            }
            if part.contains("{transcript_mode}") || part.contains("{language}") {
                text.push_str(
                    &part
                        .replace("{transcript_mode}", mode.as_str())
                        .replace("{language}", &language_value),
                );
            } else {
                text.push_str(part);
            }
        }
        let mut token_ids = Vec::with_capacity(8);
        token_ids.push(self.decoder_start_token_id);
        token_ids.extend(self.encode_main(&text)?.get_ids().iter().copied());
        Ok(Prompt { text, token_ids })
    }

    /// `tokenizer.decode(..., skip_special_tokens)`, stripped like the
    /// reference's `decode`.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        let text = self
            .main
            .decode(ids, skip_special_tokens)
            .map_err(tokenizer_error)?;
        Ok(text.trim().to_string())
    }

    pub fn decode_batch(
        &self,
        rows: &[Vec<u32>],
        skip_special_tokens: bool,
    ) -> Result<Vec<String>> {
        rows.iter()
            .map(|row| self.decode(row, skip_special_tokens))
            .collect()
    }

    /// `CohereAsrV2Processor.decode(..., audio_chunk_index=...)`: decode every
    /// row, reassemble each audio's chunks in the language of its prompt, and
    /// join Chinese/Japanese chunks without a space.
    pub fn decode_with_chunks(
        &self,
        rows: &[Vec<u32>],
        skip_special_tokens: bool,
        audio_chunk_index: &[(usize, Option<usize>)],
    ) -> Result<Vec<String>> {
        let texts = self.decode_batch(rows, skip_special_tokens)?;
        self.reassemble_decoded_chunks(&texts, rows, audio_chunk_index)
    }

    /// Reassemble already-decoded per-chunk texts into per-audio transcripts
    /// using the language prompt tokens in `rows`.
    pub fn reassemble_decoded_chunks(
        &self,
        texts: &[String],
        rows: &[Vec<u32>],
        audio_chunk_index: &[(usize, Option<usize>)],
    ) -> Result<Vec<String>> {
        if audio_chunk_index.is_empty() {
            return Ok(Vec::new());
        }
        let languages = self.prompt_languages(rows)?;
        let mut language_by_sample: HashMap<usize, Option<Language>> = HashMap::new();
        for ((sample, _), language) in audio_chunk_index.iter().zip(languages) {
            language_by_sample.insert(*sample, language);
        }
        let spaced = reassemble_chunk_texts(texts, audio_chunk_index, " ");
        let unspaced = reassemble_chunk_texts(texts, audio_chunk_index, "");
        let mut joined = Vec::with_capacity(spaced.len());
        for sample in 0..spaced.len() {
            let language = *language_by_sample.get(&sample).ok_or_else(|| {
                CohereAsrError::tokenizer(anyhow!(
                    "audio_chunk_index has no row for audio {sample}"
                ))
            })?;
            let no_space = language.is_some_and(Language::is_no_space)
                || (language.is_none() && is_chinese_or_japanese_script(&unspaced[sample]));
            joined.push(if no_space {
                unspaced[sample].clone()
            } else {
                spaced[sample].clone()
            });
        }
        Ok(joined)
    }

    /// The language token of each sequence's decoder prompt: `None` for
    /// `<|unklang|>`.
    pub fn prompt_languages(&self, rows: &[Vec<u32>]) -> Result<Vec<Option<Language>>> {
        let mut tokens: HashMap<u32, Option<Language>> = HashMap::new();
        for language in Language::ALL {
            if let Some(id) = self.main.token_to_id(&language.token()) {
                tokens.insert(id, Some(language));
            }
        }
        if let Some(id) = self.main.token_to_id(UNKNOWN_LANGUAGE_TOKEN) {
            tokens.insert(id, None);
        }
        rows.iter()
            .enumerate()
            .map(|(row, ids)| {
                let found = ids.iter().find_map(|id| tokens.get(id).copied());
                found.ok_or_else(|| {
                    CohereAsrError::tokenizer(anyhow!(
                        "sequence {row} has no language token: pass the sequences as generate returns \
                         them, prompt included"
                    ))
                })
            })
            .collect()
    }

    /// The words of `text` that get CTC labels.
    ///
    /// For languages with spaces, the tokenizer's normalizer runs first and the
    /// normalized text is split at `▁` with a `Metaspace` pre-tokenizer; for
    /// Chinese/Japanese the tokenizer's own pieces are the words. Consecutive
    /// byte-fallback pieces are joined before decoding: one `<0xNN>` piece on
    /// its own is `U+FFFD`, which the alignment tokenizer cannot label, so a
    /// character outside the main vocabulary would silently get no timestamp.
    pub fn split_words(&self, text: &str, no_space: bool) -> Result<Vec<String>> {
        if no_space {
            let encoding = self.encode_main(text)?;
            let mut words: Vec<(String, bool)> = Vec::with_capacity(encoding.len());
            let mut pending: Vec<String> = Vec::new();
            let mut spaced = false;
            for piece in encoding.get_tokens() {
                if pending.is_empty() {
                    // The `▁` piece prefix is a real word boundary; the decoder
                    // strips it from the string, so record it separately.
                    spaced = piece.starts_with(WORD_START_TOKEN);
                }
                pending.push(piece.clone());
                let word = self.pieces_to_string(&pending);
                if word.contains('\u{FFFD}') || (word.is_empty() && pending.len() < 4) {
                    continue;
                }
                words.push((word, spaced));
                pending.clear();
            }
            if !pending.is_empty() {
                let word = self.pieces_to_string(&pending);
                if !word.contains('\u{FFFD}') {
                    words.push((word, spaced));
                }
            }
            Ok(Self::merge_no_space_words(words))
        } else {
            let normalized = self.normalize_main(text)?;
            let mut pretokenized = PreTokenizedString::from(normalized);
            let metaspace = Metaspace::new(
                WORD_START_TOKEN.chars().next().expect("word start token"),
                PrependScheme::Never,
                true,
            );
            metaspace
                .pre_tokenize(&mut pretokenized)
                .map_err(tokenizer_error)?;
            Ok(pretokenized
                .get_splits(OffsetReferential::Normalized, OffsetType::None)
                .into_iter()
                .map(|(word, _, _)| self.piece_to_string(word))
                .collect())
        }
    }

    /// Merge BPE pieces into timed words for no-space scripts.
    ///
    /// A piece boundary is not a word boundary: digit runs (`2026` arrives as
    /// `20`/`2`/`6`) and Latin letter runs stay whole, and a punctuation-only
    /// piece — which has no CTC labels and would be left out of the timestamps
    /// entirely — rides on its neighbour instead, mirroring how spaced scripts
    /// keep `existence.` as one word (its punctuation contributes no labels,
    /// but the word stays timeable through its letters). CJK characters stay
    /// one word each; only the merges above cross piece boundaries. A `▁`
    /// prefix is a real word boundary and never merges across it.
    fn merge_no_space_words(words: Vec<(String, bool)>) -> Vec<String> {
        fn is_punct_only(word: &str) -> bool {
            !word.is_empty() && word.chars().all(|c| !c.is_alphanumeric())
        }
        fn is_digit_run(word: &str) -> bool {
            // A trailing % stays with its number (`5.` + `5%` is still `5.5%`).
            !word.is_empty()
                && word.chars().any(|c| c.is_ascii_digit())
                && word
                    .chars()
                    .all(|c| c.is_ascii_digit() || c == '.' || c == '%' || c == '\u{FF05}')
        }
        fn is_latin_run(word: &str) -> bool {
            word.chars().any(|c| c.is_ascii_alphabetic())
                && word.chars().all(|c| c.is_ascii_alphabetic() || c == '\'')
        }
        let mut merged: Vec<String> = Vec::with_capacity(words.len());
        let mut last_core = String::new();
        let mut prefix = String::new();
        for (word, spaced) in words {
            if is_punct_only(&word) {
                if let Some(prev) = merged.last_mut() {
                    prev.push_str(&word);
                    last_core.push_str(&word);
                } else {
                    prefix.push_str(&word);
                }
                continue;
            }
            let joins_prev = !spaced
                && !last_core.is_empty()
                && ((is_digit_run(&last_core) && is_digit_run(&word))
                    || (is_latin_run(&last_core) && is_latin_run(&word)));
            if joins_prev {
                merged.last_mut().expect("checked above").push_str(&word);
                last_core.push_str(&word);
            } else {
                let mut combined = std::mem::take(&mut prefix);
                combined.push_str(&word);
                merged.push(combined);
                last_core = word;
            }
        }
        if merged.is_empty() && !prefix.is_empty() {
            merged.push(prefix);
        }
        merged
    }

    /// Each word of `text` with its CTC labels (none for punctuation-only
    /// words), after `NFKC` + Unicode casefold.
    pub fn map_to_ctc_labels(&self, text: &str, no_space: bool) -> Result<Vec<(String, Vec<u32>)>> {
        let blank = self.alignment_blank_id()?;
        let words = self.split_words(text, no_space)?;
        let mut labeled = Vec::with_capacity(words.len());
        for word in words {
            let folded = casefold_nfkc(&word);
            let encoding = self
                .alignment
                .encode(folded.as_str(), false)
                .map_err(tokenizer_error)?;
            let labels: Vec<u32> = encoding
                .get_ids()
                .iter()
                .copied()
                .filter(|id| *id != blank)
                .collect();
            labeled.push((word, labels));
        }
        Ok(labeled)
    }

    fn encode_main(&self, text: &str) -> Result<tokenizers::Encoding> {
        self.main.encode(text, false).map_err(tokenizer_error)
    }

    fn normalize_main(&self, text: &str) -> Result<String> {
        match self.main.get_normalizer() {
            Some(normalizer) => {
                let mut normalized = tokenizers::NormalizedString::from(text);
                normalizer
                    .normalize(&mut normalized)
                    .map_err(tokenizer_error)?;
                Ok(normalized.get().to_string())
            }
            None => Ok(text.to_string()),
        }
    }

    fn piece_to_string(&self, piece: &str) -> String {
        self.pieces_to_string(&[piece.to_string()])
    }

    fn pieces_to_string(&self, pieces: &[String]) -> String {
        let decoded = self
            .main
            .get_decoder()
            .and_then(|decoder| decoder.decode(pieces.to_vec()).ok());
        decoded.unwrap_or_else(|| {
            let mut text = pieces.join("").replace(WORD_START_TOKEN, " ");
            if text.starts_with(' ') {
                text.remove(0);
            }
            text
        })
    }
}

fn tokenizer_error(error: tokenizers::Error) -> CohereAsrError {
    CohereAsrError::tokenizer(anyhow!("{error}"))
}

fn load_tokenizer(path: &Path) -> Result<Tokenizer> {
    Tokenizer::from_file(path)
        .map_err(|error| CohereAsrError::tokenizer(anyhow!("load {}: {error}", path.display())))
}

/// `CohereAsrV2Processor._reassemble_chunk_texts`: join each audio's chunks in
/// chunk order, with `separator`, dropping empty chunks.
///
/// The first kept chunk keeps its leading whitespace (only trailing whitespace
/// is removed); every following chunk is fully trimmed, matching the reference.
pub fn reassemble_chunk_texts(
    texts: &[String],
    audio_chunk_index: &[(usize, Option<usize>)],
    separator: &str,
) -> Vec<String> {
    if audio_chunk_index.is_empty() {
        return Vec::new();
    }
    let max_sample = audio_chunk_index
        .iter()
        .map(|(sample, _)| *sample)
        .max()
        .unwrap_or(0);
    let mut outputs = vec![String::new(); max_sample + 1];
    let mut chunked: HashMap<usize, Vec<(usize, String)>> = HashMap::new();
    for (text, (sample, chunk)) in texts.iter().zip(audio_chunk_index) {
        match chunk {
            None => outputs[*sample] = text.clone(),
            Some(chunk) => chunked
                .entry(*sample)
                .or_default()
                .push((*chunk, text.clone())),
        }
    }
    for (sample, mut items) in chunked {
        items.sort_by_key(|(chunk, _)| *chunk);
        let non_empty: Vec<&String> = items
            .iter()
            .map(|(_, text)| text)
            .filter(|text| !text.trim().is_empty())
            .collect();
        if let Some((first, rest)) = non_empty.split_first() {
            let mut parts = Vec::with_capacity(non_empty.len());
            parts.push(first.trim_end().to_string());
            parts.extend(rest.iter().map(|text| text.trim().to_string()));
            outputs[sample] = parts.join(separator);
        }
    }
    outputs
}

/// Whether `ch` is a Chinese character or a Japanese kana, the ranges the
/// reference's `_is_chinese_or_japanese_char` covers.
pub fn is_chinese_or_japanese_char(ch: char) -> bool {
    let codepoint = ch as u32;
    (0x4E00..=0x9FFF).contains(&codepoint)
        || (0x3400..=0x4DBF).contains(&codepoint)
        || (0x20000..=0x2A6DF).contains(&codepoint)
        || (0x2A700..=0x2B73F).contains(&codepoint)
        || (0x2B740..=0x2B81F).contains(&codepoint)
        || (0x2B820..=0x2CEAF).contains(&codepoint)
        || (0xF900..=0xFAFF).contains(&codepoint)
        || (0x2F800..=0x2FA1F).contains(&codepoint)
        || (0x3040..=0x30FF).contains(&codepoint)
        || (0x31F0..=0x31FF).contains(&codepoint)
        || (0xFF66..=0xFF9F).contains(&codepoint)
}

/// Whether most letters of `text` are Chinese characters or kana — the guess
/// `decode` uses to join chunks of an audio transcribed with `language=None`.
///
/// The reference counts `unicodedata.category(c).startswith("L")`; Rust's
/// `char::is_alphabetic` is the closest stable equivalent (it also includes the
/// few `Other_Alphabetic` marks, none of which are CJK).
pub fn is_chinese_or_japanese_script(text: &str) -> bool {
    let mut letters = 0usize;
    let mut chinese_or_japanese = 0usize;
    for ch in text.chars() {
        if ch.is_alphabetic() {
            letters += 1;
            if is_chinese_or_japanese_char(ch) {
                chinese_or_japanese += 1;
            }
        }
    }
    chinese_or_japanese * 2 > letters
}

/// `unicodedata.normalize("NFKC", text).casefold()`.
pub fn casefold_nfkc(text: &str) -> String {
    use unicode_normalization::UnicodeNormalization;

    let mut folded = String::with_capacity(text.len());
    for ch in text.nfkc() {
        if let Ok(index) =
            CASEFOLD_EXPANSIONS.binary_search_by_key(&(ch as u32), |&(codepoint, _)| codepoint)
        {
            folded.push_str(CASEFOLD_EXPANSIONS[index].1);
        } else {
            folded.extend(ch.to_lowercase());
        }
    }
    folded
}

/// Casefold mappings that differ from `char::to_lowercase`, from Unicode's
/// `CaseFolding.txt` C+F statuses (generated from Python's `str.casefold`).
/// Sorted by code point for binary search.
const CASEFOLD_EXPANSIONS: &[(u32, &str)] = &[
    (0xB5, "\u{3bc}"),
    (0xDF, "ss"),
    (0x149, "\u{2bc}n"),
    (0x17F, "s"),
    (0x1F0, "j\u{30c}"),
    (0x345, "\u{3b9}"),
    (0x390, "\u{3b9}\u{308}\u{301}"),
    (0x3B0, "\u{3c5}\u{308}\u{301}"),
    (0x3C2, "\u{3c3}"),
    (0x3D0, "\u{3b2}"),
    (0x3D1, "\u{3b8}"),
    (0x3D5, "\u{3c6}"),
    (0x3D6, "\u{3c0}"),
    (0x3F0, "\u{3ba}"),
    (0x3F1, "\u{3c1}"),
    (0x3F5, "\u{3b5}"),
    (0x587, "\u{565}\u{582}"),
    (0x13A0, "\u{13a0}"),
    (0x13A1, "\u{13a1}"),
    (0x13A2, "\u{13a2}"),
    (0x13A3, "\u{13a3}"),
    (0x13A4, "\u{13a4}"),
    (0x13A5, "\u{13a5}"),
    (0x13A6, "\u{13a6}"),
    (0x13A7, "\u{13a7}"),
    (0x13A8, "\u{13a8}"),
    (0x13A9, "\u{13a9}"),
    (0x13AA, "\u{13aa}"),
    (0x13AB, "\u{13ab}"),
    (0x13AC, "\u{13ac}"),
    (0x13AD, "\u{13ad}"),
    (0x13AE, "\u{13ae}"),
    (0x13AF, "\u{13af}"),
    (0x13B0, "\u{13b0}"),
    (0x13B1, "\u{13b1}"),
    (0x13B2, "\u{13b2}"),
    (0x13B3, "\u{13b3}"),
    (0x13B4, "\u{13b4}"),
    (0x13B5, "\u{13b5}"),
    (0x13B6, "\u{13b6}"),
    (0x13B7, "\u{13b7}"),
    (0x13B8, "\u{13b8}"),
    (0x13B9, "\u{13b9}"),
    (0x13BA, "\u{13ba}"),
    (0x13BB, "\u{13bb}"),
    (0x13BC, "\u{13bc}"),
    (0x13BD, "\u{13bd}"),
    (0x13BE, "\u{13be}"),
    (0x13BF, "\u{13bf}"),
    (0x13C0, "\u{13c0}"),
    (0x13C1, "\u{13c1}"),
    (0x13C2, "\u{13c2}"),
    (0x13C3, "\u{13c3}"),
    (0x13C4, "\u{13c4}"),
    (0x13C5, "\u{13c5}"),
    (0x13C6, "\u{13c6}"),
    (0x13C7, "\u{13c7}"),
    (0x13C8, "\u{13c8}"),
    (0x13C9, "\u{13c9}"),
    (0x13CA, "\u{13ca}"),
    (0x13CB, "\u{13cb}"),
    (0x13CC, "\u{13cc}"),
    (0x13CD, "\u{13cd}"),
    (0x13CE, "\u{13ce}"),
    (0x13CF, "\u{13cf}"),
    (0x13D0, "\u{13d0}"),
    (0x13D1, "\u{13d1}"),
    (0x13D2, "\u{13d2}"),
    (0x13D3, "\u{13d3}"),
    (0x13D4, "\u{13d4}"),
    (0x13D5, "\u{13d5}"),
    (0x13D6, "\u{13d6}"),
    (0x13D7, "\u{13d7}"),
    (0x13D8, "\u{13d8}"),
    (0x13D9, "\u{13d9}"),
    (0x13DA, "\u{13da}"),
    (0x13DB, "\u{13db}"),
    (0x13DC, "\u{13dc}"),
    (0x13DD, "\u{13dd}"),
    (0x13DE, "\u{13de}"),
    (0x13DF, "\u{13df}"),
    (0x13E0, "\u{13e0}"),
    (0x13E1, "\u{13e1}"),
    (0x13E2, "\u{13e2}"),
    (0x13E3, "\u{13e3}"),
    (0x13E4, "\u{13e4}"),
    (0x13E5, "\u{13e5}"),
    (0x13E6, "\u{13e6}"),
    (0x13E7, "\u{13e7}"),
    (0x13E8, "\u{13e8}"),
    (0x13E9, "\u{13e9}"),
    (0x13EA, "\u{13ea}"),
    (0x13EB, "\u{13eb}"),
    (0x13EC, "\u{13ec}"),
    (0x13ED, "\u{13ed}"),
    (0x13EE, "\u{13ee}"),
    (0x13EF, "\u{13ef}"),
    (0x13F0, "\u{13f0}"),
    (0x13F1, "\u{13f1}"),
    (0x13F2, "\u{13f2}"),
    (0x13F3, "\u{13f3}"),
    (0x13F4, "\u{13f4}"),
    (0x13F5, "\u{13f5}"),
    (0x13F8, "\u{13f0}"),
    (0x13F9, "\u{13f1}"),
    (0x13FA, "\u{13f2}"),
    (0x13FB, "\u{13f3}"),
    (0x13FC, "\u{13f4}"),
    (0x13FD, "\u{13f5}"),
    (0x1C80, "\u{432}"),
    (0x1C81, "\u{434}"),
    (0x1C82, "\u{43e}"),
    (0x1C83, "\u{441}"),
    (0x1C84, "\u{442}"),
    (0x1C85, "\u{442}"),
    (0x1C86, "\u{44a}"),
    (0x1C87, "\u{463}"),
    (0x1C88, "\u{a64b}"),
    (0x1E96, "h\u{331}"),
    (0x1E97, "t\u{308}"),
    (0x1E98, "w\u{30a}"),
    (0x1E99, "y\u{30a}"),
    (0x1E9A, "a\u{2be}"),
    (0x1E9B, "\u{1e61}"),
    (0x1E9E, "ss"),
    (0x1F50, "\u{3c5}\u{313}"),
    (0x1F52, "\u{3c5}\u{313}\u{300}"),
    (0x1F54, "\u{3c5}\u{313}\u{301}"),
    (0x1F56, "\u{3c5}\u{313}\u{342}"),
    (0x1F80, "\u{1f00}\u{3b9}"),
    (0x1F81, "\u{1f01}\u{3b9}"),
    (0x1F82, "\u{1f02}\u{3b9}"),
    (0x1F83, "\u{1f03}\u{3b9}"),
    (0x1F84, "\u{1f04}\u{3b9}"),
    (0x1F85, "\u{1f05}\u{3b9}"),
    (0x1F86, "\u{1f06}\u{3b9}"),
    (0x1F87, "\u{1f07}\u{3b9}"),
    (0x1F88, "\u{1f00}\u{3b9}"),
    (0x1F89, "\u{1f01}\u{3b9}"),
    (0x1F8A, "\u{1f02}\u{3b9}"),
    (0x1F8B, "\u{1f03}\u{3b9}"),
    (0x1F8C, "\u{1f04}\u{3b9}"),
    (0x1F8D, "\u{1f05}\u{3b9}"),
    (0x1F8E, "\u{1f06}\u{3b9}"),
    (0x1F8F, "\u{1f07}\u{3b9}"),
    (0x1F90, "\u{1f20}\u{3b9}"),
    (0x1F91, "\u{1f21}\u{3b9}"),
    (0x1F92, "\u{1f22}\u{3b9}"),
    (0x1F93, "\u{1f23}\u{3b9}"),
    (0x1F94, "\u{1f24}\u{3b9}"),
    (0x1F95, "\u{1f25}\u{3b9}"),
    (0x1F96, "\u{1f26}\u{3b9}"),
    (0x1F97, "\u{1f27}\u{3b9}"),
    (0x1F98, "\u{1f20}\u{3b9}"),
    (0x1F99, "\u{1f21}\u{3b9}"),
    (0x1F9A, "\u{1f22}\u{3b9}"),
    (0x1F9B, "\u{1f23}\u{3b9}"),
    (0x1F9C, "\u{1f24}\u{3b9}"),
    (0x1F9D, "\u{1f25}\u{3b9}"),
    (0x1F9E, "\u{1f26}\u{3b9}"),
    (0x1F9F, "\u{1f27}\u{3b9}"),
    (0x1FA0, "\u{1f60}\u{3b9}"),
    (0x1FA1, "\u{1f61}\u{3b9}"),
    (0x1FA2, "\u{1f62}\u{3b9}"),
    (0x1FA3, "\u{1f63}\u{3b9}"),
    (0x1FA4, "\u{1f64}\u{3b9}"),
    (0x1FA5, "\u{1f65}\u{3b9}"),
    (0x1FA6, "\u{1f66}\u{3b9}"),
    (0x1FA7, "\u{1f67}\u{3b9}"),
    (0x1FA8, "\u{1f60}\u{3b9}"),
    (0x1FA9, "\u{1f61}\u{3b9}"),
    (0x1FAA, "\u{1f62}\u{3b9}"),
    (0x1FAB, "\u{1f63}\u{3b9}"),
    (0x1FAC, "\u{1f64}\u{3b9}"),
    (0x1FAD, "\u{1f65}\u{3b9}"),
    (0x1FAE, "\u{1f66}\u{3b9}"),
    (0x1FAF, "\u{1f67}\u{3b9}"),
    (0x1FB2, "\u{1f70}\u{3b9}"),
    (0x1FB3, "\u{3b1}\u{3b9}"),
    (0x1FB4, "\u{3ac}\u{3b9}"),
    (0x1FB6, "\u{3b1}\u{342}"),
    (0x1FB7, "\u{3b1}\u{342}\u{3b9}"),
    (0x1FBC, "\u{3b1}\u{3b9}"),
    (0x1FBE, "\u{3b9}"),
    (0x1FC2, "\u{1f74}\u{3b9}"),
    (0x1FC3, "\u{3b7}\u{3b9}"),
    (0x1FC4, "\u{3ae}\u{3b9}"),
    (0x1FC6, "\u{3b7}\u{342}"),
    (0x1FC7, "\u{3b7}\u{342}\u{3b9}"),
    (0x1FCC, "\u{3b7}\u{3b9}"),
    (0x1FD2, "\u{3b9}\u{308}\u{300}"),
    (0x1FD3, "\u{3b9}\u{308}\u{301}"),
    (0x1FD6, "\u{3b9}\u{342}"),
    (0x1FD7, "\u{3b9}\u{308}\u{342}"),
    (0x1FE2, "\u{3c5}\u{308}\u{300}"),
    (0x1FE3, "\u{3c5}\u{308}\u{301}"),
    (0x1FE4, "\u{3c1}\u{313}"),
    (0x1FE6, "\u{3c5}\u{342}"),
    (0x1FE7, "\u{3c5}\u{308}\u{342}"),
    (0x1FF2, "\u{1f7c}\u{3b9}"),
    (0x1FF3, "\u{3c9}\u{3b9}"),
    (0x1FF4, "\u{3ce}\u{3b9}"),
    (0x1FF6, "\u{3c9}\u{342}"),
    (0x1FF7, "\u{3c9}\u{342}\u{3b9}"),
    (0x1FFC, "\u{3c9}\u{3b9}"),
    (0xAB70, "\u{13a0}"),
    (0xAB71, "\u{13a1}"),
    (0xAB72, "\u{13a2}"),
    (0xAB73, "\u{13a3}"),
    (0xAB74, "\u{13a4}"),
    (0xAB75, "\u{13a5}"),
    (0xAB76, "\u{13a6}"),
    (0xAB77, "\u{13a7}"),
    (0xAB78, "\u{13a8}"),
    (0xAB79, "\u{13a9}"),
    (0xAB7A, "\u{13aa}"),
    (0xAB7B, "\u{13ab}"),
    (0xAB7C, "\u{13ac}"),
    (0xAB7D, "\u{13ad}"),
    (0xAB7E, "\u{13ae}"),
    (0xAB7F, "\u{13af}"),
    (0xAB80, "\u{13b0}"),
    (0xAB81, "\u{13b1}"),
    (0xAB82, "\u{13b2}"),
    (0xAB83, "\u{13b3}"),
    (0xAB84, "\u{13b4}"),
    (0xAB85, "\u{13b5}"),
    (0xAB86, "\u{13b6}"),
    (0xAB87, "\u{13b7}"),
    (0xAB88, "\u{13b8}"),
    (0xAB89, "\u{13b9}"),
    (0xAB8A, "\u{13ba}"),
    (0xAB8B, "\u{13bb}"),
    (0xAB8C, "\u{13bc}"),
    (0xAB8D, "\u{13bd}"),
    (0xAB8E, "\u{13be}"),
    (0xAB8F, "\u{13bf}"),
    (0xAB90, "\u{13c0}"),
    (0xAB91, "\u{13c1}"),
    (0xAB92, "\u{13c2}"),
    (0xAB93, "\u{13c3}"),
    (0xAB94, "\u{13c4}"),
    (0xAB95, "\u{13c5}"),
    (0xAB96, "\u{13c6}"),
    (0xAB97, "\u{13c7}"),
    (0xAB98, "\u{13c8}"),
    (0xAB99, "\u{13c9}"),
    (0xAB9A, "\u{13ca}"),
    (0xAB9B, "\u{13cb}"),
    (0xAB9C, "\u{13cc}"),
    (0xAB9D, "\u{13cd}"),
    (0xAB9E, "\u{13ce}"),
    (0xAB9F, "\u{13cf}"),
    (0xABA0, "\u{13d0}"),
    (0xABA1, "\u{13d1}"),
    (0xABA2, "\u{13d2}"),
    (0xABA3, "\u{13d3}"),
    (0xABA4, "\u{13d4}"),
    (0xABA5, "\u{13d5}"),
    (0xABA6, "\u{13d6}"),
    (0xABA7, "\u{13d7}"),
    (0xABA8, "\u{13d8}"),
    (0xABA9, "\u{13d9}"),
    (0xABAA, "\u{13da}"),
    (0xABAB, "\u{13db}"),
    (0xABAC, "\u{13dc}"),
    (0xABAD, "\u{13dd}"),
    (0xABAE, "\u{13de}"),
    (0xABAF, "\u{13df}"),
    (0xABB0, "\u{13e0}"),
    (0xABB1, "\u{13e1}"),
    (0xABB2, "\u{13e2}"),
    (0xABB3, "\u{13e3}"),
    (0xABB4, "\u{13e4}"),
    (0xABB5, "\u{13e5}"),
    (0xABB6, "\u{13e6}"),
    (0xABB7, "\u{13e7}"),
    (0xABB8, "\u{13e8}"),
    (0xABB9, "\u{13e9}"),
    (0xABBA, "\u{13ea}"),
    (0xABBB, "\u{13eb}"),
    (0xABBC, "\u{13ec}"),
    (0xABBD, "\u{13ed}"),
    (0xABBE, "\u{13ee}"),
    (0xABBF, "\u{13ef}"),
    (0xFB00, "ff"),
    (0xFB01, "fi"),
    (0xFB02, "fl"),
    (0xFB03, "ffi"),
    (0xFB04, "ffl"),
    (0xFB05, "st"),
    (0xFB06, "st"),
    (0xFB13, "\u{574}\u{576}"),
    (0xFB14, "\u{574}\u{565}"),
    (0xFB15, "\u{574}\u{56b}"),
    (0xFB16, "\u{57e}\u{576}"),
    (0xFB17, "\u{574}\u{56d}"),
];

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::process::Command;

    use serde::Deserialize;

    use super::*;
    use crate::config::tests::nano_dir;

    const PYTHON_REFERENCE: &str = r#"import json
import sys
import unicodedata

import torch
from transformers import PreTrainedTokenizerFast
from transformers.models.cohere_asr.feature_extraction_cohere_asr import CohereAsrFeatureExtractor
from transformers.models.cohere_asr_v2.processing_cohere_asr_v2 import (
    CohereAsrV2Processor,
    _is_chinese_or_japanese_script,
)

model = sys.argv[1]
cfg = json.load(open(model + "/processor_config.json", encoding="utf-8"))["feature_extractor"]
cfg.pop("feature_extractor_type", None)
feature_extractor = CohereAsrFeatureExtractor(**cfg)
tokenizer = PreTrainedTokenizerFast(tokenizer_file=model + "/tokenizer.json")
alignment = PreTrainedTokenizerFast(tokenizer_file=model + "/alignment_tokenizer/tokenizer.json")
processor = CohereAsrV2Processor(feature_extractor, tokenizer, alignment)
dataset = json.load(open(model + "/tests/samples.json", encoding="utf-8"))
pad = tokenizer.convert_tokens_to_ids("<pad>")
start = tokenizer.convert_tokens_to_ids("▁")

def split_in_two(text, no_space):
    if no_space:
        middle = len(text) // 2
        return text[:middle], text[middle:]
    parts = text.rsplit(" ", 1)
    if len(parts) == 2 and parts[1]:
        return parts
    middle = len(text) // 2
    return text[:middle], text[middle:]

def chunk_case(language, mode, prompt_text, prompt_ids, transcript):
    no_space = language in ("ja", "zh")
    words = processor._split_words(transcript, no_space)
    labels = [[word, ids] for word, ids in processor._map_to_ctc_labels(transcript, no_space)]
    left, right = split_in_two(transcript, no_space)
    rows = []
    for part in (left, right):
        rows.append(list(prompt_ids) + tokenizer.encode(part, add_special_tokens=False))
    width = max(len(row) for row in rows)
    rows = [row + [pad] * (width - len(row)) for row in rows]
    tensor = torch.tensor(rows)
    index = [(0, 0), (0, 1)]
    decoded = processor.decode(tensor, skip_special_tokens=True, audio_chunk_index=index)
    languages = processor._prompt_languages(tensor)
    return {
        "language": language,
        "mode": mode,
        "transcript": transcript,
        "no_space": no_space,
        "prompt_text": prompt_text,
        "prompt_ids": list(prompt_ids),
        "prompt_language": languages[0],
        "words": words,
        "labels": labels,
        "cjk": _is_chinese_or_japanese_script(transcript),
        "chunk_rows": rows,
        "chunk_expected": decoded[0],
        "left": left,
        "right": right,
    }

samples = []
for sample in dataset["samples"]:
    for mode in ("verbatim", "clean"):
        output = sample["outputs"][mode]
        case = chunk_case(
            sample["language"],
            mode,
            output["decoder_prompt"],
            output["decoder_prompt_ids"],
            output["transcript"],
        )
        case["id"] = sample["sample_id"]
        samples.append(case)

unklang = []
for sample_id, language, mode in (("cmn_hans_cn-1759__row_000709", "zh", "verbatim"),
                                  ("en_us-1852__row_000300", "en", "clean")):
    sample = next(item for item in dataset["samples"] if item["sample_id"] == sample_id)
    output = sample["outputs"][mode]
    prompt_text = "<|startofcontext|><|startoftranscript|><|pnc|><|" + mode + "|><|unklang|>"
    prompt_ids = [start] + tokenizer.encode(prompt_text, add_special_tokens=False)
    case = chunk_case(None, mode, prompt_text, prompt_ids, output["transcript"])
    case["id"] = sample_id
    unklang.append(case)

print(json.dumps({"samples": samples, "unklang": unklang}, ensure_ascii=False))
"#;

    fn python_exe() -> Option<PathBuf> {
        if let Some(path) = std::env::var_os("COHERE_ASR_PYTHON") {
            let path = PathBuf::from(path);
            return path.is_file().then_some(path);
        }
        let path = PathBuf::from("C:/Users/ADMIN/miniconda3/envs/cohere-asr-py312/python.exe");
        path.is_file().then_some(path)
    }

    #[test]
    fn language_and_mode_codes_round_trip() {
        assert_eq!(Language::ALL.len(), 14);
        assert_eq!(LANGUAGES.len(), 14);
        for (index, language) in Language::ALL.into_iter().enumerate() {
            assert_eq!(language.code(), LANGUAGES[index]);
            assert_eq!(Language::from_code(language.code()), Some(language));
            assert_eq!(language.token(), format!("<|{}|>", language.code()));
            assert_eq!(
                language.is_no_space(),
                matches!(language, Language::Ja | Language::Zh)
            );
        }
        assert_eq!(Language::from_code("xx"), None);
        assert_eq!(TranscriptMode::Verbatim.as_str(), TRANSCRIPT_MODES[0]);
        assert_eq!(TranscriptMode::Clean.as_str(), TRANSCRIPT_MODES[1]);
        assert_eq!(
            TranscriptMode::from_code("clean"),
            Some(TranscriptMode::Clean)
        );
        assert_eq!(TranscriptMode::from_code("other"), None);
    }

    #[test]
    fn casefold_is_nfkc_plus_full_casefold() {
        assert_eq!(casefold_nfkc("Straße"), "strasse");
        assert_eq!(casefold_nfkc("ẞ"), "ss");
        assert_eq!(casefold_nfkc("ΣΟΦΟΣ"), "σοφοσ");
        assert_eq!(casefold_nfkc("ς"), "σ");
        assert_eq!(casefold_nfkc("ΐ"), "ΐ");
        // NFKC folds compatibility forms; casefold maps them to lowercase.
        assert_eq!(casefold_nfkc("Ｈｅｌｌｏ"), "hello");
        assert_eq!(casefold_nfkc("ﬁle"), "file");
        assert_eq!(casefold_nfkc("İ"), "i\u{307}");
        assert_eq!(casefold_nfkc("中文 Привет"), "中文 привет");
    }

    #[test]
    fn byte_fallback_words_are_merged_before_ctc_labels() {
        let dir = nano_dir();
        if !dir.join("tokenizer.json").is_file() {
            eprintln!("skipping: no tokenizer at {}", dir.display());
            return;
        }
        let tokenizers = Tokenizers::load(&dir).unwrap();

        let japanese = tokenizers
            .map_to_ctc_labels("野生児は捨てられた", true)
            .unwrap();
        assert!(japanese.iter().all(|(word, _)| !word.contains('\u{FFFD}')));
        assert_eq!(
            japanese
                .iter()
                .find(|(word, _)| word == "捨")
                .expect("捨 gets a word")
                .1,
            vec![231, 142, 169]
        );

        let chinese = tokenizers.map_to_ctc_labels("较能顺利达成", true).unwrap();
        assert!(chinese.iter().all(|(word, _)| !word.contains('\u{FFFD}')));
        assert_eq!(
            chinese
                .iter()
                .find(|(word, _)| word == "顺")
                .expect("顺 gets a word")
                .1,
            vec![234, 162, 187]
        );
    }

    #[test]
    fn no_space_words_keep_punctuation_and_digit_runs_whole() {
        let dir = nano_dir();
        if !dir.join("tokenizer.json").is_file() {
            eprintln!("skipping: no tokenizer at {}", dir.display());
            return;
        }
        let tokenizers = Tokenizers::load(&dir).unwrap();

        // Punctuation rides on its neighbour (it has no CTC labels of its own),
        // digit runs stay one word, CJK stays per character.
        let words = tokenizers
            .split_words("你好，世界。2026年1月13日", true)
            .unwrap();
        // (The tokenizer normalizes ， to ,, and 世界 is a single piece.)
        assert_eq!(
            words,
            vec!["你", "好,", "世界。", "2026", "年", "1", "月", "13", "日"]
        );
        let labels = tokenizers.map_to_ctc_labels("你好，世界", true).unwrap();
        assert!(
            labels.iter().all(|(_, ids)| !ids.is_empty()),
            "punctuation merged onto a word must not strand it without labels: {labels:?}"
        );

        // Latin runs inside a no-space chunk merge into one word instead of
        // fragmenting at BPE piece boundaries.
        let mixed = tokenizers.split_words("你好hello世界", true).unwrap();
        assert!(
            mixed.iter().any(|word| word == "hello"),
            "mixed Latin run should stay whole: {mixed:?}"
        );

        let percent = tokenizers.split_words("占5.5%", true).unwrap();
        assert!(
            percent.iter().any(|word| word == "5.5%"),
            "digit run with decimal and percent should stay one word: {percent:?}",
        );

        // A `▁` boundary is a real word boundary: spaced Latin/number runs must
        // not merge across it.
        assert_eq!(
            tokenizers.split_words("你好New York", true).unwrap(),
            vec!["你", "好", "New", "York"]
        );
        assert_eq!(
            tokenizers.split_words("2025 2026年", true).unwrap(),
            vec!["2025", "2026", "年"]
        );
        assert_eq!(
            tokenizers.split_words("abc def", true).unwrap(),
            vec!["abc", "def"]
        );
        // Leading punctuation attaches to the first word without blocking the
        // digit run behind it.
        assert_eq!(
            tokenizers.split_words("“2026”", true).unwrap(),
            vec!["“2026”"]
        );
        assert_eq!(
            tokenizers.split_words("（2026）", true).unwrap(),
            vec!["(2026)"]
        );
    }

    #[test]
    fn cjk_script_guess_counts_letters_only() {
        assert!(is_chinese_or_japanese_script("你好世界"));
        assert!(is_chinese_or_japanese_script("こんにちは"));
        assert!(is_chinese_or_japanese_script("カタカナ"));
        assert!(!is_chinese_or_japanese_script("你好, hello"));
        assert!(is_chinese_or_japanese_script("你好世界，你好 hello"));
        assert!(!is_chinese_or_japanese_script("hello world"));
        assert!(!is_chinese_or_japanese_script(""));
        assert!(!is_chinese_or_japanese_script("1234"));
        assert!(is_chinese_or_japanese_char('中'));
        assert!(is_chinese_or_japanese_char('あ'));
        assert!(is_chinese_or_japanese_char('ｱ'));
        assert!(!is_chinese_or_japanese_char('A'));
        assert!(!is_chinese_or_japanese_char('한'));
    }

    #[test]
    fn reassemble_chunk_texts_matches_the_reference_rules() {
        let texts = vec![
            " first chunk ".to_string(),
            "second ".to_string(),
            "".to_string(),
            " other ".to_string(),
        ];
        let index = [(0, Some(0)), (0, Some(1)), (0, Some(2)), (1, None)];
        // The first kept chunk keeps its leading whitespace (only the trailing
        // whitespace is removed); a `None` chunk is stored verbatim.
        assert_eq!(
            reassemble_chunk_texts(&texts, &index, " "),
            vec![" first chunk second".to_string(), " other ".to_string()]
        );
        assert_eq!(
            reassemble_chunk_texts(&texts, &index, ""),
            vec![" first chunksecond".to_string(), " other ".to_string()]
        );
        // Chunk order follows the chunk index, not the row order.
        let reordered = vec!["b".to_string(), "a".to_string()];
        assert_eq!(
            reassemble_chunk_texts(&reordered, &[(0, Some(1)), (0, Some(0))], " "),
            vec!["a b".to_string()]
        );
        assert!(reassemble_chunk_texts(&texts, &[], " ").is_empty());
    }

    #[test]
    fn prompts_repeat_per_chunk() {
        let prompt = Prompt {
            text: "prompt".to_string(),
            token_ids: vec![13_764, 7],
        };
        assert_eq!(
            prompt
                .repeat_for_chunks(&[(0, None), (0, Some(1))])
                .unwrap(),
            vec![vec![13_764, 7], vec![13_764, 7]]
        );
        assert!(prompt.repeat_for_chunks(&[]).is_err());
        assert!(prompt.repeat_for_chunks(&[(0, None), (1, None)]).is_err());
    }

    #[test]
    fn loads_and_validates_the_published_tokenizers() {
        let dir = nano_dir();
        if !dir.join("tokenizer.json").is_file() {
            eprintln!("skipping: no tokenizer at {}", dir.display());
            return;
        }
        let tokenizers = Tokenizers::load(&dir).unwrap();
        tokenizers.validate().unwrap();
        assert_eq!(tokenizers.decoder_start_token_id, 13_764);
        assert_eq!(tokenizers.alignment_blank_id().unwrap(), 14_964);
        assert_eq!(tokenizers.main.get_vocab_size(true), 16_384);

        let processor = crate::config::ProcessorConfig::load(&dir).unwrap();
        for mode in [TranscriptMode::Verbatim, TranscriptMode::Clean] {
            let prompt = tokenizers
                .render_prompt(&processor, mode, Some(Language::En))
                .unwrap();
            assert_eq!(
                prompt.text,
                format!(
                    "<|startofcontext|><|startoftranscript|><|pnc|><|{mode}|><|en|>",
                    mode = mode.as_str()
                )
            );
            assert_eq!(prompt.token_ids[0], tokenizers.decoder_start_token_id);
        }
        let prompt = tokenizers
            .render_prompt(&processor, TranscriptMode::Verbatim, None)
            .unwrap();
        assert!(prompt.text.ends_with("<|unklang|>"));

        let labels = tokenizers.map_to_ctc_labels("Straße", false).unwrap();
        assert_eq!(labels, vec![("Straße".to_string(), vec![916, 5020])]);
        assert!(
            tokenizers
                .split_words("你好世界", true)
                .unwrap()
                .iter()
                .all(|word| !word.contains(' '))
        );
    }

    #[test]
    fn prompts_match_samples_json_for_every_language_and_mode() {
        let dir = nano_dir();
        let samples_path = dir.join("tests/samples.json");
        if !samples_path.is_file() {
            eprintln!("skipping: no samples.json at {}", samples_path.display());
            return;
        }
        let tokenizers = Tokenizers::load(&dir).unwrap();
        let processor = crate::config::ProcessorConfig::load(&dir).unwrap();
        let samples: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&samples_path).unwrap()).unwrap();
        let mut checked_languages = std::collections::BTreeSet::new();
        let mut checked = 0usize;
        for sample in samples["samples"].as_array().unwrap() {
            let language = Language::from_code(sample["language"].as_str().unwrap()).unwrap();
            checked_languages.insert(language.code());
            for mode in [TranscriptMode::Verbatim, TranscriptMode::Clean] {
                let output = &sample["outputs"][mode.as_str()];
                let expected_text = output["decoder_prompt"].as_str().unwrap();
                let expected_ids: Vec<u32> = output["decoder_prompt_ids"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|id| id.as_u64().unwrap() as u32)
                    .collect();
                let prompt = tokenizers
                    .render_prompt(&processor, mode, Some(language))
                    .unwrap();
                assert_eq!(prompt.text, expected_text, "{}", sample["sample_id"]);
                assert_eq!(prompt.token_ids, expected_ids, "{}", sample["sample_id"]);
                checked += 1;
            }
        }
        assert_eq!(checked, 56);
        assert_eq!(checked_languages.len(), 14);
    }

    #[derive(Debug, Deserialize)]
    struct RefCase {
        #[allow(dead_code)]
        id: String,
        language: Option<String>,
        mode: String,
        #[allow(dead_code)]
        transcript: String,
        no_space: bool,
        prompt_text: String,
        prompt_ids: Vec<u32>,
        prompt_language: Option<String>,
        words: Vec<String>,
        labels: Vec<(String, Vec<u32>)>,
        cjk: bool,
        chunk_rows: Vec<Vec<u32>>,
        chunk_expected: String,
    }

    #[derive(Debug, Deserialize)]
    struct RefReport {
        samples: Vec<RefCase>,
        unklang: Vec<RefCase>,
    }

    fn check_case(tokenizers: &Tokenizers, processor: &ProcessorConfig, case: &RefCase) {
        let language = case
            .language
            .as_deref()
            .map(|code| Language::from_code(code).expect("known language"));
        let mode = TranscriptMode::from_code(&case.mode).expect("known mode");
        let prompt = tokenizers.render_prompt(processor, mode, language).unwrap();
        assert_eq!(prompt.text, case.prompt_text, "{}", case.id);
        assert_eq!(prompt.token_ids, case.prompt_ids, "{}", case.id);
        if case.no_space {
            // Word boundaries in no-space mode are this port's own contract
            // (punctuation rides on its neighbour, digit/Latin runs stay whole);
            // the reference splits at piece boundaries instead. What must match
            // exactly is the joined text and the CTC label stream.
            let words = tokenizers
                .split_words(&case.transcript, case.no_space)
                .unwrap();
            assert_eq!(words.concat(), case.words.concat(), "{} words", case.id);
            let labels = tokenizers
                .map_to_ctc_labels(&case.transcript, case.no_space)
                .unwrap();
            let flat = |pairs: &[(String, Vec<u32>)]| {
                pairs
                    .iter()
                    .flat_map(|(_, ids)| ids.iter().copied())
                    .collect::<Vec<u32>>()
            };
            assert_eq!(flat(&labels), flat(&case.labels), "{} labels", case.id);
        } else {
            assert_eq!(
                tokenizers
                    .split_words(&case.transcript, case.no_space)
                    .unwrap(),
                case.words,
                "{} words",
                case.id
            );
            assert_eq!(
                tokenizers
                    .map_to_ctc_labels(&case.transcript, case.no_space)
                    .unwrap(),
                case.labels,
                "{} labels",
                case.id
            );
        }
        assert_eq!(
            is_chinese_or_japanese_script(&case.transcript),
            case.cjk,
            "{} cjk",
            case.id
        );
        let index = [(0usize, Some(0usize)), (0, Some(1))];
        assert_eq!(
            tokenizers
                .decode_with_chunks(&case.chunk_rows, true, &index)
                .unwrap(),
            vec![case.chunk_expected.clone()],
            "{} chunk decode",
            case.id
        );
        let expected_language = case
            .prompt_language
            .as_deref()
            .map(|code| Language::from_code(code).unwrap());
        assert_eq!(
            tokenizers.prompt_languages(&case.chunk_rows).unwrap(),
            vec![expected_language; case.chunk_rows.len()],
            "{} prompt language",
            case.id
        );
    }

    #[test]
    fn matches_python_reference_across_all_languages() {
        let Some(python) = python_exe() else {
            eprintln!("skipping Python tokenizer parity: no interpreter");
            return;
        };
        let dir = nano_dir();
        if !dir.join("tests/samples.json").is_file() {
            eprintln!(
                "skipping Python tokenizer parity: no checkpoint at {}",
                dir.display()
            );
            return;
        }
        let out_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(".tmp/tokenizer_parity");
        std::fs::create_dir_all(&out_dir).unwrap();
        let script = out_dir.join("tok_ref.py");
        std::fs::write(&script, PYTHON_REFERENCE).unwrap();
        let output = Command::new(&python)
            .arg(&script)
            .arg(&dir)
            .env("PYTHONIOENCODING", "utf-8")
            .env("PYTHONUTF8", "1")
            .env("USE_HUB_KERNELS", "NO")
            .env("TRANSFORMERS_VERBOSITY", "error")
            .output()
            .expect("run Python tokenizer reference");
        assert!(
            output.status.success(),
            "Python tokenizer reference failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let report: RefReport = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(report.samples.len(), 56);
        assert_eq!(report.unklang.len(), 2);

        let tokenizers = Tokenizers::load(&dir).unwrap();
        let processor = crate::config::ProcessorConfig::load(&dir).unwrap();
        let mut languages = std::collections::BTreeSet::new();
        for case in &report.samples {
            if let Some(language) = &case.language {
                languages.insert(language.clone());
            }
            // The shipped Python reference uses transformers' buggy `_split_words`,
            // which turns byte-fallback pieces into U+FFFD and drops their labels.
            // Keep it as the parity oracle for every transcript without that bug;
            // the regression test above covers the byte-fallback cases.
            if case.words.iter().any(|word| word.contains('\u{FFFD}')) {
                let words = tokenizers
                    .split_words(&case.transcript, case.no_space)
                    .unwrap();
                assert!(
                    words.iter().all(|word| !word.contains('\u{FFFD}')),
                    "{}",
                    case.id
                );
                let labels = tokenizers
                    .map_to_ctc_labels(&case.transcript, case.no_space)
                    .unwrap();
                assert!(!labels.is_empty(), "{}", case.id);
                continue;
            }
            check_case(&tokenizers, &processor, case);
        }
        for case in &report.unklang {
            assert_eq!(case.language, None);
            check_case(&tokenizers, &processor, case);
        }
        assert_eq!(languages.len(), 14, "languages: {languages:?}");
    }
}
