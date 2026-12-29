//! General, language-agnostic recovery for greedy `<|pnc|>` punctuation collapse.
//!
//! When a checkpoint was trained with both `<|pnc|>` and `<|nopnc|>`, a
//! clause boundary whose punctuation probability splits across synonymous marks
//! (e.g. `,` and `。` in Chinese; `、` and `。` in Japanese) can lose `argmax`
//! to a single next-word token by a tiny margin. Once that first boundary drops
//! its mark, autoregressive self-conditioning can lock the rest of the 30-35 s
//! chunk into an unpunctuated run.
//!
//! Recovery runs **only** on chunks whose prompt requested `<|pnc|>` and whose
//! Pass 1 text shows a long contiguous span without clause/sentence
//! punctuation:
//! - Pass 1 is unchanged normal greedy decoding (no extra decode pass for
//!   healthy chunks; `PunctuationSet` is built once per engine load).
//! - On GPU, Pass 2 re-decodes only the collapsed chunk reusing the
//!   already-resident encoder cross-attention K/V (no re-encode). On CPU,
//!   Pass 2 reuses the encoder output and bridge while rebuilding the chunk's
//!   cross-attention K/V cache.
//! - Pass 2 combines clause/sentence punctuation logit mass:
//!   `logsumexp(punct_logits) >= top_word_logit + ln(ratio)` (CPU sums in `f64`,
//!   GPU `argmax_step.wgsl` sums in `f32`).
//! - A candidate is accepted only if it preserves exact ordered lexical
//!   content (ignoring whitespace, boundary punctuation, case, and valid
//!   thousands separators; preserving decimal/ratio separators and allowing
//!   only strict, unambiguous whole-number equivalence such as `21` <-> `二十一`
//!   or `1951` <-> `一九五一`), preserves the EOS budget, introduces no new bad
//!   adjacent punctuation (including `、`), and strictly reduces excess beyond
//!   the collapse thresholds.

use std::collections::HashMap;

use tokenizers::Tokenizer;

use crate::tokenizer::Language;

/// Maximum number of punctuation token IDs packed into the GPU uniform buffer.
pub const MAX_PUNCT_IDS: usize = 32;

/// Prompt token requesting punctuated transcripts.
pub const PNC_TOKEN: &str = "<|pnc|>";

/// Contiguous CJK (Han / Kana / Hangul) characters without clause/sentence
/// punctuation above which a `<|pnc|>` chunk is considered collapsed.
pub const COLLAPSE_CJK_CHARS: usize = 60;

/// Contiguous whitespace-delimited words without clause/sentence punctuation
/// above which a `<|pnc|>` chunk is considered collapsed.
pub const COLLAPSE_SPACE_WORDS: usize = 45;

/// Conservative-to-stronger ratio ladder tried on collapsed chunks only.
/// Stops as soon as a rung clears the active collapse condition and passes
/// safety checks.
pub const DEFAULT_RECOVERY_RATIOS: [f32; 2] = [0.55, 0.30];

/// Punctuation token IDs derived dynamically from the checkpoint tokenizer.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PunctuationSet {
    pub pnc_token_id: Option<u32>,
    /// Clause/sentence boundary tokens shared across scripts (excludes `、`).
    pub ids: Vec<u32>,
    /// Additional ideographic comma token(s) (`、`), used as the primary comma
    /// in Japanese (unlike Chinese, where ASCII `,` is the comma and `、` is a
    /// list separator).
    pub ja_comma_ids: Vec<u32>,
    /// Bare (non-`▁`-prefixed) single-character clause/sentence punctuation
    /// tokens for insertion-only projection.
    pub bare_punct: HashMap<char, u32>,
    /// Bare (non-`▁`-prefixed) `、` token for Japanese insertion-only projection.
    pub ja_bare_comma_id: Option<u32>,
}

/// Parameters for one GPU/CPU punctuation-mass decode pass.
#[derive(Clone, Copy, Debug)]
pub struct PunctMassParams<'a> {
    pub ids: &'a [u32],
    /// `ln(ratio)`: pick the top punctuation token when
    /// `logsumexp(punct_logits) >= top_word_logit + margin`.
    pub margin: f32,
}

/// Context for evaluating and ranking a Pass 2 recovery candidate.
#[derive(Clone, Copy, Debug)]
pub struct RecoveryContext<'a> {
    pub orig_text: &'a str,
    pub orig_reached_eos: bool,
    pub ja_mode: bool,
}

impl PunctuationSet {
    /// Discover pure clause/sentence boundary punctuation tokens from the
    /// checkpoint's main tokenizer (no hardcoded token IDs).
    ///
    /// Deliberately keeps `、` separate (included only in Japanese mode) and
    /// excludes quotes, hyphens, apostrophes, ellipsis merges (`..`/`...`),
    /// and Spanish opening marks (`¿`/`¡`).
    pub fn from_tokenizer(tokenizer: &Tokenizer) -> Self {
        let pnc_token_id = tokenizer.token_to_id(PNC_TOKEN);
        let vocab = tokenizer.get_vocab_size(true);
        let mut ids = Vec::new();
        let mut ja_comma_ids = Vec::new();
        let mut bare_punct = HashMap::new();
        let mut ja_bare_comma_id = None;
        for id in 0..vocab as u32 {
            let Some(tok) = tokenizer.id_to_token(id) else {
                continue;
            };
            let has_sp_prefix = tok.starts_with('▁');
            let stripped = tok.strip_prefix('▁').unwrap_or(&tok);
            if matches!(
                stripped,
                "," | "." | "?" | "!" | ";" | ":" | "，" | "。" | "？" | "！" | "；" | "："
            ) {
                if ids.len() < MAX_PUNCT_IDS {
                    ids.push(id);
                }
                if !has_sp_prefix && let Some(ch) = stripped.chars().next() {
                    bare_punct.entry(ch).or_insert(id);
                }
            } else if stripped == "、" {
                ja_comma_ids.push(id);
                if !has_sp_prefix && ja_bare_comma_id.is_none() {
                    ja_bare_comma_id = Some(id);
                }
            }
        }
        Self {
            pnc_token_id,
            ids,
            ja_comma_ids,
            bare_punct,
            ja_bare_comma_id,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    pub fn prompt_requests_punctuation(&self, prompt: &[u32]) -> bool {
        self.pnc_token_id.is_some_and(|id| prompt.contains(&id))
    }

    /// Determine whether `、` should be treated as a primary clause comma for
    /// this chunk: trust explicit requested `Language`, and under auto-detect
    /// require at least 3 true Kana letters and no non-numeric `,`/`，`.
    pub fn uses_ja_comma(&self, language: Option<Language>, text: &str) -> bool {
        if self.ja_comma_ids.is_empty() {
            return false;
        }
        match language {
            Some(Language::Ja) => true,
            Some(_) => false,
            None => {
                let kana_count = text.chars().filter(|&c| is_kana_letter(c)).count();
                kana_count >= 3 && !has_non_numeric_comma(text)
            }
        }
    }

    /// Build recovery parameters for a chunk, appending `、` IDs in Japanese
    /// mode (bounded by [`MAX_PUNCT_IDS`]).
    pub fn params_for_mode<'a>(
        &self,
        ja_mode: bool,
        ratio: f32,
        out: &'a mut Vec<u32>,
    ) -> PunctMassParams<'a> {
        out.clear();
        out.extend_from_slice(&self.ids);
        if ja_mode {
            for &id in &self.ja_comma_ids {
                if out.len() >= MAX_PUNCT_IDS {
                    break;
                }
                out.push(id);
            }
        }
        PunctMassParams {
            ids: out.as_slice(),
            margin: ratio.ln(),
        }
    }

    pub fn params(&self, ratio: f32) -> PunctMassParams<'_> {
        PunctMassParams {
            ids: &self.ids,
            margin: ratio.ln(),
        }
    }

    /// Resolve a surface punctuation mark to a bare (non-`▁`-prefixed) token
    /// ID for insertion-only projection. Only allows `、` in Japanese mode and
    /// falls back across ASCII/fullwidth equivalents only when the exact mark
    /// has no bare token in the vocabulary.
    pub fn bare_punct_for(&self, ch: char, ja_mode: bool) -> Option<(char, u32)> {
        if ch == '、' {
            return if ja_mode {
                self.ja_bare_comma_id.map(|id| ('、', id))
            } else {
                None
            };
        }
        if let Some(&id) = self.bare_punct.get(&ch) {
            return Some((ch, id));
        }
        let alt = match ch {
            '，' => ',',
            ',' => '，',
            '？' => '?',
            '?' => '？',
            '！' => '!',
            '!' => '！',
            '；' => ';',
            ';' => '；',
            '：' => ':',
            ':' => '：',
            '．' => '.',
            _ => return None,
        };
        self.bare_punct.get(&alt).map(|&id| (alt, id))
    }
}

/// Hiragana/Katakana letters plus prolonged sound mark `ー` (excludes `・`
/// `U+30FB` and other punctuation inside the Kana blocks).
fn is_kana_letter(ch: char) -> bool {
    matches!(
        ch,
        '\u{3041}'..='\u{3096}' | '\u{30A1}'..='\u{30FA}' | '\u{30FC}'
    )
}

fn ascii_or_fullwidth_digit(ch: char) -> Option<u64> {
    if ch.is_ascii_digit() {
        Some((ch as u8 - b'0') as u64)
    } else if ('０'..='９').contains(&ch) {
        Some((ch as u32 - '０' as u32) as u64)
    } else {
        None
    }
}

fn is_thousands_sep(chars: &[char], i: usize) -> bool {
    let ch = chars[i];
    if !matches!(ch, ',' | '，') {
        return false;
    }
    let left_digit = i > 0 && ascii_or_fullwidth_digit(chars[i - 1]).is_some();
    let three_right = i + 3 < chars.len()
        && chars[i + 1..=i + 3]
            .iter()
            .all(|&c| ascii_or_fullwidth_digit(c).is_some());
    let not_four_right = i + 4 >= chars.len() || ascii_or_fullwidth_digit(chars[i + 4]).is_none();
    left_digit && three_right && not_four_right
}

fn has_non_numeric_comma(text: &str) -> bool {
    let chars: Vec<char> = text.chars().collect();
    for (i, &ch) in chars.iter().enumerate() {
        if matches!(ch, ',' | '，') && !is_thousands_sep(&chars, i) {
            return true;
        }
    }
    false
}

/// Whether `ch` is a sentence/clause boundary mark tracked for collapse
/// detection across all scripts (excludes `、`).
pub fn is_clause_punct(ch: char) -> bool {
    matches!(
        ch,
        ',' | '.' | '?' | '!' | ';' | ':' | '，' | '。' | '？' | '！' | '；' | '：'
    )
}

/// Whether `ch` participates in adjacent-punctuation validation (includes `、`).
fn is_safety_punct(ch: char) -> bool {
    is_clause_punct(ch) || ch == '、'
}

fn is_cjk_script(ch: char) -> bool {
    matches!(
        ch,
        '\u{3040}'..='\u{30FF}'
            | '\u{3400}'..='\u{4DBF}'
            | '\u{4E00}'..='\u{9FFF}'
            | '\u{AC00}'..='\u{D7AF}'
            | '\u{F900}'..='\u{FAFF}'
    )
}

fn max_zero_punct_run_with(text: &str, include_ja_comma: bool) -> (usize, usize) {
    let mut max_cjk = 0usize;
    let mut max_words = 0usize;
    for span in text.split(|c| is_clause_punct(c) || (include_ja_comma && c == '、')) {
        let mut cjk = 0usize;
        for ch in span.chars() {
            if is_cjk_script(ch) {
                cjk += 1;
            }
        }
        let words = span
            .split_whitespace()
            .filter(|w| w.chars().any(|c| c.is_alphanumeric() && !is_cjk_script(c)))
            .count();
        max_cjk = max_cjk.max(cjk);
        max_words = max_words.max(words);
    }
    (max_cjk, max_words)
}

/// Longest contiguous run without clause/sentence punctuation (excluding `、`),
/// measured as `(max_cjk_chars, max_space_words)`.
pub fn max_zero_punct_run(text: &str) -> (usize, usize) {
    max_zero_punct_run_with(text, false)
}

/// Threshold-normalized excess across all collapsed spans in `text`
/// (`cjk_excess * COLLAPSE_SPACE_WORDS + word_excess * COLLAPSE_CJK_CHARS`),
/// avoiding floating point and mismatched raw CJK/word scales.
pub fn collapse_excess(text: &str, include_ja_comma: bool) -> usize {
    let mut cjk_excess = 0usize;
    let mut word_excess = 0usize;
    for span in text.split(|c| is_clause_punct(c) || (include_ja_comma && c == '、')) {
        let cjk = span.chars().filter(|&c| is_cjk_script(c)).count();
        let words = span
            .split_whitespace()
            .filter(|w| w.chars().any(|c| c.is_alphanumeric() && !is_cjk_script(c)))
            .count();
        if cjk >= COLLAPSE_CJK_CHARS {
            cjk_excess += cjk - (COLLAPSE_CJK_CHARS - 1);
        }
        if words >= COLLAPSE_SPACE_WORDS {
            word_excess += words - (COLLAPSE_SPACE_WORDS - 1);
        }
    }
    cjk_excess * COLLAPSE_SPACE_WORDS + word_excess * COLLAPSE_CJK_CHARS
}

fn normalized_worst_run(text: &str, include_ja_comma: bool) -> usize {
    let (cjk, words) = max_zero_punct_run_with(text, include_ja_comma);
    (cjk * COLLAPSE_SPACE_WORDS).max(words * COLLAPSE_CJK_CHARS)
}

/// Whether `text` exhibits a long unpunctuated run consistent with `<|pnc|>`
/// collapse (independent of language tag so auto-detect works identically).
pub fn is_punctuation_collapsed(text: &str) -> bool {
    collapse_excess(text, false) > 0
}

/// Whether a chunk's collapse condition is resolved (for Japanese mode, checks
/// phrase boundaries including `、`; otherwise checks sentence boundaries).
pub fn is_chunk_collapsed_for_mode(text: &str, ja_mode: bool) -> bool {
    collapse_excess(text, ja_mode) > 0
}

/// Count of clause/sentence punctuation marks in `text` (excluding `、`).
pub fn clause_punct_count(text: &str) -> usize {
    text.chars().filter(|&c| is_clause_punct(c)).count()
}

fn active_punct_count(text: &str, include_ja_comma: bool) -> usize {
    text.chars()
        .filter(|&c| is_clause_punct(c) || (include_ja_comma && c == '、'))
        .count()
}

fn normalize_safety_punct(ch: char) -> char {
    match ch {
        '？' => '?',
        '！' => '!',
        '，' => ',',
        '。' => '.',
        '；' => ';',
        '：' => ':',
        other => other,
    }
}

fn is_bad_punct_pair(prev: char, cur: char) -> bool {
    let p = normalize_safety_punct(prev);
    let c = normalize_safety_punct(cur);
    let q_or_bang = |x| matches!(x, '?' | '!');
    // Legitimate emphatic pairs like `!?` and `?!` are allowed after
    // fullwidth/ASCII normalization; reject repeats (`。。`, `??`, `?？`, `、、`)
    // and conflicting marks (`,。`, `、。`, `。、`, `、!`, `?、`).
    !(p != c && q_or_bang(p) && q_or_bang(c))
}

fn bad_punct_pair_counts(text: &str) -> HashMap<(char, char), usize> {
    let mut counts: HashMap<(char, char), usize> = HashMap::new();
    let mut prev: Option<char> = None;
    for ch in text.chars() {
        if ch.is_whitespace() {
            continue;
        }
        if is_safety_punct(ch) {
            if let Some(p) = prev
                && is_bad_punct_pair(p, ch)
            {
                let key = (normalize_safety_punct(p), normalize_safety_punct(ch));
                *counts.entry(key).or_insert(0) += 1;
            }
            prev = Some(ch);
        } else {
            prev = None;
        }
    }
    counts
}

fn introduces_bad_punct_pair(original: &str, candidate: &str) -> bool {
    let orig_counts = bad_punct_pair_counts(original);
    let cand_counts = bad_punct_pair_counts(candidate);
    cand_counts
        .into_iter()
        .any(|(pair, count)| count > orig_counts.get(&pair).copied().unwrap_or(0))
}

fn lexical_chars(text: &str) -> Vec<char> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::with_capacity(chars.len());
    for (i, &ch) in chars.iter().enumerate() {
        if ch.is_whitespace() || is_thousands_sep(&chars, i) {
            continue;
        }
        // Preserve decimal/time/fraction/date separators and non-thousands
        // commas inside digit runs (e.g. `3.14` vs `314`, `3,14` vs `314`,
        // `1.25` vs `12.5`, `12:30` vs `1230`, `1/2` vs `12`,
        // `2025/06/15` vs `20250615`). Valid thousands separators were already
        // stripped above.
        let left_digit = i > 0 && ascii_or_fullwidth_digit(chars[i - 1]).is_some();
        let right_digit = i + 1 < chars.len() && ascii_or_fullwidth_digit(chars[i + 1]).is_some();
        if matches!(ch, '.' | '．' | ':' | '：' | ',' | '，' | '/' | '／')
            && left_digit
            && right_digit
        {
            let norm = match ch {
                '.' | '．' => '.',
                ':' | '：' => ':',
                ',' | '，' => ',',
                _ => '/',
            };
            out.push(norm);
            continue;
        }
        if matches!(ch, '-' | '−' | '+') && right_digit {
            out.push(if ch == '−' { '-' } else { ch });
            continue;
        }
        if matches!(ch, '%' | '％' | '$' | '€' | '£' | '¥' | '￥') {
            out.push(if ch == '％' { '%' } else { ch });
            continue;
        }
        if ch.is_alphanumeric() || is_cjk_script(ch) {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
        }
    }
    out
}

fn is_cjk_numeral(ch: char) -> bool {
    matches!(
        ch,
        '〇' | '零'
            | '一'
            | '二'
            | '三'
            | '四'
            | '五'
            | '六'
            | '七'
            | '八'
            | '九'
            | '十'
            | '百'
            | '千'
            | '万'
            | '亿'
            | '兩'
            | '两'
    )
}

fn cjk_numeral_digit(ch: char) -> Option<u64> {
    match ch {
        '〇' | '零' => Some(0),
        '一' => Some(1),
        '二' | '兩' | '两' => Some(2),
        '三' => Some(3),
        '四' => Some(4),
        '五' => Some(5),
        '六' => Some(6),
        '七' => Some(7),
        '八' => Some(8),
        '九' => Some(9),
        _ => None,
    }
}

/// Strictly parse an unambiguous whole-number token (ASCII/fullwidth digits or
/// standard CJK numerals). Rejects ambiguous colloquial shorthand (`一百二`,
/// `一千二`, `一万二`), invalid unit ordering (`十十`, `十百`), and positional
/// `两` (`两三`).
fn parse_strict_numeral(chars: &[char]) -> Option<u64> {
    if chars.is_empty() {
        return None;
    }
    if chars.iter().all(|&c| ascii_or_fullwidth_digit(c).is_some()) {
        let mut val = 0u64;
        for &ch in chars {
            val = val
                .checked_mul(10)?
                .checked_add(ascii_or_fullwidth_digit(ch)?)?;
        }
        return Some(val);
    }
    if !chars.iter().all(|&c| is_cjk_numeral(c)) {
        return None;
    }
    let has_unit = chars
        .iter()
        .any(|&c| matches!(c, '十' | '百' | '千' | '万' | '亿'));
    if !has_unit {
        if chars.len() > 1 && chars.iter().any(|&c| matches!(c, '两' | '兩')) {
            return None;
        }
        let mut val = 0u64;
        for &ch in chars {
            val = val.checked_mul(10)?.checked_add(cjk_numeral_digit(ch)?)?;
        }
        return Some(val);
    }
    let mut total = 0u64;
    let mut section = 0u64;
    let mut num: Option<u64> = None;
    let mut num_is_liang = false;
    let mut saw_zero = false;
    let mut had_zero_before_num = false;
    let mut last_small_unit = u64::MAX;
    let mut last_big_unit = u64::MAX;
    let mut prev_unit = 0u64;
    for (idx, &ch) in chars.iter().enumerate() {
        if let Some(d) = cjk_numeral_digit(ch) {
            if d == 0 {
                if idx == 0 || idx + 1 == chars.len() || saw_zero || num.is_some() {
                    return None;
                }
                saw_zero = true;
                continue;
            }
            if num.is_some() {
                return None;
            }
            had_zero_before_num = saw_zero;
            saw_zero = false;
            num = Some(d);
            num_is_liang = matches!(ch, '两' | '兩');
            continue;
        }
        match ch {
            '十' | '百' | '千' => {
                let unit = match ch {
                    '十' => 10u64,
                    '百' => 100u64,
                    _ => 1000u64,
                };
                if unit >= last_small_unit {
                    return None;
                }
                let factor = match num.take() {
                    Some(d) => d,
                    None => {
                        if unit == 10 && section == 0 && !saw_zero {
                            1
                        } else {
                            return None;
                        }
                    }
                };
                if factor == 0 {
                    return None;
                }
                section = section.checked_add(factor.checked_mul(unit)?)?;
                last_small_unit = unit;
                prev_unit = unit;
                num_is_liang = false;
                saw_zero = false;
                had_zero_before_num = false;
            }
            '万' | '亿' => {
                let unit = if ch == '万' {
                    10_000u64
                } else {
                    100_000_000u64
                };
                if unit >= last_big_unit || saw_zero {
                    return None;
                }
                let sec = section.checked_add(num.take().unwrap_or(0))?;
                if sec == 0 {
                    return None;
                }
                total = total.checked_add(sec.checked_mul(unit)?)?;
                section = 0;
                last_small_unit = u64::MAX;
                last_big_unit = unit;
                prev_unit = unit;
                num_is_liang = false;
                had_zero_before_num = false;
            }
            _ => return None,
        }
    }
    if saw_zero {
        return None;
    }
    if num.is_some() && (num_is_liang || (prev_unit >= 100 && !had_zero_before_num)) {
        return None;
    }
    total.checked_add(section)?.checked_add(num.unwrap_or(0))
}

fn numeral_run_end(chars: &[char], start: usize) -> Option<(usize, bool)> {
    let ch = *chars.get(start)?;
    if ascii_or_fullwidth_digit(ch).is_some() {
        let mut end = start + 1;
        while end < chars.len() && ascii_or_fullwidth_digit(chars[end]).is_some() {
            end += 1;
        }
        Some((end, true))
    } else if is_cjk_numeral(ch) {
        let mut end = start + 1;
        while end < chars.len() && is_cjk_numeral(chars[end]) {
            end += 1;
        }
        Some((end, false))
    } else {
        None
    }
}

fn touches_numeric_sep(chars: &[char], start: usize, end: usize) -> bool {
    let before = start > 0 && matches!(chars[start - 1], '.' | ':' | ',' | '/' | '-' | '+');
    let after = end < chars.len() && matches!(chars[end], '.' | ':' | ',' | '/');
    before || after
}

/// Compare two normalized lexical streams in strict order, returning
/// `Some(numeral_conversions)` when identical up to proven whole-number
/// equivalence (e.g. `21` <-> `二十一`, `1951` <-> `一九五一`), or `None` on
/// any lexical, numeric, decimal, or ordering discrepancy.
fn match_lexical_streams(orig: &[char], cand: &[char]) -> Option<usize> {
    let mut i = 0usize;
    let mut j = 0usize;
    let mut conversions = 0usize;
    while i < orig.len() && j < cand.len() {
        if orig[i] == cand[j] {
            i += 1;
            j += 1;
            continue;
        }
        // Only allow skipping a mismatch when it is a proven equal whole-number
        // conversion across Arabic/fullwidth digits and CJK numerals.
        let (a_end, a_is_digit) = numeral_run_end(orig, i)?;
        let (b_end, b_is_digit) = numeral_run_end(cand, j)?;
        if a_is_digit == b_is_digit
            || touches_numeric_sep(orig, i, a_end)
            || touches_numeric_sep(cand, j, b_end)
        {
            return None;
        }
        // Allow `100万` <-> `一百万` where the shared trailing CJK big unit
        // belongs outside the digit run.
        let a_val = parse_strict_numeral(&orig[i..a_end])?;
        let mut matched_b_end = None;
        if parse_strict_numeral(&cand[j..b_end]) == Some(a_val) {
            matched_b_end = Some(b_end);
        } else if !b_is_digit
            && b_end > j + 1
            && matches!(cand[b_end - 1], '万' | '亿')
            && orig.get(a_end) == Some(&cand[b_end - 1])
            && parse_strict_numeral(&cand[j..b_end - 1]) == Some(a_val)
        {
            matched_b_end = Some(b_end - 1);
        }
        let mut matched_a_end = Some(a_end);
        if matched_b_end.is_none()
            && !a_is_digit
            && a_end > i + 1
            && matches!(orig[a_end - 1], '万' | '亿')
            && cand.get(b_end) == Some(&orig[a_end - 1])
            && parse_strict_numeral(&orig[i..a_end - 1]) == parse_strict_numeral(&cand[j..b_end])
        {
            matched_a_end = Some(a_end - 1);
            matched_b_end = Some(b_end);
        }
        let (next_i, next_j) = (matched_a_end?, matched_b_end?);
        i = next_i;
        j = next_j;
        conversions += 1;
    }
    if i == orig.len() && j == cand.len() {
        Some(conversions)
    } else {
        None
    }
}

/// Machine-readable classification for a Pass 2 recovery candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecoveryDecision {
    Accepted,
    RejectedEmpty,
    RejectedEos,
    RejectedLexicalMismatch,
    RejectedBadPunctPair,
    RejectedNoPunctGain,
    RejectedNoExcessReduction,
}

impl RecoveryDecision {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Accepted => "accepted",
            Self::RejectedEmpty => "rejected_empty",
            Self::RejectedEos => "rejected_eos",
            Self::RejectedLexicalMismatch => "rejected_lexical_mismatch",
            Self::RejectedBadPunctPair => "rejected_bad_punct_pair",
            Self::RejectedNoPunctGain => "rejected_no_punct_gain",
            Self::RejectedNoExcessReduction => "rejected_no_excess_reduction",
        }
    }
}

/// Evaluate a Pass 2 punctuation-mass candidate and return the exact gate
/// decision (first failing check wins).
pub fn classify_recovery_with_context(
    ctx: RecoveryContext<'_>,
    candidate: &str,
    cand_reached_eos: bool,
) -> RecoveryDecision {
    if ctx.orig_reached_eos && !cand_reached_eos {
        return RecoveryDecision::RejectedEos;
    }
    let orig_lex = lexical_chars(ctx.orig_text);
    let cand_lex = lexical_chars(candidate);
    if orig_lex.is_empty() || cand_lex.is_empty() {
        return RecoveryDecision::RejectedEmpty;
    }
    if match_lexical_streams(&orig_lex, &cand_lex).is_none() {
        return RecoveryDecision::RejectedLexicalMismatch;
    }
    if introduces_bad_punct_pair(ctx.orig_text, candidate) {
        return RecoveryDecision::RejectedBadPunctPair;
    }
    if active_punct_count(candidate, ctx.ja_mode) <= active_punct_count(ctx.orig_text, ctx.ja_mode)
    {
        return RecoveryDecision::RejectedNoPunctGain;
    }
    let orig_sent_excess = collapse_excess(ctx.orig_text, false);
    let cand_sent_excess = collapse_excess(candidate, false);
    let improved = if ctx.ja_mode {
        let orig_phrase_excess = collapse_excess(ctx.orig_text, true);
        let cand_phrase_excess = collapse_excess(candidate, true);
        cand_sent_excess <= orig_sent_excess
            && (cand_sent_excess < orig_sent_excess || cand_phrase_excess < orig_phrase_excess)
    } else {
        cand_sent_excess < orig_sent_excess
    };
    if improved {
        RecoveryDecision::Accepted
    } else {
        RecoveryDecision::RejectedNoExcessReduction
    }
}

/// Safety gate for replacing a collapsed Pass 1 transcript with a Pass 2
/// punctuation-mass candidate.
///
/// Enforces:
/// - EOS budget preserved (`orig_reached_eos => cand_reached_eos`);
/// - exact ordered lexical preservation (only whitespace, boundary punctuation,
///   case, valid thousands separators, and strict unambiguous Arabic <-> CJK
///   whole-number equivalence may differ);
/// - decimal/time separators (`.` / `:`) and sign/currency/percent symbols
///   preserved verbatim;
/// - no newly introduced bad adjacent punctuation pairs (including `、`);
/// - strict reduction in collapse excess (sentence excess, or phrase excess in
///   Japanese mode without worsening sentence excess).
pub fn accept_recovery_with_context(
    ctx: RecoveryContext<'_>,
    candidate: &str,
    cand_reached_eos: bool,
) -> bool {
    classify_recovery_with_context(ctx, candidate, cand_reached_eos) == RecoveryDecision::Accepted
}

/// Outcome of projecting punctuation from a rejected free Pass 2 candidate
/// onto the original Pass 1 token sequence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectionResult {
    pub tokens: Vec<u32>,
    pub text: String,
    pub proposed: usize,
    pub projected: usize,
    pub skipped: usize,
    pub ctc_labels_equal: bool,
}

fn parse_byte_fallback(tok: &str) -> Option<u8> {
    let hex = tok.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}

/// Build safe character-offset -> token-position insertion points for
/// `orig_tokens[prompt_len..body_end]`. Byte-fallback runs and multi-character
/// tokens are kept strictly atomic, and the concatenated surface must match
/// `orig_text` verbatim (after optional single leading space strip).
fn build_token_boundaries(
    tokenizer: &Tokenizer,
    body: &[u32],
    prompt_len: usize,
    orig_text: &str,
) -> Option<HashMap<usize, usize>> {
    let mut built = String::new();
    let mut raw_char_to_tok: Vec<(usize, usize)> = Vec::with_capacity(body.len());
    let mut i = 0usize;
    while i < body.len() {
        let tok_str = tokenizer.id_to_token(body[i])?;
        if let Some(first_byte) = parse_byte_fallback(&tok_str) {
            let mut bytes = vec![first_byte];
            let mut j = i + 1;
            while j < body.len() {
                let next_str = tokenizer.id_to_token(body[j])?;
                if let Some(b) = parse_byte_fallback(&next_str) {
                    bytes.push(b);
                    j += 1;
                } else {
                    break;
                }
            }
            let piece = String::from_utf8(bytes).ok()?;
            built.push_str(&piece);
            raw_char_to_tok.push((built.chars().count(), prompt_len + j));
            i = j;
        } else {
            built.push_str(&tok_str.replace('▁', " "));
            raw_char_to_tok.push((built.chars().count(), prompt_len + i + 1));
            i += 1;
        }
    }
    let stripped_lead = if built.starts_with(' ') && !orig_text.starts_with(' ') {
        1usize
    } else {
        0usize
    };
    let normalized = if stripped_lead == 1 {
        &built[1..]
    } else {
        built.as_str()
    };
    if normalized != orig_text {
        return None;
    }
    let mut map = HashMap::with_capacity(raw_char_to_tok.len());
    for (raw_end, tok_end) in raw_char_to_tok {
        if raw_end >= stripped_lead {
            map.insert(raw_end - stripped_lead, tok_end);
        }
    }
    Some(map)
}

fn indexed_lexical_chars(text: &str) -> Vec<(usize, char, usize)> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::with_capacity(chars.len());
    for (i, &ch) in chars.iter().enumerate() {
        if ch.is_whitespace() || is_thousands_sep(&chars, i) {
            continue;
        }
        let left_digit = i > 0 && ascii_or_fullwidth_digit(chars[i - 1]).is_some();
        let right_digit = i + 1 < chars.len() && ascii_or_fullwidth_digit(chars[i + 1]).is_some();
        if matches!(ch, '.' | '．' | ':' | '：' | ',' | '，' | '/' | '／')
            && left_digit
            && right_digit
        {
            let norm = match ch {
                '.' | '．' => '.',
                ':' | '：' => ':',
                ',' | '，' => ',',
                _ => '/',
            };
            out.push((i, norm, i + 1));
            continue;
        }
        if matches!(ch, '-' | '−' | '+') && right_digit {
            out.push((i, if ch == '−' { '-' } else { ch }, i + 1));
            continue;
        }
        if matches!(ch, '%' | '％' | '$' | '€' | '£' | '¥' | '￥') {
            out.push((i, if ch == '％' { '%' } else { ch }, i + 1));
            continue;
        }
        if ch.is_alphanumeric() || is_cjk_script(ch) {
            for lc in ch.to_lowercase() {
                out.push((i, lc, i + 1));
            }
        }
    }
    out
}

/// Extract normalized lexical characters from `cand_text` together with any
/// single clean boundary punctuation mark following each character.
fn extract_cand_puncts(cand_text: &str, ja_mode: bool) -> (Vec<char>, Vec<Option<char>>) {
    let indexed = indexed_lexical_chars(cand_text);
    let chars: Vec<char> = cand_text.chars().collect();
    let lex: Vec<char> = indexed.iter().map(|&(_, c, _)| c).collect();
    let mut after = vec![None; indexed.len()];
    for (idx, &(_, _, end)) in indexed.iter().enumerate() {
        let next_start = indexed
            .get(idx + 1)
            .map_or(chars.len(), |&(start, _, _)| start);
        // Multi-char Unicode lowercase expansions (e.g. `İ` -> `i` + `\u{0307}`)
        // share the same source span; skip overlapping slices rather than panicking.
        if end > next_start {
            continue;
        }
        let mut marks = chars[end..next_start]
            .iter()
            .copied()
            .filter(|&c| is_clause_punct(c) || (ja_mode && c == '、'));
        if let Some(first) = marks.next()
            && marks.next().is_none()
        {
            after[idx] = Some(first);
        }
    }
    (lex, after)
}

/// Ordered Levenshtein alignment mapping each `orig` lexical index to its
/// matched `cand` index (when part of an exact character match) and returning
/// the total number of matched positions.
fn align_lexical_indices(orig: &[char], cand: &[char]) -> (Vec<Option<usize>>, usize) {
    let n = orig.len();
    let m = cand.len();
    let stride = m + 1;
    let mut dp = vec![0u32; (n + 1) * stride];
    let mut op = vec![0u8; (n + 1) * stride];
    for i in 1..=n {
        dp[i * stride] = i as u32;
        op[i * stride] = 2;
    }
    for j in 1..=m {
        dp[j] = j as u32;
        op[j] = 3;
    }
    for i in 1..=n {
        for j in 1..=m {
            let idx = i * stride + j;
            if orig[i - 1] == cand[j - 1] {
                dp[idx] = dp[(i - 1) * stride + (j - 1)];
                op[idx] = 0;
            } else {
                let sub = dp[(i - 1) * stride + (j - 1)] + 1;
                let del = dp[(i - 1) * stride + j] + 1;
                let ins = dp[i * stride + (j - 1)] + 1;
                if sub <= del && sub <= ins {
                    dp[idx] = sub;
                    op[idx] = 1;
                } else if del <= ins {
                    dp[idx] = del;
                    op[idx] = 2;
                } else {
                    dp[idx] = ins;
                    op[idx] = 3;
                }
            }
        }
    }
    let mut map = vec![None; n];
    let mut matched = 0usize;
    let (mut i, mut j) = (n, m);
    while i > 0 || j > 0 {
        match op[i * stride + j] {
            0 => {
                map[i - 1] = Some(j - 1);
                matched += 1;
                i -= 1;
                j -= 1;
            }
            1 => {
                i -= 1;
                j -= 1;
            }
            2 => i -= 1,
            _ => j -= 1,
        }
    }
    (map, matched)
}

fn is_sentence_end_punct(ch: char) -> bool {
    matches!(ch, '.' | '?' | '!' | '。' | '？' | '！')
}

fn is_ascii_word_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric()
}

fn is_unsafe_interior_gap(orig_chars: &[char], prev_end: usize, next_start: usize) -> bool {
    if prev_end > next_start {
        return true;
    }
    if orig_chars[prev_end..next_start]
        .iter()
        .any(|&c| !c.is_whitespace())
    {
        return true;
    }
    if prev_end == next_start && prev_end > 0 && next_start < orig_chars.len() {
        let p = orig_chars[prev_end - 1];
        let n = orig_chars[next_start];
        if is_ascii_word_char(p) && is_ascii_word_char(n) {
            return true;
        }
        let is_num_sep = |c| matches!(c, '.' | '．' | ',' | '，' | ':' | '：' | '/' | '／');
        let is_currency_or_sign = |c| matches!(c, '$' | '€' | '£' | '¥' | '￥' | '-' | '−' | '+');
        let is_percent = |c| matches!(c, '%' | '％');
        let p_digit = ascii_or_fullwidth_digit(p).is_some();
        let n_digit = ascii_or_fullwidth_digit(n).is_some();
        if (p_digit || is_num_sep(p)) && (n_digit || is_num_sep(n)) {
            return true;
        }
        // Protect currency/sign prefixes (`$100`, `-5`) and percent suffixes (`100%`).
        if (is_currency_or_sign(p) && n_digit) || (p_digit && is_percent(n)) {
            return true;
        }
        if p == '@' || n == '@' {
            return true;
        }
    }
    false
}

fn anchor_ok_for_interior(
    orig_to_cand: &[Option<usize>],
    orig_chars: &[char],
    orig_indexed: &[(usize, char, usize)],
    boundary: usize,
    j_prev: usize,
) -> bool {
    let n = orig_to_cand.len();
    // Require exact contiguous match across >= 3 chars on each side (or all
    // available chars >= 2 when right at the chunk start/end).
    let left_req = boundary.min(3);
    let right_req = (n - boundary).min(3);
    if left_req < 2 || right_req < 2 {
        return false;
    }
    for k in 1..=left_req {
        if j_prev + 1 < k || orig_to_cand[boundary - k] != Some(j_prev + 1 - k) {
            return false;
        }
    }
    for k in 0..right_req {
        if orig_to_cand[boundary + k] != Some(j_prev + 1 + k) {
            return false;
        }
    }
    // For ASCII/Latin words, extend matching through the full adjacent words so
    // we never project across a half-matched word.
    let mut li = boundary - 1;
    while li > 0
        && orig_indexed[li].0 == orig_indexed[li - 1].2
        && is_ascii_word_char(orig_chars[orig_indexed[li].0])
        && is_ascii_word_char(orig_chars[orig_indexed[li - 1].0])
    {
        li -= 1;
        let Some(expected) = (j_prev + 1).checked_sub(boundary - li) else {
            return false;
        };
        if orig_to_cand[li] != Some(expected) {
            return false;
        }
    }
    let mut ri = boundary;
    while ri + 1 < n
        && orig_indexed[ri + 1].0 == orig_indexed[ri].2
        && is_ascii_word_char(orig_chars[orig_indexed[ri].0])
        && is_ascii_word_char(orig_chars[orig_indexed[ri + 1].0])
    {
        ri += 1;
        let expected = j_prev + 1 + (ri - boundary);
        if orig_to_cand[ri] != Some(expected) {
            return false;
        }
    }
    true
}

/// Project safe boundary punctuation from a rejected free Pass 2 candidate
/// onto the original Pass 1 token sequence without modifying, substituting, or
/// deleting any original token.
///
/// Returns `Some` only if every invariant holds:
/// - EOS preserved on Pass 2 when Pass 1 reached EOS;
/// - overall lexical alignment match ratio `>= 85%`;
/// - each projected mark is a bare (non-`▁`-prefixed) single token inserted at
///   a real atomic token boundary (never splitting merged or byte-fallback
///   tokens), flanked by matching lexical anchors;
/// - removing inserted token IDs yields `orig_tokens` verbatim, and the
///   decoded text matches `orig_text` with only those exact marks spliced in;
/// - zero newly introduced bad adjacent punctuation pairs;
/// - strict reduction in collapse excess;
/// - ordered CTC alignment labels are identical.
#[allow(clippy::too_many_arguments)]
pub fn project_punctuation(
    punct: &PunctuationSet,
    tokenizers: &crate::tokenizer::Tokenizers,
    prompt_len: usize,
    orig_tokens: &[u32],
    orig_text: &str,
    cand_text: &str,
    cand_reached_eos: bool,
    eos_token_id: u32,
    max_total_tokens: usize,
    language: Option<Language>,
    ja_mode: bool,
) -> Option<ProjectionResult> {
    let orig_reached_eos = orig_tokens.last().copied() == Some(eos_token_id);
    if (orig_reached_eos && !cand_reached_eos) || orig_tokens.len() < prompt_len {
        return None;
    }
    let body_end = if orig_reached_eos {
        orig_tokens.len() - 1
    } else {
        orig_tokens.len()
    };
    let char_to_tok = build_token_boundaries(
        &tokenizers.main,
        &orig_tokens[prompt_len..body_end],
        prompt_len,
        orig_text,
    )?;

    let orig_chars: Vec<char> = orig_text.chars().collect();
    let orig_indexed = indexed_lexical_chars(orig_text);
    let orig_lex: Vec<char> = orig_indexed.iter().map(|&(_, c, _)| c).collect();
    let (cand_lex, cand_after) = extract_cand_puncts(cand_text, ja_mode);
    if orig_lex.is_empty() || cand_lex.is_empty() {
        return None;
    }
    let (orig_to_cand, matched) = align_lexical_indices(&orig_lex, &cand_lex);
    if matched * 100 < orig_lex.len().max(cand_lex.len()) * 85 {
        return None;
    }

    let mut proposed = 0usize;
    let mut skipped = 0usize;
    // (tok_pos in orig_tokens, orig_char_offset, surface_char, bare_tok_id)
    let mut insertions: Vec<(usize, usize, char, u32)> = Vec::new();
    let mut budget_left = max_total_tokens.saturating_sub(orig_tokens.len());

    // Interior boundaries.
    for i in 1..orig_lex.len() {
        let Some(j_prev) = orig_to_cand[i - 1] else {
            continue;
        };
        let Some(mark) = cand_after[j_prev] else {
            continue;
        };
        proposed += 1;
        if budget_left == 0 || orig_to_cand[i] != Some(j_prev + 1) {
            skipped += 1;
            continue;
        }
        let prev_end = orig_indexed[i - 1].2;
        let next_start = orig_indexed[i].0;
        if is_unsafe_interior_gap(&orig_chars, prev_end, next_start) {
            skipped += 1;
            continue;
        }
        if !anchor_ok_for_interior(&orig_to_cand, &orig_chars, &orig_indexed, i, j_prev) {
            skipped += 1;
            continue;
        }
        // Keep English sentence starts capitalized: skip `.`/`?`/`!` before lowercase ASCII.
        if is_sentence_end_punct(mark)
            && orig_chars
                .get(next_start)
                .is_some_and(char::is_ascii_lowercase)
        {
            skipped += 1;
            continue;
        }
        let Some(&tok_pos) = char_to_tok.get(&prev_end) else {
            skipped += 1;
            continue;
        };
        let Some((surf_ch, tok_id)) = punct.bare_punct_for(mark, ja_mode) else {
            skipped += 1;
            continue;
        };
        insertions.push((tok_pos, prev_end, surf_ch, tok_id));
        budget_left -= 1;
    }

    // Terminal sentence punctuation right before EOS / end of chunk.
    let last_i = orig_lex.len() - 1;
    if let Some(last_j) = orig_to_cand[last_i]
        && last_j + 1 == cand_lex.len()
        && let Some(mark) = cand_after[last_j]
    {
        proposed += 1;
        let last_end = orig_indexed[last_i].2;
        let tail_clean = !orig_chars[last_end..].iter().any(|&c| is_safety_punct(c));
        let tail_anchor_ok = orig_lex.len() >= 3
            && (1..=3).all(|k| {
                last_j + 1 >= k && orig_to_cand[orig_lex.len() - k] == Some(last_j + 1 - k)
            });
        if budget_left > 0
            && is_sentence_end_punct(mark)
            && tail_clean
            && tail_anchor_ok
            && orig_chars[last_end..].iter().all(|c| c.is_whitespace())
            && let Some((surf_ch, tok_id)) = punct.bare_punct_for(mark, ja_mode)
        {
            insertions.push((body_end, last_end, surf_ch, tok_id));
        } else {
            skipped += 1;
        }
    }

    if insertions.is_empty() {
        return None;
    }
    insertions.sort_by_key(|&(tok_pos, char_pos, _, _)| (tok_pos, char_pos));

    // Splice bare punctuation tokens into a copy of `orig_tokens` and verify
    // the exact subsequence invariant.
    let mut projected_tokens = Vec::with_capacity(orig_tokens.len() + insertions.len());
    let mut inserted_indices = Vec::with_capacity(insertions.len());
    let mut orig_cursor = 0usize;
    for &(tok_pos, _, _, tok_id) in &insertions {
        projected_tokens.extend_from_slice(&orig_tokens[orig_cursor..tok_pos]);
        inserted_indices.push(projected_tokens.len());
        projected_tokens.push(tok_id);
        orig_cursor = tok_pos;
    }
    projected_tokens.extend_from_slice(&orig_tokens[orig_cursor..]);

    let mut stripped_tokens = Vec::with_capacity(orig_tokens.len());
    let mut ins_iter = inserted_indices.iter().copied().peekable();
    for (idx, &tok) in projected_tokens.iter().enumerate() {
        if ins_iter.peek() == Some(&idx) {
            ins_iter.next();
        } else {
            stripped_tokens.push(tok);
        }
    }
    if stripped_tokens != orig_tokens {
        return None;
    }

    let projected_text = tokenizers.decode(&projected_tokens, true).ok()?;
    let mut expected_text = String::with_capacity(orig_text.len() + insertions.len() * 3);
    let mut char_cursor = 0usize;
    for &(_, char_pos, surf_ch, _) in &insertions {
        for &c in &orig_chars[char_cursor..char_pos] {
            expected_text.push(c);
        }
        expected_text.push(surf_ch);
        char_cursor = char_pos;
    }
    for &c in &orig_chars[char_cursor..] {
        expected_text.push(c);
    }
    if projected_text != expected_text {
        return None;
    }

    if introduces_bad_punct_pair(orig_text, &projected_text) {
        return None;
    }
    if active_punct_count(&projected_text, ja_mode) <= active_punct_count(orig_text, ja_mode) {
        return None;
    }
    let orig_sent_excess = collapse_excess(orig_text, false);
    let cand_sent_excess = collapse_excess(&projected_text, false);
    let improved = if ja_mode {
        let orig_phrase_excess = collapse_excess(orig_text, true);
        let cand_phrase_excess = collapse_excess(&projected_text, true);
        cand_sent_excess <= orig_sent_excess
            && (cand_sent_excess < orig_sent_excess || cand_phrase_excess < orig_phrase_excess)
    } else {
        cand_sent_excess < orig_sent_excess
    };
    if !improved {
        return None;
    }

    let no_space = language.is_some_and(Language::is_no_space)
        || (language.is_none() && crate::tokenizer::is_chinese_or_japanese_script(orig_text));
    let orig_labels: Vec<u32> = tokenizers
        .map_to_ctc_labels(orig_text, no_space)
        .ok()?
        .into_iter()
        .flat_map(|(_, labels)| labels)
        .collect();
    let proj_labels: Vec<u32> = tokenizers
        .map_to_ctc_labels(&projected_text, no_space)
        .ok()?
        .into_iter()
        .flat_map(|(_, labels)| labels)
        .collect();
    let ctc_labels_equal = orig_labels == proj_labels;
    if !ctc_labels_equal {
        return None;
    }

    Some(ProjectionResult {
        tokens: projected_tokens,
        text: projected_text,
        proposed,
        projected: insertions.len(),
        skipped,
        ctc_labels_equal,
    })
}

/// Convenience wrapper for tests/callers with sentence-boundary defaults and
/// EOS assumed reached on both passes.
pub fn accept_recovery(original: &str, candidate: &str) -> bool {
    accept_recovery_with_context(
        RecoveryContext {
            orig_text: original,
            orig_reached_eos: true,
            ja_mode: false,
        },
        candidate,
        true,
    )
}

/// Rank an accepted candidate against `current_best` using threshold-normalized
/// collapse excess, worst normalized run, and numeral-conversion count (ties
/// keep the less aggressive existing candidate).
pub fn is_better_recovery_with_context(
    ctx: RecoveryContext<'_>,
    current_best: &str,
    candidate: &str,
) -> bool {
    let cur_cleared = collapse_excess(current_best, ctx.ja_mode) == 0;
    let cand_cleared = collapse_excess(candidate, ctx.ja_mode) == 0;
    if cur_cleared != cand_cleared {
        return cand_cleared;
    }
    let cur_active = collapse_excess(current_best, ctx.ja_mode);
    let cand_active = collapse_excess(candidate, ctx.ja_mode);
    if cur_active != cand_active {
        return cand_active < cur_active;
    }
    let cur_sent = collapse_excess(current_best, false);
    let cand_sent = collapse_excess(candidate, false);
    if cur_sent != cand_sent {
        return cand_sent < cur_sent;
    }
    let cur_worst = normalized_worst_run(current_best, ctx.ja_mode);
    let cand_worst = normalized_worst_run(candidate, ctx.ja_mode);
    if cur_worst != cand_worst {
        return cand_worst < cur_worst;
    }
    let orig_lex = lexical_chars(ctx.orig_text);
    let cur_conv =
        match_lexical_streams(&orig_lex, &lexical_chars(current_best)).unwrap_or(usize::MAX);
    let cand_conv =
        match_lexical_streams(&orig_lex, &lexical_chars(candidate)).unwrap_or(usize::MAX);
    if cur_conv != cand_conv {
        return cand_conv < cur_conv;
    }
    false
}

/// Convenience wrapper for tests/callers with sentence-boundary defaults.
pub fn is_better_recovery(current_best: &str, candidate: &str) -> bool {
    is_better_recovery_with_context(
        RecoveryContext {
            orig_text: current_best,
            orig_reached_eos: true,
            ja_mode: false,
        },
        current_best,
        candidate,
    )
}

/// Shared CPU/GPU scalar reference for selecting the next token under
/// punctuation-mass decoding (mirrors `src/shaders/argmax_step.wgsl`; CPU
/// accumulates exponentials in `f64`, GPU in `f32`).
pub fn masked_argmax_punct_mass(
    row: &[f32],
    banned: &[u32],
    punct: PunctMassParams<'_>,
    eos: u32,
) -> u32 {
    let punct_ids = &punct.ids[..punct.ids.len().min(MAX_PUNCT_IDS)];
    if punct_ids.is_empty() {
        return crate::cpu_decoder::masked_argmax(row, banned, eos);
    }
    let mut best_word = u32::MAX;
    let mut best_word_val = f32::NEG_INFINITY;
    for (idx, &val) in row.iter().enumerate() {
        let id = idx as u32;
        if banned.contains(&id) || punct_ids.contains(&id) {
            continue;
        }
        if val > best_word_val || (val == best_word_val && id < best_word) {
            best_word_val = val;
            best_word = id;
        }
    }
    let mut best_punct = u32::MAX;
    let mut best_punct_val = f32::NEG_INFINITY;
    for &pid in punct_ids {
        let idx = pid as usize;
        if idx >= row.len() || banned.contains(&pid) {
            continue;
        }
        let val = row[idx];
        if val > best_punct_val || (val == best_punct_val && pid < best_punct) {
            best_punct_val = val;
            best_punct = pid;
        }
    }
    if best_punct != u32::MAX {
        if best_word == u32::MAX {
            return best_punct;
        }
        let mut sum_exp = 0.0f64;
        for &pid in punct_ids {
            let idx = pid as usize;
            if idx < row.len() && !banned.contains(&pid) {
                sum_exp += ((row[idx] - best_punct_val) as f64).exp();
            }
        }
        let punct_lse = best_punct_val + (sum_exp.ln() as f32);
        let punct_beats_word = best_punct_val > best_word_val
            || (best_punct_val == best_word_val && best_punct < best_word)
            || punct_lse >= best_word_val + punct.margin;
        if punct_beats_word {
            return best_punct;
        }
    }
    if best_word == u32::MAX {
        eos
    } else {
        best_word
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_cjk_and_word_collapses_ignoring_enumeration_marks() {
        let list_wall = format!("{}、{}", "政".repeat(35), "民".repeat(30));
        assert!(is_punctuation_collapsed(&list_wall));
        assert_eq!(max_zero_punct_run(&list_wall), (65, 0));

        let ok_zh = "整个伊朗石油国有化运动就是在摩萨台的领导下才变得如此激进的。是他将学生、教师、农民、工人、共产党、小商贩结合到了一起,组成了民族阵线。";
        assert!(!is_punctuation_collapsed(ok_zh));

        let long_en = vec!["word"; 46].join(" ");
        let ok_en = vec!["word"; 16].join(" ");
        assert!(is_punctuation_collapsed(&long_en));
        assert!(!is_punctuation_collapsed(&ok_en));

        assert!(!is_punctuation_collapsed("はい。なるほど。"));
    }

    #[test]
    fn ja_comma_detection_handles_explicit_lang_numbers_and_middle_dot() {
        let set = PunctuationSet {
            pnc_token_id: Some(5),
            ids: vec![13784, 13859],
            ja_comma_ids: vec![13895],
            bare_punct: HashMap::from([(',', 13784), ('。', 13859)]),
            ja_bare_comma_id: Some(13895),
        };
        assert!(set.prompt_requests_punctuation(&[13764, 7, 4, 5, 221, 50]));
        assert!(!set.prompt_requests_punctuation(&[13764, 7, 4, 6, 221, 50]));

        // Explicit language wins.
        assert!(set.uses_ja_comma(Some(Language::Ja), "漢字だけ"));
        assert!(!set.uses_ja_comma(Some(Language::Zh), "これって、なるほど"));

        // Auto-detect honors strict thousands separators and excludes middle dots.
        assert!(set.uses_ja_comma(None, "これは1,000円です"));
        assert!(set.uses_ja_comma(None, "これは1，000円です"));
        assert!(!set.uses_ja_comma(None, "これは1,2です"));
        assert!(!set.uses_ja_comma(None, "阿尔伯特・爱因斯坦和学生、教师"));
        assert!(!set.uses_ja_comma(None, "这是の特例"));
        assert!(!set.uses_ja_comma(None, "hello, world なるほど"));

        let mut buf = Vec::new();
        assert_eq!(
            set.params_for_mode(true, 0.55, &mut buf).ids,
            &[13784, 13859, 13895]
        );
        assert_eq!(
            set.params_for_mode(false, 0.55, &mut buf).ids,
            &[13784, 13859]
        );
    }

    #[test]
    fn rejects_observed_japanese_lexical_drifts_reordering_and_number_loss() {
        // Real Codex catch A: dropped `21です` and `若っ妹より下だ`.
        let ja_age_orig = "笑顔はねみんなこっちも笑顔になるしクイーンの人結構まがいけど逆に笑って笑わせよう頑張ります何か妹ちゃんみたいかわいいかわいいもう結構大丈夫21ですえっえっえっえっ若っ妹より下だえっかわいいもうかわいいかわいくないめっちゃかわいいですかわいい反応かわいいね";
        let ja_age_bad = "笑顔はねみんなこっちも笑顔になるしクイーンの人結構まがいけど、逆に笑って笑わせよう頑張ります何か妹ちゃんみたいかわいいかわいいもう結構大丈夫?えっ!?えっ!?えっ!?えっ!えっ!?えっ!?かわいいもうかわいいかわいくない?めっちゃかわいいですかわいい反応かわいいね";
        assert!(!accept_recovery_with_context(
            RecoveryContext {
                orig_text: ja_age_orig,
                orig_reached_eos: true,
                ja_mode: true,
            },
            ja_age_bad,
            true,
        ));

        // Real Codex catch B: hallucinated `私のブランドなんですけど`.
        let brand_orig = format!(
            "{}お友達が好きで買ってますウィズっていうブランドのリュックです。",
            "あ".repeat(65)
        );
        let brand_bad = format!(
            "{}お友達が好きで買ってます。私のブランドなんですけど。ウィズっていうブランドのリュックです。",
            "あ".repeat(65)
        );
        assert!(!accept_recovery_with_context(
            RecoveryContext {
                orig_text: &brand_orig,
                orig_reached_eos: true,
                ja_mode: true,
            },
            &brand_bad,
            true,
        ));

        // Real Codex catch C: dropped `なんだろう`.
        let drop_orig = "緊張?何が緊張?ギリギリまでほぐそう。なんかもう立ってこうやっぱりブワーってこう圧倒されるから、あとは圧迫がこうなんだろう。語彙力がないから本当に。";
        let drop_bad = "緊張?何が緊張?ギリギリまでほぐそう。なんかもう立ってこう、やっぱりブワーってこう圧倒されるから、あとは圧迫がこう、語彙力がないから、本当に。";
        assert!(!accept_recovery_with_context(
            RecoveryContext {
                orig_text: drop_orig,
                orig_reached_eos: true,
                ja_mode: true,
            },
            drop_bad,
            true,
        ));

        // Reordered content (both multi-hunk and adjacent) must be rejected.
        let reorder_orig = format!("甲方支付乙方一百万元{}", "稳".repeat(60));
        let reorder_bad = format!("乙方支付甲方一百万元,{}", "稳".repeat(60));
        assert!(!accept_recovery(&reorder_orig, &reorder_bad));
        let adj_swap_orig = format!("甲乙{}", "稳".repeat(65));
        let adj_swap_bad = format!("乙甲,{}", "稳".repeat(65));
        assert!(!accept_recovery(&adj_swap_orig, &adj_swap_bad));

        // Any 1-4 char lexical change (V3 Japanese hunks) must be rejected.
        let pad = "あ".repeat(65);
        for (a, b) in [
            ("わかりそうです確かに", "わかりそうじゃないですか。"),
            ("行かないってこと", "行かない?"),
            ("表でやりました", "表でやったやりました"),
            ("私服は一体?", "私服は?"),
        ] {
            let orig = format!("{pad}{a}");
            let cand = format!("{pad}、{b}");
            assert!(
                !accept_recovery_with_context(
                    RecoveryContext {
                        orig_text: &orig,
                        orig_reached_eos: true,
                        ja_mode: true,
                    },
                    &cand,
                    true,
                ),
                "should reject lexical edit {a:?} -> {b:?}"
            );
        }

        // Numeric changes (ASCII, CJK-only, fullwidth, decimal, percent, time)
        // must all be rejected.
        let num_orig = format!("合同金额为1951万元{}", "稳".repeat(100));
        assert!(!accept_recovery(
            &num_orig,
            &format!("合同金额为1952万元,{}", "稳".repeat(100))
        ));
        assert!(!accept_recovery(
            &num_orig,
            &format!("合同金额为一九五二万元,{}", "稳".repeat(100))
        ));
        assert!(accept_recovery(
            &num_orig,
            &format!("合同金额为一九五一万元,{}", "稳".repeat(100))
        ));
        for (a, b) in [
            ("二十一万元", "二十二万元"),
            ("一九五一年", "一九五二年"),
            ("２１歳", "２２歳"),
            ("三个人", "两个人"),
            ("3.14", "314"),
            ("3,14", "314"),
            ("3，14", "314"),
            ("1,2", "12"),
            ("1/2", "12"),
            ("1／2", "12"),
            ("2025/06/15", "20250615"),
            ("1.25", "12.5"),
            ("12:30", "1230"),
            ("50%", "50"),
        ] {
            let o = format!("数值{a}{}", "稳".repeat(80));
            let c = format!("数值{b},{}", "稳".repeat(80));
            assert!(!accept_recovery(&o, &c), "should reject {a:?} -> {b:?}");
        }

        // Ambiguous or malformed CJK numerals must not parse as equivalent.
        for bad in [
            "一百二",
            "一千二",
            "一万二",
            "十十",
            "十百",
            "两三",
            "一百零",
        ] {
            let chars: Vec<char> = bad.chars().collect();
            assert_eq!(parse_strict_numeral(&chars), None, "should reject {bad:?}");
        }
        assert_eq!(parse_strict_numeral(&['一', '百', '零', '二']), Some(102));
        assert_eq!(parse_strict_numeral(&['一', '千', '零', '二']), Some(1002));
        assert_eq!(parse_strict_numeral(&['二', '十', '一']), Some(21));
        assert_eq!(parse_strict_numeral(&['二', '〇', '二', '四']), Some(2024));
        assert_eq!(parse_strict_numeral(&['２', '１']), Some(21));

        // Short tail truncation (>= 3 chars) must be rejected even when < 10%.
        let tail_orig = format!("{}最后的三个字", "稳".repeat(80));
        let tail_bad = format!("{},最后的", "稳".repeat(80));
        assert!(!accept_recovery(&tail_orig, &tail_bad));

        // Exhausting token budget when Pass 1 reached EOS must be rejected.
        let ok_orig = "整个伊朗石油国有化运动就是在摩萨台的领导下才变得如此激进的是他将学生、教师、农民、工人、共产党、小商贩结合到了一起组成了民族阵线";
        let ok_good = "整个伊朗石油国有化运动就是在摩萨台的领导下才变得如此激进的。是他将学生、教师、农民、工人、共产党、小商贩结合到了一起,组成了民族阵线。";
        assert!(!accept_recovery_with_context(
            RecoveryContext {
                orig_text: ok_orig,
                orig_reached_eos: true,
                ja_mode: false,
            },
            ok_good,
            false,
        ));
    }

    #[test]
    fn accepts_clean_recoveries_and_cjk_numeral_equivalence() {
        let orig = "整个伊朗石油国有化运动就是在摩萨台的领导下才变得如此激进的是他将学生教师农民工人共产党小商贩结合到了一起组成了民族阵线这些人政见各异阶级不同";
        let good = "整个伊朗石油国有化运动就是在摩萨台的领导下才变得如此激进的。是他将学生、教师、农民、工人、共产党、小商贩结合到了一起,组成了民族阵线。这些人政见各异、阶级不同。";
        assert!(accept_recovery(orig, good));
        assert!(is_better_recovery(orig, good));

        // `21` <-> `二十一`, `100万` <-> `一百万`, `1,000` / `1，000` <-> `1000` pass.
        let m_orig = "去提醒我督促我激励我和陪伴我那样我可能走得会更顺利一些更快速一些更快乐一些所以如果你看到我主页几百个视频不知道该从哪儿入手的话杂乱无章的那就从这套训练计划开始吧什么都不用想跟着计划一天一天去做就好在最开始的时候先给自己拍一张照片等21天结束以后再拍一张";
        let m_good = "去提醒我督促我激励我和陪伴我,那样我可能走得会更顺利一些,更快速一些,更快乐一些。所以,如果你看到我主页几百个视频,不知道该从哪儿入手的话,杂乱无章的,那就从这套训练计划开始吧。什么都不用想,跟着计划一天一天去做就好。在最开始的时候,先给自己拍一张照片,等二十一天结束以后再拍一张。";
        assert!(accept_recovery(m_orig, m_good));
        let num_100w = format!("金额为100万元{}", "稳".repeat(80));
        assert!(accept_recovery(
            &num_100w,
            &format!("金额为一百万元,{}", "稳".repeat(80))
        ));
        let num_sep = format!("金额为1,000元{}", "稳".repeat(80));
        assert!(accept_recovery(
            &num_sep,
            &format!("金额为1000元,{},{}", "稳".repeat(40), "稳".repeat(40))
        ));
        let num_fw_sep = format!("金额为1，000元{}", "稳".repeat(80));
        assert!(accept_recovery(
            &num_fw_sep,
            &format!("金额为1000元,{},{}", "稳".repeat(40), "稳".repeat(40))
        ));

        // Even a single homophone substitution (`走得` -> `走的`) must be rejected.
        assert!(!accept_recovery(m_orig, &m_good.replace("走得", "走的")));

        // Punctuation added outside the collapsed span must be rejected.
        let fake_orig = format!("{}。好吧", "政".repeat(80));
        let fake_cand = format!("{}。好吧。", "政".repeat(80));
        assert!(!accept_recovery(&fake_orig, &fake_cand));
    }

    #[test]
    fn adjacent_punctuation_checks_include_ja_comma_and_normalize_fullwidth() {
        let base = "あ".repeat(65);
        for bad_seq in [
            "、、", "、。", "。、", "、!", "?、", "、 。", "?？", "!！", "。。", ",。",
        ] {
            let orig = format!("{base}終わり");
            let cand = format!("{base}{bad_seq}終わり");
            assert!(
                !accept_recovery_with_context(
                    RecoveryContext {
                        orig_text: &orig,
                        orig_reached_eos: true,
                        ja_mode: true,
                    },
                    &cand,
                    true,
                ),
                "should reject bad pair {bad_seq:?}"
            );
        }

        // Legitimate `!?` and `?!` remain allowed.
        let orig = format!("{}大丈夫ですか本当に", "あ".repeat(65));
        let cand = format!("{}、大丈夫ですか!?本当に。", "あ".repeat(65));
        assert!(accept_recovery_with_context(
            RecoveryContext {
                orig_text: &orig,
                orig_reached_eos: true,
                ja_mode: true,
            },
            &cand,
            true,
        ));
    }

    #[test]
    fn ranking_uses_threshold_normalized_excess() {
        let orig = "a".repeat(20);
        let cjk_ok = "政".repeat(55); // healthy (< 60)
        let en_bad = vec!["word"; 50].join(" "); // collapsed (>= 45)
        assert!(is_better_recovery_with_context(
            RecoveryContext {
                orig_text: &orig,
                orig_reached_eos: true,
                ja_mode: false,
            },
            &en_bad,
            &cjk_ok,
        ));
    }

    #[test]
    fn punct_mass_combines_split_comma_and_period_probability_and_clamps_ids() {
        let mut row = vec![-20.0f32; 64];
        row[10] = 16.74;
        row[20] = 16.02;
        row[21] = 16.02;
        let punct = [20u32, 21u32];
        assert_eq!(
            masked_argmax_punct_mass(
                &row,
                &[],
                PunctMassParams {
                    ids: &punct,
                    margin: 1.0f32.ln(),
                },
                3
            ),
            10
        );
        assert_eq!(
            masked_argmax_punct_mass(
                &row,
                &[],
                PunctMassParams {
                    ids: &punct,
                    margin: 0.85f32.ln(),
                },
                3
            ),
            20
        );
        assert_eq!(
            masked_argmax_punct_mass(
                &row,
                &[20],
                PunctMassParams {
                    ids: &punct,
                    margin: 0.85f32.ln(),
                },
                3
            ),
            10
        );

        // Out-of-range and >32 IDs clamp safely without panicking.
        let mut big_ids: Vec<u32> = (100..140).collect();
        big_ids[0] = 20;
        assert_eq!(
            masked_argmax_punct_mass(
                &row,
                &[],
                PunctMassParams {
                    ids: &big_ids,
                    margin: 0.0,
                },
                3
            ),
            10
        );
    }

    #[test]
    fn projection_recovers_zh_shaah_keeping_byte_fallback_and_exact_tokens() {
        let dir = crate::config::tests::two_b_dir();
        if !crate::config::is_checkpoint_dir(&dir) {
            eprintln!("skipping: 2B checkpoint missing");
            return;
        }
        let tokenizers = crate::tokenizer::Tokenizers::load(&dir).unwrap();
        let set = PunctuationSet::from_tokenizer(&tokenizers.main);

        // Bare punctuation tokens must never carry SentencePiece `▁` prefix.
        for (&ch, &id) in &set.bare_punct {
            let tok = tokenizers.main.id_to_token(id).unwrap();
            assert!(
                !tok.starts_with('▁'),
                "bare punct {ch:?} got sp token {tok:?}"
            );
        }
        if let Some(id) = set.ja_bare_comma_id {
            let tok = tokenizers.main.id_to_token(id).unwrap();
            assert_eq!(tok, "、");
        }

        let orig_text = "整个伊朗石油国有化运动就是在摩萨台的领导下才变得如此激进的是他将学生、教师、农民、工人、共产党、小商贩结合到了一起组成了民族阵线这些人政见各异阶级不同只是在石油国有化这款大旗下他们围绕着摩萨台团结了起来所以想要扭转局势唯一的破局办法就是让摩萨台下台在过去当英国想搞垮某个伊朗政客时方法非常简单直接派军队去抓就是了然而1951年的戴英显然不再是当年的大英帝国";
        let cand_text = "整个伊朗石油国有化运动就是在摩萨台的领导下才变得如此激进的。是他将学生、教师、农民、工人、共产党、小商贩结合到了一起,组成了民族阵线。这些人政见各异、阶级不同,只是在石油国有化这款大旗下,他们围绕着摩萨台团结了起来。所以,想要扭转局势,唯一的破局办法就是让摩萨台下台。在过去,当英国想搞垮某个伊朗政客时,方法非常简单,直接派军队去抓就是了。然而,1951年的大英显然不再是当年的大英帝国。";

        // Confirm V4 strict gate still rejects `戴英 -> 大英`.
        assert_eq!(
            classify_recovery_with_context(
                RecoveryContext {
                    orig_text,
                    orig_reached_eos: true,
                    ja_mode: false,
                },
                cand_text,
                true,
            ),
            RecoveryDecision::RejectedLexicalMismatch
        );

        let prompt = vec![13764u32, 7, 4, 5, 221, 50];
        let body_ids = tokenizers
            .main
            .encode(orig_text, false)
            .unwrap()
            .get_ids()
            .to_vec();
        let eos = 3u32;
        let mut orig_tokens = prompt.clone();
        orig_tokens.extend_from_slice(&body_ids);
        orig_tokens.push(eos);
        let decoded_orig = tokenizers.decode(&orig_tokens, true).unwrap();
        assert_eq!(decoded_orig, orig_text);

        let proj = project_punctuation(
            &set,
            &tokenizers,
            prompt.len(),
            &orig_tokens,
            &decoded_orig,
            cand_text,
            true,
            eos,
            512,
            Some(Language::Zh),
            false,
        )
        .expect("projection must recover zh_shaah without changing 戴英");
        assert!(proj.text.contains("戴英"));
        assert!(proj.text.contains("1951"));
        assert!(proj.ctc_labels_equal);
        assert!(!is_punctuation_collapsed(&proj.text));
        assert!(proj.projected >= 4);

        // Truncated Pass 2 must be rejected.
        assert!(
            project_punctuation(
                &set,
                &tokenizers,
                prompt.len(),
                &orig_tokens,
                &decoded_orig,
                cand_text,
                false,
                eos,
                512,
                Some(Language::Zh),
                false,
            )
            .is_none()
        );

        // Exhausted token budget returns None rather than truncating.
        assert!(
            project_punctuation(
                &set,
                &tokenizers,
                prompt.len(),
                &orig_tokens,
                &decoded_orig,
                cand_text,
                true,
                eos,
                orig_tokens.len(),
                Some(Language::Zh),
                false,
            )
            .is_none()
        );

        // Wildly mismatched candidate (< 85% match) must be rejected.
        assert!(
            project_punctuation(
                &set,
                &tokenizers,
                prompt.len(),
                &orig_tokens,
                &decoded_orig,
                "完全不同的句子,没有任何关系。",
                true,
                eos,
                512,
                Some(Language::Zh),
                false,
            )
            .is_none()
        );

        // English capitalization guard: skip `.` before lowercase `the`, allow `,`.
        let en_orig = format!(
            "{} and then the speaker paused briefly before continuing with another thought about the market",
            "word ".repeat(40).trim()
        );
        let en_cand = en_orig
            .replace("and then the", "and then. the")
            .replace("briefly before", "briefly, before");
        let en_body = tokenizers
            .main
            .encode(en_orig.as_str(), false)
            .unwrap()
            .get_ids()
            .to_vec();
        let mut en_tokens = prompt.clone();
        en_tokens.extend_from_slice(&en_body);
        en_tokens.push(eos);
        let en_decoded = tokenizers.decode(&en_tokens, true).unwrap();
        assert!(is_punctuation_collapsed(&en_decoded));
        let en_proj = project_punctuation(
            &set,
            &tokenizers,
            prompt.len(),
            &en_tokens,
            &en_decoded,
            &en_cand,
            true,
            eos,
            512,
            Some(Language::En),
            false,
        )
        .expect("English projection should recover comma");
        assert!(
            !en_proj.text.contains("then. the"),
            "must not insert `.` before lowercase"
        );
        assert!(en_proj.text.contains("briefly, before"));

        // Regression: leftward ASCII-word anchor extension must not underflow
        // when the candidate starts mid-word (e.g. `foobar` vs `bar,`).
        let underflow_orig = format!("foobar nextword {}", "tail ".repeat(45).trim());
        let underflow_cand = format!("bar, nextword {}", "tail ".repeat(45).trim());
        let uf_body = tokenizers
            .main
            .encode(underflow_orig.as_str(), false)
            .unwrap()
            .get_ids()
            .to_vec();
        let mut uf_tokens = prompt.clone();
        uf_tokens.extend_from_slice(&uf_body);
        uf_tokens.push(eos);
        let uf_decoded = tokenizers.decode(&uf_tokens, true).unwrap();
        let _ = project_punctuation(
            &set,
            &tokenizers,
            prompt.len(),
            &uf_tokens,
            &uf_decoded,
            &underflow_cand,
            true,
            eos,
            512,
            Some(Language::En),
            false,
        );

        // Regression: multi-char Unicode lowercase expansion (`İ` -> `i\u{0307}`)
        // must never panic on overlapping char intervals.
        let uni_orig = format!("{} İstanbul {}", "あ".repeat(35), "い".repeat(35));
        let uni_cand = format!("{} İstanbul、{}", "あ".repeat(35), "い".repeat(35));
        let (_, _) = extract_cand_puncts(&uni_cand, true);
        let uni_body = tokenizers
            .main
            .encode(uni_orig.as_str(), false)
            .unwrap()
            .get_ids()
            .to_vec();
        let mut uni_tokens = prompt.clone();
        uni_tokens.extend_from_slice(&uni_body);
        uni_tokens.push(eos);
        let uni_decoded = tokenizers.decode(&uni_tokens, true).unwrap();
        let _ = project_punctuation(
            &set,
            &tokenizers,
            prompt.len(),
            &uni_tokens,
            &uni_decoded,
            &uni_cand,
            true,
            eos,
            512,
            Some(Language::Ja),
            true,
        );

        // Regression: protect currency/sign prefixes, percent suffixes, and
        // fullwidth numeric separators from punctuation insertion.
        for (o, c, forbidden) in [
            ("价格是$100今天", "价格是$,100今天", "$,100"),
            ("比例为100%今天", "比例为100,%今天", "100,%"),
            ("数值为3．14今天", "数值为3,．14今天", "3,．14"),
        ] {
            let full_o = format!("{}{o}{}", "稳".repeat(35), "定".repeat(35));
            let full_c = format!("{}{c}{}", "稳".repeat(35), "定".repeat(35));
            let body = tokenizers
                .main
                .encode(full_o.as_str(), false)
                .unwrap()
                .get_ids()
                .to_vec();
            let mut toks = prompt.clone();
            toks.extend_from_slice(&body);
            toks.push(eos);
            let dec = tokenizers.decode(&toks, true).unwrap();
            if let Some(p) = project_punctuation(
                &set,
                &tokenizers,
                prompt.len(),
                &toks,
                &dec,
                &full_c,
                true,
                eos,
                512,
                Some(Language::Zh),
                false,
            ) {
                assert!(
                    !p.text.contains(forbidden),
                    "must not insert into {forbidden:?}, got {:?}",
                    p.text
                );
            }
        }
        // Directly assert `is_unsafe_interior_gap` returns true on every attachment.
        for s in ["$100", "100%", "3．14", "1／2", "-5", "1，2"] {
            let chars: Vec<char> = s.chars().collect();
            let split_at = if s.starts_with("100") { 3 } else { 1 };
            assert!(
                is_unsafe_interior_gap(&chars, split_at, split_at),
                "gap inside {s:?} at {split_at} must be unsafe"
            );
        }

        // Japanese `、` projection works in ja_mode=true, skipped in ja_mode=false.
        let ja_orig = format!(
            "{}今日はとてもいい天気ですね明日も晴れると思います{}",
            "あ".repeat(35),
            "い".repeat(35)
        );
        let ja_cand = format!(
            "{}今日はとてもいい天気ですね、明日も晴れると思います{}",
            "あ".repeat(35),
            "い".repeat(35)
        );
        let ja_body = tokenizers
            .main
            .encode(ja_orig.as_str(), false)
            .unwrap()
            .get_ids()
            .to_vec();
        let mut ja_tokens = prompt;
        ja_tokens.extend_from_slice(&ja_body);
        ja_tokens.push(eos);
        let ja_decoded = tokenizers.decode(&ja_tokens, true).unwrap();
        assert!(
            project_punctuation(
                &set,
                &tokenizers,
                6,
                &ja_tokens,
                &ja_decoded,
                &ja_cand,
                true,
                eos,
                512,
                Some(Language::Ja),
                false,
            )
            .is_none()
        );
        let ja_proj = project_punctuation(
            &set,
            &tokenizers,
            6,
            &ja_tokens,
            &ja_decoded,
            &ja_cand,
            true,
            eos,
            512,
            Some(Language::Ja),
            true,
        )
        .expect("ja_mode should project bare `、`");
        assert!(ja_proj.text.contains("天気ですね、明日も"));
        assert!(ja_proj.ctc_labels_equal);
    }
}
