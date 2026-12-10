//! CPU forced alignment for `cohere_asr_v2`: the word timestamp (CTC) head,
//! the word boundary head and the timestamp algorithms of
//! `processing_cohere_asr_v2.py`.
//!
//! Both heads read one encoder block each (before the encoder's final norm), so
//! [`AlignmentHeads::forward`] takes the two hidden states directly and a
//! caller that only needs timestamps can stop the encoder early with
//! [`crate::cpu_encoder::CohereEncoderCpu::forward`]'s `max_layer`.
//!
//! The heads run in `f32`, as `CohereAsrV2ForConditionalGeneration`'s
//! `_keep_in_fp32_modules_strict` guarantees in the reference. Every dynamic
//! program below is a line-by-line port of the reference: `torchaudio`'s CTC
//! Viterbi (`dp::forced_align`), `merge_tokens`
//! (`dp::merge_token_spans`), `_place_word_boundaries`, and the
//! chunk-crossing alignment of `_align_labels_across_chunks`.

use anyhow::anyhow;
use rayon::prelude::*;

use crate::config::{AlignmentHeadConfig, EncoderConfig, ProcessorConfig};
use crate::cpu_ops::{
    Activation, Conv1d, Dense, Vector, log_sigmoid, log_softmax_rows, masked_group_norm,
};
use crate::error::{CohereAsrError, Result, ensure_stage};
use crate::tokenizer::{Language, Tokenizers, is_chinese_or_japanese_script};
use crate::weights::WeightStore;

// ---------------------------------------------------------------------------
// Alignment heads
// ---------------------------------------------------------------------------

/// `CohereAsrV2AlignmentHeadProjector`.
struct Projector {
    encoder_projection: Dense,
    encoder_bias: Vector,
    /// `[subsampling_factor * hidden]`.
    subframe_embeddings: Vec<f32>,
    mel_projection: Conv1d,
    subsampling_factor: usize,
    hidden: usize,
}

impl Projector {
    fn load(
        store: &WeightStore,
        encoder: &EncoderConfig,
        config: &AlignmentHeadConfig,
    ) -> Result<Self> {
        let mel_projection = Conv1d::from_store(
            store,
            "alignment_head.projector.mel_projection.weight",
            "alignment_head.projector.mel_projection.bias",
            5,
            1,
        )?;
        ensure_stage!(
            CohereAsrError::weights,
            mel_projection.out_channels() == config.hidden_size,
            "mel_projection has {} outputs, expected {}",
            mel_projection.out_channels(),
            config.hidden_size
        );
        Ok(Self {
            encoder_projection: Dense::from_store(
                store,
                "alignment_head.projector.encoder_projection.weight",
            )?,
            encoder_bias: Vector::from_store(
                store,
                "alignment_head.projector.encoder_projection.bias",
            )?,
            subframe_embeddings: store
                .get_f32("alignment_head.projector.subframe_embeddings")?
                .0,
            mel_projection,
            subsampling_factor: encoder.subsampling_factor,
            hidden: config.hidden_size,
        })
    }

    /// Project one encoder block's frames and the log-Mel features to the
    /// boundary head's width, per spectrogram frame.
    fn forward(
        &self,
        hidden: &[f32],
        encoder_frames: usize,
        features: &[f32],
        mel_frames: usize,
    ) -> Result<Vec<f32>> {
        let width = self.encoder_projection.rows();
        ensure_stage!(
            CohereAsrError::weights,
            width == self.hidden,
            "encoder_projection outputs {width} values, expected {}",
            self.hidden
        );
        let projected = self.encoder_projection.linear_alloc(
            hidden,
            encoder_frames,
            Some(self.encoder_bias.as_slice()),
        );
        let subframes = self.subsampling_factor;
        // `encoder_projection(hidden)[:, :, None] + subframe_embeddings`, then
        // flattened over `(frame, subframe)`.
        let mut stretched = vec![0.0f32; encoder_frames * subframes * width];
        for frame in 0..encoder_frames {
            let base = &projected[frame * width..(frame + 1) * width];
            for sub in 0..subframes {
                let offset = &self.subframe_embeddings[sub * width..(sub + 1) * width];
                let dst = &mut stretched[(frame * subframes + sub) * width..][..width];
                for ((dst, base), offset) in dst.iter_mut().zip(base).zip(offset) {
                    *dst = base + offset;
                }
            }
        }
        // Pad with zeros up to the spectrogram's frame count, or truncate.
        let produced = encoder_frames * subframes;
        if produced < mel_frames {
            stretched.resize(mel_frames * width, 0.0);
        }
        stretched.truncate(mel_frames * width);
        let mel = self.mel_projection.forward(features, mel_frames);
        for (value, mel) in stretched.iter_mut().zip(&mel) {
            *value += mel;
        }
        Ok(stretched)
    }
}

/// One `CohereAsrV2WordBoundaryHeadBlock`.
struct BoundaryBlock {
    norm_weight: Vector,
    norm_bias: Vector,
    conv: Conv1d,
    pointwise: Conv1d,
}

impl BoundaryBlock {
    fn load(store: &WeightStore, index: usize, config: &AlignmentHeadConfig) -> Result<Self> {
        let prefix = format!("alignment_head.word_boundary_head.blocks.{index}");
        let dilation = *config
            .word_boundary_dilations
            .get(index)
            .ok_or_else(|| CohereAsrError::weights(anyhow!("missing dilation {index}")))?;
        Ok(Self {
            norm_weight: Vector::from_store(store, &format!("{prefix}.norm.weight"))?,
            norm_bias: Vector::from_store(store, &format!("{prefix}.norm.bias"))?,
            conv: Conv1d::from_store(
                store,
                &format!("{prefix}.conv.weight"),
                &format!("{prefix}.conv.bias"),
                config.kernel_size,
                dilation,
            )?,
            pointwise: Conv1d::from_store(
                store,
                &format!("{prefix}.pointwise_conv.weight"),
                &format!("{prefix}.pointwise_conv.bias"),
                1,
                1,
            )?,
        })
    }

    fn forward(
        &self,
        x: &[f32],
        frames: usize,
        mask: Option<&[bool]>,
        activation: Activation,
        eps: f32,
    ) -> Result<Vec<f32>> {
        let mut normed = x.to_vec();
        let channels = self.norm_weight.len();
        masked_group_norm(
            &mut normed,
            frames,
            channels,
            1,
            mask,
            Some(self.norm_weight.as_slice()),
            Some(self.norm_bias.as_slice()),
            eps,
        )?;
        let mut convolved = self.conv.forward(&normed, frames);
        activation.apply_slice(&mut convolved);
        let pointwise = self.pointwise.forward(&convolved, frames);
        let mut out = x.to_vec();
        for (out, pointwise) in out.iter_mut().zip(&pointwise) {
            *out += pointwise;
        }
        Ok(out)
    }
}

/// The word timestamp (CTC) head and the word boundary head.
pub struct AlignmentHeads {
    timestamp_head: Conv1d,
    projector: Projector,
    blocks: Vec<BoundaryBlock>,
    classifier: Conv1d,
    activation: Activation,
    vocab_size: usize,
    eps: f32,
    kernel_size: usize,
}

/// The heads' logits for one chunk.
#[derive(Clone, Debug, Default)]
pub struct AlignmentLogits {
    /// `[frames, vocab]` raw logits (the processor applies the log-softmax), or
    /// `[frames, active_classes.len()]` **already log-softmaxed** columns when
    /// [`Self::active_classes`] is set.
    pub word_timestamp: Vec<f32>,
    /// `[mel_frames, 2]` raw logits (the processor applies the log-sigmoid),
    /// zero on padding frames.
    pub word_boundary: Vec<f32>,
    pub frames: usize,
    pub mel_frames: usize,
    /// When `Some`, [`Self::word_timestamp`] holds only these classes, already
    /// log-softmaxed over the **whole** vocabulary — exactly what
    /// [`Self::frame_log_probs`] plus a column selection would have produced,
    /// without the 628 MB of untouched columns that selection throws away.
    ///
    /// `None` keeps the full-vocabulary raw logits every existing caller and
    /// test uses.
    pub active_classes: Option<Vec<usize>>,
}

impl AlignmentLogits {
    pub fn frame_log_probs(&self, frames: usize) -> Vec<f32> {
        if let Some(active) = &self.active_classes {
            return self.frame_log_probs_for(frames, active);
        }
        let cols = self.vocab_width();
        let mut out = self.word_timestamp[..frames * cols].to_vec();
        log_softmax_rows(&mut out, cols);
        out
    }

    /// `[frames, classes.len()]` log-softmax rows restricted to `classes`.
    ///
    /// The log-sum-exp is still taken over the **whole** vocabulary, so every
    /// value is bit-identical to [`Self::frame_log_probs`] followed by selecting
    /// those columns — but the other columns are never materialised. That is the
    /// whole cost of the forced alignment: a 2B checkpoint's `14965`-class head
    /// over a 900 s audio is an `11250 x 14965` matrix, 672 MB of `f32` that the
    /// Viterbi then reads a handful of columns from. A transcript's ~800 distinct
    /// alignment classes turn that into 36 MB.
    ///
    /// When the logits are already compact ([`Self::active_classes`]), the
    /// columns are copied straight out: no `exp`, no `log`, no reduction.
    ///
    /// `classes` must be sorted, deduplicated and in range.
    pub fn frame_log_probs_for(&self, frames: usize, classes: &[usize]) -> Vec<f32> {
        let frames = frames.min(self.frames);
        let cols = classes.len();
        let mut out = vec![0.0f32; frames * cols];
        if cols == 0 {
            return out;
        }
        if let Some(active) = &self.active_classes {
            let width = self.vocab_width();
            if width == 0 {
                return out;
            }
            // `classes` is a subset of `active` for every caller (both are
            // `target labels + blank`), so a binary search always hits; a miss
            // would mean the wrong column set and is caught here rather than
            // silently reading column 0.
            let index: Vec<usize> = classes
                .iter()
                .map(|class| active.binary_search(class).unwrap_or(usize::MAX))
                .collect();
            let logits = &self.word_timestamp[..frames * width];
            out.par_chunks_mut(cols)
                .zip(logits.par_chunks(width))
                .for_each(|(dst, row)| {
                    for (slot, column) in dst.iter_mut().zip(&index) {
                        *slot = if *column == usize::MAX {
                            f32::NEG_INFINITY
                        } else {
                            row[*column]
                        };
                    }
                });
            return out;
        }
        let vocab = self.vocab_width();
        if vocab == 0 {
            return out;
        }
        let logits = &self.word_timestamp[..frames * vocab];
        // One row at a time, in parallel: the per-row reduction order matches
        // `log_softmax_rows` exactly, so the selection cannot change a bit.
        out.par_chunks_mut(cols)
            .zip(logits.par_chunks(vocab))
            .for_each(|(dst, row)| {
                let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for value in row.iter() {
                    sum += (*value - max).exp();
                }
                let log_sum = sum.ln();
                for (slot, class) in dst.iter_mut().zip(classes) {
                    *slot = row[*class] - max - log_sum;
                }
            });
        out
    }

    pub fn vocab_width(&self) -> usize {
        if self.frames == 0 {
            0
        } else {
            self.word_timestamp
                .len()
                .checked_div(self.frames)
                .unwrap_or(0)
        }
    }

    /// `[frames, 2]` log-sigmoid scores of the word boundary head.
    pub fn boundary_scores(&self, frames: usize) -> Vec<f32> {
        self.word_boundary[..frames * 2]
            .iter()
            .map(|value| log_sigmoid(*value))
            .collect()
    }
}

impl AlignmentHeads {
    pub fn load(
        store: &WeightStore,
        encoder: &EncoderConfig,
        config: &AlignmentHeadConfig,
    ) -> Result<Self> {
        let blocks = (0..config.word_boundary_dilations.len())
            .map(|index| BoundaryBlock::load(store, index, config))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            timestamp_head: Conv1d::from_store(
                store,
                &format!(
                    "alignment_head.word_timestamp_head.{}.weight",
                    config.word_timestamp_layer
                ),
                &format!(
                    "alignment_head.word_timestamp_head.{}.bias",
                    config.word_timestamp_layer
                ),
                1,
                1,
            )?,
            projector: Projector::load(store, encoder, config)?,
            blocks,
            classifier: Conv1d::from_store(
                store,
                "alignment_head.word_boundary_head.classifier.weight",
                "alignment_head.word_boundary_head.classifier.bias",
                1,
                1,
            )?,
            activation: Activation::from_name(&config.hidden_act, "alignment hidden_act")?,
            vocab_size: config.vocab_size,
            eps: 1e-5,
            kernel_size: config.kernel_size,
        })
    }

    /// The number of spectrogram frames the word boundary head produces for
    /// `mel_frames` log-Mel frames.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// The CTC head alone, on the timestamp block's hidden state.
    pub fn word_timestamp_logits(&self, hidden: &[f32], frames: usize) -> Vec<f32> {
        self.timestamp_head.forward(hidden, frames)
    }

    /// Both heads: `hidden_timestamp` is the timestamp block's raw output,
    /// `hidden_boundary` the boundary block's.
    pub fn forward(
        &self,
        hidden_timestamp: &[f32],
        hidden_boundary: &[f32],
        encoder_frames: usize,
        features: &[f32],
        mel_frames: usize,
        mask: Option<&[bool]>,
    ) -> Result<AlignmentLogits> {
        let word_timestamp = self.word_timestamp_logits(hidden_timestamp, encoder_frames);
        let projected =
            self.projector
                .forward(hidden_boundary, encoder_frames, features, mel_frames)?;
        ensure_stage!(
            CohereAsrError::weights,
            self.kernel_size % 2 == 1,
            "the word boundary head needs an odd kernel, got {}",
            self.kernel_size
        );
        let mut hidden = projected;
        for block in &self.blocks {
            hidden = block.forward(&hidden, mel_frames, mask, self.activation, self.eps)?;
        }
        let mut word_boundary = self.classifier.forward(&hidden, mel_frames);
        if let Some(mask) = mask {
            for (frame, keep) in mask.iter().enumerate() {
                if !keep {
                    word_boundary[frame * 2..(frame + 1) * 2].fill(0.0);
                }
            }
        }
        Ok(AlignmentLogits {
            word_timestamp,
            word_boundary,
            frames: encoder_frames,
            mel_frames,
            active_classes: None,
        })
    }
}

// ---------------------------------------------------------------------------
// CTC Viterbi (`torchaudio.functional.forced_align`)
// ---------------------------------------------------------------------------

/// The CTC forced alignment of `targets` on `log_probs`.
///
/// Returns the label of every frame (the blank where the path is blank) and
/// that frame's log-probability. `log_probs` is `[frames, classes]` row-major.
///
/// The nano checkpoint's timestamp head has one degenerate row (class 8834:
/// row norm 505.9 against a 120.6 median in `aux_ctc.heads.8.net.1.weight`)
/// whose logit dominates every frame, so each frame's true log-probabilities
/// sit near -690 rather than near 0. That is harmless here — every candidate
/// path emits exactly one symbol per frame, so the per-frame log-sum-exp
/// normaliser adds the same constant to every path and cancels in the argmax
/// — but it must not be "fixed" by masking the class out of the emission
/// scores: 8834 is a legitimate alignment token in that checkpoint (one a
/// Greek transcript can contain), and in the 2B checkpoint the same class id
/// is unremarkable. What does need guarding is the accumulation below: at
/// ~-690 per frame the running scores reach magnitudes where `f32` addition
/// starts rounding away the differences between competing paths, so each
/// frame's scores are re-centred on their maximum (standard Viterbi scaling),
/// which leaves every comparison — and therefore the returned path —
/// unchanged while keeping the magnitudes small.
pub fn forced_align(
    log_probs: &[f32],
    frames: usize,
    classes: usize,
    targets: &[usize],
    blank: usize,
) -> Result<(Vec<usize>, Vec<f32>)> {
    let length = targets.len();
    ensure_stage!(
        CohereAsrError::options,
        blank < classes,
        "blank {blank} is outside the {classes} classes"
    );
    ensure_stage!(
        CohereAsrError::options,
        !targets.contains(&blank),
        "targets must not contain the blank id {blank}"
    );
    ensure_stage!(
        CohereAsrError::options,
        targets.iter().all(|target| *target < classes),
        "every target must be a valid class"
    );
    ensure_stage!(
        CohereAsrError::options,
        frames >= length,
        "{frames} frames cannot hold {length} labels"
    );
    if length == 0 {
        return Ok((
            vec![blank; frames],
            (0..frames)
                .map(|t| log_probs[t * classes + blank])
                .collect(),
        ));
    }
    let states = 2 * length + 1;
    // `alpha[s]` and `from[s]` for the current frame only.
    let mut alpha = vec![f32::NEG_INFINITY; states];
    let mut next = vec![f32::NEG_INFINITY; states];
    let mut back = vec![0u8; frames * states];
    alpha[0] = log_probs[blank];
    if states > 1 {
        alpha[1] = log_probs[targets[0]];
    }
    for t in 1..frames {
        let frame = &log_probs[t * classes..(t + 1) * classes];
        for (state, value) in next.iter_mut().enumerate() {
            let mut best = alpha[state];
            let mut which = 0u8;
            if state > 0 && alpha[state - 1] > best {
                best = alpha[state - 1];
                which = 1;
            }
            if state > 1
                && !state.is_multiple_of(2)
                && targets[state / 2] != targets[state / 2 - 1]
                && alpha[state - 2] > best
            {
                best = alpha[state - 2];
                which = 2;
            }
            let emit = if state.is_multiple_of(2) {
                blank
            } else {
                targets[state / 2]
            };
            *value = best + frame[emit];
            back[t * states + state] = which;
        }
        std::mem::swap(&mut alpha, &mut next);
        recenter_scores(&mut alpha);
    }
    #[cfg(test)]
    if std::env::var_os("COHERE_DP_DEBUG").is_some() {
        eprintln!(
            "dp debug: frames={frames} states={states} alpha0={} alpha1={} alpha_last={} argmax={:?}",
            alpha[0],
            alpha[1],
            alpha[states - 1],
            alpha
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
        );
    }
    // The path has to end on the last label or on the blank that follows it,
    // as torchaudio's forced alignment does: the best path overall may stop
    // earlier and drop the text's tail.
    let mut state = 2 * length - 1;
    if alpha[2 * length] > alpha[state] {
        state = 2 * length;
    }
    let mut path = vec![0usize; frames];
    let mut scores = vec![0.0f32; frames];
    for t in (0..frames).rev() {
        let emit = if state.is_multiple_of(2) {
            blank
        } else {
            targets[state / 2]
        };
        path[t] = emit;
        scores[t] = log_probs[t * classes + emit];
        if t > 0 {
            state -= back[t * states + state] as usize;
        }
    }
    Ok((path, scores))
}

/// Re-centre the Viterbi scores on their maximum (see [`forced_align`]).
///
/// Subtracting the same finite value from every state preserves all
/// comparisons and backpointers in the frame, and keeps the magnitudes near
/// 0 instead of accumulating one frame's log-probability offset per frame.
fn recenter_scores(alpha: &mut [f32]) {
    let leading = alpha.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if leading.is_finite() {
        for value in alpha.iter_mut() {
            *value -= leading;
        }
    }
}

/// `torchaudio.functional.merge_tokens`: one `(start, end)` span per run of a
/// non-blank label, `end` exclusive.
pub fn merge_token_spans(path: &[usize], scores: &[f32], blank: usize) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    if path.is_empty() {
        return spans;
    }
    let mut start = 0usize;
    for index in 1..path.len() {
        if path[index] != path[index - 1] {
            if path[start] != blank {
                spans.push((start, index));
            }
            start = index;
        }
    }
    if path[start] != blank {
        spans.push((start, path.len()));
    }
    let _ = scores;
    spans
}

/// `_place_word_boundaries`: put each word's start and end on the spectrogram
/// frames that maximise the boundary scores minus `penalty` per frame away
/// from the CTC anchors, keeping the words ordered and long enough.
///
/// Returns one `(start, end)` frame pair per anchor, or `None` when no
/// placement satisfies the constraints.
pub fn place_word_boundaries(
    start_scores: &[f32],
    end_scores: &[f32],
    anchors: &[(usize, usize)],
    window: f64,
    penalty: f64,
    min_duration: usize,
) -> Option<Vec<(usize, usize)>> {
    if anchors.is_empty() {
        return Some(Vec::new());
    }
    let last_position = start_scores.len().saturating_sub(1);
    let unreachable = -1e18f64;
    let mut previous_start = 0usize;
    let mut previous_values: Vec<f64> = Vec::new();
    let mut previous_best: Vec<f64> = Vec::new();
    let mut previous_best_index: Vec<usize> = Vec::new();
    let mut backpointers: Vec<Option<(usize, Vec<usize>)>> = Vec::new();
    for boundary in 0..2 * anchors.len() {
        let anchor = anchors[boundary / 2];
        let anchor = if boundary % 2 == 0 {
            anchor.0
        } else {
            anchor.1
        } as f64;
        let low = (anchor - window).floor().max(0.0) as usize;
        let high = (anchor + window).ceil().min(last_position as f64) as usize;
        if low > high {
            return None;
        }
        let source = if boundary % 2 == 0 {
            start_scores
        } else {
            end_scores
        };
        let mut values: Vec<f64> = (low..=high)
            .map(|position| {
                f64::from(source[position]) - penalty * (position as f64 - anchor).abs()
            })
            .collect();
        if previous_values.is_empty() {
            backpointers.push(None);
        } else {
            // An end comes at least `min_duration` frames after its start, a
            // start no earlier than the previous end.
            let gap = if boundary % 2 == 1 { min_duration } else { 0 };
            let cap = previous_start + previous_values.len() - 1;
            let mut back_index = Vec::with_capacity(values.len());
            for (offset, value) in values.iter_mut().enumerate() {
                let position = low + offset;
                let shifted = position as isize - gap as isize;
                let reachable = shifted >= previous_start as isize;
                let index = shifted.min(cap as isize).max(previous_start as isize) as usize
                    - previous_start;
                if reachable && previous_best[index] > unreachable / 2.0 {
                    *value += previous_best[index];
                    back_index.push(previous_best_index[index]);
                } else {
                    *value = unreachable;
                    back_index.push(0);
                }
            }
            backpointers.push(Some((previous_start, back_index)));
        }
        if values.iter().fold(f64::NEG_INFINITY, |a, b| a.max(*b)) < unreachable / 2.0 {
            return None;
        }
        previous_start = low;
        // Running maximum and, among its ties, the latest index.
        let mut running = f64::NEG_INFINITY;
        let mut running_index = 0usize;
        previous_best.clear();
        previous_best_index.clear();
        for (offset, value) in values.iter().enumerate() {
            if *value > running {
                running = *value;
            }
            if *value >= running {
                running_index = offset;
            }
            previous_best.push(running);
            previous_best_index.push(running_index);
        }
        previous_values = values;
    }
    // `np.argmax` takes the first maximum.
    let mut last = 0usize;
    for index in 1..previous_values.len() {
        if previous_values[index] > previous_values[last] {
            last = index;
        }
    }
    let mut position = previous_start + last;
    let mut path = vec![position];
    let mut window_start = previous_start;
    for boundary in (1..2 * anchors.len()).rev() {
        let (start, index) = backpointers[boundary].as_ref()?;
        position = start + index[position - window_start];
        window_start = *start;
        path.push(position);
    }
    path.reverse();
    Some(
        (0..anchors.len())
            .map(|word| (path[2 * word], path[2 * word + 1]))
            .collect(),
    )
}

// ---------------------------------------------------------------------------
// Timestamps
// ---------------------------------------------------------------------------

/// One timed word, in seconds.
#[derive(Clone, Debug, PartialEq)]
pub struct WordTimestamp {
    pub word: String,
    pub start_s: f64,
    pub end_s: f64,
}

/// A word the alignment could not time.
#[derive(Clone, Debug, PartialEq)]
pub struct UnalignedWord {
    pub text: String,
    /// Position among the words of `chunks` and `unaligned_words` together.
    pub index: usize,
}

/// `_audio_outputs`' entry for one audio.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AlignedAudio {
    pub text: String,
    pub chunks: Vec<WordTimestamp>,
    pub unaligned_words: Vec<UnalignedWord>,
    pub alignment_error: Option<String>,
}

/// One row's weights of the alignment heads, tagged with its frame counts.
#[derive(Clone, Debug, Default)]
pub struct RowFrames {
    /// Valid spectrogram frames of the row.
    pub mel_frames: usize,
    /// Encoder frames the word timestamp head produced for the row.
    pub encoder_frames: usize,
}

/// The words of a text with their CTC labels, all labels in order, and how many
/// of them repeat the one before.
type AlignmentTargets = (Vec<(String, Vec<usize>)>, Vec<usize>, usize);

/// `CohereAsrV2Processor.align_word_timestamps`, over the heads' logits.
pub struct Aligner<'a> {
    tokenizers: &'a Tokenizers,
    window: f64,
    penalty: f64,
    min_duration: usize,
    subsampling_factor: usize,
    hop_duration: f64,
}

/// One row's alignment: its timed words, its untimed words and what went wrong.
#[derive(Clone, Debug, Default)]
pub struct RowAlignment {
    pub timed: Vec<WordTimestamp>,
    pub unaligned: Vec<UnalignedWord>,
    pub error: Option<String>,
}

struct FoldGroup {
    folded_start: usize,
    folded_end: usize,
    orig_start: usize,
    orig_end: usize,
}

struct FoldedWords {
    alignable: Vec<(String, Vec<usize>)>,
    words: Vec<(String, Vec<usize>)>,
    labels: Vec<usize>,
    repeats: usize,
    groups: Vec<FoldGroup>,
    collapsed_words: usize,
    collapsed_runs: usize,
}

fn ctc_cost(words: &[(String, Vec<usize>)]) -> (usize, usize) {
    let mut labels = 0usize;
    let mut repeats = 0usize;
    let mut prev: Option<usize> = None;
    for (_, word_labels) in words {
        for &lbl in word_labels {
            if prev == Some(lbl) {
                repeats += 1;
            }
            prev = Some(lbl);
            labels += 1;
        }
    }
    (labels, repeats)
}

/// Folds excessively repeated consecutive identical-label words so that the
/// entire sequence (prefix + compact run anchors + suffix) fits inside
/// `max_budget` CTC frames. Returns `None` if no folding can bring the sequence
/// within budget.
fn fold_repeated_runs(words: &[(String, Vec<usize>)], max_budget: usize) -> Option<FoldedWords> {
    let alignable: Vec<(String, Vec<usize>)> = words
        .iter()
        .filter(|(_, labels)| !labels.is_empty())
        .cloned()
        .collect();
    if alignable.is_empty() {
        return None;
    }
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut start = 0usize;
    while start < alignable.len() {
        let mut end = start + 1;
        while end < alignable.len() && alignable[end].1 == alignable[start].1 {
            end += 1;
        }
        runs.push((start, end));
        start = end;
    }
    if runs.iter().all(|(s, e)| e - s <= 1) {
        return None;
    }

    let mut caps: Vec<usize> = runs.iter().map(|(s, e)| e - s).collect();
    let cost_for = |caps: &[usize]| -> (usize, usize) {
        let mut labels = 0usize;
        let mut repeats = 0usize;
        let mut prev: Option<usize> = None;
        for (&(s, _), &cap) in runs.iter().zip(caps) {
            let word_labels = &alignable[s].1;
            for _ in 0..cap {
                for &lbl in word_labels {
                    if prev == Some(lbl) {
                        repeats += 1;
                    }
                    prev = Some(lbl);
                    labels += 1;
                }
            }
        }
        (labels, repeats)
    };

    loop {
        let (labels, repeats) = cost_for(&caps);
        if labels + repeats <= max_budget {
            break;
        }
        let max_cap = caps.iter().copied().max().unwrap_or(0);
        if max_cap <= 1 {
            return None;
        }
        let next_cap = if max_cap > 8 {
            8
        } else if max_cap > 4 {
            4
        } else if max_cap > 2 {
            2
        } else {
            1
        };
        for cap in &mut caps {
            if *cap > next_cap {
                *cap = next_cap;
            }
        }
    }

    let mut folded_words = Vec::new();
    let mut folded_labels = Vec::new();
    let mut groups = Vec::with_capacity(runs.len());
    let mut collapsed_words = 0usize;
    let mut collapsed_runs = 0usize;
    for (&(s, e), &cap) in runs.iter().zip(&caps) {
        let orig_len = e - s;
        let folded_start = folded_words.len();
        for k in 0..cap {
            let word = &alignable[s + k.min(orig_len - 1)];
            folded_words.push(word.clone());
            folded_labels.extend_from_slice(&word.1);
        }
        let folded_end = folded_words.len();
        if cap < orig_len {
            collapsed_words += orig_len - cap;
            collapsed_runs += 1;
        }
        groups.push(FoldGroup {
            folded_start,
            folded_end,
            orig_start: s,
            orig_end: e,
        });
    }
    let (_, repeats) = ctc_cost(&folded_words);
    if folded_labels.len() + repeats > max_budget || collapsed_runs == 0 {
        return None;
    }
    Some(FoldedWords {
        alignable,
        words: folded_words,
        labels: folded_labels,
        repeats,
        groups,
        collapsed_words,
        collapsed_runs,
    })
}

impl<'a> Aligner<'a> {
    pub fn new(tokenizers: &'a Tokenizers, processor: &ProcessorConfig) -> Self {
        Self {
            tokenizers,
            window: f64::from(processor.word_boundary_window_frames as f32),
            penalty: f64::from(processor.word_boundary_penalty),
            min_duration: processor.word_boundary_min_duration_frames,
            subsampling_factor: processor.subsampling_factor,
            hop_duration: processor.feature_extractor.hop_length as f64
                / processor.feature_extractor.sampling_rate as f64,
        }
    }

    /// The words of `text` with their CTC labels, all labels in order, and how
    /// many of them repeat the one before (each needs an extra frame).
    fn alignment_targets(
        &self,
        text: &str,
        language: Option<Language>,
    ) -> Result<AlignmentTargets> {
        let no_space = language.is_some_and(Language::is_no_space)
            || (language.is_none() && is_chinese_or_japanese_script(text));
        let words = self.tokenizers.map_to_ctc_labels(text, no_space)?;
        let words: Vec<(String, Vec<usize>)> = words
            .into_iter()
            .map(|(word, labels)| (word, labels.into_iter().map(|id| id as usize).collect()))
            .collect();
        let labels: Vec<usize> = words
            .iter()
            .flat_map(|(_, labels)| labels.clone())
            .collect();
        let repeats = labels.windows(2).filter(|pair| pair[0] == pair[1]).count();
        Ok((words, labels, repeats))
    }

    /// The CTC classes `text` can emit: every label of the text plus the blank,
    /// sorted and deduplicated — the exact column set
    /// [`AlignmentLogits::frame_log_probs_for`] would select, so a GPU compact
    /// log-softmax can produce those columns directly instead of the whole
    /// vocabulary. Empty when the text has no alignable label.
    pub fn active_classes(&self, text: &str, language: Option<Language>) -> Result<Vec<usize>> {
        let (_, labels, _) = self.alignment_targets(text, language)?;
        let mut classes = labels;
        if classes.is_empty() {
            return Ok(classes);
        }
        classes.push(self.tokenizers.alignment_blank_id()? as usize);
        classes.sort_unstable();
        classes.dedup();
        Ok(classes)
    }

    /// `_align_row`: one text on the frames of one row.
    ///
    /// When the text's CTC labels plus adjacent repeats exceed `2 * available`
    /// frames (e.g. a degenerate humming run or a mismatched external
    /// transcript), recovers gracefully instead of dropping the whole chunk:
    /// first by folding excessive identical-label runs into compact anchors so
    /// prefix, run, and suffix all receive timestamps; if the folded text still
    /// exceeds capacity, by aligning the longest feasible prefix and reporting
    /// only the trailing overflow in `unaligned`.
    pub fn align_row(
        &self,
        text: &str,
        language: Option<Language>,
        logits: &AlignmentLogits,
        row: &RowFrames,
        with_boundary: bool,
    ) -> Result<RowAlignment> {
        ensure_stage!(
            CohereAsrError::options,
            row.mel_frames > 0 && logits.vocab_width() > 0,
            "a row needs at least one frame"
        );
        let num_frames = row.mel_frames.div_ceil(self.subsampling_factor);
        let (words, labels, repeats) = self.alignment_targets(text, language)?;
        if labels.is_empty() {
            return Ok(RowAlignment::default());
        }
        let available = row.encoder_frames.min(num_frames);
        if 2 * available >= labels.len() + repeats {
            let (timed, error) = self.align_words_exact(
                &words,
                &labels,
                repeats,
                available,
                logits,
                row,
                with_boundary,
            )?;
            return Ok(RowAlignment {
                timed,
                unaligned: Vec::new(),
                error,
            });
        }
        self.recover_overcapacity_row(&words, available, num_frames, logits, row, with_boundary)
    }

    #[allow(clippy::too_many_arguments)]
    fn align_words_exact(
        &self,
        words: &[(String, Vec<usize>)],
        labels: &[usize],
        repeats: usize,
        available: usize,
        logits: &AlignmentLogits,
        row: &RowFrames,
        with_boundary: bool,
    ) -> Result<(Vec<WordTimestamp>, Option<String>)> {
        let blank = self.tokenizers.alignment_blank_id()? as usize;
        let split = if available >= labels.len() + repeats {
            1
        } else {
            2
        };
        // The Viterbi only ever emits the blank or a target label, so those are
        // the only log-probability columns worth computing. The blank is the
        // highest alignment id, hence last after sorting.
        let mut classes: Vec<usize> = labels.to_vec();
        classes.push(blank);
        classes.sort_unstable();
        classes.dedup();
        ensure_stage!(
            CohereAsrError::options,
            classes.last() == Some(&blank),
            "the alignment vocabulary does not put the blank ({blank}) last"
        );
        let map = |label: usize| classes.binary_search(&label).unwrap_or(0);
        let targets: Vec<usize> = labels.iter().map(|label| map(*label)).collect();
        let cols = classes.len();
        let mut log_probs = logits.frame_log_probs_for(available, &classes);
        if split > 1 {
            let mut doubled = vec![0.0f32; available * 2 * cols];
            for (frame, src_row) in log_probs.chunks_exact(cols).enumerate() {
                doubled[frame * 2 * cols..(frame * 2 + 1) * cols].copy_from_slice(src_row);
                doubled[(frame * 2 + 1) * cols..(frame * 2 + 2) * cols].copy_from_slice(src_row);
            }
            log_probs = doubled;
        }
        let frames = available * split;
        let (path, scores) = forced_align(&log_probs, frames, cols, &targets, cols - 1)?;
        let path: Vec<usize> = path.into_iter().map(|index| classes[index]).collect();
        let step = self.subsampling_factor / split;
        let spans: Vec<(usize, usize)> = merge_token_spans(&path, &scores, blank)
            .into_iter()
            .map(|(start, end)| (start * step, end * step))
            .collect();
        let lengths = [row.mel_frames];
        let scores = self.boundary_scores(logits, &lengths, with_boundary);
        self.time_words(words, &spans, &lengths, scores.as_deref())
    }

    /// Graceful recovery when a row's CTC targets exceed `2 * available` frames.
    ///
    /// 1. If repeated identical-label word runs explain the overflow (e.g. a
    ///    458-char humming attractor), fold only the excessive runs into small
    ///    anchors, align prefix + anchors + suffix together, and linearly
    ///    interpolate each folded run over its anchored time span.
    /// 2. Otherwise align the longest feasible prefix and report only the
    ///    trailing words in `unaligned`.
    #[allow(clippy::too_many_arguments)]
    fn recover_overcapacity_row(
        &self,
        words: &[(String, Vec<usize>)],
        available: usize,
        num_frames: usize,
        logits: &AlignmentLogits,
        row: &RowFrames,
        with_boundary: bool,
    ) -> Result<RowAlignment> {
        let max_budget = 2 * available;
        // Stage A: fold consecutive identical-label runs so both prefix and
        // suffix keep exact timestamps.
        if let Some(folded) = fold_repeated_runs(words, max_budget) {
            let (timed_folded, boundary_err) = self.align_words_exact(
                &folded.words,
                &folded.labels,
                folded.repeats,
                available,
                logits,
                row,
                with_boundary,
            )?;
            let mut expanded = Vec::with_capacity(folded.alignable.len());
            for group in &folded.groups {
                let orig_len = group.orig_end - group.orig_start;
                let fold_len = group.folded_end - group.folded_start;
                if fold_len == orig_len {
                    expanded.extend_from_slice(&timed_folded[group.folded_start..group.folded_end]);
                } else {
                    let span_start = timed_folded[group.folded_start].start_s;
                    let span_end = timed_folded[group.folded_end - 1].end_s.max(span_start);
                    let dt = (span_end - span_start) / orig_len as f64;
                    for k in 0..orig_len {
                        let start_s = span_start + k as f64 * dt;
                        let end_s = if k + 1 == orig_len {
                            span_end
                        } else {
                            span_start + (k + 1) as f64 * dt
                        };
                        expanded.push(WordTimestamp {
                            word: folded.alignable[group.orig_start + k].0.clone(),
                            start_s,
                            end_s,
                        });
                    }
                }
            }
            let note = format!(
                "Recovered alignment by folding {} repeated word(s) across {} run(s) to fit \
                 {num_frames} frames.",
                folded.collapsed_words, folded.collapsed_runs
            );
            let error = Some(match boundary_err {
                Some(extra) => format!("{note} {extra}"),
                None => note,
            });
            return Ok(RowAlignment {
                timed: expanded,
                unaligned: Vec::new(),
                error,
            });
        }

        // Stage B: bounded prefix alignment so at least the feasible leading
        // portion of the chunk keeps timestamps instead of leaving a full hole.
        let mut prefix_words = 0usize;
        let mut prefix_labels: Vec<usize> = Vec::new();
        let mut prefix_repeats = 0usize;
        let mut prev_label: Option<usize> = None;
        let mut alignable_kept = 0usize;
        for (index, (_, word_labels)) in words.iter().enumerate() {
            let mut extra_repeats = 0usize;
            let mut cursor = prev_label;
            for &lbl in word_labels {
                if cursor == Some(lbl) {
                    extra_repeats += 1;
                }
                cursor = Some(lbl);
            }
            if prefix_labels.len() + word_labels.len() + prefix_repeats + extra_repeats > max_budget
            {
                break;
            }
            prefix_labels.extend_from_slice(word_labels);
            prefix_repeats += extra_repeats;
            prev_label = cursor;
            if !word_labels.is_empty() {
                alignable_kept += 1;
            }
            prefix_words = index + 1;
        }
        if !prefix_labels.is_empty() {
            let (timed, boundary_err) = self.align_words_exact(
                &words[..prefix_words],
                &prefix_labels,
                prefix_repeats,
                available,
                logits,
                row,
                with_boundary,
            )?;
            let unaligned = self.unaligned_words(words, alignable_kept);
            let note = format!(
                "Aligned leading {alignable_kept} words in {num_frames} frames; {} trailing \
                 word(s) exceeded chunk frame capacity.",
                unaligned.len()
            );
            let error = Some(match boundary_err {
                Some(extra) => format!("{note} {extra}"),
                None => note,
            });
            return Ok(RowAlignment {
                timed,
                unaligned,
                error,
            });
        }

        let (total_labels, total_repeats) = ctc_cost(words);
        let error = format!(
            "{num_frames} frames are too few for {total_labels} CTC labels with {total_repeats} \
             adjacent repeats, even with each frame split in two."
        );
        Ok(RowAlignment {
            timed: Vec::new(),
            unaligned: self.unaligned_words(words, 0),
            error: Some(error),
        })
    }

    /// `_time_words`: each word's start and end in seconds from its labels'
    /// spans, refined by the word boundary head when its scores are given.
    fn time_words(
        &self,
        words: &[(String, Vec<usize>)],
        label_spans: &[(usize, usize)],
        lengths: &[usize],
        boundary_scores: Option<&[f32]>,
    ) -> Result<(Vec<WordTimestamp>, Option<String>)> {
        let total: usize = lengths.iter().sum();
        let labels_total: usize = words.iter().map(|(_, labels)| labels.len()).sum();
        let mut spans = label_spans.iter();
        let mut word_spans: Vec<(&str, usize, usize)> = Vec::with_capacity(words.len());
        for (word, labels) in words {
            let mut first = None;
            let mut last = 0usize;
            for _ in 0..labels.len() {
                let Some(span) = spans.next() else {
                    return Err(CohereAsrError::options(anyhow!(
                        "the alignment produced {} label spans for {labels_total} labels",
                        label_spans.len()
                    )));
                };
                first.get_or_insert(span.0);
                last = span.1;
            }
            if let Some(start) = first {
                word_spans.push((word, start, last));
            }
        }
        let ctc_timed: Vec<WordTimestamp> = word_spans
            .iter()
            .map(|(word, start, end)| WordTimestamp {
                word: (*word).to_string(),
                start_s: *start as f64 * self.hop_duration,
                end_s: (*end).min(total) as f64 * self.hop_duration,
            })
            .collect();
        let Some(scores) = boundary_scores else {
            return Ok((ctc_timed, None));
        };
        ensure_stage!(
            CohereAsrError::options,
            scores.len() >= 2 * total + 2,
            "the word boundary scores cover {} frames, expected {}",
            scores.len() / 2,
            total
        );
        let starts: Vec<f32> = scores[..2 * total].iter().step_by(2).copied().collect();
        let ends: Vec<f32> = scores[1..2 * total].iter().step_by(2).copied().collect();
        let anchors: Vec<(usize, usize)> = word_spans
            .iter()
            .map(|(_, start, end)| (*start, *end))
            .collect();
        // The head's last frame can pass the end of the audio: `boundary_scores`
        // repeats it so that a word may end there.
        match place_word_boundaries(
            &starts,
            &ends,
            &anchors,
            self.window,
            self.penalty,
            self.min_duration,
        ) {
            None => {
                let error = format!(
                    "Infeasible word boundary placement: {} words in {} spectrogram frames with \
                     `word_boundary_min_duration_frames={}` and `word_boundary_window_frames={}`; \
                     the words keep the word timestamp head's times.",
                    word_spans.len(),
                    total,
                    self.min_duration,
                    self.window as i64
                );
                Ok((ctc_timed, Some(error)))
            }
            Some(boundaries) => Ok((
                word_spans
                    .iter()
                    .zip(boundaries)
                    .map(|((word, _, _), (start, end))| WordTimestamp {
                        word: (*word).to_string(),
                        start_s: start as f64 * self.hop_duration,
                        end_s: end as f64 * self.hop_duration,
                    })
                    .collect(),
                None,
            )),
        }
    }

    /// The concat of every row's `[mel_frames, 2]` log-sigmoid scores, with the
    /// last row repeated (the reference's `np.concatenate([scores, scores[-1:]])`).
    fn boundary_scores(
        &self,
        logits: &AlignmentLogits,
        lengths: &[usize],
        with_boundary: bool,
    ) -> Option<Vec<f32>> {
        if !with_boundary || logits.word_boundary.is_empty() {
            return None;
        }
        let mut scores = Vec::with_capacity(lengths.iter().sum::<usize>() * 2 + 2);
        let mut offset = 0usize;
        for length in lengths {
            for frame in 0..*length {
                let base = offset + frame * 2;
                scores.push(log_sigmoid(logits.word_boundary[base]));
                scores.push(log_sigmoid(logits.word_boundary[base + 1]));
            }
            offset += logits.mel_frames * 2;
        }
        if scores.len() >= 2 {
            let (start, end) = (scores[scores.len() - 2], scores[scores.len() - 1]);
            scores.push(start);
            scores.push(end);
        }
        Some(scores)
    }

    /// `_unaligned_words`: the words with labels, from `first` on.
    fn unaligned_words(&self, words: &[(String, Vec<usize>)], first: usize) -> Vec<UnalignedWord> {
        words
            .iter()
            .filter(|(_, labels)| !labels.is_empty())
            .enumerate()
            .filter(|(index, _)| *index >= first)
            .map(|(index, (word, _))| UnalignedWord {
                text: word.clone(),
                index,
            })
            .collect()
    }

    /// `_align_text_across_chunks`: one text over several rows' frames, as if
    /// they were one sequence.
    pub fn align_text_across_chunks(
        &self,
        text: &str,
        language: Option<Language>,
        logits: &[AlignmentLogits],
        rows: &[usize],
        frames: &[RowFrames],
        with_boundary: bool,
    ) -> Result<RowAlignment> {
        if rows.len() == 1 {
            return self.align_row(
                text,
                language,
                &logits[rows[0]],
                &frames[rows[0]],
                with_boundary,
            );
        }
        let lengths: Vec<usize> = rows.iter().map(|row| frames[*row].mel_frames).collect();
        let num_frames: Vec<usize> = lengths
            .iter()
            .map(|length| length.div_ceil(self.subsampling_factor))
            .collect();
        let (words, labels, _) = self.alignment_targets(text, language)?;
        let spans = self.align_labels_across_chunks(&labels, logits, rows, &num_frames)?;
        let mut kept_words = Vec::new();
        let mut kept_labels = 0usize;
        for (word, word_labels) in &words {
            if kept_labels + word_labels.len() > spans.len() {
                break;
            }
            kept_words.push((word.clone(), word_labels.clone()));
            kept_labels += word_labels.len();
        }
        let first_unaligned = kept_words
            .iter()
            .filter(|(_, labels)| !labels.is_empty())
            .count();
        let unaligned = self.unaligned_words(&words, first_unaligned);
        let label_spans = spectrogram_spans(
            &spans[..kept_labels],
            &lengths,
            &num_frames,
            self.subsampling_factor,
        );
        let boundary = self.boundary_scores_multi(logits, rows, &lengths, with_boundary);
        let (timed, mut error) =
            self.time_words(&kept_words, &label_spans, &lengths, boundary.as_deref())?;
        if !unaligned.is_empty() {
            let leftover = format!(
                "The last {} words of the text could not be aligned; it may not match the audio.",
                unaligned.len()
            );
            error = Some(match error {
                Some(error) => format!("{leftover} {error}"),
                None => leftover,
            });
        }
        Ok(RowAlignment {
            timed,
            unaligned,
            error,
        })
    }

    fn boundary_scores_multi(
        &self,
        logits: &[AlignmentLogits],
        rows: &[usize],
        lengths: &[usize],
        with_boundary: bool,
    ) -> Option<Vec<f32>> {
        if !with_boundary || logits[rows[0]].word_boundary.is_empty() {
            return None;
        }
        let mut scores = Vec::with_capacity(lengths.iter().sum::<usize>() * 2 + 2);
        for (row, length) in rows.iter().zip(lengths) {
            let boundary = &logits[*row].word_boundary;
            for frame in 0..*length {
                scores.push(log_sigmoid(boundary[frame * 2]));
                scores.push(log_sigmoid(boundary[frame * 2 + 1]));
            }
        }
        if scores.len() >= 2 {
            let (start, end) = (scores[scores.len() - 2], scores[scores.len() - 1]);
            scores.push(start);
            scores.push(end);
        }
        Some(scores)
    }

    /// `_align_labels_across_chunks`: the frames of the labels over the frames
    /// of all `rows`, taken as one sequence.
    fn align_labels_across_chunks(
        &self,
        labels: &[usize],
        logits: &[AlignmentLogits],
        rows: &[usize],
        num_frames: &[usize],
    ) -> Result<Vec<(usize, usize)>> {
        let blank = self.tokenizers.alignment_blank_id()? as usize;
        // The union of every label in this row plus the blank. A window's
        // per-chunk log-probs are kept in exactly these columns, so the full
        // `frames x vocab` matrix is never materialised even though the class
        // set differs from window to window.
        let mut keep: Vec<usize> = labels.to_vec();
        keep.push(blank);
        keep.sort_unstable();
        keep.dedup();
        ensure_stage!(
            CohereAsrError::options,
            keep.last() == Some(&blank),
            "the alignment vocabulary does not put the blank ({blank}) last"
        );
        let mut spans: Vec<(usize, usize)> = Vec::new();
        let mut window_log_probs: Vec<Vec<f32>> = Vec::new();
        let mut first_chunk = 0usize;
        let mut first_label = 0usize;
        for cut in 1..=rows.len() {
            if first_label == labels.len() {
                break;
            }
            let stop = (cut + 2).min(rows.len());
            let reaches_end = stop == rows.len();
            let end_label = if reaches_end {
                labels.len()
            } else {
                first_label
                    + (first_chunk..stop)
                        .map(|chunk| num_frames[chunk])
                        .sum::<usize>()
            };
            let loaded = window_log_probs.len();
            for index in loaded..(stop - first_chunk) {
                let chunk = first_chunk + index;
                let frames = num_frames[chunk].min(logits[rows[chunk]].frames);
                window_log_probs.push(logits[rows[chunk]].frame_log_probs_for(frames, &keep));
            }
            let piece = &labels[first_label..end_label.min(labels.len())];
            let piece_repeats = piece.windows(2).filter(|pair| pair[0] == pair[1]).count();
            // Only the classes these labels use, plus the blank: sorted unique
            // ids, blank last because it is the highest id.
            let mut classes: Vec<usize> = piece.to_vec();
            classes.push(blank);
            classes.sort_unstable();
            classes.dedup();
            // The reference relies on the blank having the highest class id.
            ensure_stage!(
                CohereAsrError::options,
                classes.last() == Some(&blank),
                "the alignment vocabulary does not put the blank ({blank}) last"
            );
            let map = |label: usize| classes.binary_search(&label).unwrap_or(0);
            let targets: Vec<usize> = piece.iter().map(|label| map(*label)).collect();
            let cols = classes.len();
            // Project every loaded chunk's retained columns onto the classes
            // this piece uses.
            let keep_index: Vec<usize> = classes
                .iter()
                .map(|class| keep.binary_search(class).unwrap_or(0))
                .collect();
            let mut log_probs: Vec<f32> = Vec::new();
            for (index, chunk) in window_log_probs.iter().enumerate() {
                let chunk_index = first_chunk + index;
                let frames = num_frames[chunk_index].min(logits[rows[chunk_index]].frames);
                let rows_len = chunk.len() / keep.len().max(1);
                let frames = frames.min(rows_len);
                for frame in 0..frames {
                    for source in &keep_index {
                        log_probs.push(chunk[frame * keep.len() + *source]);
                    }
                }
            }
            let frames = log_probs.len() / cols.max(1);
            if !reaches_end || frames < piece.len() + piece_repeats {
                // Free frames (every class at probability 1) let the text end
                // anywhere: labels past the end of the audio land on them.
                let free = piece.len() + piece_repeats;
                log_probs.resize((frames + free) * cols, 0.0);
            }
            let total_frames = log_probs.len() / cols.max(1);
            let (path, scores) = forced_align(&log_probs, total_frames, cols, &targets, cols - 1)?;
            let path: Vec<usize> = path.into_iter().map(|index| classes[index]).collect();
            let end: usize = (first_chunk..cut).map(|chunk| num_frames[chunk]).sum();
            if cut < rows.len() && !(path[end - 1] == path[end] && path[end] == blank) {
                continue;
            }
            let offset: usize = (0..first_chunk).map(|chunk| num_frames[chunk]).sum();
            let kept = merge_token_spans(&path[..end], &scores[..end], blank);
            spans.extend(
                kept.into_iter()
                    .map(|(start, stop)| (start + offset, stop + offset)),
            );
            window_log_probs = window_log_probs[cut - first_chunk..].to_vec();
            first_chunk = cut;
            first_label += kept_count(&path[..end], blank);
        }
        Ok(spans)
    }
}

/// How many spans `merge_token_spans` would return for `path`.
fn kept_count(path: &[usize], blank: usize) -> usize {
    merge_token_spans(path, &[], blank).len()
}

/// `_spectrogram_spans`: the head's frame spans on the spectrogram frames of
/// the whole audio, each frame from its own chunk's start.
fn spectrogram_spans(
    spans: &[(usize, usize)],
    lengths: &[usize],
    num_frames: &[usize],
    subsampling_factor: usize,
) -> Vec<(usize, usize)> {
    let mut chunk_starts = Vec::with_capacity(lengths.len() + 1);
    let mut total = 0usize;
    chunk_starts.push(0usize);
    for length in lengths {
        total += length;
        chunk_starts.push(total);
    }
    let mut frame_starts = Vec::with_capacity(num_frames.iter().sum::<usize>());
    let mut chunk_ends = Vec::with_capacity(num_frames.iter().sum::<usize>());
    for (index, count) in num_frames.iter().enumerate() {
        for frame in 0..*count {
            frame_starts.push(chunk_starts[index] + subsampling_factor * frame);
            chunk_ends.push(chunk_starts[index + 1]);
        }
    }
    spans
        .iter()
        .map(|(start, end)| {
            let start_frame = frame_starts[*start];
            let end_frame = (frame_starts[end - 1] + subsampling_factor).min(chunk_ends[end - 1]);
            (start_frame, end_frame)
        })
        .collect()
}

impl Aligner<'_> {
    /// `align_word_timestamps` + `_audio_outputs`: one output per audio.
    ///
    /// With `chunk_index`, `texts` holds either one text per row (per chunk) or
    /// one per audio (aligned across the audio's chunks); without it every row
    /// is its own audio.
    pub fn align_rows(
        &self,
        texts: &[String],
        languages: &[Option<Language>],
        logits: &[AlignmentLogits],
        frames: &[RowFrames],
        chunk_index: Option<&[(usize, Option<usize>)]>,
        with_boundary: bool,
    ) -> Result<Vec<AlignedAudio>> {
        let rows = logits.len();
        ensure_stage!(
            CohereAsrError::options,
            texts.len() == languages.len() && frames.len() == rows,
            "got {} texts, {} languages and {} logits rows",
            texts.len(),
            languages.len(),
            rows
        );
        let audio_rows = match chunk_index {
            None => (0..rows).map(|row| vec![row]).collect::<Vec<_>>(),
            Some(index) => rows_by_audio(index).into_values().collect(),
        };
        let text_per_audio = chunk_index.is_some() && texts.len() != rows;
        ensure_stage!(
            CohereAsrError::options,
            texts.len()
                == if text_per_audio {
                    audio_rows.len()
                } else {
                    rows
                },
            "{} texts cannot cover {} rows",
            texts.len(),
            rows
        );
        // The rows are independent — each is one chunk's CTC dynamic program
        // over its own logits — so a 900 s audio's thirty chunks align in
        // parallel instead of one after another. `align_row` only reads its own
        // row's inputs, so the results are identical to the serial order.
        let aligned: Vec<RowAlignment> = if text_per_audio {
            audio_rows
                .iter()
                .enumerate()
                .map(|(audio, rows)| {
                    self.align_text_across_chunks(
                        &texts[audio],
                        languages[audio],
                        logits,
                        rows,
                        frames,
                        with_boundary,
                    )
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            (0..rows)
                .into_par_iter()
                .map(|row| {
                    self.align_row(
                        &texts[row],
                        languages[row],
                        &logits[row],
                        &frames[row],
                        with_boundary,
                    )
                })
                .collect::<Result<Vec<_>>>()?
        };
        // `_audio_outputs`: shift each chunk by its start and join its text.
        let mut outputs = Vec::with_capacity(audio_rows.len());
        for (audio, rows) in audio_rows.iter().enumerate() {
            let language = languages[if text_per_audio { audio } else { rows[0] }];
            let mut chunks = Vec::new();
            let mut unaligned = Vec::new();
            let mut errors = Vec::new();
            // One text per audio is already aligned across all of its chunks, so
            // its times are absolute and it contributes one block of words; one
            // text per row needs each chunk's times shifted by its start.
            let plan: Vec<(usize, f64)> = if text_per_audio {
                vec![(audio, 0.0)]
            } else {
                let mut plan = Vec::with_capacity(rows.len());
                let mut offset = 0.0f64;
                for row in rows {
                    plan.push((*row, offset));
                    offset += frames[*row].mel_frames as f64 * self.hop_duration;
                }
                plan
            };
            for (result_index, offset) in plan {
                let result = &aligned[result_index];
                let position = chunks.len() + unaligned.len();
                for word in &result.timed {
                    chunks.push(WordTimestamp {
                        word: word.word.clone(),
                        start_s: round2(offset + word.start_s),
                        end_s: round2(offset + word.end_s),
                    });
                }
                for word in &result.unaligned {
                    unaligned.push(UnalignedWord {
                        text: word.text.clone(),
                        index: position + word.index,
                    });
                }
                if let Some(error) = &result.error {
                    errors.push(error.clone());
                }
            }
            // With one text per audio the text belongs to the audio, not to a
            // row; otherwise each row contributes its own chunk's text.
            let kept: Vec<&str> = if text_per_audio {
                vec![texts[audio].trim()]
                    .into_iter()
                    .filter(|text| !text.is_empty())
                    .collect()
            } else {
                rows.iter()
                    .map(|row| texts[*row].trim())
                    .filter(|text| !text.is_empty())
                    .collect()
            };
            let joined = kept.concat();
            let no_space = language.is_some_and(Language::is_no_space)
                || (language.is_none() && is_chinese_or_japanese_script(&joined));
            outputs.push(AlignedAudio {
                text: kept.join(if no_space { "" } else { " " }),
                chunks,
                unaligned_words: unaligned,
                alignment_error: if errors.is_empty() {
                    None
                } else {
                    Some(errors.join(" "))
                },
            });
        }
        Ok(outputs)
    }
}

/// `round(x, 2)` for the whole 10 ms frame times.
fn round2(value: f64) -> f64 {
    (value * 100.0).round() / 100.0
}

/// `_rows_by_audio`: the batch rows of each audio, in chunk order.
pub fn rows_by_audio(
    index: &[(usize, Option<usize>)],
) -> std::collections::BTreeMap<usize, Vec<usize>> {
    let mut audios: std::collections::BTreeMap<usize, Vec<(usize, usize)>> = Default::default();
    for (row, (sample, chunk)) in index.iter().enumerate() {
        audios
            .entry(*sample)
            .or_default()
            .push((chunk.unwrap_or(0), row));
    }
    audios
        .into_iter()
        .map(|(sample, mut rows)| {
            rows.sort_unstable();
            (sample, rows.into_iter().map(|(_, row)| row).collect())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::CohereAsrConfig;
    use crate::cpu_encoder::CohereEncoderCpu;
    use crate::reference::{Reference, diff};
    use crate::weights::WeightStore;

    fn reference_logits(reference: &Reference) -> AlignmentLogits {
        let timestamp = reference.get("word_timestamp_logits");
        let boundary = reference.get("word_boundary_logits");
        AlignmentLogits {
            word_timestamp: timestamp.data.clone(),
            word_boundary: boundary.data.clone(),
            frames: timestamp.shape[1],
            mel_frames: boundary.shape[1],
            active_classes: None,
        }
    }

    fn words(value: &serde_json::Value) -> Vec<(String, f64, f64)> {
        value["chunks"]
            .as_array()
            .map(|chunks| {
                chunks
                    .iter()
                    .map(|chunk| {
                        (
                            chunk["text"].as_str().unwrap_or("").to_string(),
                            chunk["timestamp"][0].as_f64().unwrap_or(f64::NAN),
                            chunk["timestamp"][1].as_f64().unwrap_or(f64::NAN),
                        )
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    #[test]
    fn heads_match_the_reference() {
        let Some(reference) = Reference::load(&Reference::nano_dir("15s_en_en")) else {
            return;
        };
        let dir = crate::config::tests::nano_dir();
        if !crate::config::is_checkpoint_dir(&dir) {
            eprintln!("skipping: no checkpoint at {}", dir.display());
            return;
        }
        let config = CohereAsrConfig::load(&dir).unwrap();
        let store = WeightStore::load(&dir).unwrap();
        let encoder = CohereEncoderCpu::load(&store, &config.encoder_config).unwrap();
        let heads = AlignmentHeads::load(
            &store,
            &config.encoder_config,
            &config.alignment_head_config,
        )
        .unwrap();
        let features = reference.get("input_features");
        let feature_frames = features.shape[1];
        let features = &features.data[..feature_frames * config.encoder_config.num_mel_bins];
        let mask: Vec<bool> = reference
            .get("attention_mask")
            .data
            .iter()
            .map(|value| *value != 0.0)
            .collect();
        let layers = [
            config.alignment_head_config.word_timestamp_layer,
            config.alignment_head_config.word_boundary_layer,
        ];
        let max_layer = layers.iter().copied().max().unwrap();
        let output = encoder
            .forward(
                features,
                feature_frames,
                Some(&mask),
                Some(max_layer),
                &layers,
            )
            .unwrap();
        let timestamp_hidden = &output.captured[0].1;
        let boundary_hidden = &output.captured[1].1;
        let logits = heads
            .forward(
                timestamp_hidden,
                boundary_hidden,
                output.frames,
                features,
                feature_frames,
                Some(&mask),
            )
            .unwrap();
        let expected = reference.get("word_timestamp_logits");
        let timestamp_diff = diff(&expected.data, &logits.word_timestamp);
        eprintln!("word_timestamp_logits: {timestamp_diff}");
        // The head is a 14965x768 projection of a block whose own `f32` noise is
        // ~4e-4, so a few hundredths on the largest logits is expected.
        assert!(timestamp_diff.max_abs < 2e-1, "{timestamp_diff}");
        let expected = reference.get("word_boundary_logits");
        let boundary_diff = diff(&expected.data, &logits.word_boundary);
        eprintln!("word_boundary_logits: {boundary_diff}");
        assert!(boundary_diff.max_abs < 5e-3, "{boundary_diff}");
    }

    #[test]
    fn timestamps_match_the_reference() {
        let Some(reference) = Reference::load(&Reference::nano_dir("15s_en_en")) else {
            return;
        };
        let dir = crate::config::tests::nano_dir();
        if !crate::config::is_checkpoint_dir(&dir) {
            eprintln!("skipping: no checkpoint at {}", dir.display());
            return;
        }
        let processor = ProcessorConfig::load(&dir).unwrap();
        let tokenizers = Tokenizers::load(&dir).unwrap();
        let aligner = Aligner::new(&tokenizers, &processor);
        let logits = reference_logits(&reference);
        let text = reference.result("generated_text")[0]
            .as_str()
            .unwrap()
            .to_string();
        // `mask_sum` is the valid spectrogram frames; the feature extractor's
        // one extra all-zero frame is padded out of the mask.
        let frames = [RowFrames {
            mel_frames: reference.mask_sum(),
            encoder_frames: logits.frames,
        }];
        for (with_boundary, key) in [(false, "ctc_aligned"), (true, "aligned")] {
            let mut logits = logits.clone();
            if !with_boundary {
                logits.word_boundary.clear();
            }
            let aligned = aligner
                .align_rows(
                    std::slice::from_ref(&text),
                    &[Some(Language::En)],
                    std::slice::from_ref(&logits),
                    &frames,
                    None,
                    with_boundary,
                )
                .unwrap();
            let expected = words(&reference.result(key)[0]);
            let actual: Vec<(String, f64, f64)> = aligned[0]
                .chunks
                .iter()
                .map(|word| (word.word.clone(), word.start_s, word.end_s))
                .collect();
            eprintln!(
                "{key}: {} words ({})",
                actual.len(),
                aligned[0].alignment_error.clone().unwrap_or_default()
            );
            assert_eq!(actual.len(), expected.len(), "{key} word count");
            let mut nudged = 0;
            for (
                index,
                ((actual_word, start, end), (expected_word, expected_start, expected_end)),
            ) in actual.iter().zip(&expected).enumerate()
            {
                assert_eq!(actual_word, expected_word, "{key} word {index}");
                // The word boundary DP maximises a sum of log-sigmoid scores;
                // PyTorch's vectorised logsigmoid differs from libm by one ulp,
                // which can flip a tie by one 10 ms frame.
                let near = |a: f64, b: f64| (a - b).abs() < 1.5e-2;
                if !near(*start, *expected_start) || !near(*end, *expected_end) {
                    panic!(
                        "{key} word {index}: {actual_word} ({start}, {end}) vs ({expected_start}, {expected_end})"
                    );
                }
                if (start - expected_start).abs() > 1e-9 || (end - expected_end).abs() > 1e-9 {
                    nudged += 1;
                }
            }
            if with_boundary {
                assert!(nudged <= 2, "{key}: {nudged} words moved by one frame");
            } else {
                assert_eq!(nudged, 0, "{key}: CTC times must be exact");
            }
        }
    }
}

#[cfg(test)]
mod dp_tests {
    use super::*;

    #[test]
    fn forced_align_places_a_single_label_where_the_head_prefers_it() {
        // 5 frames, 3 classes, one target.
        let log_probs = [
            -0.1f32, -2.0, -2.0, -0.1, -1.0, -2.0, -0.1, -0.2, -2.0, -2.0, -0.1, -2.0, -0.1, -2.0,
            -2.0,
        ];
        let (path, scores) = forced_align(&log_probs, 5, 3, &[1], 0).unwrap();
        assert_eq!(path, vec![0, 0, 0, 1, 0]);
        assert_eq!(scores, vec![-0.1, -0.1, -0.1, -0.1, -0.1]);
        let spans = merge_token_spans(&path, &scores, 0);
        assert_eq!(spans, vec![(3, 4)]);
    }

    #[test]
    fn forced_align_keeps_repeated_labels_apart() {
        // "aa" over 4 frames: the two labels must be two runs, so a blank has to
        // sit between them.
        let log_probs = [
            -2.0f32, -0.1, -2.0, -0.1, -2.0, -0.1, -2.0, -0.1, -2.0, -0.1, -2.0, -0.1,
        ];
        let (path, scores) = forced_align(&log_probs, 4, 3, &[1, 1], 0).unwrap();
        let spans = merge_token_spans(&path, &scores, 0);
        assert_eq!(spans.len(), 2, "{path:?}");
        assert_eq!(path.iter().filter(|label| **label == 1).count(), 2);
    }

    #[test]
    fn forced_align_is_invariant_to_a_constant_log_prob_offset() {
        // The nano head's degenerate row puts every frame's log-probabilities
        // near -690 (see `forced_align`): the same path must come out with and
        // without the offset, however long the sequence. At 50k frames the
        // un-recentred scores reach ~-3.4e7, where `f32` addition rounds away
        // the 0.5 advantage of the peak frame and the label lands elsewhere.
        const FRAMES: usize = 50_000;
        const PEAK: usize = 40_000;
        let build = |offset: f32| {
            let mut log_probs = vec![0.0f32; FRAMES * 3];
            for row in log_probs.as_chunks_mut::<3>().0 {
                *row = [-0.1 - offset, -2.0 - offset, -2.0 - offset];
            }
            let peak = &mut log_probs[PEAK * 3..PEAK * 3 + 3];
            peak[1] = 0.4 - offset;
            log_probs
        };
        let (want_path, _) = forced_align(&build(0.0), FRAMES, 3, &[1], 0).unwrap();
        let (path, scores) = forced_align(&build(690.0), FRAMES, 3, &[1], 0).unwrap();
        assert_eq!(path, want_path);
        assert_eq!(merge_token_spans(&path, &scores, 0), vec![(PEAK, PEAK + 1)]);
    }

    #[test]
    fn merge_token_spans_drops_blanks_and_merges_runs() {
        let spans = merge_token_spans(&[5, 5, 0, 7, 7, 7, 0, 0], &[], 0);
        assert_eq!(spans, vec![(0, 2), (3, 6)]);
    }

    #[test]
    fn word_boundaries_stay_within_the_window() {
        // 20 frames, one word anchored at (5, 10), 3 frames per side.
        let start_scores: Vec<f32> = (0..20).map(|frame| -(frame as f32) * 0.01).collect();
        let end_scores: Vec<f32> = (0..20).map(|frame| (frame as f32) * 0.001).collect();
        let places =
            place_word_boundaries(&start_scores, &end_scores, &[(5, 10)], 3.0, 0.05, 2).unwrap();
        assert_eq!(places.len(), 1);
        let (start, end) = places[0];
        assert!((2..=8).contains(&start), "{start}");
        assert!((7..=13).contains(&end), "{end}");
        assert!(end >= start + 2);
    }

    #[test]
    fn word_boundaries_reject_an_impossible_placement() {
        // Two words, each needing 10 frames, in an 8-frame window.
        let scores = vec![0.0f32; 8];
        assert!(
            place_word_boundaries(&scores, &scores, &[(1, 2), (3, 4)], 8.0, 0.05, 10).is_none()
        );
    }

    #[test]
    fn fold_repeated_runs_collapses_humming_while_preserving_prefix_and_suffix() {
        let mut words: Vec<(String, Vec<usize>)> = vec![
            ("前1".into(), vec![10]),
            ("前2".into(), vec![11]),
            ("前3".into(), vec![12]),
        ];
        for _ in 0..458 {
            words.push(("ラ".into(), vec![50]));
        }
        words.push(("後1".into(), vec![20]));
        words.push(("後2".into(), vec![21]));

        // 463 labels + 457 repeats = 920 > 808 (2 * 404 frames).
        let (lbls, reps) = ctc_cost(&words);
        assert_eq!((lbls, reps), (463, 457));
        let folded = fold_repeated_runs(&words, 808).expect("run folds cleanly");
        assert!(folded.labels.len() + folded.repeats <= 808);
        assert_eq!(folded.collapsed_runs, 1);
        assert_eq!(folded.collapsed_words, 450); // 458 -> 8 anchor copies
        // Prefix and suffix words stay 1-to-1 untouched.
        assert_eq!(folded.words[0].0, "前1");
        assert_eq!(folded.words[2].0, "前3");
        assert_eq!(folded.words[folded.words.len() - 2].0, "後1");
        assert_eq!(folded.words[folded.words.len() - 1].0, "後2");
    }

    #[test]
    fn fold_repeated_runs_returns_none_when_no_repeats_exist() {
        let words: Vec<(String, Vec<usize>)> =
            (0..100).map(|i| (format!("w{i}"), vec![i + 1])).collect();
        assert!(fold_repeated_runs(&words, 50).is_none());
    }
}
