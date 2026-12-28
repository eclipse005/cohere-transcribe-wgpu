//! CPU (f32) decoder of `cohere_asr_v2`: prefill, single-token steps, greedy
//! decoding and HuggingFace-compatible beam search.
//!
//! The decoder is a pre-norm Transformer with grouped-query self-attention
//! (per-head QK RMSNorm before RoPE), cross-attention over the projected
//! encoder output (no RoPE, per-head QK RMSNorm), a SwiGLU feed-forward and a
//! tied output projection.
//!
//! The KV caches are preallocated once per decode call (`[slots, max_len,
//! kv_heads * head_dim]`), so a step writes one row per layer per slot and
//! never allocates.

use rayon::prelude::*;

use crate::config::DecoderConfig;
use crate::cpu_ops::{
    Activation, Dense, KvLayout, KvPlane, LinearInput, RopeTable, Vector, attention_gqa,
    attention_gqa_step, rms_norm_rows,
};
use crate::error::{CohereAsrError, Result, ensure_stage};
use crate::weights::WeightStore;

/// One pre-norm SwiGLU feed-forward of the decoder.
struct FeedForward {
    gate: Dense,
    up: Dense,
    down: Dense,
    gate_bias: Option<Vector>,
    up_bias: Option<Vector>,
    down_bias: Option<Vector>,
}

impl FeedForward {
    fn load(store: &WeightStore, prefix: &str, bias: bool) -> Result<Self> {
        let bias_of = |suffix: &str| -> Result<Option<Vector>> {
            if bias {
                Vector::optional(store, &format!("{prefix}.{suffix}.bias"))
            } else {
                Ok(None)
            }
        };
        Ok(Self {
            gate: Dense::from_store(store, &format!("{prefix}.gate_proj.weight"))?,
            up: Dense::from_store(store, &format!("{prefix}.up_proj.weight"))?,
            down: Dense::from_store(store, &format!("{prefix}.down_proj.weight"))?,
            gate_bias: bias_of("gate_proj")?,
            up_bias: bias_of("up_proj")?,
            down_bias: bias_of("down_proj")?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_into(
        &self,
        x: &[f32],
        rows: usize,
        y: &mut [f32],
        gate_buf: &mut [f32],
        up_buf: &mut [f32],
        activation: Activation,
        dst_scale: f32,
    ) {
        let intermediate = self.gate.rows();
        {
            let mut input = LinearInput::new(x, rows);
            input.project(
                &self.gate,
                &mut gate_buf[..rows * intermediate],
                self.gate_bias.as_ref().map(Vector::as_slice),
            );
            input.project(
                &self.up,
                &mut up_buf[..rows * intermediate],
                self.up_bias.as_ref().map(Vector::as_slice),
            );
        }
        let gate = &mut gate_buf[..rows * intermediate];
        let up = &up_buf[..rows * intermediate];
        if rows == 1 {
            for (g, u) in gate.iter_mut().zip(up) {
                *g = activation.apply(*g) * u;
            }
        } else {
            gate.par_chunks_mut(intermediate)
                .zip(up.par_chunks(intermediate))
                .for_each(|(g, u)| {
                    for (g, u) in g.iter_mut().zip(u) {
                        *g = activation.apply(*g) * u;
                    }
                });
        }
        self.down.linear_with(
            gate,
            rows,
            y,
            self.down_bias.as_ref().map(Vector::as_slice),
            dst_scale,
            1.0,
        );
    }
}

/// Causal grouped-query self-attention with per-head QK RMSNorm and RoPE.
struct SelfAttention {
    q: Dense,
    k: Dense,
    v: Dense,
    o: Dense,
    q_bias: Option<Vector>,
    k_bias: Option<Vector>,
    v_bias: Option<Vector>,
    o_bias: Option<Vector>,
    q_norm: Vector,
    k_norm: Vector,
}

/// Cross-attention over the encoder output (no rotary embedding).
struct CrossAttention {
    q: Dense,
    k: Dense,
    v: Dense,
    o: Dense,
    q_bias: Option<Vector>,
    k_bias: Option<Vector>,
    v_bias: Option<Vector>,
    o_bias: Option<Vector>,
    q_norm: Vector,
    k_norm: Vector,
}

struct DecoderLayer {
    self_attn: SelfAttention,
    cross_attn: CrossAttention,
    mlp: FeedForward,
    input_layernorm: Vector,
    post_attention_layernorm: Vector,
    final_layernorm: Vector,
}

impl DecoderLayer {
    fn load(store: &WeightStore, index: usize, config: &DecoderConfig) -> Result<Self> {
        let prefix = format!("model.decoder.layers.{index}");
        let bias_of = |suffix: &str| -> Result<Option<Vector>> {
            if config.attention_bias {
                Vector::optional(store, &format!("{prefix}.{suffix}.bias"))
            } else {
                Ok(None)
            }
        };
        Ok(Self {
            self_attn: SelfAttention {
                q: Dense::from_store(store, &format!("{prefix}.self_attn.q_proj.weight"))?,
                k: Dense::from_store(store, &format!("{prefix}.self_attn.k_proj.weight"))?,
                v: Dense::from_store(store, &format!("{prefix}.self_attn.v_proj.weight"))?,
                o: Dense::from_store(store, &format!("{prefix}.self_attn.o_proj.weight"))?,
                q_bias: bias_of("self_attn.q_proj")?,
                k_bias: bias_of("self_attn.k_proj")?,
                v_bias: bias_of("self_attn.v_proj")?,
                o_bias: bias_of("self_attn.o_proj")?,
                q_norm: Vector::from_store(store, &format!("{prefix}.self_attn.q_norm.weight"))?,
                k_norm: Vector::from_store(store, &format!("{prefix}.self_attn.k_norm.weight"))?,
            },
            cross_attn: CrossAttention {
                q: Dense::from_store(store, &format!("{prefix}.encoder_attn.q_proj.weight"))?,
                k: Dense::from_store(store, &format!("{prefix}.encoder_attn.k_proj.weight"))?,
                v: Dense::from_store(store, &format!("{prefix}.encoder_attn.v_proj.weight"))?,
                o: Dense::from_store(store, &format!("{prefix}.encoder_attn.o_proj.weight"))?,
                q_bias: bias_of("encoder_attn.q_proj")?,
                k_bias: bias_of("encoder_attn.k_proj")?,
                v_bias: bias_of("encoder_attn.v_proj")?,
                o_bias: bias_of("encoder_attn.o_proj")?,
                q_norm: Vector::from_store(store, &format!("{prefix}.encoder_attn.q_norm.weight"))?,
                k_norm: Vector::from_store(store, &format!("{prefix}.encoder_attn.k_norm.weight"))?,
            },
            mlp: FeedForward::load(store, &format!("{prefix}.mlp"), config.mlp_bias)?,
            input_layernorm: Vector::from_store(
                store,
                &format!("{prefix}.input_layernorm.weight"),
            )?,
            post_attention_layernorm: Vector::from_store(
                store,
                &format!("{prefix}.post_attention_layernorm.weight"),
            )?,
            final_layernorm: Vector::from_store(
                store,
                &format!("{prefix}.final_layernorm.weight"),
            )?,
        })
    }
}

/// Preallocated head-major key/value caches for one decode call.
///
/// Self-attention K/V are stored per layer as `[slots, kv_heads, max_len,
/// head_dim]` so appending a new token writes `kv_heads` tiny slices directly
/// and single-token attention reads straight from the cache with zero history
/// copying. Cross-attention K/V are stored per layer and per source chunk as
/// `[heads, src_frames, head_dim]`, with `slot_source[slot]` mapping each
/// decode lane to its source chunk (shared across beams, or 1:1 across chunks
/// in batched greedy decode).
pub struct DecoderCache {
    /// `[layers]`, each `[slots, kv_heads, max_len, head_dim]`.
    self_k: Vec<Vec<f32>>,
    self_v: Vec<Vec<f32>>,
    /// `[layers][src_lane]`, each `[heads, source_frames[src_lane], head_dim]`.
    cross_k: Vec<Vec<Vec<f32>>>,
    cross_v: Vec<Vec<Vec<f32>>>,
    source_frames: Vec<usize>,
    slot_source: Vec<usize>,
    slots: usize,
    max_len: usize,
    kv_heads: usize,
    head_dim: usize,
    tokens: usize,
}

impl DecoderCache {
    /// How many tokens each slot has decoded (all slots advance together).
    pub fn len(&self) -> usize {
        self.tokens
    }

    pub fn is_empty(&self) -> bool {
        self.tokens == 0
    }

    pub fn slots(&self) -> usize {
        self.slots
    }

    /// Copy `src` lane `from` onto lane `to` (beam reordering).
    pub fn copy_lane(&mut self, from: usize, to: usize) {
        if from == to {
            return;
        }
        let width = self.kv_heads * self.max_len * self.head_dim;
        for layer in 0..self.self_k.len() {
            let source = self.self_k[layer][from * width..(from + 1) * width].to_vec();
            self.self_k[layer][to * width..(to + 1) * width].copy_from_slice(&source);
            let source = self.self_v[layer][from * width..(from + 1) * width].to_vec();
            self.self_v[layer][to * width..(to + 1) * width].copy_from_slice(&source);
        }
    }

    pub fn clear(&mut self) {
        self.tokens = 0;
    }
}

/// Reusable activation scratch for batched CPU decode steps and prefills.
struct DecoderScratch {
    normed: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
}

impl DecoderScratch {
    fn new(
        max_rows: usize,
        hidden: usize,
        q_width: usize,
        kv_width: usize,
        intermediate: usize,
    ) -> Self {
        Self {
            normed: vec![0.0; max_rows * hidden],
            q: vec![0.0; max_rows * q_width],
            k: vec![0.0; max_rows * kv_width],
            v: vec![0.0; max_rows * kv_width],
            attn: vec![0.0; max_rows * q_width],
            gate: vec![0.0; max_rows * intermediate],
            up: vec![0.0; max_rows * intermediate],
        }
    }
}

/// The CPU decoder.
pub struct CohereDecoderCpu {
    embed: Dense,
    layers: Vec<DecoderLayer>,
    norm: Vector,
    bridge: Dense,
    bridge_bias: Option<Vector>,
    rope: RopeTable,
    activation: Activation,
    config: DecoderConfig,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    hidden: usize,
    vocab: usize,
    scale: f32,
    eps: f32,
}

/// Logits of a decode step: `[slots, vocab]`.
pub type StepLogits = Vec<f32>;

impl CohereDecoderCpu {
    pub fn load(store: &WeightStore, config: &DecoderConfig) -> Result<Self> {
        let embed = Dense::from_store(store, "model.decoder.embed_tokens.weight")?;
        ensure_stage!(
            CohereAsrError::weights,
            embed.rows() == config.vocab_size && embed.cols() == config.hidden_size,
            "embed_tokens is [{}x{}], expected [{}x{}]",
            embed.rows(),
            embed.cols(),
            config.vocab_size,
            config.hidden_size
        );
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for index in 0..config.num_hidden_layers {
            layers.push(DecoderLayer::load(store, index, config)?);
        }
        let head_dim = config.head_dim();
        Ok(Self {
            embed,
            layers,
            norm: Vector::from_store(store, "model.decoder.norm.weight")?,
            bridge: Dense::from_store(store, "multi_modal_projector.linear.weight")?,
            bridge_bias: Vector::optional(store, "multi_modal_projector.linear.bias")?,
            rope: RopeTable::new(
                head_dim,
                config.rope_theta(),
                config.max_position_embeddings,
            )?,
            activation: Activation::from_name(&config.hidden_act, "decoder hidden_act")?,
            heads: config.num_attention_heads,
            kv_heads: config.num_key_value_heads,
            head_dim,
            hidden: config.hidden_size,
            vocab: config.vocab_size,
            scale: (head_dim as f32).powf(-0.5),
            eps: config.rms_norm_eps as f32,
            config: config.clone(),
        })
    }

    pub fn config(&self) -> &DecoderConfig {
        &self.config
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab
    }

    pub fn hidden_size(&self) -> usize {
        self.hidden
    }

    /// `multi_modal_projector`: `[frames, encoder_hidden] -> [frames, hidden]`.
    pub fn bridge(&self, encoder_hidden: &[f32], frames: usize) -> Result<Vec<f32>> {
        ensure_stage!(
            CohereAsrError::weights,
            self.bridge.cols() == 0 || encoder_hidden.len() == frames * self.bridge.cols(),
            "bridge got {} values for {frames} frames of width {}",
            encoder_hidden.len(),
            self.bridge.cols()
        );
        Ok(self.bridge.linear_alloc(
            encoder_hidden,
            frames,
            self.bridge_bias.as_ref().map(Vector::as_slice),
        ))
    }

    /// A cache for `slots` decode lanes of at most `max_len` tokens each, all
    /// sharing one cross-attention source of `source_frames` encoder frames.
    pub fn cache(&self, slots: usize, max_len: usize, source_frames: usize) -> DecoderCache {
        self.cache_for_sources(slots, max_len, &[source_frames], vec![0; slots])
    }

    /// A cache for `slots` decode lanes reading from per-chunk cross-attention
    /// sources (`source_frames.len()` chunks, mapped by `slot_source`).
    pub fn cache_for_sources(
        &self,
        slots: usize,
        max_len: usize,
        source_frames: &[usize],
        slot_source: Vec<usize>,
    ) -> DecoderCache {
        let width = self.kv_heads * self.head_dim;
        let cross_width = self.heads * self.head_dim;
        let cross_template: Vec<Vec<f32>> = source_frames
            .iter()
            .map(|&frames| vec![0.0; frames * cross_width])
            .collect();
        DecoderCache {
            self_k: vec![vec![0.0; slots * max_len * width]; self.layers.len()],
            self_v: vec![vec![0.0; slots * max_len * width]; self.layers.len()],
            cross_k: vec![cross_template.clone(); self.layers.len()],
            cross_v: vec![cross_template; self.layers.len()],
            source_frames: source_frames.to_vec(),
            slot_source,
            slots,
            max_len,
            kv_heads: self.kv_heads,
            head_dim: self.head_dim,
            tokens: 0,
        }
    }

    /// Precompute every layer's cross-attention K and V for one `bridge`.
    pub fn prime_cross(
        &self,
        cache: &mut DecoderCache,
        bridge: &[f32],
        frames: usize,
    ) -> Result<()> {
        self.prime_cross_batch(cache, &[bridge], &[frames])
    }

    /// Precompute every layer's cross-attention K and V across multiple chunk
    /// bridges in one batched pass per layer, reading every weight matrix once.
    pub fn prime_cross_batch(
        &self,
        cache: &mut DecoderCache,
        bridges: &[&[f32]],
        frames: &[usize],
    ) -> Result<()> {
        let (heads, dim) = (self.heads, self.head_dim);
        ensure_stage!(
            CohereAsrError::options,
            !bridges.is_empty()
                && bridges.len() == frames.len()
                && bridges.len() == cache.source_frames.len(),
            "cross-attention batch mismatch: {} bridges, {} frame counts, {} cache sources",
            bridges.len(),
            frames.len(),
            cache.source_frames.len()
        );
        let mut total_frames = 0usize;
        for (i, (bridge, &f)) in bridges.iter().zip(frames).enumerate() {
            ensure_stage!(
                CohereAsrError::options,
                bridge.len() == f * self.hidden && f > 0 && f == cache.source_frames[i],
                "cross-attention chunk {i} got {} values for {f} frames (cache expects {})",
                bridge.len(),
                cache.source_frames[i]
            );
            total_frames += f;
        }
        let packed_owned: Vec<f32>;
        let packed: &[f32] = if bridges.len() == 1 {
            bridges[0]
        } else {
            let mut buf = Vec::with_capacity(total_frames * self.hidden);
            for bridge in bridges {
                buf.extend_from_slice(bridge);
            }
            packed_owned = buf;
            &packed_owned
        };
        let cross_width = heads * dim;
        let mut key_buf = vec![0.0f32; total_frames * cross_width];
        let mut val_buf = vec![0.0f32; total_frames * cross_width];
        let mut input = LinearInput::new(packed, total_frames);
        for (layer, weights) in self.layers.iter().enumerate() {
            input.project(
                &weights.cross_attn.k,
                &mut key_buf,
                weights.cross_attn.k_bias.as_ref().map(Vector::as_slice),
            );
            rms_norm_rows(
                &mut key_buf,
                total_frames * heads,
                weights.cross_attn.k_norm.as_slice(),
                self.eps,
            );
            input.project(
                &weights.cross_attn.v,
                &mut val_buf,
                weights.cross_attn.v_bias.as_ref().map(Vector::as_slice),
            );
            let mut base = 0usize;
            for (src_idx, &f) in frames.iter().enumerate() {
                let k_slice = &key_buf[base * cross_width..(base + f) * cross_width];
                let v_slice = &val_buf[base * cross_width..(base + f) * cross_width];
                transpose_heads(k_slice, f, heads, dim, &mut cache.cross_k[layer][src_idx]);
                transpose_heads(v_slice, f, heads, dim, &mut cache.cross_v[layer][src_idx]);
                base += f;
            }
        }
        Ok(())
    }

    /// Project the final hidden states to vocabulary logits.
    pub fn logits(&self, hidden: &[f32], rows: usize) -> Vec<f32> {
        self.embed.linear_alloc(hidden, rows, None)
    }
}

/// Transpose `[rows, heads * dim]` into per-head `[heads, rows, dim]`.
fn transpose_heads(source: &[f32], rows: usize, heads: usize, dim: usize, out: &mut [f32]) {
    debug_assert_eq!(source.len(), rows * heads * dim);
    debug_assert_eq!(out.len(), rows * heads * dim);
    for head in 0..heads {
        for row in 0..rows {
            let dst = head * rows * dim + row * dim;
            let src = row * heads * dim + head * dim;
            out[dst..dst + dim].copy_from_slice(&source[src..src + dim]);
        }
    }
}

impl CohereDecoderCpu {
    /// Run one token per lane (`cache.len()` is each lane's position) or, on
    /// the first call, one prompt per lane, and return every lane's hidden
    /// states, `[slots * rows, hidden]`.
    fn forward(&self, cache: &mut DecoderCache, tokens: &[Vec<u32>]) -> Result<Vec<f32>> {
        let active: Vec<usize> = (0..cache.slots).collect();
        let slices: Vec<&[u32]> = tokens.iter().map(Vec::as_slice).collect();
        self.run_layers_active(cache, &active, &slices, None, None)
    }

    /// Batched layer stack over `active_slots`, reading every weight matrix once
    /// across all active lanes and writing new KV entries directly into the
    /// head-major cache with zero history copying.
    fn run_layers_active(
        &self,
        cache: &mut DecoderCache,
        active_slots: &[usize],
        tokens: &[&[u32]],
        scratch: Option<&mut DecoderScratch>,
        mut capture: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<Vec<f32>> {
        ensure_stage!(
            CohereAsrError::options,
            !active_slots.is_empty() && tokens.len() == active_slots.len(),
            "the decoder got {} token rows for {} active lanes",
            tokens.len(),
            active_slots.len()
        );
        let rows = tokens[0].len();
        ensure_stage!(
            CohereAsrError::options,
            rows > 0 && tokens.iter().all(|lane| lane.len() == rows),
            "every lane must decode the same number of tokens"
        );
        let start = cache.tokens;
        ensure_stage!(
            CohereAsrError::options,
            start + rows <= cache.max_len,
            "the cache holds {} tokens, {} more would overflow {}",
            start,
            rows,
            cache.max_len
        );
        let (heads, kv_heads, dim, hidden) =
            (self.heads, self.kv_heads, self.head_dim, self.hidden);
        let active_n = active_slots.len();
        let total_rows = active_n * rows;
        let q_width = heads * dim;
        let kv_width = kv_heads * dim;
        let intermediate = self.layers.first().map_or(0, |l| l.mlp.gate.rows());

        let mut x = vec![0.0f32; total_rows * hidden];
        for (i, lane_tokens) in tokens.iter().enumerate() {
            for (r, &token) in lane_tokens.iter().enumerate() {
                ensure_stage!(
                    CohereAsrError::options,
                    (token as usize) < self.vocab,
                    "token {token} is outside the vocabulary of {}",
                    self.vocab
                );
                let row_idx = i * rows + r;
                self.embed.widen_row_into(
                    token as usize,
                    &mut x[row_idx * hidden..(row_idx + 1) * hidden],
                );
            }
        }

        let mut local_scratch;
        let sc = match scratch {
            Some(s) if s.normed.len() >= total_rows * hidden => s,
            _ => {
                local_scratch =
                    DecoderScratch::new(total_rows, hidden, q_width, kv_width, intermediate);
                &mut local_scratch
            }
        };

        let total_kv = start + rows;
        let slot_kv_stride = kv_heads * cache.max_len * dim;
        let head_kv_stride = cache.max_len * dim;
        let self_layout = KvLayout {
            key_stride: dim,
            head_stride: head_kv_stride,
        };

        for (layer_index, layer) in self.layers.iter().enumerate() {
            let normed = &mut sc.normed[..total_rows * hidden];
            let q = &mut sc.q[..total_rows * q_width];
            let k = &mut sc.k[..total_rows * kv_width];
            let v = &mut sc.v[..total_rows * kv_width];
            let attn = &mut sc.attn[..total_rows * q_width];

            // 1. Self-attention projections across all active lanes at once.
            normed.copy_from_slice(&x);
            rms_norm_rows(
                normed,
                total_rows,
                layer.input_layernorm.as_slice(),
                self.eps,
            );
            {
                let mut input = LinearInput::new(normed, total_rows);
                input.project(
                    &layer.self_attn.q,
                    q,
                    layer.self_attn.q_bias.as_ref().map(Vector::as_slice),
                );
                input.project(
                    &layer.self_attn.k,
                    k,
                    layer.self_attn.k_bias.as_ref().map(Vector::as_slice),
                );
                input.project(
                    &layer.self_attn.v,
                    v,
                    layer.self_attn.v_bias.as_ref().map(Vector::as_slice),
                );
            }
            rms_norm_rows(
                q,
                total_rows * heads,
                layer.self_attn.q_norm.as_slice(),
                self.eps,
            );
            rms_norm_rows(
                k,
                total_rows * kv_heads,
                layer.self_attn.k_norm.as_slice(),
                self.eps,
            );
            for i in 0..active_n {
                self.rope.apply(
                    &mut q[i * rows * q_width..(i + 1) * rows * q_width],
                    rows,
                    heads,
                    start,
                );
                self.rope.apply(
                    &mut k[i * rows * kv_width..(i + 1) * rows * kv_width],
                    rows,
                    kv_heads,
                    start,
                );
            }

            // Scatter new K/V directly into head-major `[slot, kv_head, max_len, dim]`.
            let self_k_layer = &mut cache.self_k[layer_index];
            let self_v_layer = &mut cache.self_v[layer_index];
            for (i, &slot) in active_slots.iter().enumerate() {
                let slot_base = slot * slot_kv_stride;
                for r in 0..rows {
                    let pos = start + r;
                    let src_row = (i * rows + r) * kv_width;
                    for kh in 0..kv_heads {
                        let dst = slot_base + kh * head_kv_stride + pos * dim;
                        let src = src_row + kh * dim;
                        self_k_layer[dst..dst + dim].copy_from_slice(&k[src..src + dim]);
                        self_v_layer[dst..dst + dim].copy_from_slice(&v[src..src + dim]);
                    }
                }
            }

            // Self-attention: zero-copy head-major step or prefill GEMM.
            if rows == 1 {
                let planes: Vec<KvPlane<'_>> = active_slots
                    .iter()
                    .map(|&slot| {
                        let base = slot * slot_kv_stride;
                        KvPlane {
                            key: &cache.self_k[layer_index][base..base + slot_kv_stride],
                            value: &cache.self_v[layer_index][base..base + slot_kv_stride],
                            keys: total_kv,
                            stride: cache.max_len,
                        }
                    })
                    .collect();
                attention_gqa_step(q, &planes, heads, kv_heads, dim, self.scale, attn);
            } else {
                for (i, &slot) in active_slots.iter().enumerate() {
                    let base = slot * slot_kv_stride;
                    attention_gqa(
                        &q[i * rows * q_width..(i + 1) * rows * q_width],
                        &cache.self_k[layer_index][base..base + slot_kv_stride],
                        &cache.self_v[layer_index][base..base + slot_kv_stride],
                        rows,
                        total_kv,
                        heads,
                        kv_heads,
                        dim,
                        self.scale,
                        true,
                        start,
                        None,
                        &mut attn[i * rows * q_width..(i + 1) * rows * q_width],
                        self_layout,
                    );
                }
            }
            // Fused residual add into `x`.
            layer.self_attn.o.linear_with(
                attn,
                total_rows,
                &mut x,
                layer.self_attn.o_bias.as_ref().map(Vector::as_slice),
                1.0,
                1.0,
            );

            // 2. Cross-attention over primed head-major encoder K/V.
            normed.copy_from_slice(&x);
            rms_norm_rows(
                normed,
                total_rows,
                layer.post_attention_layernorm.as_slice(),
                self.eps,
            );
            layer.cross_attn.q.linear(
                normed,
                total_rows,
                q,
                layer.cross_attn.q_bias.as_ref().map(Vector::as_slice),
            );
            rms_norm_rows(
                q,
                total_rows * heads,
                layer.cross_attn.q_norm.as_slice(),
                self.eps,
            );
            if rows == 1 {
                let planes: Vec<KvPlane<'_>> = active_slots
                    .iter()
                    .map(|&slot| {
                        let src = cache.slot_source[slot];
                        let src_frames = cache.source_frames[src];
                        KvPlane {
                            key: &cache.cross_k[layer_index][src],
                            value: &cache.cross_v[layer_index][src],
                            keys: src_frames,
                            stride: src_frames,
                        }
                    })
                    .collect();
                attention_gqa_step(q, &planes, heads, heads, dim, self.scale, attn);
            } else {
                for (i, &slot) in active_slots.iter().enumerate() {
                    let src = cache.slot_source[slot];
                    let src_frames = cache.source_frames[src];
                    attention_gqa(
                        &q[i * rows * q_width..(i + 1) * rows * q_width],
                        &cache.cross_k[layer_index][src],
                        &cache.cross_v[layer_index][src],
                        rows,
                        src_frames,
                        heads,
                        heads,
                        dim,
                        self.scale,
                        false,
                        0,
                        None,
                        &mut attn[i * rows * q_width..(i + 1) * rows * q_width],
                        KvLayout::head_major(src_frames, dim),
                    );
                }
            }
            layer.cross_attn.o.linear_with(
                attn,
                total_rows,
                &mut x,
                layer.cross_attn.o_bias.as_ref().map(Vector::as_slice),
                1.0,
                1.0,
            );

            // 3. SwiGLU feed-forward with fused residual add into `x`.
            normed.copy_from_slice(&x);
            rms_norm_rows(
                normed,
                total_rows,
                layer.final_layernorm.as_slice(),
                self.eps,
            );
            layer.mlp.forward_into(
                normed,
                total_rows,
                &mut x,
                &mut sc.gate,
                &mut sc.up,
                self.activation,
                1.0,
            );

            if let Some(capture) = capture.as_deref_mut() {
                capture.push(x.clone());
            }
        }
        cache.tokens = total_kv;
        rms_norm_rows(&mut x, total_rows, self.norm.as_slice(), self.eps);
        Ok(x)
    }

    /// Prefill every lane's prompt, returning every position's hidden state
    /// (`[slots * prompt_len, hidden]`, the final norm applied).
    pub fn prefill_all(
        &self,
        cache: &mut DecoderCache,
        bridge: &[f32],
        source_frames: usize,
        prompts: &[Vec<u32>],
    ) -> Result<Vec<f32>> {
        self.prime_cross(cache, bridge, source_frames)?;
        self.forward(cache, prompts)
    }

    /// Prefill every lane's prompt and return the last position's logits,
    /// `[slots, vocab]`.
    pub fn prefill(
        &self,
        cache: &mut DecoderCache,
        bridge: &[f32],
        source_frames: usize,
        prompts: &[Vec<u32>],
    ) -> Result<Vec<f32>> {
        let hidden = self.prefill_all(cache, bridge, source_frames, prompts)?;
        let rows = prompts.first().map(Vec::len).unwrap_or(0);
        let mut last = vec![0.0f32; cache.slots * self.hidden];
        for slot in 0..cache.slots {
            let from = slot * rows * self.hidden + (rows - 1) * self.hidden;
            last[slot * self.hidden..(slot + 1) * self.hidden]
                .copy_from_slice(&hidden[from..from + self.hidden]);
        }
        Ok(self.logits(&last, cache.slots))
    }

    /// One decoding step, one token per lane.
    pub fn step(&self, cache: &mut DecoderCache, tokens: &[u32]) -> Result<Vec<f32>> {
        let lanes: Vec<Vec<u32>> = tokens.iter().map(|token| vec![*token]).collect();
        let hidden = self.forward(cache, &lanes)?;
        Ok(self.logits(&hidden, cache.slots))
    }
}

/// Loop-breaking decode constraint that prevents autoregressive humming/music
/// attractors (single-token runs, short multi-token cycles, and recent-window
/// token dominance) while leaving normal speech untouched.
///
/// Enforced natively on every step across GPU pipelined greedy decoding
/// (`argmax_step.wgsl`), GPU beam search, CPU greedy decoding, and CPU beam
/// search using identical rules and a 64-token sliding history window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RepetitionGuard {
    /// Maximum consecutive repetitions of one token (`p = 1`) before masking
    /// it out on the next step (`0` disables the single-token rule).
    pub max_single_repeat: u32,
    /// Maximum multi-token cycle period (`p = 2..=max_cycle_period`, capped at
    /// `12`) checked for consecutive periodic loops.
    pub max_cycle_period: u32,
    /// Consecutive full cycles of period `p` required before masking the next
    /// token of the cycle (for `p > 6`, capped at `min(val, 3)` so every check
    /// fits inside the 64-token history window).
    pub max_cycle_repeats: u32,
    /// Sliding 48-token dominance cap: once at least 48 tokens have been
    /// generated, any of the last two tokens that already accounts for
    /// `>= max_window_count` tokens in the last 48 is masked out (`0` disables
    /// window dominance).
    pub max_window_count: u32,
}

impl RepetitionGuard {
    /// Length of the circular history buffer shared by CPU and GPU.
    pub const HISTORY_CAP: usize = 64;
    /// Length of the sliding window checked for single-token dominance.
    pub const WINDOW_LEN: usize = 48;
    /// Maximum multi-token cycle period supported by both CPU and GPU.
    pub const MAX_PERIOD: usize = 12;

    /// Guard disabled: raw unmodified greedy / beam decoding.
    pub const OFF: Self = Self {
        max_single_repeat: 0,
        max_cycle_period: 0,
        max_cycle_repeats: 0,
        max_window_count: 0,
    };

    /// Default loop-breaking thresholds tuned to catch singing/humming
    /// attractors while never triggering on normal speech across all 14
    /// supported languages.
    pub const DEFAULT: Self = Self {
        max_single_repeat: 10,
        max_cycle_period: 12,
        max_cycle_repeats: 4,
        max_window_count: 28,
    };

    /// Whether any rule of the guard is active.
    pub const fn is_enabled(self) -> bool {
        self.max_single_repeat > 0
            || (self.max_cycle_period >= 2 && self.max_cycle_repeats >= 2)
            || self.max_window_count > 0
    }

    /// Tokens masked out for the next decode step given the tokens generated so
    /// far (excluding the prompt). Never masks `eos` or `pad`.
    ///
    /// Mirrors `src/shaders/argmax_step.wgsl` bit-for-bit.
    pub fn banned_tokens(self, generated: &[u32], eos: u32, pad: u32) -> ([u32; 16], usize) {
        let mut out = [0u32; 16];
        let mut count = 0usize;
        if !self.is_enabled() || generated.is_empty() {
            return (out, 0);
        }
        let hist = &generated[generated.len().saturating_sub(Self::HISTORY_CAP)..];
        let n = hist.len();
        let mut push = |tok: u32| {
            if tok == eos || tok == pad || count >= out.len() {
                return;
            }
            if !out[..count].contains(&tok) {
                out[count] = tok;
                count += 1;
            }
        };

        // 1. Single-token consecutive run (`p = 1`).
        if self.max_single_repeat > 0 {
            let r1 = (self.max_single_repeat as usize).min(Self::HISTORY_CAP);
            if n >= r1 {
                let last = hist[n - 1];
                if hist[n - r1..n - 1].iter().all(|&t| t == last) {
                    push(last);
                }
            }
        }

        // 2. Multi-token consecutive periodic cycles (`p = 2..=12`).
        if self.max_cycle_period >= 2 && self.max_cycle_repeats >= 2 {
            let max_p = (self.max_cycle_period as usize).min(Self::MAX_PERIOD);
            for per in 2..=max_p {
                let mut reps = if per > 6 {
                    self.max_cycle_repeats.min(3) as usize
                } else {
                    self.max_cycle_repeats as usize
                };
                reps = reps.min(Self::HISTORY_CAP / per);
                let need = per * reps;
                if reps < 2 || n < need {
                    continue;
                }
                // A constant run is handled by `p = 1` (`max_single_repeat`);
                // only treat `per >= 2` as a multi-token cycle when its period
                // contains at least two distinct tokens.
                let last = hist[n - 1];
                if hist[n - per..n - 1].iter().all(|&t| t == last) {
                    continue;
                }
                let mut periodic = true;
                for k in per..need {
                    if hist[n - 1 - k] != hist[n - 1 - (k % per)] {
                        periodic = false;
                        break;
                    }
                }
                if periodic {
                    push(hist[n - per]);
                }
            }
        }

        // 3. Sliding 48-token dominance cap.
        if self.max_window_count > 0 && n >= Self::WINDOW_LEN {
            let window = &hist[n - Self::WINDOW_LEN..n];
            let cap = self.max_window_count as usize;
            let c0 = hist[n - 1];
            if window.iter().filter(|&&t| t == c0).count() >= cap {
                push(c0);
            }
            let c1 = hist[n - 2];
            if c1 != c0 && window.iter().filter(|&&t| t == c1).count() >= cap {
                push(c1);
            }
        }

        (out, count)
    }
}

impl Default for RepetitionGuard {
    fn default() -> Self {
        Self::DEFAULT
    }
}

pub(crate) fn masked_argmax(row: &[f32], banned: &[u32], eos: u32) -> u32 {
    let mut best_val = f32::NEG_INFINITY;
    let mut best_idx = None;
    for (index, &value) in row.iter().enumerate() {
        let tok = index as u32;
        if !banned.is_empty() && banned.contains(&tok) {
            continue;
        }
        if value > best_val || best_idx.is_none() {
            best_val = value;
            best_idx = Some(tok);
        }
    }
    best_idx.unwrap_or(eos)
}

/// Greedy decoding: `argmax` of the logits, one lane per prompt.
///
/// Mirrors `transformers`' `_sample` with `do_sample=False`: finished lanes keep
/// appending the pad token. Each returned row is the prompt followed by the
/// generated tokens (HuggingFace's `sequences`), not padded across prompts.
#[allow(clippy::too_many_arguments)]
pub fn greedy_decode(
    decoder: &CohereDecoderCpu,
    bridge: &[f32],
    source_frames: usize,
    prompts: &[Vec<u32>],
    max_new_tokens: usize,
    eos_token_id: u32,
    pad_token_id: u32,
    guard: RepetitionGuard,
) -> Result<Vec<Vec<u32>>> {
    let prompt_len = prompts.first().map(Vec::len).unwrap_or(0);
    ensure_stage!(
        CohereAsrError::options,
        prompt_len > 0 && prompts.iter().all(|prompt| prompt.len() == prompt_len),
        "greedy decoding needs equally long prompts"
    );
    let mut cache = decoder.cache(
        prompts.len(),
        prompt_len + max_new_tokens.max(1),
        source_frames,
    );
    let mut logits = decoder.prefill(&mut cache, bridge, source_frames, prompts)?;
    let vocab = decoder.vocab_size();
    let mut generated: Vec<Vec<u32>> = vec![Vec::with_capacity(max_new_tokens); prompts.len()];
    let mut finished = vec![false; prompts.len()];
    for step in 0..max_new_tokens {
        let mut next = vec![pad_token_id; prompts.len()];
        for (slot, token) in next.iter_mut().enumerate() {
            if finished[slot] {
                continue;
            }
            let row = &logits[slot * vocab..(slot + 1) * vocab];
            let (banned, ban_count) =
                guard.banned_tokens(&generated[slot], eos_token_id, pad_token_id);
            let best = masked_argmax(row, &banned[..ban_count], eos_token_id);
            *token = best;
            generated[slot].push(best);
            if best == eos_token_id {
                finished[slot] = true;
            }
        }
        if finished.iter().all(|done| *done) || step + 1 == max_new_tokens {
            break;
        }
        logits = decoder.step(&mut cache, &next)?;
    }
    // Each row is the prompt followed by its own generated tokens.
    for (row, prompt) in generated.iter_mut().zip(prompts) {
        let mut sequence = prompt.clone();
        sequence.append(row);
        *row = sequence;
    }
    Ok(generated)
}

/// True batched multi-chunk greedy decoding: every chunk has its own bridge,
/// encoder length and prompt (all prompts in one call share `prompt_len`).
///
/// Every decoder weight matrix (self-attn, cross-attn, SwiGLU MLP and tied
/// output head) is read **once per step** across all active chunks, and lanes
/// are dropped from the active set as soon as they emit `eos_token_id` so late
/// steps never compute finished chunks.
#[allow(clippy::too_many_arguments)]
pub fn greedy_decode_batch(
    decoder: &CohereDecoderCpu,
    bridges: &[&[f32]],
    source_frames: &[usize],
    prompts: &[Vec<u32>],
    max_new_tokens: usize,
    eos_token_id: u32,
    pad_token_id: u32,
    guard: RepetitionGuard,
) -> Result<Vec<Vec<u32>>> {
    let lanes = prompts.len();
    let prompt_len = prompts.first().map(Vec::len).unwrap_or(0);
    ensure_stage!(
        CohereAsrError::options,
        lanes > 0
            && bridges.len() == lanes
            && source_frames.len() == lanes
            && prompt_len > 0
            && prompts.iter().all(|prompt| prompt.len() == prompt_len),
        "batched greedy decoding needs matching non-empty prompts and bridges"
    );
    let slot_source: Vec<usize> = (0..lanes).collect();
    let mut cache = decoder.cache_for_sources(
        lanes,
        prompt_len + max_new_tokens.max(1),
        source_frames,
        slot_source,
    );
    decoder.prime_cross_batch(&mut cache, bridges, source_frames)?;

    let hidden_size = decoder.hidden;
    let q_width = decoder.heads * decoder.head_dim;
    let kv_width = decoder.kv_heads * decoder.head_dim;
    let intermediate = decoder.layers.first().map_or(0, |l| l.mlp.gate.rows());
    let mut scratch = DecoderScratch::new(
        lanes * prompt_len,
        hidden_size,
        q_width,
        kv_width,
        intermediate,
    );

    let all_slots: Vec<usize> = (0..lanes).collect();
    let prompt_slices: Vec<&[u32]> = prompts.iter().map(Vec::as_slice).collect();
    let prefill_hidden = decoder.run_layers_active(
        &mut cache,
        &all_slots,
        &prompt_slices,
        Some(&mut scratch),
        None,
    )?;
    let mut last = vec![0.0f32; lanes * hidden_size];
    for slot in 0..lanes {
        let from = slot * prompt_len * hidden_size + (prompt_len - 1) * hidden_size;
        last[slot * hidden_size..(slot + 1) * hidden_size]
            .copy_from_slice(&prefill_hidden[from..from + hidden_size]);
    }
    let vocab = decoder.vocab_size();
    let mut logits_buf = vec![0.0f32; lanes * vocab];
    decoder
        .embed
        .linear(&last, lanes, &mut logits_buf[..lanes * vocab], None);

    let mut generated: Vec<Vec<u32>> = vec![Vec::with_capacity(max_new_tokens); lanes];
    let mut active: Vec<usize> = all_slots;
    let mut active_tokens: Vec<[u32; 1]> = vec![[0u32]; lanes];

    for step in 0..max_new_tokens {
        let mut next_active = Vec::with_capacity(active.len());
        let mut next_tokens = Vec::with_capacity(active.len());
        for (row_idx, &slot) in active.iter().enumerate() {
            let row = &logits_buf[row_idx * vocab..(row_idx + 1) * vocab];
            let (banned, ban_count) =
                guard.banned_tokens(&generated[slot], eos_token_id, pad_token_id);
            let tok = masked_argmax(row, &banned[..ban_count], eos_token_id);
            generated[slot].push(tok);
            if tok != eos_token_id {
                next_active.push(slot);
                next_tokens.push([tok]);
            }
        }
        if next_active.is_empty() || step + 1 == max_new_tokens {
            break;
        }
        active = next_active;
        active_tokens = next_tokens;
        let token_refs: Vec<&[u32]> = active_tokens.iter().map(|t| t.as_slice()).collect();
        let hidden = decoder.run_layers_active(
            &mut cache,
            &active,
            &token_refs,
            Some(&mut scratch),
            None,
        )?;
        let active_n = active.len();
        decoder
            .embed
            .linear(&hidden, active_n, &mut logits_buf[..active_n * vocab], None);
    }

    for (row, prompt) in generated.iter_mut().zip(prompts) {
        let mut sequence = prompt.clone();
        sequence.append(row);
        *row = sequence;
    }
    Ok(generated)
}

/// Greedy decoding with hierarchical punctuation-mass selection:
/// when the model splits its boundary probability across synonymous marks
/// (e.g. `,` and `。` in CJK), raw `argmax` systematically prefers the single
/// next-word token over the combined boundary probability. When
/// `logsumexp(punct_logits) >= top_word_logit + ln(ratio)`, emit the highest
/// punctuation mark instead (and otherwise follow normal greedy decoding).
#[allow(clippy::too_many_arguments)]
pub fn greedy_decode_punct_mass(
    decoder: &CohereDecoderCpu,
    bridge: &[f32],
    source_frames: usize,
    prompt: &[u32],
    punct: crate::punct_recovery::PunctMassParams<'_>,
    max_new_tokens: usize,
    eos_token_id: u32,
    pad_token_id: u32,
    guard: RepetitionGuard,
) -> Result<Vec<u32>> {
    let prompt_len = prompt.len();
    ensure_stage!(
        CohereAsrError::options,
        prompt_len > 0,
        "punct-mass decoding needs a non-empty prompt"
    );
    let mut cache = decoder.cache(1, prompt_len + max_new_tokens.max(1), source_frames);
    let prompts = [prompt.to_vec()];
    let mut logits = decoder.prefill(&mut cache, bridge, source_frames, &prompts)?;
    let vocab = decoder.vocab_size();
    let mut generated: Vec<u32> = Vec::with_capacity(max_new_tokens);
    for step in 0..max_new_tokens {
        let row = &logits[..vocab];
        let (banned, ban_count) = guard.banned_tokens(&generated, eos_token_id, pad_token_id);
        let best = crate::punct_recovery::masked_argmax_punct_mass(
            row,
            &banned[..ban_count],
            punct,
            eos_token_id,
        );
        generated.push(best);
        if best == eos_token_id || step + 1 == max_new_tokens {
            break;
        }
        logits = decoder.step(&mut cache, &[best])?;
    }
    let mut sequence = prompt.to_vec();
    sequence.append(&mut generated);
    Ok(sequence)
}

/// Beam search settings, mirroring `transformers`' `BeamSearchScorer`.
#[derive(Clone, Copy, Debug)]
pub struct BeamOptions {
    pub num_beams: usize,
    /// `length_penalty`: divides the score by `generated_len ** length_penalty`.
    pub length_penalty: f64,
    /// `early_stopping=True` stops as soon as every hypothesis is complete.
    pub early_stopping: bool,
    pub max_new_tokens: usize,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub repetition_guard: RepetitionGuard,
}

impl Default for BeamOptions {
    fn default() -> Self {
        Self {
            num_beams: 1,
            length_penalty: 1.0,
            early_stopping: false,
            max_new_tokens: 512,
            eos_token_id: 3,
            pad_token_id: 2,
            repetition_guard: RepetitionGuard::DEFAULT,
        }
    }
}

/// One finished hypothesis.
pub(crate) struct Hypothesis {
    /// `sum_logprobs / generated_len ** length_penalty`.
    pub(crate) score: f64,
    /// The prompt plus the generated tokens (the EOS included).
    pub(crate) tokens: Vec<u32>,
}

/// `BeamHypotheses`: at most `num_beams` finished sequences.
pub(crate) struct BeamHypotheses {
    beams: Vec<Hypothesis>,
    worst_score: f64,
    num_beams: usize,
    length_penalty: f64,
    early_stopping: bool,
}

impl BeamHypotheses {
    pub(crate) fn new(num_beams: usize, length_penalty: f64, early_stopping: bool) -> Self {
        Self {
            beams: Vec::with_capacity(num_beams),
            worst_score: f64::INFINITY,
            num_beams,
            length_penalty,
            early_stopping,
        }
    }

    /// `add`: keep the `num_beams` best-scoring sequences.
    pub(crate) fn add(&mut self, tokens: Vec<u32>, sum_logprobs: f64, generated_len: usize) {
        let score = sum_logprobs / (generated_len.max(1) as f64).powf(self.length_penalty);
        if self.beams.len() < self.num_beams || score > self.worst_score {
            self.beams.push(Hypothesis { score, tokens });
            if self.beams.len() > self.num_beams {
                let mut order: Vec<usize> = (0..self.beams.len()).collect();
                order.sort_by(|a, b| self.beams[*a].score.total_cmp(&self.beams[*b].score));
                self.beams.swap_remove(order[0]);
                order.clear();
                self.worst_score = self
                    .beams
                    .iter()
                    .map(|hypothesis| hypothesis.score)
                    .fold(f64::INFINITY, f64::min);
            } else {
                self.worst_score = self.worst_score.min(score);
            }
        }
    }

    pub(crate) fn is_done(
        &self,
        best_sum_logprobs: f64,
        cur_len: usize,
        prompt_len: usize,
    ) -> bool {
        if self.beams.len() < self.num_beams {
            return false;
        }
        if self.early_stopping {
            return true;
        }
        let highest_attainable =
            best_sum_logprobs / ((cur_len - prompt_len).max(1) as f64).powf(self.length_penalty);
        self.worst_score >= highest_attainable
    }

    /// The highest-scoring finished hypothesis, if any.
    pub(crate) fn best(self) -> Option<Hypothesis> {
        self.beams
            .into_iter()
            .max_by(|a, b| a.score.total_cmp(&b.score))
    }
}

/// Beam search with HuggingFace's `BeamSearchScorer` semantics: log-softmax
/// accumulation, length-penalised hypotheses, `2 * num_beams` candidates per
/// step and per-lane KV caches reordered across surviving beams.
///
/// Returns one full sequence per prompt — the prompt followed by the generated
/// tokens, as HuggingFace's `sequences` — right-padded to the longest row with
/// `pad_token_id`.
pub fn beam_search(
    decoder: &CohereDecoderCpu,
    bridge: &[f32],
    source_frames: usize,
    prompts: &[Vec<u32>],
    options: BeamOptions,
) -> Result<Vec<Vec<u32>>> {
    let batch = prompts.len();
    let beams = options.num_beams.max(1);
    let prompt_len = prompts.first().map(Vec::len).unwrap_or(0);
    ensure_stage!(
        CohereAsrError::options,
        beams > 1 && prompt_len > 0 && prompts.iter().all(|prompt| prompt.len() == prompt_len),
        "beam search needs at least two beams and equally long prompts"
    );
    let lanes = batch * beams;
    let vocab = decoder.vocab_size();
    let mut cache = decoder.cache(
        lanes,
        prompt_len + options.max_new_tokens.max(1),
        source_frames,
    );
    let lane_prompts: Vec<Vec<u32>> = (0..lanes)
        .map(|lane| prompts[lane / beams].clone())
        .collect();
    let logits = decoder.prefill(&mut cache, bridge, source_frames, &lane_prompts)?;
    // Only the first beam of each group is open at step 0.
    let mut beam_scores = vec![0.0f32; lanes];
    for (slot, score) in beam_scores.iter_mut().enumerate() {
        if !slot.is_multiple_of(beams) {
            *score = -1e9;
        }
    }
    let mut sequences: Vec<Vec<u32>> = lane_prompts.clone();
    let mut hypotheses: Vec<BeamHypotheses> = (0..batch)
        .map(|_| BeamHypotheses::new(beams, options.length_penalty, options.early_stopping))
        .collect();
    let mut done = vec![false; batch];
    let mut logits = logits;
    let candidates = 2 * beams;
    let mut combined = vec![0.0f32; beams * vocab];
    let mut candidate_scores = vec![0.0f32; batch * candidates];
    let mut candidate_indices = vec![0usize; batch * candidates];
    let mut sorted_scores = vec![0.0f32; candidates];
    let mut sorted_indices = vec![0u32; candidates];
    for step in 0..options.max_new_tokens {
        // One row per group: the log-softmax of every lane's logits, offset by
        // that lane's accumulated score.
        for group in 0..batch {
            for lane in 0..beams {
                let slot = group * beams + lane;
                let mut row = logits[slot * vocab..(slot + 1) * vocab].to_vec();
                let (banned, ban_count) = options.repetition_guard.banned_tokens(
                    &sequences[slot][prompt_len..],
                    options.eos_token_id,
                    options.pad_token_id,
                );
                for &tok in &banned[..ban_count] {
                    if (tok as usize) < vocab {
                        row[tok as usize] = f32::NEG_INFINITY;
                    }
                }
                log_softmax_row(&mut row);
                for (token, value) in row.iter().enumerate() {
                    combined[lane * vocab + token] = value + beam_scores[slot];
                }
            }
            top_k(
                &combined,
                candidates,
                0.0,
                &mut sorted_scores,
                &mut sorted_indices,
            );
            candidate_scores[group * candidates..(group + 1) * candidates]
                .copy_from_slice(&sorted_scores);
            for (offset, index) in sorted_indices.iter().enumerate() {
                candidate_indices[group * candidates + offset] = *index as usize;
            }
        }
        let cur_len = prompt_len + step + 1;
        let mut next_beam_scores = vec![0.0f32; lanes];
        let mut next_beam_tokens = vec![options.pad_token_id; lanes];
        let mut next_beam_indices = vec![0usize; lanes];
        let mut best_candidate = vec![f32::NEG_INFINITY; batch];
        for group in 0..batch {
            let base = group * beams;
            best_candidate[group] = candidate_scores[group * candidates..(group + 1) * candidates]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            if done[group] {
                // A finished group contributes its open beams and stops moving.
                for lane in 0..beams {
                    let index = base + lane;
                    let generated = sequences[index].len() - prompt_len;
                    if generated > 0 {
                        hypotheses[group].add(
                            sequences[index].clone(),
                            f64::from(beam_scores[index]),
                            generated,
                        );
                    }
                    next_beam_scores[index] = beam_scores[index];
                    next_beam_indices[index] = index;
                }
                continue;
            }
            let mut filled = 0usize;
            for rank in 0..candidates {
                let score = candidate_scores[group * candidates + rank];
                let index = candidate_indices[group * candidates + rank];
                let token = (index % vocab) as u32;
                let source = base + index / vocab;
                if token == options.eos_token_id {
                    if rank >= beams {
                        continue;
                    }
                    let mut tokens = sequences[source].clone();
                    tokens.push(token);
                    hypotheses[group].add(tokens, f64::from(score), cur_len - prompt_len);
                } else {
                    let lane = base + filled;
                    next_beam_scores[lane] = score;
                    next_beam_tokens[lane] = token;
                    next_beam_indices[lane] = source;
                    filled += 1;
                }
                if filled == beams {
                    break;
                }
            }
            ensure_stage!(
                CohereAsrError::options,
                filled == beams,
                "beam {} could not fill {} lanes ({} filled)",
                group,
                beams,
                filled
            );
            done[group] = done[group]
                || hypotheses[group].is_done(f64::from(best_candidate[group]), cur_len, prompt_len);
        }
        // Reorder the KV caches and the sequences onto the surviving lanes.
        reorder_lanes(&mut cache, &next_beam_indices);
        let mut next_sequences = Vec::with_capacity(lanes);
        for index in 0..lanes {
            let mut sequence = sequences[next_beam_indices[index]].clone();
            sequence.push(next_beam_tokens[index]);
            next_sequences.push(sequence);
        }
        sequences = next_sequences;
        beam_scores = next_beam_scores;
        // `generate` stops as soon as every beam group has a complete
        // hypothesis.
        if done.iter().all(|finished| *finished) {
            break;
        }
        let tokens: Vec<u32> = (0..lanes).map(|lane| next_beam_tokens[lane]).collect();
        logits = decoder.step(&mut cache, &tokens)?;
    }
    for (group, beam_hyp) in hypotheses.iter_mut().enumerate() {
        if done[group] {
            continue;
        }
        for lane in 0..beams {
            let index = group * beams + lane;
            beam_hyp.add(
                sequences[index].clone(),
                f64::from(beam_scores[index]),
                sequences[index].len() - prompt_len,
            );
        }
    }
    let mut decoded: Vec<Vec<u32>> = Vec::with_capacity(batch);
    for beam_hyp in hypotheses {
        let best = beam_hyp
            .beams
            .into_iter()
            .max_by(|a, b| a.score.total_cmp(&b.score))
            .map(|hypothesis| hypothesis.tokens)
            .unwrap_or_default();
        decoded.push(best);
    }
    let longest = decoded.iter().map(Vec::len).max().unwrap_or(0);
    for sequence in &mut decoded {
        sequence.resize(longest, options.pad_token_id);
    }
    Ok(decoded)
}

/// `torch.nn.functional.log_softmax(row, -1)` in `f32`.
pub(crate) fn log_softmax_row(row: &mut [f32]) {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for value in row.iter() {
        sum += (*value - max).exp();
    }
    let log_sum = sum.ln();
    for value in row.iter_mut() {
        *value = *value - max - log_sum;
    }
}

/// `torch.topk(scores, k, largest=True, sorted=True)` over a pre-scored row.
///
/// `bias` is added to every score (the accumulated beam score) and the result
/// holds descending scores with their token ids.
pub(crate) fn top_k(row: &[f32], k: usize, bias: f32, scores: &mut [f32], tokens: &mut [u32]) {
    let k = k.min(row.len()).min(scores.len());
    // Partial selection: keep the `k` best (score, token) pairs.
    let mut best: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
    for (token, value) in row.iter().enumerate() {
        let value = value + bias;
        if best.len() == k && value <= best[k - 1].0 {
            continue;
        }
        let position = best.partition_point(|(existing, _)| *existing >= value);
        best.insert(position, (value, token as u32));
        if best.len() > k {
            best.pop();
        }
    }
    for (index, (value, token)) in best.into_iter().enumerate().take(k) {
        scores[index] = value;
        tokens[index] = token;
    }
    scores[k..].fill(f32::NEG_INFINITY);
}

/// Copy the used prefix of every head of every lane onto its destination lane.
fn reorder_lanes(cache: &mut DecoderCache, order: &[usize]) {
    let slot_stride = cache.kv_heads * cache.max_len * cache.head_dim;
    let head_stride = cache.max_len * cache.head_dim;
    let used_head = cache.tokens.max(1) * cache.head_dim;
    let layers = cache.self_k.len();
    let mut saved: Vec<Vec<f32>> = Vec::with_capacity(order.len() * 2 * layers * cache.kv_heads);
    for &source in order {
        let from_slot = source * slot_stride;
        for layer in 0..layers {
            for kh in 0..cache.kv_heads {
                let from = from_slot + kh * head_stride;
                saved.push(cache.self_k[layer][from..from + used_head].to_vec());
                saved.push(cache.self_v[layer][from..from + used_head].to_vec());
            }
        }
    }
    let mut index = 0usize;
    for lane in 0..order.len() {
        let to_slot = lane * slot_stride;
        for layer in 0..layers {
            for kh in 0..cache.kv_heads {
                let to = to_slot + kh * head_stride;
                cache.self_k[layer][to..to + used_head].copy_from_slice(&saved[index]);
                cache.self_v[layer][to..to + used_head].copy_from_slice(&saved[index + 1]);
                index += 2;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::CohereAsrConfig;
    use crate::reference::{Reference, diff};

    struct Fixture {
        decoder: CohereDecoderCpu,
        bridge: Vec<f32>,
        source_frames: usize,
        prompt: Vec<u32>,
        reference: Reference,
    }

    fn fixture(tag: &str) -> Option<Fixture> {
        let reference = Reference::load(&Reference::nano_dir(tag))?;
        let dir = crate::config::tests::nano_dir();
        if !crate::config::is_checkpoint_dir(&dir) {
            eprintln!("skipping: no checkpoint at {}", dir.display());
            return None;
        }
        let config = CohereAsrConfig::load(&dir).unwrap();
        let store = WeightStore::load(&dir).unwrap();
        let decoder = CohereDecoderCpu::load(&store, &config.decoder_config).unwrap();
        let bridge = reference.get("bridge");
        let prompt: Vec<u32> = reference
            .get("decoder_input_ids")
            .data
            .iter()
            .map(|value| *value as u32)
            .collect();
        Some(Fixture {
            decoder,
            bridge: bridge.data.clone(),
            source_frames: bridge.shape[1],
            prompt,
            reference,
        })
    }

    #[test]
    fn bridge_and_prefill_match_the_reference() {
        let Some(fixture) = fixture("15s_en_en") else {
            return;
        };
        let decoder = &fixture.decoder;
        let hidden = reference_hidden(&fixture.reference);
        let bridge = decoder.bridge(&hidden, fixture.source_frames).unwrap();
        let bridge_diff = diff(&fixture.reference.get("bridge").data, &bridge);
        eprintln!("bridge: {bridge_diff}");
        assert!(bridge_diff.max_abs < 5e-3, "{bridge_diff}");

        // Prefill the reference bridge so the comparison isolates the decoder.
        let mut cache = decoder.cache(1, fixture.prompt.len() + 4, fixture.source_frames);
        let hidden = decoder
            .prefill_all(
                &mut cache,
                &fixture.bridge,
                fixture.source_frames,
                std::slice::from_ref(&fixture.prompt),
            )
            .unwrap();
        let hidden_diff = diff(
            &fixture.reference.get("dec_last_hidden_state").data,
            &hidden,
        );
        eprintln!("dec_last_hidden_state: {hidden_diff}");
        let logits = decoder.logits(&hidden, fixture.prompt.len());
        let expected = fixture.reference.get("dec_logits");
        let logits_diff = diff(&expected.data, &logits);
        eprintln!("dec_logits: {logits_diff}");
        assert!(logits_diff.max_abs < 5e-2, "{logits_diff}");
    }

    fn reference_hidden(reference: &Reference) -> Vec<f32> {
        reference.get("enc_last_hidden_state").data.clone()
    }

    #[test]
    fn greedy_matches_the_reference() {
        let Some(fixture) = fixture("15s_en_en") else {
            return;
        };
        let expected: Vec<u32> = fixture.reference.result("greedy_ids")[0]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_u64().unwrap() as u32)
            .collect();
        let max_new = 512 - fixture.prompt.len();
        let generated = greedy_decode(
            &fixture.decoder,
            &fixture.bridge,
            fixture.source_frames,
            std::slice::from_ref(&fixture.prompt),
            max_new,
            3,
            2,
            RepetitionGuard::DEFAULT,
        )
        .unwrap();
        eprintln!(
            "greedy: {} tokens (reference {})",
            generated[0].len(),
            expected.len()
        );
        assert_eq!(generated[0], expected, "greedy tokens");

        // Multi-chunk batched greedy decode must match single-lane bit-for-bit,
        // including when lanes finish at different steps.
        let batched = greedy_decode_batch(
            &fixture.decoder,
            &[fixture.bridge.as_slice(), fixture.bridge.as_slice()],
            &[fixture.source_frames, fixture.source_frames],
            &[fixture.prompt.clone(), fixture.prompt.clone()],
            max_new,
            3,
            2,
            RepetitionGuard::DEFAULT,
        )
        .unwrap();
        assert_eq!(batched[0], expected, "batched lane 0");
        assert_eq!(batched[1], expected, "batched lane 1");
    }

    #[test]
    fn beam_search_matches_the_reference() {
        let Some(fixture) = fixture("15s_en_en") else {
            return;
        };
        for (beams, key) in [(2usize, "beam2_ids"), (4, "beam4_ids")] {
            let expected: Vec<u32> = fixture.reference.result(key)[0]
                .as_array()
                .unwrap()
                .iter()
                .map(|value| value.as_u64().unwrap() as u32)
                .collect();
            let generated = beam_search(
                &fixture.decoder,
                &fixture.bridge,
                fixture.source_frames,
                std::slice::from_ref(&fixture.prompt),
                BeamOptions {
                    num_beams: beams,
                    max_new_tokens: 512 - fixture.prompt.len(),
                    ..BeamOptions::default()
                },
            )
            .unwrap();
            eprintln!(
                "{key}: {} tokens (reference {})",
                generated[0].len(),
                expected.len()
            );
            assert_eq!(generated[0], expected, "{key}");
        }
    }

    #[test]
    fn repetition_guard_catches_loops_without_touching_normal_speech() {
        let g = RepetitionGuard::DEFAULT;
        let (eos, pad) = (3u32, 2u32);

        // Normal varied speech + short legitimate humming (9x same token) -> 0 bans.
        let mut seq: Vec<u32> = (100..140).collect();
        assert_eq!(g.banned_tokens(&seq, eos, pad).1, 0);
        seq.extend(std::iter::repeat_n(500u32, 9));
        assert_eq!(g.banned_tokens(&seq, eos, pad).1, 0);

        // 10th consecutive identical token -> bans 500.
        seq.push(500);
        let (banned, count) = g.banned_tokens(&seq, eos, pad);
        assert_eq!(count, 1);
        assert_eq!(banned[0], 500);

        // Period-3 cycle (`「`, `ラ`, `」`): 3 full cycles = no ban; 4th cycle bans `「`.
        let mut cyc = vec![10u32, 11, 12, 10, 11, 12, 10, 11, 12];
        assert_eq!(g.banned_tokens(&cyc, eos, pad).1, 0);
        cyc.extend_from_slice(&[10, 11, 12]);
        let (banned, count) = g.banned_tokens(&cyc, eos, pad);
        assert!(banned[..count].contains(&10), "{:?}", &banned[..count]);

        // Longer period-7 cycle: 2 cycles = no ban; 3rd cycle bans start of cycle.
        let p7 = [21u32, 22, 23, 24, 25, 26, 27];
        let mut cyc7 = Vec::new();
        cyc7.extend_from_slice(&p7);
        cyc7.extend_from_slice(&p7);
        assert_eq!(g.banned_tokens(&cyc7, eos, pad).1, 0);
        cyc7.extend_from_slice(&p7);
        let (banned, count) = g.banned_tokens(&cyc7, eos, pad);
        assert!(banned[..count].contains(&21), "{:?}", &banned[..count]);

        // 48-token window dominance: bursts of 7x token 88 separated by varying
        // separators never trigger p=1 (7 < 10) or short cycles, yet 28/48 catches 88.
        let mut dom = Vec::new();
        for sep in [301u32, 302, 303, 304, 305] {
            dom.extend(std::iter::repeat_n(88u32, 7));
            dom.push(sep);
        }
        dom.extend(std::iter::repeat_n(88u32, 8));
        assert!(dom.len() >= 48);
        let (banned, count) = g.banned_tokens(&dom, eos, pad);
        assert!(banned[..count].contains(&88), "{:?}", &banned[..count]);

        // EOS and PAD are never banned, and OFF disables every rule.
        let eos_run = vec![eos; 20];
        assert_eq!(g.banned_tokens(&eos_run, eos, pad).1, 0);
        assert_eq!(RepetitionGuard::OFF.banned_tokens(&seq, eos, pad).1, 0);
    }
}
