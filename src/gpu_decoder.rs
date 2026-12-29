//! The `wgpu` decoder: batched greedy decoding and HuggingFace-compatible beam
//! search over the Conformer encoder's output.
//!
//! Resident weights are loaded once ([`CohereDecoderGpu::load`]); the KV caches,
//! activation row buffers and cross-attention sources live in a
//! [`DecoderScratch`] that is dropped *before* a larger one is allocated, so a
//! longer audio never doubles peak VRAM.
//!
//! Two decoding shapes share one step function:
//!
//! * **Batched greedy** decodes up to [`MAX_DECODE_LANES`] chunks at once. Every
//!   slot carries its own prompt, its own source chunk and its own valid encoder
//!   length (`kv_valid_per_lane` in `attn.wgsl`), so a mixed-language batch and
//!   a short final chunk in the same dispatch stay exact. Each step loads every
//!   weight once for all slots (`gemv_bf16_batch`) and reads back only `4 *
//!   slots` bytes (`argmax_rows`).
//! * **Beam search** runs `num_beams` lanes over one source chunk, sharing its
//!   cross KV cache through `slot_map`, reads `[beams, vocab]` logits, applies
//!   the reference's `BeamSearchScorer` selection and reorders the self KV lanes
//!   on the GPU with `kv_reorder`.
//!
//! The tiled prefill is the same layer code with `q_len == prompt_len`; its QK
//! norm dispatches once per lane because each lane's prompt positions start at
//! zero.

use std::time::Instant;

use crate::alignment::AlignmentLogits;
use crate::config::DecoderConfig;
use crate::cpu_decoder::{BeamHypotheses, BeamOptions, log_softmax_row, top_k};
use crate::error::{CohereAsrError, Result, ensure_stage};
use crate::gpu::{BulkUpload, GpuContext};
use crate::gpu_encoder::{Dense, GpuActivation, rope_halves, upload_vector};
use crate::gpu_kernels::{
    Attention, DecKvPack, Dispatch, EmbedLookup, Gemm, Gemv, Kernels, KvReorder, PackedPositions,
    QkNorm, RmsNorm, Swiglu,
};
use crate::weights::WeightStore;

/// Hard cap on the slots one batched decode step carries. The GEMV shader's own
/// kernel takes 16 at a time and loops, and the tiled path covers 32 rows in one
/// row tile, so 32 is the widest batch either shape wins at.
pub const MAX_DECODE_LANES: usize = 32;

/// Cross-attention KV bytes one batched decode pass may allocate. Every slot
/// keeps its own `[layers, max_src, heads, head_dim]` key and value cache, so
/// this is what decides how many chunks may decode together; it is deliberately
/// well under the smallest adapter this engine targets.
pub const DECODE_CROSS_KV_BUDGET: usize = 512 << 20;

/// Decode steps recorded into one command buffer before the host reads back.
///
/// A greedy loop that submits, waits and maps once per token pays a full
/// submit-and-map round trip per token — several milliseconds on Vulkan and
/// DX12, more than the GPU work of a 30-lane step. Recording four steps per
/// submission amortises that fixed cost, and keeps the emitted tokens
/// bit-identical because the token one step needs is produced by the previous
/// step's `argmax_step` inside the same submission.
pub const N_PIPE: usize = 4;

/// Maximum decode steps pipelined into one submission for wider batches
/// (`lanes >= 4`), halving WDDM submit-and-map roundtrips on long audio while
/// keeping short 1-lane audio at [`N_PIPE`] so EOS overshoot stays tiny.
const MAX_PIPE: usize = 8;

struct SelfAttentionWeights {
    q: Dense,
    k: Dense,
    v: Dense,
    o: Dense,
    q_norm: wgpu::Buffer,
    k_norm: wgpu::Buffer,
}

struct FeedForwardWeights {
    gate_up: Dense,
    down: Dense,
}

struct DecoderLayerWeights {
    self_attn: SelfAttentionWeights,
    cross_attn: SelfAttentionWeights,
    mlp: FeedForwardWeights,
    input_layernorm: wgpu::Buffer,
    post_attention_layernorm: wgpu::Buffer,
    final_layernorm: wgpu::Buffer,
}

struct DecoderWeights {
    embed: wgpu::Buffer,
    /// The output head is tied to the embedding, so the same buffer serves both;
    /// this second handle just lets the logits projection pass a [`Dense`].
    head: Dense,
    layers: Vec<DecoderLayerWeights>,
    norm: wgpu::Buffer,
    bridge: wgpu::Buffer,
    bridge_bias: Option<wgpu::Buffer>,
    bridge_width: usize,
    bridge_in: usize,
}

struct DecoderScratch {
    lanes: usize,
    max_len: usize,
    src_lanes: usize,
    max_src: usize,
    prefill_rows: usize,
    /// `[lanes, max_len, kv_heads * head_dim]` per layer.
    self_k: Vec<wgpu::Buffer>,
    self_v: Vec<wgpu::Buffer>,
    /// Beam reorder destinations (empty for greedy decoding).
    self_k_alt: Vec<wgpu::Buffer>,
    self_v_alt: Vec<wgpu::Buffer>,
    /// `[src_lanes, max_src, cross_width]` per layer.
    cross_k: Vec<wgpu::Buffer>,
    cross_v: Vec<wgpu::Buffer>,
    bridge: wgpu::Buffer,
    x: wgpu::Buffer,
    normed: wgpu::Buffer,
    q: wgpu::Buffer,
    q_out: wgpu::Buffer,
    k: wgpu::Buffer,
    v: wgpu::Buffer,
    attn: wgpu::Buffer,
    ff: wgpu::Buffer,
    act: wgpu::Buffer,
    last: wgpu::Buffer,
    logits: wgpu::Buffer,
    /// Persistent `MAP_READ` staging the fused step copies each step's argmax
    /// into, so `N_PIPE` decode steps are one submission and no allocation.
    readback: wgpu::Buffer,
    /// `[N_PIPE, lanes]`: every token the pipelined steps emitted.
    token_ring: wgpu::Buffer,
    /// `[lanes, 65]`: per-lane circular history of the last 64 generated tokens
    /// (`[0]` = count, `[1..65]` = ring) for native on-GPU repetition guard.
    token_history: wgpu::Buffer,
    /// `[lanes]`: 1 once a lane emitted `eos_token_id`.
    finished: wgpu::Buffer,
    /// `[lanes]`: the token the next step's embedding lookup reads.
    next_tokens: wgpu::Buffer,
    ids: wgpu::Buffer,
    slot_map: wgpu::Buffer,
    cross_slot_map: wgpu::Buffer,
    kv_valid: wgpu::Buffer,
    kv_map: wgpu::Buffer,
    /// `[rows, cross_width]` `f32` staging for one chunk's cross K and V before
    /// they are normalized and packed into the cache.
    k_work: wgpu::Buffer,
    v_work: wgpu::Buffer,
}

/// The resident GPU decoder.
pub struct CohereDecoderGpu {
    weights: DecoderWeights,
    config: DecoderConfig,
    cos: wgpu::Buffer,
    sin: wgpu::Buffer,
    scratch: Option<DecoderScratch>,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    hidden: usize,
    vocab: usize,
    scale: f32,
    eps: f32,
}

impl CohereDecoderGpu {
    pub fn load(ctx: &GpuContext, store: &WeightStore, config: &DecoderConfig) -> Result<Self> {
        GpuActivation::from_name(&config.hidden_act)?;
        let mut upload = ctx.bulk_upload();
        let embed = Dense::load(
            &mut upload,
            store,
            "decoder-embed",
            "model.decoder.embed_tokens.weight",
            None,
        )?;
        ensure_stage!(
            CohereAsrError::weights,
            embed.n == config.vocab_size && embed.k == config.hidden_size,
            "embed_tokens is [{}x{}], expected [{}x{}]",
            embed.n,
            embed.k,
            config.vocab_size,
            config.hidden_size
        );
        let embed_vocab = embed.n;
        let embed_width = embed.k;
        // The output projection is tied to the embedding: zero duplicate weights.
        ensure_stage!(
            CohereAsrError::config,
            config.vocab_size == embed_vocab && config.hidden_size == embed_width,
            "tied output projection expects [vocab, hidden] = [{embed_vocab}, {embed_width}]"
        );
        upload.flush()?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for index in 0..config.num_hidden_layers {
            let prefix = format!("model.decoder.layers.{index}");
            let mut upload = ctx.bulk_upload();
            let bias_of = |suffix: &str| -> Option<String> {
                config
                    .attention_bias
                    .then(|| format!("{prefix}.{suffix}.bias"))
            };
            let self_attn = SelfAttentionWeights {
                q: Dense::load(
                    &mut upload,
                    store,
                    "self-q",
                    &format!("{prefix}.self_attn.q_proj.weight"),
                    bias_of("self_attn.q_proj").as_deref(),
                )?,
                k: Dense::load(
                    &mut upload,
                    store,
                    "self-k",
                    &format!("{prefix}.self_attn.k_proj.weight"),
                    bias_of("self_attn.k_proj").as_deref(),
                )?,
                v: Dense::load(
                    &mut upload,
                    store,
                    "self-v",
                    &format!("{prefix}.self_attn.v_proj.weight"),
                    bias_of("self_attn.v_proj").as_deref(),
                )?,
                o: Dense::load(
                    &mut upload,
                    store,
                    "self-o",
                    &format!("{prefix}.self_attn.o_proj.weight"),
                    bias_of("self_attn.o_proj").as_deref(),
                )?,
                q_norm: upload_vector(
                    &mut upload,
                    store,
                    &format!("{prefix}.self_attn.q_norm.weight"),
                )?,
                k_norm: upload_vector(
                    &mut upload,
                    store,
                    &format!("{prefix}.self_attn.k_norm.weight"),
                )?,
            };
            let cross_attn = SelfAttentionWeights {
                q: Dense::load(
                    &mut upload,
                    store,
                    "cross-q",
                    &format!("{prefix}.encoder_attn.q_proj.weight"),
                    bias_of("encoder_attn.q_proj").as_deref(),
                )?,
                k: Dense::load(
                    &mut upload,
                    store,
                    "cross-k",
                    &format!("{prefix}.encoder_attn.k_proj.weight"),
                    bias_of("encoder_attn.k_proj").as_deref(),
                )?,
                v: Dense::load(
                    &mut upload,
                    store,
                    "cross-v",
                    &format!("{prefix}.encoder_attn.v_proj.weight"),
                    bias_of("encoder_attn.v_proj").as_deref(),
                )?,
                o: Dense::load(
                    &mut upload,
                    store,
                    "cross-o",
                    &format!("{prefix}.encoder_attn.o_proj.weight"),
                    bias_of("encoder_attn.o_proj").as_deref(),
                )?,
                q_norm: upload_vector(
                    &mut upload,
                    store,
                    &format!("{prefix}.encoder_attn.q_norm.weight"),
                )?,
                k_norm: upload_vector(
                    &mut upload,
                    store,
                    &format!("{prefix}.encoder_attn.k_norm.weight"),
                )?,
            };
            let mlp = FeedForwardWeights {
                gate_up: Dense::load_gate_up(
                    &mut upload,
                    store,
                    "dec-mlp-gate-up",
                    &format!("{prefix}.mlp"),
                    config.mlp_bias,
                )?,
                down: Dense::load(
                    &mut upload,
                    store,
                    "dec-mlp-down",
                    &format!("{prefix}.mlp.down_proj.weight"),
                    config
                        .mlp_bias
                        .then(|| format!("{prefix}.mlp.down_proj.bias"))
                        .as_deref(),
                )?,
            };
            let input_layernorm = upload_vector(
                &mut upload,
                store,
                &format!("{prefix}.input_layernorm.weight"),
            )?;
            let post_attention_layernorm = upload_vector(
                &mut upload,
                store,
                &format!("{prefix}.post_attention_layernorm.weight"),
            )?;
            let final_layernorm = upload_vector(
                &mut upload,
                store,
                &format!("{prefix}.final_layernorm.weight"),
            )?;
            upload.flush()?;
            layers.push(DecoderLayerWeights {
                self_attn,
                cross_attn,
                mlp,
                input_layernorm,
                post_attention_layernorm,
                final_layernorm,
            });
        }

        let mut upload = ctx.bulk_upload();
        let norm = upload_vector(&mut upload, store, "model.decoder.norm.weight")?;
        let (bridge, bridge_shape) = {
            let (n, k) = {
                let tensor = store.get("multi_modal_projector.linear.weight")?;
                (tensor.shape[0], tensor.shape[1])
            };
            let (bytes, _) = store.get_bf16_words_bytes("multi_modal_projector.linear.weight")?;
            (upload.upload_bytes("decoder-bridge", &bytes)?, (n, k))
        };
        let bridge_bias = store
            .try_get("multi_modal_projector.linear.bias")
            .is_some()
            .then(|| upload_vector(&mut upload, store, "multi_modal_projector.linear.bias"))
            .transpose()?;
        ensure_stage!(
            CohereAsrError::weights,
            bridge_shape.0 == config.hidden_size,
            "the bridge outputs {} values, expected {}",
            bridge_shape.0,
            config.hidden_size
        );
        let (cos_values, sin_values) = rope_halves(
            config.head_dim(),
            config.rope_theta(),
            config.max_position_embeddings,
        )?;
        let cos = upload.upload_bytes("dec-rope-cos", bytemuck::cast_slice(&cos_values))?;
        let sin = upload.upload_bytes("dec-rope-sin", bytemuck::cast_slice(&sin_values))?;
        upload.finish()?;

        let head_dim = config.head_dim();
        ensure_stage!(
            CohereAsrError::config,
            head_dim > 0
                && head_dim <= 256
                && config.hidden_size.is_multiple_of(2)
                && config.intermediate_size.is_multiple_of(2),
            "decoder head_dim/sizes are not supported by the kernels"
        );
        Ok(Self {
            weights: DecoderWeights {
                head: Dense {
                    w: embed.w.clone(),
                    scale: embed.scale.clone(),
                    bias: None,
                    n: embed.n,
                    k: embed.k,
                },
                embed: embed.w,
                layers,
                norm,
                bridge,
                bridge_bias,
                bridge_width: bridge_shape.0,
                bridge_in: bridge_shape.1,
            },
            heads: config.num_attention_heads,
            kv_heads: config.num_key_value_heads,
            head_dim,
            hidden: config.hidden_size,
            vocab: config.vocab_size,
            scale: (head_dim as f32).powf(-0.5),
            eps: config.rms_norm_eps as f32,
            cos,
            sin,
            scratch: None,
            config: config.clone(),
        })
    }

    pub fn config(&self) -> &DecoderConfig {
        &self.config
    }

    pub fn num_layers(&self) -> usize {
        self.weights.layers.len()
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab
    }

    pub fn hidden_size(&self) -> usize {
        self.hidden
    }

    /// The encoder width the bridge consumes.
    pub fn encoder_width(&self) -> usize {
        self.weights.bridge_in
    }

    /// Allocate (or grow) the scratch for a micro-batch. The old scratch is
    /// released first, so a larger batch never doubles peak VRAM.
    #[allow(clippy::too_many_arguments)]
    pub fn ensure_capacity(
        &mut self,
        ctx: &GpuContext,
        lanes: usize,
        max_len: usize,
        src_lanes: usize,
        max_src: usize,
        prefill_rows: usize,
        reorder: bool,
    ) -> Result<()> {
        ensure_stage!(
            CohereAsrError::options,
            lanes > 0
                && lanes <= MAX_DECODE_LANES
                && max_len > 0
                && src_lanes > 0
                && max_src > 0
                && prefill_rows > 0,
            "decode scratch needs 1..={MAX_DECODE_LANES} lanes, one source lane, \
             a positive cache length and one prompt row (got {lanes}, {src_lanes}, \
             {max_len}, {prefill_rows})"
        );
        let reuse = match &self.scratch {
            None => false,
            Some(scratch) => {
                scratch.lanes >= lanes
                    && scratch.max_len >= max_len
                    && scratch.src_lanes >= src_lanes
                    && scratch.max_src >= max_src
                    && scratch.prefill_rows >= prefill_rows
                    && (!reorder || !scratch.self_k_alt.is_empty())
            }
        };
        if reuse {
            // Keep the allocated geometry: the KV lane strides are baked into
            // the buffers, so only the active lane count and prompt rows move.
            if let Some(scratch) = self.scratch.as_mut() {
                scratch.lanes = lanes;
                scratch.prefill_rows = prefill_rows;
            }
            return Ok(());
        }
        self.scratch = None;
        let kv_width = self.kv_heads * self.head_dim;
        let cross_width = self.heads * self.head_dim;
        // The KV caches hold `pack2x16float` words: two FP16 values per `u32`,
        // i.e. half the elements and half the bytes of the `f32` form.
        let kv_words = kv_width / 2;
        let cross_words = cross_width / 2;
        let rows = lanes * prefill_rows.max(1);
        let out = |label: &str, count: usize| ctx.storage_buffer_out(label, count * 4);
        let mut self_k = Vec::with_capacity(self.weights.layers.len());
        let mut self_v = Vec::with_capacity(self.weights.layers.len());
        let mut self_k_alt = Vec::new();
        let mut self_v_alt = Vec::new();
        let mut cross_k = Vec::with_capacity(self.weights.layers.len());
        let mut cross_v = Vec::with_capacity(self.weights.layers.len());
        for _ in 0..self.weights.layers.len() {
            self_k.push(out("dec-self-k", lanes * max_len * kv_words));
            self_v.push(out("dec-self-v", lanes * max_len * kv_words));
            cross_k.push(out("dec-cross-k", src_lanes * max_src * cross_words));
            cross_v.push(out("dec-cross-v", src_lanes * max_src * cross_words));
            if reorder {
                self_k_alt.push(out("dec-self-k-swap", lanes * max_len * kv_words));
                self_v_alt.push(out("dec-self-v-swap", lanes * max_len * kv_words));
            }
        }
        let scratch = DecoderScratch {
            lanes,
            max_len,
            src_lanes,
            max_src,
            prefill_rows,
            self_k,
            self_v,
            self_k_alt,
            self_v_alt,
            cross_k,
            cross_v,
            bridge: out(
                "dec-bridge",
                src_lanes * max_src * self.weights.bridge_width,
            ),
            x: out("dec-x", rows * self.hidden),
            normed: out("dec-normed", rows * self.hidden),
            q: out("dec-q", rows * self.heads * self.head_dim),
            q_out: out("dec-q-out", rows * self.heads * self.head_dim),
            k: out("dec-k", rows * self.kv_heads * self.head_dim),
            v: out("dec-v", rows * self.kv_heads * self.head_dim),
            attn: out("dec-attn", rows * self.heads * self.head_dim),
            ff: out(
                "dec-ff",
                rows * self
                    .weights
                    .layers
                    .first()
                    .map_or(0, |layer| layer.mlp.gate_up.n),
            ),
            act: out(
                "dec-act",
                rows * self
                    .weights
                    .layers
                    .first()
                    .map_or(0, |layer| layer.mlp.gate_up.n / 2),
            ),
            last: out("dec-last", lanes * self.hidden),
            logits: out("dec-logits", lanes * self.vocab),
            readback: ctx.readback_buffer("dec-readback", lanes * MAX_PIPE),
            token_ring: out("dec-token-ring", lanes * MAX_PIPE),
            token_history: out(
                "dec-token-history",
                lanes * (crate::cpu_decoder::RepetitionGuard::HISTORY_CAP + 1),
            ),
            finished: out("dec-finished", lanes),
            next_tokens: out("dec-next-tokens", lanes),
            ids: out("dec-ids", rows),
            slot_map: out("dec-slot-map", lanes),
            cross_slot_map: out("dec-cross-slot-map", lanes),
            kv_valid: out("dec-kv-valid", src_lanes),
            kv_map: out("dec-kv-map", lanes),
            k_work: out("dec-cross-k-work", rows.max(max_src) * cross_width),
            v_work: out("dec-cross-v-work", rows.max(max_src) * cross_width),
        };
        let identity: Vec<u32> = (0..lanes as u32).collect();
        ctx.queue()
            .write_buffer(&scratch.slot_map, 0, bytemuck::cast_slice(&identity));
        self.scratch = Some(scratch);
        Ok(())
    }

    /// How many decode lanes fit [`DECODE_CROSS_KV_BUDGET`] at `src_frames`
    /// encoder frames per lane.
    ///
    /// Batching more chunks into one pass amortises every weight read of the
    /// decoder across the lanes, so a 878.8 s audio wants as many as the cross KV
    /// cache allows. Because the cache is packed FP16 — two bytes an element, not
    /// four — a 2B checkpoint's 28 chunks of 375 encoder frames fit the whole
    /// budget together (336 MiB against 512 MiB), so the longest audio the
    /// suite covers decodes in one wave instead of two.
    pub fn max_lanes_for_source(&self, src_frames: usize) -> usize {
        let cross_width = self.heads * self.head_dim;
        let per_lane = self.weights.layers.len() * src_frames.max(1) * cross_width * 2 * 2;
        (DECODE_CROSS_KV_BUDGET / per_lane.max(1)).clamp(1, MAX_DECODE_LANES)
    }

    /// Set the cross-attention source lane of each decode slot and the valid
    /// encoder frame count of every source lane.
    pub fn set_sources(
        &mut self,
        ctx: &GpuContext,
        source_lane: &[usize],
        source_frames: &[usize],
    ) -> Result<()> {
        let scratch = self
            .scratch
            .as_ref()
            .ok_or_else(|| CohereAsrError::InvalidOptions("no decoder scratch".into()))?;
        ensure_stage!(
            CohereAsrError::options,
            source_lane.len() <= scratch.lanes && source_frames.len() <= scratch.src_lanes,
            "{} decode slots and {} source lanes do not fit the scratch",
            source_lane.len(),
            source_frames.len()
        );
        let lanes: Vec<u32> = source_lane.iter().map(|lane| *lane as u32).collect();
        let frames: Vec<u32> = source_frames.iter().map(|len| *len as u32).collect();
        ctx.queue()
            .write_buffer(&scratch.cross_slot_map, 0, bytemuck::cast_slice(&lanes));
        ctx.queue()
            .write_buffer(&scratch.kv_valid, 0, bytemuck::cast_slice(&frames));
        Ok(())
    }

    /// Project one chunk and prime every layer's cross-attention K/V into
    /// source lane `src_lane`.
    ///
    /// `encoded` is the encoder's `[frames, enc_hidden]` output (GPU-resident)
    /// and `frame_base` is where this chunk's rows start when the encoder ran as
    /// a packed multi-chunk batch (`0` for a single-chunk pass). This is
    /// [`Self::prime_cross_batch`] with one span, so beam search and a
    /// single-chunk caller take the same path.
    pub fn prime_cross(
        &mut self,
        ctx: &mut GpuContext,
        kernels: &Kernels,
        src_lane: usize,
        encoded: &wgpu::Buffer,
        frames: usize,
        frame_base: usize,
    ) -> Result<()> {
        self.prime_cross_batch(ctx, kernels, encoded, &[(frame_base, frames, src_lane)])
    }

    /// Project every chunk of one encoder sub-batch and prime all of their
    /// cross-attention K/V caches in **one** submission.
    ///
    /// `spans` is `(base row of the chunk inside `encoded`, frames, source lane)`
    /// per chunk. Recording one blocking submission per chunk made a 878.8 s
    /// audio pay 28 of them, and it ran the bridge and both projections at
    /// `m = 375` — a third of the tile width the packed batch already has in
    /// flight. Here the bridge is one GEMM over every row, and each layer's
    /// `cross_k`/`cross_v` is one GEMM over every row followed by one
    /// `dec_kv_pack` (which normalizes the keys as part of the pack). A span
    /// whose rows are not a [`PACK_SPAN_ALIGN`]-multiple would make the packed
    /// `A` binding unaligned, so such a batch falls back to chunk-by-chunk rows
    /// inside the same submission.
    pub fn prime_cross_batch(
        &mut self,
        ctx: &mut GpuContext,
        kernels: &Kernels,
        encoded: &wgpu::Buffer,
        spans: &[(usize, usize, usize)],
    ) -> Result<()> {
        if spans.is_empty() {
            return Ok(());
        }
        let (max_src, src_lanes, hidden, bridge_width, bridge_in) = {
            let scratch = self.scratch.as_ref().ok_or_else(|| {
                CohereAsrError::InvalidOptions("prime_cross before ensure_capacity".into())
            })?;
            (
                scratch.max_src,
                scratch.src_lanes,
                self.hidden,
                self.weights.bridge_width,
                self.weights.bridge_in,
            )
        };
        for (base, frames, src_lane) in spans {
            ensure_stage!(
                CohereAsrError::options,
                *src_lane < src_lanes && *frames > 0 && *frames <= max_src,
                "chunk {frames} frames into source lane {src_lane} of {src_lanes} x {max_src}"
            );
            ensure_stage!(
                CohereAsrError::options,
                (base + frames) * bridge_in <= encoded.size() as usize / 4,
                "chunk rows {base}..{} overflow the {} row encoder output",
                base + frames,
                encoded.size() as usize / 4 / bridge_in
            );
        }
        let cross_width = self.heads * self.head_dim;
        let mut encoder = ctx.encoder("decoder-prime");
        // `k_work`/`v_work` hold one chunk at a time, so a batched prime still
        // needs one projection pass per distinct row count — but every dispatch
        // stays inside this one compute pass and submission.
        let group_by_frames = |frames: usize| -> Vec<usize> {
            spans
                .iter()
                .enumerate()
                .filter(|(_, span)| span.1 == frames)
                .map(|(index, _)| index)
                .collect()
        };
        let mut frames_seen: Vec<usize> = Vec::new();
        for span in spans {
            if !frames_seen.contains(&span.1) {
                frames_seen.push(span.1);
            }
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("decoder-prime"),
                timestamp_writes: None,
            });
            for frames in &frames_seen {
                for index in group_by_frames(*frames) {
                    let (base, _, src_lane) = spans[index];
                    kernels.gemm_auto(
                        ctx,
                        &mut pass,
                        &Gemm {
                            scale: None,
                            m: *frames,
                            n: bridge_width,
                            k: bridge_in,
                            a: encoded,
                            w: &self.weights.bridge,
                            bias: self.weights.bridge_bias.as_ref(),
                            c: &self.scratch.as_ref().expect("scratch checked").bridge,
                            alpha: 1.0,
                            beta: 0.0,
                            a_offset: base * bridge_in,
                            c_offset: src_lane * max_src * bridge_width,
                        },
                    )?;
                }
            }
            for index in 0..self.weights.layers.len() {
                let layer = &self.weights.layers[index];
                for frames in &frames_seen {
                    for span_index in group_by_frames(*frames) {
                        let (_, _, src_lane) = spans[span_index];
                        let scratch = self.scratch.as_ref().expect("scratch checked");
                        let a_base = src_lane * max_src * bridge_width;
                        let k = Gemm {
                            scale: layer.cross_attn.k.scale.as_ref(),
                            m: *frames,
                            n: cross_width,
                            k: hidden,
                            a: &scratch.bridge,
                            w: &layer.cross_attn.k.w,
                            bias: layer.cross_attn.k.bias.as_ref(),
                            c: &scratch.k_work,
                            alpha: 1.0,
                            beta: 0.0,
                            a_offset: a_base,
                            c_offset: 0,
                        };
                        let v = Gemm {
                            scale: layer.cross_attn.v.scale.as_ref(),
                            w: &layer.cross_attn.v.w,
                            bias: layer.cross_attn.v.bias.as_ref(),
                            c: &scratch.v_work,
                            ..k
                        };
                        kernels.gemm_shared_input(ctx, &mut pass, &[k, v])?;
                        kernels.dec_kv_pack(
                            ctx,
                            &mut pass,
                            &DecKvPack {
                                rows: *frames,
                                heads: self.heads,
                                head_dim: self.head_dim,
                                max_len: max_src,
                                rows_per_lane: 1,
                                positions: PackedPositions::RowIndex,
                                pos_offset: 0,
                                fixed_lane: Some(src_lane),
                                rope: false,
                                eps: self.eps,
                                k_in: &scratch.k_work,
                                v_in: &scratch.v_work,
                                k_offset: 0,
                                v_offset: 0,
                                weight: &layer.cross_attn.k_norm,
                                cos: &self.cos,
                                sin: &self.sin,
                                k_cache: &scratch.cross_k[index],
                                v_cache: &scratch.cross_v[index],
                            },
                        )?;
                    }
                }
            }
        }
        ctx.submit(encoder)?;
        Ok(())
    }

    /// One autoregressive step for every lane (`tokens.len() == lanes`),
    /// appended to `encoder` so a caller can fuse it with the following
    /// `proj_out` + `argmax` + readback into a single submission.
    ///
    /// `ids` holds the `lanes` tokens this step embeds. A pipelined decode reads
    /// it straight from the GPU (`next_tokens`, written by the previous step's
    /// `argmax_step` inside the same submission); beam search writes it from the
    /// host first.
    #[allow(clippy::too_many_arguments)]
    fn encode_step(
        &self,
        ctx: &mut GpuContext,
        kernels: &Kernels,
        encoder: &mut impl Dispatch,
        ids: &wgpu::Buffer,
        lanes: usize,
        position: usize,
        finished: &wgpu::Buffer,
    ) -> Result<()> {
        let (hidden, heads, kv_heads, dim, max_len, max_src, src_lanes) = {
            let scratch = self.scratch.as_ref().expect("scratch checked");
            (
                self.hidden,
                self.heads,
                self.kv_heads,
                self.head_dim,
                scratch.max_len,
                scratch.max_src,
                scratch.src_lanes,
            )
        };
        let _ = src_lanes;
        ensure_stage!(
            CohereAsrError::options,
            position < max_len,
            "decoding {position} tokens overflows the {max_len}-token cache"
        );
        let inter = self.weights.layers[0].mlp.gate_up.n / 2;
        let scratch = self.scratch.as_ref().expect("scratch checked");
        kernels.packed_embedding(
            ctx,
            encoder,
            &EmbedLookup {
                rows: lanes,
                dim: hidden,
                vocab: self.vocab,
                packed: true,
                ids,
                table: &self.weights.embed,
                out: &scratch.x,
            },
            self.weights.head.scale.as_ref(),
        )?;
        for index in 0..self.weights.layers.len() {
            let layer = &self.weights.layers[index];
            kernels.rms_norm(
                ctx,
                encoder,
                &RmsNorm {
                    rows: lanes,
                    dim: hidden,
                    eps: self.eps,
                    x: &scratch.x,
                    weight: &layer.input_layernorm,
                    out: &scratch.normed,
                },
            )?;
            let projections = [
                (&layer.self_attn.q, &scratch.q),
                (&layer.self_attn.k, &scratch.k),
                (&layer.self_attn.v, &scratch.v),
            ];
            if projections.iter().all(|(w, _)| w.scale.is_some()) {
                Self::shared_projections(
                    ctx,
                    kernels,
                    encoder,
                    lanes,
                    &scratch.normed,
                    projections,
                )?;
            } else {
                for (dense, dst) in projections {
                    Self::gemv(
                        ctx,
                        kernels,
                        encoder,
                        dense,
                        lanes,
                        &scratch.normed,
                        dst,
                        0.0,
                    )?;
                }
            }
            kernels.qk_norm_rope(
                ctx,
                encoder,
                &QkNorm {
                    rows: lanes,
                    heads,
                    head_dim: dim,
                    pos_offset: position,
                    eps: self.eps,
                    rope: true,
                    broadcast_position: true,
                    x_offset: 0,
                    out_offset: 0,
                    x: &scratch.q,
                    weight: &layer.self_attn.q_norm,
                    cos: &self.cos,
                    sin: &self.sin,
                    out: &scratch.q_out,
                    cache: kernels.scratch(),
                    scatter: None,
                },
            )?;
            // `K` (normed + rotated) and `V` (packed straight through) land in
            // the packed FP16 cache in **one** dispatch.
            kernels.dec_kv_pack(
                ctx,
                encoder,
                &DecKvPack {
                    rows: lanes,
                    heads: kv_heads,
                    head_dim: dim,
                    max_len,
                    rows_per_lane: 1,
                    positions: PackedPositions::Broadcast,
                    pos_offset: position,
                    fixed_lane: None,
                    rope: true,
                    eps: self.eps,
                    k_in: &scratch.k,
                    v_in: &scratch.v,
                    k_offset: 0,
                    v_offset: 0,
                    weight: &layer.self_attn.k_norm,
                    cos: &self.cos,
                    sin: &self.sin,
                    k_cache: &scratch.self_k[index],
                    v_cache: &scratch.self_v[index],
                },
            )?;
            kernels.decoder_self_attn(
                ctx,
                encoder,
                &Attention {
                    slots: lanes,
                    q_len: 1,
                    heads,
                    kv_heads,
                    head_dim: dim,
                    kv_len: position + 1,
                    kv_alloc: max_len,
                    kv_valid: position + 1,
                    kv_valid_per_lane: None,
                    pos_offset: position,
                    q_offset: 0,
                    kv_offset: 0,
                    scale: self.scale,
                    causal: true,
                    q: &scratch.q_out,
                    k: &scratch.self_k[index],
                    v: &scratch.self_v[index],
                    kv_packed: true,
                    finished: Some(finished),
                    slot_map: &scratch.slot_map,
                    out: &scratch.attn,
                },
            )?;
            // `o_proj` writes straight into the residual with `beta = 1.0`, so
            // the layer needs no separate `residual_add` pass.
            Self::gemv(
                ctx,
                kernels,
                encoder,
                &layer.self_attn.o,
                lanes,
                &scratch.attn,
                &scratch.x,
                1.0,
            )?;

            // Cross-attention over the primed chunk(s), with per-lane lengths.
            kernels.rms_norm(
                ctx,
                encoder,
                &RmsNorm {
                    rows: lanes,
                    dim: hidden,
                    eps: self.eps,
                    x: &scratch.x,
                    weight: &layer.post_attention_layernorm,
                    out: &scratch.normed,
                },
            )?;
            Self::gemv(
                ctx,
                kernels,
                encoder,
                &layer.cross_attn.q,
                lanes,
                &scratch.normed,
                &scratch.q,
                0.0,
            )?;
            kernels.qk_norm_rope(
                ctx,
                encoder,
                &QkNorm {
                    rows: lanes,
                    heads,
                    head_dim: dim,
                    pos_offset: 0,
                    eps: self.eps,
                    rope: false,
                    broadcast_position: true,
                    x_offset: 0,
                    out_offset: 0,
                    x: &scratch.q,
                    weight: &layer.cross_attn.q_norm,
                    cos: &self.cos,
                    sin: &self.sin,
                    out: &scratch.q_out,
                    cache: kernels.scratch(),
                    scatter: None,
                },
            )?;
            kernels.decoder_cross_attn(
                ctx,
                encoder,
                &Attention {
                    slots: lanes,
                    q_len: 1,
                    heads,
                    kv_heads: heads,
                    head_dim: dim,
                    kv_len: max_src,
                    kv_alloc: max_src,
                    kv_valid: max_src,
                    kv_valid_per_lane: Some(&scratch.kv_valid),
                    pos_offset: 0,
                    q_offset: 0,
                    kv_offset: 0,
                    scale: self.scale,
                    causal: false,
                    q: &scratch.q_out,
                    k: &scratch.cross_k[index],
                    v: &scratch.cross_v[index],
                    kv_packed: true,
                    finished: Some(finished),
                    slot_map: &scratch.cross_slot_map,
                    out: &scratch.attn,
                },
            )?;
            Self::gemv(
                ctx,
                kernels,
                encoder,
                &layer.cross_attn.o,
                lanes,
                &scratch.attn,
                &scratch.x,
                1.0,
            )?;

            // SwiGLU feed-forward.
            kernels.rms_norm(
                ctx,
                encoder,
                &RmsNorm {
                    rows: lanes,
                    dim: hidden,
                    eps: self.eps,
                    x: &scratch.x,
                    weight: &layer.final_layernorm,
                    out: &scratch.normed,
                },
            )?;
            Self::gemv(
                ctx,
                kernels,
                encoder,
                &layer.mlp.gate_up,
                lanes,
                &scratch.normed,
                &scratch.ff,
                0.0,
            )?;
            kernels.swiglu(
                ctx,
                encoder,
                &Swiglu {
                    rows: lanes,
                    width: inter,
                    concatenated: true,
                    gate: &scratch.ff,
                    up: kernels.zeros(),
                    out: &scratch.act,
                },
            )?;
            Self::gemv(
                ctx,
                kernels,
                encoder,
                &layer.mlp.down,
                lanes,
                &scratch.act,
                &scratch.x,
                1.0,
            )?;
        }
        let scratch = self.scratch.as_ref().expect("scratch checked");
        kernels.rms_norm(
            ctx,
            encoder,
            &RmsNorm {
                rows: lanes,
                dim: hidden,
                eps: self.eps,
                x: &scratch.x,
                weight: &self.weights.norm,
                out: &scratch.last,
            },
        )?;
        Ok(())
    }

    /// Appends `logits = last @ embed^T` to `encoder`.
    ///
    /// The output head is the widest projection of a decode step (`n` = the
    /// vocabulary), so it goes through the same `(slots, n, k)` selection every
    /// other layer uses: the batched GEMV at one or two lanes, the small-`M`
    /// tiled GEMM past that. Pinning it to the GEMV cost 1.58 ms at 28 lanes
    /// against the tiled kernel's 0.57 ms.
    fn encode_logits(
        &self,
        ctx: &mut GpuContext,
        kernels: &Kernels,
        encoder: &mut impl Dispatch,
        lanes: usize,
    ) -> Result<()> {
        let scratch = self.scratch.as_ref().expect("scratch checked");
        Self::gemv(
            ctx,
            kernels,
            encoder,
            &self.weights.head,
            lanes,
            &scratch.last,
            &scratch.logits,
            0.0,
        )
    }

    /// `[lanes, vocab]` logits of the current `last` hidden state.
    fn logits(&mut self, ctx: &mut GpuContext, kernels: &Kernels, lanes: usize) -> Result<()> {
        let mut encoder = ctx.encoder("decoder-logits");
        self.encode_logits(ctx, kernels, &mut encoder, lanes)?;
        ctx.submit(encoder)
    }

    /// One `[slots, k] @ [n, k]^T` projection of a decode step.
    ///
    /// Both kernels stream the same weights, so the choice is only about which
    /// one fills the adapter at this `(m, n, k)`; see the comment on `tiled`
    /// below for the measured crossover.
    #[allow(clippy::too_many_arguments)]
    fn gemv(
        ctx: &mut GpuContext,
        kernels: &Kernels,
        encoder: &mut impl Dispatch,
        dense: &Dense,
        slots: usize,
        x: &wgpu::Buffer,
        y: &wgpu::Buffer,
        beta: f32,
    ) -> Result<()> {
        // Measured crossover (`ct-bench --micro`):
        // * `s <= 10`: batched GEMV beats the `BM=32` tiled kernel on every
        //   shape (e.g. `s = 8`: `mlp-gate-up` 0.172 vs 0.245 ms, `proj-out`
        //   0.415 vs 0.564 ms, `mlp-down` 0.115 vs 0.233 ms).
        // * `s >= 12` & wide (`n > 1024`): tiled GEMM wins (`s = 16` `proj-out`
        //   0.563 vs 0.836 ms; `s = 30` 0.570 vs 1.579 ms).
        // * `s >= 17`: GEMV loops twice (>16 slots), so tiled GEMM wins every
        //   shape including narrow projections (`n <= 1024`).
        let narrow = dense.n <= 1024;
        let tiled = (!narrow && slots >= 12) || (narrow && slots >= 17);
        if tiled {
            return kernels.gemm_auto(
                ctx,
                encoder,
                &Gemm {
                    scale: dense.scale.as_ref(),
                    m: slots,
                    n: dense.n,
                    k: dense.k,
                    a: x,
                    w: &dense.w,
                    bias: dense.bias.as_ref(),
                    c: y,
                    alpha: 1.0,
                    beta,
                    a_offset: 0,
                    c_offset: 0,
                },
            );
        }
        // `beta = 1.0` folds `y` in as the residual, so an attention or MLP
        // output projection needs no separate `residual_add` pass.
        kernels.gemv_auto_batch(
            ctx,
            encoder,
            &Gemv {
                scale: dense.scale.as_ref(),
                slots,
                k: dense.k,
                n: dense.n,
                x,
                w: &dense.w,
                bias: dense.bias.as_ref(),
                y,
                alpha: 1.0,
                beta,
            },
        )
    }

    /// Prefill every lane's prompt into the self KV cache, leaving each lane's
    /// last hidden state in `last`.
    pub fn prefill(
        &mut self,
        ctx: &mut GpuContext,
        kernels: &Kernels,
        prompts: &[Vec<u32>],
    ) -> Result<()> {
        let lanes = prompts.len();
        ensure_stage!(
            CohereAsrError::options,
            lanes > 0 && panels_are_equal(prompts),
            "prefill needs equally long prompts, one per lane"
        );
        let prompt_len = prompts[0].len();
        let (hidden, heads, kv_heads, dim, max_len, max_src, rows) = {
            let scratch = self.scratch.as_ref().expect("scratch checked");
            ensure_stage!(
                CohereAsrError::options,
                scratch.lanes >= lanes && scratch.prefill_rows >= prompt_len,
                "the scratch holds {} lanes x {} rows, prefill needs {lanes} x {prompt_len}",
                scratch.lanes,
                scratch.prefill_rows
            );
            (
                self.hidden,
                self.heads,
                self.kv_heads,
                self.head_dim,
                scratch.max_len,
                scratch.max_src,
                lanes * prompt_len,
            )
        };
        let inter = self.weights.layers[0].mlp.gate_up.n / 2;
        let ids: Vec<u32> = prompts.iter().flatten().copied().collect();
        let scratch = self.scratch.as_mut().expect("scratch checked");
        ctx.queue()
            .write_buffer(&scratch.ids, 0, bytemuck::cast_slice(&ids));
        let mut encoder = ctx.encoder("decoder-prefill");
        kernels.packed_embedding(
            ctx,
            &mut encoder,
            &EmbedLookup {
                rows,
                dim: hidden,
                vocab: self.vocab,
                packed: true,
                ids: &scratch.ids,
                table: &self.weights.embed,
                out: &scratch.x,
            },
            self.weights.head.scale.as_ref(),
        )?;
        for index in 0..self.weights.layers.len() {
            let layer = &self.weights.layers[index];
            kernels.rms_norm(
                ctx,
                &mut encoder,
                &RmsNorm {
                    rows,
                    dim: hidden,
                    eps: self.eps,
                    x: &scratch.x,
                    weight: &layer.input_layernorm,
                    out: &scratch.normed,
                },
            )?;
            let projections = [
                (&layer.self_attn.q, &scratch.q),
                (&layer.self_attn.k, &scratch.k),
                (&layer.self_attn.v, &scratch.v),
            ];
            Self::shared_projections(
                ctx,
                kernels,
                &mut encoder,
                rows,
                &scratch.normed,
                projections,
            )?;
            for lane in 0..lanes {
                kernels.qk_norm_rope(
                    ctx,
                    &mut encoder,
                    &QkNorm {
                        rows: prompt_len,
                        heads,
                        head_dim: dim,
                        pos_offset: 0,
                        eps: self.eps,
                        rope: true,
                        broadcast_position: false,
                        x_offset: lane * prompt_len * heads * dim,
                        out_offset: lane * prompt_len * heads * dim,
                        x: &scratch.q,
                        weight: &layer.self_attn.q_norm,
                        cos: &self.cos,
                        sin: &self.sin,
                        out: &scratch.q_out,
                        cache: kernels.scratch(),
                        scatter: None,
                    },
                )?;
            }
            // Every lane's prompt keys (normed + rotated) and values
            // (packed straight through) in one dispatch.
            kernels.dec_kv_pack(
                ctx,
                &mut encoder,
                &DecKvPack {
                    rows,
                    heads: kv_heads,
                    head_dim: dim,
                    max_len,
                    rows_per_lane: prompt_len,
                    positions: PackedPositions::PerRow,
                    pos_offset: 0,
                    fixed_lane: None,
                    rope: true,
                    eps: self.eps,
                    k_in: &scratch.k,
                    v_in: &scratch.v,
                    k_offset: 0,
                    v_offset: 0,
                    weight: &layer.self_attn.k_norm,
                    cos: &self.cos,
                    sin: &self.sin,
                    k_cache: &scratch.self_k[index],
                    v_cache: &scratch.self_v[index],
                },
            )?;
            kernels.decoder_self_attn(
                ctx,
                &mut encoder,
                &Attention {
                    slots: lanes,
                    q_len: prompt_len,
                    heads,
                    kv_heads,
                    head_dim: dim,
                    kv_len: prompt_len,
                    kv_alloc: max_len,
                    kv_valid: prompt_len,
                    kv_valid_per_lane: None,
                    pos_offset: 0,
                    q_offset: 0,
                    kv_offset: 0,
                    scale: self.scale,
                    causal: true,
                    q: &scratch.q_out,
                    k: &scratch.self_k[index],
                    v: &scratch.self_v[index],
                    kv_packed: true,
                    finished: None,
                    slot_map: &scratch.slot_map,
                    out: &scratch.attn,
                },
            )?;
            Self::gemm(
                ctx,
                kernels,
                &mut encoder,
                &layer.self_attn.o,
                rows,
                heads * dim,
                &scratch.attn,
                &scratch.x,
                1.0,
            )?;

            kernels.rms_norm(
                ctx,
                &mut encoder,
                &RmsNorm {
                    rows,
                    dim: hidden,
                    eps: self.eps,
                    x: &scratch.x,
                    weight: &layer.post_attention_layernorm,
                    out: &scratch.normed,
                },
            )?;
            Self::gemm(
                ctx,
                kernels,
                &mut encoder,
                &layer.cross_attn.q,
                rows,
                hidden,
                &scratch.normed,
                &scratch.q,
                0.0,
            )?;
            for lane in 0..lanes {
                kernels.qk_norm_rope(
                    ctx,
                    &mut encoder,
                    &QkNorm {
                        rows: prompt_len,
                        heads,
                        head_dim: dim,
                        pos_offset: 0,
                        eps: self.eps,
                        rope: false,
                        broadcast_position: false,
                        x_offset: lane * prompt_len * heads * dim,
                        out_offset: lane * prompt_len * heads * dim,
                        x: &scratch.q,
                        weight: &layer.cross_attn.q_norm,
                        cos: &self.cos,
                        sin: &self.sin,
                        out: &scratch.q_out,
                        cache: kernels.scratch(),
                        scatter: None,
                    },
                )?;
            }
            kernels.decoder_cross_attn(
                ctx,
                &mut encoder,
                &Attention {
                    slots: lanes,
                    q_len: prompt_len,
                    heads,
                    kv_heads: heads,
                    head_dim: dim,
                    kv_len: max_src,
                    kv_alloc: max_src,
                    kv_valid: max_src,
                    kv_valid_per_lane: Some(&scratch.kv_valid),
                    pos_offset: 0,
                    q_offset: 0,
                    kv_offset: 0,
                    scale: self.scale,
                    causal: false,
                    q: &scratch.q_out,
                    k: &scratch.cross_k[index],
                    v: &scratch.cross_v[index],
                    kv_packed: true,
                    finished: None,
                    slot_map: &scratch.cross_slot_map,
                    out: &scratch.attn,
                },
            )?;
            Self::gemm(
                ctx,
                kernels,
                &mut encoder,
                &layer.cross_attn.o,
                rows,
                heads * dim,
                &scratch.attn,
                &scratch.x,
                1.0,
            )?;

            kernels.rms_norm(
                ctx,
                &mut encoder,
                &RmsNorm {
                    rows,
                    dim: hidden,
                    eps: self.eps,
                    x: &scratch.x,
                    weight: &layer.final_layernorm,
                    out: &scratch.normed,
                },
            )?;
            Self::gemm(
                ctx,
                kernels,
                &mut encoder,
                &layer.mlp.gate_up,
                rows,
                hidden,
                &scratch.normed,
                &scratch.ff,
                0.0,
            )?;
            kernels.swiglu(
                ctx,
                &mut encoder,
                &Swiglu {
                    rows,
                    width: inter,
                    concatenated: true,
                    gate: &scratch.ff,
                    up: kernels.zeros(),
                    out: &scratch.act,
                },
            )?;
            Self::gemm(
                ctx,
                kernels,
                &mut encoder,
                &layer.mlp.down,
                rows,
                inter,
                &scratch.act,
                &scratch.x,
                1.0,
            )?;
        }
        kernels.rms_norm(
            ctx,
            &mut encoder,
            &RmsNorm {
                rows,
                dim: hidden,
                eps: self.eps,
                x: &scratch.x,
                weight: &self.weights.norm,
                out: &scratch.normed,
            },
        )?;
        ctx.submit(encoder)?;
        // Copy each lane's final prompt row into `last`.
        let mut encoder = ctx.encoder("decoder-prefill-last");
        for lane in 0..lanes {
            kernels.copy_at(
                ctx,
                &mut encoder,
                hidden,
                &scratch.normed,
                (lane * prompt_len + prompt_len - 1) * hidden,
                &scratch.last,
                lane * hidden,
            )?;
        }
        ctx.submit(encoder)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm(
        ctx: &mut GpuContext,
        kernels: &Kernels,
        encoder: &mut impl Dispatch,
        dense: &Dense,
        rows: usize,
        k: usize,
        a: &wgpu::Buffer,
        c: &wgpu::Buffer,
        beta: f32,
    ) -> Result<()> {
        kernels.gemm_auto(
            ctx,
            encoder,
            &Gemm {
                scale: dense.scale.as_ref(),
                m: rows,
                n: dense.n,
                k,
                a,
                w: &dense.w,
                bias: dense.bias.as_ref(),
                c,
                alpha: 1.0,
                beta,
                a_offset: 0,
                c_offset: 0,
            },
        )
    }

    fn shared_projections<const N: usize>(
        ctx: &mut GpuContext,
        kernels: &Kernels,
        sink: &mut impl Dispatch,
        rows: usize,
        input: &wgpu::Buffer,
        projections: [(&Dense, &wgpu::Buffer); N],
    ) -> Result<()> {
        let gemms = projections.map(|(dense, output)| Gemm {
            scale: dense.scale.as_ref(),
            m: rows,
            n: dense.n,
            k: dense.k,
            a: input,
            w: &dense.w,
            bias: dense.bias.as_ref(),
            c: output,
            alpha: 1.0,
            beta: 0.0,
            a_offset: 0,
            c_offset: 0,
        });
        kernels.gemm_shared_input(ctx, sink, &gemms)
    }

    /// Greedy decoding of `prompts.len()` lanes, one token per lane per step.
    ///
    /// `N_PIPE` steps are recorded into one submission: the token a step embeds
    /// is the previous step's `argmax_step` output, still on the GPU, so only the
    /// token ring comes back to the host — one WDDM round trip per `N_PIPE`
    /// tokens instead of one per token. The emitted tokens are identical to a
    /// strictly one-step-at-a-time loop.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_greedy(
        &mut self,
        ctx: &mut GpuContext,
        kernels: &Kernels,
        prompts: &[Vec<u32>],
        max_new_tokens: usize,
        eos_token_id: u32,
        pad_token_id: u32,
        guard: crate::cpu_decoder::RepetitionGuard,
    ) -> Result<Vec<Vec<u32>>> {
        self.decode_greedy_with_punct_mass(
            ctx,
            kernels,
            prompts,
            max_new_tokens,
            eos_token_id,
            pad_token_id,
            guard,
            None,
        )
    }

    /// Like [`Self::decode_greedy`], optionally combining clause/sentence
    /// punctuation logit mass inside `argmax_step` for `<|pnc|>` collapse
    /// recovery (identical math to the CPU path).
    #[allow(clippy::too_many_arguments)]
    pub fn decode_greedy_with_punct_mass(
        &mut self,
        ctx: &mut GpuContext,
        kernels: &Kernels,
        prompts: &[Vec<u32>],
        max_new_tokens: usize,
        eos_token_id: u32,
        pad_token_id: u32,
        guard: crate::cpu_decoder::RepetitionGuard,
        punct_mass: Option<crate::punct_recovery::PunctMassParams<'_>>,
    ) -> Result<Vec<Vec<u32>>> {
        let lanes = prompts.len();
        let prompt_len = prompts.first().map(Vec::len).unwrap_or(0);
        ensure_stage!(
            CohereAsrError::options,
            lanes > 0 && prompt_len > 0 && max_new_tokens > 0,
            "greedy decoding needs at least one prompt and one new token"
        );
        self.prefill(ctx, kernels, prompts)?;
        let mut generated: Vec<Vec<u32>> = vec![Vec::with_capacity(max_new_tokens); lanes];
        let mut finished = vec![false; lanes];
        // The per-lane step state lives on the GPU: `finished` (EOS reached),
        // `next_tokens` (what the next step embeds), the token ring, and the
        // 64-token repetition-guard history ring.
        let (ids, logits, gpu_finished, ring, history, staging) = {
            let scratch = self.scratch.as_ref().expect("scratch checked");
            (
                scratch.next_tokens.clone(),
                scratch.logits.clone(),
                scratch.finished.clone(),
                scratch.token_ring.clone(),
                scratch.token_history.clone(),
                scratch.readback.clone(),
            )
        };
        let start = vec![0u32; lanes];
        ctx.queue()
            .write_buffer(&gpu_finished, 0, bytemuck::cast_slice(&start));
        let start = vec![pad_token_id; lanes];
        ctx.queue()
            .write_buffer(&ids, 0, bytemuck::cast_slice(&start));
        let hist_zero = vec![0u32; lanes * (crate::cpu_decoder::RepetitionGuard::HISTORY_CAP + 1)];
        ctx.queue()
            .write_buffer(&history, 0, bytemuck::cast_slice(&hist_zero));
        let trace = std::env::var_os("CT_TRACE").is_some();
        let mut gen_started = Instant::now();
        let mut step = 0usize;
        let mut head_ready = true;
        let pipe = if lanes >= 4 { MAX_PIPE } else { N_PIPE };
        // No scratch resize or model change can happen between these steps.
        // Only the resource bindings are reused, never the token/slot offsets.
        let recording = ctx.decode_recording();
        let ctx = &mut *recording.ctx;
        while step < max_new_tokens && !finished.iter().all(|done| *done) {
            let batch = pipe.min(max_new_tokens - step);
            let mut encoder = ctx.encoder("decoder-steps");
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("decoder-steps"),
                    timestamp_writes: None,
                });
                for slot in 0..batch {
                    ctx.begin_decode_step();
                    if head_ready {
                        // `prefill` already left every lane's last hidden state in
                        // `last`, so the first token needs only the output head.
                        head_ready = false;
                    } else {
                        self.encode_step(
                            ctx,
                            kernels,
                            &mut pass,
                            &ids,
                            lanes,
                            // `prefill` populated slots `0..prompt_len`; the token
                            // just emitted from step `s` belongs at `prompt_len + s`.
                            prompt_len + step + slot - 1,
                            &gpu_finished,
                        )?;
                    }
                    self.encode_logits(ctx, kernels, &mut pass, lanes)?;
                    kernels.argmax_step(
                        ctx,
                        &mut pass,
                        lanes,
                        self.vocab,
                        slot,
                        eos_token_id,
                        pad_token_id,
                        guard,
                        punct_mass,
                        &logits,
                        &gpu_finished,
                        &ids,
                        &ring,
                        &history,
                    )?;
                }
            }
            encoder.copy_buffer_to_buffer(&ring, 0, &staging, 0, (batch * lanes * 4) as u64);
            let emitted = ctx.submit_and_read_u32(encoder, &staging, batch * lanes)?;
            if trace {
                eprintln!(
                    "  step {step:3}..{}: {:.3} ms (lanes {lanes})",
                    step + batch - 1,
                    gen_started.elapsed().as_secs_f64() * 1000.0
                );
                gen_started = Instant::now();
            }
            for slot in 0..batch {
                for lane in 0..lanes {
                    if finished[lane] {
                        continue;
                    }
                    let token = emitted[slot * lanes + lane];
                    generated[lane].push(token);
                    if token == eos_token_id {
                        finished[lane] = true;
                    }
                }
            }
            step += batch;
        }
        for (row, prompt) in generated.iter_mut().zip(prompts) {
            let mut sequence = prompt.clone();
            sequence.append(row);
            *row = sequence;
        }
        Ok(generated)
    }

    /// Beam search for one prompt, matching `transformers`' `BeamSearchScorer`.
    pub fn decode_beam(
        &mut self,
        ctx: &mut GpuContext,
        kernels: &Kernels,
        prompt: &[u32],
        options: BeamOptions,
    ) -> Result<Vec<u32>> {
        let beams = options.num_beams.max(1);
        ensure_stage!(
            CohereAsrError::options,
            (2..=MAX_DECODE_LANES).contains(&beams) && !prompt.is_empty(),
            "beam search needs 2..={MAX_DECODE_LANES} beams"
        );
        let prompt_len = prompt.len();
        let lane_prompts: Vec<Vec<u32>> = vec![prompt.to_vec(); beams];
        self.prefill(ctx, kernels, &lane_prompts)?;
        let vocab = self.vocab;
        let mut beam_scores = vec![0.0f32; beams];
        for (lane, score) in beam_scores.iter_mut().enumerate() {
            if lane != 0 {
                *score = -1e9;
            }
        }
        let mut sequences: Vec<Vec<u32>> = lane_prompts.clone();
        let mut hypotheses =
            BeamHypotheses::new(beams, options.length_penalty, options.early_stopping);
        let candidates = 2 * beams;
        let mut combined = vec![0.0f32; beams * vocab];
        let mut sorted_scores = vec![0.0f32; candidates];
        let mut sorted_indices = vec![0u32; candidates];
        let mut done = false;
        let mut next_tokens = vec![options.pad_token_id; beams];
        for step in 0..options.max_new_tokens {
            self.logits(ctx, kernels, beams)?;
            let scratch = self.scratch.as_ref().expect("scratch checked");
            let logits = ctx.read_f32(&scratch.logits, beams * vocab)?;
            for lane in 0..beams {
                let mut row = logits[lane * vocab..(lane + 1) * vocab].to_vec();
                let (banned, ban_count) = options.repetition_guard.banned_tokens(
                    &sequences[lane][prompt_len..],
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
                    combined[lane * vocab + token] = value + beam_scores[lane];
                }
            }
            top_k(
                &combined,
                candidates,
                0.0,
                &mut sorted_scores,
                &mut sorted_indices,
            );
            let cur_len = prompt_len + step + 1;
            let best_candidate = sorted_scores[0];
            let mut next_beam_scores = vec![0.0f32; beams];
            let mut next_indices = vec![0usize; beams];
            if done {
                for lane in 0..beams {
                    next_beam_scores[lane] = beam_scores[lane];
                    next_indices[lane] = lane;
                }
            } else {
                let mut filled = 0usize;
                for rank in 0..candidates {
                    let score = sorted_scores[rank];
                    let index = sorted_indices[rank] as usize;
                    let token = (index % vocab) as u32;
                    let source = index / vocab;
                    if token == options.eos_token_id {
                        if rank >= beams {
                            continue;
                        }
                        let mut tokens = sequences[source].clone();
                        tokens.push(token);
                        hypotheses.add(tokens, f64::from(score), cur_len - prompt_len);
                    } else {
                        next_beam_scores[filled] = score;
                        next_tokens[filled] = token;
                        next_indices[filled] = source;
                        filled += 1;
                    }
                    if filled == beams {
                        break;
                    }
                }
                ensure_stage!(
                    CohereAsrError::options,
                    filled == beams,
                    "beam search could not fill {beams} lanes ({filled})"
                );
                done = hypotheses.is_done(f64::from(best_candidate), cur_len, prompt_len);
            }
            if done {
                // HuggingFace stops here: the completed hypotheses are already
                // collected and the surviving open beams are not added.
                break;
            }
            // Reorder the self KV cache lanes on the GPU, then append the
            // selected tokens and decode them.
            self.reorder_lanes(ctx, kernels, &next_indices, cur_len)?;
            let mut next_sequences = Vec::with_capacity(beams);
            for lane in 0..beams {
                let mut sequence = sequences[next_indices[lane]].clone();
                sequence.push(next_tokens[lane]);
                next_sequences.push(sequence);
            }
            sequences = next_sequences;
            beam_scores = next_beam_scores;
            if step + 1 == options.max_new_tokens {
                // The final token has already been selected. No subsequent
                // step consumes its KV entry or logits.
                break;
            }
            let mut encoder = ctx.encoder("decoder-step");
            let ids = self.scratch.as_ref().expect("scratch checked").ids.clone();
            ctx.queue()
                .write_buffer(&ids, 0, bytemuck::cast_slice(&next_tokens));
            self.encode_step(
                ctx,
                kernels,
                &mut encoder,
                &ids,
                beams,
                // `cur_len` is the sequence length after appending `next_tokens`;
                // their 0-based KV/RoPE position is `cur_len - 1`.
                cur_len - 1,
                kernels.zeros(),
            )?;
            ctx.submit(encoder)?;
        }
        if !done {
            for lane in 0..beams {
                hypotheses.add(
                    sequences[lane].clone(),
                    f64::from(beam_scores[lane]),
                    sequences[lane].len() - prompt_len,
                );
            }
        }
        let best = hypotheses
            .best()
            .map(|hypothesis| hypothesis.tokens)
            .unwrap_or_default();
        Ok(best)
    }

    /// `dst[lane] = src[map[lane]]` for every layer, swapping the cache sets.
    fn reorder_lanes(
        &mut self,
        ctx: &mut GpuContext,
        kernels: &Kernels,
        map: &[usize],
        tokens: usize,
    ) -> Result<()> {
        let (max_len, kv_heads, head_dim) = {
            let scratch = self.scratch.as_ref().expect("scratch checked");
            ensure_stage!(
                CohereAsrError::options,
                !scratch.self_k_alt.is_empty(),
                "beam reorder needs a scratch allocated with `reorder = true`"
            );
            (scratch.max_len, self.kv_heads, self.head_dim)
        };
        let lanes = map.len();
        let map32: Vec<u32> = map.iter().map(|lane| *lane as u32).collect();
        let scratch = self.scratch.as_mut().expect("scratch checked");
        ctx.queue()
            .write_buffer(&scratch.kv_map, 0, bytemuck::cast_slice(&map32));
        let mut encoder = ctx.encoder("decoder-reorder");
        for index in 0..self.weights.layers.len() {
            kernels.kv_reorder(
                ctx,
                &mut encoder,
                &KvReorder {
                    max_len,
                    kv_heads,
                    head_words: head_dim / 2,
                    map: &scratch.kv_map,
                    src: &scratch.self_k[index],
                    dst: &scratch.self_k_alt[index],
                },
            )?;
            kernels.kv_reorder(
                ctx,
                &mut encoder,
                &KvReorder {
                    max_len,
                    kv_heads,
                    head_words: head_dim / 2,
                    map: &scratch.kv_map,
                    src: &scratch.self_v[index],
                    dst: &scratch.self_v_alt[index],
                },
            )?;
        }
        ctx.submit(encoder)?;
        // Only the used prefix matters; swapping whole buffers keeps every
        // layer's binding consistent.
        std::mem::swap(&mut scratch.self_k, &mut scratch.self_k_alt);
        std::mem::swap(&mut scratch.self_v, &mut scratch.self_v_alt);
        let _ = (lanes, tokens);
        Ok(())
    }
}

fn panels_are_equal(prompts: &[Vec<u32>]) -> bool {
    let Some(first) = prompts.first() else {
        return false;
    };
    let len = first.len();
    prompts.iter().all(|prompt| prompt.len() == len)
}

/// Diagnostics helper: the alignment logits a CTC-only pass would need.
pub type DecoderAlignmentLogits = AlignmentLogits;

/// Keeps `BulkUpload` in the module's public surface documentation.
#[allow(dead_code)]
fn _upload(upload: &mut BulkUpload<'_>) {
    let _ = upload.pending();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{CohereAsrConfig, ProcessorConfig};
    use crate::cpu_decoder::greedy_decode;
    use crate::cpu_encoder::CohereEncoderCpu;
    use crate::gpu::{DeviceSelector, GpuContext};
    use crate::mel::FeatureExtractor;
    use crate::reference::Reference;

    struct Fixture {
        config: CohereAsrConfig,
        features: crate::mel::MelFeatures,
        store: WeightStore,
        reference: Reference,
    }

    fn fixture() -> Option<Fixture> {
        let dir = crate::config::tests::nano_dir();
        let reference = Reference::load(&Reference::nano_dir("15s_en_en"))?;
        if !crate::config::is_checkpoint_dir(&dir) {
            eprintln!("skipping: no checkpoint at {}", dir.display());
            return None;
        }
        let wav = std::path::PathBuf::from("D:/Qwen3-ASR/fixtures/15s_en.wav");
        if !wav.is_file() {
            eprintln!("skipping: no {}", wav.display());
            return None;
        }
        let config = CohereAsrConfig::load(&dir).unwrap();
        let processor = ProcessorConfig::load(&dir).unwrap();
        let extractor = FeatureExtractor::new(&processor.feature_extractor).unwrap();
        let samples =
            crate::audio::load_path(wav.as_path(), crate::ChannelSelector::Average).unwrap();
        let features = extractor.extract(&samples).unwrap();
        let store = WeightStore::load(&dir).unwrap();
        Some(Fixture {
            config,
            features,
            store,
            reference,
        })
    }

    #[test]
    fn batched_greedy_matches_the_single_lane_runs() {
        let Some(fixture) = fixture() else {
            return;
        };
        let selector = DeviceSelector::from_env().unwrap_or_default();
        let mut ctx = match GpuContext::new_on(&selector) {
            Ok(ctx) => ctx,
            Err(error) => {
                eprintln!("skipping: no GPU adapter ({error})");
                return;
            }
        };
        let kernels = Kernels::new(&ctx).unwrap();
        let prompt: Vec<u32> = fixture
            .reference
            .get("decoder_input_ids")
            .data
            .iter()
            .map(|value| *value as u32)
            .collect();
        let encoded = CohereEncoderCpu::load(&fixture.store, &fixture.config.encoder_config)
            .unwrap()
            .forward(
                fixture.features.row(0),
                fixture.features.n_frames,
                Some(fixture.features.attention_mask_row(0)),
                None,
                &[],
            )
            .unwrap();
        let frames = encoded.frames;
        let hidden = ctx.upload_f32("fixture-hidden", &encoded.hidden);
        let max_new = 512 - prompt.len();
        let mut gpu =
            CohereDecoderGpu::load(&ctx, &fixture.store, &fixture.config.decoder_config).unwrap();
        gpu.ensure_capacity(
            &ctx,
            1,
            prompt.len() + max_new,
            1,
            frames,
            prompt.len(),
            false,
        )
        .unwrap();
        gpu.prime_cross(&mut ctx, &kernels, 0, &hidden, frames, 0)
            .unwrap();
        gpu.set_sources(&ctx, &[0], &[frames]).unwrap();
        let single = gpu
            .decode_greedy(
                &mut ctx,
                &kernels,
                std::slice::from_ref(&prompt),
                max_new,
                3,
                2,
                crate::cpu_decoder::RepetitionGuard::DEFAULT,
            )
            .unwrap();

        // Two lanes share one source chunk: the batched step must be exact.
        gpu.ensure_capacity(
            &ctx,
            2,
            prompt.len() + max_new,
            1,
            frames,
            prompt.len(),
            false,
        )
        .unwrap();
        gpu.prime_cross(&mut ctx, &kernels, 0, &hidden, frames, 0)
            .unwrap();
        gpu.set_sources(&ctx, &[0, 0], &[frames]).unwrap();
        let batched = gpu
            .decode_greedy(
                &mut ctx,
                &kernels,
                &[prompt.clone(), prompt.clone()],
                max_new,
                3,
                2,
                crate::cpu_decoder::RepetitionGuard::DEFAULT,
            )
            .unwrap();
        assert_eq!(batched[0], single[0], "lane 0");
        assert_eq!(batched[1], single[0], "lane 1");
    }

    #[test]
    fn beam_search_matches_the_cpu_and_the_reference() {
        let Some(fixture) = fixture() else {
            return;
        };
        let selector = DeviceSelector::from_env().unwrap_or_default();
        let mut ctx = match GpuContext::new_on(&selector) {
            Ok(ctx) => ctx,
            Err(error) => {
                eprintln!("skipping: no GPU adapter ({error})");
                return;
            }
        };
        let kernels = Kernels::new(&ctx).unwrap();
        let prompt: Vec<u32> = fixture
            .reference
            .get("decoder_input_ids")
            .data
            .iter()
            .map(|value| *value as u32)
            .collect();
        let encoded = CohereEncoderCpu::load(&fixture.store, &fixture.config.encoder_config)
            .unwrap()
            .forward(
                fixture.features.row(0),
                fixture.features.n_frames,
                Some(fixture.features.attention_mask_row(0)),
                None,
                &[],
            )
            .unwrap();
        let frames = encoded.frames;
        let hidden = ctx.upload_f32("fixture-hidden", &encoded.hidden);
        let cpu_decoder = crate::cpu_decoder::CohereDecoderCpu::load(
            &fixture.store,
            &fixture.config.decoder_config,
        )
        .unwrap();
        let bridge = cpu_decoder.bridge(&encoded.hidden, frames).unwrap();
        let mut gpu =
            CohereDecoderGpu::load(&ctx, &fixture.store, &fixture.config.decoder_config).unwrap();
        for beams in [2usize, 4] {
            let max_new = 512 - prompt.len();
            let expected: Vec<u32> = fixture.reference.result(&format!("beam{beams}_ids"))[0]
                .as_array()
                .unwrap()
                .iter()
                .map(|value| value.as_u64().unwrap() as u32)
                .collect();
            let cpu = crate::cpu_decoder::beam_search(
                &cpu_decoder,
                &bridge,
                frames,
                std::slice::from_ref(&prompt),
                BeamOptions {
                    num_beams: beams,
                    length_penalty: 1.0,
                    early_stopping: false,
                    max_new_tokens: max_new,
                    eos_token_id: 3,
                    pad_token_id: 2,
                    repetition_guard: crate::cpu_decoder::RepetitionGuard::DEFAULT,
                },
            )
            .unwrap();
            gpu.ensure_capacity(
                &ctx,
                beams,
                prompt.len() + max_new,
                1,
                frames,
                prompt.len(),
                true,
            )
            .unwrap();
            gpu.prime_cross(&mut ctx, &kernels, 0, &hidden, frames, 0)
                .unwrap();
            gpu.set_sources(&ctx, &vec![0; beams], &[frames]).unwrap();
            let got = gpu
                .decode_beam(
                    &mut ctx,
                    &kernels,
                    &prompt,
                    BeamOptions {
                        num_beams: beams,
                        length_penalty: 1.0,
                        early_stopping: false,
                        max_new_tokens: max_new,
                        eos_token_id: 3,
                        pad_token_id: 2,
                        repetition_guard: crate::cpu_decoder::RepetitionGuard::DEFAULT,
                    },
                )
                .unwrap();
            eprintln!(
                "beam {beams}: gpu {} tokens, cpu {} tokens, reference {} tokens",
                got.len(),
                cpu[0].len(),
                expected.len()
            );
            assert_eq!(got, cpu[0], "GPU vs CPU beam {beams}");
            assert_eq!(got, expected, "GPU vs reference beam {beams}");
        }
    }

    #[test]
    fn greedy_decode_matches_the_cpu_and_the_reference() {
        let Some(fixture) = fixture() else {
            return;
        };
        let selector = DeviceSelector::from_env().unwrap_or_default();
        let mut ctx = match GpuContext::new_on(&selector) {
            Ok(ctx) => ctx,
            Err(error) => {
                eprintln!("skipping: no GPU adapter ({error})");
                return;
            }
        };
        let kernels = Kernels::new(&ctx).unwrap();
        let prompt: Vec<u32> = fixture
            .reference
            .get("decoder_input_ids")
            .data
            .iter()
            .map(|value| *value as u32)
            .collect();
        let encoded = CohereEncoderCpu::load(&fixture.store, &fixture.config.encoder_config)
            .unwrap()
            .forward(
                fixture.features.row(0),
                fixture.features.n_frames,
                Some(fixture.features.attention_mask_row(0)),
                None,
                &[],
            )
            .unwrap();
        let frames = encoded.frames;
        let expected_tokens: Vec<u32> = fixture.reference.result("greedy_ids")[0]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_u64().unwrap() as u32)
            .collect();
        let max_new = 512 - prompt.len();
        let cpu_decoder = crate::cpu_decoder::CohereDecoderCpu::load(
            &fixture.store,
            &fixture.config.decoder_config,
        )
        .unwrap();
        let bridge = cpu_decoder.bridge(&encoded.hidden, frames).unwrap();
        let cpu_tokens = greedy_decode(
            &cpu_decoder,
            &bridge,
            frames,
            std::slice::from_ref(&prompt),
            max_new,
            3,
            2,
            crate::cpu_decoder::RepetitionGuard::DEFAULT,
        )
        .unwrap();

        let hidden = ctx.upload_f32("fixture-hidden", &encoded.hidden);
        let mut gpu =
            CohereDecoderGpu::load(&ctx, &fixture.store, &fixture.config.decoder_config).unwrap();
        gpu.ensure_capacity(
            &ctx,
            1,
            prompt.len() + max_new,
            1,
            frames,
            prompt.len(),
            false,
        )
        .unwrap();
        gpu.prime_cross(&mut ctx, &kernels, 0, &hidden, frames, 0)
            .unwrap();
        gpu.set_sources(&ctx, &[0], &[frames]).unwrap();
        let gpu_tokens = gpu
            .decode_greedy(
                &mut ctx,
                &kernels,
                std::slice::from_ref(&prompt),
                max_new,
                3,
                2,
                crate::cpu_decoder::RepetitionGuard::DEFAULT,
            )
            .unwrap();
        eprintln!(
            "gpu {} tokens, cpu {} tokens, reference {} tokens",
            gpu_tokens[0].len(),
            cpu_tokens[0].len(),
            expected_tokens.len()
        );
        assert_eq!(gpu_tokens[0], cpu_tokens[0], "GPU vs CPU greedy");
        assert_eq!(gpu_tokens[0], expected_tokens, "GPU vs reference greedy");
    }

    #[test]
    fn gpu_kv_position_parity_and_scratch_reuse() {
        let dir = crate::config::tests::nano_dir();
        let wav = std::path::PathBuf::from("D:/Qwen3-ASR/fixtures/15s_en.wav");
        if !crate::config::is_checkpoint_dir(&dir) || !wav.is_file() {
            eprintln!("skipping: nano checkpoint or 15s_en.wav missing");
            return;
        }
        let selector = DeviceSelector::from_env().unwrap_or_default();
        let mut ctx = match GpuContext::new_on(&selector) {
            Ok(ctx) => ctx,
            Err(error) => {
                eprintln!("skipping: no GPU adapter ({error})");
                return;
            }
        };
        let kernels = Kernels::new(&ctx).unwrap();
        let config = CohereAsrConfig::load(&dir).unwrap();
        let processor = ProcessorConfig::load(&dir).unwrap();
        let tokenizers = crate::tokenizer::Tokenizers::load(&dir).unwrap();
        let prompt = tokenizers
            .render_prompt(
                &processor,
                crate::tokenizer::TranscriptMode::Verbatim,
                Some(crate::tokenizer::Language::En),
            )
            .unwrap()
            .token_ids;
        let eos = config
            .decoder_config
            .eos_token_id
            .or(config.eos_token_id)
            .unwrap_or(3);
        let pad = config
            .decoder_config
            .pad_token_id
            .or(config.pad_token_id)
            .unwrap_or(2);
        let extractor = FeatureExtractor::new(&processor.feature_extractor).unwrap();
        let samples =
            crate::audio::load_path(wav.as_path(), crate::ChannelSelector::Average).unwrap();
        let features = extractor.extract(&samples).unwrap();
        let store = WeightStore::load(&dir).unwrap();
        let encoded = CohereEncoderCpu::load(&store, &config.encoder_config)
            .unwrap()
            .forward(
                features.row(0),
                features.n_frames,
                Some(features.attention_mask_row(0)),
                None,
                &[],
            )
            .unwrap();
        let frames = encoded.frames;
        let hidden = ctx.upload_f32("kv-test-hidden", &encoded.hidden);
        let cpu_dec =
            crate::cpu_decoder::CohereDecoderCpu::load(&store, &config.decoder_config).unwrap();
        let bridge = cpu_dec.bridge(&encoded.hidden, frames).unwrap();

        let max_new = 16usize;
        let beam_max_new = 12usize;
        let mut long_prompt = prompt.clone();
        long_prompt.extend_from_slice(&[50, 51, 52, 53, 54, 55, 56, 57]);

        let cpu_greedy = greedy_decode(
            &cpu_dec,
            &bridge,
            frames,
            std::slice::from_ref(&prompt),
            max_new,
            eos,
            pad,
            crate::cpu_decoder::RepetitionGuard::DEFAULT,
        )
        .unwrap();
        let cpu_beam = crate::cpu_decoder::beam_search(
            &cpu_dec,
            &bridge,
            frames,
            std::slice::from_ref(&prompt),
            BeamOptions {
                num_beams: 2,
                length_penalty: 1.0,
                early_stopping: false,
                max_new_tokens: beam_max_new,
                eos_token_id: eos,
                pad_token_id: pad,
                repetition_guard: crate::cpu_decoder::RepetitionGuard::DEFAULT,
            },
        )
        .unwrap();

        let mut gpu = CohereDecoderGpu::load(&ctx, &store, &config.decoder_config).unwrap();
        let max_len = long_prompt.len() + max_new;
        gpu.ensure_capacity(&ctx, 2, max_len, 2, frames, long_prompt.len(), true)
            .unwrap();
        // Prime source lane 0 with noise/zeros and source lane 1 with real frames.
        let dummy_hidden = vec![0.25f32; encoded.hidden.len()];
        let dummy_buf = ctx.upload_f32("kv-test-dummy", &dummy_hidden);
        gpu.prime_cross(&mut ctx, &kernels, 0, &dummy_buf, frames, 0)
            .unwrap();
        gpu.prime_cross(&mut ctx, &kernels, 1, &hidden, frames, 0)
            .unwrap();
        gpu.set_sources(&ctx, &[1], &[frames, frames]).unwrap();

        // 1. Fresh scratch greedy (also exercises nonzero source lane -> decoder lane 0).
        let gpu_greedy_fresh = gpu
            .decode_greedy(
                &mut ctx,
                &kernels,
                std::slice::from_ref(&prompt),
                max_new,
                eos,
                pad,
                crate::cpu_decoder::RepetitionGuard::DEFAULT,
            )
            .unwrap();
        assert_eq!(
            gpu_greedy_fresh[0], cpu_greedy[0],
            "fresh greedy GPU vs CPU (source lane 1 -> lane 0)"
        );

        // 2. Pollute KV slots [prompt.len()..long_prompt.len()] with a longer prompt,
        //    then re-run the shorter prompt on the exact same scratch.
        gpu.prefill(&mut ctx, &kernels, std::slice::from_ref(&long_prompt))
            .unwrap();
        let gpu_greedy_reused = gpu
            .decode_greedy(
                &mut ctx,
                &kernels,
                std::slice::from_ref(&prompt),
                max_new,
                eos,
                pad,
                crate::cpu_decoder::RepetitionGuard::DEFAULT,
            )
            .unwrap();
        assert_eq!(
            gpu_greedy_reused[0], cpu_greedy[0],
            "reused-scratch greedy GPU vs CPU after longer prompt"
        );

        // 3. Direct logit check after first generated token (`step = 1`, KV pos = prompt.len()).
        let first_tok = cpu_greedy[0][prompt.len()];
        let mut cpu_cache = cpu_dec.cache(1, max_len, frames);
        cpu_dec
            .prime_cross(&mut cpu_cache, &bridge, frames)
            .unwrap();
        let _ = cpu_dec
            .prefill(
                &mut cpu_cache,
                &bridge,
                frames,
                std::slice::from_ref(&prompt),
            )
            .unwrap();
        let cpu_logits = cpu_dec.step(&mut cpu_cache, &[first_tok]).unwrap();
        gpu.prefill(&mut ctx, &kernels, std::slice::from_ref(&long_prompt))
            .unwrap();
        gpu.prefill(&mut ctx, &kernels, std::slice::from_ref(&prompt))
            .unwrap();
        let ids_buf = gpu.scratch.as_ref().unwrap().next_tokens.clone();
        ctx.queue()
            .write_buffer(&ids_buf, 0, bytemuck::cast_slice(&[first_tok]));
        let mut enc = ctx.encoder("kv-test-step");
        gpu.encode_step(
            &mut ctx,
            &kernels,
            &mut enc,
            &ids_buf,
            1,
            prompt.len(),
            kernels.zeros(),
        )
        .unwrap();
        ctx.submit(enc).unwrap();
        gpu.logits(&mut ctx, &kernels, 1).unwrap();
        let gpu_logits = ctx
            .read_f32(&gpu.scratch.as_ref().unwrap().logits, gpu.vocab)
            .unwrap();
        assert!(
            gpu_logits.iter().all(|v| v.is_finite()) && cpu_logits.iter().all(|v| v.is_finite()),
            "non-finite logits in step-1 KV parity check"
        );
        let max_diff = gpu_logits
            .iter()
            .zip(&cpu_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("step-1 logit max_diff={max_diff:.6}");
        assert!(max_diff < 0.05, "step-1 logit mismatch: {max_diff}");

        // 4. Beam search (2 beams) after longer-prompt KV pollution.
        gpu.set_sources(&ctx, &[1, 1], &[frames, frames]).unwrap();
        gpu.prefill(&mut ctx, &kernels, &[long_prompt.clone(), long_prompt])
            .unwrap();
        let gpu_beam_reused = gpu
            .decode_beam(
                &mut ctx,
                &kernels,
                &prompt,
                BeamOptions {
                    num_beams: 2,
                    length_penalty: 1.0,
                    early_stopping: false,
                    max_new_tokens: beam_max_new,
                    eos_token_id: eos,
                    pad_token_id: pad,
                    repetition_guard: crate::cpu_decoder::RepetitionGuard::DEFAULT,
                },
            )
            .unwrap();
        assert_eq!(
            gpu_beam_reused, cpu_beam[0],
            "reused-scratch beam(2) GPU vs CPU after longer prompt"
        );
    }
}
