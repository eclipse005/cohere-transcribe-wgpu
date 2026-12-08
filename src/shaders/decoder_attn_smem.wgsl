// Single-query decode attention over a **packed IEEE-754 FP16** KV cache.
//
// `attn.wgsl` puts a warp on `(slot, query, head)` and reduces the per-key dot
// product across the warp. Without hardware subgroup reductions that reduction
// is a shared-memory pass plus a barrier for *every key*, so at `kv_len = 375` a
// single decoded token pays 375 barriers and 375 warp-wide sums.
//
// Here a warp owns one `(slot, head)` and its **lanes are keys**: lane `l`
// computes `score(q, k_{t0+l})` on its own, so the score never needs a
// cross-lane reduction — only the tile's running max and running sum do, and
// those are one `SubgroupMode`-selected warp reduction per 32 keys instead of
// per key. Every accumulator, every dot product, every scaling factor and the
// final division stay `f32`.
//
// # Packed FP16
//
// `keys`/`vals` are `array<u32>`, two IEEE-754 binary16 values per word, written
// by `dec_kv_pack.wgsl` with the **core** WGSL `pack2x16float` /
// `unpack2x16float` pair. That halves every KV byte the decode step reads
// (which is what lets a 2B 878 s audio decode all 28 chunks in one wave) and
// needs no feature at all: no `SHADER_F16`, no `enable f16;`, no extension.
// `head_dim % 2 == 0` is checked at load time, and both published checkpoints
// are `head_dim = 128`.
//
// # What one 32-key tile costs, per lane
//
// * the score: `DIM / 8` `vec4<u32>` loads of its own key row (16 bytes each)
//   and `DIM` FMAs against `q` staged once in workgroup storage;
// * **one** `exp()`: `w_lane = exp(score - m_new)` for its own key, written to
//   workgroup storage. The `V` sweep then reads those weights as broadcasts
//   instead of every lane recomputing all 32 of them, which is the 64x
//   redundant `exp()` the scalar version paid;
// * the `V` sweep: `DPT` words per key (`DPT = ceil(DIM / 64)`), i.e. two
//   adjacent dimensions per lane per word — 32 lanes cover a whole 64-value
//   span, so the reads are one fully coalesced 128-byte run per word.
//
// # Small batches
//
// A `slots = 1` cross-attention is eight workgroups, which is a tenth of what
// the device can hold. When there are fewer than 32 of them and the key axis is
// long enough to split, one `(slot, head)` runs `WARPS` warps that each own a
// stripe of the keys, keep their own `(m, l, acc)`, and merge once at the end
// through workgroup storage — no second global pass. The workgroup stays at
// `WARPS * 32 <= 128` threads and under 4 KiB of storage, well inside the
// 16 KiB / 256-invocation WebGPU baseline.
//
// The arithmetic is the same online softmax `attn.wgsl` computes — same rescale,
// same `exp(score - m)`, same accumulation order over keys, same final `acc / l`
// — so the transcripts cannot change.
//
// `flags & 1` = causal (the limit is `pos_offset + 1`), `flags & 2` = `kv_valid`
// is per KV lane (`kv_valid_slots[slot_map[slot]]`). `finished[slot]` short-
// circuits a lane that already emitted EOS: the whole workgroup returns
// together, so no barrier is left half-executed.

struct DecAttnParams {
    slots: u32,
    heads: u32,
    kv_heads: u32,
    head_groups: u32,
    kv_len: u32,
    kv_alloc: u32,
    kv_valid: u32,
    pos_offset: u32,
    flags: u32,
    _p0: u32,
    scale: f32,
    _p1: f32,
    _p2: u32,
    _p3: u32,
};

@group(0) @binding(0) var<uniform> p: DecAttnParams;
@group(0) @binding(1) var<storage, read> q: array<f32>;
/// `[kv_lanes, kv_alloc, kv_heads, head_dim / 2]` packed FP16 words (`vec4` = 8 FP16s).
@group(0) @binding(2) var<storage, read> kvec: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> vvec: array<u32>;
@group(0) @binding(4) var<storage, read> slot_map: array<u32>;
@group(0) @binding(5) var<storage, read> kv_valid_slots: array<u32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;
/// `[slots]`: 1 once the lane emitted EOS.
@group(0) @binding(7) var<storage, read> finished: array<u32>;

const DIM: u32 = {{DIM}}u;
/// Packed words per key row of one head.
const WORDS: u32 = {{WORDS}}u;
/// `vec4<u32>` chunks per key row: `DIM / 8`.
const KVEC: u32 = {{KVEC}}u;
/// Accumulator pairs per lane: `ceil(WORDS / 32)`.
const DPT: u32 = {{DPT}}u;
const WARPS: u32 = {{WARPS}}u;
const WG: u32 = WARPS * 32u;
/// Keys one workgroup stripes per iteration.
const TILE: u32 = WARPS * 32u;

/// The query, staged once per workgroup.
var<workgroup> q_s: array<f32, DIM>;
/// The tile's softmax weights, one per key (`[[WARPS * 32]]`).
var<workgroup> w_s: array<f32, TILE>;
/// Reduction scratch for adapters without a usable subgroup reduction.
var<workgroup> red: array<f32, TILE>;
/// Sum-reduction scratch, kept apart from `red` so neither reduction waits.
var<workgroup> redw: array<f32, TILE>;
var<workgroup> part_m: array<f32, WARPS>;
var<workgroup> part_l: array<f32, WARPS>;
var<workgroup> acc_s: array<f32, {{ACC_SLOTS}}>;

{{REDUCE}}

@compute @workgroup_size({{WG}})
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_lid: u32,
    @builtin(subgroup_size) sg_size: u32,
) {
    let lane = lid.x & 31u;
    let warp = lid.x >> 5u;
    let total = p.slots * p.heads;
    let f = min(wid.x, total - 1u);
    let live = wid.x < total;
    let slot = f / p.heads;
    let head = f % p.heads;
    let q_base = slot * p.heads * DIM + head * DIM;
    // One word per head, so the head stride is `DIM / 2` and the key row stride
    // is `kv_heads * DIM / 2`.
    let kv_strides = p.kv_heads * WORDS;
    let kv_head = head / p.head_groups;
    let kv_base = slot_map[slot] * p.kv_alloc * kv_strides + kv_head * WORDS;
    if (finished[slot] != 0u) {
        return;
    }

    var valid = p.kv_valid;
    if ((p.flags & 2u) != 0u) {
        valid = kv_valid_slots[slot_map[slot]];
    }
    var limit = min(valid, p.kv_len);
    if ((p.flags & 1u) != 0u) {
        limit = min(limit, p.pos_offset + 1u);
    }

    for (var t = lid.x; t < DIM; t = t + WG) {
        q_s[t] = q[q_base + t];
    }
    workgroupBarrier();

    var m = -3.0e38;
    var l = 0.0;
{{ACC_INIT}}
    var t0: u32 = 0u;
    loop {
        if (t0 >= limit) { break; }
        let at = t0 + warp * 32u + lane;
        let in_tile = at < limit;

        // ---- one dot product per lane: `score(q, k_{t0 + warp * 32 + lane})`
        var score = -3.0e38;
        if (in_tile) {
            let kew = (kv_base + at * kv_strides) >> 2u;
            var partial = 0.0;
            for (var i = 0u; i < KVEC; i = i + 1u) {
                let packed = kvec[kew + i];
                let a = unpack2x16float(packed.x);
                let b = unpack2x16float(packed.y);
                let c = unpack2x16float(packed.z);
                let d = unpack2x16float(packed.w);
                let base = i * 8u;
                partial = fma(q_s[base], a.x, partial);
                partial = fma(q_s[base + 1u], a.y, partial);
                partial = fma(q_s[base + 2u], b.x, partial);
                partial = fma(q_s[base + 3u], b.y, partial);
                partial = fma(q_s[base + 4u], c.x, partial);
                partial = fma(q_s[base + 5u], c.y, partial);
                partial = fma(q_s[base + 6u], d.x, partial);
                partial = fma(q_s[base + 7u], d.y, partial);
            }
            score = partial * p.scale;
        }

        // ---- one max + one sum per tile, not per key ---------------------
        let block_max = dec_max(score, warp, lane, sg_lid, sg_size);
        let m_new = max(m, block_max);
        let alpha = exp(m - m_new);
        // A key past the limit carries `-3e38`, whose `exp` would be `1` against
        // an all-invisible tile, so its weight is masked explicitly.
        let w = select(0.0, exp(score - m_new), in_tile);
        l = l * alpha + dec_sum(w, warp, lane, sg_lid, sg_size);
        m = m_new;
        w_s[warp * 32u + lane] = w;
        workgroupBarrier();
{{ACC_RESCALE}}
        // ---- values: one coalesced word per 64 dimensions ----------------
        for (var kj = t0 + warp * 32u; kj < min(t0 + (warp + 1u) * 32u, limit); kj = kj + 1u) {
            let ww = w_s[kj - t0];
            let vw = kv_base + kj * kv_strides;
{{ACC_LOAD}}        }
        workgroupBarrier();
        t0 = t0 + TILE;
    }

    if (!live) {
        return;
    }
{{FINISH}}}
