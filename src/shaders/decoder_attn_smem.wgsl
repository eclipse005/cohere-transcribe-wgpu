// Reduction-free single-query attention for batched incremental decode.
//
// `attn.wgsl` puts a warp on `(slot, query, head)` and reduces the per-key dot
// product across the warp. Without hardware subgroup reductions, that reduction is a
// shared-memory pass plus a barrier for *every key*, so at `kv_len = 375` a
// single decoded token pays 375 barriers and 375 warp-wide sums.
//
// Here a warp owns one `(slot, head)` and its **lanes are keys**: lane `l`
// computes `score(q, k_{t0+l})` on its own, so the online softmax needs no
// cross-lane reduction at all — only the tile's 32 scores, which the lanes
// exchange through a 128-byte shared array. The query is read once per lane
// (broadcast from global) and the value accumulation sweeps the tile with fully
// coalesced reads (`vals[kj][lane + 32i]`).
//
// Nothing else is staged, so the shared-memory footprint is 128 bytes and the
// warp's occupancy is bounded by its registers rather than by a key tile: a
// 17 KB tile per warp measurably *lost* throughput even though it removed the
// barriers.
//
// The arithmetic is the same online softmax `attn.wgsl` computes — same rescale,
// same `exp(score - m)`, same accumulation order over keys, same final `acc / l`
// — so the transcripts cannot change.
//
// `flags & 1` = causal (the limit is `pos_offset + 1`), `flags & 2` = `kv_valid`
// is per KV lane (`kv_valid_slots[slot_map[slot]]`), which is how one dispatch
// covers chunks of different encoder lengths.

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
@group(0) @binding(2) var<storage, read> keys: array<f32>;
@group(0) @binding(3) var<storage, read> vals: array<f32>;
@group(0) @binding(4) var<storage, read> slot_map: array<u32>;
@group(0) @binding(5) var<storage, read> kv_valid_slots: array<u32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;

const DIM: u32 = {{DIM}}u;
const DPT: u32 = {{DPT}}u;

/// The tile's scores, one per lane. 128 bytes, so the warp's occupancy is not
/// shared-memory bound.
var<workgroup> scr: array<f32, 32>;

@compute @workgroup_size(32)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lane = lid.x;
    let total = p.slots * p.heads;
    let f = min(wid.x, total - 1u);
    let live = wid.x < total;
    let slot = f / p.heads;
    let head = f % p.heads;
    let q_base = slot * p.heads * DIM + head * DIM;
    let kv_strides = p.kv_heads * DIM;
    let kv_base = slot_map[slot] * p.kv_alloc * kv_strides + (head / p.head_groups) * DIM;

    var valid = p.kv_valid;
    if ((p.flags & 2u) != 0u) {
        valid = kv_valid_slots[slot_map[slot]];
    }
    var limit = min(valid, p.kv_len);
    if ((p.flags & 1u) != 0u) {
        limit = min(limit, p.pos_offset + 1u);
    }

    var m = -3.0e38;
    var l = 0.0;
{{ACC_INIT}}
    var t0: u32 = 0u;
    loop {
        if (t0 >= limit) { break; }
        let t1 = min(t0 + 32u, limit);

        // ---- one dot product per lane: `score(q, k_{t0 + lane})` ---------
        var score = -3.0e38;
        if (t0 + lane < t1) {
            let k_base = kv_base + (t0 + lane) * kv_strides;
            // This lane owns the whole dot product of **its own key**: all
            // `DIM` depth steps, with the query broadcast out of L1 and the key
            // row walked contiguously.
            var partial = 0.0;
            for (var d = 0u; d < DIM; d = d + 1u) {
                partial = fma(q[q_base + d], keys[k_base + d], partial);
            }
            score = partial * p.scale;
        }
        scr[lane] = score;
        workgroupBarrier();

        // ---- online softmax for the warp's query, in every lane ----------
        // The tile's scores are broadcasts, so every lane reaches the same max,
        // sum and weights without a second reduction.
        var block_max = -3.0e38;
        for (var j = 0u; j < 32u; j = j + 1u) {
            if (t0 + j < t1) {
                block_max = max(block_max, scr[j]);
            }
        }
        let m_new = max(m, block_max);
        let alpha = exp(m - m_new);
        var sum = l * alpha;
        for (var j = 0u; j < 32u; j = j + 1u) {
            if (t0 + j < t1) {
                sum = sum + exp(scr[j] - m_new);
            }
        }
        m = m_new;
        l = sum;
{{ACC_RESCALE}}
        // ---- values: one coalesced sweep of the tile per accumulator -----
        for (var kj = t0; kj < t1; kj = kj + 1u) {
            let w = exp(scr[kj - t0] - m);
            let v_base = kv_base + kj * kv_strides;
            acc0 = fma(w, vals[v_base + lane], acc0);
{{ACC}}
        }
        workgroupBarrier();
        t0 = t1;
    }

    if (!live) {
        return;
    }
    let inv = select(0.0, 1.0 / l, l > 0.0);
    out[q_base + lane] = acc0 * inv;
{{STORE}}
}
