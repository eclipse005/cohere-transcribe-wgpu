// Tiled, online-softmax attention over a **packed IEEE-754 FP16** key/value arena.
//
// This is the multi-query companion of `attn.wgsl`: one warp per
// `(slot, query, head)`, streamed softmax, `kv_valid` masking and `slot_map`
// sharing, byte-for-byte the same arithmetic. The only difference is the store
// format — `keys`/`vals` are `array<u32>`, two FP16 values per word, written with
// the **core** WGSL `pack2x16float` pair by `dec_kv_pack.wgsl`, and read back
// with `unpack2x16float`. Nothing here needs `SHADER_F16` or any extension.
//
// It is the decoder's prefill path (`q_len == prompt_len`), where a chunk's
// whole prompt is projected and attended at once. Single-query incremental
// decode does not come through here; it takes the tile-parallel
// `decoder_attn_smem.wgsl`, which keeps the same online softmax and only
// restructures who owns which key.
//
// Reading a packed element by **dimension index** rather than by word is what
// keeps this kernel a drop-in for the `f32` template: lane `l` still owns the
// dimensions `l + 32 i` of its head, so the accumulator depth, the dot-product
// order and therefore the rounding are identical.

struct AttnParams {
    slots: u32,
    q_len: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    kv_len: u32,
    kv_alloc: u32,
    kv_valid: u32,
    pos_offset: u32,
    head_groups: u32,
    flags: u32,
    /// First query row of this chunk inside a packed batch.
    q_off: u32,
    scale: f32,
    /// First key/value row of this chunk inside a packed batch.
    kv_off: u32,
    _p2: u32,
};

/// `flags & 1` = causal, `flags & 2` = `kv_valid` is per KV lane.

@group(0) @binding(0) var<uniform> p: AttnParams;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> keys: array<u32>;
@group(0) @binding(3) var<storage, read> vals: array<u32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
@group(0) @binding(5) var<storage, read> slot_map: array<u32>;
// Per KV lane padding mask, read only when `flags & 2` is set.
@group(0) @binding(6) var<storage, read> kv_valid_slots: array<u32>;

const WARPS: u32 = {{WARPS}}u;
const DPT: u32 = {{DPT}}u;

// Two banks, one per key parity. The shared-memory reductions publish
// partials with one barrier. A faster subgroup must not overwrite them
// until its neighbours have read them: the *next* key's barrier provides
// that ordering before this bank is reused. The shuffle path ignores red.
var<workgroup> red: array<f32, 2u * WARPS * 32u>;

{{REDUCE}}

/// Element `d` of the key row that starts at element `base`.
///
/// `base` is a multiple of `head_dim`, which is even, so `(base + d) >> 1` is
/// the word that holds it and `(base + d) & 1` its half.
fn k_at(base: u32, d: u32) -> f32 {
    let e = base + d;
    let pair = unpack2x16float(keys[e >> 1u]);
    return select(pair.y, pair.x, (e & 1u) == 0u);
}

fn v_at(base: u32, d: u32) -> f32 {
    let e = base + d;
    let pair = unpack2x16float(vals[e >> 1u]);
    return select(pair.y, pair.x, (e & 1u) == 0u);
}

@compute @workgroup_size({{WG}})
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_lid: u32,
    @builtin(subgroup_size) sg_size: u32,
) {
    let lane = lid.x & 31u;
    let warp = lid.x >> 5u;
    let flat = wid.x * WARPS + warp;
    let total = p.slots * p.q_len * p.heads;
    // Clamp instead of returning: every warp must execute the same number of
    // workgroup barriers, because the fallback reduction is workgroup-wide.
    let live = flat < total;
    let f = min(flat, total - 1u);
    let head = f % p.heads;
    let row = f / p.heads;
    let slot = row / p.q_len;
    let q_index = row % p.q_len;

    let dim = p.head_dim;
    let kv_head = head / p.head_groups;
    let kv_stride = p.kv_heads * dim;
    let q_base =
        (p.q_off + slot * p.q_len + q_index) * p.heads * dim + head * dim;
    let kv_lane = (p.kv_off + slot_map[slot] * p.kv_alloc) * kv_stride + kv_head * dim;

    let causal = (p.flags & 1u) != 0u;
    var kv_valid = p.kv_valid;
    if ((p.flags & 2u) != 0u) {
        kv_valid = min(kv_valid_slots[slot_map[slot]], p.kv_len);
    }
    let limit = select(
        min(p.kv_len, kv_valid),
        min(min(p.kv_len, kv_valid), p.pos_offset + q_index + 1u),
        causal,
    );

{{LOAD_Q}}
    var m = -3.0e38;
    var l = 0.0;
{{ACC_INIT}}

    for (var kk = 0u; kk < p.kv_len; kk = kk + 1u) {
        var partial = 0.0;
        let visible = kk < limit;
        if (visible) {
            let k_base = kv_lane + kk * kv_stride;
{{DOT}}
        }
        let reduction_row = (kk & 1u) * WARPS + warp;
        let score = {{REDUCE_CALL}}(partial, reduction_row, lane, sg_lid, sg_size);
        if (visible) {
            let s = score * p.scale;
            let m_new = max(m, s);
            let alpha = exp(m - m_new);
            let weight = exp(s - m_new);
            l = l * alpha + weight;
            m = m_new;
            let v_base = kv_lane + kk * kv_stride;
{{ACC}}
        }
    }

    if (!live) {
        return;
    }
    let inv = select(0.0, 1.0 / l, l > 0.0);
{{STORE}}
}
