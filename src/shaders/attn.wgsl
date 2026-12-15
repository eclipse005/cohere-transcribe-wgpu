// Tiled, online-softmax attention over a `[lanes, kv_len, kv_heads, head_dim]`
// key/value arena. One shader covers all three attention calls:
//
//   * encoder bidirectional self-attention (`causal = 0`, `kv_valid` masks the
//     chunk's padding frames);
//   * decoder causal self-attention, prefill (`q_len > 1`) and single-step
//     decode (`q_len == 1`) alike, reading the KV cache lane `slot_map[slot]`;
//   * decoder cross-attention, where `slot_map` lets `B` beam lanes share one
//     source chunk's cross KV cache instead of duplicating it.
//
// In a batched decode every query slot reads its own source lane, and a chunk's
// valid encoder frame count differs per lane (the last chunk of a long audio is
// shorter). `flags & 2` then makes `kv_valid` per lane: `kv_valid_slots[slot_map
// [slot]]` instead of the scalar `p.kv_valid`, so one dispatch handles arbitrary
// per-chunk lengths with no padding contamination.
//
// `q_off`/`kv_off` are the first row of this chunk inside a packed multi-chunk
// batch, so one buffer can hold every chunk and each chunk's attention still
// reads only its own rows. That is what lets this kernel stand in for the
// shared-memory encoder attention on adapters whose workgroup limits it cannot
// meet.
//
// The softmax is *streamed*: one warp per `(slot, query, head)` carries a
// `head_dim/32` accumulator per lane plus the running max/sum, so the `T x T`
// score matrix never materialises and VRAM stays `O(T * H)`.
//
// The accumulator depth is `head_dim / 32`, and the per-depth load/dot/accumulate
// blocks plus the warp reduction are filled in by `gpu_kernels` from the
// adapter's subgroup mode (a 32-lane XOR butterfly, `subgroupAdd` plus a
// shared-memory fold across narrow subgroups, or a plain shared tree). No shader
// here ever emits `enable subgroups;`: `wgpu 30`'s Naga rejects that directive,
// and the builtins are available from `Features::SUBGROUP` alone.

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
    /// First query row of this chunk inside a packed batch (the output is
    /// written at the same rows, so one offset serves both).
    q_off: u32,
    scale: f32,
    /// First key/value row of this chunk inside a packed batch.
    kv_off: u32,
    _p2: u32,
};

/// `flags & 1` = causal, `flags & 2` = `kv_valid` is per KV lane.

@group(0) @binding(0) var<uniform> p: AttnParams;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> keys: array<f32>;
@group(0) @binding(3) var<storage, read> vals: array<f32>;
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
