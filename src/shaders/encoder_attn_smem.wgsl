// Shared-memory tiled, reduction-free bidirectional encoder self-attention.
//
// The streaming kernel in `attn.wgsl` puts one warp on `(query, head)` and
// reduces the per-key dot product across the warp: without hardware subgroup
// reductions that costs a workgroup barrier *per key*, and at 188..750 keys the
// arithmetic — are the whole cost.
//
// This kernel removes them. A warp owns one query and its **lanes are keys**, so
// `score(q, k_lane)` is a plain per-lane loop over `head_dim` with the query
// broadcast out of shared memory and no cross-lane reduction at all. The online
// softmax runs per key-tile, redundantly in every lane (the tile's scores are
// broadcasts, so every lane reaches the same max, sum and weights without a
// second reduction), and the value accumulation reads the tile it just wrote.
//
// One key tile is staged once per workgroup and reused by all `QPW` warps, and
// the same shared buffer holds the keys and then the values of that tile, which
// keeps the footprint at ~27 KiB for `head_dim = 160`.
//
// The arithmetic is the online softmax `attn.wgsl` computes — same rescale, same
// `exp(score - m)`, same accumulation order over keys and the same final
// `acc / l` — so the transcripts this feeds cannot change.

struct EncAttnParams {
    q_len: u32,
    heads: u32,
    head_dim: u32,
    kv_len: u32,
    q_off: u32,
    /// First key/value row of this chunk inside a packed multi-chunk batch.
    kv_off: u32,
    scale: f32,
    _p1: f32,
    _p2: u32,
    _p3: u32,
};

@group(0) @binding(0) var<uniform> p: EncAttnParams;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> keys: array<f32>;
@group(0) @binding(3) var<storage, read> vals: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

/// Keys per tile (= lanes per warp).
const TK: u32 = 32u;
/// Queries per workgroup (one warp each) and therefore warps per workgroup.
const QPW: u32 = 16u;
const DIM: u32 = {{DIM}}u;
const DPT: u32 = {{DPT}}u;
/// Padded shared row stride: `DIM + 1` puts each lane on its own bank.
const STRIDE: u32 = DIM + 1u;

var<workgroup> tile: array<f32, TK * STRIDE>;
var<workgroup> qsm: array<f32, QPW * STRIDE>;
var<workgroup> scr: array<f32, QPW * TK>;

@compute @workgroup_size(512)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lane = lid.x & 31u;
    let warp = lid.x >> 5u;
    let blocks = (p.q_len + QPW - 1u) / QPW;
    let head = wid.x / blocks;
    let q0 = (wid.x % blocks) * QPW;
    let q_index = q0 + warp;
    let live = q_index < p.q_len;
    let stride = p.heads * DIM;
    let head_base = head * DIM;
    let kv_base = p.kv_off * stride + head_base;
    // This warp's own query row, at the same base the encoder wrote it to.
    let qrow = min(q_index, p.q_len - 1u);
    let qb = (p.q_off + qrow) * stride + head_base;

    // The workgroup's own query rows.
    for (var i = lid.x; i < QPW * DIM; i = i + 512u) {
        let r = i / DIM;
        let d = i % DIM;
        let row = min(q0 + r, p.q_len - 1u);
        qsm[r * STRIDE + d] = q[(p.q_off + row) * stride + head_base + d];
    }
    var m = -3.0e38;
    var l = 0.0;
{{ACC_INIT}}
    workgroupBarrier();

    var t0: u32 = 0u;
    loop {
        if (t0 >= p.kv_len) { break; }
        // ---- stage this tile's keys --------------------------------------
        for (var i = lid.x; i < TK * DIM; i = i + 512u) {
            let t = i / DIM;
            let d = i % DIM;
            let src = t0 + t;
            var kv = 0.0;
            if (src < p.kv_len) {
                kv = keys[kv_base + src * stride + d];
            }
            tile[t * STRIDE + d] = kv;
        }
        workgroupBarrier();

        // ---- one dot product per lane: `score(q_warp, k_lane)` ------------
        var score = -3.0e38;
        if (t0 + lane < p.kv_len) {
            // Four accumulators: a single `fma` chain is 4 cycles deep per step
            // and a warp only has this one query to work on, so breaking the
            // dependency is what keeps the shared-memory reads covered.
            var p0 = 0.0;
            var p1 = 0.0;
            var p2 = 0.0;
            var p3 = 0.0;
            var d = 0u;
            loop {
                if (d + 4u > DIM) { break; }
                p0 = fma(qsm[warp * STRIDE + d], tile[lane * STRIDE + d], p0);
                p1 = fma(qsm[warp * STRIDE + d + 1u], tile[lane * STRIDE + d + 1u], p1);
                p2 = fma(qsm[warp * STRIDE + d + 2u], tile[lane * STRIDE + d + 2u], p2);
                p3 = fma(qsm[warp * STRIDE + d + 3u], tile[lane * STRIDE + d + 3u], p3);
                d = d + 4u;
            }
            loop {
                if (d >= DIM) { break; }
                p0 = fma(qsm[warp * STRIDE + d], tile[lane * STRIDE + d], p0);
                d = d + 1u;
            }
            score = ((p0 + p1) + (p2 + p3)) * p.scale;
        }
        scr[warp * TK + lane] = score;
        // Every warp must finish reading the key tile before it is reused for
        // the values of the same tile.
        workgroupBarrier();
        // ---- stage this tile's values into the same shared buffer ---------
        for (var i = lid.x; i < TK * DIM; i = i + 512u) {
            let t = i / DIM;
            let d = i % DIM;
            let src = t0 + t;
            var vv = 0.0;
            if (src < p.kv_len) {
                vv = vals[kv_base + src * stride + d];
            }
            tile[t * STRIDE + d] = vv;
        }
        workgroupBarrier();

        // ---- online softmax for this warp's query, in every lane ----------
        var block_max = -3.0e38;
        for (var j = 0u; j < TK; j = j + 1u) {
            block_max = max(block_max, scr[warp * TK + j]);
        }
        let m_new = max(m, block_max);
        let alpha = exp(m - m_new);
        // Each lane turns its **own** key's score into its softmax weight once,
        // instead of every lane evaluating all `TK` exponentials: the tile is
        // shared, so the weights are identical either way, and this halves the
        // transcendental work of the kernel.
        // A virtual warp may span several hardware subgroups. Finish
        // reading every score for block_max before any lane reuses scr.
        workgroupBarrier();
        scr[warp * TK + lane] = exp(score - m_new);
        workgroupBarrier();
        var sum = l * alpha;
        for (var j = 0u; j < TK; j = j + 1u) {
            sum = sum + scr[warp * TK + j];
        }
        m = m_new;
        l = sum;
{{ACC_RESCALE}}
        for (var kj = 0u; kj < TK; kj = kj + 1u) {
            let w = scr[warp * TK + kj];
            let base = kj * STRIDE + lane;
{{ACC}}
        }
        workgroupBarrier();
        t0 = t0 + TK;
    }

    if (!live) {
        return;
    }
    let inv = select(0.0, 1.0 / l, l > 0.0);
{{STORE}}
}
