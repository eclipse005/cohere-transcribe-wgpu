// Per-head RMSNorm + NeoX half-rotation RoPE, optionally scattering straight
// into a KV cache lane.
//
// One workgroup per `(row, head)`; `head_dim <= 256` so one thread owns one
// dimension. `cos`/`sin` are the precomputed `[max_pos, head_dim/2]` tables of
// `CohereAsrV2EncoderRotaryEmbedding` (no attention scaling, angle duplicated
// across the halves exactly like the reference's `cat(freqs, freqs)`).
//
// Mode 0 writes `out`; mode 1 writes `cache[(lane*max_len + position) *
// kv_heads * head_dim + head * head_dim + d]`, which is the layout
// `attn.wgsl` reads; mode 2 does the same with `lane + row` as the lane, which
// is how one batched decode step scatters one row per lane in a single
// dispatch.
//
// `pos_mode = 0` gives the `row`-th query position `pos_offset + row` (prefill);
// `pos_mode = 1` gives every row `pos_offset`, which is a batched decode step
// where all lanes advance together.

struct QkParams {
    rows: u32,
    heads: u32,
    head_dim: u32,
    pos_offset: u32,
    mode: u32,
    do_rope: u32,
    lane: u32,
    cache_pos: u32,
    max_len: u32,
    kv_heads: u32,
    eps: f32,
    pos_mode: u32,
};

@group(0) @binding(0) var<uniform> p: QkParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read> cos_table: array<f32>;
@group(0) @binding(4) var<storage, read> sin_table: array<f32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;
@group(0) @binding(6) var<storage, read_write> cache: array<f32>;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let head = wid.x % p.heads;
    let row = wid.x / p.heads;
    if (row >= p.rows) {
        return;
    }
    let dim = p.head_dim;
    let half = dim >> 1u;
    let base = (row * p.heads + head) * dim;

    var sum = 0.0;
    if (lid.x < dim) {
        let v = x[base + lid.x];
        sum = v * v;
    }
    red[lid.x] = sum;
    workgroupBarrier();
    var stride = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid.x < stride) {
            red[lid.x] = red[lid.x] + red[lid.x + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let scale = 1.0 / sqrt(red[0] / f32(dim) + p.eps);

    if (lid.x < dim) {
        let d = lid.x;
        let is_second = d >= half;
        let rotate = p.do_rope != 0u && dim >= 2u;
        let self_weight = weight[d];
        var value = self_weight * (x[base + d] * scale);
        if (rotate) {
            let partner_d = select(d + half, d - half, is_second);
            let other = weight[partner_d] * (x[base + partner_d] * scale);
            let position = select(p.pos_offset + row, p.pos_offset, p.pos_mode != 0u);
            let angle_index = position * half + (d % half);
            let c = cos_table[angle_index];
            let s = sin_table[angle_index];
            value = select(value * c - other * s, value * c + other * s, is_second);
        }
        if (p.mode == 0u) {
            out[base + d] = value;
        } else {
            let position = select(p.pos_offset + row, p.pos_offset, p.pos_mode != 0u);
            let lane = select(p.lane, p.lane + row, p.mode == 2u);
            let slot = lane * p.max_len + position;
            cache[(slot * p.kv_heads + head) * dim + d] = value;
        }
    }
}
