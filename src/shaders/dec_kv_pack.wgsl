// Writes the decoder's packed FP16 KV cache: per-head RMSNorm (+ optional RoPE)
// on the keys, a straight pack on the values, one dispatch for both.
//
// The cache is `array<u32>` with two IEEE-754 binary16 values per word, produced
// by the **core** WGSL `pack2x16float` builtin — no `SHADER_F16`, no
// `enable f16;`, no extension directive, and identical results on Vulkan, DX12,
// Metal and an Intel iGPU. Everything computed here (the mean square, the
// norm weight, the rotation) is `f32`; only the stored form is narrowed, which
// is exactly what `decoder_attn_smem.wgsl` widens back.
//
// One workgroup per `(row, head of the K block)` and one per `(row, head of the
// V block)`, so a single dispatch covers both. `head_dim <= 256`, so one thread
// owns one dimension; the pack then needs the *partner* thread's value, which is
// why the rotated value goes through workgroup storage first — one extra
// barrier, no extra pass.
//
// Row -> cache coordinates are chosen by the two mode flags:
//
// * `lane_mode 0`: `lane = row / rows_per_lane` (prefill: `prompt_len` rows per
//   lane) or `lane = row` when `rows_per_lane == 1` (a decode step);
// * `lane_mode 1`: every row goes to `p.lane` (priming one chunk's cross KV);
// * `pos_mode 0`: `pos = pos_offset + row % rows_per_lane`; `1`: `pos =
//   pos_offset` for every row; `2`: `pos = row`.
//
// `flags & 1` = apply RoPE (keys only, never values and never cross-attention
// keys).

struct DecKvParams {
    rows: u32,
    heads: u32,
    head_dim: u32,
    kv_row_stride: u32,
    rows_per_lane: u32,
    lane_mode: u32,
    lane: u32,
    pos_mode: u32,
    pos_offset: u32,
    max_len: u32,
    flags: u32,
    eps: f32,
    _p0: u32,
};

@group(0) @binding(0) var<uniform> p: DecKvParams;
/// `[rows, kv_heads * head_dim]` `f32` keys (pre-norm).
@group(0) @binding(1) var<storage, read> k_in: array<f32>;
/// `[rows, kv_heads * head_dim]` `f32` values.
@group(0) @binding(2) var<storage, read> v_in: array<f32>;
/// `[head_dim]` key-norm weight.
@group(0) @binding(3) var<storage, read> weight: array<f32>;
/// `[max_pos, head_dim / 2]` RoPE tables.
@group(0) @binding(4) var<storage, read> cos_table: array<f32>;
@group(0) @binding(5) var<storage, read> sin_table: array<f32>;
/// `[lanes, max_len, kv_heads, head_dim / 2]`.
@group(0) @binding(6) var<storage, read_write> k_cache: array<u32>;
@group(0) @binding(7) var<storage, read_write> v_cache: array<u32>;

var<workgroup> scr: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let blocks = p.heads * 2u;
    let block = wid.x % blocks;
    let row = wid.x / blocks;
    if (row >= p.rows) {
        return;
    }
    let dim = p.head_dim;
    let half = dim >> 1u;
    let head = block % p.heads;
    let is_v = block >= p.heads;
    let base = row * p.kv_row_stride + head * dim;

    var lane = p.lane;
    if (p.lane_mode == 0u) {
        lane = row / p.rows_per_lane;
    }
    var position = p.pos_offset;
    if (p.pos_mode == 0u) {
        position = p.pos_offset + row % p.rows_per_lane;
    } else if (p.pos_mode == 2u) {
        position = row;
    }
    // One cache row is `p.heads` heads of `dim / 2` words each.
    let row_words = p.heads * (dim >> 1u);
    let slot = (lane * p.max_len + position) * row_words + head * (dim >> 1u);

    if (is_v) {
        // No norm, no rotation: pack the pair each thread already has.
        if (lid.x < (dim >> 1u)) {
            let d = lid.x * 2u;
            v_cache[slot + lid.x] = pack2x16float(vec2<f32>(v_in[base + d], v_in[base + d + 1u]));
        }
        return;
    }

    var sum = 0.0;
    if (lid.x < dim) {
        let v = k_in[base + lid.x];
        sum = v * v;
    }
    scr[lid.x] = sum;
    workgroupBarrier();
    var stride = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid.x < stride) {
            scr[lid.x] = scr[lid.x] + scr[lid.x + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let scale = 1.0 / sqrt(scr[0] / f32(dim) + p.eps);
    // The tree above leaves `scr` free; reuse it to hand the partner thread's
    // value to whichever thread owns the word.
    workgroupBarrier();

    if (lid.x < dim) {
        let d = lid.x;
        let is_second = d >= half;
        let self_weight = weight[d];
        var value = self_weight * (k_in[base + d] * scale);
        if ((p.flags & 1u) != 0u && dim >= 2u) {
            let partner_d = select(d + half, d - half, is_second);
            let other = weight[partner_d] * (k_in[base + partner_d] * scale);
            let angle_index = position * half + (d % half);
            let c = cos_table[angle_index];
            let s = sin_table[angle_index];
            value = select(value * c - other * s, value * c + other * s, is_second);
        }
        scr[d] = value;
    }
    workgroupBarrier();
    if (lid.x < (dim >> 1u)) {
        let d = lid.x * 2u;
        k_cache[slot + lid.x] = pack2x16float(vec2<f32>(scr[d], scr[d + 1u]));
    }
}
