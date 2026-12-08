// Per-head RMSNorm + NeoX half-rotation RoPE applied **in place** inside the
// encoder's packed `qkv` buffer `[rows, 3 * hidden]` (`q` at column `0`, `k` at
// `hidden`, `v` at `2 * hidden`), batched across every chunk of a packed encoder
// batch through `wid.z`.
//
// One workgroup per `(row, head)` of one chunk; `head_dim <= 256` so one thread
// owns one dimension. `cos`/`sin` are the precomputed `[max_pos, head_dim/2]`
// tables of `CohereAsrV2EncoderRotaryEmbedding` (no attention scaling, angle
// duplicated across the halves exactly like the reference's `cat(freqs, freqs)`).
//
// **In place is race free**: every thread reads its own dimension and its RoPE
// partner into registers, `workgroupBarrier()` publishes that every read of the
// workgroup happened, and only then does any thread store. Each workgroup owns
// exactly one `(row, head)` of one block, so no two workgroups touch the same
// element.

struct QkvNormParams {
    /// Row stride of the packed `qkv` buffer: `3 * hidden`.
    hidden: u32,
    /// Heads of the block this dispatch normalises (`q` or `k`).
    heads: u32,
    head_dim: u32,
    /// First column of the block: `0` for `q`, `hidden` for `k`.
    col_base: u32,
    eps: f32,
    _p0: f32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<uniform> p: QkvNormParams;
@group(0) @binding(1) var<storage, read_write> qkv: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read> cos_table: array<f32>;
@group(0) @binding(4) var<storage, read> sin_table: array<f32>;
/// `[chunks, 2]`: `(base row, frames)` of each chunk of the packed batch.
@group(0) @binding(5) var<storage, read> spans: array<u32>;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let frames = spans[wid.z * 2u + 1u];
    let head = wid.x % p.heads;
    let row = wid.x / p.heads;
    if (row >= frames) {
        return;
    }
    let dim = p.head_dim;
    let half = dim >> 1u;
    let base = (spans[wid.z * 2u] + row) * p.hidden + p.col_base + head * dim;

    var sum = 0.0;
    if (lid.x < dim) {
        let v = qkv[base + lid.x];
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

    var value = 0.0;
    if (lid.x < dim) {
        let d = lid.x;
        let is_second = d >= half;
        let own = weight[d] * (qkv[base + d] * scale);
        value = own;
        if (dim >= 2u) {
            let partner_d = select(d + half, d - half, is_second);
            let partner = weight[partner_d] * (qkv[base + partner_d] * scale);
            let angle_index = row * half + (d % half);
            let c = cos_table[angle_index];
            let s = sin_table[angle_index];
            value = select(own * c - partner * s, own * c + partner * s, is_second);
        }
    }
    // Every read of this workgroup's pair happened before this barrier (which
    // sits in uniform control flow), so the stores below are the only writes and
    // the in-place rotation can never observe a half-written pair.
    workgroupBarrier();
    if (lid.x < dim) {
        qkv[base + lid.x] = value;
    }
}
