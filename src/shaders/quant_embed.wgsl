// Tied W8 token embeddings and output projection share one codes/scales pair.
struct EmbedParams {
    rows: u32, dim: u32, vocab: u32, packed: u32,
}
@group(0) @binding(0) var<uniform> p: EmbedParams;
@group(0) @binding(1) var<storage, read> ids: array<u32>;
@group(0) @binding(2) var<storage, read> w: array<u32>;
@group(0) @binding(3) var<storage, read> scales: array<f32>;
@group(0) @binding(4) var<storage, read_write> dest: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + gid.y * 65535u * 256u;
    if (i >= p.rows * p.dim) { return; }
    let token = min(ids[i / p.dim], p.vocab - 1u);
    let col = i % p.dim;
    let lane = token & 15u;
    let tg = (token >> 4u) * ((p.dim + 63u) / 64u) + (col >> 6u);
    let q = (col >> 2u) & 15u;
    let raw = w[(tg * 16u + q) * 16u + lane];
    let signed = extractBits(bitcast<i32>(raw), (col & 3u) * 8u, 8u);
    dest[i] = f32(signed) * scales[tg * 16u + lane];
}
