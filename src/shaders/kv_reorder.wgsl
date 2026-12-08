// Reorders self-attention KV cache lanes on the GPU, so beam search never
// round-trips the cache through host memory: `dst[lane] = src[map[lane]]`,
// where a lane is `max_len * kv_heads * head_dim / 2` **packed FP16 words**.
//
// A reorder is a pure permutation, so it works on the `u32` words the cache is
// stored in (`pack2x16float` pairs, see `dec_kv_pack.wgsl`) rather than
// unpacking and repacking: half the traffic and no rounding at all.

struct ReorderParams {
    lanes: u32,
    max_len: u32,
    kv_heads: u32,
    /// Packed words per head: `head_dim / 2`.
    head_words: u32,
};

@group(0) @binding(0) var<uniform> p: ReorderParams;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read> map: array<u32>;
@group(0) @binding(3) var<storage, read_write> dst: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane_stride = p.max_len * p.kv_heads * p.head_words;
    let index = gid.x;
    if (index >= p.lanes * lane_stride) {
        return;
    }
    let lane = index / lane_stride;
    let inner = index % lane_stride;
    dst[index] = src[map[lane] * lane_stride + inner];
}
