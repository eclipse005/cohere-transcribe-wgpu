// Gathers token embeddings for `[rows]` token ids into `f32` activations.
//
// The checkpoint's embeddings are packed BF16 `[vocab, dim/2]` `u32` words
// (low half is the even element, high half the odd one), widened losslessly
// here; `packed = 0` reads an `f32` table instead.

struct EmbedParams {
    rows: u32,
    dim: u32,
    vocab: u32,
    packed: u32,
};

@group(0) @binding(0) var<uniform> p: EmbedParams;
@group(0) @binding(1) var<storage, read> ids: array<u32>;
@group(0) @binding(2) var<storage, read> table_words: array<u32>;
@group(0) @binding(3) var<storage, read> table_f32: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

fn lo(word: u32) -> f32 { return bitcast<f32>(word << 16u); }
fn hi(word: u32) -> f32 { return bitcast<f32>(word & 0xFFFF0000u); }

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    // Two-dimensional so a 900 s audio's tens of millions of elements
    // stay under the 65535-workgroup limit of one dispatch dimension.
    let index = gid.x + gid.y * 65535u * 256u;
    if (index >= p.rows * p.dim) {
        return;
    }
    let row = index / p.dim;
    let column = index % p.dim;
    let token = min(ids[row], p.vocab - 1u);
    if (p.packed != 0u) {
        let word = table_words[token * (p.dim >> 1u) + (column >> 1u)];
        out[index] = select(lo(word), hi(word), (column & 1u) == 1u);
    } else {
        out[index] = table_f32[token * p.dim + column];
    }
}
