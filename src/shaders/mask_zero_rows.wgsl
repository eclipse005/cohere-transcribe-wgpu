// Zeroes every row at or past `valid` in `[frames, width]` data.
//
// Two callers use it: the subsampler's `channel_mask` (invalid `(channel, freq)`
// frames must not reach the linear layer) and the word boundary head's
// `[T_mel, 2]` boundary logits.

struct MaskParams {
    frames: u32,
    valid: u32,
    width: u32,
    _p0: u32,
};

@group(0) @binding(0) var<uniform> p: MaskParams;
@group(0) @binding(1) var<storage, read_write> x: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    // Two-dimensional so a 900 s audio's tens of millions of elements
    // stay under the 65535-workgroup limit of one dispatch dimension.
    let index = gid.x + gid.y * 65535u * 256u;
    if (index >= p.frames * p.width) {
        return;
    }
    if (index / p.width >= p.valid) {
        x[index] = 0.0;
    }
}
