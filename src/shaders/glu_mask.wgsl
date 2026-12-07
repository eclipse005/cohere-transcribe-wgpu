// `nn.functional.glu(x, dim=1)`: `out[t, h] = x[t, h] * sigmoid(x[t, h + H])`
// over the time-major `[frames, 2 * hidden]` pointwise projection, with every
// frame at or past `valid` zeroed (`channel_mask`).
//
// `frame_off` is the first frame of this chunk inside a packed multi-chunk
// encoder batch, so one dispatch serves each chunk's own rows only.

struct GluParams {
    frames: u32,
    hidden: u32,
    valid: u32,
    frame_off: u32,
};

@group(0) @binding(0) var<uniform> p: GluParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    // Two-dimensional so a 900 s audio's tens of millions of elements
    // stay under the 65535-workgroup limit of one dispatch dimension.
    let index = gid.x + gid.y * 65535u * 256u;
    if (index >= p.frames * p.hidden) {
        return;
    }
    let frame = index / p.hidden;
    let h = index % p.hidden;
    let row = p.frame_off + frame;
    if (frame >= p.valid) {
        out[row * p.hidden + h] = 0.0;
        return;
    }
    let first = x[row * 2u * p.hidden + h];
    let second = x[row * 2u * p.hidden + p.hidden + h];
    out[row * p.hidden + h] = first / (1.0 + exp(-second));
}
