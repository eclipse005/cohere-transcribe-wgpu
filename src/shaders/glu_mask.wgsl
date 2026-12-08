// `nn.functional.glu(x, dim=1)`: `out[t, h] = x[t, h] * sigmoid(x[t, h + H])`
// over the time-major `[frames, 2 * hidden]` pointwise projection, with every
// frame at or past `valid` zeroed (`channel_mask`).
//
// One dispatch covers every chunk of a packed encoder batch: `wid.z` selects the
// chunk and `spans` (`[chunks, 2]` = `(base row, frames)`) gives that chunk's own
// rows, so no chunk can see another's. `spans_used == 0` (a single-chunk pass)
// takes `frames`/`frame_off` from the parameter block instead.

struct GluParams {
    frames: u32,
    hidden: u32,
    valid: u32,
    frame_off: u32,
    spans_used: u32,
};

@group(0) @binding(0) var<uniform> p: GluParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> spans: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    // Two-dimensional so a 900 s audio's tens of millions of elements
    // stay under the 65535-workgroup limit of one dispatch dimension.
    let index = gid.x + gid.y * 65535u * 256u;
    let packed = p.spans_used != 0u;
    let frame_off = select(p.frame_off, spans[wid.z * 2u], packed);
    let frames = select(p.frames, spans[wid.z * 2u + 1u], packed);
    let valid = select(p.valid, frames, packed);
    if (index >= frames * p.hidden) {
        return;
    }
    let frame = index / p.hidden;
    let h = index % p.hidden;
    let row = frame_off + frame;
    if (frame >= valid) {
        out[row * p.hidden + h] = 0.0;
        return;
    }
    let first = x[row * 2u * p.hidden + h];
    let second = x[row * 2u * p.hidden + p.hidden + h];
    out[row * p.hidden + h] = first / (1.0 + exp(-second));
}
