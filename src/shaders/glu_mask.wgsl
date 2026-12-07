// `nn.functional.glu(x, dim=1)`: `out[t, h] = x[t, h] * sigmoid(x[t, h + H])`
// over the time-major `[frames, 2 * hidden]` pointwise projection, with every
// frame at or past `valid` zeroed (`channel_mask`).

struct GluParams {
    frames: u32,
    hidden: u32,
    valid: u32,
    _p0: u32,
};

@group(0) @binding(0) var<uniform> p: GluParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if (index >= p.frames * p.hidden) {
        return;
    }
    let frame = index / p.hidden;
    let h = index % p.hidden;
    if (frame >= p.valid) {
        out[index] = 0.0;
        return;
    }
    let first = x[frame * 2u * p.hidden + h];
    let second = x[frame * 2u * p.hidden + p.hidden + h];
    out[index] = first / (1.0 + exp(-second));
}
