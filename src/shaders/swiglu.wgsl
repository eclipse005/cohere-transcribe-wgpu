// `out = silu(gate) * up`, over rows of `width` values.
//
// Layout 0 reads `gate` and `up` from separate buffers; layout 1 reads one
// concatenated `[rows, 2 * width]` buffer out of `gate` and ignores `up`.

struct SwigluParams {
    rows: u32,
    width: u32,
    mode: u32,
    _p0: u32,
};

@group(0) @binding(0) var<uniform> p: SwigluParams;
@group(0) @binding(1) var<storage, read> gate: array<f32>;
@group(0) @binding(2) var<storage, read> up: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    // Two-dimensional so a 900 s audio's tens of millions of elements
    // stay under the 65535-workgroup limit of one dispatch dimension.
    let index = gid.x + gid.y * 65535u * 256u;
    if (index >= p.rows * p.width) {
        return;
    }
    var g = gate[index];
    var u = up[index];
    if (p.mode == 1u) {
        let row = index / p.width;
        let column = index % p.width;
        g = gate[row * 2u * p.width + column];
        u = gate[row * 2u * p.width + p.width + column];
    }
    out[index] = (g / (1.0 + exp(-g))) * u;
}
