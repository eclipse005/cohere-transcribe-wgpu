// Plain elementwise copy, used for the subsampler's transpose/flatten.
//
// The reference does `transpose(1, 2).reshape(B, T', C * F')`; the activations
// are already time-major `[T', C, F]`, so the flatten is bit-identical to the
// input buffer and only a copy is needed when the caller wants a fresh one.

struct CopyParams {
    count: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<uniform> p: CopyParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if (index >= p.count) {
        return;
    }
    out[index] = x[index];
}
