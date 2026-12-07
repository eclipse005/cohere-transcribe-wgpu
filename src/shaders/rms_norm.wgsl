// `CohereAsrV2RMSNorm`: `out = weight * x / sqrt(mean(x^2) + eps)`, in `f32`.
//
// One workgroup per row, 256 threads; the row is walked in strides of 256 and
// the sum of squares is reduced through shared memory. `eps` is a parameter
// because the encoder uses `2.44140625e-10` and the boundary head uses `1e-5`.

struct RmsParams {
    rows: u32,
    dim: u32,
    flags: u32,
    _p0: u32,
    eps: f32,
    _p1: f32,
    _p2: f32,
    _p3: f32,
};

@group(0) @binding(0) var<uniform> p: RmsParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> red: array<f32, 256>;

/// Workgroup-wide sum. Every thread must call this (it contains barriers).
fn block_sum(value: f32, lid: u32) -> f32 {
    red[lid] = value;
    workgroupBarrier();
    var stride = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid < stride) {
            red[lid] = red[lid] + red[lid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    return red[0];
}

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wid.x;
    if (row >= p.rows) {
        return;
    }
    let dim = p.dim;
    let base = row * dim;
    var sum = 0.0;
    for (var i = lid.x; i < dim; i = i + 256u) {
        let v = x[base + i];
        sum = sum + v * v;
    }
    let total = block_sum(sum, lid.x);
    let scale = 1.0 / sqrt(total / f32(dim) + p.eps);
    for (var i = lid.x; i < dim; i = i + 256u) {
        out[base + i] = weight[i] * (x[base + i] * scale);
    }
}
