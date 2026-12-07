// `dst = dst + scale * src`, elementwise.
//
// The fusion partner of `gemm_bf16` (`beta = 1`) and the Conformer's residual
// joins, where the Macaron halves add a scaled branch output.

struct AddParams {
    count: u32,
    _p0: u32,
    scale: f32,
    _p1: f32,
};

@group(0) @binding(0) var<uniform> p: AddParams;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    // Two-dimensional so a 900 s audio's tens of millions of elements
    // stay under the 65535-workgroup limit of one dispatch dimension.
    let index = gid.x + gid.y * 65535u * 256u;
    if (index >= p.count) {
        return;
    }
    dst[index] = dst[index] + p.scale * src[index];
}
