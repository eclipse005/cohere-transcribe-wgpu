// Strided row copy: `out[dst_offset + r * dst_stride + c] =
// x[src_offset + r * src_stride + c]` for `c < width` and `r < rows`.
//
// The decoder's single-token path uses it to scatter one row per decode lane
// into its own KV cache slot (`src_stride = width`,
// `dst_stride = max_len * width`), which replaces a `copy_at` dispatch per lane.

struct RowCopyParams {
    rows: u32,
    width: u32,
    src_stride: u32,
    dst_stride: u32,
    src_offset: u32,
    dst_offset: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<uniform> p: RowCopyParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    let total = p.rows * p.width;
    if (index >= total) {
        return;
    }
    let row = index / p.width;
    let col = index % p.width;
    out[p.dst_offset + row * p.dst_stride + col] = x[p.src_offset + row * p.src_stride + col];
}
