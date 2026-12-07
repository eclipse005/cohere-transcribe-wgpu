// Linear-algebraic form of the word boundary head's dilated convolutions.
//
// `Conv1d(k, dilation d, padding d*(k/2))` over time-major `[frames, in_ch]`
// data becomes one `[frames, k * in_ch]` matrix whose column `tap * in_ch + c`
// holds `x[frame + d * (tap - k/2), c]` (zero outside the chunk). Multiplying it
// by a host-side `[out_ch, k * in_ch]` repack of the checkpoint's
// `[out_ch, in_ch, k]` weight is then one tiled `gemm_f32`, which is what makes
// the boundary stack arithmetic-bound instead of reading a 4 GB
// `x`/`w` cross-product per convolution.
//
// The scalar `conv1d_f32.wgsl` this replaces still backs the shapes the tiled
// GEMM cannot take (`K` not a multiple of 16).

struct Im2colParams {
    frames: u32,
    in_ch: u32,
    kernel: u32,
    dilation: u32,
    padding: u32,
    /// Element offset of this chunk's first row inside a packed batch.
    x_offset: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<uniform> p: Im2colParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    // `[frame, tap, channel]`, time-major, so consecutive threads write
    // consecutive columns and read one contiguous input row.
    let width = p.kernel * p.in_ch;
    let total = p.frames * width;
    // A 900 s audio's mel frames are ~90 000 rows, past the 65535-workgroup
    // limit, so the dispatch is two-dimensional and flattens both axes.
    let index = gid.x + gid.y * 65535u * 256u;
    if (index >= total) {
        return;
    }
    let frame = index / width;
    let column = index % width;
    let tap = column / p.in_ch;
    let channel = column % p.in_ch;
    let source = i32(frame) + i32(tap) * i32(p.dilation) - i32(p.padding);
    var value = 0.0;
    if (source >= 0 && source < i32(p.frames)) {
        value = x[p.x_offset + u32(source) * p.in_ch + channel];
    }
    out[index] = value;
}
