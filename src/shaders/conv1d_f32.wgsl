// Dilated `Conv1d` over time-major `[frames, in_ch]` data:
//
//   y[t, o] = bias[o] + sum_k sum_c w[o, c, k] * x[t + d * (k - k/2), c]
//
// with out-of-range source frames treated as zero, exactly the zero-padded copy
// the CPU reference convolves. The word boundary head's `mel_projection`
// (`128 -> 256, k=5`), its dilated blocks (`k=5, dilation 1..8`) and its
// pointwise convs (`k=1`) all run through this one kernel; `flags & 1` appends
// the exact (`erf`-based) GELU of `CohereAsrV2WordBoundaryHeadBlock`.

struct Conv1dParams {
    frames: u32,
    in_ch: u32,
    out_ch: u32,
    kernel: u32,
    dilation: u32,
    padding: u32,
    flags: u32,
    _p0: u32,
};

@group(0) @binding(0) var<uniform> p: Conv1dParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

/// Abramowitz & Stegun 7.1.26, |error| < 1.5e-7 against `libm::erff`.
fn erf(x: f32) -> f32 {
    let sign = select(-1.0, 1.0, x >= 0.0);
    let ax = abs(x);
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t;
    return sign * (1.0 - poly * exp(-ax * ax));
}

fn gelu(v: f32) -> f32 {
    return 0.5 * v * (1.0 + erf(v * 0.70710678118654752));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    // Two-dimensional so a 900 s audio's tens of millions of elements
    // stay under the 65535-workgroup limit of one dispatch dimension.
    let index = gid.x + gid.y * 65535u * 256u;
    if (index >= p.frames * p.out_ch) {
        return;
    }
    let frame = index / p.out_ch;
    let oc = index % p.out_ch;
    var acc = bias[oc];
    for (var tap = 0u; tap < p.kernel; tap = tap + 1u) {
        let source = i32(frame) + i32(tap) * i32(p.dilation) - i32(p.padding);
        if (source >= 0 && source < i32(p.frames)) {
            let row = u32(source);
            let w_row = (oc * p.in_ch) * p.kernel + tap;
            for (var ic = 0u; ic < p.in_ch; ic = ic + 1u) {
                acc = acc + weight[w_row + ic * p.kernel] * x[row * p.in_ch + ic];
            }
        }
    }
    if ((p.flags & 1u) != 0u) {
        acc = gelu(acc);
    }
    // `flags & 2`: accumulate on top of whatever is already in `out`, which is
    // how the alignment projector adds `mel_projection` to the encoder term.
    if ((p.flags & 2u) != 0u) {
        acc = acc + out[index];
    }
    out[index] = acc;
}
