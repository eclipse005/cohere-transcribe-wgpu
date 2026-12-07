// The encoder's 2-D subsampler: `Conv2d(k=3, s=2, p=1) -> SiLU` as the strided
// input convolution and the depthwise `Conv2d(C -> C)`.
//
// Activations are `[time, freq, channel]` — channel-innermost — so that a pixel
// is contiguous over its channels. That is what makes the stage after this one
// (`pointwise_conv`, `C -> C` at `k = 1`) a plain `gemm_bf16` over
// `[time * freq, channels]` rows instead of a per-output-element cross-product
// through VRAM, and it is also why a warp here writes contiguous channels and
// reads one shared `x` value per tap.
//
// `groups` selects the depthwise case (`groups == channels`). The input
// convolution consumes `[time, freq, 1]`, which is the mask-zeroed log-Mel
// spectrogram as the front end already lays it out.
//
// Output frames at or past `valid` are zeroed, which is the reference's
// `_get_output_length` mask.

struct Conv2dParams {
    time: u32,
    freq: u32,
    in_ch: u32,
    out_ch: u32,
    kh: u32,
    kw: u32,
    sh: u32,
    sw: u32,
    ph: u32,
    pw: u32,
    groups: u32,
    flags: u32,
    valid: u32,
    tout: u32,
    fout: u32,
    in_per_group: u32,
};

@group(0) @binding(0) var<uniform> p: Conv2dParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

fn silu(v: f32) -> f32 {
    return v / (1.0 + exp(-v));
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = p.tout * p.fout * p.out_ch;
    // A 15 s chunk's input convolution is ~6 M output values, past the
    // 65535-workgroup limit, so the dispatch is two-dimensional.
    let index = gid.x + gid.y * 65535u * 64u;
    if (index >= total) {
        return;
    }
    // `[time, freq, channel]`: consecutive threads own consecutive channels.
    let oc = index % p.out_ch;
    let rest = index / p.out_ch;
    let f = rest % p.fout;
    let t = rest / p.fout;

    let per_group_out = p.out_ch / p.groups;
    let group = oc / per_group_out;
    let in_base = group * p.in_per_group;

    var acc = bias[oc];
    for (var ic = 0u; ic < p.in_per_group; ic = ic + 1u) {
        let w_row = (oc * p.in_per_group + ic) * p.kh * p.kw;
        let ti_base = t * p.sh;
        for (var ky = 0u; ky < p.kh; ky = ky + 1u) {
            let ti = ti_base + ky;
            if (ti >= p.ph && ti - p.ph < p.time) {
                let ti_src = ti - p.ph;
                for (var kx = 0u; kx < p.kw; kx = kx + 1u) {
                    let fi = f * p.sw + kx;
                    if (fi >= p.pw && fi - p.pw < p.freq) {
                        let fi_src = fi - p.pw;
                        acc = acc
                            + weight[w_row + ky * p.kw + kx]
                                * x[(ti_src * p.freq + fi_src) * p.in_ch + in_base + ic];
                    }
                }
            }
        }
    }
    if ((p.flags & 1u) != 0u) {
        acc = silu(acc);
    }
    if (t >= p.valid) {
        acc = 0.0;
    }
    out[index] = acc;
}
