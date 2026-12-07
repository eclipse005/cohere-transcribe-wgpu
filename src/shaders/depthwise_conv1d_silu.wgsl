// The Conformer convolution module's depthwise `Conv1d(k=9, pad=4)` with the
// BatchNorm already folded into the weight and bias, followed by `SiLU`.
//
// Activations stay time-major `[frames, channels]`, so thread `gid` is one
// `(frame, channel)` value; `weight` is `[kernel, channels]` and `bias` is
// `[channels]`, both the folded form `fold_batch_norm_into_dw_conv1d` produces.
//
// `frame_off` is the first frame of this chunk inside a packed multi-chunk
// encoder batch; the kernel never reads past this chunk's own rows.

struct DwConvParams {
    frames: u32,
    channels: u32,
    kernel: u32,
    padding: u32,
    frame_off: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<uniform> p: DwConvParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    // Two-dimensional so a 900 s audio's tens of millions of elements
    // stay under the 65535-workgroup limit of one dispatch dimension.
    let index = gid.x + gid.y * 65535u * 256u;
    if (index >= p.frames * p.channels) {
        return;
    }
    let frame = index / p.channels;
    let channel = index % p.channels;
    var acc = bias[channel];
    for (var tap = 0u; tap < p.kernel; tap = tap + 1u) {
        let shifted = i32(frame) + i32(tap) - i32(p.padding);
        if (shifted >= 0 && shifted < i32(p.frames)) {
            acc = acc + weight[tap * p.channels + channel]
                * x[(p.frame_off + u32(shifted)) * p.channels + channel];
        }
    }
    out[(p.frame_off + frame) * p.channels + channel] = acc / (1.0 + exp(-acc));
}
