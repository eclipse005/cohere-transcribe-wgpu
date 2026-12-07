// The Conformer convolution module's depthwise `Conv1d(k=9, pad=4)` with the
// BatchNorm already folded into the weight and bias, followed by `SiLU`.
//
// Activations stay time-major `[frames, channels]`, so thread `gid` is one
// `(frame, channel)` value; `weight` is `[kernel, channels]` and `bias` is
// `[channels]`, both the folded form `fold_batch_norm_into_dw_conv1d` produces.

struct DwConvParams {
    frames: u32,
    channels: u32,
    kernel: u32,
    padding: u32,
};

@group(0) @binding(0) var<uniform> p: DwConvParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if (index >= p.frames * p.channels) {
        return;
    }
    let frame = index / p.channels;
    let channel = index % p.channels;
    var acc = bias[channel];
    for (var tap = 0u; tap < p.kernel; tap = tap + 1u) {
        let shifted = i32(frame) + i32(tap) - i32(p.padding);
        if (shifted >= 0 && shifted < i32(p.frames)) {
            acc = acc + weight[tap * p.channels + channel] * x[u32(shifted) * p.channels + channel];
        }
    }
    out[index] = acc / (1.0 + exp(-acc));
}
