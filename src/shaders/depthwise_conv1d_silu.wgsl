// The Conformer convolution module's depthwise `Conv1d(k=9, pad=4)` with the
// BatchNorm already folded into the weight and bias, followed by `SiLU`.
//
// Activations stay time-major `[frames, channels]`, so thread `gid` is one
// `(frame, channel)` value; `weight` is `[kernel, channels]` and `bias` is
// `[channels]`, both the folded form `fold_batch_norm_into_dw_conv1d` produces.
//
// One dispatch covers every chunk of a packed encoder batch: `wid.z` selects the
// chunk and `spans` (`[chunks, 2]` = `(base row, frames)`) bounds the taps to that
// chunk's own rows. `spans_used == 0` takes `frames`/`frame_off` from the
// parameter block instead.

struct DwConvParams {
    frames: u32,
    channels: u32,
    kernel: u32,
    padding: u32,
    frame_off: u32,
    spans_used: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<uniform> p: DwConvParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read> spans: array<u32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    // Two-dimensional so a 900 s audio's tens of millions of elements
    // stay under the 65535-workgroup limit of one dispatch dimension.
    let index = gid.x + gid.y * 65535u * 256u;
    let packed = p.spans_used != 0u;
    let frame_off = select(p.frame_off, spans[wid.z * 2u], packed);
    let frames = select(p.frames, spans[wid.z * 2u + 1u], packed);
    if (index >= frames * p.channels) {
        return;
    }
    let frame = index / p.channels;
    let channel = index % p.channels;
    var acc = bias[channel];
    for (var tap = 0u; tap < p.kernel; tap = tap + 1u) {
        let shifted = i32(frame) + i32(tap) - i32(p.padding);
        if (shifted >= 0 && shifted < i32(frames)) {
            acc = acc + weight[tap * p.channels + channel]
                * x[(frame_off + u32(shifted)) * p.channels + channel];
        }
    }
    out[(frame_off + frame) * p.channels + channel] = acc / (1.0 + exp(-acc));
}
