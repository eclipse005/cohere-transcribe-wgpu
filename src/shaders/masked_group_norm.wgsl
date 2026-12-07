// `CohereAsrV2MaskedGroupNorm` over time-major `[frames, channels]` data.
//
// One workgroup per group. The mean and biased variance run over every valid
// `(channel, frame)` element of the group, exactly like `torch.masked.mean/var`
// on the reference's `[batch, channels, frames]` layout; frames past `valid`
// are zero afterwards (the reference's `x_norm * padding_mask`).
//
// Both passes live in one dispatch: the whole workgroup computes the statistics,
// then the same workgroup normalises, so no scratch buffer is needed.

struct GroupNormParams {
    frames: u32,
    channels: u32,
    groups: u32,
    flags: u32,
    eps: f32,
    _p0: f32,
    _p1: f32,
    _p2: f32,
};

@group(0) @binding(0) var<uniform> p: GroupNormParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read> mask: array<u32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;

var<workgroup> sum_buf: array<f32, 256>;
var<workgroup> square_buf: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let group = wid.x;
    if (group >= p.groups) {
        return;
    }
    let group_channels = p.channels / p.groups;
    let masked = (p.flags & 1u) != 0u;
    let base_channel = group * group_channels;

    var sum = 0.0;
    var square = 0.0;
    for (var index = lid.x; index < p.frames * group_channels; index = index + 256u) {
        let frame = index / group_channels;
        let channel = index % group_channels;
        if (!masked || mask[frame] != 0u) {
            let v = x[frame * p.channels + base_channel + channel];
            sum = sum + v;
            square = square + v * v;
        }
    }
    sum_buf[lid.x] = sum;
    square_buf[lid.x] = square;
    workgroupBarrier();
    var stride = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid.x < stride) {
            sum_buf[lid.x] = sum_buf[lid.x] + sum_buf[lid.x + stride];
            square_buf[lid.x] = square_buf[lid.x] + square_buf[lid.x + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    let total = sum_buf[0];
    let total_square = square_buf[0];
    workgroupBarrier();

    // `valid` is the number of unmasked frames; `flags & 1` says whether the
    // mask is present, so the caller passes `valid == frames` when it is not.
    var valid = p.frames;
    if (masked) {
        valid = 0u;
        for (var frame = lid.x; frame < p.frames; frame = frame + 256u) {
            if (mask[frame] != 0u) {
                valid = valid + 1u;
            }
        }
        sum_buf[lid.x] = f32(valid);
        workgroupBarrier();
        var step = 128u;
        loop {
            if (step == 0u) {
                break;
            }
            if (lid.x < step) {
                sum_buf[lid.x] = sum_buf[lid.x] + sum_buf[lid.x + step];
            }
            workgroupBarrier();
            step = step >> 1u;
        }
        valid = u32(sum_buf[0]);
        workgroupBarrier();
    }

    if (valid == 0u) {
        for (var index = lid.x; index < p.frames * group_channels; index = index + 256u) {
            let frame = index / group_channels;
            let channel = index % group_channels;
            out[frame * p.channels + base_channel + channel] = 0.0;
        }
        return;
    }

    let count = f32(valid * group_channels);
    let mean = total / count;
    let variance = max(total_square / count - mean * mean, 0.0);
    let inv_std = 1.0 / sqrt(variance + p.eps);

    for (var index = lid.x; index < p.frames * group_channels; index = index + 256u) {
        let frame = index / group_channels;
        let channel = index % group_channels;
        let slot = frame * p.channels + base_channel + channel;
        var value = (x[slot] - mean) * inv_std;
        value = value * weight[base_channel + channel] + bias[base_channel + channel];
        out[slot] = select(0.0, value, !masked || mask[frame] != 0u);
    }
}
