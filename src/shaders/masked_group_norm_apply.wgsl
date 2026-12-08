// Pass 3 of 3: normalise every element, one thread each, over the whole adapter.
//
// The single-pass kernel had one workgroup walking `frames * channels` twice per
// group; this is `frames * channels / 256` workgroups with no loop and no
// barrier, reading the `(mean, inv_std, count)` the stats passes produced.

struct GroupNormParams {
    frames: u32,
    channels: u32,
    groups: u32,
    flags: u32,
    eps: f32,
    blocks: u32,
    _p0: f32,
    _p1: f32,
};

@group(0) @binding(0) var<uniform> p: GroupNormParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read> mask: array<u32>;
/// `[groups, 4]`: `(mean, inv_std, valid_count, 0)`.
@group(0) @binding(5) var<storage, read> stats: array<f32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    // `(x, y)` flattening matches `range_256`: one dispatch can exceed the
    // 65535-workgroup limit of a single dimension.
    let index = (wid.x + wid.y * 65535u) * 256u + lid.x;
    let total = p.frames * p.channels;
    if (index >= total) {
        return;
    }
    let frame = index / p.channels;
    let channel = index % p.channels;
    let group = channel / (p.channels / p.groups);
    let masked = (p.flags & 1u) != 0u;
    let stat = group * 4u;
    if (stats[stat + 2u] == 0.0) {
        // A group with no valid frame normalises to zero, which is what the
        // single-pass kernel wrote.
        out[index] = 0.0;
        return;
    }
    var value = (x[index] - stats[stat]) * stats[stat + 1u];
    value = value * weight[channel] + bias[channel];
    out[index] = select(0.0, value, !masked || mask[frame] != 0u);
}
