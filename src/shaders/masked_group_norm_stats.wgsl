// Pass 1 of 3 of `CohereAsrV2MaskedGroupNorm` over time-major `[frames,
// channels]` data: the partial `(sum, sum_sq, count)` of one frame slice of one
// group.
//
// The mean and biased variance run over every valid `(channel, frame)` element of
// the group, exactly like `torch.masked.mean/var` on the reference's `[batch,
// channels, frames]` layout; frames past `valid` are zero afterwards (the
// reference's `x_norm * padding_mask`).
//
// The whole point of splitting this out is parallelism. A single workgroup
// walking 768,000 elements twice per block was one workgroup on the *whole*
// adapter; here `groups * blocks` workgroups each reduce `frames / blocks`
// frames, and the finalize pass sums the `blocks` partials per group. The
// two-level reduction is also more accurate than one f32 accumulator chain over
// the whole group.

struct GroupNormParams {
    frames: u32,
    channels: u32,
    groups: u32,
    flags: u32,
    eps: f32,
    /// Frame slices per group, i.e. `workgroup_id.y`'s extent.
    blocks: u32,
    _p0: f32,
    _p1: f32,
};

@group(0) @binding(0) var<uniform> p: GroupNormParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> mask: array<u32>;
/// `[groups, blocks, 4]`: `(sum, sum_sq, count, 0)`.
@group(0) @binding(3) var<storage, read_write> partials: array<f32>;

var<workgroup> red_sum: array<f32, 256>;
var<workgroup> red_square: array<f32, 256>;
var<workgroup> red_count: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let group = wid.x;
    let block = wid.y;
    let group_channels = p.channels / p.groups;
    let base_channel = group * group_channels;
    let masked = (p.flags & 1u) != 0u;
    // Frame slices are contiguous so each block reads one run of rows.
    let per = (p.frames + p.blocks - 1u) / p.blocks;
    let first = min(block * per, p.frames);
    let last = min(first + per, p.frames);

    var sum = 0.0;
    var square = 0.0;
    var count = 0.0;
    if (first < last) {
        let span = (last - first) * group_channels;
        for (var index = lid.x; index < span; index = index + 256u) {
            let frame = first + index / group_channels;
            if (!masked || mask[frame] != 0u) {
                let v = x[frame * p.channels + base_channel + index % group_channels];
                sum = sum + v;
                square = square + v * v;
                count = count + 1.0;
            }
        }
    }
    red_sum[lid.x] = sum;
    red_square[lid.x] = square;
    red_count[lid.x] = count;
    workgroupBarrier();
    var stride = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid.x < stride) {
            red_sum[lid.x] = red_sum[lid.x] + red_sum[lid.x + stride];
            red_square[lid.x] = red_square[lid.x] + red_square[lid.x + stride];
            red_count[lid.x] = red_count[lid.x] + red_count[lid.x + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lid.x == 0u) {
        let slot = (group * p.blocks + block) * 4u;
        partials[slot] = red_sum[0];
        partials[slot + 1u] = red_square[0];
        partials[slot + 2u] = red_count[0];
        partials[slot + 3u] = 0.0;
    }
}
