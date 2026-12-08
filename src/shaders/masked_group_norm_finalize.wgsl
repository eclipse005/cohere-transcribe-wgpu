// Pass 2 of 3: one workgroup per group turns its `blocks` partials into the
// `(mean, inv_std, count)` the apply pass reads.
//
// `sum_sq / count - mean^2` is the same identity the single-pass kernel used, so
// the values match the CPU reference to the same tolerance; the difference is
// that `sum`/`sum_sq` now come from `blocks` partial sums rather than one f32
// chain over the whole group, which is strictly better conditioned.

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
@group(0) @binding(1) var<storage, read> partials: array<f32>;
/// `[groups, 4]`: `(mean, inv_std, valid_count, 0)`.
@group(0) @binding(2) var<storage, read_write> stats: array<f32>;

var<workgroup> red_sum: array<f32, 256>;
var<workgroup> red_square: array<f32, 256>;
var<workgroup> red_count: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let group = wid.x;
    if (group >= p.groups) {
        return;
    }
    var sum = 0.0;
    var square = 0.0;
    var count = 0.0;
    for (var block = lid.x; block < p.blocks; block = block + 256u) {
        let slot = (group * p.blocks + block) * 4u;
        sum = sum + partials[slot];
        square = square + partials[slot + 1u];
        count = count + partials[slot + 2u];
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
        let total = red_count[0];
        var mean = 0.0;
        var inv_std = 0.0;
        if (total > 0.0) {
            mean = red_sum[0] / total;
            let variance = max(red_square[0] / total - mean * mean, 0.0);
            inv_std = 1.0 / sqrt(variance + p.eps);
        }
        let slot = group * 4u;
        stats[slot] = mean;
        stats[slot + 1u] = inv_std;
        stats[slot + 2u] = total;
        stats[slot + 3u] = 0.0;
    }
}
