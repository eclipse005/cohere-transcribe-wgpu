// Greedy argmax over `[rows, cols]`, one workgroup per row, so a greedy decode
// step reads back 4 bytes per active slot instead of the whole logits row.
//
// Ties resolve to the lowest index, matching `torch.argmax` on the CPU path.

struct ArgmaxParams {
    rows: u32,
    cols: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<uniform> p: ArgmaxParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;

var<workgroup> best_value: array<f32, 256>;
var<workgroup> best_index: array<u32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wid.x;
    if (row >= p.rows) {
        return;
    }
    let base = row * p.cols;
    var value = -3.0e38;
    var index = 0xFFFFFFFFu;
    for (var i = lid.x; i < p.cols; i = i + 256u) {
        let v = x[base + i];
        if (v > value || (v == value && i < index)) {
            value = v;
            index = i;
        }
    }
    best_value[lid.x] = value;
    best_index[lid.x] = index;
    workgroupBarrier();
    var stride = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid.x < stride) {
            let other = best_value[lid.x + stride];
            let other_index = best_index[lid.x + stride];
            if (other > best_value[lid.x]
                || (other == best_value[lid.x] && other_index < best_index[lid.x])) {
                best_value[lid.x] = other;
                best_index[lid.x] = other_index;
            }
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lid.x == 0u) {
        out[row] = best_index[0];
    }
}
