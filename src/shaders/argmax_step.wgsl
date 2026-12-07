// One greedy decode step's tail, entirely on the GPU: argmax over each lane's
// logits row, per-lane end-of-sequence bookkeeping, and the token the *next*
// step's embedding lookup reads.
//
// A one-token-per-submission decode loop pays a WDDM round trip per token; this
// kernel lets `N_PIPE` steps be recorded into one command buffer, because the
// token a step needs is produced by the previous step's instance of this kernel
// inside the same submission. Only the ring of emitted tokens is copied out,
// once per `N_PIPE` steps.
//
// Ties resolve to the lowest index, matching `torch.argmax` (and
// `argmax_rows.wgsl`), and a finished lane emits `pad_token_id` exactly like the
// host loop this replaces, so the transcripts are bit-identical.

struct ArgmaxStepParams {
    lanes: u32,
    cols: u32,
    slot: u32,
    eos: u32,
    pad: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<uniform> p: ArgmaxStepParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> finished: array<u32>;
@group(0) @binding(3) var<storage, read_write> next_tokens: array<u32>;
/// `[N_PIPE, lanes]`: step `slot`'s emitted token per lane.
@group(0) @binding(4) var<storage, read_write> ring: array<u32>;

var<workgroup> best_value: array<f32, 256>;
var<workgroup> best_index: array<u32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lane = wid.x;
    if (lane >= p.lanes) {
        return;
    }
    let base = lane * p.cols;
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
    if (lid.x != 0u) {
        return;
    }
    let emit = p.slot * p.lanes + lane;
    if (finished[lane] != 0u) {
        ring[emit] = p.pad;
        next_tokens[lane] = p.pad;
        return;
    }
    let token = best_index[0];
    ring[emit] = token;
    if (token == p.eos) {
        finished[lane] = 1u;
        next_tokens[lane] = p.pad;
    } else {
        next_tokens[lane] = token;
    }
}
