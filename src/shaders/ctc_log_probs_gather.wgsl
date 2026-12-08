// Log-softmax over the full alignment vocabulary, gathered onto the classes a
// transcript can actually emit.
//
// The CTC head produces `[frames, vocab]` raw logits (14965 classes on the 2B
// checkpoint), and the forced-alignment Viterbi reads a handful of columns from
// them — but only after a `log_softmax` whose normaliser needs **every** class of
// the row. Doing that on the host meant reading 628 MB of logits back over PCIe
// and running 157M `exp()`s on the CPU for a 900 s audio.
//
// One workgroup per frame: the row max and the row's `sum exp(x - max)` are found
// by a 256-thread reduction (the sum is still taken over the whole vocabulary, so
// the result is the same log-softmax the host computed), and only the requested
// columns are written out.
//
// The reduction order differs from the host's single accumulator chain, so these
// are the host's values to within a few ulp of `f32` — the unit test pins the
// agreement at 1e-5.

struct LogProbsParams {
    frames: u32,
    vocab: u32,
    num_active: u32,
    _p0: u32,
};

@group(0) @binding(0) var<uniform> p: LogProbsParams;
/// `[frames, vocab]` raw logits.
@group(0) @binding(1) var<storage, read> logits: array<f32>;
/// `[num_active]` class ids, ascending.
@group(0) @binding(2) var<storage, read> active_ids: array<u32>;
/// `[frames, num_active]` log-probabilities.
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let frame = wid.x;
    if (frame >= p.frames) {
        return;
    }
    let base = frame * p.vocab;

    var top = -3.4028234663852886e38;
    for (var v = lid.x; v < p.vocab; v = v + 256u) {
        top = max(top, logits[base + v]);
    }
    red[lid.x] = top;
    workgroupBarrier();
    var stride = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid.x < stride) {
            red[lid.x] = max(red[lid.x], red[lid.x + stride]);
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let row_max = red[0];
    workgroupBarrier();

    var sum = 0.0;
    for (var v = lid.x; v < p.vocab; v = v + 256u) {
        sum = sum + exp(logits[base + v] - row_max);
    }
    red[lid.x] = sum;
    workgroupBarrier();
    var step = 128u;
    loop {
        if (step == 0u) {
            break;
        }
        if (lid.x < step) {
            red[lid.x] = red[lid.x] + red[lid.x + step];
        }
        workgroupBarrier();
        step = step >> 1u;
    }
    let log_sum = row_max + log(red[0]);

    let dst = frame * p.num_active;
    for (var j = lid.x; j < p.num_active; j = j + 256u) {
        out[dst + j] = logits[base + active_ids[j]] - log_sum;
    }
}
