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
    max_single_repeat: u32,
    max_cycle_period: u32,
    max_cycle_repeats: u32,
    max_window_count: u32,
    punct_count: u32,
    punct_margin: f32,
    _p0: u32,
    punct_ids: array<vec4<u32>, 8>,
};

@group(0) @binding(0) var<uniform> p: ArgmaxStepParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> finished: array<u32>;
@group(0) @binding(3) var<storage, read_write> next_tokens: array<u32>;
/// `[N_PIPE, lanes]`: step `slot`'s emitted token per lane.
@group(0) @binding(4) var<storage, read_write> ring: array<u32>;
/// `[lanes, 65]`: per-lane generated token history (`[0]` = emitted count,
/// `[1..65]` = circular 64-token ring buffer) for native on-GPU repetition
/// loop breaking.
@group(0) @binding(5) var<storage, read_write> history: array<u32>;

const HIST_CAP: u32 = 64u;
const HIST_MASK: u32 = 63u;
const HIST_STRIDE: u32 = 65u;
const WINDOW_LEN: u32 = 48u;
const MAX_BANNED: u32 = 16u;

var<workgroup> best_value: array<f32, 256>;
var<workgroup> best_index: array<u32, 256>;
var<workgroup> ban_tokens: array<u32, 16>;
var<workgroup> ban_count: u32;
var<workgroup> punct_tok: array<u32, 32>;

fn is_banned_tok(tok: u32, bc: u32) -> bool {
    for (var b = 0u; b < bc; b = b + 1u) {
        if (tok == ban_tokens[b]) {
            return true;
        }
    }
    return false;
}

fn is_punct_tok(tok: u32, pc: u32) -> bool {
    for (var j = 0u; j < pc; j = j + 1u) {
        if (tok == punct_tok[j]) {
            return true;
        }
    }
    return false;
}

fn hist_at(h_base: u32, pos: u32) -> u32 {
    return history[h_base + 1u + (pos & HIST_MASK)];
}

fn push_ban(tok: u32, bc: u32) -> u32 {
    if (tok == p.eos || tok == p.pad || bc >= MAX_BANNED) {
        return bc;
    }
    for (var i = 0u; i < bc; i = i + 1u) {
        if (ban_tokens[i] == tok) {
            return bc;
        }
    }
    ban_tokens[bc] = tok;
    return bc + 1u;
}

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lane = wid.x;
    if (lane >= p.lanes) {
        return;
    }
    let h_base = lane * HIST_STRIDE;
    if (lid.x == 0u) {
        var bc = 0u;
        let guard_on = p.max_single_repeat > 0u
            || (p.max_cycle_period >= 2u && p.max_cycle_repeats >= 2u)
            || p.max_window_count > 0u;
        let n = history[h_base];
        if (finished[lane] == 0u && guard_on && n > 0u) {
            // 1. Single-token consecutive run (`p = 1`).
            if (p.max_single_repeat > 0u) {
                let r1 = min(p.max_single_repeat, HIST_CAP);
                if (n >= r1) {
                    let last = hist_at(h_base, n - 1u);
                    var all_same = true;
                    for (var k = 1u; k < r1; k = k + 1u) {
                        if (hist_at(h_base, n - 1u - k) != last) {
                            all_same = false;
                            break;
                        }
                    }
                    if (all_same) {
                        bc = push_ban(last, bc);
                    }
                }
            }
            // 2. Multi-token consecutive periodic cycles (`p = 2..=12`).
            if (p.max_cycle_period >= 2u && p.max_cycle_repeats >= 2u) {
                let max_p = min(p.max_cycle_period, 12u);
                for (var per = 2u; per <= max_p; per = per + 1u) {
                    var reps = select(p.max_cycle_repeats, min(p.max_cycle_repeats, 3u), per > 6u);
                    reps = min(reps, HIST_CAP / per);
                    let need = per * reps;
                    if (reps < 2u || n < need) {
                        continue;
                    }
                    // A constant run is handled by `p = 1` (`max_single_repeat`);
                    // only treat `per >= 2` as a multi-token cycle when its period
                    // contains at least two distinct tokens.
                    let last_p = hist_at(h_base, n - 1u);
                    var has_distinct = false;
                    for (var j = 1u; j < per; j = j + 1u) {
                        if (hist_at(h_base, n - 1u - j) != last_p) {
                            has_distinct = true;
                            break;
                        }
                    }
                    if (!has_distinct) {
                        continue;
                    }
                    var periodic = true;
                    for (var k = per; k < need; k = k + 1u) {
                        if (hist_at(h_base, n - 1u - k) != hist_at(h_base, n - 1u - (k % per))) {
                            periodic = false;
                            break;
                        }
                    }
                    if (periodic) {
                        bc = push_ban(hist_at(h_base, n - per), bc);
                    }
                }
            }
            // 3. Sliding 48-token dominance cap.
            if (p.max_window_count > 0u && n >= WINDOW_LEN) {
                let w_start = n - WINDOW_LEN;
                let c0 = hist_at(h_base, n - 1u);
                var cnt0 = 0u;
                for (var k = 0u; k < WINDOW_LEN; k = k + 1u) {
                    if (hist_at(h_base, w_start + k) == c0) {
                        cnt0 = cnt0 + 1u;
                    }
                }
                if (cnt0 >= p.max_window_count) {
                    bc = push_ban(c0, bc);
                }
                let c1 = hist_at(h_base, n - 2u);
                if (c1 != c0) {
                    var cnt1 = 0u;
                    for (var k = 0u; k < WINDOW_LEN; k = k + 1u) {
                        if (hist_at(h_base, w_start + k) == c1) {
                            cnt1 = cnt1 + 1u;
                        }
                    }
                    if (cnt1 >= p.max_window_count) {
                        bc = push_ban(c1, bc);
                    }
                }
            }
        }
        ban_count = bc;
        if (p.punct_count > 0u) {
            let v0 = p.punct_ids[0]; punct_tok[0] = v0.x; punct_tok[1] = v0.y; punct_tok[2] = v0.z; punct_tok[3] = v0.w;
            let v1 = p.punct_ids[1]; punct_tok[4] = v1.x; punct_tok[5] = v1.y; punct_tok[6] = v1.z; punct_tok[7] = v1.w;
            let v2 = p.punct_ids[2]; punct_tok[8] = v2.x; punct_tok[9] = v2.y; punct_tok[10] = v2.z; punct_tok[11] = v2.w;
            let v3 = p.punct_ids[3]; punct_tok[12] = v3.x; punct_tok[13] = v3.y; punct_tok[14] = v3.z; punct_tok[15] = v3.w;
            let v4 = p.punct_ids[4]; punct_tok[16] = v4.x; punct_tok[17] = v4.y; punct_tok[18] = v4.z; punct_tok[19] = v4.w;
            let v5 = p.punct_ids[5]; punct_tok[20] = v5.x; punct_tok[21] = v5.y; punct_tok[22] = v5.z; punct_tok[23] = v5.w;
            let v6 = p.punct_ids[6]; punct_tok[24] = v6.x; punct_tok[25] = v6.y; punct_tok[26] = v6.z; punct_tok[27] = v6.w;
            let v7 = p.punct_ids[7]; punct_tok[28] = v7.x; punct_tok[29] = v7.y; punct_tok[30] = v7.z; punct_tok[31] = v7.w;
        }
    }
    workgroupBarrier();

    let bc = ban_count;
    let pc = min(p.punct_count, 32u);
    let base = lane * p.cols;
    var value = -3.0e38;
    var index = 0xFFFFFFFFu;
    for (var i = lid.x; i < p.cols; i = i + 256u) {
        var skip = false;
        if (bc != 0u && is_banned_tok(i, bc)) {
            skip = true;
        }
        if (!skip && pc != 0u && is_punct_tok(i, pc)) {
            skip = true;
        }
        if (!skip) {
            let v = x[base + i];
            if (v > value || (v == value && i < index)) {
                value = v;
                index = i;
            }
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
    var best_tok = best_index[0];
    let best_word_val = best_value[0];
    if (pc != 0u) {
        var best_p_val = -3.0e38;
        var best_p_idx = 0xFFFFFFFFu;
        for (var j = 0u; j < pc; j = j + 1u) {
            let pid = punct_tok[j];
            if (pid >= p.cols || (bc != 0u && is_banned_tok(pid, bc))) {
                continue;
            }
            let pv = x[base + pid];
            if (pv > best_p_val || (pv == best_p_val && pid < best_p_idx)) {
                best_p_val = pv;
                best_p_idx = pid;
            }
        }
        if (best_p_idx != 0xFFFFFFFFu) {
            if (best_tok == 0xFFFFFFFFu) {
                best_tok = best_p_idx;
            } else {
                var sum_exp = 0.0;
                for (var j = 0u; j < pc; j = j + 1u) {
                    let pid = punct_tok[j];
                    if (pid >= p.cols || (bc != 0u && is_banned_tok(pid, bc))) {
                        continue;
                    }
                    sum_exp = sum_exp + exp(x[base + pid] - best_p_val);
                }
                let punct_lse = best_p_val + log(sum_exp);
                if (best_p_val > best_word_val
                    || (best_p_val == best_word_val && best_p_idx < best_tok)
                    || punct_lse >= best_word_val + p.punct_margin) {
                    best_tok = best_p_idx;
                }
            }
        }
    }
    let token = select(best_tok, p.eos, best_tok == 0xFFFFFFFFu);
    ring[emit] = token;
    if (token == p.eos) {
        finished[lane] = 1u;
        next_tokens[lane] = p.pad;
    } else {
        let n = history[h_base];
        history[h_base + 1u + (n & HIST_MASK)] = token;
        history[h_base] = n + 1u;
        next_tokens[lane] = token;
    }
}
