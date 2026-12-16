// Direct W4/W8 x A8. Keep weights in their stored layout; unpack a
// single four-value nibble quad in registers, never an entire matrix.
// The GPU consumes signed activations, so no CPU u8 offset is needed.
struct Params {
    m: u32, n: u32, k: u32, flags: u32,
    alpha: f32, beta: f32, a_off: u32, c_off: u32,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> a: array<u32>;
@group(0) @binding(2) var<storage, read> w: array<u32>;
@group(0) @binding(3) var<storage, read> scales: array<f32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read_write> dest: array<f32>;

// A single W4 word stores two neighbouring columns. One invocation
// computes both outputs for a group of four rows (one row at decode).
fn expand(x: u32) -> u32 {
    let pairs = (x | (x << 8u)) & 0x00ff00ffu;
    let n = (pairs | (pairs << 4u)) & 0x0f0f0f0fu;
    // 8 * 30 = 240: extend the sign in each nibble independently.
    return n | ((n & 0x08080808u) * 30u);
}

fn pair(index: u32) -> vec2<u32> {
    if ((p.flags & 8u) == 0u) { return vec2(w[index], w[index + 1u]); }
    let v = w[index >> 1u];
    return vec2(expand(v & 0xffffu), expand(v >> 16u));
}

fn put(row: u32, col: u32, sum: f32) {
    if (row >= p.m || col >= p.n) { return; }
    let index = p.c_off + row * p.n + col;
    var v = sum;
    if ((p.flags & 1u) != 0u) { v += bias[col]; }
    v *= p.alpha;
    if (p.beta != 0.0) { v += p.beta * dest[index]; }
    if ((p.flags & 4u) != 0u) { v = v / (1.0 + exp(-v)); }
    dest[index] = v;
}

// Naga 30.0.2's Metal writer names packed operand casts by expression ID.
// A single builtin call here avoids duplicate declarations when inputs are reused.
fn dot_i8(x: u32, y: u32) -> i32 {
    return dot4I8Packed(x, y);
}

fn dot_rows(v: vec4<u32>, b: u32) -> vec4<i32> {
    return vec4(dot_i8(v.x, b), dot_i8(v.y, b),
                dot_i8(v.z, b), dot_i8(v.w, b));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) id: vec3<u32>) {
    let decode = p.m == 1u;
    let tile = select(wg.x, wg.x * 8u + id.y, decode);
    let lane = id.x * 2u;
    let col = tile * 16u + lane;
    let row = select(wg.y * 32u + id.y * 4u, 0u, decode);
    if (col >= p.n || row >= p.m) { return; }
    let groups = (p.k + 63u) / 64u;
    let rows = min(vec4(row) + vec4(0u, 1u, 2u, 3u), vec4(p.m - 1u));
    var left = vec4(0.0);
    var right = vec4(0.0);
    for (var g = 0u; g < groups; g++) {
        let ai = (rows * groups + vec4(g)) * 17u;
        let tg = tile * groups + g;
        let sw = tg * 16u + lane;
        var lo = vec4<i32>(0);
        var hi = vec4<i32>(0);
        for (var j = 0u; j < 16u; j++) {
            let w4 = pair((tg * 16u + j) * 16u + lane);
            let x = a[ai.x + 1u + j];
            if (decode) {
                lo.x += dot_i8(x, w4.x);
                hi.x += dot_i8(x, w4.y);
            } else {
                let v = vec4(x, a[ai.y + 1u + j], a[ai.z + 1u + j], a[ai.w + 1u + j]);
                lo += dot_rows(v, w4.x);
                hi += dot_rows(v, w4.y);
            }
        }
        var sbits = vec4<u32>(a[ai.x]);
        if (!decode) { sbits = vec4(sbits.x, a[ai.y], a[ai.z], a[ai.w]); }
        let sa = bitcast<vec4<f32>>(sbits);
        left = fma(vec4<f32>(lo), sa * scales[sw], left);
        right = fma(vec4<f32>(hi), sa * scales[sw + 1u], right);
    }
    put(row, col, left.x);
    put(row, col + 1u, right.x);
    if (!decode) {
        put(row + 1u, col, left.y);
        put(row + 1u, col + 1u, right.y);
        put(row + 2u, col, left.z);
        put(row + 2u, col + 1u, right.z);
        put(row + 3u, col, left.w);
        put(row + 3u, col + 1u, right.w);
    }
}


// Parallelize skinny decoder products over independently quantized K-groups.
// Reduce in the original FP32 order after exchanging exact integer sums.
var<workgroup> group_dots: array<vec2<i32>, 768>;

@compute @workgroup_size(8, 8)
fn skinny(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) id: vec3<u32>) {
    let row = wg.y;
    let tile = wg.x;
    let lane = id.x * 2u;
    let col = tile * 16u + lane;
    let groups = (p.k + 63u) / 64u;
    for (var g = id.y; g < groups; g += 8u) {
        let af = (row * groups + g) * 17u + 1u;
        let wf = (tile * groups + g) * 256u + lane;
        var lo = 0;
        var hi = 0;
        for (var q = 0u; q < 16u; q++) {
            let ww = pair(wf + q * 16u);
            let xx = a[af + q];
            lo += dot_i8(xx, ww.x);
            hi += dot_i8(xx, ww.y);
        }
        group_dots[g * 8u + id.x] = vec2(lo, hi);
    }
    workgroupBarrier();
    if (id.y != 0u || col >= p.n) { return; }
    var sum = vec2(0.0);
    for (var g = 0u; g < groups; g++) {
        let sw = (tile * groups + g) * 16u + lane;
        let sa = bitcast<f32>(a[(row * groups + g) * 17u]);
        sum = fma(vec2<f32>(group_dots[g * 8u + id.x]),
                  sa * vec2(scales[sw], scales[sw + 1u]), sum);
    }
    put(row, col, sum.x);
    put(row, col + 1u, sum.y);
}

// The 32 x 32 tile stages a K-group once for 1024 outputs. Each
// invocation reuses four activation quads across four output columns.
// W4 expands only inside this workgroup, not into a resident matrix.
var<workgroup> activations: array<u32, 528>;
var<workgroup> weights: array<vec4<u32>, 128>;

fn dot_cols(x: u32, y: vec4<u32>) -> vec4<i32> {
    return vec4(dot_i8(x, y.x), dot_i8(x, y.y),
                dot_i8(x, y.z), dot_i8(x, y.w));
}

@compute @workgroup_size(8, 8)
fn tiled(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) id: vec3<u32>) {
    let t = id.y * 8u + id.x;
    let row0 = wg.y * 32u;
    let col0 = wg.x * 32u;
    let rows = row0 + id.y * 4u + vec4(0u, 1u, 2u, 3u);
    let nc = id.x * 4u;
    let groups = (p.k + 63u) / 64u;
    let tiles = (p.n + 15u) / 16u;
    // Tails are zero-filled, never returned before barriers.
    var out0 = vec4(0.0);
    var out1 = vec4(0.0);
    var out2 = vec4(0.0);
    var out3 = vec4(0.0);
    for (var g = 0u; g < groups; g++) {
        for (var i = t; i < 512u; i += 64u) {
            let r = i / 16u;
            let q = i % 16u;
            var v = 0u;
            if (row0 + r < p.m) {
                v = a[((row0 + r) * groups + g) * 17u + 1u + q];
            }
            activations[q * 33u + r] = v;
        }
        for (var i = t; i < 128u; i += 64u) {
            let q = i / 8u;
            let c = (i % 8u) * 4u;
            let tile = wg.x * 2u + c / 16u;
            var v = vec4(0u);
            if (tile < tiles) {
                let index = ((tile * groups + g) * 16u + q) * 16u + (c % 16u);
                v = vec4(pair(index), pair(index + 2u));
            }
            weights[i] = v;
        }
        workgroupBarrier();
        var d0 = vec4(0);
        var d1 = vec4(0);
        var d2 = vec4(0);
        var d3 = vec4(0);
        for (var q = 0u; q < 16u; q++) {
            let k = q * 33u + id.y * 4u;
            let y = weights[q * 8u + id.x];
            d0 += dot_cols(activations[k], y);
            d1 += dot_cols(activations[k + 1u], y);
            d2 += dot_cols(activations[k + 2u], y);
            d3 += dot_cols(activations[k + 3u], y);
        }
        let tscale = wg.x * 2u + nc / 16u;
        if (tscale < tiles) {
            let s = (tscale * groups + g) * 16u + nc % 16u;
            let ws = vec4(scales[s], scales[s + 1u], scales[s + 2u], scales[s + 3u]);
            let ix = (min(rows, vec4(p.m - 1u)) * groups + g) * 17u;
            let sa = bitcast<vec4<f32>>(vec4(a[ix.x], a[ix.y], a[ix.z], a[ix.w]));
            out0 = fma(vec4<f32>(d0), sa.x * ws, out0);
            out1 = fma(vec4<f32>(d1), sa.y * ws, out1);
            out2 = fma(vec4<f32>(d2), sa.z * ws, out2);
            out3 = fma(vec4<f32>(d3), sa.w * ws, out3);
        }
        workgroupBarrier();
    }
    let c = col0 + nc;
    put(rows.x, c, out0.x);
    put(rows.x, c + 1u, out0.y);
    put(rows.x, c + 2u, out0.z);
    put(rows.x, c + 3u, out0.w);
    put(rows.y, c, out1.x);
    put(rows.y, c + 1u, out1.y);
    put(rows.y, c + 2u, out1.z);
    put(rows.y, c + 3u, out1.w);
    put(rows.z, c, out2.x);
    put(rows.z, c + 1u, out2.y);
    put(rows.z, c + 2u, out2.z);
    put(rows.z, c + 3u, out2.w);
    put(rows.w, c, out3.x);
    put(rows.w, c + 1u, out3.y);
    put(rows.w, c + 2u, out3.z);
    put(rows.w, c + 3u, out3.w);
}
