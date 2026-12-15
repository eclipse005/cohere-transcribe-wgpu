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

fn dot_rows(v: vec4<u32>, b: u32) -> vec4<i32> {
    return vec4(dot4I8Packed(v.x, b), dot4I8Packed(v.y, b),
                dot4I8Packed(v.z, b), dot4I8Packed(v.w, b));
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
                lo.x += dot4I8Packed(x, w4.x);
                hi.x += dot4I8Packed(x, w4.y);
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
