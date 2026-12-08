// BF16-packed `C[M, N] = alpha * A[M, K] @ W[N, K]^T + bias + beta * C`.
//
// `W` is the checkpoint's packed representation: two BF16 values per `u32`
// word, `[N, K/2]`, widened losslessly to `f32` in shared memory. All arithmetic
// and accumulation is `f32`; `SHADER_F16` is never requested.
//
// Tile: BM=128 rows, BN=64 columns, BK=16 per stage, 16x16 = 256 threads and an
// 8x4 register block of **named** scalars — naga lowers an accumulator array
// behind a loop index to local memory, which costs an order of magnitude.
//
// `BN = 64` rather than 128 is the measured winner: the smaller tile halves the
// shared-memory footprint so two workgroups stay resident, and that latency
// hiding is worth more than the bigger tile's better multiply-adds-per-load
// ratio (128x128 measured 4.54 ms against 3.49 ms at `m=1500 n=4608 k=768`).
// Thirty-two accumulators is likewise the ceiling — 8x6 (48 accumulators) costs
// 4.04 ms and 8x8 (64) costs 6.22 ms.
//
// Both staging buffers are `vec4<f32>` with a one-`vec4` row pad (`STRIDE`),
// which is odd, so a warp's sixteen `tx` lanes cover all thirty-two banks
// exactly once and every shared read is a conflict-free `LDS.128`. The inner
// product is `fma(a.x, b.x, c)` on those `vec4` components, never `dot(a, b)`:
// `dot` lowers to `FMUL + 3x FFMA + FADD`, so a fifth of the issue slots buy
// nothing.
struct GemmParams {
    m: u32,
    n: u32,
    k: u32,
    flags: u32,
    alpha: f32,
    beta: f32,
    _p0: f32,
    _p1: f32,
};

@group(0) @binding(0) var<uniform> p: GemmParams;
@group(0) @binding(1) var<storage, read> a: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> c: array<f32>;

/// Low half of a packed BF16 pair, widened losslessly to f32.
fn lo(word: u32) -> f32 { return bitcast<f32>(word << 16u); }
/// High half of a packed BF16 pair.
fn hi(word: u32) -> f32 { return bitcast<f32>(word & 0xFFFF0000u); }


/// Abramowitz & Stegun 7.1.26, |error| < 1.5e-7 against `libm::erff`.
fn erf(x: f32) -> f32 {
    let sign = select(-1.0, 1.0, x >= 0.0);
    let ax = abs(x);
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t;
    return sign * (1.0 - poly * exp(-ax * ax));
}

/// The exact (`erf`-based) GELU the alignment head applies after its dilated
/// convolutions.
fn gelu(v: f32) -> f32 {
    return 0.5 * v * (1.0 + erf(v * 0.70710678118654752));
}

/// SiLU, fused into the epilogue so the subsampler's pointwise projection does
/// not need a second pass over its `[time * freq, channels]` output.
fn silu(v: f32) -> f32 {
    return v / (1.0 + exp(-v));
}

const BM: u32 = 128u;
const BN: u32 = 64u;
const BK: u32 = 16u;
/// `vec4`s along `k` in one stage.
const K4: u32 = 4u;
/// Row stride of both staging buffers: `K4` plus one pad `vec4`. The pad
/// is odd on purpose, so a warp's sixteen `tx` lanes cover all 32 banks.
const STRIDE: u32 = 5u;
/// `vec4`s in one padded per-stage buffer.
const A_STAGE: u32 = 640u;
const B_STAGE: u32 = 320u;

var<workgroup> ta: array<vec4<f32>, A_STAGE * 2u>;
var<workgroup> tb: array<vec4<f32>, B_STAGE * 2u>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let m = p.m;
    let n = p.n;
    let k = p.k;
    if (m == 0u || n == 0u || k == 0u) { return; }
    let tx = lid.x;
    let ty = lid.y;
    let lane = ty * 16u + tx;
    let m0 = wid.y * BM;
    let n0 = wid.x * BN;
    let stages = (k + BK - 1u) / BK;
    let k4_len = k >> 2u;
    let a_limit = m;
    let b_limit = n;
    let a_stride = k4_len;
    let b_stride = k4_len;
    var c00: f32 = 0.0;
    var c01: f32 = 0.0;
    var c02: f32 = 0.0;
    var c03: f32 = 0.0;
    var c10: f32 = 0.0;
    var c11: f32 = 0.0;
    var c12: f32 = 0.0;
    var c13: f32 = 0.0;
    var c20: f32 = 0.0;
    var c21: f32 = 0.0;
    var c22: f32 = 0.0;
    var c23: f32 = 0.0;
    var c30: f32 = 0.0;
    var c31: f32 = 0.0;
    var c32: f32 = 0.0;
    var c33: f32 = 0.0;
    var c40: f32 = 0.0;
    var c41: f32 = 0.0;
    var c42: f32 = 0.0;
    var c43: f32 = 0.0;
    var c50: f32 = 0.0;
    var c51: f32 = 0.0;
    var c52: f32 = 0.0;
    var c53: f32 = 0.0;
    var c60: f32 = 0.0;
    var c61: f32 = 0.0;
    var c62: f32 = 0.0;
    var c63: f32 = 0.0;
    var c70: f32 = 0.0;
    var c71: f32 = 0.0;
    var c72: f32 = 0.0;
    var c73: f32 = 0.0;

    // One `vec4` per slot, spread over the 256 threads.
    let k4_base = 0u;
    {
        let slot = lane + 0u;
        let row = slot / 4u;
        let kk = slot % 4u;
        let a_row = m0 + row;
        var v = vec4<f32>(0.0);
        if (a_row < a_limit && (k4_base + kk * 1u) < k4_len) {
            v = a[a_row * a_stride + k4_base + kk];
        }
        ta[row * STRIDE + (kk * 1u + 0u)] = v;
    }
    {
        let slot = lane + 256u;
        let row = slot / 4u;
        let kk = slot % 4u;
        let a_row = m0 + row;
        var v = vec4<f32>(0.0);
        if (a_row < a_limit && (k4_base + kk * 1u) < k4_len) {
            v = a[a_row * a_stride + k4_base + kk];
        }
        ta[row * STRIDE + (kk * 1u + 0u)] = v;
    }
    {
        let slot = lane + 0u;
        if (slot < 128u) {
            let row = slot / 2u;
            let kk = slot % 2u;
            let b_row = n0 + row;
            var v = vec4<u32>(0u);
            if (b_row < b_limit && (k4_base + kk * 2u) < k4_len) {
                v = w[b_row * (k >> 3u) + (k4_base >> 1u) + kk];
            }
            tb[0u + row * STRIDE + (kk * 2u + 0u)] = unpack(v, b_row, n, 0);
            tb[0u + row * STRIDE + (kk * 2u + 1u)] = unpack(v, b_row, n, 1);
        }
    }
    workgroupBarrier();

    for (var stage: u32 = 0u; stage < stages; stage = stage + 1u) {
        let cur = (stage % 2u) * A_STAGE;
        let cur_b = (stage % 2u) * B_STAGE;
        // Fetch the next stage before computing this one so the global
        // loads are in flight while the FMAs run.
        let nxt = ((stage + 1u) % 2u) * A_STAGE;
        let nxt_b = ((stage + 1u) % 2u) * B_STAGE;
        if (stage + 1u < stages) {
            let k4_base = (stage + 1u) * K4;
            {
                let slot = lane + 0u;
                let row = slot / 4u;
                let kk = slot % 4u;
                let a_row = m0 + row;
                var v = vec4<f32>(0.0);
                if (a_row < a_limit && (k4_base + kk * 1u) < k4_len) {
                    v = a[a_row * a_stride + k4_base + kk];
                }
                ta[nxt + row * STRIDE + (kk * 1u + 0u)] = v;
            }
            {
                let slot = lane + 256u;
                let row = slot / 4u;
                let kk = slot % 4u;
                let a_row = m0 + row;
                var v = vec4<f32>(0.0);
                if (a_row < a_limit && (k4_base + kk * 1u) < k4_len) {
                    v = a[a_row * a_stride + k4_base + kk];
                }
                ta[nxt + row * STRIDE + (kk * 1u + 0u)] = v;
            }
            {
                let slot = lane + 0u;
                if (slot < 128u) {
                    let row = slot / 2u;
                    let kk = slot % 2u;
                    let b_row = n0 + row;
                    var v = vec4<u32>(0u);
                    if (b_row < b_limit && (k4_base + kk * 2u) < k4_len) {
                        v = w[b_row * (k >> 3u) + (k4_base >> 1u) + kk];
                    }
                    tb[nxt_b + row * STRIDE + (kk * 2u + 0u)] = unpack(v, b_row, n, 0);
                    tb[nxt_b + row * STRIDE + (kk * 2u + 1u)] = unpack(v, b_row, n, 1);
                }
            }
        }

        for (var kk: u32 = 0u; kk < K4; kk = kk + 1u) {
            let a0 = ta[cur + (ty + 0u) * STRIDE + kk];
            let a1 = ta[cur + (ty + 16u) * STRIDE + kk];
            let a2 = ta[cur + (ty + 32u) * STRIDE + kk];
            let a3 = ta[cur + (ty + 48u) * STRIDE + kk];
            let a4 = ta[cur + (ty + 64u) * STRIDE + kk];
            let a5 = ta[cur + (ty + 80u) * STRIDE + kk];
            let a6 = ta[cur + (ty + 96u) * STRIDE + kk];
            let a7 = ta[cur + (ty + 112u) * STRIDE + kk];
            let b0 = tb[cur_b + tx * STRIDE + kk];
            let b1 = tb[cur_b + (tx + 16u) * STRIDE + kk];
            let b2 = tb[cur_b + (tx + 32u) * STRIDE + kk];
            let b3 = tb[cur_b + (tx + 48u) * STRIDE + kk];

            // k component `x`: 32 pure `FFMA`s, no `dot`.
            c00 = fma(a0.x, b0.x, c00);
            c01 = fma(a0.x, b1.x, c01);
            c02 = fma(a0.x, b2.x, c02);
            c03 = fma(a0.x, b3.x, c03);
            c10 = fma(a1.x, b0.x, c10);
            c11 = fma(a1.x, b1.x, c11);
            c12 = fma(a1.x, b2.x, c12);
            c13 = fma(a1.x, b3.x, c13);
            c20 = fma(a2.x, b0.x, c20);
            c21 = fma(a2.x, b1.x, c21);
            c22 = fma(a2.x, b2.x, c22);
            c23 = fma(a2.x, b3.x, c23);
            c30 = fma(a3.x, b0.x, c30);
            c31 = fma(a3.x, b1.x, c31);
            c32 = fma(a3.x, b2.x, c32);
            c33 = fma(a3.x, b3.x, c33);
            c40 = fma(a4.x, b0.x, c40);
            c41 = fma(a4.x, b1.x, c41);
            c42 = fma(a4.x, b2.x, c42);
            c43 = fma(a4.x, b3.x, c43);
            c50 = fma(a5.x, b0.x, c50);
            c51 = fma(a5.x, b1.x, c51);
            c52 = fma(a5.x, b2.x, c52);
            c53 = fma(a5.x, b3.x, c53);
            c60 = fma(a6.x, b0.x, c60);
            c61 = fma(a6.x, b1.x, c61);
            c62 = fma(a6.x, b2.x, c62);
            c63 = fma(a6.x, b3.x, c63);
            c70 = fma(a7.x, b0.x, c70);
            c71 = fma(a7.x, b1.x, c71);
            c72 = fma(a7.x, b2.x, c72);
            c73 = fma(a7.x, b3.x, c73);
            // k component `y`: 32 pure `FFMA`s, no `dot`.
            c00 = fma(a0.y, b0.y, c00);
            c01 = fma(a0.y, b1.y, c01);
            c02 = fma(a0.y, b2.y, c02);
            c03 = fma(a0.y, b3.y, c03);
            c10 = fma(a1.y, b0.y, c10);
            c11 = fma(a1.y, b1.y, c11);
            c12 = fma(a1.y, b2.y, c12);
            c13 = fma(a1.y, b3.y, c13);
            c20 = fma(a2.y, b0.y, c20);
            c21 = fma(a2.y, b1.y, c21);
            c22 = fma(a2.y, b2.y, c22);
            c23 = fma(a2.y, b3.y, c23);
            c30 = fma(a3.y, b0.y, c30);
            c31 = fma(a3.y, b1.y, c31);
            c32 = fma(a3.y, b2.y, c32);
            c33 = fma(a3.y, b3.y, c33);
            c40 = fma(a4.y, b0.y, c40);
            c41 = fma(a4.y, b1.y, c41);
            c42 = fma(a4.y, b2.y, c42);
            c43 = fma(a4.y, b3.y, c43);
            c50 = fma(a5.y, b0.y, c50);
            c51 = fma(a5.y, b1.y, c51);
            c52 = fma(a5.y, b2.y, c52);
            c53 = fma(a5.y, b3.y, c53);
            c60 = fma(a6.y, b0.y, c60);
            c61 = fma(a6.y, b1.y, c61);
            c62 = fma(a6.y, b2.y, c62);
            c63 = fma(a6.y, b3.y, c63);
            c70 = fma(a7.y, b0.y, c70);
            c71 = fma(a7.y, b1.y, c71);
            c72 = fma(a7.y, b2.y, c72);
            c73 = fma(a7.y, b3.y, c73);
            // k component `z`: 32 pure `FFMA`s, no `dot`.
            c00 = fma(a0.z, b0.z, c00);
            c01 = fma(a0.z, b1.z, c01);
            c02 = fma(a0.z, b2.z, c02);
            c03 = fma(a0.z, b3.z, c03);
            c10 = fma(a1.z, b0.z, c10);
            c11 = fma(a1.z, b1.z, c11);
            c12 = fma(a1.z, b2.z, c12);
            c13 = fma(a1.z, b3.z, c13);
            c20 = fma(a2.z, b0.z, c20);
            c21 = fma(a2.z, b1.z, c21);
            c22 = fma(a2.z, b2.z, c22);
            c23 = fma(a2.z, b3.z, c23);
            c30 = fma(a3.z, b0.z, c30);
            c31 = fma(a3.z, b1.z, c31);
            c32 = fma(a3.z, b2.z, c32);
            c33 = fma(a3.z, b3.z, c33);
            c40 = fma(a4.z, b0.z, c40);
            c41 = fma(a4.z, b1.z, c41);
            c42 = fma(a4.z, b2.z, c42);
            c43 = fma(a4.z, b3.z, c43);
            c50 = fma(a5.z, b0.z, c50);
            c51 = fma(a5.z, b1.z, c51);
            c52 = fma(a5.z, b2.z, c52);
            c53 = fma(a5.z, b3.z, c53);
            c60 = fma(a6.z, b0.z, c60);
            c61 = fma(a6.z, b1.z, c61);
            c62 = fma(a6.z, b2.z, c62);
            c63 = fma(a6.z, b3.z, c63);
            c70 = fma(a7.z, b0.z, c70);
            c71 = fma(a7.z, b1.z, c71);
            c72 = fma(a7.z, b2.z, c72);
            c73 = fma(a7.z, b3.z, c73);
            // k component `w`: 32 pure `FFMA`s, no `dot`.
            c00 = fma(a0.w, b0.w, c00);
            c01 = fma(a0.w, b1.w, c01);
            c02 = fma(a0.w, b2.w, c02);
            c03 = fma(a0.w, b3.w, c03);
            c10 = fma(a1.w, b0.w, c10);
            c11 = fma(a1.w, b1.w, c11);
            c12 = fma(a1.w, b2.w, c12);
            c13 = fma(a1.w, b3.w, c13);
            c20 = fma(a2.w, b0.w, c20);
            c21 = fma(a2.w, b1.w, c21);
            c22 = fma(a2.w, b2.w, c22);
            c23 = fma(a2.w, b3.w, c23);
            c30 = fma(a3.w, b0.w, c30);
            c31 = fma(a3.w, b1.w, c31);
            c32 = fma(a3.w, b2.w, c32);
            c33 = fma(a3.w, b3.w, c33);
            c40 = fma(a4.w, b0.w, c40);
            c41 = fma(a4.w, b1.w, c41);
            c42 = fma(a4.w, b2.w, c42);
            c43 = fma(a4.w, b3.w, c43);
            c50 = fma(a5.w, b0.w, c50);
            c51 = fma(a5.w, b1.w, c51);
            c52 = fma(a5.w, b2.w, c52);
            c53 = fma(a5.w, b3.w, c53);
            c60 = fma(a6.w, b0.w, c60);
            c61 = fma(a6.w, b1.w, c61);
            c62 = fma(a6.w, b2.w, c62);
            c63 = fma(a6.w, b3.w, c63);
            c70 = fma(a7.w, b0.w, c70);
            c71 = fma(a7.w, b1.w, c71);
            c72 = fma(a7.w, b2.w, c72);
            c73 = fma(a7.w, b3.w, c73);
        }
        workgroupBarrier();
    }

    let has_bias = (p.flags & 1u) != 0u;
    let gelu_after = (p.flags & 2u) != 0u;
    let silu_after = (p.flags & 4u) != 0u;
    let alpha = p.alpha;
    let beta = p.beta;
    {
        let row = m0 + ty + 0u;
        if (row < p.m) {
            let out = row * p.n;
            {
                let col = n0 + tx + 0u;
                if (col < p.n) {
                    var v = c00 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
            {
                let col = n0 + tx + 16u;
                if (col < p.n) {
                    var v = c01 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
            {
                let col = n0 + tx + 32u;
                if (col < p.n) {
                    var v = c02 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
            {
                let col = n0 + tx + 48u;
                if (col < p.n) {
                    var v = c03 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
        }
    }
    {
        let row = m0 + ty + 16u;
        if (row < p.m) {
            let out = row * p.n;
            {
                let col = n0 + tx + 0u;
                if (col < p.n) {
                    var v = c10 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
            {
                let col = n0 + tx + 16u;
                if (col < p.n) {
                    var v = c11 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
            {
                let col = n0 + tx + 32u;
                if (col < p.n) {
                    var v = c12 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
            {
                let col = n0 + tx + 48u;
                if (col < p.n) {
                    var v = c13 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
        }
    }
    {
        let row = m0 + ty + 32u;
        if (row < p.m) {
            let out = row * p.n;
            {
                let col = n0 + tx + 0u;
                if (col < p.n) {
                    var v = c20 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
            {
                let col = n0 + tx + 16u;
                if (col < p.n) {
                    var v = c21 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
            {
                let col = n0 + tx + 32u;
                if (col < p.n) {
                    var v = c22 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
            {
                let col = n0 + tx + 48u;
                if (col < p.n) {
                    var v = c23 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
        }
    }
    {
        let row = m0 + ty + 48u;
        if (row < p.m) {
            let out = row * p.n;
            {
                let col = n0 + tx + 0u;
                if (col < p.n) {
                    var v = c30 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
            {
                let col = n0 + tx + 16u;
                if (col < p.n) {
                    var v = c31 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
            {
                let col = n0 + tx + 32u;
                if (col < p.n) {
                    var v = c32 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
            {
                let col = n0 + tx + 48u;
                if (col < p.n) {
                    var v = c33 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
        }
    }
    {
        let row = m0 + ty + 64u;
        if (row < p.m) {
            let out = row * p.n;
            {
                let col = n0 + tx + 0u;
                if (col < p.n) {
                    var v = c40 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
            {
                let col = n0 + tx + 16u;
                if (col < p.n) {
                    var v = c41 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
            {
                let col = n0 + tx + 32u;
                if (col < p.n) {
                    var v = c42 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
            {
                let col = n0 + tx + 48u;
                if (col < p.n) {
                    var v = c43 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
        }
    }
    {
        let row = m0 + ty + 80u;
        if (row < p.m) {
            let out = row * p.n;
            {
                let col = n0 + tx + 0u;
                if (col < p.n) {
                    var v = c50 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
            {
                let col = n0 + tx + 16u;
                if (col < p.n) {
                    var v = c51 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
            {
                let col = n0 + tx + 32u;
                if (col < p.n) {
                    var v = c52 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
            {
                let col = n0 + tx + 48u;
                if (col < p.n) {
                    var v = c53 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
        }
    }
    {
        let row = m0 + ty + 96u;
        if (row < p.m) {
            let out = row * p.n;
            {
                let col = n0 + tx + 0u;
                if (col < p.n) {
                    var v = c60 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
            {
                let col = n0 + tx + 16u;
                if (col < p.n) {
                    var v = c61 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
            {
                let col = n0 + tx + 32u;
                if (col < p.n) {
                    var v = c62 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
            {
                let col = n0 + tx + 48u;
                if (col < p.n) {
                    var v = c63 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
        }
    }
    {
        let row = m0 + ty + 112u;
        if (row < p.m) {
            let out = row * p.n;
            {
                let col = n0 + tx + 0u;
                if (col < p.n) {
                    var v = c70 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
            {
                let col = n0 + tx + 16u;
                if (col < p.n) {
                    var v = c71 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
            {
                let col = n0 + tx + 32u;
                if (col < p.n) {
                    var v = c72 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
            {
                let col = n0 + tx + 48u;
                if (col < p.n) {
                    var v = c73 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
        }
    }
}

/// Widens half of one packed `vec4<u32>` to `f32`: four of the eight BF16
/// values it holds.
///
/// A row past `n` is zeroed here rather than by the caller, so a column tile
/// that runs off the end adds nothing instead of reusing a stale weight.
fn unpack(packed: vec4<u32>, row: u32, n: u32, half: u32) -> vec4<f32> {
    if (row >= n) { return vec4<f32>(0.0); }
    if (half == 0u) {
        return vec4<f32>(lo(packed.x), hi(packed.x), lo(packed.y), hi(packed.y));
    }
    return vec4<f32>(lo(packed.z), hi(packed.z), lo(packed.w), hi(packed.w));
}
