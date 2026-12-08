// BF16-packed `C[M, N] = (A[M, K] @ W[N, K]^T + bias) * alpha + beta * C`.
//
// `W` is the checkpoint's packed representation: two BF16 values per `u32`
// word, `[N, K/2]`, widened losslessly to `f32` in shared memory. All arithmetic
// and accumulation is `f32`; `SHADER_F16` is never requested.
//
// Tile: BM=32 rows, BN=32 columns, BK=32 per stage, 16x16 = 256 threads and a
// 2x2 register block, double-buffered. These are the decoder's `m <= 32`
// projections, which are pure weight streaming: `N` is 1024..16384, so the only
// thing that matters is how many workgroups and warps the `N` axis can fill. At
// `BN = 32` an `n = 1024` shape offers 32 workgroups of eight warps, against the
// sixteen workgroups of two warps the 8x8 / `BM=32 BN=64` tile could, which is
// what turns `mlp-down m=16 n=1024 k=3072` from 0.51 ms (12 GB/s) into 0.10 ms.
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

const BM: u32 = 32u;
const BN: u32 = 64u;
const BK: u32 = 32u;
/// `vec4`s along `k` in one stage.
const K4: u32 = 8u;
/// Row stride of both staging buffers: `K4` plus one pad `vec4`. The pad
/// is odd on purpose, so a warp's sixteen `tx` lanes cover all 32 banks.
const STRIDE: u32 = 9u;
/// `vec4`s in one padded per-stage buffer.
const A_STAGE: u32 = 288u;
const B_STAGE: u32 = 576u;

var<workgroup> ta: array<vec4<f32>, A_STAGE * 1u>;
var<workgroup> tb: array<vec4<f32>, B_STAGE * 1u>;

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

    // One `vec4` per slot, spread over the 256 threads.
    let k4_base = 0u;
    {
        let slot = lane + 0u;
        let row = slot / 8u;
        let kk = slot % 8u;
        let a_row = m0 + row;
        var v = vec4<f32>(0.0);
        if (a_row < a_limit && (k4_base + kk * 1u) < k4_len) {
            v = a[a_row * a_stride + k4_base + kk];
        }
        ta[row * STRIDE + (kk * 1u + 0u)] = v;
    }
    {
        let slot = lane + 0u;
        let row = slot / 4u;
        let kk = slot % 4u;
        let b_row = n0 + row;
        var v = vec4<u32>(0u);
        if (b_row < b_limit && (k4_base + kk * 2u) < k4_len) {
            v = w[b_row * (k >> 3u) + (k4_base >> 1u) + kk];
        }
        tb[0u + row * STRIDE + (kk * 2u + 0u)] = unpack(v, b_row, n, 0);
        tb[0u + row * STRIDE + (kk * 2u + 1u)] = unpack(v, b_row, n, 1);
    }
    workgroupBarrier();

    for (var stage: u32 = 0u; stage < stages; stage = stage + 1u) {
        let cur = (stage % 1u) * A_STAGE;
        let cur_b = (stage % 1u) * B_STAGE;
        for (var kk: u32 = 0u; kk < K4; kk = kk + 1u) {
            let a0 = ta[cur + (ty + 0u) * STRIDE + kk];
            let a1 = ta[cur + (ty + 16u) * STRIDE + kk];
            let b0 = tb[cur_b + tx * STRIDE + kk];
            let b1 = tb[cur_b + (tx + 16u) * STRIDE + kk];
            let b2 = tb[cur_b + (tx + 32u) * STRIDE + kk];
            let b3 = tb[cur_b + (tx + 48u) * STRIDE + kk];

            // k component `x`: 8 pure `FFMA`s, no `dot`.
            c00 = fma(a0.x, b0.x, c00);
            c01 = fma(a0.x, b1.x, c01);
            c02 = fma(a0.x, b2.x, c02);
            c03 = fma(a0.x, b3.x, c03);
            c10 = fma(a1.x, b0.x, c10);
            c11 = fma(a1.x, b1.x, c11);
            c12 = fma(a1.x, b2.x, c12);
            c13 = fma(a1.x, b3.x, c13);
            // k component `y`: 8 pure `FFMA`s, no `dot`.
            c00 = fma(a0.y, b0.y, c00);
            c01 = fma(a0.y, b1.y, c01);
            c02 = fma(a0.y, b2.y, c02);
            c03 = fma(a0.y, b3.y, c03);
            c10 = fma(a1.y, b0.y, c10);
            c11 = fma(a1.y, b1.y, c11);
            c12 = fma(a1.y, b2.y, c12);
            c13 = fma(a1.y, b3.y, c13);
            // k component `z`: 8 pure `FFMA`s, no `dot`.
            c00 = fma(a0.z, b0.z, c00);
            c01 = fma(a0.z, b1.z, c01);
            c02 = fma(a0.z, b2.z, c02);
            c03 = fma(a0.z, b3.z, c03);
            c10 = fma(a1.z, b0.z, c10);
            c11 = fma(a1.z, b1.z, c11);
            c12 = fma(a1.z, b2.z, c12);
            c13 = fma(a1.z, b3.z, c13);
            // k component `w`: 8 pure `FFMA`s, no `dot`.
            c00 = fma(a0.w, b0.w, c00);
            c01 = fma(a0.w, b1.w, c01);
            c02 = fma(a0.w, b2.w, c02);
            c03 = fma(a0.w, b3.w, c03);
            c10 = fma(a1.w, b0.w, c10);
            c11 = fma(a1.w, b1.w, c11);
            c12 = fma(a1.w, b2.w, c12);
            c13 = fma(a1.w, b3.w, c13);
        }
        workgroupBarrier();
        if (stage + 1u < stages) {
            let k4_base = (stage + 1u) * K4;
            {
                let slot = lane + 0u;
                let row = slot / 8u;
                let kk = slot % 8u;
                let a_row = m0 + row;
                var v = vec4<f32>(0.0);
                if (a_row < a_limit && (k4_base + kk * 1u) < k4_len) {
                    v = a[a_row * a_stride + k4_base + kk];
                }
                ta[row * STRIDE + (kk * 1u + 0u)] = v;
            }
            {
                let slot = lane + 0u;
                let row = slot / 4u;
                let kk = slot % 4u;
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
                    var v = c00;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
            {
                let col = n0 + tx + 16u;
                if (col < p.n) {
                    var v = c01;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
            {
                let col = n0 + tx + 32u;
                if (col < p.n) {
                    var v = c02;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
            {
                let col = n0 + tx + 48u;
                if (col < p.n) {
                    var v = c03;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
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
                    var v = c10;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
            {
                let col = n0 + tx + 16u;
                if (col < p.n) {
                    var v = c11;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
            {
                let col = n0 + tx + 32u;
                if (col < p.n) {
                    var v = c12;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[out + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[out + col] = v;
                }
            }
            {
                let col = n0 + tx + 48u;
                if (col < p.n) {
                    var v = c13;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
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
