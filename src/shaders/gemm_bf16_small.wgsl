// Small-`M` BF16 GEMM: `C[M, N] = (A[M, K] @ W[N, K]^T + bias) * alpha + beta * C`.
//
// Same arithmetic and packed-BF16 widening as the 128x128 tile, shaped for the
// shapes the big tile wastes: decoder prefill (`M = 6`), short audio chunks and
// the alignment heads. Tile: BM=32 rows, BN=64 columns, BK=16, 8x8 = 64 threads,
// 4x8 register block per thread. Dispatch `(ceil(N/64), ceil(M/32), 1)`.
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
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<u32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> c: array<f32>;

/// Low half of a packed BF16 pair, widened losslessly to f32.
fn lo(word: u32) -> f32 { return bitcast<f32>(word << 16u); }
/// High half of a packed BF16 pair.
fn hi(word: u32) -> f32 { return bitcast<f32>(word & 0xFFFF0000u); }


const BM: u32 = 32u;
const BN: u32 = 64u;
const BK: u32 = 16u;
const SROW: u32 = 33u;
const SCOL: u32 = 65u;

var<workgroup> ta: array<f32, 528>;
var<workgroup> tb: array<f32, 1040>;

@compute @workgroup_size(8, 8, 1)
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
    let m0 = wid.y * BM;
    let n0 = wid.x * BN;
    let lane = ty * 8u + tx;
    let a_row = lane >> 1u;
    let a_slot = (lane & 1u) * 8u;
    // Each thread stages one whole `W` row (16 BF16 values = 8 packed words).
    let w_row = lane;
    let half_k = k >> 1u;
    var c00: f32 = 0.0;
    var c01: f32 = 0.0;
    var c02: f32 = 0.0;
    var c03: f32 = 0.0;
    var c04: f32 = 0.0;
    var c05: f32 = 0.0;
    var c06: f32 = 0.0;
    var c07: f32 = 0.0;
    var c10: f32 = 0.0;
    var c11: f32 = 0.0;
    var c12: f32 = 0.0;
    var c13: f32 = 0.0;
    var c14: f32 = 0.0;
    var c15: f32 = 0.0;
    var c16: f32 = 0.0;
    var c17: f32 = 0.0;
    var c20: f32 = 0.0;
    var c21: f32 = 0.0;
    var c22: f32 = 0.0;
    var c23: f32 = 0.0;
    var c24: f32 = 0.0;
    var c25: f32 = 0.0;
    var c26: f32 = 0.0;
    var c27: f32 = 0.0;
    var c30: f32 = 0.0;
    var c31: f32 = 0.0;
    var c32: f32 = 0.0;
    var c33: f32 = 0.0;
    var c34: f32 = 0.0;
    var c35: f32 = 0.0;
    var c36: f32 = 0.0;
    var c37: f32 = 0.0;

    var k0: u32 = 0u;
    loop {
        if (k0 >= k) { break; }
        {
            let grow = m0 + a_row;
            if (grow < m) {
                ta[(a_slot + 0u) * SROW + a_row] = select(0.0, a[grow * k + (k0 + a_slot + 0u)], k0 + a_slot + 0u < k);
                ta[(a_slot + 1u) * SROW + a_row] = select(0.0, a[grow * k + (k0 + a_slot + 1u)], k0 + a_slot + 1u < k);
                ta[(a_slot + 2u) * SROW + a_row] = select(0.0, a[grow * k + (k0 + a_slot + 2u)], k0 + a_slot + 2u < k);
                ta[(a_slot + 3u) * SROW + a_row] = select(0.0, a[grow * k + (k0 + a_slot + 3u)], k0 + a_slot + 3u < k);
                ta[(a_slot + 4u) * SROW + a_row] = select(0.0, a[grow * k + (k0 + a_slot + 4u)], k0 + a_slot + 4u < k);
                ta[(a_slot + 5u) * SROW + a_row] = select(0.0, a[grow * k + (k0 + a_slot + 5u)], k0 + a_slot + 5u < k);
                ta[(a_slot + 6u) * SROW + a_row] = select(0.0, a[grow * k + (k0 + a_slot + 6u)], k0 + a_slot + 6u < k);
                ta[(a_slot + 7u) * SROW + a_row] = select(0.0, a[grow * k + (k0 + a_slot + 7u)], k0 + a_slot + 7u < k);
            } else {
                ta[(a_slot + 0u) * SROW + a_row] = 0.0;
                ta[(a_slot + 1u) * SROW + a_row] = 0.0;
                ta[(a_slot + 2u) * SROW + a_row] = 0.0;
                ta[(a_slot + 3u) * SROW + a_row] = 0.0;
                ta[(a_slot + 4u) * SROW + a_row] = 0.0;
                ta[(a_slot + 5u) * SROW + a_row] = 0.0;
                ta[(a_slot + 6u) * SROW + a_row] = 0.0;
                ta[(a_slot + 7u) * SROW + a_row] = 0.0;
            }
            let wcol = n0 + w_row;
            if (wcol < n) {
                let wi0 = k0 + 0u;
                if (wi0 + 2u <= k) {
                    let pw = w[wcol * half_k + (wi0 >> 1u)];
                    tb[0u * SCOL + w_row] = lo(pw);
                    tb[1u * SCOL + w_row] = hi(pw);
                } else {
                    tb[0u * SCOL + w_row] = select(0.0, lo(w[wcol * half_k + (wi0 >> 1u)]), wi0 < k);
                    tb[1u * SCOL + w_row] = 0.0;
                }
                let wi1 = k0 + 2u;
                if (wi1 + 2u <= k) {
                    let pw = w[wcol * half_k + (wi1 >> 1u)];
                    tb[2u * SCOL + w_row] = lo(pw);
                    tb[3u * SCOL + w_row] = hi(pw);
                } else {
                    tb[2u * SCOL + w_row] = select(0.0, lo(w[wcol * half_k + (wi1 >> 1u)]), wi1 < k);
                    tb[3u * SCOL + w_row] = 0.0;
                }
                let wi2 = k0 + 4u;
                if (wi2 + 2u <= k) {
                    let pw = w[wcol * half_k + (wi2 >> 1u)];
                    tb[4u * SCOL + w_row] = lo(pw);
                    tb[5u * SCOL + w_row] = hi(pw);
                } else {
                    tb[4u * SCOL + w_row] = select(0.0, lo(w[wcol * half_k + (wi2 >> 1u)]), wi2 < k);
                    tb[5u * SCOL + w_row] = 0.0;
                }
                let wi3 = k0 + 6u;
                if (wi3 + 2u <= k) {
                    let pw = w[wcol * half_k + (wi3 >> 1u)];
                    tb[6u * SCOL + w_row] = lo(pw);
                    tb[7u * SCOL + w_row] = hi(pw);
                } else {
                    tb[6u * SCOL + w_row] = select(0.0, lo(w[wcol * half_k + (wi3 >> 1u)]), wi3 < k);
                    tb[7u * SCOL + w_row] = 0.0;
                }
                let wi4 = k0 + 8u;
                if (wi4 + 2u <= k) {
                    let pw = w[wcol * half_k + (wi4 >> 1u)];
                    tb[8u * SCOL + w_row] = lo(pw);
                    tb[9u * SCOL + w_row] = hi(pw);
                } else {
                    tb[8u * SCOL + w_row] = select(0.0, lo(w[wcol * half_k + (wi4 >> 1u)]), wi4 < k);
                    tb[9u * SCOL + w_row] = 0.0;
                }
                let wi5 = k0 + 10u;
                if (wi5 + 2u <= k) {
                    let pw = w[wcol * half_k + (wi5 >> 1u)];
                    tb[10u * SCOL + w_row] = lo(pw);
                    tb[11u * SCOL + w_row] = hi(pw);
                } else {
                    tb[10u * SCOL + w_row] = select(0.0, lo(w[wcol * half_k + (wi5 >> 1u)]), wi5 < k);
                    tb[11u * SCOL + w_row] = 0.0;
                }
                let wi6 = k0 + 12u;
                if (wi6 + 2u <= k) {
                    let pw = w[wcol * half_k + (wi6 >> 1u)];
                    tb[12u * SCOL + w_row] = lo(pw);
                    tb[13u * SCOL + w_row] = hi(pw);
                } else {
                    tb[12u * SCOL + w_row] = select(0.0, lo(w[wcol * half_k + (wi6 >> 1u)]), wi6 < k);
                    tb[13u * SCOL + w_row] = 0.0;
                }
                let wi7 = k0 + 14u;
                if (wi7 + 2u <= k) {
                    let pw = w[wcol * half_k + (wi7 >> 1u)];
                    tb[14u * SCOL + w_row] = lo(pw);
                    tb[15u * SCOL + w_row] = hi(pw);
                } else {
                    tb[14u * SCOL + w_row] = select(0.0, lo(w[wcol * half_k + (wi7 >> 1u)]), wi7 < k);
                    tb[15u * SCOL + w_row] = 0.0;
                }
            } else {
                tb[0u * SCOL + w_row] = 0.0;
                tb[1u * SCOL + w_row] = 0.0;
                tb[2u * SCOL + w_row] = 0.0;
                tb[3u * SCOL + w_row] = 0.0;
                tb[4u * SCOL + w_row] = 0.0;
                tb[5u * SCOL + w_row] = 0.0;
                tb[6u * SCOL + w_row] = 0.0;
                tb[7u * SCOL + w_row] = 0.0;
                tb[8u * SCOL + w_row] = 0.0;
                tb[9u * SCOL + w_row] = 0.0;
                tb[10u * SCOL + w_row] = 0.0;
                tb[11u * SCOL + w_row] = 0.0;
                tb[12u * SCOL + w_row] = 0.0;
                tb[13u * SCOL + w_row] = 0.0;
                tb[14u * SCOL + w_row] = 0.0;
                tb[15u * SCOL + w_row] = 0.0;
            }
        }
        workgroupBarrier();
        for (var kk = 0u; kk < BK; kk = kk + 1u) {
        let a0 = ta[kk * SROW + (ty + 0u)];
        let a1 = ta[kk * SROW + (ty + 8u)];
        let a2 = ta[kk * SROW + (ty + 16u)];
        let a3 = ta[kk * SROW + (ty + 24u)];
        let b0 = tb[kk * SCOL + (tx + 0u)];
        let b1 = tb[kk * SCOL + (tx + 8u)];
        let b2 = tb[kk * SCOL + (tx + 16u)];
        let b3 = tb[kk * SCOL + (tx + 24u)];
        let b4 = tb[kk * SCOL + (tx + 32u)];
        let b5 = tb[kk * SCOL + (tx + 40u)];
        let b6 = tb[kk * SCOL + (tx + 48u)];
        let b7 = tb[kk * SCOL + (tx + 56u)];
        c00 = fma(a0, b0, c00);
        c01 = fma(a0, b1, c01);
        c02 = fma(a0, b2, c02);
        c03 = fma(a0, b3, c03);
        c04 = fma(a0, b4, c04);
        c05 = fma(a0, b5, c05);
        c06 = fma(a0, b6, c06);
        c07 = fma(a0, b7, c07);
        c10 = fma(a1, b0, c10);
        c11 = fma(a1, b1, c11);
        c12 = fma(a1, b2, c12);
        c13 = fma(a1, b3, c13);
        c14 = fma(a1, b4, c14);
        c15 = fma(a1, b5, c15);
        c16 = fma(a1, b6, c16);
        c17 = fma(a1, b7, c17);
        c20 = fma(a2, b0, c20);
        c21 = fma(a2, b1, c21);
        c22 = fma(a2, b2, c22);
        c23 = fma(a2, b3, c23);
        c24 = fma(a2, b4, c24);
        c25 = fma(a2, b5, c25);
        c26 = fma(a2, b6, c26);
        c27 = fma(a2, b7, c27);
        c30 = fma(a3, b0, c30);
        c31 = fma(a3, b1, c31);
        c32 = fma(a3, b2, c32);
        c33 = fma(a3, b3, c33);
        c34 = fma(a3, b4, c34);
        c35 = fma(a3, b5, c35);
        c36 = fma(a3, b6, c36);
        c37 = fma(a3, b7, c37);
        }
        workgroupBarrier();
        k0 = k0 + BK;
    }
    let has_bias = (p.flags & 1u) != 0u;
    let alpha = p.alpha;
    let beta = p.beta;
    {
        let row = m0 + ty + 0u;
        if (row < p.m) {
            let base = row * p.n;
            {
                let col = n0 + tx + 0u;
                if (col < p.n) {
                    var v = c00;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 8u;
                if (col < p.n) {
                    var v = c01;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 16u;
                if (col < p.n) {
                    var v = c02;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 24u;
                if (col < p.n) {
                    var v = c03;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 32u;
                if (col < p.n) {
                    var v = c04;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 40u;
                if (col < p.n) {
                    var v = c05;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 48u;
                if (col < p.n) {
                    var v = c06;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 56u;
                if (col < p.n) {
                    var v = c07;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
        }
    }
    {
        let row = m0 + ty + 8u;
        if (row < p.m) {
            let base = row * p.n;
            {
                let col = n0 + tx + 0u;
                if (col < p.n) {
                    var v = c10;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 8u;
                if (col < p.n) {
                    var v = c11;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 16u;
                if (col < p.n) {
                    var v = c12;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 24u;
                if (col < p.n) {
                    var v = c13;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 32u;
                if (col < p.n) {
                    var v = c14;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 40u;
                if (col < p.n) {
                    var v = c15;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 48u;
                if (col < p.n) {
                    var v = c16;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 56u;
                if (col < p.n) {
                    var v = c17;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
        }
    }
    {
        let row = m0 + ty + 16u;
        if (row < p.m) {
            let base = row * p.n;
            {
                let col = n0 + tx + 0u;
                if (col < p.n) {
                    var v = c20;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 8u;
                if (col < p.n) {
                    var v = c21;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 16u;
                if (col < p.n) {
                    var v = c22;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 24u;
                if (col < p.n) {
                    var v = c23;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 32u;
                if (col < p.n) {
                    var v = c24;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 40u;
                if (col < p.n) {
                    var v = c25;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 48u;
                if (col < p.n) {
                    var v = c26;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 56u;
                if (col < p.n) {
                    var v = c27;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
        }
    }
    {
        let row = m0 + ty + 24u;
        if (row < p.m) {
            let base = row * p.n;
            {
                let col = n0 + tx + 0u;
                if (col < p.n) {
                    var v = c30;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 8u;
                if (col < p.n) {
                    var v = c31;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 16u;
                if (col < p.n) {
                    var v = c32;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 24u;
                if (col < p.n) {
                    var v = c33;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 32u;
                if (col < p.n) {
                    var v = c34;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 40u;
                if (col < p.n) {
                    var v = c35;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 48u;
                if (col < p.n) {
                    var v = c36;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 56u;
                if (col < p.n) {
                    var v = c37;
                    if (has_bias) { v = v + bias[col]; }
                    v = v * alpha;
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
        }
    }
}
