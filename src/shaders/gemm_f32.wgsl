// f32 tile GEMM: `C[M, N] = alpha * A[M, K] @ W[N, K]^T + bias + beta * C`.
//
// Used by the alignment heads (`word_timestamp_head`, `boundary_pw`, the
// classifier and `enc_proj`), whose weights are `f32` in the checkpoint.
// Tile: 64x64, BK=16, 16x16 = 256 threads, 4x4 per thread.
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
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> c: array<f32>;


const BM: u32 = 64u;
const BN: u32 = 64u;
const BK: u32 = 16u;
const SROW: u32 = 65u;
const SCOL: u32 = 65u;

var<workgroup> ta: array<f32, 1040>;
var<workgroup> tb: array<f32, 1040>;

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
    let m0 = wid.y * BM;
    let n0 = wid.x * BN;
    let lane = ty * 16u + tx;
    let srow = lane >> 2u;
    let sslot = (lane & 3u) * 4u;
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

    var k0: u32 = 0u;
    loop {
        if (k0 >= k) { break; }
        {
            let grow = m0 + srow;
            let wrow = n0 + srow;
            ta[(sslot + 0u) * SROW + srow] = select(0.0, a[grow * k + (k0 + sslot + 0u)], grow < m && k0 + sslot + 0u < k);
            ta[(sslot + 1u) * SROW + srow] = select(0.0, a[grow * k + (k0 + sslot + 1u)], grow < m && k0 + sslot + 1u < k);
            ta[(sslot + 2u) * SROW + srow] = select(0.0, a[grow * k + (k0 + sslot + 2u)], grow < m && k0 + sslot + 2u < k);
            ta[(sslot + 3u) * SROW + srow] = select(0.0, a[grow * k + (k0 + sslot + 3u)], grow < m && k0 + sslot + 3u < k);
            tb[(sslot + 0u) * SCOL + srow] = select(0.0, w[wrow * k + (k0 + sslot + 0u)], wrow < n && k0 + sslot + 0u < k);
            tb[(sslot + 1u) * SCOL + srow] = select(0.0, w[wrow * k + (k0 + sslot + 1u)], wrow < n && k0 + sslot + 1u < k);
            tb[(sslot + 2u) * SCOL + srow] = select(0.0, w[wrow * k + (k0 + sslot + 2u)], wrow < n && k0 + sslot + 2u < k);
            tb[(sslot + 3u) * SCOL + srow] = select(0.0, w[wrow * k + (k0 + sslot + 3u)], wrow < n && k0 + sslot + 3u < k);
        }
        workgroupBarrier();
        for (var kk = 0u; kk < BK; kk = kk + 1u) {
        let a0 = ta[kk * SROW + (ty + 0u)];
        let a1 = ta[kk * SROW + (ty + 16u)];
        let a2 = ta[kk * SROW + (ty + 32u)];
        let a3 = ta[kk * SROW + (ty + 48u)];
        let b0 = tb[kk * SCOL + (tx + 0u)];
        let b1 = tb[kk * SCOL + (tx + 16u)];
        let b2 = tb[kk * SCOL + (tx + 32u)];
        let b3 = tb[kk * SCOL + (tx + 48u)];
        c00 = fma(a0, b0, c00);
        c01 = fma(a0, b1, c01);
        c02 = fma(a0, b2, c02);
        c03 = fma(a0, b3, c03);
        c10 = fma(a1, b0, c10);
        c11 = fma(a1, b1, c11);
        c12 = fma(a1, b2, c12);
        c13 = fma(a1, b3, c13);
        c20 = fma(a2, b0, c20);
        c21 = fma(a2, b1, c21);
        c22 = fma(a2, b2, c22);
        c23 = fma(a2, b3, c23);
        c30 = fma(a3, b0, c30);
        c31 = fma(a3, b1, c31);
        c32 = fma(a3, b2, c32);
        c33 = fma(a3, b3, c33);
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
                    var v = c00 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 16u;
                if (col < p.n) {
                    var v = c01 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 32u;
                if (col < p.n) {
                    var v = c02 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 48u;
                if (col < p.n) {
                    var v = c03 * alpha;
                    if (has_bias) { v = v + bias[col]; }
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
                    var v = c10 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 16u;
                if (col < p.n) {
                    var v = c11 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 32u;
                if (col < p.n) {
                    var v = c12 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 48u;
                if (col < p.n) {
                    var v = c13 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
        }
    }
    {
        let row = m0 + ty + 32u;
        if (row < p.m) {
            let base = row * p.n;
            {
                let col = n0 + tx + 0u;
                if (col < p.n) {
                    var v = c20 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 16u;
                if (col < p.n) {
                    var v = c21 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 32u;
                if (col < p.n) {
                    var v = c22 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 48u;
                if (col < p.n) {
                    var v = c23 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
        }
    }
    {
        let row = m0 + ty + 48u;
        if (row < p.m) {
            let base = row * p.n;
            {
                let col = n0 + tx + 0u;
                if (col < p.n) {
                    var v = c30 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 16u;
                if (col < p.n) {
                    var v = c31 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 32u;
                if (col < p.n) {
                    var v = c32 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 48u;
                if (col < p.n) {
                    var v = c33 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
        }
    }
}
