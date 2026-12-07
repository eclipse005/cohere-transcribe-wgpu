// BF16-packed `C[M, N] = alpha * A[M, K] @ W[N, K]^T + bias + beta * C[M, N]`.
//
// `W` is the checkpoint's packed representation: two BF16 values per `u32`
// word, `[N, K/2]`, widened losslessly to `f32` while staging. All arithmetic
// and accumulation is `f32`; `SHADER_F16` is never requested.
//
// Tile: BM=128 rows, BN=128 columns, BK=16 per stage, 16x16 = 256 threads.
// Each thread owns an 8x8 register block. Thread rows are strided by 16 and
// columns by 16 (`ty + 16i`, `tx + 16j`), so every shared-memory read in the
// inner loop is either a broadcast or 16 consecutive banks: conflict-free.
// Eight shared loads feed each eight-wide FMA block, the classic 8:1 ratio.
//
// Large `M` (encoder prefill) uses this shape; `M <= 32` uses the small-M tile.
// `K` need not be a multiple of `BK`: the tail stage is zero-filled.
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


const BM: u32 = 128u;
const BN: u32 = 128u;
const BK: u32 = 16u;
const STRIDE: u32 = 129u;

var<workgroup> ta: array<f32, 2064>;
var<workgroup> tb: array<f32, 2064>;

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
    // Each of the 256 threads stages 8 values of one `A` row and one `W` row.
    let srow = lane >> 1u;
    let sslot = (lane & 1u) * 8u;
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
    var c40: f32 = 0.0;
    var c41: f32 = 0.0;
    var c42: f32 = 0.0;
    var c43: f32 = 0.0;
    var c44: f32 = 0.0;
    var c45: f32 = 0.0;
    var c46: f32 = 0.0;
    var c47: f32 = 0.0;
    var c50: f32 = 0.0;
    var c51: f32 = 0.0;
    var c52: f32 = 0.0;
    var c53: f32 = 0.0;
    var c54: f32 = 0.0;
    var c55: f32 = 0.0;
    var c56: f32 = 0.0;
    var c57: f32 = 0.0;
    var c60: f32 = 0.0;
    var c61: f32 = 0.0;
    var c62: f32 = 0.0;
    var c63: f32 = 0.0;
    var c64: f32 = 0.0;
    var c65: f32 = 0.0;
    var c66: f32 = 0.0;
    var c67: f32 = 0.0;
    var c70: f32 = 0.0;
    var c71: f32 = 0.0;
    var c72: f32 = 0.0;
    var c73: f32 = 0.0;
    var c74: f32 = 0.0;
    var c75: f32 = 0.0;
    var c76: f32 = 0.0;
    var c77: f32 = 0.0;

    var k0: u32 = 0u;
    loop {
        if (k0 >= k) { break; }
        {
            let a_row = m0 + srow;
            if (a_row < m) {
                let fast = k0 + sslot + 8u <= k;
                ta[(sslot + 0u) * STRIDE + srow] = select(0.0, a[a_row * k + (k0 + sslot + 0u)], k0 + sslot + 0u < k);
                ta[(sslot + 1u) * STRIDE + srow] = select(0.0, a[a_row * k + (k0 + sslot + 1u)], k0 + sslot + 1u < k);
                ta[(sslot + 2u) * STRIDE + srow] = select(0.0, a[a_row * k + (k0 + sslot + 2u)], k0 + sslot + 2u < k);
                ta[(sslot + 3u) * STRIDE + srow] = select(0.0, a[a_row * k + (k0 + sslot + 3u)], k0 + sslot + 3u < k);
                ta[(sslot + 4u) * STRIDE + srow] = select(0.0, a[a_row * k + (k0 + sslot + 4u)], k0 + sslot + 4u < k);
                ta[(sslot + 5u) * STRIDE + srow] = select(0.0, a[a_row * k + (k0 + sslot + 5u)], k0 + sslot + 5u < k);
                ta[(sslot + 6u) * STRIDE + srow] = select(0.0, a[a_row * k + (k0 + sslot + 6u)], k0 + sslot + 6u < k);
                ta[(sslot + 7u) * STRIDE + srow] = select(0.0, a[a_row * k + (k0 + sslot + 7u)], k0 + sslot + 7u < k);
            } else {
                ta[(sslot + 0u) * STRIDE + srow] = 0.0;
                ta[(sslot + 1u) * STRIDE + srow] = 0.0;
                ta[(sslot + 2u) * STRIDE + srow] = 0.0;
                ta[(sslot + 3u) * STRIDE + srow] = 0.0;
                ta[(sslot + 4u) * STRIDE + srow] = 0.0;
                ta[(sslot + 5u) * STRIDE + srow] = 0.0;
                ta[(sslot + 6u) * STRIDE + srow] = 0.0;
                ta[(sslot + 7u) * STRIDE + srow] = 0.0;
            }
            let w_row = n0 + srow;
            if (w_row < n) {
                let base = (k0 + sslot) >> 1u;
                let fast = k0 + sslot + 8u <= k;
                if (fast) {
                    let pw0 = w[w_row * half_k + base + 0u];
                    let pw1 = w[w_row * half_k + base + 1u];
                    let pw2 = w[w_row * half_k + base + 2u];
                    let pw3 = w[w_row * half_k + base + 3u];
                    tb[(sslot + 0u) * STRIDE + srow] = lo(pw0);
                    tb[(sslot + 1u) * STRIDE + srow] = hi(pw0);
                    tb[(sslot + 2u) * STRIDE + srow] = lo(pw1);
                    tb[(sslot + 3u) * STRIDE + srow] = hi(pw1);
                    tb[(sslot + 4u) * STRIDE + srow] = lo(pw2);
                    tb[(sslot + 5u) * STRIDE + srow] = hi(pw2);
                    tb[(sslot + 6u) * STRIDE + srow] = lo(pw3);
                    tb[(sslot + 7u) * STRIDE + srow] = hi(pw3);
                } else {
                    let idx0 = k0 + sslot + 0u;
                    if (idx0 + 2u <= k) {
                        let pw = w[w_row * half_k + (idx0 >> 1u)];
                        tb[(sslot + 0u) * STRIDE + srow] = lo(pw);
                        tb[(sslot + 1u) * STRIDE + srow] = hi(pw);
                    } else {
                        tb[(sslot + 0u) * STRIDE + srow] = select(0.0, lo(w[w_row * half_k + (idx0 >> 1u)]), idx0 < k);
                        tb[(sslot + 1u) * STRIDE + srow] = 0.0;
                    }
                    let idx1 = k0 + sslot + 2u;
                    if (idx1 + 2u <= k) {
                        let pw = w[w_row * half_k + (idx1 >> 1u)];
                        tb[(sslot + 2u) * STRIDE + srow] = lo(pw);
                        tb[(sslot + 3u) * STRIDE + srow] = hi(pw);
                    } else {
                        tb[(sslot + 2u) * STRIDE + srow] = select(0.0, lo(w[w_row * half_k + (idx1 >> 1u)]), idx1 < k);
                        tb[(sslot + 3u) * STRIDE + srow] = 0.0;
                    }
                    let idx2 = k0 + sslot + 4u;
                    if (idx2 + 2u <= k) {
                        let pw = w[w_row * half_k + (idx2 >> 1u)];
                        tb[(sslot + 4u) * STRIDE + srow] = lo(pw);
                        tb[(sslot + 5u) * STRIDE + srow] = hi(pw);
                    } else {
                        tb[(sslot + 4u) * STRIDE + srow] = select(0.0, lo(w[w_row * half_k + (idx2 >> 1u)]), idx2 < k);
                        tb[(sslot + 5u) * STRIDE + srow] = 0.0;
                    }
                    let idx3 = k0 + sslot + 6u;
                    if (idx3 + 2u <= k) {
                        let pw = w[w_row * half_k + (idx3 >> 1u)];
                        tb[(sslot + 6u) * STRIDE + srow] = lo(pw);
                        tb[(sslot + 7u) * STRIDE + srow] = hi(pw);
                    } else {
                        tb[(sslot + 6u) * STRIDE + srow] = select(0.0, lo(w[w_row * half_k + (idx3 >> 1u)]), idx3 < k);
                        tb[(sslot + 7u) * STRIDE + srow] = 0.0;
                    }
                }
            } else {
                tb[(sslot + 0u) * STRIDE + srow] = 0.0;
                tb[(sslot + 1u) * STRIDE + srow] = 0.0;
                tb[(sslot + 2u) * STRIDE + srow] = 0.0;
                tb[(sslot + 3u) * STRIDE + srow] = 0.0;
                tb[(sslot + 4u) * STRIDE + srow] = 0.0;
                tb[(sslot + 5u) * STRIDE + srow] = 0.0;
                tb[(sslot + 6u) * STRIDE + srow] = 0.0;
                tb[(sslot + 7u) * STRIDE + srow] = 0.0;
            }
        }
        workgroupBarrier();
        for (var kk = 0u; kk < BK; kk = kk + 1u) {
        let a0 = ta[kk * STRIDE + (ty + 0u)];
        let a1 = ta[kk * STRIDE + (ty + 16u)];
        let a2 = ta[kk * STRIDE + (ty + 32u)];
        let a3 = ta[kk * STRIDE + (ty + 48u)];
        let a4 = ta[kk * STRIDE + (ty + 64u)];
        let a5 = ta[kk * STRIDE + (ty + 80u)];
        let a6 = ta[kk * STRIDE + (ty + 96u)];
        let a7 = ta[kk * STRIDE + (ty + 112u)];
        let b0 = tb[kk * STRIDE + (tx + 0u)];
        let b1 = tb[kk * STRIDE + (tx + 16u)];
        let b2 = tb[kk * STRIDE + (tx + 32u)];
        let b3 = tb[kk * STRIDE + (tx + 48u)];
        let b4 = tb[kk * STRIDE + (tx + 64u)];
        let b5 = tb[kk * STRIDE + (tx + 80u)];
        let b6 = tb[kk * STRIDE + (tx + 96u)];
        let b7 = tb[kk * STRIDE + (tx + 112u)];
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
        c40 = fma(a4, b0, c40);
        c41 = fma(a4, b1, c41);
        c42 = fma(a4, b2, c42);
        c43 = fma(a4, b3, c43);
        c44 = fma(a4, b4, c44);
        c45 = fma(a4, b5, c45);
        c46 = fma(a4, b6, c46);
        c47 = fma(a4, b7, c47);
        c50 = fma(a5, b0, c50);
        c51 = fma(a5, b1, c51);
        c52 = fma(a5, b2, c52);
        c53 = fma(a5, b3, c53);
        c54 = fma(a5, b4, c54);
        c55 = fma(a5, b5, c55);
        c56 = fma(a5, b6, c56);
        c57 = fma(a5, b7, c57);
        c60 = fma(a6, b0, c60);
        c61 = fma(a6, b1, c61);
        c62 = fma(a6, b2, c62);
        c63 = fma(a6, b3, c63);
        c64 = fma(a6, b4, c64);
        c65 = fma(a6, b5, c65);
        c66 = fma(a6, b6, c66);
        c67 = fma(a6, b7, c67);
        c70 = fma(a7, b0, c70);
        c71 = fma(a7, b1, c71);
        c72 = fma(a7, b2, c72);
        c73 = fma(a7, b3, c73);
        c74 = fma(a7, b4, c74);
        c75 = fma(a7, b5, c75);
        c76 = fma(a7, b6, c76);
        c77 = fma(a7, b7, c77);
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
            {
                let col = n0 + tx + 64u;
                if (col < p.n) {
                    var v = c04 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 80u;
                if (col < p.n) {
                    var v = c05 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 96u;
                if (col < p.n) {
                    var v = c06 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 112u;
                if (col < p.n) {
                    var v = c07 * alpha;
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
            {
                let col = n0 + tx + 64u;
                if (col < p.n) {
                    var v = c14 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 80u;
                if (col < p.n) {
                    var v = c15 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 96u;
                if (col < p.n) {
                    var v = c16 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 112u;
                if (col < p.n) {
                    var v = c17 * alpha;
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
            {
                let col = n0 + tx + 64u;
                if (col < p.n) {
                    var v = c24 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 80u;
                if (col < p.n) {
                    var v = c25 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 96u;
                if (col < p.n) {
                    var v = c26 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 112u;
                if (col < p.n) {
                    var v = c27 * alpha;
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
            {
                let col = n0 + tx + 64u;
                if (col < p.n) {
                    var v = c34 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 80u;
                if (col < p.n) {
                    var v = c35 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 96u;
                if (col < p.n) {
                    var v = c36 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 112u;
                if (col < p.n) {
                    var v = c37 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
        }
    }
    {
        let row = m0 + ty + 64u;
        if (row < p.m) {
            let base = row * p.n;
            {
                let col = n0 + tx + 0u;
                if (col < p.n) {
                    var v = c40 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 16u;
                if (col < p.n) {
                    var v = c41 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 32u;
                if (col < p.n) {
                    var v = c42 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 48u;
                if (col < p.n) {
                    var v = c43 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 64u;
                if (col < p.n) {
                    var v = c44 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 80u;
                if (col < p.n) {
                    var v = c45 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 96u;
                if (col < p.n) {
                    var v = c46 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 112u;
                if (col < p.n) {
                    var v = c47 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
        }
    }
    {
        let row = m0 + ty + 80u;
        if (row < p.m) {
            let base = row * p.n;
            {
                let col = n0 + tx + 0u;
                if (col < p.n) {
                    var v = c50 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 16u;
                if (col < p.n) {
                    var v = c51 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 32u;
                if (col < p.n) {
                    var v = c52 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 48u;
                if (col < p.n) {
                    var v = c53 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 64u;
                if (col < p.n) {
                    var v = c54 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 80u;
                if (col < p.n) {
                    var v = c55 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 96u;
                if (col < p.n) {
                    var v = c56 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 112u;
                if (col < p.n) {
                    var v = c57 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
        }
    }
    {
        let row = m0 + ty + 96u;
        if (row < p.m) {
            let base = row * p.n;
            {
                let col = n0 + tx + 0u;
                if (col < p.n) {
                    var v = c60 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 16u;
                if (col < p.n) {
                    var v = c61 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 32u;
                if (col < p.n) {
                    var v = c62 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 48u;
                if (col < p.n) {
                    var v = c63 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 64u;
                if (col < p.n) {
                    var v = c64 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 80u;
                if (col < p.n) {
                    var v = c65 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 96u;
                if (col < p.n) {
                    var v = c66 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 112u;
                if (col < p.n) {
                    var v = c67 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
        }
    }
    {
        let row = m0 + ty + 112u;
        if (row < p.m) {
            let base = row * p.n;
            {
                let col = n0 + tx + 0u;
                if (col < p.n) {
                    var v = c70 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 16u;
                if (col < p.n) {
                    var v = c71 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 32u;
                if (col < p.n) {
                    var v = c72 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 48u;
                if (col < p.n) {
                    var v = c73 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 64u;
                if (col < p.n) {
                    var v = c74 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 80u;
                if (col < p.n) {
                    var v = c75 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 96u;
                if (col < p.n) {
                    var v = c76 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 112u;
                if (col < p.n) {
                    var v = c77 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    c[base + col] = v;
                }
            }
        }
    }
}
