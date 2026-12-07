// Small-`M` BF16 GEMM with `vec4` staging: the shapes a decoder step and a
// short audio chunk produce, where `M` is 1..32 rows but `N` and `K` are wide.
//
// Those shapes are pure weight streaming — the whole `[N, K]` matrix is read
// once per call no matter how many rows are active — so the kernel has to turn
// VRAM traffic into the widest possible loads. Staging `A` and `W` as
// `vec4`s (LDG.128) and reading them back as `vec4`s (LDS.128) is what makes
// that stream run at the adapter's bandwidth instead of a quarter of it: at
// `N = 6144, K = 1024` the scalar-loading tile this replaces moved
// 12.6 MB in 0.36 ms (35 GB/s), and the vectorised one moves it in 0.09 ms.
//
// Tile: BM=32 rows, BN=64 columns, BK=32 (`K4` `vec4`s) per stage, 8x8 = 64
// threads, a 4x8 register block per thread. `K` must be a multiple of 32 —
// `Kernels::gemm_bf16` only selects this tile when it is, so there is no tail
// stage — and both staging buffers carry a one-`vec4` row pad so a warp's
// eight lanes per row stay on distinct banks.
//
// `M <= 32` wastes at most three quarters of the padded rows at `M = 8`, which
// costs no memory traffic and is far cheaper than a second pass over `W`.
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

/// The exact (`erf`-based) GELU.
fn gelu(v: f32) -> f32 {
    return 0.5 * v * (1.0 + erf(v * 0.70710678118654752));
}

/// SiLU, fused into the epilogue.
fn silu(v: f32) -> f32 {
    return v / (1.0 + exp(-v));
}

const BM: u32 = 32u;
const BN: u32 = 64u;
const BK: u32 = 32u;
/// `vec4`s along `k` in one stage.
const K4: u32 = 8u;
/// Row stride of both staging buffers: `K4` plus one pad `vec4`.
const STRIDE: u32 = 9u;
/// `vec4`s of `A` staged per stage (`BM * K4`).
const A_VECS: u32 = BM * K4;
/// `vec4`s of `W` staged per stage (`BN * K4`).
const W_VECS: u32 = BN * K4;

var<workgroup> ta: array<vec4<f32>, BM * STRIDE>;
var<workgroup> tb: array<vec4<f32>, BN * STRIDE>;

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
    let stride_k4 = k >> 2u;
    // The packed `W` rows are `k / 8` `vec4<u32>`s wide (eight BF16 pairs each).
    let w_stride = k >> 3u;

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
        let k4_base = k0 >> 2u;
        // Coalesced staging: thread `lane` covers `vec4` `lane`, `lane + 64`,
        // ... of the tile, and consecutive threads therefore read consecutive
        // 16-byte chunks.
        for (var i = lane; i < A_VECS; i = i + 64u) {
            let row = i / K4;
            let col = i % K4;
            let grow = m0 + row;
            if (grow < m) {
                ta[row * STRIDE + col] = a[grow * stride_k4 + k4_base + col];
            } else {
                ta[row * STRIDE + col] = vec4<f32>(0.0);
            }
        }
        for (var i = lane; i < W_VECS; i = i + 64u) {
            let row = i / K4;
            let col = i % K4;
            let wrow = n0 + row;
            if (wrow < n) {
                let packed = w[wrow * w_stride + (k4_base >> 1u) + (col >> 1u)];
                // The `k` axis is BF16-packed: `col` selects two `vec4`s' worth
                // of `f32` (four BF16 values per `vec4<u32>` half is two per
                // word), so an even `col` takes the low pair and an odd `col`
                // the high pair of each word.
                let pick = (col & 1u) * 2u;
                var widened: vec4<f32>;
                if (pick == 0u) {
                    widened = vec4<f32>(lo(packed.x), hi(packed.x), lo(packed.y), hi(packed.y));
                } else {
                    widened = vec4<f32>(lo(packed.z), hi(packed.z), lo(packed.w), hi(packed.w));
                }
                tb[row * STRIDE + col] = widened;
            } else {
                tb[row * STRIDE + col] = vec4<f32>(0.0);
            }
        }
        workgroupBarrier();
        for (var kk = 0u; kk < K4; kk = kk + 1u) {
            let a0 = ta[(ty + 0u) * STRIDE + kk];
            let a1 = ta[(ty + 8u) * STRIDE + kk];
            let a2 = ta[(ty + 16u) * STRIDE + kk];
            let a3 = ta[(ty + 24u) * STRIDE + kk];
            let b0 = tb[(tx + 0u) * STRIDE + kk];
            let b1 = tb[(tx + 8u) * STRIDE + kk];
            let b2 = tb[(tx + 16u) * STRIDE + kk];
            let b3 = tb[(tx + 24u) * STRIDE + kk];
            let b4 = tb[(tx + 32u) * STRIDE + kk];
            let b5 = tb[(tx + 40u) * STRIDE + kk];
            let b6 = tb[(tx + 48u) * STRIDE + kk];
            let b7 = tb[(tx + 56u) * STRIDE + kk];
            c00 = c00 + dot(a0, b0);
            c01 = c01 + dot(a0, b1);
            c02 = c02 + dot(a0, b2);
            c03 = c03 + dot(a0, b3);
            c04 = c04 + dot(a0, b4);
            c05 = c05 + dot(a0, b5);
            c06 = c06 + dot(a0, b6);
            c07 = c07 + dot(a0, b7);
            c10 = c10 + dot(a1, b0);
            c11 = c11 + dot(a1, b1);
            c12 = c12 + dot(a1, b2);
            c13 = c13 + dot(a1, b3);
            c14 = c14 + dot(a1, b4);
            c15 = c15 + dot(a1, b5);
            c16 = c16 + dot(a1, b6);
            c17 = c17 + dot(a1, b7);
            c20 = c20 + dot(a2, b0);
            c21 = c21 + dot(a2, b1);
            c22 = c22 + dot(a2, b2);
            c23 = c23 + dot(a2, b3);
            c24 = c24 + dot(a2, b4);
            c25 = c25 + dot(a2, b5);
            c26 = c26 + dot(a2, b6);
            c27 = c27 + dot(a2, b7);
            c30 = c30 + dot(a3, b0);
            c31 = c31 + dot(a3, b1);
            c32 = c32 + dot(a3, b2);
            c33 = c33 + dot(a3, b3);
            c34 = c34 + dot(a3, b4);
            c35 = c35 + dot(a3, b5);
            c36 = c36 + dot(a3, b6);
            c37 = c37 + dot(a3, b7);
        }
        workgroupBarrier();
        k0 = k0 + BK;
    }

    let has_bias = (p.flags & 1u) != 0u;
    let gelu_after = (p.flags & 2u) != 0u;
    let silu_after = (p.flags & 4u) != 0u;
    let alpha = p.alpha;
    let beta = p.beta;
    var acc = array<f32, 32>(
        c00, c01, c02, c03, c04, c05, c06, c07,
        c10, c11, c12, c13, c14, c15, c16, c17,
        c20, c21, c22, c23, c24, c25, c26, c27,
        c30, c31, c32, c33, c34, c35, c36, c37,
    );
    for (var r = 0u; r < 4u; r = r + 1u) {
        let row = m0 + ty + r * 8u;
        if (row >= p.m) { continue; }
        let base = row * p.n;
        for (var q = 0u; q < 8u; q = q + 1u) {
            let col = n0 + tx + q * 8u;
            if (col >= p.n) { continue; }
            var v = acc[r * 8u + q] * alpha;
            if (has_bias) { v = v + bias[col]; }
            if (beta != 0.0) { v = v + beta * c[base + col]; }
            if (gelu_after) { v = gelu(v); }
            if (silu_after) { v = silu(v); }
            c[base + col] = v;
        }
    }
}
