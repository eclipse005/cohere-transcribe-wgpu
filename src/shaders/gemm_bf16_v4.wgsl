// BF16-packed `C[M, N] = alpha * A[M, K] @ W[N, K]^T + bias + beta * C[M, N]`.
//
// `W` is the checkpoint's packed representation: two BF16 values per `u32`
// word, `[N, K/2]`, widened losslessly to `f32` in shared memory. All arithmetic
// and accumulation is `f32`; `SHADER_F16` is never requested.
//
// Tile: BM=128 rows, BN=64 columns, BK=16 (`K4` `vec4`s) per stage, 16x16 =
// 256 threads, an 8x4 register block per thread. `K` must be a multiple of 32 —
// `Kernels::gemm_bf16` only selects this tile when it is — so there is no tail
// stage and every global load is a full `LDG.128`.
//
// Both staging buffers are `vec4<f32>` with a one-`vec4` row pad (`STRIDE`), so
// the inner loop is four iterations of twelve `LDS.128` that feed 32 `dot`
// calls: 10.7 multiply-adds per shared-memory load, against the 4 a scalar
// staging layout reaches. Thread rows are `ty + 16i` and columns `tx + 16j`, so
// a warp's eight 128-bit lanes sit `20` floats apart and cover 32 distinct
// banks; a `vec4` per row also keeps the global reads at `LDG.128`.
//
// `BN = 64` rather than 128 is the measured winner on the local P104-100: the
// smaller tile halves the shared-memory footprint, so three or four workgroups
// live per SM instead of two, and that latency hiding is worth more than the
// bigger tile's better multiply-adds-per-load ratio. 5.4 TFLOP/s at
// `m = 1500, n = 4608, k = 768`, against 2.9 for the 128x128 / 8x8 shape.
//
// `M <= 32` shapes use the small-M tile in `gemm_bf16_small.wgsl`.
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
fn lo(word: u32) -> f32 {{ return bitcast<f32>(word << 16u); }}
/// High half of a packed BF16 pair.
fn hi(word: u32) -> f32 {{ return bitcast<f32>(word & 0xFFFF0000u); }}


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
// Staging: `A` is `[M, K]` `f32` and `W` is `[N, K]`, both row-major with `K`
// contiguous, laid out as `vec4`s along `k`.

const BM: u32 = 128u;
const BN: u32 = 64u;
const BK: u32 = 16u;
/// `vec4`s along `k` in one stage.
const K4: u32 = 4u;
/// Row stride of both staging buffers: `K4` plus one pad `vec4`.
const STRIDE: u32 = 5u;

var<workgroup> ta: array<vec4<f32>, 640>;
var<workgroup> tb: array<vec4<f32>, 320>;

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
    let stride_k4 = k >> 2u;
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

    // The 512 `A` staging slots are two per thread: `A` row `lane / 2`, the
    // `k4` pair `2 * (lane % 2) + {0, 1}`.
    let a_row = m0 + (lane >> 1u);
    let a_k4 = (lane & 1u) * 2u;
    // The 128 `W` rows are two threads deep: thread `lane` stages `BK / 2`
    // weights (one packed word load when `W` is BF16) of row `lane / 2`.
    let w_row = n0 + (lane >> 1u);
    let w_half = lane & 1u;

    var k0: u32 = 0u;
    loop {
        if (k0 >= k) { break; }
        let k4_base = k0 >> 2u;
        {
            if (a_row < m) {
                ta[(lane >> 1u) * STRIDE + a_k4 + 0u] =
                    a[a_row * stride_k4 + k4_base + a_k4];
                ta[(lane >> 1u) * STRIDE + a_k4 + 1u] =
                    a[a_row * stride_k4 + k4_base + a_k4 + 1u];
            } else {
                ta[(lane >> 1u) * STRIDE + a_k4 + 0u] = vec4<f32>(0.0);
                ta[(lane >> 1u) * STRIDE + a_k4 + 1u] = vec4<f32>(0.0);
            }
            if (lane < 128u) {
                if (w_row < n) {
                    let base = w_row * (k >> 3u) + (k4_base >> 1u) + w_half;
                    let packed = w[base];
                    tb[(lane >> 1u) * STRIDE + w_half * 2u + 0u] =
                        vec4<f32>(lo(packed.x), hi(packed.x), lo(packed.y), hi(packed.y));
                    tb[(lane >> 1u) * STRIDE + w_half * 2u + 1u] =
                        vec4<f32>(lo(packed.z), hi(packed.z), lo(packed.w), hi(packed.w));
                } else {
                    tb[(lane >> 1u) * STRIDE + w_half * 2u + 0u] = vec4<f32>(0.0);
                    tb[(lane >> 1u) * STRIDE + w_half * 2u + 1u] = vec4<f32>(0.0);
                }
            }
        }
        workgroupBarrier();
        for (var kk = 0u; kk < K4; kk = kk + 1u) {
            let a0 = ta[(ty + 0u) * STRIDE + kk];
            let a1 = ta[(ty + 16u) * STRIDE + kk];
            let a2 = ta[(ty + 32u) * STRIDE + kk];
            let a3 = ta[(ty + 48u) * STRIDE + kk];
            let a4 = ta[(ty + 64u) * STRIDE + kk];
            let a5 = ta[(ty + 80u) * STRIDE + kk];
            let a6 = ta[(ty + 96u) * STRIDE + kk];
            let a7 = ta[(ty + 112u) * STRIDE + kk];
            let b0 = tb[(tx + 0u) * STRIDE + kk];
            let b1 = tb[(tx + 16u) * STRIDE + kk];
            let b2 = tb[(tx + 32u) * STRIDE + kk];
            let b3 = tb[(tx + 48u) * STRIDE + kk];
            c00 = c00 + dot(a0, b0);
            c01 = c01 + dot(a0, b1);
            c02 = c02 + dot(a0, b2);
            c03 = c03 + dot(a0, b3);
            c10 = c10 + dot(a1, b0);
            c11 = c11 + dot(a1, b1);
            c12 = c12 + dot(a1, b2);
            c13 = c13 + dot(a1, b3);
            c20 = c20 + dot(a2, b0);
            c21 = c21 + dot(a2, b1);
            c22 = c22 + dot(a2, b2);
            c23 = c23 + dot(a2, b3);
            c30 = c30 + dot(a3, b0);
            c31 = c31 + dot(a3, b1);
            c32 = c32 + dot(a3, b2);
            c33 = c33 + dot(a3, b3);
            c40 = c40 + dot(a4, b0);
            c41 = c41 + dot(a4, b1);
            c42 = c42 + dot(a4, b2);
            c43 = c43 + dot(a4, b3);
            c50 = c50 + dot(a5, b0);
            c51 = c51 + dot(a5, b1);
            c52 = c52 + dot(a5, b2);
            c53 = c53 + dot(a5, b3);
            c60 = c60 + dot(a6, b0);
            c61 = c61 + dot(a6, b1);
            c62 = c62 + dot(a6, b2);
            c63 = c63 + dot(a6, b3);
            c70 = c70 + dot(a7, b0);
            c71 = c71 + dot(a7, b1);
            c72 = c72 + dot(a7, b2);
            c73 = c73 + dot(a7, b3);
        }
        workgroupBarrier();
        k0 = k0 + BK;
    }
    let has_bias = (p.flags & 1u) != 0u;
    let gelu_after = (p.flags & 2u) != 0u;
    let silu_after = (p.flags & 4u) != 0u;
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
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 16u;
                if (col < p.n) {
                    var v = c01 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 32u;
                if (col < p.n) {
                    var v = c02 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 48u;
                if (col < p.n) {
                    var v = c03 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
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
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 16u;
                if (col < p.n) {
                    var v = c11 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 32u;
                if (col < p.n) {
                    var v = c12 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 48u;
                if (col < p.n) {
                    var v = c13 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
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
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 16u;
                if (col < p.n) {
                    var v = c21 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 32u;
                if (col < p.n) {
                    var v = c22 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 48u;
                if (col < p.n) {
                    var v = c23 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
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
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 16u;
                if (col < p.n) {
                    var v = c31 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 32u;
                if (col < p.n) {
                    var v = c32 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 48u;
                if (col < p.n) {
                    var v = c33 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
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
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 16u;
                if (col < p.n) {
                    var v = c41 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 32u;
                if (col < p.n) {
                    var v = c42 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 48u;
                if (col < p.n) {
                    var v = c43 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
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
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 16u;
                if (col < p.n) {
                    var v = c51 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 32u;
                if (col < p.n) {
                    var v = c52 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 48u;
                if (col < p.n) {
                    var v = c53 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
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
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 16u;
                if (col < p.n) {
                    var v = c61 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 32u;
                if (col < p.n) {
                    var v = c62 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 48u;
                if (col < p.n) {
                    var v = c63 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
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
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 16u;
                if (col < p.n) {
                    var v = c71 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 32u;
                if (col < p.n) {
                    var v = c72 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[base + col] = v;
                }
            }
            {
                let col = n0 + tx + 48u;
                if (col < p.n) {
                    var v = c73 * alpha;
                    if (has_bias) { v = v + bias[col]; }
                    if (beta != 0.0) { v = v + beta * c[base + col]; }
                    if (gelu_after) { v = gelu(v); }
                    if (silu_after) { v = silu(v); }
                    c[base + col] = v;
                }
            }
        }
    }
}
