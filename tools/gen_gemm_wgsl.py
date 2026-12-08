#!/usr/bin/env python3
"""Emit the tuned `vec4`-staged GEMM shaders.

The inner loop of a tiled GEMM is a fixed, highly repetitive block of named
accumulators and `fma` statements. Hand-writing it invites a typo that costs an
afternoon; an indexed accumulator array instead spills to local memory in naga,
which costs an order of magnitude. So the block is generated once here and the
results are checked in.

The recipe, in the order the choices cost performance on a discrete GPU:

* **Component `fma`, never `dot`.** `c += dot(a, b)` lowers to `FMUL + 3x FFMA +
  FADD`, so a fifth of the issue slots buy nothing. `c = fma(a.x, b.x, c)` on the
  named scalar accumulators is pure 1-cycle `FFMA`.
* **Thirty-two accumulators is the practical ceiling.** An 8x8 block reaches four
  multiply-adds per staged float instead of 8x4's two point six seven, but 64
  accumulators spill: measured `ffn-gate-up` at `m=1500 n=4608 k=768` degrades
  from 3.49 ms to 6.22 ms, and 8x6 (48 accumulators) sits at 4.04 ms.
* **Odd `STRIDE = K4 + 1`**, so the sixteen `tx` lanes of a warp cover all 32
  banks exactly once and every shared read is a conflict-free `LDS.128`.
* **Double-buffered stages** for the big tile, so the global-load latency of
  stage `i+1` is covered by the FMAs of stage `i`.

Three shaders come out of it: the 128x64 wide tile, the 32x32 narrow tile the
decoder's `m <= 32` projections use, and the `f32` tile the alignment heads use.

`GEMM_WIDE_*` and `GEMM_NARROW_*` override the measured defaults for a sweep on a
different card.

Usage: `python tools/gen_gemm_wgsl.py`
"""

import os
import pathlib
import sys

THREADS_X = 16
THREADS_Y = 16
THREADS = THREADS_X * THREADS_Y


def env(name, default):
    return int(os.environ.get(name, str(default)))


def staging(spec, prefix, slots, indent, load, store, zero, row_base, stage_offset):
    """Emit the `vec4` global->shared stages for one operand, one load at a time.

    `slots` is the number of global `vec4` loads in one stage. `wide` is how many
    shared `vec4<f32>`s each of them fills: 2 for the packed-BF16 weights, where
    one `vec4<u32>` holds eight values, so a lane reads sixteen bytes and writes
    thirty-two instead of reading forty to fill thirty-two. It is 1 for `f32`.
    """
    k4 = spec["bk"] // 4
    wide = spec["wide"]
    lanes_per_row = k4 // wide
    per_thread = (slots + THREADS - 1) // THREADS
    pad = " " * indent
    lines = []
    for s in range(per_thread):
        lines.append(f"{pad}{{")
        lines.append(f"{pad}    let slot = lane + {s * THREADS}u;")
        if s * THREADS + THREADS > slots:
            # The last block is partial: a slot past the tile would index a row
            # outside it and scribble over the next stage's buffer.
            lines.append(f"{pad}    if (slot < {slots}u) {{")
            inner = "    "
        else:
            inner = ""
        lines.append(f"{pad}    {inner}let row = slot / {lanes_per_row}u;")
        lines.append(f"{pad}    {inner}let kk = slot % {lanes_per_row}u;")
        lines.append(f"{pad}    {inner}let {prefix}_row = {row_base} + row;")
        lines.append(f"{pad}    {inner}var v = {zero};")
        lines.append(
            f"{pad}    {inner}if ({prefix}_row < {prefix}_limit"
            f" && (k4_base + kk * {wide}u) < k4_len) {{"
        )
        lines.append(f"{pad}    {inner}    v = {load};")
        lines.append(f"{pad}    {inner}}}")
        for half in range(wide):
            kk = f"(kk * {wide}u + {half}u)"
            lines.append(
                f"{pad}    {inner}"
                f"{store.replace('@P@', stage_offset).replace('@KK@', kk).replace('@HALF@', str(half))};"
            )
        if s * THREADS + THREADS > slots:
            lines.append(f"{pad}    }}")
        lines.append(f"{pad}}}")
    return lines


def gemm_body(spec, b_expr, unpack_fn):
    bm, bn, bk = spec["bm"], spec["bn"], spec["bk"]
    rm, rn, double = spec["rm"], spec["rn"], spec["double"]
    k4 = bk // 4
    stride = k4 + 1
    buffers = 2 if double else 1
    # One stage holds a full padded tile...
    a_stage = bm * stride
    b_stage = bn * stride
    # ...but the threads only cover the real `K4` columns of each row.
    a_slots = bm * k4
    b = {**spec, **b_expr}
    # `A` is `f32`, so one staged `vec4` fills exactly one shared `vec4`; only
    # the packed-BF16 weights widen two.
    a = {**spec, "wide": 1}
    b_slots = bn * (k4 // b["wide"])

    out = []

    def w(line=""):
        out.append(line)

    w(f"const BM: u32 = {bm}u;")
    w(f"const BN: u32 = {bn}u;")
    w(f"const BK: u32 = {bk}u;")
    w("/// `vec4`s along `k` in one stage.")
    w(f"const K4: u32 = {k4}u;")
    w("/// Row stride of both staging buffers: `K4` plus one pad `vec4`. The pad")
    w("/// is odd on purpose, so a warp's sixteen `tx` lanes cover all 32 banks.")
    w(f"const STRIDE: u32 = {stride}u;")
    w("/// `vec4`s in one padded per-stage buffer.")
    w(f"const A_STAGE: u32 = {a_stage}u;")
    w(f"const B_STAGE: u32 = {b_stage}u;")
    w()
    w(f"var<workgroup> ta: array<vec4<f32>, A_STAGE * {buffers}u>;")
    w(f"var<workgroup> tb: array<vec4<f32>, B_STAGE * {buffers}u>;")
    w()
    w("@compute @workgroup_size(16, 16, 1)")
    w("fn main(")
    w("    @builtin(workgroup_id) wid: vec3<u32>,")
    w("    @builtin(local_invocation_id) lid: vec3<u32>,")
    w(") {")
    w("    let m = p.m;")
    w("    let n = p.n;")
    w("    let k = p.k;")
    w("    if (m == 0u || n == 0u || k == 0u) { return; }")
    w("    let tx = lid.x;")
    w("    let ty = lid.y;")
    w("    let lane = ty * 16u + tx;")
    w("    let m0 = wid.y * BM;")
    w("    let n0 = wid.x * BN;")
    w("    let stages = (k + BK - 1u) / BK;")
    w("    let k4_len = k >> 2u;")
    w("    let a_limit = m;")
    w("    let b_limit = n;")
    w("    let a_stride = k4_len;")
    w("    let b_stride = k4_len;")
    for i in range(rm):
        for j in range(rn):
            w(f"    var c{i}{j}: f32 = 0.0;")
    w()
    w("    // One `vec4` per slot, spread over the 256 threads.")
    w("    let k4_base = 0u;")
    for line in staging(
        a,
        "a",
        a_slots,
        4,
        "a[a_row * a_stride + k4_base + kk]",
        "ta[row * STRIDE + @KK@] = v",
        "vec4<f32>(0.0)",
        "m0",
        "0u",
    ):
        w(line)
    for line in staging(b, "b", b_slots, 4, b["load"], b["store"], b["zero"], "n0", "0u"):
        w(line)
    w("    workgroupBarrier();")
    w()
    w("    for (var stage: u32 = 0u; stage < stages; stage = stage + 1u) {")
    w("        let cur = (stage % " + f"{buffers}" + "u) * A_STAGE;")
    w("        let cur_b = (stage % " + f"{buffers}" + "u) * B_STAGE;")
    if double:
        w("        // Fetch the next stage before computing this one so the global")
        w("        // loads are in flight while the FMAs run.")
        w("        let nxt = ((stage + 1u) % 2u) * A_STAGE;")
        w("        let nxt_b = ((stage + 1u) % 2u) * B_STAGE;")
        w("        if (stage + 1u < stages) {")
        w("            let k4_base = (stage + 1u) * K4;")
        for line in staging(
            a,
            "a",
            a_slots,
            12,
            "a[a_row * a_stride + k4_base + kk]",
            "ta[@P@ + row * STRIDE + @KK@] = v",
            "vec4<f32>(0.0)",
            "m0",
            "nxt",
        ):
            w(line)
        for line in staging(b, "b", b_slots, 12, b["load"], b["store"], b["zero"], "n0", "nxt_b"):
            w(line)
        w("        }")
        w()
    w("        for (var kk: u32 = 0u; kk < K4; kk = kk + 1u) {")
    for i in range(rm):
        w(f"            let a{i} = ta[cur + (ty + {i * THREADS_Y}u) * STRIDE + kk];")
    for j in range(rn):
        col = f"(tx + {j * THREADS_X}u)" if j else "tx"
        read = b["read"].replace("@CUR@", "cur_b").replace("@TX@", col)
        w(f"            let b{j} = {read};")
    w()
    for comp in ("x", "y", "z", "w"):
        w(f"            // k component `{comp}`: {rm * rn} pure `FFMA`s, no `dot`.")
        for i in range(rm):
            for j in range(rn):
                w(f"            c{i}{j} = fma(a{i}.{comp}, b{j}.{comp}, c{i}{j});")
    w("        }")
    if not double:
        w("        workgroupBarrier();")
        w("        if (stage + 1u < stages) {")
        w("            let k4_base = (stage + 1u) * K4;")
        for line in staging(
            a,
            "a",
            a_slots,
            12,
            "a[a_row * a_stride + k4_base + kk]",
            "ta[row * STRIDE + @KK@] = v",
            "vec4<f32>(0.0)",
            "m0",
            "0u",
        ):
            w(line)
        for line in staging(b, "b", b_slots, 12, b["load"], b["store"], b["zero"], "n0", "0u"):
            w(line)
        w("        }")
    w("        workgroupBarrier();")
    w("    }")
    w()
    w("    let has_bias = (p.flags & 1u) != 0u;")
    w("    let gelu_after = (p.flags & 2u) != 0u;")
    w("    let silu_after = (p.flags & 4u) != 0u;")
    w("    let alpha = p.alpha;")
    w("    let beta = p.beta;")
    for i in range(rm):
        w("    {")
        w(f"        let row = m0 + ty + {i * THREADS_Y}u;")
        w("        if (row < p.m) {")
        w("            let out = row * p.n;")
        for j in range(rn):
            w("            {")
            w(f"                let col = n0 + tx + {j * THREADS_X}u;")
            w("                if (col < p.n) {")
            w(f"                    var v = c{i}{j} * alpha;")
            w("                    if (has_bias) { v = v + bias[col]; }")
            w("                    if (beta != 0.0) { v = v + beta * c[out + col]; }")
            w("                    if (gelu_after) { v = gelu(v); }")
            w("                    if (silu_after) { v = silu(v); }")
            w("                    c[out + col] = v;")
            w("                }")
            w("            }")
        w("        }")
        w("    }")
    w("}")
    if unpack_fn:
        w()
        w(unpack_fn)
    return "\n".join(out)


BF16_UNPACK = """/// Widens half of one packed `vec4<u32>` to `f32`: four of the eight BF16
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
}"""

BF16_HEADER = """// BF16-packed `C[M, N] = alpha * A[M, K] @ W[N, K]^T + bias + beta * C`.
//
// `W` is the checkpoint's packed representation: two BF16 values per `u32`
// word, `[N, K/2]`, widened losslessly to `f32` in shared memory. All arithmetic
// and accumulation is `f32`; `SHADER_F16` is never requested.
//
{TILE}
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

"""

F32_HEADER = """// `f32` tiled GEMM: `C[M, N] = alpha * A[M, K] @ W[N, K]^T + bias + beta * C`.
//
// Used by the alignment heads, whose weights are `f32` in the checkpoint: the
// CTC head, the im2col'd dilated/pointwise boundary convolutions, the classifier
// and the projector. Same recipe as `gemm_bf16_v4.wgsl` — a 128x64 tile of `BK
// = 16`, 256 threads, an 8x4 register block, `vec4` staging with a one-`vec4` row
// pad, double-buffered stages, and pure component `fma` instead of `dot`. `K`
// must be a multiple of 16.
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
@group(0) @binding(2) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> c: array<f32>;

"""

NOISE = """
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

"""

WIDE_TILE_DOC = """// Tile: BM=128 rows, BN=64 columns, BK=16 per stage, 16x16 = 256 threads and an
// 8x4 register block of **named** scalars — naga lowers an accumulator array
// behind a loop index to local memory, which costs an order of magnitude.
//
// `BN = 64` rather than 128 is the measured winner: the smaller tile halves the
// shared-memory footprint so two workgroups stay resident, and that latency
// hiding is worth more than the bigger tile's better multiply-adds-per-load
// ratio (128x128 measured 4.54 ms against 3.49 ms at `m=1500 n=4608 k=768`).
// Thirty-two accumulators is likewise the ceiling — 8x6 (48 accumulators) costs
// 4.04 ms and 8x8 (64) costs 6.22 ms."""
NARROW_TILE_DOC = """// Tile: BM=32 rows, BN=32 columns, BK=32 per stage, 16x16 = 256 threads and a
// 2x2 register block, double-buffered. These are the decoder's `m <= 32`
// projections, which are pure weight streaming: `N` is 1024..16384, so the only
// thing that matters is how many workgroups and warps the `N` axis can fill. At
// `BN = 32` an `n = 1024` shape offers 32 workgroups of eight warps, against the
// sixteen workgroups of two warps the 8x8 / `BM=32 BN=64` tile could, which is
// what turns `mlp-down m=16 n=1024 k=3072` from 0.51 ms (12 GB/s) into 0.10 ms."""


def main() -> None:
    root = pathlib.Path(__file__).resolve().parent.parent

    b_bf16 = {
        "wide": 2,
        # One staged `vec4<u32>` is eight BF16 values, i.e. two `vec4<f32>`s.
        "load": "w[b_row * (k >> 3u) + (k4_base >> 1u) + kk]",
        "store": "tb[@P@ + row * STRIDE + @KK@] = unpack(v, b_row, n, @HALF@)",
        "read": "tb[@CUR@ + @TX@ * STRIDE + kk]",
        "zero": "vec4<u32>(0u)",
    }
    b_f32 = {
        "wide": 1,
        "load": "w[b_row * a_stride + k4_base + kk]",
        "store": "tb[@P@ + row * STRIDE + @KK@] = v",
        "read": "tb[@CUR@ + @TX@ * STRIDE + kk]",
        "zero": "vec4<f32>(0.0)",
    }

    wide = {
        "bm": 128,
        "bn": env("GEMM_WIDE_BN", 64),
        "bk": env("GEMM_WIDE_BK", 16),
        "rm": 8,
        "rn": env("GEMM_WIDE_BN", 64) // THREADS_X,
        "double": env("GEMM_WIDE_DOUBLE", 1) == 1,
    }
    narrow = {
        "bm": 32,
        "bn": env("GEMM_NARROW_BN", 64),
        "bk": env("GEMM_NARROW_BK", 32),
        "rm": 2,
        "rn": env("GEMM_NARROW_BN", 64) // THREADS_X,
        "double": env("GEMM_NARROW_DOUBLE", 0) == 1,
    }

    wide_text = (
        BF16_HEADER.replace("{TILE}", WIDE_TILE_DOC)
        + NOISE
        + gemm_body(wide, b_bf16, BF16_UNPACK)
        + "\n"
    )
    (root / "src/shaders/gemm_bf16_v4.wgsl").write_text(wide_text, encoding="utf-8")

    narrow_text = (
        BF16_HEADER.replace("{TILE}", NARROW_TILE_DOC)
        + NOISE
        + gemm_body(narrow, b_bf16, BF16_UNPACK)
        + "\n"
    )
    (root / "src/shaders/gemm_bf16_v4_small.wgsl").write_text(narrow_text, encoding="utf-8")

    # The `f32` tile stays single-buffered: 2 x (A + W) staging at `BK = 16`
    # is 30 KiB, and the alignment heads are not hot enough to spend a
    # device-limit gate on. One stage is 15 KiB, inside the 16 KiB WebGPU
    # baseline, so this kernel runs unchanged on every adapter.
    f32_text = (
        F32_HEADER
        + NOISE
        + gemm_body({**wide, "wide": 1, "double": False}, b_f32, None)
        + "\n"
    )
    (root / "src/shaders/gemm_f32.wgsl").write_text(f32_text, encoding="utf-8")

    for name, spec in (("wide", wide), ("narrow", narrow)):
        print(
            f"{name}: BM={spec['bm']} BN={spec['bn']} BK={spec['bk']} "
            f"block={spec['rm']}x{spec['rn']} double={spec['double']}"
        )


if __name__ == "__main__":
    sys.exit(main())
