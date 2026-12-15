# macOS / Apple Silicon performance

This note records why the `wgpu` engine was 3-4x slower on Apple GPUs than on the
Vulkan/Pascal reference (NVIDIA P104-100 + RTX 1070 + Intel iGPU), what was
changed, how much headroom is left, and how to re-tune on a new Apple chip
(M5, M6, ...) without touching the numerics.

## 1. Root cause: the portable GEMM ladder is the wrong ladder on Metal

`src/gemm_wgsl.rs` generates every dense projection from a small table of
workgroup tiles. That table was measured on Vulkan/Pascal, DX12/Turing and an
Intel iGPU, where the **k-major `128x128x16`** tile (`k128`) wins, so it was the
first tier on every adapter.

Apple GPUs are the opposite: the k-major staging (a transpose into workgroup
memory) plus the padded `vec4<u32>` decode costs 4-6x more than the plain
row-major tiles.

`ct-bench --micro`, `ffn-gate-up n=7680 k=1280`, Apple M4 (10-core GPU, 32 KiB
workgroup storage), GFLOP/s:

| tier | m=375 | m=1500 | m=3840 |
|---|---:|---:|---:|
| `k128` (k-major `8x8`, 16.5 KiB) | 251 | 239 | 244 |
| `k128-tight` (k-major, 16 KiB) | 243 | 222 | 229 |
| `small` (row-major `4x4`, 10 KiB) | 1075 | 1096 | 1146 |
| `wide-tight` (row-major `8x8`, 16 KiB) | 1162 | 1140 | 1132 |
| `tall` (row-major `8x4`, 15 KiB) | 1302 | 1288 | 1273 |
| `tall-tight` (row-major `8x4`, 12 KiB) | 1358 | 1362 | 1345 |
| `tall-double` (2 buffer lines, 30 KiB) | 495 | 499 | 503 |

Two things stand out:

* Row-major beats k-major by **5.3x** for the same arithmetic.
* A 30 KiB tile halves occupancy on a 32 KiB Apple GPU and costs another 2.6x,
  which is why the padded/tight 12-16 KiB tiles are the interesting ones.

## 2. The fix (all of it backend- and limit-derived, no chip names)

1. **Per-backend ladder** — `gemm_wgsl::tiers_for(limit, row_major)` and
   `GpuContext::gemm_row_major()` (true for Metal, false for Vulkan/DX12/GL).
   Metal compiles `ROW_MAJOR_TILES = [row-192x64-tight, tall, small]`; every
   other backend keeps `TILES = [k128, k128-tight, small]` exactly as before.
2. **Shape-aware tier pick** — `pick_tile` keeps the first (fastest) tier whose
   row tile pads `M` by at most 25%; on the row-major ladder it additionally
   requires either enough parallelism (at least four row tiles or 96
   workgroups) or a weight matrix that fits the 16 MiB cache budget (counted
   in the checkpoint's own dtype). That lets a short 15 s / 188-frame clip
   drop to the 64-row tile (3 row tiles, 108 workgroups) instead of one
   192-row tile, while keeping the wide tile for the 2B's 20-39 MB projections
   and for long batches. A 15 s clip has 188 encoder frames: the 192-row tile
   covers them with 2% padding, while the 128-row tile rounds up to 256 (36%).
   The k-major ladder (Vulkan/DX12/GL) keeps the plain first-fitting-tier pick.
   Measured end to end on an M4:

   | clip | `row-192x64-tight` | `tall` | `small` |
   |---|---:|---:|---:|
   | 15 s (188 frames) | **685-704 ms** | 950-952 ms | 776-797 ms |
   | 30 s (375 frames) | **1.35-1.39 s** | 1.52 s | 1.66 s |
   | 176 s | **8.71 s** | 10.0 s | 11.0 s |
3. `warm_int8` uses the same adapter ladder, so a quantized checkpoint keeps the
   ranking.
4. The generator now asserts `bm * k4 % threads == 0`: a tile whose A staging
   does not divide evenly writes into the B region behind it. (A `96x64` probe
   tile hit exactly that and produced different transcripts — caught by the
   parity diff below, not by the compiler.)

Numerics: every tile walks `k` in the same order (16-wide stages, `f32` FMA) and
only changes which output element a thread owns, so all tiers are
**bit-identical**. Verified by diffing the full `--json --timestamps 10ms`
output (text, chunk texts, word timings, align error) between the k-major
baseline and the new ladder on English and Chinese clips, and on `align`.

## 3. Measured result (2B checkpoint, M4 base, 16 GB)

`cohere-transcribe transcribe --model ./models/cohere-transcribe-2.0 --timings`
(the "before" column is the original k-major ladder forced with
`CT_GEMM_TIERS=all CT_GEMM_TILE=k128`, which is what the default dispatched):

| clip | before (k-major) | after (Metal ladder) | speedup |
|---|---:|---:|---:|
| `15s_en.wav` | 4.66 s · 3.2x | **1.04 s · 14.4x** | 4.5x |
| `30s_zh.wav` | 8.36 s · 3.6x | **2.39 s · 12.6x** | 3.5x |
| `90s_ja.wav` | 25.2 s · 3.5x | **5.25 s · 17.0x** | 4.8x |
| `180s_en.wav` | 58.7 s · 3.0x | **10.2 s · 17.3x** | 5.8x |
| `align 15s_en` (10 ms) | 2.40 s · 6.3x | **0.44 s · 34.2x** | 5.5x |

Encoder/decode split at 15 s: `encode 705 ms`, `decode 315 ms`, preprocess
20 ms. The long clips are encode-dominated (176 s: encode 8.75 s, decode
1.41 s).

## 4. How much headroom is left? (measured hardware ceiling)

The remaining gap to the P104-100 numbers is hardware, not the kernel:

| probe | M4 (10-core) | P104-100 |
|---|---:|---:|
| Pure register FMA peak (`coopmat-probe --bin peak`) | **3.25 TFLOP/s** | 6.6 TFLOP/s |
| Best f32 GEMM tile, `n=7680 k=1280` | 1.36 TFLOP/s (42% of peak) | 2.8-3.1 TFLOP/s (43% of peak) |
| `simdgroup_matrix` GEMM (`coopMultiplyAdd`, 128x64 tile) | 1.50 TFLOP/s | n/a |
| Memory bandwidth | ~120 GB/s | ~256 GB/s |

`wgpu 30` does expose Metal's `simdgroup_matrix` (`EXPERIMENTAL_COOPERATIVE_MATRIX`,
`coop_mat8x8<f32,A>` + `coopMultiplyAdd`), and a naive 8x8x8 f32 kernel reaches
1.5 TFLOP/s — i.e. **no extra f32 throughput**: Apple's matrix path is emulated
on the same ALUs, so it cannot break the 42%-of-peak ceiling the shared-memory
tiles already reach.

Both platforms sit at the same fraction of their own peak, so the 2B encoder is
inherently ~2x slower on an M4 and the decoder (bandwidth-bound: the 2B decoder
streams ~334 MB of weights per token) is ~2x slower again. Matching the
P104-100's 30.94x on a 15 s / 2B clip would require ~2.8 TFLOP/s (86% of this
GPU's measured FP32 peak), which no f32 kernel on this adapter reaches.
Going further needs a numerics change (f16 activations), which this project
keeps off by default; INT8 weights are supported as an optional checkpoint
(`scripts/quantize_int8.py`, `gemm_i8`/`gemv_i8`), with quantization error the
reference checkpoint does not have.

## 5. Tuning knobs

| variable | effect |
|---|---|
| `CT_GEMM_FAMILY=row\|kmajor` | force the row-major or k-major ladder |
| `CT_GEMM_TIERS=all` | compile every tier (adapter ladder first, then experimental) for `ct-bench --micro` |
| `CT_GEMM_TILE=<name>` | force one compiled tier: `row-192x64-tight`, `tall`, `tall-tight`, `wide-tight`, `small`, `k128`, ... |
| `CT_TILE_TRACE=1` | print the tier `pick_tile` chose for every dispatch |
| `CT_LOAD_TRACE=1` | print load/compile/upload timings |
| `CT_FLASH_SUB`, `CT_FLASH_TILE` | FlashAttention subgroup/tile overrides |

## 6. Re-tuning on a new chip (M6, or a different vendor)

The choice only depends on the backend and `adapter.limits()`, so a new Apple
chip automatically gets the row-major ladder and the padding-aware pick. To
confirm or improve it:

```bash
# 1. Every tier's raw throughput on this adapter.
CT_GEMM_TIERS=all cargo run --release --features internals --bin ct-bench -- \
  --model ./models/cohere-transcribe-2.0 --micro | grep -A12 '^k128'

# 2. End-to-end effect of a candidate on the real encoder.
CT_TILE_TRACE=1 CT_GEMM_TIERS=all CT_GEMM_TILE=row-192x64-tight \
  cohere-transcribe transcribe --model ./models/cohere-transcribe-2.0 --timings ./audio.wav

# 3. If another tile wins on that chip, reorder ROW_MAJOR_TILES in
#    src/gemm_wgsl.rs (the ladder order is the per-element speed ranking
#    `pick_tile` trusts).
```

Because every tier is bit-identical, step 2 can compare timings only; no
transcript/timestamp diff is needed — but run one `--json --timestamps 10ms`
diff when *adding a new tile shape*, as the `96x64` case above shows.

## 7. Not implemented (needs a numerics change)

### Why "just store the weights as f16" is not a lever

The official checkpoints are **BF16**, not f16 and not f32: `config.json` says
`"dtype": "bfloat16"`, and the 2B `model.safetensors` header has 1,779 BF16
tensors (2.147 B elements = 4.29 GB) plus 48 I64 batch-norm counters. The engine
copies BF16 pairs straight to the GPU as `u32` words and widens them to `f32`
losslessly in the shader, so:

* BF16 and F16 are both 2 bytes per element — **global traffic does not change**.
* Only the *workgroup* staging is `f32` today. Staging the weight operand as
  `f16` is exact for the checkpoint's normal-range values, but for the
  `192x64` tile it only shrinks 16,384 B to 14,336 B (the activation operand
  must stay `f32`), which does not change how many workgroups fit a 32 KiB
  Apple core. That is a few percent at best, not the 2x people expect.
* F16 *arithmetic* (activations rounded to f16, `simdgroup_half8x8` MMA) would
  roughly double the encoder on Apple, at a real precision cost: 10-bit
  mantissas on every GEMM input, which can change tokens. That is the line this
  project does not cross.

The rest:
* **f16 activations + `simdgroup_half8x8` MMA** — would roughly double the
  encoder (Apple runs f16 ALU at 2x f32), but rounds every activation and GEMM
  input to f16 (10-bit mantissa), so transcripts could change.
* **int8 weights** (`scripts/quantize_int8.py`, `gemm_i8`, `gemv_i8`) —
  implemented as an optional exported checkpoint: halves file size and
  resident VRAM, at a quantization error the reference checkpoint does not
  have (cosine gate 0.99 per tensor, a few token diffs on the sample).
* **Real subgroup width probe** — `wgpu` reports Metal's subgroup range as
  `[4, 64]`, so `subgroup_xor8_enabled()` is false and the 2B encoder keeps its
  streaming attention (head_dim 160 does not fit a 32 KiB `smem` flash tile).
  The online softmax is only reference-equivalent (~1e-7), not bit-exact.
* **NEON CPU fallback** — implemented in `cpu_ops` (`widen_row`, `dot_bf16_row`,
  `dot_f32`, `axpy_f32`), using multiply-then-add so the results stay
  bit-identical to the scalar loops. The GPU path is still much faster, so this
  only matters for `--backend cpu`.
