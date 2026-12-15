//! The generated BF16/F32 tiled GEMM.
//!
//! `C[M, N] = (A[M, K] @ W[N, K]^T + bias[N]) * alpha + beta * C[M, N]`
//!
//! One `BM x BN` output tile per 256-thread workgroup over `BK = 16`-deep stages
//! of workgroup storage, with `TM x TN` outputs per thread.
//!
//! # Layout
//!
//! Both operands are staged **row-major along `k`** — one `vec4<f32>` holds four
//! consecutive `k` of one row — because that is the direction the global operands
//! are contiguous in, so *both* staging stores are pure `vec4` copies and no
//! transpose is ever needed:
//!
//! * `A` row `r` lives at `ta[r * (BK/4 + pad) + k/4]`.
//! * `W` row `n` lives at `tb[n * (BK/4 + pad) + k/4]`. A packed BF16 `vec4<u32>`
//!   is eight `k` of one row, i.e. exactly two adjacent `vec4<f32>` slots.
//!
//! A thread owns the columns `tx + 16 * j` (`j < TN`), i.e. **interleaved by the
//! 16 column groups** rather than adjacent. That single choice is what makes the
//! inner loop conflict free with a row-major tile: two lanes of a warp are then
//! `BK/4 + pad` `vec4`s apart, so an odd `pad` spreads eight lanes across all 32
//! banks (`5 * 4 = 20` banks apart) instead of landing them all in one bank group
//! the way adjacent columns (`TN * stride`, always a multiple of 32) would.
//! `A`'s reads depend only on the row group, so they broadcast to sixteen lanes.
//!
//! # Staged rows
//!
//! `pad` widens every row by one `vec4` (512 B per operand). Without it the wide
//! tile is exactly 16 KiB — the WebGPU baseline — at the cost of a two-way
//! conflict on the `W` reads, which is why both variants exist and the ladder
//! picks per adapter.
//!
//! # Pipelining
//!
//! With `prefetch` the next stage's global loads are issued into
//! `pfa*`/`pfb*` registers before this stage's FMAs, so the DRAM latency
//! overlaps the arithmetic. With `lines == 2` the next stage is written into the
//! other buffer line, which halves the barrier count. Both cost registers, and
//! the register file is what limits occupancy on a 32-bit SIMD GPU, so the
//! generator emits all four combinations and the tier ladder keeps whichever
//! measures fastest.
//!
//! # Epilogue
//!
//! `(acc + bias) * alpha + beta * C`, so a Macaron half-layer's
//! `ff_scale * (x @ W^T + bias) + residual` is one dispatch that writes straight
//! into the residual buffer.

/// What the epilogue computes beyond `(acc + bias) * alpha + beta * C`.
///
/// The activation form is only generated where a caller fuses GELU or SiLU into
/// the store; a plain GEMM emits neither the functions nor the two uniform
/// branches, which is one fewer thing for every driver's register allocator to
/// keep live across the 64-accumulator inner loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Epilogue {
    /// `(acc + bias) * alpha + beta * C` only.
    Plain,
    /// The same, then GELU or SiLU on `p.flags`.
    Activation,
}

impl Epilogue {
    fn has_activation(self) -> bool {
        matches!(self, Self::Activation)
    }
}

/// How one weight row is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Weight {
    /// The checkpoint's packed BF16: two values per `u32`, `[n, k/2]`. Both
    /// halves are widened losslessly with `bitcast<f32>(w << 16u)` /
    /// `bitcast<f32>(w & 0xFFFF0000u)`; nothing is ever computed in f16.
    Bf16,
    /// `f32` `[n, k]`, which is how the alignment heads are stored.
    F32,
    /// Per-row symmetric INT8 `[n, k]`: packed 16 per `vec4<u32>` stage
    /// load, unpacked to raw i8-as-f32 during staging; the per-row
    /// `scales[]` entry (binding 5) factors out of the k reduction and
    /// applies in the epilogue, so staging pays no per-element multiply.
    I8,
}

impl Weight {
    /// Bytes one weight element occupies in global memory.
    pub fn element_bytes(self) -> usize {
        match self {
            Self::Bf16 => 2,
            Self::F32 => 4,
            Self::I8 => 1,
        }
    }

    fn stage_type(self) -> &'static str {
        match self {
            Self::Bf16 | Self::I8 => "vec4<u32>",
            Self::F32 => "vec4<f32>",
        }
    }

    fn zero(self) -> &'static str {
        match self {
            Self::Bf16 | Self::I8 => "vec4<u32>(0u)",
            Self::F32 => "vec4<f32>(0.0)",
        }
    }

    /// `vec4` chunks one weight row holds per stage: two per packed BF16
    /// word, one per four `f32`, one per sixteen int8 values.
    fn row_chunks(self, bk: usize) -> usize {
        match self {
            Self::Bf16 => bk / 8,
            Self::F32 => bk / 4,
            Self::I8 => bk / 16,
        }
    }

    /// Global `k` values one staged chunk covers.
    fn chunk_k(self) -> usize {
        match self {
            Self::Bf16 => 8,
            Self::F32 => 4,
            Self::I8 => 16,
        }
    }
}

/// How the workgroup tile is laid out in workgroup storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Layout {
    /// Row-major: one `vec4<f32>` holds four consecutive `k` of one row.
    RowMajor,
    /// K-major: one `vec4<f32>` holds **four consecutive rows at one `k`**, so
    /// a thread's operand read is one `vec4` and the tile transposes during
    /// staging. See [`k_source`].
    KMajor,
}

/// One workgroup tile shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Tile {
    /// Output rows per workgroup.
    pub bm: usize,
    /// Output columns per workgroup.
    pub bn: usize,
    /// Reduction depth staged per iteration.
    pub bk: usize,
    /// Output rows per thread.
    pub tm: usize,
    /// Output columns per thread.
    pub tn: usize,
    /// Widen every staged row by one `vec4` of padding.
    pub pad: bool,
    /// Row-major staging or k-major planes.
    pub layout: Layout,
    /// Staging buffer lines per workgroup: `1` overwrites the tile it just read
    /// (two barriers per stage), `2` writes the other one (one barrier, twice the
    /// workgroup storage).
    pub lines: usize,
    /// Stage the next tile through registers so its global loads overlap this
    /// stage's FMAs.
    pub prefetch: bool,
}

impl Tile {
    /// The k-major `128x128x16` tile with the padded (`33`) plane stride:
    /// **16,896 B** of workgroup storage, and the one tier every measurement
    /// here wants. See [`k_source`] for why the padding is what makes both the
    /// staging stores and the inner-loop reads bank-conflict-free at once.
    pub const K128: Self = Self {
        bm: 128,
        bn: 128,
        bk: 16,
        tm: 8,
        tn: 8,
        pad: true,
        layout: Layout::KMajor,
        lines: 1,
        prefetch: true,
    };
    /// [`Self::K128`] with the plane stride left at `32`: exactly 16,384 B, so
    /// it is the widest k-major tile a WebGPU-baseline (16 KiB) adapter can
    /// create, at the cost of a 2-way conflict on every shared read.
    pub const K128_TIGHT: Self = Self {
        pad: false,
        ..Self::K128
    };
    /// [`Self::K128`] double-buffered: 33,792 B, one barrier per stage instead
    /// of two.
    pub const K128_DB: Self = Self {
        lines: 2,
        ..Self::K128
    };
    /// The k-major `64x64x16` tile: `4x4` outputs per thread, **8,704 B**
    /// padded / 8,192 B tight, for shapes a 128-wide tile would mostly pad.
    pub const K64: Self = Self {
        bm: 64,
        bn: 64,
        bk: 16,
        tm: 4,
        tn: 4,
        pad: true,
        layout: Layout::KMajor,
        lines: 1,
        prefetch: true,
    };
    /// The row-major tile the k-major tiers replace: `8x8` outputs per thread.
    pub const WIDE: Self = Self {
        bm: 128,
        bn: 128,
        bk: 16,
        tm: 8,
        tn: 8,
        pad: true,
        layout: Layout::RowMajor,
        lines: 1,
        prefetch: false,
    };
    /// [`Self::WIDE`] without the row padding: exactly 16 KiB.
    pub const WIDE_TIGHT: Self = Self {
        pad: false,
        ..Self::WIDE
    };
    /// Half the columns: `8x4` outputs per thread, 15 KiB padded.
    pub const TALL: Self = Self {
        bm: 128,
        bn: 64,
        bk: 16,
        tm: 8,
        tn: 4,
        pad: true,
        layout: Layout::RowMajor,
        lines: 1,
        prefetch: false,
    };
    /// [`Self::TALL`] double-buffered: one barrier per stage.
    pub const TALL_DOUBLE: Self = Self {
        lines: 2,
        ..Self::TALL
    };
    /// [`Self::TALL`] with register staging.
    pub const TALL_PREFETCH: Self = Self {
        prefetch: true,
        lines: 2,
        ..Self::TALL
    };
    /// The `M`- or `N`-short tile: `4x4` per thread, 10 KiB.
    pub const SMALL: Self = Self {
        bm: 64,
        bn: 64,
        bk: 16,
        tm: 4,
        tn: 4,
        pad: true,
        layout: Layout::RowMajor,
        lines: 1,
        prefetch: false,
    };
    /// [`Self::SMALL`] without the row padding: 8 KiB, four workgroups per
    /// 32 KiB Apple core.
    pub const SMALL_TIGHT: Self = Self {
        pad: false,
        ..Self::SMALL
    };
    /// [`Self::SMALL`] with register prefetch of the next stage.
    pub const SMALL_PF: Self = Self {
        prefetch: true,
        ..Self::SMALL
    };
    /// [`Self::TALL`] with a `bk = 32` stage: half the barriers, 27 KiB.
    pub const TALL_BK32: Self = Self {
        bk: 32,
        ..Self::TALL
    };
    /// `192x64` unpadded: one row tile covers a 188-frame encoder batch (2%
    /// waste) where the 128-row tile rounds to 256 (36%). `16 KiB`, so two
    /// workgroups per 32 KiB Apple core.
    pub const ROW_192X64_TIGHT: Self = Self {
        bm: 192,
        tm: 12,
        pad: false,
        ..Self::TALL
    };
    /// [`Self::TALL`] without the row padding: 12 KiB, at a 2-way conflict.
    pub const TALL_TIGHT: Self = Self {
        pad: false,
        ..Self::TALL
    };
    /// [`Self::TALL_BK32`] without the row padding: 24 KiB.
    pub const TALL_BK32_TIGHT: Self = Self {
        pad: false,
        ..Self::TALL_BK32
    };
    /// [`Self::TALL_TIGHT`] with the next stage staged through registers: the
    /// global weight loads overlap this stage's FMAs without a second buffer
    /// line, so the tile still fits two workgroups per Apple GPU core.
    pub const TALL_TIGHT_PF: Self = Self {
        prefetch: true,
        ..Self::TALL_TIGHT
    };
    /// [`Self::TALL`] rotated: `64x128` with `4x8` outputs per thread, so the
    /// `W` operand is read once per eight columns. 15 KiB like [`Self::TALL`].
    pub const ROW_64X128: Self = Self {
        bm: 64,
        bn: 128,
        tm: 4,
        tn: 8,
        ..Self::TALL
    };

    /// `vec4<f32>` chunks along `k` in one staged row.
    pub fn k4(self) -> usize {
        self.bk / 4
    }

    /// `vec4<f32>` slots of one staged row, padding included.
    fn stride(self) -> usize {
        self.k4() + usize::from(self.pad)
    }

    /// Threads in one workgroup: always 256.
    pub fn threads(self) -> usize {
        (self.bm / self.tm) * (self.bn / self.tn)
    }

    /// `vec4<f32>` slot groups along one k-plane of a k-major tile, padding
    /// included: `BM/4 + pad`, i.e. 33 for the padded `128x128` tile.
    pub fn plane_stride(self) -> usize {
        self.bm / 4 + usize::from(self.pad)
    }

    /// Workgroup storage this tile needs.
    pub fn storage_bytes(self) -> usize {
        match self.layout {
            Layout::RowMajor => (self.bm + self.bn) * self.stride() * 16 * self.lines,
            // `BK` planes, each `BM/4` `vec4` slots per operand.
            Layout::KMajor => 2 * self.bk * self.plane_stride() * 16 * self.lines,
        }
    }

    /// The stable name `CT_GEMM_TILE` selects a tier with.
    pub fn name(self) -> &'static str {
        match self {
            Self::K128 => "k128",
            Self::K128_TIGHT => "k128-tight",
            Self::K128_DB => "k128-db",
            Self::K64 => "k64",
            Self::WIDE => "wide",
            Self::WIDE_TIGHT => "wide-tight",
            Self::TALL => "tall",
            Self::TALL_DOUBLE => "tall-double",
            Self::TALL_PREFETCH => "tall-prefetch",
            Self::TALL_BK32 => "tall-bk32",
            Self::TALL_TIGHT => "tall-tight",
            Self::TALL_BK32_TIGHT => "tall-bk32-tight",
            Self::ROW_64X128 => "row-64x128",
            Self::TALL_TIGHT_PF => "tall-tight-pf",
            Self::SMALL_TIGHT => "small-tight",
            Self::SMALL_PF => "small-pf",
            Self::ROW_192X64_TIGHT => "row-192x64-tight",
            _ => "small",
        }
    }

    pub fn label(self) -> String {
        format!(
            "{}x{}x{}_{}x{}{}{}{}",
            self.bm,
            self.bn,
            self.bk,
            self.tm,
            self.tn,
            if self.layout == Layout::KMajor {
                "+km"
            } else {
                ""
            },
            if self.lines == 2 { "+db" } else { "" },
            if self.prefetch { "+pf" } else { "" }
        )
    }
}

/// Every tier the generator can emit, in the order the selection prefers them.
///
/// This is the measured ladder, not a guess. `ffn-gate-up n=4608 k=768`,
/// GFLOP/s at `m = 1500 / 3840`, on three adapters:
///
/// | tier | Vulkan P104 | DX12 GTX 1070 | Intel iGPU |
/// | --- | --- | --- | --- |
/// | `k128` (k-major `8x8`, 16.5 KiB) | 2829 / 2983 | **2896 / 3095** | **644 / 797** |
/// | `tall-double` (row-major `8x4`, 30 KiB) | **3011 / 3133** | 2404 / 2493 | 563 / 453 |
/// | `small` (row-major `4x4`, 10 KiB) | 2534 / 2629 | 2549 / 2629 | 376 / 579 |
///
/// The k-major tile wins on two of the three (by 19% and 14..76%) and loses 4-5%
/// on Vulkan/Pascal. That is the portable trade to take: it is also the only
/// tier that fits a 16 KiB WebGPU-baseline adapter at full `8x8` width, and it
/// needs half the workgroup storage of `TALL_DOUBLE`, so more workgroups fit per
/// SM everywhere. The row-major `SMALL` tile stays for the narrow shapes (`M` or
/// `N` under 64) a 128-wide tile would mostly pad.
///
/// This is the ladder for every backend except Metal, which runs
/// [`ROW_MAJOR_TILES`] instead (see [`tiers_for`]).
pub const TILES: [Tile; 3] = [Tile::K128, Tile::K128_TIGHT, Tile::SMALL];

/// The tiers the generator can additionally emit for benchmarking
/// (`CT_GEMM_TIERS=all`): the double-buffered and 64-wide k-major tiles, the
/// row-major `8x8`/`8x4` tiles the k-major ladder replaced (`CT_GEMM_TILE=wide`,
/// `tall-double`, ... still select them), and the row-major `bk = 32` /
/// `64x128` / unpadded variants measured against [`ROW_MAJOR_TILES`] on Metal.
pub const EXTRA_TILES: &[Tile] = &[
    Tile::K128_DB,
    Tile::K64,
    Tile::WIDE,
    Tile::WIDE_TIGHT,
    Tile::TALL,
    Tile::TALL_DOUBLE,
    Tile::TALL_PREFETCH,
    Tile::TALL_BK32,
    Tile::TALL_TIGHT,
    Tile::TALL_BK32_TIGHT,
    Tile::ROW_64X128,
    Tile::TALL_TIGHT_PF,
    Tile::SMALL_TIGHT,
    Tile::SMALL_PF,
    Tile::ROW_192X64_TIGHT,
    Tile::SMALL,
];

/// The row-major ladder Metal adapters run, widest first.
///
/// Apple GPUs execute the row-major tiles several times faster than the k-major
/// ones: on an M4 at `ffn-gate-up n=7680 k=1280`, `tall` measures
/// 1288-1302 GFLOP/s and `small` 1075-1146, against 222-251 for the k-major
/// `k128` (`ct-bench --micro`, `CT_GEMM_TIERS=all`).
///
/// `row-192x64-tight` leads because the encoder's real batches are 188 / 375 /
/// 1500 frames: one, two and eight of its row tiles cover them with 2% padding,
/// while the 128-row tile rounds 188 up to 256 (36%). End to end on an M4 that
/// is 685-704 ms against 950-952 (`tall`) for a 15 s clip, 1.35-1.39 s against
/// 1.52 s at 30 s, and 8.71 s against 10.0 s at 176 s. `tall` and `small` stay
/// as fallbacks for an adapter whose storage limit cannot hold it.
///
/// The arithmetic is identical either way: every tile walks `k` in the same
/// order and accumulates in `f32`, so the outputs are bit-identical.
pub const ROW_MAJOR_TILES: [Tile; 3] = [Tile::ROW_192X64_TIGHT, Tile::TALL, Tile::SMALL];

/// The tile ladder one adapter can launch: every tier whose workgroup storage
/// fits `max_compute_workgroup_storage_size`, in preference order.
///
/// `row_major` selects [`ROW_MAJOR_TILES`] (Metal) instead of [`TILES`]; the
/// caller derives it from the adapter (`GpuContext::gemm_row_major`).
pub fn tiers_for(max_workgroup_storage: usize, row_major: bool) -> Vec<Tile> {
    let default = if row_major {
        ROW_MAJOR_TILES.as_slice()
    } else {
        TILES.as_slice()
    };
    // `CT_GEMM_TIERS` only *adds* the experimental tiers, appended after the
    // adapter's own ladder, so a measurement run still dispatches the same
    // default every other run does.
    let mut table: Vec<Tile> = default.to_vec();
    if std::env::var_os("CT_GEMM_TIERS").is_some() {
        // Both families, so a measurement run can compare the k-major tiles
        // against the adapter's own ladder.
        for tile in TILES.iter().copied().chain(EXTRA_TILES.iter().copied()) {
            if !table.contains(&tile) {
                table.push(tile);
            }
        }
    }
    let out: Vec<Tile> = table
        .into_iter()
        .filter(|tile| tile.storage_bytes() <= max_workgroup_storage)
        .collect();
    if out.is_empty() {
        vec![Tile::SMALL]
    } else {
        out
    }
}

/// [`tiers_for`] with the portable (k-major-preferred) ladder.
pub fn tiers(max_workgroup_storage: usize) -> Vec<Tile> {
    tiers_for(max_workgroup_storage, false)
}

/// Emits the WGSL for one tile and weight kind.
pub fn source(tile: Tile, weight: Weight) -> String {
    source_with(tile, weight, Epilogue::Activation, false)
}

/// Emits the WGSL for one tile, weight kind, epilogue and store form.
///
/// `vector` asks for the coalesced `vec4<f32>` epilogue, which only the k-major
/// tiles can emit (a thread there owns four **contiguous** columns); a row-major
/// tile scatters its columns over the 16-column groups and always stores
/// scalars. The host must only pass `true` when `n % 4 == 0` and the `C`
/// binding offset is a multiple of four elements.
pub fn source_with(tile: Tile, weight: Weight, epilogue: Epilogue, vector: bool) -> String {
    match tile.layout {
        Layout::RowMajor => row_source(tile, weight, epilogue),
        Layout::KMajor => k_source(tile, weight, epilogue, vector),
    }
}

/// Whether this tile can emit the coalesced `vec4` epilogue at all.
pub fn vector_epilogue(tile: Tile) -> bool {
    tile.layout == Layout::KMajor
}

/// The GELU/SiLU pair plus the two uniform branches, or nothing.
fn activation_functions(epilogue: Epilogue) -> &'static str {
    if !epilogue.has_activation() {
        return "";
    }
    "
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

/// SiLU, fused into the epilogue so the subsampler's pointwise projection needs
/// no second pass over its output.
fn silu(v: f32) -> f32 {
    return v / (1.0 + exp(-v));
}
"
}

/// The `p.flags` scalars the epilogue reads, empty when nothing reads them.
fn activation_lets(epilogue: Epilogue) -> &'static str {
    if !epilogue.has_activation() {
        return "";
    }
    "    let gelu_after = (p.flags & 2u) != 0u;\n    let silu_after = (p.flags & 4u) != 0u;\n"
}

/// The two activation branches for one scalar store, indented to `indent`
/// spaces, or nothing for a plain GEMM.
fn activation_stores(epilogue: Epilogue, indent: usize) -> String {
    if !epilogue.has_activation() {
        return String::new();
    }
    let pad = " ".repeat(indent);
    format!("{pad}if (gelu_after) {{ v = gelu(v); }}\n{pad}if (silu_after) {{ v = silu(v); }}\n")
}

/// The same two branches for a `vec4<f32>` store, applied component-wise so the
/// values are bit-identical to the scalar form.
fn activation_stores_vector(epilogue: Epilogue, indent: usize) -> String {
    if !epilogue.has_activation() {
        return String::new();
    }
    let pad = " ".repeat(indent);
    format!(
        "{pad}if (gelu_after) {{\n\
         {pad}    v = vec4<f32>(gelu(v.x), gelu(v.y), gelu(v.z), gelu(v.w));\n\
         {pad}}}\n\
         {pad}if (silu_after) {{\n\
         {pad}    v = vec4<f32>(silu(v.x), silu(v.y), silu(v.z), silu(v.w));\n\
         {pad}}}\n"
    )
}

/// Emits the row-major WGSL for one tile and weight kind.
fn row_source(tile: Tile, weight: Weight, epilogue_kind: Epilogue) -> String {
    let Tile {
        bm,
        bn,
        bk,
        tm,
        tn,
        lines,
        prefetch,
        ..
    } = tile;
    let k4 = tile.k4();
    let stride = tile.stride();
    let rows = bm / tm;
    let groups = bn / tn;
    let threads = tile.threads();
    let chunks = weight.row_chunks(bk);
    let chunk_k = weight.chunk_k();
    assert_eq!(threads, 256, "a tile is one 256-thread workgroup");
    assert_eq!(rows, 16, "the thread grid is 16 row groups tall");
    assert_eq!(groups, 16, "the thread grid is 16 column groups wide");
    // Every staged A slot must land on a row inside `A4`: the staging hands out
    // `ceil(bm * k4 / threads)` rounds of `threads` slots, so a `bm` whose
    // `bm * k4` is not a multiple of `threads` writes the leftover slots into
    // the `B4` region behind it (and races the B stores).
    assert_eq!(
        (bm * k4) % threads,
        0,
        "{}: bm * k4 must be a multiple of {threads}",
        tile.label()
    );
    assert!(self::validate_cols(tn), "TN must divide the tile");
    assert!(matches!(lines, 1 | 2));

    let a_reads = (bm * k4).div_ceil(threads);
    let weight_slots = bn * chunks;
    let weight_reads = weight_slots.div_ceil(threads);

    // ---- staging ---------------------------------------------------------
    let mut a_load = String::new();
    let mut a_decl = String::new();
    for r in 0..a_reads {
        let slot = format!("lane + {}u", 256 * r);
        a_decl.push_str(&format!(
            "    var pfa{r} = vec4<f32>(0.0);\n    var pfa_row{r} = 0u;\n    var pfa_k{r} = 0u;\n"
        ));
        a_load.push_str(&format!(
            "    {{\n        let slot = {slot};\n        pfa_k{r} = slot % {k4}u;\n\
             \x20       pfa_row{r} = slot / {k4}u;\n        let grow = m0 + pfa_row{r};\n\
             \x20       pfa{r} = vec4<f32>(0.0);\n\
             \x20       if (grow < p.m && (kb4 + pfa_k{r}) < ak4) {{\n\
             \x20           pfa{r} = a[grow * ak4 + kb4 + pfa_k{r}];\n        }}\n    }}\n"
        ));
    }
    let mut a_store = String::new();
    for r in 0..a_reads {
        a_store.push_str(&format!(
            "        ta[linean + pfa_row{r} * ASTRIDE + pfa_k{r}] = pfa{r};\n"
        ));
    }

    let mut b_load = String::new();
    let mut b_decl = String::new();
    for r in 0..weight_reads {
        let slot = format!("lane + {}u", 256 * r);
        b_decl.push_str(&format!(
            "    var pfb{r} = {};\n    var pfb_col{r} = 0u;\n    var pfb_k{r} = 0u;\n",
            weight.zero()
        ));
        b_load.push_str(&format!(
            "    {{\n        let slot = {slot};\n        if (slot < {weight_slots}u) {{\n\
             \x20           let kw = slot % {chunks}u;\n            pfb_col{r} = slot / {chunks}u;\n\
             \x20           let gcol = n0 + pfb_col{r};\n            pfb{r} = {zero};\n\
             \x20           if (gcol < p.n && (kwb + kw) < kchunks) {{\n\
             \x20               pfb{r} = w[gcol * kchunks + kwb + kw];\n            }}\n\
             \x20           pfb_k{r} = kw * {sub}u;\n        }}\n    }}\n",
            zero = weight.zero(),
            sub = chunk_k / 4
        ));
    }
    let mut b_store = String::new();
    for r in 0..weight_reads {
        let slot = format!("lane + {}u", 256 * r);
        // Threads whose slot is past the tile must not store: their `pfb_col` and
        // `pfb_k` are still zero, so an unguarded store would clobber column 0 of
        // the tile behind the staging barrier.
        b_store.push_str(&format!("        if ({slot} < {weight_slots}u) {{\n"));
        match weight {
            Weight::Bf16 => {
                // Eight `k` of one row are two adjacent `vec4<f32>` slots.
                for half in 0..2 {
                    let mut comps = Vec::new();
                    for e in 0..4 {
                        let value = half * 4 + e;
                        let word = ["x", "y", "z", "w"][value / 2];
                        comps.push(if value % 2 == 0 {
                            format!("lo(pfb{r}.{word})")
                        } else {
                            format!("hi(pfb{r}.{word})")
                        });
                    }
                    b_store.push_str(&format!(
                        "            tb[linebn + pfb_col{r} * BSTRIDE + pfb_k{r} + {half}u] = vec4<f32>({});\n",
                        comps.join(", ")
                    ));
                }
            }
            Weight::F32 => {
                let comps: Vec<String> = ["x", "y", "z", "w"]
                    .iter()
                    .map(|c| format!("pfb{r}.{c}"))
                    .collect();
                b_store.push_str(&format!(
                    "            tb[linebn + pfb_col{r} * BSTRIDE + pfb_k{r}] = vec4<f32>({});\n",
                    comps.join(", ")
                ));
            }
            Weight::I8 => {
                // Sixteen int8 per staged `vec4<u32>`: four words of four
                // bytes, staged as raw i8-as-f32 values; the per-row scale
                // factors out of the k reduction and applies in the
                // epilogue, so staging pays no per-element multiply.
                for wordi in 0..4 {
                    let word = ["x", "y", "z", "w"][wordi];
                    let comps: Vec<String> = (0..4)
                        .map(|b| format!("(f32(bitcast<i32>((((pfb{r}.{word} >> {}u) & 0xFFu) << 24u)) >> 24))", 8 * b))
                        .collect();
                    b_store.push_str(&format!(
                        "            tb[linebn + pfb_col{r} * BSTRIDE + pfb_k{r} + {wordi}u] = vec4<f32>({});\n",
                        comps.join(", ")
                    ));
                }
            }
        }
        b_store.push_str("        }\n");
    }

    // ---- accumulators and the inner loop ---------------------------------
    let mut acc = String::new();
    let mut load_a = String::new();
    let mut load_b = String::new();
    let mut body = String::new();
    for i in 0..tm {
        for j in 0..tn {
            acc.push_str(&format!("    var c{i}{j} = 0.0;\n"));
        }
    }
    // One `vec4<f32>` per row (`A`) and per column (`W`) covers four `k`; both
    // are read per group so a whole stage's operands are in flight together.
    for i in 0..tm {
        load_a.push_str(&format!(
            "            let a{i} = ta[linea + (ty * {tm}u + {i}u) * ASTRIDE + cg];\n"
        ));
    }
    for j in 0..tn {
        load_b.push_str(&format!(
            "            let b{j} = tb[lineb + (tx + {col}u) * BSTRIDE + cg];\n",
            col = 16 * j
        ));
    }
    for c in 0..4 {
        for i in 0..tm {
            for j in 0..tn {
                body.push_str(&format!(
                    "            c{i}{j} = fma(a{i}[{c}u], b{j}[{c}u], c{i}{j});\n"
                ));
            }
        }
    }

    // ---- epilogue ---------------------------------------------------------
    let activation = activation_lets(epilogue_kind);
    let act_store = activation_stores(epilogue_kind, 16);
    let mut epilogue = String::new();
    for i in 0..tm {
        epilogue.push_str(&format!(
            "    let row{i} = m0 + ty * {tm}u + {i}u;\n    if (row{i} < p.m) {{\n\
             \x20       let out{i} = row{i} * p.n;\n"
        ));
        for j in 0..tn {
            let scale_mul = if weight == Weight::I8 {
                " * scales[col]"
            } else {
                ""
            };
            epilogue.push_str(&format!(
                "        {{\n            let col = n0 + tx + {col}u;\n\
                 \x20           if (col < p.n) {{\n                var v = c{i}{j}{scale_mul};\n\
                 \x20               if (has_bias) {{ v = v + bias[col]; }}\n\
                 \x20               v = v * alpha;\n\
                 \x20               if (beta != 0.0) {{ v = v + beta * cc[out{i} + col]; }}\n\
                 {act_store}cc[out{i} + col] = v;\n            }}\n        }}\n",
                col = 16 * j
            ));
        }
        epilogue.push_str("    }\n");
    }

    let unpack = match weight {
        Weight::Bf16 => {
            "\
/// Low half of a packed BF16 pair, widened losslessly to f32.\n\
fn lo(word: u32) -> f32 { return bitcast<f32>(word << 16u); }\n\
/// High half of a packed BF16 pair.\n\
fn hi(word: u32) -> f32 { return bitcast<f32>(word & 0xFFFF0000u); }\n"
        }
        Weight::F32 => "",
        Weight::I8 => {
            "\
/// Sign-extended i8 lane of a packed word, widened to f32.\n\
fn q8(word: u32, shift: u32) -> f32 { let b = (word >> shift) & 0xFFu; return f32(bitcast<i32>(b << 24u) >> 24); }\n"
        }
    };

    let prefetch_load = if prefetch {
        format!("{a_load}{b_load}")
    } else {
        String::new()
    };
    let store_load = if prefetch {
        String::new()
    } else {
        format!("{a_load}{b_load}")
    };
    let pre_store_barrier = if lines == 1 {
        "        workgroupBarrier();\n"
    } else {
        ""
    };

    format!(
        "\
// Generated by `src/gemm_wgsl.rs`: {label}, {weight:?} weights.
//
// {bm}x{bn} output tile, BK={bk} stages of workgroup storage ({kb:.1} KiB),
// {tm}x{tn} outputs per thread over {lines} buffer line(s), {threads} threads.
// The inner loop streams one `k` group at a time: `{tm} + {tn}` operand `vec4`s
// for `{tm} * {tn} * 4` multiply-adds, so no register tile of this shape spills.
struct GemmParams {{
    m: u32,
    n: u32,
    k: u32,
    flags: u32,
    alpha: f32,
    beta: f32,
    _p0: f32,
    _p1: f32,
}};

@group(0) @binding(0) var<uniform> p: GemmParams;
@group(0) @binding(1) var<storage, read> a: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<{stage_type}>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> cc: array<f32>;
{scales_decl}
{unpack}{functions}
const BM: u32 = {bm}u;
const BN: u32 = {bn}u;
const BK: u32 = {bk}u;
/// `vec4<f32>` chunks along `k` in one staged row.
const K4: u32 = {k4}u;
/// `vec4<f32>` slots of one staged row (`K4 + pad`).
const ASTRIDE: u32 = {stride}u;
const BSTRIDE: u32 = {stride}u;
/// Slots of one buffer line.
const ALINE: u32 = {aline}u;
const BLINE: u32 = {bline}u;
/// Column groups across the 16-wide thread grid.
const GROUPS: u32 = {groups}u;

var<workgroup> ta: array<vec4<f32>, {a_shared}>;
var<workgroup> tb: array<vec4<f32>, {b_shared}>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let lane = lid.x;
    let tx = lane % GROUPS;
    let ty = lane / GROUPS;
    let m0 = wid.y * BM;
    let n0 = wid.x * BN;
    /// `vec4<f32>` chunks along `k` in one `A` row of the operand.
    let ak4 = p.k >> 2u;
    /// Weight chunks per weight row.
    let kchunks = p.k / {chunk_k}u;
    let stages = (p.k + BK - 1u) / BK;
{acc}{a_decl}{b_decl}
    var linea = 0u;
    var lineb = 0u;
    var linean = 0u;
    var linebn = 0u;
    // Stage 0 into the first buffer line.
    {{
        let kb4 = 0u;
        let kwb = 0u;
{a_load}{b_load}    }}
{a_store}{b_store}    workgroupBarrier();

    var stage = 0u;
    loop {{
        if (stage >= stages) {{ break; }}
        let next = (stage + 1u) < stages;
        let kb4 = (stage + 1u) * {k4}u;
        let kwb = (stage + 1u) * {chunks}u;
        // This stage reads the line it is in and writes the *other* one, which is
        // what makes the double-buffered tier need only one barrier per stage.
        linea = (stage & 1u) * ALINE * {line_scale};
        lineb = (stage & 1u) * BLINE * {line_scale};
        linean = ((stage + 1u) & 1u) * ALINE * {line_scale};
        linebn = ((stage + 1u) & 1u) * BLINE * {line_scale};
        if (next) {{
{prefetch_load}        }}
        for (var cg = 0u; cg < K4; cg = cg + 1u) {{
{load_a}{load_b}{body}        }}
{pre_store_barrier}        if (next) {{
{store_load}{a_store}{b_store}        }}
        workgroupBarrier();
        stage = stage + 1u;
    }}

    let has_bias = (p.flags & 1u) != 0u;
{activation}    let alpha = p.alpha;
    let beta = p.beta;
{epilogue}}}
",
        label = tile.label(),
        weight = weight,
        kb = tile.storage_bytes() as f64 / 1024.0,
        stage_type = weight.stage_type(),
        chunk_k = chunk_k,
        chunks = chunks,
        aline = bm * stride,
        bline = bn * stride,
        a_shared = bm * stride * lines,
        b_shared = bn * stride * lines,
        line_scale = lines - 1,
        functions = activation_functions(epilogue_kind),
        scales_decl = if weight == Weight::I8 {
            "@group(0) @binding(5) var<storage, read> scales: array<f32>;\n"
        } else {
            ""
        },
        activation = activation,
    )
}

/// The column interleave only works when a thread's columns are exactly the
/// 16-column groups it touches.
fn validate_cols(tn: usize) -> bool {
    (1..=16).contains(&tn)
}

// ---------------------------------------------------------------------------
// The k-major generator
// ---------------------------------------------------------------------------

const COMPONENTS: [&str; 4] = ["x", "y", "z", "w"];

/// Emits the k-major `BM x BN x 16` WGSL for one tile and weight kind.
///
/// # Why k-major, and why the even/odd plane split
///
/// The row-major tile stages one `vec4<f32>` per row along `k`, so an `8x8`
/// register tile has to hold eight `A` **and** eight `W` `vec4`s at once (`16`
/// operand registers) on top of its 64 accumulators, and the sum spills. This
/// generator stages the tile the other way round instead — one `vec4<f32>` is
/// **four consecutive rows at one `k`** — so a thread's whole `A` operand for one
/// `k` is two `vec4`s (`ty` and `ty + BM/8`, i.e. the two 64-row halves) and its
/// whole `W` operand is two more. The staging side pays for that with a
/// transpose, which is where the pair layout comes in: a thread loads **one
/// `vec2<f32>` per row** (two adjacent `k`, a single 64-bit load) for four rows,
/// i.e. 4 `vec2` = 8 registers, and the `u32`/`vec2` weight pair is the same
/// shape. Staging therefore costs **12** registers instead of 16 `vec4`s (32
/// registers), and the stage's loads can be issued before the previous stage's
/// FMAs as a register prefetch — no second shared buffer.
///
/// Splitting each pair across two planes (`kp` for the even `k`, `kp + 8` for the
/// odd one) is what makes the transpose conflict-free in **both** directions:
///
/// * Both operands put `k0 + 2kp` at plane `kp` and `k0 + 2kp + 1` at plane
///   `kp + 8`, so a thread summing `p = 0..16` visits every `k` of the stage
///   exactly once — the dot product is unchanged.
/// * Store, lane `l` of a warp has `kp = l % 8` at one `slot`, so the `vec4`
///   index is `kp * AST + slot` and its bank group `(kp * AST + slot) % 8` is
///   `(kp + slot) % 8` for `AST = aq + 1`: eight lanes, eight distinct groups.
/// * Read, the `A` side is a broadcast across `tx` (it depends on `ty` alone) and
///   the `W` side is `p * BST + tx`, i.e. `(p + tx) % 8`: eight distinct groups
///   across the eight lanes of a half-warp.
///
/// With `AST = aq` (the 16 KiB tier) the stride vanishes mod 8 and the reads go
/// two ways, which is why both tiers exist.
///
/// `TM=8/TN=8` splits a thread's eight rows and eight columns into the two
/// 4-wide halves of the tile rather than one 8-wide run (`half_split`): a
/// warp's first eight lanes then read eight **distinct** slots instead of the
/// even ones twice. `TM=4/TN=4` has no second half, and its 64-row tile is only
/// 16 slots wide, so the eight warps split by operand instead of duplicating the
/// staging work.
fn k_source(tile: Tile, weight: Weight, epilogue_kind: Epilogue, vector: bool) -> String {
    let Tile {
        bm,
        bn,
        bk,
        tm,
        tn,
        pad,
        lines,
        prefetch,
        ..
    } = tile;
    assert_eq!(bk, 16, "the k-major staging map is pinned to 16 k-planes");
    assert_eq!(bm, bn, "both operands share the staging slot map");
    assert_eq!((bm / tm, bn / tn), (16, 16), "the thread grid is 16x16");
    assert!(matches!((bm, tm), (128, 8) | (64, 4)));
    assert_eq!(tm, tn);
    assert!(matches!(lines, 1 | 2));
    let aq = bm / 4;
    let ast = aq + usize::from(pad);
    // `8x8`: a thread owns both 4-wide halves of its rows and columns, and all
    // eight warps stage both operands. `4x4` has only 16 slot groups, so warps
    // 0..3 stage `A` and 4..7 stage `W` instead.
    let half = tm == 8;
    let operands = tm / 4;
    let slots = aq;
    let kpairs = bk / 2;
    let line_bytes = bk * ast;
    let shared = line_bytes * lines;
    // One `k` pair per staging vector: a `vec2<f32>` of `A`, one packed BF16
    // word (which *is* a pair) or a `vec2<f32>` of `W`.
    let stage_type = match weight {
        Weight::Bf16 | Weight::I8 => "u32",
        Weight::F32 => "vec2<f32>",
    };
    let zero = match weight {
        Weight::Bf16 | Weight::I8 => "0u",
        Weight::F32 => "vec2<f32>(0.0)",
    };

    // One stage's global loads into the prefetch registers.
    //
    // The range checks are **clamped selects**, not branches. A branch around a
    // global load keeps it inside a conditional block, which is exactly where the
    // driver stops hoisting it, so the prefetch would reach DRAM only as the
    // store is about to need it. Clamping the address makes every load
    // unconditional and safe, and the predicate then selects a zero: the same
    // value a branch would have produced, in a form the scheduler can move.
    let load = |stage_expr: &str, mut s: String| {
        let fast = |s: &mut String, operand: &str| {
            if operand == "b" && weight == Weight::I8 {
                // One u32 word per two k-pairs: `b_base` already carries
                // `kp >> 1`, and `kw` is the words-per-row stride.
                s.push_str(
                    "            let bi = b_base + (k_off >> 1u);\n\
                     \x20           pfb0 = b[bi];\n\
                     \x20           pfb1 = b[bi + kw];\n\
                     \x20           pfb2 = b[bi + kw + kw];\n\
                     \x20           pfb3 = b[bi + kw + kw + kw];\n",
                );
                return;
            }
            s.push_str(&format!(
                "            let {operand}i = {operand}_base + k_off;\n\
                 \x20           pf{operand}0 = {operand}[{operand}i];\n\
                 \x20           pf{operand}1 = {operand}[{operand}i + k2];\n\
                 \x20           pf{operand}2 = {operand}[{operand}i + k2_2];\n\
                 \x20           pf{operand}3 = {operand}[{operand}i + k2_3];\n"
            ));
        };
        let guard = |s: &mut String, operand: &str, row: &str, limit: &str| {
            if operand == "b" && weight == Weight::I8 {
                for e in 0..4 {
                    let offset = if e == 0 {
                        row.to_string()
                    } else {
                        format!("{row} + {e}u")
                    };
                    s.push_str(&format!(
                        "            let brow{e} = min({offset}, nlast);\n\
                         \x20           pfb{e} = select(0u, b[brow{e} * kw + kvw], {offset} < p.n && kpv < k2);\n"
                    ));
                }
                return;
            }
            let last = if operand == "a" { "mlast" } else { "nlast" };
            let pad = if operand == "a" {
                "vec2<f32>(0.0)"
            } else {
                zero
            };
            for e in 0..4 {
                let offset = if e == 0 {
                    row.to_string()
                } else {
                    format!("{row} + {e}u")
                };
                s.push_str(&format!(
                    "            let {operand}row{e} = min({offset}, {last});\n\
                     \x20           pf{operand}{e} = select({pad}, {operand}[{operand}row{e} * k2 + kv], \
                     {offset} < {limit} && kpv < k2);\n"
                ));
            }
        };
        s.push_str(&format!(
            "    {{\n        let k_off = ({stage_expr}) * {kpairs}u;\n"
        ));
        s.push_str("        if (full_tile) {\n");
        if half {
            fast(&mut s, "a");
            fast(&mut s, "b");
        } else {
            s.push_str("            if (warp < 4u) {\n");
            fast(&mut s, "a");
            s.push_str("            } else {\n");
            fast(&mut s, "b");
            s.push_str("            }\n");
        }
        s.push_str("        } else {\n");
        s.push_str("            let kpv = k_off + kp;\n");
        s.push_str("            let kv = min(kpv, k2 - 1u);\n");
        if weight == Weight::I8 {
            s.push_str("            let kvw = min(kpv >> 1u, kw - 1u);\n");
        }
        if half {
            guard(&mut s, "a", "arow", "p.m");
            guard(&mut s, "b", "brow", "p.n");
        } else {
            s.push_str("            if (warp < 4u) {\n");
            guard(&mut s, "a", "arow", "p.m");
            s.push_str("            } else {\n");
            guard(&mut s, "b", "brow", "p.n");
            s.push_str("            }\n");
        }
        s.push_str("        }\n    }\n");
        s
    };
    // The prefetch registers into planes `kp` (even `k`) and `kp + 8` (odd `k`).
    let store = |line: &str, mut s: String| {
        let mut a = String::new();
        let mut b = String::new();
        for (plane, comp, even) in [("kp", "x", true), ("(kp + 8u)", "y", false)] {
            a.push_str(&format!(
                "            A4[{line} + {plane} * AST + wslot] = vec4<f32>(pfa0.{comp}, pfa1.{comp}, \
                 pfa2.{comp}, pfa3.{comp});\n"
            ));
            let comps: Vec<String> = (0..4)
                .map(|row| match weight {
                    Weight::Bf16 => {
                        let word = if even { "lo" } else { "hi" };
                        format!("{word}(pfb{row})")
                    }
                    Weight::F32 => format!("pfb{row}.{comp}"),
                    Weight::I8 => {
                        // The loaded word holds two k-pairs; which pair this
                        // lane owns depends on its kp parity at runtime,
                        // while `comp` picks the byte within the pair.
                        let shift = if comp == "x" {
                            "((kp & 1u) << 4u)"
                        } else {
                            "(((kp & 1u) << 4u) + 8u)"
                        };
                        format!(
                            "(f32(bitcast<i32>((((pfb{row} >> {shift}) & 0xFFu) << 24u)) >> 24))"
                        )
                    }
                })
                .collect();
            b.push_str(&format!(
                "            B4[{line} + {plane} * BST + wslot] = vec4<f32>({});\n",
                comps.join(", ")
            ));
        }
        if half {
            s.push_str(&a);
            s.push_str(&b);
        } else {
            s.push_str("        if (warp < 4u) {\n");
            s.push_str(&a);
            s.push_str("        } else {\n");
            s.push_str(&b);
            s.push_str("        }\n");
        }
        s
    };

    // ---- accumulators and the inner loop ---------------------------------
    let mut acc = String::new();
    for i in 0..tm {
        for j in 0..tn {
            acc.push_str(&format!("    var c{i}{j} = 0.0;\n"));
        }
    }
    let mut pf = String::new();
    if prefetch {
        for e in 0..4 {
            pf.push_str(&format!("    var pfa{e} = vec2<f32>(0.0);\n"));
            pf.push_str(&format!("    var pfb{e} = {zero};\n"));
        }
    }
    let emit_block = |s: &mut String, i0: usize, j0: usize, av: usize, bv: usize| {
        for i in i0..(i0 + 4) {
            for j in j0..(j0 + 4) {
                s.push_str(&format!(
                    "        c{i}{j} = fma(a{av}.{}, b{bv}.{}, c{i}{j});\n",
                    COMPONENTS[i % 4],
                    COMPONENTS[j % 4]
                ));
            }
        }
    };
    // Unrolled, register-neutral software-pipelined inner loop: for `8x8`,
    // `a0`/`b0` of plane `q+1` are issued as soon as plane `q` finishes reading
    // them (while `a1*b0` and `a1*b1` keep the FMA pipe busy), hiding shared
    // memory latency with zero extra registers and compile-time constant offsets.
    let mut inner = String::new();
    if half {
        inner.push_str("        var a0 = A4[lr + ty];\n");
        inner.push_str("        var b0 = B4[lr + tx];\n");
        for q in 0..bk {
            let qa = q * ast;
            let qb = q * ast;
            let q1a = (q + 1) * ast;
            let q1b = (q + 1) * ast;
            inner.push_str(&format!(
                "        let a1_{q} = A4[lr + {qa}u + ty + 16u];\n\
                 \x20       let b1_{q} = B4[lr + {qb}u + tx + 16u];\n"
            ));
            emit_block(&mut inner, 0, 0, 0, 0);
            for i in 0..4 {
                for j in 4..8 {
                    inner.push_str(&format!(
                        "        c{i}{j} = fma(a0.{}, b1_{q}.{}, c{i}{j});\n",
                        COMPONENTS[i % 4],
                        COMPONENTS[j % 4]
                    ));
                }
            }
            if q + 1 < bk {
                inner.push_str(&format!("        a0 = A4[lr + {q1a}u + ty];\n"));
            }
            for i in 4..8 {
                for j in 0..4 {
                    inner.push_str(&format!(
                        "        c{i}{j} = fma(a1_{q}.{}, b0.{}, c{i}{j});\n",
                        COMPONENTS[i % 4],
                        COMPONENTS[j % 4]
                    ));
                }
            }
            if q + 1 < bk {
                inner.push_str(&format!("        b0 = B4[lr + {q1b}u + tx];\n"));
            }
            for i in 4..8 {
                for j in 4..8 {
                    inner.push_str(&format!(
                        "        c{i}{j} = fma(a1_{q}.{}, b1_{q}.{}, c{i}{j});\n",
                        COMPONENTS[i % 4],
                        COMPONENTS[j % 4]
                    ));
                }
            }
        }
    } else {
        inner.push_str("        var a0 = A4[lr + ty];\n");
        inner.push_str("        var b0 = B4[lr + tx];\n");
        for q in 0..bk {
            let q1 = (q + 1) * ast;
            if q + 1 < bk {
                inner.push_str(&format!(
                    "        let a_next_{q} = A4[lr + {q1}u + ty];\n\
                     \x20       let b_next_{q} = B4[lr + {q1}u + tx];\n"
                ));
            }
            emit_block(&mut inner, 0, 0, 0, 0);
            if q + 1 < bk {
                inner.push_str(&format!(
                    "        a0 = a_next_{q};\n        b0 = b_next_{q};\n"
                ));
            }
        }
    }

    // ---- epilogue ---------------------------------------------------------
    // A thread owns rows `4 ty .. +3` and `BM/2 + 4 ty .. +3`, columns the same
    // way, so its four consecutive columns are contiguous in `C`.
    let activation_lets = activation_lets(epilogue_kind);
    let act_vector = activation_stores_vector(epilogue_kind, 20);
    let act_store = activation_stores(epilogue_kind, 16);
    let mut epilogue = String::new();
    for i in 0..tm {
        let expr = if half && i >= 4 {
            format!("{}u + ty * 4u + {}u", bm / 2, i - 4)
        } else {
            format!("ty * 4u + {i}u")
        };
        epilogue.push_str(&format!("    let row{i} = m0 + {expr};\n"));
    }
    for j in 0..tn {
        let expr = if half && j >= 4 {
            format!("{}u + tx * 4u + {}u", bn / 2, j - 4)
        } else {
            format!("tx * 4u + {j}u")
        };
        epilogue.push_str(&format!("    let col{j} = n0 + {expr};\n"));
    }
    if vector {
        // Four rows of four contiguous columns each: `tm` `vec4<f32>` stores
        // instead of `tm * tn` scalar ones. The host guarantees `n % 4 == 0`
        // and a `C` offset that is a multiple of four elements, so the row
        // base stays `vec4`-aligned and `col + 3 < p.n` follows from
        // `col < p.n`.
        for i in 0..tm {
            epilogue.push_str(&format!(
                "    if (row{i} < p.m) {{\n        let out = (row{i} * p.n) >> 2u;\n"
            ));
            for j in (0..tn).step_by(4) {
                let lanes: Vec<String> = (0..4).map(|e| format!("c{i}{}", j + e)).collect();
                let cols: Vec<String> = (0..4).map(|e| format!("col{}", j + e)).collect();
                let scale_vec = if weight == Weight::I8 {
                    format!(
                        "            v = v * vec4<f32>(scales[{}], scales[{}], scales[{}], scales[{}]);\n",
                        cols[0], cols[1], cols[2], cols[3]
                    )
                } else {
                    String::new()
                };
                epilogue.push_str(&format!(
                    "        if (col{j} < p.n) {{\n\
                     \x20           var v = vec4<f32>({comps});\n\
                     \x20           {scale_vec}if (has_bias) {{\n\
                     \x20               v = v + vec4<f32>(bias[{c0}], bias[{c1}], bias[{c2}], bias[{c3}]);\n\
                     \x20           }}\n\
                     \x20           v = v * alpha;\n\
                     \x20           if (beta != 0.0) {{ v = v + beta * cc[out + ({col} >> 2u)]; }}\n\
                     {act_vector}\
                     \x20           cc[out + ({col} >> 2u)] = v;\n        }}\n",
                    comps = lanes.join(", "),
                    c0 = cols[0],
                    c1 = cols[1],
                    c2 = cols[2],
                    c3 = cols[3],
                    col = cols[0],
                ));
            }
            epilogue.push_str("    }\n");
        }
    } else {
        for i in 0..tm {
            epilogue.push_str(&format!(
                "    if (row{i} < p.m) {{\n        let out = row{i} * p.n;\n"
            ));
            for j in 0..tn {
                let scale_mul = if weight == Weight::I8 {
                    format!(" * scales[col{j}]")
                } else {
                    String::new()
                };
                epilogue.push_str(&format!(
                    "        if (col{j} < p.n) {{\n            var v = c{i}{j}{scale_mul};\n\
                 \x20           if (has_bias) {{ v = v + bias[col{j}]; }}\n\
                 \x20           v = v * alpha;\n\
                 \x20           if (beta != 0.0) {{ v = v + beta * cc[out + col{j}]; }}\n\
                 {act_store}\
                 \x20           cc[out + col{j}] = v;\n        }}\n"
                ));
            }
            epilogue.push_str("    }\n");
        }
    }

    let unpack = match weight {
        Weight::Bf16 => {
            "\
/// Low half of a packed BF16 pair, widened losslessly to f32.\n\
fn lo(word: u32) -> f32 { return bitcast<f32>(word << 16u); }\n\
/// High half of a packed BF16 pair.\n\
fn hi(word: u32) -> f32 { return bitcast<f32>(word & 0xFFFF0000u); }\n"
        }
        Weight::F32 => "",
        Weight::I8 => "",
    };
    let (read_line, write_line, barriers) = if lines == 2 {
        (
            "(stage & 1u) * ".to_string() + &format!("{line_bytes}u"),
            "((stage + 1u) & 1u) * ".to_string() + &format!("{line_bytes}u"),
            String::new(),
        )
    } else {
        (
            "0u".to_string(),
            "0u".to_string(),
            "        workgroupBarrier();\n".to_string(),
        )
    };

    let stage_loop = if prefetch {
        let stage0_load = load("0u", String::new());
        let stage0_store = store("0u", String::new());
        let next_load = load("next", String::new());
        let next_store = store("lw", String::new());
        format!(
            "    // Stage 0 into the prefetch registers, then into the tile.\n\
             {stage0_load}{stage0_store}    workgroupBarrier();\n\n\
             \x20   var stage = 0u;\n\
             \x20   loop {{\n\
             \x20       if (stage >= stages) {{ break; }}\n\
             \x20       let next = stage + 1u;\n\
             \x20       let lr = {read_line};\n\
             \x20       let lw = {write_line};\n\
             \x20       if (next < stages) {{\n\
             {next_load}        }}\n\n\
             {inner}\
             {barriers}        if (next < stages) {{\n\
             {next_store}        }}\n\
             \x20       workgroupBarrier();\n\
             \x20       stage = next;\n\
             \x20   }}\n"
        )
    } else {
        let mut local_pf = String::new();
        for e in 0..4 {
            local_pf.push_str(&format!("        var pfa{e} = vec2<f32>(0.0);\n"));
            local_pf.push_str(&format!("        var pfb{e} = {zero};\n"));
        }
        let stage_load = load("stage", String::new());
        let stage_store = store("lr", String::new());
        format!(
            "    var stage = 0u;\n\
             \x20   loop {{\n\
             \x20       if (stage >= stages) {{ break; }}\n\
             \x20       let lr = {read_line};\n\
             \x20       {{\n\
             {local_pf}{stage_load}{stage_store}        }}\n\
             \x20       workgroupBarrier();\n\
             {inner}\
             \x20       workgroupBarrier();\n\
             \x20       stage = stage + 1u;\n\
             \x20   }}\n"
        )
    };

    format!(
        "\
// Generated by `src/gemm_wgsl.rs`: {label}, {weight:?} weights.
//
// {bm}x{bn} output tile, BK={bk} staged **k-major** ({planes} planes x {slots}
// slot groups, {kb:.1} KiB over {lines} buffer line(s), {threads} threads).
// One `vec4<f32>` is four consecutive rows at one `k`; a thread's whole operand
// for one `k` is {operands} `vec4`(s), so the inner loop is {loads} `LDS.128` per
// {fmas} FMAs.
struct GemmParams {{
    m: u32,
    n: u32,
    k: u32,
    flags: u32,
    alpha: f32,
    beta: f32,
    _p0: f32,
    _p1: f32,
}};

@group(0) @binding(0) var<uniform> p: GemmParams;
@group(0) @binding(1) var<storage, read> a: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> b: array<{stage_type}>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> cc: array<{cc_type}>;
{scales_decl}
{unpack}{functions}
const BM: u32 = {bm}u;
const BN: u32 = {bn}u;
/// `vec4<f32>` slot groups along one k-plane, padding included.
const AST: u32 = {ast}u;
const BST: u32 = {ast}u;

var<workgroup> A4: array<vec4<f32>, {shared}>;
var<workgroup> B4: array<vec4<f32>, {shared}>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let lane = lid.x;
    let tx = lane % {groups}u;
    let ty = lane / {groups}u;
    // L2 cache tile swizzle: group 8 M-tiles per N sweep so W tiles stay hot
    // in L2 across consecutive M strips on every GPU with an L2 cache.
    let num_m = (p.m + BM - 1u) / BM;
    let num_n = (p.n + BN - 1u) / BN;
    let flat = wid.y * num_n + wid.x;
    let group_size = 8u * num_n;
    let group_id = flat / group_size;
    let first_m = group_id * 8u;
    let group_m = min(num_m - first_m, 8u);
    let in_group = flat % group_size;
    let m0 = (first_m + (in_group % group_m)) * BM;
    let n0 = (in_group / group_m) * BN;
    /// `k` pairs (one `vec2<f32>`) per operand row.
{k2_preamble}
    let stages = (p.k + {bk}u - 1u) / {bk}u;

    // Staging map: warp `w` owns {slot_scale} slot groups, and the eight lanes of
    // a phase own eight consecutive k-pairs — 64 contiguous bytes of `A` and 32
    // of `W` per phase, with every byte of both sectors used.
    let warp = lane >> 5u;
    let in_warp = lane & 31u;
    let wslot = {wbase} * {slot_scale}u + (in_warp >> 3u);
    let kp = in_warp & 7u;
    let arow = m0 + wslot * 4u;
    let brow = n0 + wslot * 4u;
    let full_tile = (m0 + BM <= p.m) && (n0 + BN <= p.n) && ((p.k & ({bk}u - 1u)) == 0u);
    let mlast = p.m - 1u;
    let nlast = p.n - 1u;
    let a_base = min(arow, mlast) * k2 + kp;
{b_base}
{acc}{pf}{stage_loop}
    let has_bias = (p.flags & 1u) != 0u;
{activation}    let alpha = p.alpha;
    let beta = p.beta;
{epilogue}}}\n",
        label = tile.label(),
        weight = weight,
        planes = bk,
        slots = slots,
        kb = tile.storage_bytes() as f64 / 1024.0,
        threads = tile.threads(),
        operands = operands,
        loads = operands * 2,
        fmas = tm * tn * 4,
        groups = 16,
        wbase = if half { "warp" } else { "(warp & 3u)" },
        slot_scale = 4,
        stage_type = stage_type,
        ast = ast,
        shared = shared,
        acc = acc,
        pf = pf,
        stage_loop = stage_loop,
        epilogue = epilogue,
        functions = activation_functions(epilogue_kind),
        activation = activation_lets,
        cc_type = if vector { "vec4<f32>" } else { "f32" },
        scales_decl = if weight == Weight::I8 {
            "@group(0) @binding(5) var<storage, read> scales: array<f32>;\n"
        } else {
            ""
        },
        k2_preamble = if weight == Weight::I8 {
            "    let k2 = p.k >> 1u;\n    let kw = p.k >> 2u;\n    let k2_2 = k2 + k2;\n    let k2_3 = k2_2 + k2;"
        } else {
            "    let k2 = p.k >> 1u;\n    let k2_2 = k2 + k2;\n    let k2_3 = k2_2 + k2;"
        },
        b_base = if weight == Weight::I8 {
            "    let b_base = min(brow, nlast) * kw + (kp >> 1u);"
        } else {
            "    let b_base = min(brow, nlast) * k2 + kp;"
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(source: &str) {
        let module = wgpu::naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|error| panic!("parse: {error}"));
        let mut validator = wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::empty(),
        );
        validator
            .validate(&module)
            .unwrap_or_else(|error| panic!("validate: {error:?}"));
    }

    #[test]
    fn every_tier_is_valid_wgsl() {
        for tile in TILES.iter().copied().chain(EXTRA_TILES.iter().copied()) {
            for weight in [Weight::Bf16, Weight::F32, Weight::I8] {
                validate(&source(tile, weight));
                for epilogue in [Epilogue::Plain, Epilogue::Activation] {
                    for vector in [false, true] {
                        validate(&source_with(tile, weight, epilogue, vector));
                    }
                }
            }
        }
    }

    #[test]
    fn the_plain_epilogue_carries_no_activation() {
        for tile in [Tile::K128, Tile::SMALL] {
            let plain = source_with(tile, Weight::Bf16, Epilogue::Plain, true);
            assert!(!plain.contains("fn erf"), "{}", tile.label());
            assert!(!plain.contains("fn gelu"), "{}", tile.label());
            assert!(!plain.contains("fn silu"), "{}", tile.label());
            assert!(!plain.contains("gelu_after"), "{}", tile.label());
            assert!(!plain.contains("silu_after"), "{}", tile.label());
            let fused = source_with(tile, Weight::Bf16, Epilogue::Activation, false);
            assert!(fused.contains("fn gelu") && fused.contains("fn silu"));
            assert!(fused.contains("if (gelu_after) { v = gelu(v); }"));
            let fused4 = source_with(tile, Weight::Bf16, Epilogue::Activation, true);
            assert!(fused4.contains("fn gelu") && fused4.contains("fn silu"));
        }
    }

    #[test]
    fn the_vector_epilogue_stores_sixteen_vec4s() {
        let k = source_with(Tile::K128, Weight::Bf16, Epilogue::Plain, true);
        // `C` is bound as `vec4<f32>` and every store is one 16-byte write.
        assert!(k.contains("var<storage, read_write> cc: array<vec4<f32>>;"));
        assert!(k.contains("let out = (row0 * p.n) >> 2u;"));
        assert!(k.contains("var v = vec4<f32>(c00, c01, c02, c03);"));
        assert!(k.contains("v = v + vec4<f32>(bias[col0], bias[col1], bias[col2], bias[col3]);"));
        assert!(k.contains("v = v + beta * cc[out + (col0 >> 2u)];"));
        assert!(k.contains("cc[out + (col4 >> 2u)] = v;"));
        assert_eq!(k.matches(">> 2u)] = v;").count(), 16);
        // The scalar form stays for shapes whose `n` is not a multiple of four.
        let scalar = source_with(Tile::K128, Weight::Bf16, Epilogue::Plain, false);
        assert!(scalar.contains("var<storage, read_write> cc: array<f32>;"));
        assert_eq!(scalar.matches("] = v;").count(), 64);
        // A row-major tile cannot coalesce: its columns are 16 apart.
        let row = source_with(Tile::WIDE, Weight::Bf16, Epilogue::Plain, true);
        assert!(row.contains("var<storage, read_write> cc: array<f32>;"));
    }
    #[test]
    fn the_ladder_fits_the_webgpu_baseline() {
        for tile in TILES.iter().copied().chain(EXTRA_TILES.iter().copied()) {
            assert_eq!(tile.threads(), 256, "{}: one workgroup", tile.label());
        }
        // The padded k-major tile is 512 B over the WebGPU floor; the tight one
        // is exactly it, so a baseline adapter still gets a full `8x8` tile.
        assert_eq!(Tile::K128.storage_bytes(), 16_896);
        assert_eq!(Tile::K128_TIGHT.storage_bytes(), 16_384);
        assert_eq!(Tile::K128_DB.storage_bytes(), 33_792);
        assert_eq!(Tile::K64.storage_bytes(), 8_704);
        assert_eq!(Tile::TALL.storage_bytes(), 15_360);
        assert_eq!(Tile::SMALL.storage_bytes(), 10_240);
        assert_eq!(Tile::WIDE_TIGHT.storage_bytes(), 16_384);
        assert_eq!(tiers(16_384), vec![Tile::K128_TIGHT, Tile::SMALL]);
        assert_eq!(tiers(10_240), vec![Tile::SMALL]);
        // And a wider one gets the full ladder, widest first.
        assert_eq!(tiers(49_152), TILES.to_vec());
    }

    #[test]
    fn metal_gets_the_row_major_ladder() {
        // Apple's 32 KiB threadgroup memory holds every row-major tier, and the
        // ladder must start with the measured winner (`96x64` unpadded), never
        // the k-major tile that costs 5x on Metal.
        assert_eq!(
            tiers_for(32_768, true),
            vec![Tile::ROW_192X64_TIGHT, Tile::TALL, Tile::SMALL]
        );
        // A 16 KiB Metal adapter still gets the whole row-major ladder: the
        // 192x64 tight tile is exactly 16 KiB, `tall` 15 KiB, `small` 10 KiB.
        assert_eq!(
            tiers_for(16_384, true),
            vec![Tile::ROW_192X64_TIGHT, Tile::TALL, Tile::SMALL]
        );
        // Every non-Metal backend keeps the k-major ladder unchanged.
        assert_eq!(tiers_for(49_152, false), TILES.to_vec());
    }

    #[test]
    fn the_inner_loop_streams_one_plane() {
        let row = source(Tile::WIDE, Weight::Bf16);
        // Every column a lane owns is one of the 16-column groups.
        assert!(row.contains("(tx + 112u) * BSTRIDE"));
        assert!(!row.contains("enable "), "no WGSL extension directive");

        // K-major: unrolled, software-pipelined `vec4` reads per k-plane with
        // compile-time offsets, L2 tile swizzling, workgroup-uniform interior
        // fast-path loads, and even/odd planes split across `kp`/`kp + 8`.
        let k = source(Tile::K128, Weight::Bf16);
        assert!(k.contains("var a0 = A4[lr + ty];"));
        assert!(k.contains("let a1_0 = A4[lr + 0u + ty + 16u];"));
        assert!(k.contains("let b1_0 = B4[lr + 0u + tx + 16u];"));
        assert!(k.contains("a0 = A4[lr + 33u + ty];"));
        assert!(k.contains("b0 = B4[lr + 33u + tx];"));
        assert!(k.contains("A4[lw + kp * AST + wslot]"));
        assert!(k.contains("B4[lw + (kp + 8u) * BST + wslot]"));
        assert!(k.contains("lo(pfb0)") && k.contains("hi(pfb3)"));
        // Interior tiles run the branch-free direct load fast path; boundary
        // tiles fall back to the clamped `select` path.
        assert!(k.contains("let full_tile = (m0 + BM <= p.m)"));
        assert_eq!(k.matches("pfa0 = a[ai];").count(), 2);
        assert_eq!(
            k.matches("pfa0 = select(vec2<f32>(0.0), a[arow0 * k2 + kv]")
                .count(),
            2
        );
        assert_eq!(k.matches("pfb3 = select(0u, b[brow3 * k2 + kv]").count(), 2);
        assert!(
            !k.contains("if (kpv < k2)"),
            "the boundary staging loads are branch-free"
        );
        // 64 accumulators, and the epilogue writes `BM + BN/2` columns apart.
        assert!(k.contains("var c77 = 0.0;"));
        assert!(k.contains("let col4 = n0 + 64u + tx * 4u + 0u;"));
    }
}
