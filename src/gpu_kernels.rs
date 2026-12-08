//! The WGSL compute kernel library for `cohere_asr_v2` and the Rust dispatch
//! wrappers that drive it.
//!
//! Every kernel here is geometry-generic: sizes and `eps`/`scale`-style scalars
//! arrive in uniforms, never as constants in the shader. The only compile-time
//! specialisation points are structural, and each is chosen per adapter:
//!
//! * the attention accumulator depth `head_dim / 32` (96, 128, 160, ... — one
//!   pipeline per depth, cached);
//! * the batched-GEMV slot count (one named accumulator per active slot, so a
//!   weight row is read once from VRAM and reused by every slot);
//! * `enable subgroups;` + `subgroupAdd` versus a shared-memory reduction,
//!   decided by [`GpuContext::subgroup_enabled`], which only reports `true`
//!   when wgpu, the adapter *and* Naga accepted the probe shader.
//!
//! Dense weights are the checkpoint's packed BF16 (`u32` pairs, low half is the
//! even element) and are widened losslessly to `f32` in WGSL:
//! `bitcast<f32>(w << 16u)` / `bitcast<f32>(w & 0xFFFF0000u)`. `SHADER_F16` is
//! never requested and no kernel depends on it.
//!
//! Kernels are compiled in parallel with `std::thread::scope` and seeded from
//! the per-adapter `PipelineCache`, so a warm start skips the driver's shader
//! compile.

use std::collections::HashMap;
use std::sync::Mutex;

use crate::error::ensure_stage;
use crate::gpu::{GpuContext, storage_entry, uniform_entry};
use crate::{CohereAsrError, Result};

fn gpu(error: impl Into<anyhow::Error>) -> CohereAsrError {
    CohereAsrError::gpu(error)
}

fn invalid(message: impl Into<String>) -> CohereAsrError {
    CohereAsrError::InvalidOptions(message.into())
}

// ---------------------------------------------------------------------------
// Uniform parameter blocks (order and padding match the WGSL exactly)
// ---------------------------------------------------------------------------

/// `C[M, N] = alpha * A[M, K] @ W[N, K]^T + bias[N] + beta * C[M, N]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GemmParams {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub flags: u32,
    pub alpha: f32,
    pub beta: f32,
    pub _p0: f32,
    pub _p1: f32,
}

/// `flags & 1` = a bias buffer is bound.
pub const GEMM_HAS_BIAS: u32 = 1;
/// `gemm_f32`: apply the exact (`erf`-based) GELU in the epilogue.
pub const GEMM_GELU: u32 = 2;
/// Apply SiLU in the epilogue (the subsampler's pointwise projection).
pub const GEMM_SILU: u32 = 4;

/// `out = weight * x / sqrt(mean(x^2) + eps)` over `[rows, dim]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RmsParams {
    pub rows: u32,
    pub dim: u32,
    pub flags: u32,
    pub _p0: u32,
    pub eps: f32,
    pub _p1: f32,
    pub _p2: f32,
    pub _p3: f32,
}

/// Per-head RMSNorm + RoPE, optionally scattered into a KV cache lane.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct QkParams {
    pub rows: u32,
    pub heads: u32,
    pub head_dim: u32,
    pub pos_offset: u32,
    pub mode: u32,
    pub do_rope: u32,
    pub lane: u32,
    pub cache_pos: u32,
    pub max_len: u32,
    pub kv_heads: u32,
    pub eps: f32,
    /// 0: row `r` is at `pos_offset + r`; 1: every row is at `pos_offset`.
    pub pos_mode: u32,
}

/// Attention shape. `slot_map[slot]` picks the KV lane a query slot reads.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct AttnParams {
    pub slots: u32,
    pub q_len: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    /// Keys the kernel walks (visibility is further clipped by `kv_valid`).
    pub kv_len: u32,
    /// Keys per KV lane in the buffer; the lane stride is `kv_alloc * kv_heads *
    /// head_dim`, which is the cache's `max_len` even when only `kv_len` keys
    /// are visible.
    pub kv_alloc: u32,
    pub kv_valid: u32,
    pub pos_offset: u32,
    pub head_groups: u32,
    pub flags: u32,
    /// First query row of this chunk inside a packed batch (element offset into
    /// `q`, shared by the output, which is written at the same rows).
    pub q_off: u32,
    pub scale: f32,
    /// First key/value row of this chunk inside a packed batch.
    pub kv_off: u32,
    pub _p2: u32,
}

/// `flags & 1` = causal, `flags & 2` = `kv_valid` is per KV lane.
pub const ATTN_CAUSAL: u32 = 1;
/// `flags & 2` = `kv_valid` comes from `kv_valid_per_lane[slot_map[slot]]`.
pub const ATTN_PER_LANE_VALID: u32 = 2;

/// The 2-D subsampler convolution.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Conv2dParams {
    pub time: u32,
    pub freq: u32,
    pub in_ch: u32,
    pub out_ch: u32,
    pub kh: u32,
    pub kw: u32,
    pub sh: u32,
    pub sw: u32,
    pub ph: u32,
    pub pw: u32,
    pub groups: u32,
    pub flags: u32,
    pub valid: u32,
    pub tout: u32,
    pub fout: u32,
    pub in_per_group: u32,
}

/// `flags & 1` = apply SiLU.
pub const CONV2D_SILU: u32 = 1;

/// `out[t, h] = first * sigmoid(second)` with masked frames zeroed.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GluParams {
    pub frames: u32,
    pub hidden: u32,
    pub valid: u32,
    /// First frame of this chunk inside a packed multi-chunk batch.
    pub frame_off: u32,
}

/// The folded depthwise `Conv1d` + `SiLU`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DwConv1dParams {
    pub frames: u32,
    pub channels: u32,
    pub kernel: u32,
    pub padding: u32,
    /// First frame of this chunk inside a packed multi-chunk batch.
    pub frame_off: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
}

/// `out = silu(gate) * up`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SwigluParams {
    pub rows: u32,
    pub width: u32,
    /// 1 reads one concatenated `[rows, 2 * width]` buffer out of `gate`.
    pub mode: u32,
    pub _p0: u32,
}

/// `layout == 1` reads one concatenated `[rows, 2 * width]` buffer out of `gate`.
pub const SWIGLU_CONCATENATED: u32 = 1;

/// `dst = dst + scale * src`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct AddParams {
    pub count: u32,
    pub _p0: u32,
    pub scale: f32,
    pub _p1: f32,
}

/// BF16 (packed) or f32 embedding gather.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct EmbedParams {
    pub rows: u32,
    pub dim: u32,
    pub vocab: u32,
    pub packed: u32,
}

/// Greedy argmax per row.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ArgmaxParams {
    pub rows: u32,
    pub cols: u32,
    pub _p0: u32,
    pub _p1: u32,
}

/// One pipelined greedy decode step's tail: argmax, per-lane EOS bookkeeping and
/// the token ring the host reads back once per `N_PIPE` steps.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ArgmaxStepParams {
    pub lanes: u32,
    pub cols: u32,
    pub slot: u32,
    pub eos: u32,
    pub pad: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
}

/// `dst[lane] = src[map[lane]]` over `[lanes, max_len, kv_heads, head_dim]`.
#[derive(Clone, Copy)]
pub struct KvReorder<'a> {
    pub max_len: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// `[lanes]` `u32` source lane per destination lane.
    pub map: &'a wgpu::Buffer,
    pub src: &'a wgpu::Buffer,
    pub dst: &'a wgpu::Buffer,
}

/// Beam-search KV cache lane reorder.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ReorderParams {
    pub lanes: u32,
    pub max_len: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
}

/// The alignment head's projector expansion.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ProjectorParams {
    pub t_enc: u32,
    pub subframes: u32,
    pub width: u32,
    pub t_mel: u32,
}

/// Masked group norm over `[frames, channels]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GroupNormParams {
    pub frames: u32,
    pub channels: u32,
    pub groups: u32,
    pub flags: u32,
    pub eps: f32,
    pub _p0: f32,
    pub _p1: f32,
    pub _p2: f32,
}

/// `flags & 1` = a padding mask is bound.
pub const GROUP_NORM_MASKED: u32 = 1;

/// Dilated `Conv1d` with an optional exact GELU.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Conv1dParams {
    pub frames: u32,
    pub in_ch: u32,
    pub out_ch: u32,
    pub kernel: u32,
    pub dilation: u32,
    pub padding: u32,
    pub flags: u32,
    pub _p0: u32,
}

/// `flags & 1` = apply the exact (`erf`-based) GELU.
pub const CONV1D_GELU: u32 = 1;

/// `im2col_dilated.wgsl`: `[frames, in_ch]` -> `[frames, kernel * in_ch]`, the
/// matrix form of a dilated `Conv1d` (`gemm_f32` then does the convolution).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Im2colParams {
    pub frames: u32,
    pub in_ch: u32,
    pub kernel: u32,
    pub dilation: u32,
    pub padding: u32,
    /// Element offset of this chunk's first row inside a packed batch.
    pub x_offset: u32,
    pub _p0: u32,
    pub _p1: u32,
}

/// Zero rows at or past `valid`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MaskParams {
    pub frames: u32,
    pub valid: u32,
    pub width: u32,
    pub _p0: u32,
}

/// Elementwise copy.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CopyParams {
    pub count: u32,
    pub _p0: u32,
}

/// Strided row copy (`row_copy.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RowCopyParams {
    pub rows: u32,
    pub width: u32,
    pub src_stride: u32,
    pub dst_stride: u32,
    pub src_offset: u32,
    pub dst_offset: u32,
    pub _p0: u32,
    pub _p1: u32,
}

/// Shared-memory tiled encoder attention (`encoder_attn_smem.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct EncAttnParams {
    pub q_len: u32,
    pub heads: u32,
    pub head_dim: u32,
    pub kv_len: u32,
    /// First query row of this chunk inside a packed batch.
    pub q_off: u32,
    /// First key/value row of this chunk inside a packed batch.
    pub kv_off: u32,
    pub scale: f32,
    pub _p1: f32,
    pub _p2: u32,
    pub _p3: u32,
}

/// `decoder_attn_smem.wgsl`: one warp per `(slot, head)`, lanes as keys.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DecAttnParams {
    pub slots: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub head_groups: u32,
    pub kv_len: u32,
    pub kv_alloc: u32,
    pub kv_valid: u32,
    pub pos_offset: u32,
    pub flags: u32,
    pub _p0: u32,
    pub scale: f32,
    pub _p1: f32,
    pub _p2: u32,
    pub _p3: u32,
}

/// Batched GEMV: `Y[S, N] = alpha * X[S, K] @ W[N, K]^T + bias[N] + beta * Y[S, N]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GemvParams {
    pub k: u32,
    pub n: u32,
    pub slots: u32,
    pub flags: u32,
    pub alpha: f32,
    pub beta: f32,
    pub _p0: f32,
    pub _p1: f32,
}

// ---------------------------------------------------------------------------
// Shader sources
// ---------------------------------------------------------------------------

/// 128x128x16 BF16-packed GEMM, 8x8 register block per thread.
pub const GEMM_BF16_V4: &str = include_str!("shaders/gemm_bf16_v4.wgsl");
/// 32x64x32 `vec4`-staged BF16-packed GEMM for small `M` (a decode step, a
/// short chunk).
/// 32x64x32 `vec4`-staged BF16-packed GEMM for small `M` (a decode step, a
/// short chunk).
pub const GEMM_BF16_SMALL_V4: &str = include_str!("shaders/gemm_bf16_v4_small.wgsl");
/// 32x64x16 scalar-staged BF16-packed GEMM, the fallback for `K % 32 != 0`.
pub const GEMM_BF16_SMALL: &str = include_str!("shaders/gemm_bf16_small.wgsl");
/// 64x64x16 `f32` GEMM (alignment heads).
pub const GEMM_F32: &str = include_str!("shaders/gemm_f32.wgsl");
/// Streaming online-softmax attention template.
pub const ATTN_TEMPLATE: &str = include_str!("shaders/attn.wgsl");

pub const ENCODER_ATTN_SMEM: &str = include_str!("shaders/encoder_attn_smem.wgsl");
/// Workgroup storage `gemm_bf16_v4.wgsl` needs: `2 * (BM + BN) * STRIDE` `vec4`s.
pub const WIDE_GEMM_STORAGE_BYTES: usize = 2 * (128 + 64) * 5 * 16;
/// `TK`/`QPW` in `encoder_attn_smem.wgsl`, mirrored here for the limit gate and
/// the dispatch geometry.
pub const ENCODER_ATTN_TK: usize = 32;
pub const ENCODER_ATTN_QPW: u32 = 16;

pub const DECODER_ATTN_SMEM: &str = include_str!("shaders/decoder_attn_smem.wgsl");
/// Per-head RMSNorm + RoPE (+ KV scatter).
pub const QK_NORM_ROPE: &str = include_str!("shaders/qk_norm_rope.wgsl");
/// Row RMSNorm.
pub const RMS_NORM: &str = include_str!("shaders/rms_norm.wgsl");
/// 2-D subsampler convolution.
pub const CONV2D: &str = include_str!("shaders/conv2d.wgsl");
/// GLU with the padding mask folded in.
pub const GLU_MASK: &str = include_str!("shaders/glu_mask.wgsl");
/// Folded depthwise Conv1d + SiLU.
pub const DW_CONV1D_SILU: &str = include_str!("shaders/depthwise_conv1d_silu.wgsl");
/// SwiGLU.
pub const SWIGLU: &str = include_str!("shaders/swiglu.wgsl");
/// `dst += scale * src`.
pub const RESIDUAL_ADD: &str = include_str!("shaders/residual_add.wgsl");
/// Embedding gather.
pub const EMBED_LOOKUP: &str = include_str!("shaders/embed_lookup.wgsl");
/// Greedy argmax.
pub const ARGMAX_ROWS: &str = include_str!("shaders/argmax_rows.wgsl");
/// One pipelined greedy decode step (`argmax` + EOS + token ring).
pub const ARGMAX_STEP: &str = include_str!("shaders/argmax_step.wgsl");
/// Beam KV cache reorder.
pub const KV_REORDER: &str = include_str!("shaders/kv_reorder.wgsl");
/// Alignment projector expansion.
pub const PROJECTOR_EXPAND: &str = include_str!("shaders/projector_expand.wgsl");
/// Masked group norm.
pub const MASKED_GROUP_NORM: &str = include_str!("shaders/masked_group_norm.wgsl");
/// Dilated Conv1d + GELU.
pub const CONV1D_F32: &str = include_str!("shaders/conv1d_f32.wgsl");

pub const IM2COL_DILATED: &str = include_str!("shaders/im2col_dilated.wgsl");
/// Mask rows at or past `valid`.
pub const MASK_ZERO_ROWS: &str = include_str!("shaders/mask_zero_rows.wgsl");
/// Elementwise copy.
pub const COPY: &str = include_str!("shaders/copy.wgsl");

pub const ROW_COPY: &str = include_str!("shaders/row_copy.wgsl");

/// A compiled kernel with the layout it was built from.
pub struct Kernel {
    pub pipeline: wgpu::ComputePipeline,
    pub layout: wgpu::BindGroupLayout,
}

fn create_layout(
    ctx: &GpuContext,
    label: &str,
    entries: &[wgpu::BindGroupLayoutEntry],
) -> wgpu::BindGroupLayout {
    ctx.device()
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries,
        })
}

fn compile(ctx: &GpuContext, label: &str, source: &str, layout: wgpu::BindGroupLayout) -> Kernel {
    let pipeline_layout = ctx
        .device()
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
    let pipeline = ctx.create_pipeline(label, source, &pipeline_layout);
    Kernel { pipeline, layout }
}

fn bind_group(
    ctx: &GpuContext,
    kernel: &Kernel,
    label: &str,
    entries: &[(u32, wgpu::BindingResource<'_>)],
) -> wgpu::BindGroup {
    ctx.bind_group(label, &kernel.layout, entries)
}

/// The bind-group layout every simple kernel uses: a dynamic-offset uniform at
/// binding 0 followed by storage buffers, the last one writable.
fn uniform_and_storage(ctx: &GpuContext, label: &str, storage: usize) -> wgpu::BindGroupLayout {
    let slot = ctx.uniform_slot_size();
    let mut entries = Vec::with_capacity(storage + 1);
    entries.push(uniform_entry(0, slot));
    for binding in 0..storage {
        let read_only = binding + 1 != storage;
        entries.push(storage_entry(binding as u32 + 1, read_only));
    }
    create_layout(ctx, label, &entries)
}

/// The kernel library: one compiled pipeline per shader, plus lazily compiled
/// per-shape variants of the generated kernels.
pub struct Kernels {
    /// Double-buffered 128x64 BF16 GEMM (`30 KiB` workgroup storage); `None`
    /// on adapters whose workgroup storage limit is below
    /// [`WIDE_GEMM_STORAGE_BYTES`], which automatically fall back to
    /// [`Self::gemm_bf16_small_v4`] (`13.8 KiB`).
    pub gemm_bf16_v4: Option<Kernel>,
    pub gemm_bf16_small_v4: Kernel,
    pub gemm_bf16_small: Kernel,
    pub gemm_f32: Kernel,
    pub rms_norm: Kernel,
    pub qk_norm_rope: Kernel,
    pub conv2d: Kernel,
    pub glu_mask: Kernel,
    pub dw_conv1d_silu: Kernel,
    pub swiglu: Kernel,
    pub residual_add: Kernel,
    pub embed_lookup: Kernel,
    pub argmax_rows: Kernel,
    pub argmax_step: Kernel,
    pub kv_reorder: Kernel,
    pub projector_expand: Kernel,
    pub masked_group_norm: Kernel,
    pub conv1d_f32: Kernel,
    pub im2col_dilated: Kernel,
    pub mask_zero_rows: Kernel,
    pub copy: Kernel,
    pub row_copy: Kernel,
    /// A zero buffer bound wherever a kernel expects a bias it must not read.
    zeros: wgpu::Buffer,
    /// A 16-byte buffer for bindings whose contents a kernel ignores.
    scratch: wgpu::Buffer,
    attention: Mutex<HashMap<u32, Kernel>>,
    encoder_attention: Mutex<HashMap<u32, Kernel>>,
    decoder_attention: Mutex<HashMap<u32, Kernel>>,
    gemv: Mutex<HashMap<u32, Kernel>>,
    /// Wall-clock time the parallel compile took (cold or warm cache).
    pub compile_millis: u128,
}

impl Kernels {
    /// Compiles every static kernel. The 20 pipelines are built in parallel
    /// across threads so driver SPIR-V/DXIL codegen scales with CPU cores even
    /// on a cold `PipelineCache`.
    pub fn new(ctx: &GpuContext) -> Result<Self> {
        let started = std::time::Instant::now();

        let gemm_layout = create_layout(
            ctx,
            "gemm",
            &[
                uniform_entry(0, ctx.uniform_slot_size()),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
            ],
        );
        let rms_layout = create_layout(
            ctx,
            "rms_norm",
            &[
                uniform_entry(0, ctx.uniform_slot_size()),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
            ],
        );
        let qk_layout = create_layout(
            ctx,
            "qk_norm_rope",
            &[
                uniform_entry(0, ctx.uniform_slot_size()),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
                storage_entry(6, false),
            ],
        );
        let conv2d_layout = uniform_and_storage(ctx, "conv2d", 4);
        let glu_layout = uniform_and_storage(ctx, "glu_mask", 2);
        let dw_layout = uniform_and_storage(ctx, "dw_conv1d_silu", 4);
        let swiglu_layout = uniform_and_storage(ctx, "swiglu", 3);
        let add_layout = uniform_and_storage(ctx, "residual_add", 2);
        let embed_layout = create_layout(
            ctx,
            "embed_lookup",
            &[
                uniform_entry(0, ctx.uniform_slot_size()),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
            ],
        );
        let argmax_layout = uniform_and_storage(ctx, "argmax_rows", 2);
        let reorder_layout = create_layout(
            ctx,
            "kv_reorder",
            &[
                uniform_entry(0, ctx.uniform_slot_size()),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
            ],
        );
        let projector_layout = uniform_and_storage(ctx, "projector_expand", 3);
        let group_norm_layout = create_layout(
            ctx,
            "masked_group_norm",
            &[
                uniform_entry(0, ctx.uniform_slot_size()),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
            ],
        );
        let conv1d_layout = uniform_and_storage(ctx, "conv1d_f32", 4);
        let im2col_layout = uniform_and_storage(ctx, "im2col_dilated", 2);
        let mask_layout = uniform_and_storage(ctx, "mask_zero_rows", 1);
        let copy_layout = uniform_and_storage(ctx, "copy", 2);
        let row_copy_layout = uniform_and_storage(ctx, "row_copy", 2);

        let (
            gemm_bf16_v4,
            gemm_bf16_small,
            gemm_bf16_small_v4,
            gemm_f32,
            rms_norm_k,
            qk_norm_rope,
            conv2d,
            glu_mask,
            dw_conv1d_silu,
            swiglu,
            residual_add,
            embed_lookup,
            argmax_rows,
            kv_reorder,
            projector_expand,
            masked_group_norm,
            conv1d_f32,
            mask_zero_rows,
            copy,
            row_copy,
            im2col_dilated,
        ) = std::thread::scope(|scope| {
            // One thread per shader: the drivers compile thousands of lines of
            // SPIR-V/DXIL per pipeline, so this is where wall-clock is saved.
            let wide_fits =
                ctx.limits().max_compute_workgroup_storage_size as usize >= WIDE_GEMM_STORAGE_BYTES;
            let a = wide_fits.then(|| {
                scope.spawn(|| compile(ctx, "gemm_bf16_v4", GEMM_BF16_V4, gemm_layout.clone()))
            });
            let b = scope
                .spawn(|| compile(ctx, "gemm_bf16_small", GEMM_BF16_SMALL, gemm_layout.clone()));
            let b2 = scope.spawn(|| {
                compile(
                    ctx,
                    "gemm_bf16_small_v4",
                    GEMM_BF16_SMALL_V4,
                    gemm_layout.clone(),
                )
            });
            let c = scope.spawn(|| compile(ctx, "gemm_f32", GEMM_F32, gemm_layout.clone()));
            let d = scope.spawn(|| compile(ctx, "rms_norm", RMS_NORM, rms_layout.clone()));
            let e = scope.spawn(|| compile(ctx, "qk_norm_rope", QK_NORM_ROPE, qk_layout.clone()));
            let f = scope.spawn(|| compile(ctx, "conv2d", CONV2D, conv2d_layout.clone()));
            let g = scope.spawn(|| compile(ctx, "glu_mask", GLU_MASK, glu_layout.clone()));
            let h =
                scope.spawn(|| compile(ctx, "dw_conv1d_silu", DW_CONV1D_SILU, dw_layout.clone()));
            let i = scope.spawn(|| compile(ctx, "swiglu", SWIGLU, swiglu_layout.clone()));
            let j = scope.spawn(|| compile(ctx, "residual_add", RESIDUAL_ADD, add_layout.clone()));
            let k =
                scope.spawn(|| compile(ctx, "embed_lookup", EMBED_LOOKUP, embed_layout.clone()));
            let l = scope.spawn(|| compile(ctx, "argmax_rows", ARGMAX_ROWS, argmax_layout.clone()));
            let m = scope.spawn(|| compile(ctx, "kv_reorder", KV_REORDER, reorder_layout.clone()));
            let n = scope.spawn(|| {
                compile(
                    ctx,
                    "projector_expand",
                    PROJECTOR_EXPAND,
                    projector_layout.clone(),
                )
            });
            let o = scope.spawn(|| {
                compile(
                    ctx,
                    "masked_group_norm",
                    MASKED_GROUP_NORM,
                    group_norm_layout.clone(),
                )
            });
            let p = scope.spawn(|| compile(ctx, "conv1d_f32", CONV1D_F32, conv1d_layout.clone()));
            let q =
                scope.spawn(|| compile(ctx, "mask_zero_rows", MASK_ZERO_ROWS, mask_layout.clone()));
            let r = scope.spawn(|| compile(ctx, "copy", COPY, copy_layout.clone()));
            let s = scope.spawn(|| compile(ctx, "row_copy", ROW_COPY, row_copy_layout.clone()));
            let t = scope
                .spawn(|| compile(ctx, "im2col_dilated", IM2COL_DILATED, im2col_layout.clone()));
            let join = |handle: std::thread::ScopedJoinHandle<'_, Kernel>| match handle.join() {
                Ok(kernel) => kernel,
                Err(payload) => std::panic::resume_unwind(payload),
            };
            (
                a.map(join),
                join(b),
                join(b2),
                join(c),
                join(d),
                join(e),
                join(f),
                join(g),
                join(h),
                join(i),
                join(j),
                join(k),
                join(l),
                join(m),
                join(n),
                join(o),
                join(p),
                join(q),
                join(r),
                join(s),
                join(t),
            )
        });

        let argmax_step = {
            let layout = create_layout(
                ctx,
                "argmax_step",
                &[
                    uniform_entry(0, ctx.uniform_slot_size()),
                    storage_entry(1, true),
                    storage_entry(2, false),
                    storage_entry(3, false),
                    storage_entry(4, false),
                ],
            );
            compile(ctx, "argmax_step", ARGMAX_STEP, layout)
        };

        let zeros = ctx.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("kernels-zeros"),
            size: 1 << 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let scratch = ctx.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("kernels-scratch"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Ok(Self {
            gemm_bf16_v4,
            gemm_bf16_small_v4,
            gemm_bf16_small,
            gemm_f32,
            rms_norm: rms_norm_k,
            qk_norm_rope,
            conv2d,
            glu_mask,
            dw_conv1d_silu,
            swiglu,
            residual_add,
            embed_lookup,
            argmax_rows,
            argmax_step,
            kv_reorder,
            projector_expand,
            masked_group_norm,
            conv1d_f32,
            im2col_dilated,
            mask_zero_rows,
            copy,
            row_copy,
            zeros,
            scratch,
            attention: Mutex::new(HashMap::new()),
            encoder_attention: Mutex::new(HashMap::new()),
            decoder_attention: Mutex::new(HashMap::new()),
            gemv: Mutex::new(HashMap::new()),
            compile_millis: started.elapsed().as_millis(),
        })
    }

    /// The zero buffer, bound wherever a kernel expects a bias it must not read.
    pub fn zeros(&self) -> &wgpu::Buffer {
        &self.zeros
    }

    /// A 16-byte buffer for bindings whose contents the kernel ignores.
    pub fn scratch(&self) -> &wgpu::Buffer {
        &self.scratch
    }

    /// Dispatches `kernel` with one group-0 bind group and a dynamic uniform
    /// offset.
    fn run(
        encoder: &mut wgpu::CommandEncoder,
        kernel: &Kernel,
        group: &wgpu::BindGroup,
        offset: u32,
        workgroups: (u32, u32, u32),
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("kernel"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&kernel.pipeline);
        pass.set_bind_group(0, group, &[offset]);
        pass.dispatch_workgroups(
            workgroups.0.max(1),
            workgroups.1.max(1),
            workgroups.2.max(1),
        );
    }

    /// The `f32` GEMM used by the alignment heads' projections.
    pub fn gemm_f32(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        gemm: &Gemm<'_>,
    ) -> Result<()> {
        self.gemm_f32_flags(ctx, encoder, gemm, 0)
    }

    /// [`Self::gemm_f32`] with the exact (`erf`-based) GELU fused into the
    /// epilogue, which is what the word boundary head's dilated convolutions
    /// need on top of their bias.
    pub fn gemm_f32_gelu(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        gemm: &Gemm<'_>,
    ) -> Result<()> {
        self.gemm_f32_flags(ctx, encoder, gemm, GEMM_GELU)
    }

    fn gemm_f32_flags(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        gemm: &Gemm<'_>,
        extra_flags: u32,
    ) -> Result<()> {
        if gemm.m == 0 || gemm.n == 0 || gemm.k == 0 {
            return Ok(());
        }
        // `A` and `W` are staged as `vec4`s along `k`, so `K` must be a multiple
        // of 16 and the source offset must be `vec4`-aligned. The `C` epilogue
        // stores scalars, so `M`/`N` may be any size (the CTC head's `N` is the
        // 14965-class alignment vocabulary).
        ensure_stage!(
            CohereAsrError::options,
            gemm.k.is_multiple_of(16) && gemm.a_offset.is_multiple_of(4),
            "gemm_f32 stages `vec4` operands: k={} offset={}",
            gemm.k,
            gemm.a_offset
        );
        let params = gemm.params();
        let params = GemmParams {
            flags: params.flags | extra_flags,
            ..params
        };
        let uniform = ctx.uniform(bytemuck::bytes_of(&params))?;
        let group = bind_group(
            ctx,
            &self.gemm_f32,
            "gemm_f32",
            &[
                (0, ctx.ring_binding(uniform)),
                (1, slice_binding(gemm.a, gemm.a_offset, gemm.m * gemm.k)),
                (2, gemm.w.as_entire_binding()),
                (3, gemm.bias.unwrap_or(&self.zeros).as_entire_binding()),
                (4, slice_binding(gemm.c, gemm.c_offset, gemm.m * gemm.n)),
            ],
        );
        Kernels::run(
            encoder,
            &self.gemm_f32,
            &group,
            uniform.offset as u32,
            (gemm.n.div_ceil(64) as u32, gemm.m.div_ceil(128) as u32, 1),
        );
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// GEMM
// ---------------------------------------------------------------------------

/// A dense GEMM: `C = alpha * A @ W^T + bias + beta * C`.
#[derive(Clone, Copy)]
pub struct Gemm<'a> {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    /// `[m, k]` `f32` activations.
    pub a: &'a wgpu::Buffer,
    /// `[n, k]` weights: packed BF16 `u32` words for [`Kernels::gemm_bf16`],
    /// `f32` for [`Kernels::gemm_f32`].
    pub w: &'a wgpu::Buffer,
    pub bias: Option<&'a wgpu::Buffer>,
    /// `[m, n]` `f32` destination, read when `beta != 0`.
    pub c: &'a wgpu::Buffer,
    pub alpha: f32,
    pub beta: f32,
    /// Element offset into `a`, for one source chunk inside a packed batch.
    pub a_offset: usize,
    /// Element offset into `c`.
    pub c_offset: usize,
}

/// A storage binding narrowed to `count` elements starting at `offset`.
/// Workgroup geometry for a 1-D range of `total` scalar elements at 256 threads
/// per workgroup.
///
/// A 900 s audio's packed encoder batch reaches tens of millions of elements,
/// which is past the 65535-workgroup limit of one dispatch dimension, so the
/// shaders flatten `(x, y)` as `gid.x + gid.y * 65535 * 256` and this splits the
/// range across both.
fn range_256(total: usize) -> (u32, u32, u32) {
    let groups = total.div_ceil(256);
    (
        groups.min(65535) as u32,
        groups.div_ceil(65535).max(1) as u32,
        1,
    )
}

fn slice_binding(buffer: &wgpu::Buffer, offset: usize, count: usize) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::Buffer(wgpu::BufferBinding {
        buffer,
        offset: (offset * 4) as u64,
        size: std::num::NonZeroU64::new((count as u64 * 4).max(4)),
    })
}

impl Gemm<'_> {
    fn params(&self) -> GemmParams {
        GemmParams {
            m: self.m as u32,
            n: self.n as u32,
            k: self.k as u32,
            flags: if self.bias.is_some() {
                GEMM_HAS_BIAS
            } else {
                0
            },
            alpha: self.alpha,
            beta: self.beta,
            ..Default::default()
        }
    }
}

impl Kernels {
    /// `C[M, N] = alpha * A[M, K] @ W_bf16[N, K]^T + bias[N] + beta * C[M, N]`.
    ///
    /// The 128x128 tile is used once `M` fills a row tile and `K` is a multiple
    /// of 16 (which is what the vectorised `vec4<u32>` staging needs); every
    /// other shape goes through the 32x64 tile. `alpha`/`beta` let the Macaron
    /// half-layers and `o_proj + residual` fuse into the GEMM instead of a
    /// second pass over `C`.
    pub fn gemm_bf16(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        gemm: &Gemm<'_>,
    ) -> Result<()> {
        self.gemm_bf16_flags(ctx, encoder, gemm, 0)
    }

    /// [`Self::gemm_bf16`] with SiLU fused into the epilogue.
    pub fn gemm_bf16_silu(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        gemm: &Gemm<'_>,
    ) -> Result<()> {
        self.gemm_bf16_flags(ctx, encoder, gemm, GEMM_SILU)
    }

    /// Whether this adapter can launch the double-buffered wide tile.
    ///
    /// `gemm_bf16_v4.wgsl` double-buffers `BM = 128` rows and `BN = 64` columns
    /// of `BK = 16`, i.e. `2 * (128 + 64) * 5` `vec4`s of workgroup storage:
    /// 30 KiB. That is above the 16 KiB WebGPU baseline, so the tile is chosen
    /// per adapter instead of assumed — a 16 KiB device runs the narrow
    /// `gemm_bf16_v4_small` tile for every shape, which is slower but identical
    /// in result. The measured cost of single-buffering the wide tile instead
    /// (`ffn-gate-up` at `m=1500 n=4608 k=768` on one discrete GPU: 3.96 ms
    /// against 3.48) is why the fast tile is kept where the adapter allows it.
    fn wide_gemm_fits(&self, ctx: &GpuContext) -> bool {
        ctx.limits().max_compute_workgroup_storage_size as usize >= WIDE_GEMM_STORAGE_BYTES
    }

    fn gemm_bf16_flags(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        gemm: &Gemm<'_>,
        extra_flags: u32,
    ) -> Result<()> {
        if gemm.m == 0 || gemm.n == 0 || gemm.k == 0 {
            return Ok(());
        }
        // The wide tile stages `A` as `vec4<f32>` and the packed BF16 weights as
        // `vec4<u32>`, so `K` must be a multiple of 32: every tensor in both
        // published checkpoints is, and the small-M tile covers the rest.
        let aligned = gemm.k.is_multiple_of(32) && gemm.a_offset.is_multiple_of(4);
        let (kernel, tile_m, tile_n) = match (gemm.m > 32 && aligned, self.gemm_bf16_v4.as_ref()) {
            (true, Some(v4)) if self.wide_gemm_fits(ctx) => (v4, 128usize, 64usize),
            _ if aligned => (&self.gemm_bf16_small_v4, 32, 64),
            _ => (&self.gemm_bf16_small, 32, 64),
        };
        let params = gemm.params();
        let params = GemmParams {
            flags: params.flags | extra_flags,
            ..params
        };
        let uniform = ctx.uniform(bytemuck::bytes_of(&params))?;
        let group = bind_group(
            ctx,
            kernel,
            "gemm_bf16",
            &[
                (0, ctx.ring_binding(uniform)),
                (1, slice_binding(gemm.a, gemm.a_offset, gemm.m * gemm.k)),
                (2, gemm.w.as_entire_binding()),
                (3, gemm.bias.unwrap_or(&self.zeros).as_entire_binding()),
                (4, slice_binding(gemm.c, gemm.c_offset, gemm.m * gemm.n)),
            ],
        );
        let workgroups = (
            gemm.n.div_ceil(tile_n) as u32,
            gemm.m.div_ceil(tile_m) as u32,
            1,
        );
        Kernels::run(encoder, kernel, &group, uniform.offset as u32, workgroups);
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Batched GEMV
// ---------------------------------------------------------------------------

/// `Y[S, N] = alpha * X[S, K] @ W_bf16[N, K]^T + bias[N] + beta * Y[S, N]`.
#[derive(Clone, Copy)]
pub struct Gemv<'a> {
    /// Active slots (`1..=16`, the decoder's beam lanes).
    pub slots: usize,
    pub k: usize,
    pub n: usize,
    /// `[slots, k]` `f32`.
    pub x: &'a wgpu::Buffer,
    /// `[n, k]` packed BF16 `u32` words (`k` must be a multiple of 8).
    pub w: &'a wgpu::Buffer,
    pub bias: Option<&'a wgpu::Buffer>,
    /// `[slots, n]` `f32`, read when `beta != 0`.
    pub y: &'a wgpu::Buffer,
    pub alpha: f32,
    pub beta: f32,
}

impl Kernels {
    /// Multi-slot batched GEMV: each packed `vec4<u32>` weight chunk is read
    /// **once** from VRAM and reused by every active slot in registers, which is
    /// what keeps single-token speculative/beam decode weight-bandwidth-bound
    /// instead of instruction-bound.
    pub fn gemv_bf16_batch(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        args: &Gemv<'_>,
    ) -> Result<()> {
        if args.slots == 0 || args.n == 0 || args.k == 0 {
            return Ok(());
        }
        if !args.k.is_multiple_of(8) {
            return Err(invalid(format!(
                "batched BF16 GEMV needs k % 8 == 0 for `vec4<u32>` weight loads, got k={}",
                args.k
            )));
        }
        let mut cache = self
            .gemv
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let max_slots = 16usize;
        for start in (0..args.slots).step_by(max_slots) {
            let width = (args.slots - start).min(max_slots);
            cache.entry(width as u32).or_insert_with(|| {
                let source = gemv_source(ctx, width);
                let layout = create_layout(
                    ctx,
                    "gemv_bf16_batch",
                    &[
                        uniform_entry(0, ctx.uniform_slot_size()),
                        storage_entry(1, true),
                        storage_entry(2, true),
                        storage_entry(3, true),
                        storage_entry(4, false),
                    ],
                );
                compile(ctx, "gemv_bf16_batch", &source, layout)
            });
            let kernel = cache
                .get(&(width as u32))
                .ok_or_else(|| gpu(anyhow::anyhow!("gemv kernel vanished")))?;
            let params = GemvParams {
                k: args.k as u32,
                n: args.n as u32,
                slots: width as u32,
                flags: if args.bias.is_some() { 1 } else { 0 },
                alpha: args.alpha,
                beta: args.beta,
                ..Default::default()
            };
            let uniform = ctx.uniform(bytemuck::bytes_of(&params))?;
            // A slot group starts `start * k` floats into the activation buffer.
            let x_offset = (start * args.k * 4) as u64;
            let y_offset = (start * args.n * 4) as u64;
            let x_binding = wgpu::BufferBinding {
                buffer: args.x,
                offset: x_offset,
                size: None,
            };
            let y_binding = wgpu::BufferBinding {
                buffer: args.y,
                offset: y_offset,
                size: None,
            };
            let group = bind_group(
                ctx,
                kernel,
                "gemv_bf16_batch",
                &[
                    (0, ctx.ring_binding(uniform)),
                    (1, wgpu::BindingResource::Buffer(x_binding)),
                    (2, args.w.as_entire_binding()),
                    (3, args.bias.unwrap_or(&self.zeros).as_entire_binding()),
                    (4, wgpu::BindingResource::Buffer(y_binding)),
                ],
            );
            Kernels::run(
                encoder,
                kernel,
                &group,
                uniform.offset as u32,
                (args.n.div_ceil(8) as u32, 1, 1),
            );
        }
        Ok(())
    }

    /// Single-slot GEMV, the `S = 1` case of [`Self::gemv_bf16_batch`].
    pub fn gemv_bf16(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        args: &Gemv<'_>,
    ) -> Result<()> {
        self.gemv_bf16_batch(ctx, encoder, args)
    }
}

/// Builds the batched GEMV shader for `slots` active slots.
///
/// One workgroup owns eight output rows (one warp each) and streams the keys in
/// 256-element sections: every slot's activation section is staged once into
/// shared memory, so the `x` re-reads that would otherwise dominate the traffic
/// (one row per warp) come from shared memory while the packed BF16 weights come
/// straight from VRAM, once per row and reused by all slots in registers.
fn gemv_source(ctx: &GpuContext, slots: usize) -> String {
    let (reduce, reduce_call) = reduction(ctx);
    let mut accumulators = String::new();
    let mut unpack = String::new();
    let mut dots = String::new();
    let mut finish = String::new();
    for word in 0..4 {
        let component = ["x", "y", "z", "w"][word];
        unpack.push_str(&format!(
            "            let w{0} = lo(wv.{1});\n            let w{2} = hi(wv.{1});\n",
            2 * word,
            component,
            2 * word + 1
        ));
    }
    for slot in 0..slots {
        accumulators.push_str(&format!("    var acc{slot} = 0.0;\n"));
        dots.push_str(&format!(
            "                let xs{slot}a = xt[{slot} * KV + lane * 2u];\n                let xs{slot}b = xt[{slot} * KV + lane * 2u + 1u];\n"
        ));
        let values = [
            format!("xs{slot}a.x"),
            format!("xs{slot}a.y"),
            format!("xs{slot}a.z"),
            format!("xs{slot}a.w"),
            format!("xs{slot}b.x"),
            format!("xs{slot}b.y"),
            format!("xs{slot}b.z"),
            format!("xs{slot}b.w"),
        ];
        for (index, value) in values.iter().enumerate() {
            dots.push_str(&format!(
                "                acc{slot} = fma(w{index}, {value}, acc{slot});\n"
            ));
        }
        finish.push_str(&format!(
            "    let total{slot} = {reduce_call}(acc{slot}, warp, lane);\n    if (lane == 0u && live) {{\n        var v = total{slot} * p.alpha;\n        if (has_bias) {{ v = v + bias[r]; }}\n        if (p.beta != 0.0) {{ v = v + p.beta * y[{slot} * p.n + r]; }}\n        y[{slot} * p.n + r] = v;\n    }}\n"
        ));
    }
    format!(
        "\
// Batched BF16 GEMV: `Y[S, N] = alpha * X[S, K] @ W[N, K]^T + bias + beta * Y`.
//
// One warp per output row, eight rows per workgroup, keys streamed in
// `KS`-element sections. Each lane owns one `vec4<u32>` weight chunk (eight BF16
// values, one `LDG.128`) and accumulates the dot product for **every** active
// slot before moving on, so the weight stream is read exactly once per row no
// matter how many slots are decoding.
//
// The activation sections are staged into shared memory once per workgroup, so
// the `S`-fold `x` traffic that a row-per-warp layout would otherwise generate
// stays inside the SM.
struct GemvParams {{
    k: u32,
    n: u32,
    slots: u32,
    flags: u32,
    alpha: f32,
    beta: f32,
    _p0: f32,
    _p1: f32,
}};

@group(0) @binding(0) var<uniform> p: GemvParams;
@group(0) @binding(1) var<storage, read> axes: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> weight: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

const SLOTS: u32 = {slots}u;
const RPW: u32 = 8u;
/// Key-section width in floats and in `vec4`s.
const KS: u32 = 256u;
const KV: u32 = 64u;
/// `vec4<u32>` weight chunks consumed per section (256 BF16 values).
const WKV: u32 = 32u;

var<workgroup> red: array<f32, 256>;
var<workgroup> xt: array<vec4<f32>, {xt_slots}>;

fn lo(word: u32) -> f32 {{ return bitcast<f32>(word << 16u); }}
fn hi(word: u32) -> f32 {{ return bitcast<f32>(word & 0xFFFF0000u); }}

{reduce}

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let lane = lid.x & 31u;
    let warp = lid.x >> 5u;
    let row = wid.x * RPW + warp;
    let live = row < p.n;
    let r = min(row, p.n - 1u);
    let k4 = p.k >> 2u;
    let word_chunks = p.k >> 3u;
    let has_bias = (p.flags & 1u) != 0u;
    let sections = (p.k + KS - 1u) / KS;
{accumulators}
    for (var sec = 0u; sec < sections; sec = sec + 1u) {{
        let base = sec * KV;
        for (var t = lid.x; t < SLOTS * KV; t = t + 256u) {{
            let slot = t / KV;
            let part = t % KV;
            let index = base + part;
            var v = vec4<f32>(0.0);
            if (index < k4) {{
                v = axes[slot * k4 + index];
            }}
            xt[t] = v;
        }}
        workgroupBarrier();
        let chunk = sec * WKV + lane;
        if (chunk < word_chunks) {{
            let wv = weight[r * word_chunks + chunk];
{unpack}{dots}        }}
        workgroupBarrier();
    }}
{finish}}}
",
        slots = slots,
        xt_slots = slots * 64,
        reduce = reduce,
        accumulators = accumulators,
        unpack = unpack,
        dots = dots,
        finish = finish,
    )
}

// ---------------------------------------------------------------------------
// Attention
// ---------------------------------------------------------------------------

/// One attention dispatch: `slots * q_len` queries of each head, reading a
/// `[kv_lanes, kv_len, kv_heads, head_dim]` key/value arena.
#[derive(Clone, Copy)]
pub struct Attention<'a> {
    pub slots: usize,
    pub q_len: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub kv_len: usize,
    /// Keys per KV lane in the `k`/`v` buffers (the cache's `max_len`). `0`
    /// means "contiguous", i.e. the lane stride is `kv_len`.
    pub kv_alloc: usize,
    /// Padding mask on the key axis; keys at or past it are invisible.
    pub kv_valid: usize,
    /// Per-KV-lane padding mask (`[kv_lanes]` `u32`), read by `slot_map[slot]`;
    /// `Some` makes a single cross-attention dispatch handle chunks of
    /// different encoder lengths without padding contamination.
    pub kv_valid_per_lane: Option<&'a wgpu::Buffer>,
    /// Position of the first query row (decoder self-attention).
    pub pos_offset: usize,
    pub scale: f32,
    pub causal: bool,
    /// First key/value row of this chunk inside a packed batch (`0` for a
    /// single chunk).
    pub kv_offset: usize,
    /// First query row of this chunk inside a packed batch (`0` for a single
    /// chunk); only the shared-memory encoder attention reads it.
    pub q_offset: usize,
    /// `[slots, q_len, heads, head_dim]`.
    pub q: &'a wgpu::Buffer,
    /// `[kv_lanes, kv_len, kv_heads, head_dim]`.
    pub k: &'a wgpu::Buffer,
    pub v: &'a wgpu::Buffer,
    /// `[slots]` `u32`: query slot -> KV lane.
    pub slot_map: &'a wgpu::Buffer,
    /// `[slots, q_len, heads, head_dim]`.
    pub out: &'a wgpu::Buffer,
}

impl Kernels {
    /// Streamed online-softmax attention (see the module docs of `attn.wgsl`).
    pub fn attention(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        args: &Attention<'_>,
    ) -> Result<()> {
        if args.slots == 0 || args.q_len == 0 || args.heads == 0 || args.kv_len == 0 {
            return Ok(());
        }
        if !args.heads.is_multiple_of(args.kv_heads) || args.kv_heads == 0 {
            return Err(invalid(format!(
                "attention needs heads ({}) to be a multiple of kv_heads ({})",
                args.heads, args.kv_heads
            )));
        }
        let depth = (args.head_dim / 32) as u32;
        // One warp per workgroup when there is a single query per lane: the
        // fallback cross-lane reduction then never has to rendezvous with a
        // second warp, which is most of the cost of the streaming kernel.
        let warps = if args.q_len == 1 { 1usize } else { 8 };
        let key = depth | ((warps as u32) << 8);
        let mut cache = self
            .attention
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        cache.entry(key).or_insert_with(|| {
            let source = attention_source(ctx, args.head_dim as u32, warps);
            let layout = create_layout(
                ctx,
                "attn",
                &[
                    uniform_entry(0, ctx.uniform_slot_size()),
                    storage_entry(1, true),
                    storage_entry(2, true),
                    storage_entry(3, true),
                    storage_entry(4, false),
                    storage_entry(5, true),
                    storage_entry(6, true),
                ],
            );
            compile(ctx, "attn", &source, layout)
        });
        let kernel = cache
            .get(&key)
            .ok_or_else(|| gpu(anyhow::anyhow!("attention kernel vanished")))?;
        let params = AttnParams {
            slots: args.slots as u32,
            q_len: args.q_len as u32,
            heads: args.heads as u32,
            kv_heads: args.kv_heads as u32,
            head_dim: args.head_dim as u32,
            kv_len: args.kv_len as u32,
            kv_alloc: args.kv_alloc.max(args.kv_len) as u32,
            kv_valid: args.kv_valid.min(args.kv_len) as u32,
            pos_offset: args.pos_offset as u32,
            head_groups: (args.heads / args.kv_heads) as u32,
            flags: if args.causal { ATTN_CAUSAL } else { 0 }
                | if args.kv_valid_per_lane.is_some() {
                    ATTN_PER_LANE_VALID
                } else {
                    0
                },
            q_off: args.q_offset as u32,
            scale: args.scale,
            kv_off: args.kv_offset as u32,
            _p2: 0,
        };
        let uniform = ctx.uniform(bytemuck::bytes_of(&params))?;
        let group = bind_group(
            ctx,
            kernel,
            "attn",
            &[
                (0, ctx.ring_binding(uniform)),
                (1, args.q.as_entire_binding()),
                (2, args.k.as_entire_binding()),
                (3, args.v.as_entire_binding()),
                (4, args.out.as_entire_binding()),
                (5, args.slot_map.as_entire_binding()),
                (
                    6,
                    args.kv_valid_per_lane
                        .unwrap_or(self.scratch())
                        .as_entire_binding(),
                ),
            ],
        );
        let flat = args.slots * args.q_len * args.heads;
        Kernels::run(
            encoder,
            kernel,
            &group,
            uniform.offset as u32,
            (flat.div_ceil(warps) as u32, 1, 1),
        );
        Ok(())
    }

    /// Encoder bidirectional self-attention (non-causal, padding-masked keys).
    ///
    /// Single-lane, non-causal, `heads == kv_heads` shapes take the
    /// shared-memory tiled kernel, [`ENCODER_ATTN_SMEM`], which reuses one key
    /// tile across `QPW` queries. Everything else — grouped KV, a `head_dim` that
    /// is not a multiple of 32, or an adapter whose workgroup limits cannot hold
    /// that kernel — falls back to the generic streaming [`Self::attention`],
    /// which honours the same packed-batch row offsets.
    pub fn encoder_attn(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        args: &Attention<'_>,
    ) -> Result<()> {
        let tiled = args.slots == 1
            && !args.causal
            && args.kv_heads == args.heads
            && args.head_dim.is_multiple_of(32)
            && args.head_dim >= 32
            && args.kv_valid >= args.kv_len
            && self.encoder_attn_fits(ctx, args.head_dim);
        if !tiled || args.q_len == 0 || args.heads == 0 || args.kv_len == 0 {
            return self.attention(ctx, encoder, args);
        }
        let dim = args.head_dim as u32;
        let mut cache = self
            .encoder_attention
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        cache.entry(dim).or_insert_with(|| {
            let source = encoder_attn_source(ctx, dim);
            let layout = create_layout(
                ctx,
                "encoder_attn_smem",
                &[
                    uniform_entry(0, ctx.uniform_slot_size()),
                    storage_entry(1, true),
                    storage_entry(2, true),
                    storage_entry(3, true),
                    storage_entry(4, false),
                ],
            );
            compile(ctx, "encoder_attn_smem", &source, layout)
        });
        let kernel = cache
            .get(&dim)
            .ok_or_else(|| gpu(anyhow::anyhow!("encoder attention kernel vanished")))?;
        let params = EncAttnParams {
            q_len: args.q_len as u32,
            heads: args.heads as u32,
            head_dim: dim,
            kv_len: args.kv_len as u32,
            q_off: args.q_offset as u32,
            kv_off: args.kv_offset as u32,
            scale: args.scale,
            _p1: 0.0,
            _p2: 0,
            _p3: 0,
        };
        let uniform = ctx.uniform(bytemuck::bytes_of(&params))?;
        let group = bind_group(
            ctx,
            kernel,
            "encoder_attn_smem",
            &[
                (0, ctx.ring_binding(uniform)),
                (1, args.q.as_entire_binding()),
                (2, args.k.as_entire_binding()),
                (3, args.v.as_entire_binding()),
                (4, args.out.as_entire_binding()),
            ],
        );
        // Must match `QPW` in `src/shaders/encoder_attn_smem.wgsl`.
        let blocks = (args.q_len as u32).div_ceil(ENCODER_ATTN_QPW);
        Kernels::run(
            encoder,
            kernel,
            &group,
            uniform.offset as u32,
            ((args.heads as u32).saturating_mul(blocks), 1, 1),
        );
        Ok(())
    }

    /// Whether this adapter can launch [`ENCODER_ATTN_SMEM`] at `head_dim`.
    ///
    /// The kernel is the fast path, not the only path: `QPW` queries per
    /// workgroup of 512 threads needs `48 * (head_dim + 1) + QPW * 32` floats of
    /// workgroup storage, which is 20 KiB at `head_dim = 96` and 32 KiB at 160.
    /// A 16 KiB / 256-invocation baseline adapter therefore runs the streaming
    /// kernel instead of failing, which is the whole point of gating on the
    /// device's own limits rather than on a card name.
    fn encoder_attn_fits(&self, ctx: &GpuContext, head_dim: usize) -> bool {
        let limits = ctx.limits();
        let stride = head_dim as u64 + 1;
        let bytes = (ENCODER_ATTN_TK as u64 * stride
            + ENCODER_ATTN_QPW as u64 * stride
            + ENCODER_ATTN_QPW as u64 * ENCODER_ATTN_TK as u64)
            * 4;
        limits.max_compute_invocations_per_workgroup >= ENCODER_ATTN_QPW * 32
            && limits.max_compute_workgroup_storage_size as u64 >= bytes
    }

    /// Decoder self-attention: causal, `q_len == 1` for incremental decode.
    pub fn decoder_self_attn(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        args: &Attention<'_>,
    ) -> Result<()> {
        self.decode_step_attn(ctx, encoder, args)
    }

    /// Decoder cross-attention: non-causal over the source chunk, `slot_map`
    /// giving beam lanes one shared source KV cache.
    pub fn decoder_cross_attn(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        args: &Attention<'_>,
    ) -> Result<()> {
        self.decode_step_attn(ctx, encoder, args)
    }

    /// Single-query decode attention through `decoder_attn_smem.wgsl`, whose
    /// warp owns one `(slot, head)` with the **lanes as keys**, so no key in the
    /// loop needs a cross-lane reduction or a barrier. Every other shape
    /// (prefill, multi-query tiles) keeps the streaming kernel.
    fn decode_step_attn(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        args: &Attention<'_>,
    ) -> Result<()> {
        let tiled = args.q_len == 1
            && args.head_dim.is_multiple_of(32)
            && args.head_dim >= 32
            && args.head_dim <= 8 * 32
            && args.heads.is_multiple_of(args.kv_heads)
            && args.kv_heads > 0;
        if !tiled {
            return self.attention(ctx, encoder, args);
        }
        let dim = args.head_dim as u32;
        let mut cache = self
            .decoder_attention
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        cache.entry(dim).or_insert_with(|| {
            let source = decoder_attn_source(dim);
            let layout = create_layout(
                ctx,
                "decoder_attn_smem",
                &[
                    uniform_entry(0, ctx.uniform_slot_size()),
                    storage_entry(1, true),
                    storage_entry(2, true),
                    storage_entry(3, true),
                    storage_entry(4, true),
                    storage_entry(5, true),
                    storage_entry(6, false),
                ],
            );
            compile(ctx, "decoder_attn_smem", &source, layout)
        });
        let kernel = cache
            .get(&dim)
            .ok_or_else(|| gpu(anyhow::anyhow!("decoder attention kernel vanished")))?;
        let params = DecAttnParams {
            slots: args.slots as u32,
            heads: args.heads as u32,
            kv_heads: args.kv_heads as u32,
            head_groups: (args.heads / args.kv_heads) as u32,
            kv_len: args.kv_len as u32,
            kv_alloc: args.kv_alloc.max(args.kv_len) as u32,
            kv_valid: args.kv_valid.min(args.kv_len).max(1) as u32,
            pos_offset: args.pos_offset as u32,
            flags: if args.causal { ATTN_CAUSAL } else { 0 }
                | if args.kv_valid_per_lane.is_some() {
                    ATTN_PER_LANE_VALID
                } else {
                    0
                },
            scale: args.scale,
            ..Default::default()
        };
        let uniform = ctx.uniform(bytemuck::bytes_of(&params))?;
        let group = bind_group(
            ctx,
            kernel,
            "decoder_attn_smem",
            &[
                (0, ctx.ring_binding(uniform)),
                (1, args.q.as_entire_binding()),
                (2, args.k.as_entire_binding()),
                (3, args.v.as_entire_binding()),
                (4, args.slot_map.as_entire_binding()),
                (
                    5,
                    args.kv_valid_per_lane
                        .unwrap_or(self.scratch())
                        .as_entire_binding(),
                ),
                (6, args.out.as_entire_binding()),
            ],
        );
        Kernels::run(
            encoder,
            kernel,
            &group,
            uniform.offset as u32,
            ((args.slots * args.heads) as u32, 1, 1),
        );
        Ok(())
    }
}

/// Builds `decoder_attn_smem.wgsl` for one head width.
fn decoder_attn_source(head_dim: u32) -> String {
    let depth = (head_dim / 32) as usize;

    let mut acc_init = String::new();
    let mut rescale = String::new();
    let mut acc = String::new();
    let mut store = String::new();
    for i in 0..depth {
        let offset = i * 32;
        acc_init.push_str(&format!("    var acc{i} = 0.0;\n"));
        rescale.push_str(&format!("        acc{i} = acc{i} * alpha;\n"));
        if i > 0 {
            acc.push_str(&format!(
                "            acc{i} = fma(w, vals[v_base + lane + {offset}u], acc{i});\n"
            ));
            store.push_str(&format!(
                "    out[q_base + lane + {offset}u] = acc{i} * inv;\n"
            ));
        }
    }
    DECODER_ATTN_SMEM
        .replace("{{DIM}}", &head_dim.to_string())
        .replace("{{DPT}}", &depth.to_string())
        .replace("{{ACC_INIT}}", acc_init.trim_end())
        .replace("{{ACC_RESCALE}}", rescale.trim_end())
        .replace("{{ACC}}", acc.trim_end())
        .replace("{{STORE}}", store.trim_end())
}

/// Builds the shared-memory tiled encoder attention shader for one head width.
fn encoder_attn_source(ctx: &GpuContext, head_dim: u32) -> String {
    let _ = ctx;
    let depth = (head_dim / 32) as usize;
    let mut acc_init = String::new();
    let mut rescale = String::new();
    let mut acc = String::new();
    let mut store = String::new();
    for i in 0..depth {
        let offset = i * 32;
        acc_init.push_str(&format!("    var acc{i} = 0.0;\n"));
        rescale.push_str(&format!("            acc{i} = acc{i} * alpha;\n"));
        acc.push_str(&format!(
            "                acc{i} = fma(w, tile[base + {offset}u], acc{i});\n"
        ));
        store.push_str(&format!("    out[qb + lane + {offset}u] = acc{i} * inv;\n"));
    }
    ENCODER_ATTN_SMEM
        .replace("{{DIM}}", &head_dim.to_string())
        .replace("{{DPT}}", &depth.to_string())
        .replace("{{ACC_INIT}}", acc_init.trim_end())
        .replace("{{ACC_RESCALE}}", rescale.trim_end())
        .replace("{{ACC}}", acc.trim_end())
        .replace("{{STORE}}", store.trim_end())
}

/// Builds the attention shader for one accumulator depth.
fn attention_source(ctx: &GpuContext, head_dim: u32, warps: usize) -> String {
    let depth = (head_dim / 32) as usize;
    let mut load_q = String::new();
    let mut acc_init = String::new();
    let mut dot = String::new();
    let mut acc = String::new();
    let mut store = String::new();
    for i in 0..depth {
        let offset = i * 32;
        load_q.push_str(&format!("    let q{i} = q[q_base + lane + {offset}u];\n"));
        acc_init.push_str(&format!("    var acc{i} = 0.0;\n"));
        dot.push_str(&format!(
            "            partial = fma(q{i}, keys[k_base + lane + {offset}u], partial);\n"
        ));
        acc.push_str(&format!(
            "            acc{i} = acc{i} * alpha + weight * vals[v_base + lane + {offset}u];\n"
        ));
        store.push_str(&format!(
            "    out[q_base + lane + {offset}u] = acc{i} * inv;\n"
        ));
    }
    let (reduce, reduce_call) = reduction(ctx);
    ATTN_TEMPLATE
        .replace("{{WARPS}}", &warps.to_string())
        .replace("{{WG}}", &(warps * 32).to_string())
        .replace("{{DPT}}", &depth.to_string())
        .replace("{{REDUCE}}", &reduce)
        .replace("{{REDUCE_CALL}}", reduce_call)
        .replace("{{LOAD_Q}}", load_q.trim_end())
        .replace("{{ACC_INIT}}", acc_init.trim_end())
        .replace("{{DOT}}", dot.trim_end())
        .replace("{{ACC}}", acc.trim_end())
        .replace("{{STORE}}", store.trim_end())
}

/// The warp-sum snippet: `subgroupAdd` when the adapter validated subgroups, a
/// shared-memory reduction otherwise. Both expose `warp_total(v, warp, lane)`.
fn reduction(ctx: &GpuContext) -> (String, &'static str) {
    if ctx.subgroup_enabled() {
        (
            "enable subgroups;\n\n\
fn warp_total(v: f32, warp: u32, lane: u32) -> f32 {\n    \
    let _ = warp;\n    let _ = lane;\n    return subgroupAdd(v);\n}"
                .to_string(),
            "warp_total",
        )
    } else {
        (
            "fn warp_total(v: f32, warp: u32, lane: u32) -> f32 {\n    \
    red[warp * 32u + lane] = v;\n    workgroupBarrier();\n    var total = 0.0;\n    \
    for (var i = 0u; i < 32u; i = i + 1u) {\n        total = total + red[warp * 32u + i];\n    }\n    \
    return total;\n}"
                .to_string(),
            "warp_total",
        )
    }
}

// ---------------------------------------------------------------------------
// Norms and RoPE
// ---------------------------------------------------------------------------

/// Row-wise RMSNorm.
#[derive(Clone, Copy)]
pub struct RmsNorm<'a> {
    pub rows: usize,
    pub dim: usize,
    pub eps: f32,
    /// `[rows, dim]`.
    pub x: &'a wgpu::Buffer,
    /// `[dim]`.
    pub weight: &'a wgpu::Buffer,
    /// `[rows, dim]`.
    pub out: &'a wgpu::Buffer,
}

/// Per-head RMSNorm, optionally with RoPE and optionally into a KV cache lane.
#[derive(Clone, Copy)]
pub struct QkNorm<'a> {
    pub rows: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub pos_offset: usize,
    pub eps: f32,
    pub rope: bool,
    /// Every row uses `pos_offset` instead of `pos_offset + row` (a batched
    /// decode step, where all lanes advance together).
    pub broadcast_position: bool,
    /// Element offset into `x` and `out`, for one lane inside a packed batch.
    pub x_offset: usize,
    pub out_offset: usize,
    /// `[rows, heads, head_dim]`.
    pub x: &'a wgpu::Buffer,
    /// `[head_dim]`.
    pub weight: &'a wgpu::Buffer,
    /// `[max_pos, head_dim/2]`.
    pub cos: &'a wgpu::Buffer,
    /// `[max_pos, head_dim/2]`.
    pub sin: &'a wgpu::Buffer,
    /// `[rows, heads, head_dim]` destination when `scatter` is `false`.
    pub out: &'a wgpu::Buffer,
    /// KV cache `[lanes, max_len, kv_heads, head_dim]` when `scatter` is `true`.
    pub cache: &'a wgpu::Buffer,
    pub scatter: Option<Scatter>,
}

/// Where [`Kernels::qk_norm_rope`] writes when `QkNorm::scatter` is set.
#[derive(Clone, Copy, Debug)]
pub struct Scatter {
    pub lane: usize,
    pub cache_pos: usize,
    pub max_len: usize,
    /// KV heads of the cache; must equal `heads` for the write to line up.
    pub kv_heads: usize,
    /// Row `r` scatters into lane `lane + r` (one row per decode lane).
    pub per_row: bool,
}

impl Kernels {
    /// `out = weight * x / sqrt(mean(x^2) + eps)` per row.
    pub fn rms_norm(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        args: &RmsNorm<'_>,
    ) -> Result<()> {
        if args.rows == 0 || args.dim == 0 {
            return Ok(());
        }
        let params = RmsParams {
            rows: args.rows as u32,
            dim: args.dim as u32,
            eps: args.eps,
            ..Default::default()
        };
        let uniform = ctx.uniform(bytemuck::bytes_of(&params))?;
        let group = bind_group(
            ctx,
            &self.rms_norm,
            "rms_norm",
            &[
                (0, ctx.ring_binding(uniform)),
                (1, args.x.as_entire_binding()),
                (2, args.weight.as_entire_binding()),
                (3, args.out.as_entire_binding()),
            ],
        );
        Kernels::run(
            encoder,
            &self.rms_norm,
            &group,
            uniform.offset as u32,
            (args.rows as u32, 1, 1),
        );
        Ok(())
    }

    /// Per-head RMSNorm + NeoX half-rotation RoPE (or into a KV cache lane).
    pub fn qk_norm_rope(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        args: &QkNorm<'_>,
    ) -> Result<()> {
        if args.rows == 0 || args.heads == 0 {
            return Ok(());
        }
        if args.head_dim > 256 {
            return Err(invalid(format!(
                "qk_norm_rope supports head_dim <= 256, got {}",
                args.head_dim
            )));
        }
        let scatter = args.scatter;
        if let Some(scatter) = scatter
            && scatter.kv_heads != args.heads
        {
            return Err(invalid(format!(
                "qk_norm_rope scatter needs heads ({}) == kv_heads ({}); \
                 projection and norm are separate dispatches",
                args.heads, scatter.kv_heads
            )));
        }
        let params = QkParams {
            rows: args.rows as u32,
            heads: args.heads as u32,
            head_dim: args.head_dim as u32,
            pos_offset: args.pos_offset as u32,
            mode: match scatter {
                None => 0,
                Some(scatter) if scatter.per_row => 2,
                Some(_) => 1,
            },
            do_rope: if args.rope { 1 } else { 0 },
            lane: scatter.map_or(0, |s| s.lane) as u32,
            cache_pos: scatter.map_or(0, |s| s.cache_pos) as u32,
            max_len: scatter.map_or(0, |s| s.max_len) as u32,
            kv_heads: scatter.map_or(1, |s| s.kv_heads) as u32,
            eps: args.eps,
            pos_mode: if args.broadcast_position { 1 } else { 0 },
        };
        let uniform = ctx.uniform(bytemuck::bytes_of(&params))?;
        let count = args.rows * args.heads * args.head_dim;
        let group = bind_group(
            ctx,
            &self.qk_norm_rope,
            "qk_norm_rope",
            &[
                (0, ctx.ring_binding(uniform)),
                (1, slice_binding(args.x, args.x_offset, count)),
                (2, args.weight.as_entire_binding()),
                (3, args.cos.as_entire_binding()),
                (4, args.sin.as_entire_binding()),
                (
                    5,
                    if args.scatter.is_some() {
                        self.scratch.as_entire_binding()
                    } else {
                        slice_binding(args.out, args.out_offset, count)
                    },
                ),
                (6, args.cache.as_entire_binding()),
            ],
        );
        Kernels::run(
            encoder,
            &self.qk_norm_rope,
            &group,
            uniform.offset as u32,
            ((args.rows * args.heads) as u32, 1, 1),
        );
        Ok(())
    }

    /// Per-head RMSNorm without RoPE (decoder cross-attention `Q`/`K`).
    pub fn qk_norm_only(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        args: &QkNorm<'_>,
    ) -> Result<()> {
        let mut args = QkNorm {
            rope: false,
            ..*args
        };
        // `QkNorm` is not `Copy` for the buffers, so rebuild the borrow instead.
        args.rope = false;
        self.qk_norm_rope(ctx, encoder, &args)
    }
}

// ---------------------------------------------------------------------------
// Subsampler
// ---------------------------------------------------------------------------

/// One subsampler `Conv2d` over time-major `[time, channel, freq]` data.
#[derive(Clone, Copy)]
pub struct SubsamplerConv<'a> {
    pub time: usize,
    pub freq: usize,
    pub in_ch: usize,
    pub out_ch: usize,
    pub kernel: usize,
    pub stride: usize,
    pub padding: usize,
    pub groups: usize,
    /// Valid *input* frames (`channel_mask` length); output frames at or past
    /// the strided length of this value are zeroed.
    pub valid: usize,
    pub silu: bool,
    /// `[time, in_ch, freq]`.
    pub x: &'a wgpu::Buffer,
    /// `[out_ch, in_ch / groups, k, k]`.
    pub weight: &'a wgpu::Buffer,
    pub bias: Option<&'a wgpu::Buffer>,
    /// `[tout, out_ch, fout]`.
    pub out: &'a wgpu::Buffer,
}

impl SubsamplerConv<'_> {
    /// `floor((n + 2p - k) / s) + 1`.
    pub fn out_len(input: usize, kernel: usize, stride: usize, padding: usize) -> usize {
        (input + 2 * padding).saturating_sub(kernel) / stride + 1
    }

    fn tout(&self) -> usize {
        Self::out_len(self.time, self.kernel, self.stride, self.padding)
    }

    fn fout(&self) -> usize {
        Self::out_len(self.freq, self.kernel, self.stride, self.padding)
    }
}

impl Kernels {
    /// The generic 2-D subsampler convolution with optional SiLU and mask.
    pub fn conv2d(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        args: &SubsamplerConv<'_>,
    ) -> Result<()> {
        if args.time == 0 || args.freq == 0 || args.in_ch == 0 || args.out_ch == 0 {
            return Ok(());
        }
        if args.groups == 0
            || !args.in_ch.is_multiple_of(args.groups)
            || !args.out_ch.is_multiple_of(args.groups)
        {
            return Err(invalid(format!(
                "conv2d: {} -> {} channels does not split into {} groups",
                args.in_ch, args.out_ch, args.groups
            )));
        }
        let (tout, fout) = (args.tout(), args.fout());
        if tout == 0 || fout == 0 {
            return Ok(());
        }
        let params = Conv2dParams {
            time: args.time as u32,
            freq: args.freq as u32,
            in_ch: args.in_ch as u32,
            out_ch: args.out_ch as u32,
            kh: args.kernel as u32,
            kw: args.kernel as u32,
            sh: args.stride as u32,
            sw: args.stride as u32,
            ph: args.padding as u32,
            pw: args.padding as u32,
            groups: args.groups as u32,
            flags: if args.silu { CONV2D_SILU } else { 0 },
            // `valid` arrives in input frames (the reference's `channel_mask`
            // length); the kernel zeroes *output* frames at or past the strided
            // length, which is the reference's `_get_output_length`.
            valid: SubsamplerConv::out_len(
                args.valid.min(args.time),
                args.kernel,
                args.stride,
                args.padding,
            )
            .min(tout) as u32,
            tout: tout as u32,
            fout: fout as u32,
            in_per_group: (args.in_ch / args.groups) as u32,
        };
        let uniform = ctx.uniform(bytemuck::bytes_of(&params))?;
        let group = bind_group(
            ctx,
            &self.conv2d,
            "conv2d",
            &[
                (0, ctx.ring_binding(uniform)),
                (1, args.x.as_entire_binding()),
                (2, args.weight.as_entire_binding()),
                (3, args.bias.unwrap_or(&self.zeros).as_entire_binding()),
                (4, args.out.as_entire_binding()),
            ],
        );
        let total = tout * args.out_ch * fout;
        let groups = total.div_ceil(64).max(1);
        let x = groups.min(65535) as u32;
        let y = groups.div_ceil(65535) as u32;
        Kernels::run(
            encoder,
            &self.conv2d,
            &group,
            uniform.offset as u32,
            (x, y, 1),
        );
        Ok(())
    }

    /// The strided input convolution `1 -> C` with `SiLU`.
    pub fn subsampler_conv2d(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        args: &SubsamplerConv<'_>,
    ) -> Result<()> {
        self.conv2d(ctx, encoder, args)
    }

    /// The depthwise `C -> C` convolution (`groups == channels`).
    pub fn subsampler_dw_conv2d(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        args: &SubsamplerConv<'_>,
    ) -> Result<()> {
        self.conv2d(ctx, encoder, args)
    }

    /// The `1x1` pointwise convolution.
    pub fn subsampler_pw_conv2d(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        args: &SubsamplerConv<'_>,
    ) -> Result<()> {
        self.conv2d(ctx, encoder, args)
    }

    /// `[T', C, F'] -> [T', C * F']`, the reference's `transpose/reshape`.
    ///
    /// The activations are already time-major, so the flatten is a plain copy
    /// into a fresh buffer of the same length.
    pub fn subsampler_flatten(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        count: usize,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
    ) -> Result<()> {
        self.copy(ctx, encoder, count, src, dst)
    }

    /// Elementwise copy of `count` `f32` values.
    pub fn copy(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        count: usize,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
    ) -> Result<()> {
        self.copy_at(ctx, encoder, count, src, 0, dst, 0)
    }

    /// Elementwise copy of `count` `f32` values starting at element `src_offset`
    /// and landing at element `dst_offset`.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_at(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        count: usize,
        src: &wgpu::Buffer,
        src_offset: usize,
        dst: &wgpu::Buffer,
        dst_offset: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let params = CopyParams {
            count: count as u32,
            _p0: 0,
        };
        let uniform = ctx.uniform(bytemuck::bytes_of(&params))?;
        let group = bind_group(
            ctx,
            &self.copy,
            "copy",
            &[
                (0, ctx.ring_binding(uniform)),
                (1, slice_binding(src, src_offset, count)),
                (2, slice_binding(dst, dst_offset, count)),
            ],
        );
        Kernels::run(
            encoder,
            &self.copy,
            &group,
            uniform.offset as u32,
            range_256(count),
        );
        Ok(())
    }

    /// Copies `rows` records of `width` `f32` values, advancing the source by
    /// `src_stride` and the destination by `dst_stride` per record.
    #[allow(clippy::too_many_arguments)]
    pub fn row_copy(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        rows: usize,
        width: usize,
        src_stride: usize,
        dst_stride: usize,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        src_offset: usize,
        dst_offset: usize,
    ) -> Result<()> {
        if rows == 0 || width == 0 {
            return Ok(());
        }
        if src_stride < width || dst_stride < width {
            return Err(invalid(format!(
                "row_copy needs strides of at least {width} elements, got {src_stride} and {dst_stride}"
            )));
        }
        let params = RowCopyParams {
            rows: rows as u32,
            width: width as u32,
            src_stride: src_stride as u32,
            dst_stride: dst_stride as u32,
            src_offset: src_offset as u32,
            dst_offset: dst_offset as u32,
            _p0: 0,
            _p1: 0,
        };
        let uniform = ctx.uniform(bytemuck::bytes_of(&params))?;
        let group = bind_group(
            ctx,
            &self.row_copy,
            "row_copy",
            &[
                (0, ctx.ring_binding(uniform)),
                (1, src.as_entire_binding()),
                (2, dst.as_entire_binding()),
            ],
        );
        Kernels::run(
            encoder,
            &self.row_copy,
            &group,
            uniform.offset as u32,
            range_256(rows * width),
        );
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Conformer convolution module
// ---------------------------------------------------------------------------

/// `glu_mask`: `[frames, 2*hidden] -> [frames, hidden]`, masked frames zeroed.
#[derive(Clone, Copy)]
pub struct GluMask<'a> {
    pub frames: usize,
    pub hidden: usize,
    pub valid: usize,
    /// First frame of this chunk inside a packed multi-chunk batch.
    pub frame_offset: usize,
    pub x: &'a wgpu::Buffer,
    pub out: &'a wgpu::Buffer,
}

/// The folded depthwise `Conv1d` + `SiLU`.
#[derive(Clone, Copy)]
pub struct DepthwiseConv1d<'a> {
    pub frames: usize,
    pub channels: usize,
    pub kernel: usize,
    pub padding: usize,
    /// First frame of this chunk inside a packed multi-chunk batch.
    pub frame_offset: usize,
    /// `[frames, channels]`.
    pub x: &'a wgpu::Buffer,
    /// `[kernel, channels]` (folded).
    pub weight: &'a wgpu::Buffer,
    /// `[channels]` (folded).
    pub bias: &'a wgpu::Buffer,
    /// `[frames, channels]`.
    pub out: &'a wgpu::Buffer,
}

impl Kernels {
    /// `first * sigmoid(second)` with the padding mask folded in.
    pub fn glu_mask(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        args: &GluMask<'_>,
    ) -> Result<()> {
        if args.frames == 0 || args.hidden == 0 {
            return Ok(());
        }
        let params = GluParams {
            frames: args.frames as u32,
            hidden: args.hidden as u32,
            valid: args.valid.min(args.frames) as u32,
            frame_off: args.frame_offset as u32,
        };
        let uniform = ctx.uniform(bytemuck::bytes_of(&params))?;
        let group = bind_group(
            ctx,
            &self.glu_mask,
            "glu_mask",
            &[
                (0, ctx.ring_binding(uniform)),
                (1, args.x.as_entire_binding()),
                (2, args.out.as_entire_binding()),
            ],
        );
        let total = args.frames * args.hidden;
        Kernels::run(
            encoder,
            &self.glu_mask,
            &group,
            uniform.offset as u32,
            range_256(total),
        );
        Ok(())
    }

    /// The folded depthwise convolution followed by `SiLU`.
    pub fn depthwise_conv1d_silu(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        args: &DepthwiseConv1d<'_>,
    ) -> Result<()> {
        if args.frames == 0 || args.channels == 0 {
            return Ok(());
        }
        let params = DwConv1dParams {
            frames: args.frames as u32,
            channels: args.channels as u32,
            kernel: args.kernel as u32,
            padding: args.padding as u32,
            frame_off: args.frame_offset as u32,
            ..Default::default()
        };
        let uniform = ctx.uniform(bytemuck::bytes_of(&params))?;
        let group = bind_group(
            ctx,
            &self.dw_conv1d_silu,
            "dw_conv1d_silu",
            &[
                (0, ctx.ring_binding(uniform)),
                (1, args.x.as_entire_binding()),
                (2, args.weight.as_entire_binding()),
                (3, args.bias.as_entire_binding()),
                (4, args.out.as_entire_binding()),
            ],
        );
        let total = args.frames * args.channels;
        Kernels::run(
            encoder,
            &self.dw_conv1d_silu,
            &group,
            uniform.offset as u32,
            range_256(total),
        );
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Elementwise and utility kernels
// ---------------------------------------------------------------------------

/// `out = silu(gate) * up`, split or concatenated.
#[derive(Clone, Copy)]
pub struct Swiglu<'a> {
    pub rows: usize,
    pub width: usize,
    /// Read `[rows, 2 * width]` out of `gate` instead of two buffers.
    pub concatenated: bool,
    pub gate: &'a wgpu::Buffer,
    pub up: &'a wgpu::Buffer,
    pub out: &'a wgpu::Buffer,
}

/// `dst = dst + scale * src`.
#[derive(Clone, Copy)]
pub struct ResidualAdd<'a> {
    pub count: usize,
    pub scale: f32,
    pub src: &'a wgpu::Buffer,
    pub dst: &'a wgpu::Buffer,
}

/// Gather `[rows]` token ids from a packed-BF16 or `f32` embedding table.
#[derive(Clone, Copy)]
pub struct EmbedLookup<'a> {
    pub rows: usize,
    pub dim: usize,
    pub vocab: usize,
    pub packed: bool,
    /// `[rows]` `u32` token ids.
    pub ids: &'a wgpu::Buffer,
    /// `[vocab, dim/2]` `u32` words when `packed`, `[vocab, dim]` `f32` otherwise.
    pub table: &'a wgpu::Buffer,
    /// `[rows, dim]`.
    pub out: &'a wgpu::Buffer,
}

impl Kernels {
    /// `out = silu(gate) * up`.
    pub fn swiglu(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        args: &Swiglu<'_>,
    ) -> Result<()> {
        if args.rows == 0 || args.width == 0 {
            return Ok(());
        }
        let params = SwigluParams {
            rows: args.rows as u32,
            width: args.width as u32,
            mode: if args.concatenated {
                SWIGLU_CONCATENATED
            } else {
                0
            },
            _p0: 0,
        };
        let uniform = ctx.uniform(bytemuck::bytes_of(&params))?;
        let group = bind_group(
            ctx,
            &self.swiglu,
            "swiglu",
            &[
                (0, ctx.ring_binding(uniform)),
                (1, args.gate.as_entire_binding()),
                (2, args.up.as_entire_binding()),
                (3, args.out.as_entire_binding()),
            ],
        );
        let total = args.rows * args.width;
        Kernels::run(
            encoder,
            &self.swiglu,
            &group,
            uniform.offset as u32,
            range_256(total),
        );
        Ok(())
    }

    /// `dst = dst + scale * src`.
    pub fn residual_add(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        args: &ResidualAdd<'_>,
    ) -> Result<()> {
        if args.count == 0 {
            return Ok(());
        }
        let params = AddParams {
            count: args.count as u32,
            scale: args.scale,
            ..Default::default()
        };
        let uniform = ctx.uniform(bytemuck::bytes_of(&params))?;
        let group = bind_group(
            ctx,
            &self.residual_add,
            "residual_add",
            &[
                (0, ctx.ring_binding(uniform)),
                (1, args.src.as_entire_binding()),
                (2, args.dst.as_entire_binding()),
            ],
        );
        Kernels::run(
            encoder,
            &self.residual_add,
            &group,
            uniform.offset as u32,
            range_256(args.count),
        );
        Ok(())
    }

    /// Gathers embeddings for `rows` token ids into `f32` activations.
    pub fn embed_lookup(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        args: &EmbedLookup<'_>,
    ) -> Result<()> {
        if args.rows == 0 || args.dim == 0 || args.vocab == 0 {
            return Ok(());
        }
        let params = EmbedParams {
            rows: args.rows as u32,
            dim: args.dim as u32,
            vocab: args.vocab as u32,
            packed: if args.packed { 1 } else { 0 },
        };
        let uniform = ctx.uniform(bytemuck::bytes_of(&params))?;
        let words = if args.packed {
            args.table.as_entire_binding()
        } else {
            self.scratch.as_entire_binding()
        };
        let floats = if args.packed {
            self.scratch.as_entire_binding()
        } else {
            args.table.as_entire_binding()
        };
        let group = bind_group(
            ctx,
            &self.embed_lookup,
            "embed_lookup",
            &[
                (0, ctx.ring_binding(uniform)),
                (1, args.ids.as_entire_binding()),
                (2, words),
                (3, floats),
                (4, args.out.as_entire_binding()),
            ],
        );
        let total = args.rows * args.dim;
        Kernels::run(
            encoder,
            &self.embed_lookup,
            &group,
            uniform.offset as u32,
            range_256(total),
        );
        Ok(())
    }

    /// Greedy argmax over `[rows, cols]` into `[rows]` `u32`.
    pub fn argmax_rows(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        rows: usize,
        cols: usize,
        logits: &wgpu::Buffer,
        out: &wgpu::Buffer,
    ) -> Result<()> {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let params = ArgmaxParams {
            rows: rows as u32,
            cols: cols as u32,
            _p0: 0,
            _p1: 0,
        };
        let uniform = ctx.uniform(bytemuck::bytes_of(&params))?;
        let group = bind_group(
            ctx,
            &self.argmax_rows,
            "argmax_rows",
            &[
                (0, ctx.ring_binding(uniform)),
                (1, logits.as_entire_binding()),
                (2, out.as_entire_binding()),
            ],
        );
        Kernels::run(
            encoder,
            &self.argmax_rows,
            &group,
            uniform.offset as u32,
            (rows as u32, 1, 1),
        );
        Ok(())
    }

    /// One pipelined greedy decode step's tail: argmax over each lane's logits,
    /// then the per-lane token ring, `finished` flags and `next_tokens` the
    /// following step's embedding lookup reads.
    #[allow(clippy::too_many_arguments)]
    pub fn argmax_step(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        lanes: usize,
        cols: usize,
        slot: usize,
        eos_token_id: u32,
        pad_token_id: u32,
        logits: &wgpu::Buffer,
        finished: &wgpu::Buffer,
        next_tokens: &wgpu::Buffer,
        ring: &wgpu::Buffer,
    ) -> Result<()> {
        if lanes == 0 || cols == 0 {
            return Ok(());
        }
        let params = ArgmaxStepParams {
            lanes: lanes as u32,
            cols: cols as u32,
            slot: slot as u32,
            eos: eos_token_id,
            pad: pad_token_id,
            ..Default::default()
        };
        let uniform = ctx.uniform(bytemuck::bytes_of(&params))?;
        let group = bind_group(
            ctx,
            &self.argmax_step,
            "argmax_step",
            &[
                (0, ctx.ring_binding(uniform)),
                (1, logits.as_entire_binding()),
                (2, finished.as_entire_binding()),
                (3, next_tokens.as_entire_binding()),
                (4, ring.as_entire_binding()),
            ],
        );
        Kernels::run(
            encoder,
            &self.argmax_step,
            &group,
            uniform.offset as u32,
            (lanes as u32, 1, 1),
        );
        Ok(())
    }

    /// Reorders KV cache lanes: `dst[lane] = src[map[lane]]`.
    pub fn kv_reorder(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        args: &KvReorder<'_>,
    ) -> Result<()> {
        let lane_stride = args.max_len * args.kv_heads * args.head_dim;
        if lane_stride == 0 {
            return Ok(());
        }
        // The lane count is the length of the map; the buffer length pins it.
        let lanes = args.map.size() as usize / 4;
        if lanes == 0 {
            return Ok(());
        }
        let params = ReorderParams {
            lanes: lanes as u32,
            max_len: args.max_len as u32,
            kv_heads: args.kv_heads as u32,
            head_dim: args.head_dim as u32,
        };
        let uniform = ctx.uniform(bytemuck::bytes_of(&params))?;
        let group = bind_group(
            ctx,
            &self.kv_reorder,
            "kv_reorder",
            &[
                (0, ctx.ring_binding(uniform)),
                (1, args.src.as_entire_binding()),
                (2, args.map.as_entire_binding()),
                (3, args.dst.as_entire_binding()),
            ],
        );
        let total = lanes * lane_stride;
        Kernels::run(
            encoder,
            &self.kv_reorder,
            &group,
            uniform.offset as u32,
            range_256(total),
        );
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Alignment head
// ---------------------------------------------------------------------------

/// The word boundary head's projector: `enc_proj` + subframe embeddings, then
/// the `mel_projection` conv added on top.
#[derive(Clone, Copy)]
pub struct AlignmentProjector<'a> {
    pub t_enc: usize,
    pub t_mel: usize,
    pub subframes: usize,
    /// Width of the boundary head (`alignment_head_config.hidden_size`).
    pub width: usize,
    /// Width of the encoder's hidden state.
    pub enc_hidden: usize,
    /// Log-Mel bins, i.e. the `mel_projection` convolution's input width.
    pub mel_bins: usize,
    /// `[t_enc, enc_hidden]`.
    pub hidden: &'a wgpu::Buffer,
    /// Element offset of this chunk's first row inside `hidden` (a packed
    /// multi-chunk encoder batch).
    pub hidden_offset: usize,
    /// `[width, enc_hidden]` `f32`.
    pub enc_proj: &'a wgpu::Buffer,
    pub enc_bias: Option<&'a wgpu::Buffer>,
    /// `[subframes, width]`.
    pub subframe: &'a wgpu::Buffer,
    /// `[width, kernel * mel_bins]`: the checkpoint's `[width, mel_bins, kernel]`
    /// convolution repacked for `im2col_dilated` + [`Kernels::gemm_f32`].
    pub mel_proj: &'a wgpu::Buffer,
    pub mel_bias: Option<&'a wgpu::Buffer>,
    /// The `mel_projection` convolution's kernel width.
    pub kernel: usize,
    /// `[t_mel, kernel * mel_bins]` scratch for the im2col matrix.
    pub im2col: &'a wgpu::Buffer,
    /// `[t_mel, enc_hidden]` log-Mel features, invalid frames already zeroed.
    pub features: &'a wgpu::Buffer,
    /// Element offset of this chunk's first row inside `features`.
    pub features_offset: usize,
    /// `[t_enc, width]` scratch for `enc_proj(hidden)`.
    pub projected: &'a wgpu::Buffer,
    /// `[t_mel, width]` destination.
    pub out: &'a wgpu::Buffer,
}

/// Masked group norm over `[frames, channels]`, in place.
#[derive(Clone, Copy)]
pub struct MaskedGroupNorm<'a> {
    pub frames: usize,
    pub channels: usize,
    pub groups: usize,
    pub eps: f32,
    /// `[frames]` `u32` 1/0 padding mask.
    pub mask: Option<&'a wgpu::Buffer>,
    /// `[channels]`.
    pub weight: &'a wgpu::Buffer,
    /// `[channels]`.
    pub bias: &'a wgpu::Buffer,
    /// `[frames, channels]` input.
    pub x: &'a wgpu::Buffer,
    /// `[frames, channels]` destination (may not alias `x` in one dispatch).
    pub out: &'a wgpu::Buffer,
}

/// A dilated `Conv1d` from the word boundary head's blocks.
#[derive(Clone, Copy)]
pub struct Conv1d<'a> {
    pub frames: usize,
    pub in_ch: usize,
    pub out_ch: usize,
    pub kernel: usize,
    pub dilation: usize,
    pub padding: usize,
    pub gelu: bool,
    /// Element offset of this chunk's first row inside a packed batch.
    pub x_offset: usize,
    /// `[frames, in_ch]`.
    pub x: &'a wgpu::Buffer,
    /// `[out_ch, in_ch, kernel]` (the checkpoint's layout).
    pub weight: &'a wgpu::Buffer,
    pub bias: Option<&'a wgpu::Buffer>,
    /// `[frames, out_ch]`.
    pub out: &'a wgpu::Buffer,
}

impl Kernels {
    /// `enc_proj(hidden)` stretched over the subsampling factor, offset by the
    /// subframe embedding, plus the `mel_projection` convolution.
    #[allow(clippy::too_many_arguments)]
    pub fn alignment_projector(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        args: &AlignmentProjector<'_>,
    ) -> Result<()> {
        if args.t_enc == 0 || args.t_mel == 0 || args.width == 0 {
            return Ok(());
        }
        let gemm = Gemm {
            m: args.t_enc,
            n: args.width,
            k: args.enc_hidden,
            a: args.hidden,
            w: args.enc_proj,
            bias: args.enc_bias,
            c: args.projected,
            alpha: 1.0,
            beta: 0.0,
            a_offset: args.hidden_offset,
            c_offset: 0,
        };
        self.gemm_f32(ctx, encoder, &gemm)?;

        let params = ProjectorParams {
            t_enc: args.t_enc as u32,
            subframes: args.subframes as u32,
            width: args.width as u32,
            t_mel: args.t_mel as u32,
        };
        let uniform = ctx.uniform(bytemuck::bytes_of(&params))?;
        let group = bind_group(
            ctx,
            &self.projector_expand,
            "projector_expand",
            &[
                (0, ctx.ring_binding(uniform)),
                (1, args.projected.as_entire_binding()),
                (2, args.subframe.as_entire_binding()),
                (3, args.out.as_entire_binding()),
            ],
        );
        let total = args.t_mel * args.width;
        Kernels::run(
            encoder,
            &self.projector_expand,
            &group,
            uniform.offset as u32,
            range_256(total),
        );

        // The `mel_projection` term accumulates on top: `out += conv(features)`
        // as one im2col + GEMM instead of a scalar `k * in_ch` cross-product per
        // output element.
        let conv = Conv1d {
            frames: args.t_mel,
            in_ch: args.mel_bins,
            out_ch: args.width,
            kernel: args.kernel,
            dilation: 1,
            padding: args.kernel / 2,
            gelu: false,
            x_offset: args.features_offset,
            x: args.features,
            weight: args.mel_proj,
            bias: args.mel_bias,
            out: args.out,
        };
        self.im2col_dilated(ctx, encoder, &conv, args.im2col)?;
        self.gemm_f32(
            ctx,
            encoder,
            &Gemm {
                m: args.t_mel,
                n: args.width,
                k: args.kernel * args.mel_bins,
                a: args.im2col,
                w: args.mel_proj,
                bias: args.mel_bias,
                c: args.out,
                alpha: 1.0,
                beta: 1.0,
                a_offset: 0,
                c_offset: 0,
            },
        )
    }

    /// `masked_group_norm` with `num_groups`, `eps` and the optional mask.
    pub fn masked_group_norm(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        args: &MaskedGroupNorm<'_>,
    ) -> Result<()> {
        if args.frames == 0 || args.channels == 0 {
            return Ok(());
        }
        if args.groups == 0 || !args.channels.is_multiple_of(args.groups) {
            return Err(invalid(format!(
                "masked_group_norm: {} channels do not split into {} groups",
                args.channels, args.groups
            )));
        }
        let params = GroupNormParams {
            frames: args.frames as u32,
            channels: args.channels as u32,
            groups: args.groups as u32,
            flags: if args.mask.is_some() {
                GROUP_NORM_MASKED
            } else {
                0
            },
            eps: args.eps,
            ..Default::default()
        };
        let uniform = ctx.uniform(bytemuck::bytes_of(&params))?;
        let group = bind_group(
            ctx,
            &self.masked_group_norm,
            "masked_group_norm",
            &[
                (0, ctx.ring_binding(uniform)),
                (1, args.x.as_entire_binding()),
                (2, args.weight.as_entire_binding()),
                (3, args.bias.as_entire_binding()),
                (4, args.mask.unwrap_or(&self.scratch).as_entire_binding()),
                (5, args.out.as_entire_binding()),
            ],
        );
        Kernels::run(
            encoder,
            &self.masked_group_norm,
            &group,
            uniform.offset as u32,
            (args.groups as u32, 1, 1),
        );
        Ok(())
    }

    /// `conv1d_f32`, writing the result (GELU applied when `args.gelu`).
    pub fn conv1d_f32(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        args: &Conv1d<'_>,
    ) -> Result<()> {
        // A pointwise convolution is `C[t, o] = A[t, :] @ W[o, :]^T`, i.e. the
        // alignment heads' projections (`word_timestamp_head`, the boundary
        // blocks' pointwise layers) are plain GEMMs and belong on the tiled
        // kernel rather than the scalar convolution.
        if args.kernel == 1 && args.padding == 0 && !args.gelu {
            return self.gemm_f32(
                ctx,
                encoder,
                &Gemm {
                    m: args.frames,
                    n: args.out_ch,
                    k: args.in_ch,
                    a: args.x,
                    w: args.weight,
                    bias: args.bias,
                    c: args.out,
                    alpha: 1.0,
                    beta: 0.0,
                    a_offset: 0,
                    c_offset: 0,
                },
            );
        }
        self.conv1d_dispatch(ctx, encoder, args)
    }

    /// The word boundary head's `Conv1d -> GELU`.
    pub fn dilated_conv1d_gelu(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        args: &Conv1d<'_>,
    ) -> Result<()> {
        let args = Conv1d {
            gelu: true,
            ..*args
        };
        self.conv1d_dispatch(ctx, encoder, &args)
    }

    fn conv1d_dispatch(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        args: &Conv1d<'_>,
    ) -> Result<()> {
        if args.frames == 0 || args.in_ch == 0 || args.out_ch == 0 {
            return Ok(());
        }
        let params = Conv1dParams {
            frames: args.frames as u32,
            in_ch: args.in_ch as u32,
            out_ch: args.out_ch as u32,
            kernel: args.kernel as u32,
            dilation: args.dilation as u32,
            padding: args.padding as u32,
            flags: if args.gelu { CONV1D_GELU } else { 0 },
            _p0: 0,
        };
        let uniform = ctx.uniform(bytemuck::bytes_of(&params))?;
        let group = bind_group(
            ctx,
            &self.conv1d_f32,
            "conv1d_f32",
            &[
                (0, ctx.ring_binding(uniform)),
                (1, args.x.as_entire_binding()),
                (2, args.weight.as_entire_binding()),
                (3, args.bias.unwrap_or(&self.zeros).as_entire_binding()),
                (4, args.out.as_entire_binding()),
            ],
        );
        let total = args.frames * args.out_ch;
        Kernels::run(
            encoder,
            &self.conv1d_f32,
            &group,
            uniform.offset as u32,
            range_256(total),
        );
        Ok(())
    }

    /// `[frames, in_ch] -> [frames, kernel * in_ch]`, the matrix form of a
    /// dilated `Conv1d` (see `im2col_dilated.wgsl`). Pair it with a
    /// host-repacked `[out_ch, kernel * in_ch]` weight and one
    /// [`Self::gemm_f32`] to run the convolution at GEMM throughput.
    pub fn im2col_dilated(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        args: &Conv1d<'_>,
        out: &wgpu::Buffer,
    ) -> Result<()> {
        if args.frames == 0 || args.in_ch == 0 || args.kernel == 0 {
            return Ok(());
        }
        let params = Im2colParams {
            frames: args.frames as u32,
            in_ch: args.in_ch as u32,
            kernel: args.kernel as u32,
            dilation: args.dilation as u32,
            padding: args.padding as u32,
            x_offset: args.x_offset as u32,
            ..Default::default()
        };
        let uniform = ctx.uniform(bytemuck::bytes_of(&params))?;
        let group = bind_group(
            ctx,
            &self.im2col_dilated,
            "im2col_dilated",
            &[
                (0, ctx.ring_binding(uniform)),
                (1, args.x.as_entire_binding()),
                (2, out.as_entire_binding()),
            ],
        );
        let total = args.frames * args.kernel * args.in_ch;
        let groups = total.div_ceil(256).max(1);
        Kernels::run(
            encoder,
            &self.im2col_dilated,
            &group,
            uniform.offset as u32,
            (groups.min(65535) as u32, groups.div_ceil(65535) as u32, 1),
        );
        Ok(())
    }

    /// Zeroes `[frames, width]` rows at or past `valid`.
    pub fn mask_zero_rows(
        &self,
        ctx: &mut GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        frames: usize,
        valid: usize,
        width: usize,
        x: &wgpu::Buffer,
    ) -> Result<()> {
        if frames == 0 || width == 0 || valid >= frames {
            return Ok(());
        }
        let params = MaskParams {
            frames: frames as u32,
            valid: valid as u32,
            width: width as u32,
            _p0: 0,
        };
        let uniform = ctx.uniform(bytemuck::bytes_of(&params))?;
        let group = bind_group(
            ctx,
            &self.mask_zero_rows,
            "mask_zero_rows",
            &[(0, ctx.ring_binding(uniform)), (1, x.as_entire_binding())],
        );
        let total = frames * width;
        Kernels::run(
            encoder,
            &self.mask_zero_rows,
            &group,
            uniform.offset as u32,
            range_256(total),
        );
        Ok(())
    }
}

/// The parity suite compares every kernel against the CPU reference, which only
/// exists with the `internals` feature.
#[cfg(all(test, feature = "internals"))]
#[path = "gpu_kernels_tests.rs"]
mod tests;
