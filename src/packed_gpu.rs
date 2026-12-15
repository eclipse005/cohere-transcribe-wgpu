//! Direct grouped W4/W8 projections. A packed model has its own kernels;
//! ordinary BF16 projections and all alignment shaders remain unchanged.
//! The two dispatches share a uniform, so this path consumes no extra ring slots.
use super::{
    Dispatch, EmbedLookup, EmbedParams, Gemm, Gemv, GpuContext, Kernel, Kernels, Result,
    bind_group, compile_entry, invalid, range_256, uniform_and_storage,
};
use std::sync::Mutex;

const A8: &str = include_str!("shaders/quant_a8.wgsl");
const DOT: &str = include_str!("shaders/quant_dot.wgsl");
const EMBED: &str = include_str!("shaders/quant_embed.wgsl");
const W4_FLAG: u32 = 8;
// Must match the table in the skinny shader: 96 * 8 output pairs.
const MAX_SKINNY_GROUPS: usize = 96;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    m: u32,
    n: u32,
    k: u32,
    flags: u32,
    alpha: f32,
    beta: f32,
    a_off: u32,
    c_off: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct PackedInput<'a> {
    source: &'a wgpu::Buffer,
    rows: usize,
    cols: usize,
    offset: usize,
    w4: bool,
}

pub(super) struct PackedKernels {
    pack: Kernel,
    dot: Kernel,
    skinny: Kernel,
    tiled: Kernel,
    gather: Kernel,
    #[cfg(test)]
    reference_dot: bool,
    // Reused within a command encoder. Dispatch order makes writes visible
    // to the following dot; a resize never touches a previous bind group.
    workspace: Mutex<Option<wgpu::Buffer>>,
}

impl PackedKernels {
    fn new(ctx: &GpuContext) -> Self {
        let kernel = |name: &str, src: &str, slots, entry| {
            compile_entry(ctx, name, src, uniform_and_storage(ctx, name, slots), entry)
        };
        Self {
            pack: kernel("ct-quant-activation", A8, 2, "main"),
            dot: kernel("ct-quant-dot", DOT, 5, "main"),
            skinny: kernel("ct-quant-matvec", DOT, 5, "skinny"),
            tiled: kernel("ct-quant-matmul", DOT, 5, "tiled"),
            gather: kernel("ct-quant-embedding", EMBED, 4, "main"),
            #[cfg(test)]
            reference_dot: false,
            workspace: Mutex::new(None),
        }
    }

    pub(super) fn gemm(
        &self,
        ctx: &mut GpuContext,
        sink: &mut impl Dispatch,
        gemm: &Gemm<'_>,
        scratch: &wgpu::Buffer,
        flags: u32,
    ) -> Result<()> {
        self.gemm_with_previous(ctx, sink, gemm, scratch, flags, &mut None)
    }

    pub(super) fn gemm_shared_input(
        &self,
        ctx: &mut GpuContext,
        sink: &mut impl Dispatch,
        gemms: &[Gemm<'_>],
        scratch: &wgpu::Buffer,
    ) -> Result<()> {
        let mut previous = None;
        for gemm in gemms {
            self.gemm_with_previous(ctx, sink, gemm, scratch, 0, &mut previous)?;
        }
        Ok(())
    }

    fn gemm_with_previous<'a>(
        &self,
        ctx: &mut GpuContext,
        sink: &mut impl Dispatch,
        gemm: &Gemm<'a>,
        scratch: &wgpu::Buffer,
        flags: u32,
        previous: &mut Option<PackedInput<'a>>,
    ) -> Result<()> {
        let (m, n, k) = (gemm.m, gemm.n, gemm.k);
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let scale = gemm
            .scale
            .ok_or_else(|| invalid("packed GEMM needs group scales"))?;
        let groups = k.div_ceil(64);
        let tiles = n.div_ceil(16);
        let bad = || invalid("packed matrix dimensions exceed the device or shader limits");
        let blocks = tiles
            .checked_mul(groups)
            .and_then(|v| v.checked_mul(16))
            .ok_or_else(bad)?;
        let w8_size = blocks.checked_mul(64).ok_or_else(bad)? as u64;
        let w4 = gemm.w.size() == w8_size / 2;
        if (!w4 && gemm.w.size() != w8_size) || scale.size() != blocks as u64 * 4 {
            return Err(invalid("mismatched packed weight/scale buffers"));
        }
        let workspace_bytes = m
            .checked_mul(groups)
            .and_then(|v| v.checked_mul(17 * 4))
            .ok_or_else(bad)?;
        let within = |b: &wgpu::Buffer, offset, cols| {
            m.checked_mul(cols)
                .and_then(|v| v.checked_add(offset))
                .is_some_and(|len| len <= u32::MAX as usize && len as u64 * 4 <= b.size())
        };
        let limit = ctx.limits().max_compute_workgroups_per_dimension as usize;
        if !within(gemm.a, gemm.a_offset, k)
            || !within(gemm.c, gemm.c_offset, n)
            || gemm.bias.is_some_and(|b| b.size() < n as u64 * 4)
            || m > limit
            || tiles > limit
            || groups.div_ceil(4) > limit
            || workspace_bytes as u64 > ctx.limits().max_storage_buffer_binding_size
            || workspace_bytes as u64 > ctx.limits().max_buffer_size
        {
            return Err(bad());
        }
        let params = Params {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            flags: gemm.params().flags | flags | if w4 { W4_FLAG } else { 0 },
            alpha: gemm.alpha,
            beta: gemm.beta,
            a_off: gemm.a_offset as u32,
            c_off: gemm.c_offset as u32,
        };
        let uniform = ctx.uniform(bytemuck::bytes_of(&params))?;
        let mut active = self
            .workspace
            .lock()
            .map_err(|_| invalid("packed workspace poisoned"))?;
        if active
            .as_ref()
            .is_none_or(|b| b.size() < workspace_bytes as u64)
        {
            *active = None;
            *previous = None;
            *active = Some(ctx.storage_buffer("ct-packed-activations", workspace_bytes));
        }
        let packed = active.as_ref().expect("workspace allocated");
        let input = PackedInput {
            source: gemm.a,
            rows: m,
            cols: k,
            offset: gemm.a_offset,
            w4,
        };
        if *previous != Some(input) {
            let prepare = bind_group(
                ctx,
                &self.pack,
                "ct-quant-activation",
                &[
                    (0, ctx.ring_binding(uniform)),
                    (1, gemm.a.as_entire_binding()),
                    (2, packed.as_entire_binding()),
                ],
            );
            sink.record(
                "ct-quant-activation",
                &self.pack,
                &prepare,
                uniform.offset as u32,
                (groups.div_ceil(4) as u32, m as u32, 1),
            );
        }
        #[cfg(not(test))]
        let optimized = true;
        #[cfg(test)]
        let optimized = !self.reference_dot;
        let (kernel, label, grid) = if optimized && m >= 16 && n >= 32 {
            (
                &self.tiled,
                "ct-quant-matmul",
                (n.div_ceil(32) as u32, m.div_ceil(32) as u32, 1),
            )
        } else if optimized
            && m <= 8
            && (128..=8192).contains(&n)
            && (8..=MAX_SKINNY_GROUPS).contains(&groups)
        {
            (&self.skinny, "ct-quant-matvec", (tiles as u32, m as u32, 1))
        } else {
            let grid = if m == 1 {
                (tiles.div_ceil(8) as u32, 1, 1)
            } else {
                (tiles as u32, m.div_ceil(32) as u32, 1)
            };
            (&self.dot, "ct-quant-dot", grid)
        };
        let product = bind_group(
            ctx,
            kernel,
            label,
            &[
                (0, ctx.ring_binding(uniform)),
                (1, packed.as_entire_binding()),
                (2, gemm.w.as_entire_binding()),
                (3, scale.as_entire_binding()),
                (4, gemm.bias.unwrap_or(scratch).as_entire_binding()),
                (5, gemm.c.as_entire_binding()),
            ],
        );
        sink.record(label, kernel, &product, uniform.offset as u32, grid);
        // Reuse is scoped to this explicit sequence of dispatches. If this
        // product overwrites the source buffer its packed copy becomes stale.
        *previous = (gemm.a != gemm.c).then_some(input);
        Ok(())
    }

    pub(super) fn gemv(
        &self,
        ctx: &mut GpuContext,
        sink: &mut impl Dispatch,
        v: &Gemv<'_>,
        scratch: &wgpu::Buffer,
    ) -> Result<()> {
        self.gemm(
            ctx,
            sink,
            &Gemm {
                m: v.slots,
                n: v.n,
                k: v.k,
                a: v.x,
                w: v.w,
                scale: v.scale,
                bias: v.bias,
                c: v.y,
                alpha: v.alpha,
                beta: v.beta,
                a_offset: 0,
                c_offset: 0,
            },
            scratch,
            0,
        )
    }

    fn gather(
        &self,
        ctx: &mut GpuContext,
        sink: &mut impl Dispatch,
        args: &EmbedLookup<'_>,
        scales: &wgpu::Buffer,
    ) -> Result<()> {
        if args.rows == 0 || args.dim == 0 || args.vocab == 0 {
            return Ok(());
        }
        let groups = args.dim.div_ceil(64);
        let bad = || invalid("packed embedding exceeds the device or shader limits");
        let blocks = args
            .vocab
            .div_ceil(16)
            .checked_mul(16)
            .and_then(|n| n.checked_mul(groups))
            .filter(|&b| b <= u32::MAX as usize / 16)
            .ok_or_else(bad)? as u64;
        let total = args
            .rows
            .checked_mul(args.dim)
            .filter(|&n| n <= u32::MAX as usize)
            .ok_or_else(bad)?;
        let grid = range_256(total);
        if grid.0 > ctx.limits().max_compute_workgroups_per_dimension
            || grid.1 > ctx.limits().max_compute_workgroups_per_dimension
            || args.ids.size() < args.rows as u64 * 4
            || args.out.size() < total as u64 * 4
        {
            return Err(bad());
        }
        if args.table.size() != blocks * 64 || scales.size() != blocks * 4 {
            return Err(invalid("invalid W8 tied embedding"));
        }
        let params = EmbedParams {
            rows: args.rows as u32,
            dim: args.dim as u32,
            vocab: args.vocab as u32,
            packed: 1,
        };
        let uniform = ctx.uniform(bytemuck::bytes_of(&params))?;
        let group = bind_group(
            ctx,
            &self.gather,
            "ct-quant-embedding",
            &[
                (0, ctx.ring_binding(uniform)),
                (1, args.ids.as_entire_binding()),
                (2, args.table.as_entire_binding()),
                (3, scales.as_entire_binding()),
                (4, args.out.as_entire_binding()),
            ],
        );
        sink.record(
            "ct-quant-embedding",
            &self.gather,
            &group,
            uniform.offset as u32,
            grid,
        );
        Ok(())
    }
}

impl Kernels {
    pub(crate) fn enable_packed(&mut self, ctx: &GpuContext) {
        self.packed = Some(PackedKernels::new(ctx));
    }

    pub(crate) fn packed_embedding(
        &self,
        ctx: &mut GpuContext,
        sink: &mut impl Dispatch,
        args: &EmbedLookup<'_>,
        scale: Option<&wgpu::Buffer>,
    ) -> Result<()> {
        match (&self.packed, scale) {
            (Some(ops), Some(s)) => ops.gather(ctx, sink, args, s),
            (Some(_), None) => Err(invalid("missing W8 embedding scales")),
            (None, _) => self.embed_lookup(ctx, sink, args),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::DeviceSelector;
    use crate::quant_cpu::{Kind, PackedMatrix};

    #[test]
    fn validate_all_grouped_shaders_without_hardware() {
        for source in [A8, DOT, EMBED] {
            let module = wgpu::naga::front::wgsl::parse_str(source)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
            wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::empty(),
            )
            .validate(&module)
            .unwrap();
        }
    }

    #[test]
    fn compare_device_and_cpu_on_ragged_tiles_decode_residual_and_embedding() {
        let mut ctx = match GpuContext::new_on(&DeviceSelector::from_env().unwrap()) {
            Ok(ctx) => ctx,
            Err(error) => {
                assert!(
                    std::env::var_os("CT_REQUIRE_PACKED_GPU_TESTS").is_none(),
                    "GPU required: {error}"
                );
                eprintln!("No adapter; packed GPU execution skipped ({error})");
                return;
            }
        };
        eprintln!("packed test adapter: {}", ctx.adapter_description());
        let mut kernels = PackedKernels::new(&ctx);
        let dummy = ctx.storage_buffer("no-bias", 16);
        let mut count = 0;
        for kind in [Kind::W4, Kind::W8] {
            for (m, n, k) in [
                (1, 83, 79),
                (1, 137, 8),
                (2, 17, 64),
                (4, 16, 127),
                (9, 33, 349),
                (17, 19, 67),
                (33, 17, 66),
                (63, 7, 31),
                (37, 51, 651),
                (16, 34, 79),
                (1, 133, 513),
                (3, 177, 515),
            ] {
                let w: Vec<_> = (0..n * k)
                    .map(|i| ((i * 79 % 331) as f32 - 164.0) * 0.001)
                    .collect();
                let x: Vec<_> = (0..m * k)
                    .map(|i| ((i * 89 % 179) as f32 - 88.) * 0.009)
                    .collect();
                let b: Vec<_> = (0..n).map(|i| -(i as f32) * 0.002).collect();
                let matrix = PackedMatrix::pack(&w, n, k, kind).unwrap();
                let (encoded, scale, _) = matrix.clone().into_stored();
                let wbuf = ctx.upload_bytes("codes", &encoded);
                let sbuf = ctx.upload_f32("scales", &scale);
                let bias = ctx.upload_f32("bias", &b);
                let mut target = vec![0.41; m * n];
                matrix.linear_with(&x, m, &mut target, Some(&b), 0.5, 0.75);
                let mut padded = vec![42.0f32; 3];
                padded.extend_from_slice(&x);
                let input = ctx.upload_f32("activation", &padded);
                let output = ctx.upload_f32("out", &vec![0.41; m * n + 6]);
                let args = Gemm {
                    m,
                    n,
                    k,
                    a: &input,
                    w: &wbuf,
                    scale: Some(&sbuf),
                    bias: Some(&bias),
                    c: &output,
                    alpha: 0.75,
                    beta: 0.5,
                    a_offset: 3,
                    c_offset: 5,
                };
                let mut encoder = ctx.encoder("quant-test");
                kernels
                    .gemm(&mut ctx, &mut encoder, &args, &dummy, 0)
                    .unwrap();
                ctx.submit(encoder).unwrap();
                let actual = ctx.read_f32(&output, m * n + 6).unwrap();

                let ref_buf = ctx.upload_f32("reference-out", &vec![0.41; m * n + 6]);
                let mut encoder = ctx.encoder("quant-reference");
                kernels.reference_dot = true;
                kernels
                    .gemm(
                        &mut ctx,
                        &mut encoder,
                        &Gemm {
                            c: &ref_buf,
                            ..args
                        },
                        &dummy,
                        0,
                    )
                    .unwrap();
                kernels.reference_dot = false;
                ctx.submit(encoder).unwrap();
                let baseline = ctx.read_f32(&ref_buf, m * n + 6).unwrap();
                assert_eq!(
                    actual, baseline,
                    "GPU-only kernel comparison, {kind:?} {m}x{n}x{k}"
                );

                if m == 3 || m == 37 {
                    struct CountPacks {
                        inner: wgpu::CommandEncoder,
                        packs: usize,
                    }
                    impl Dispatch for CountPacks {
                        fn record(
                            &mut self,
                            label: &'static str,
                            kernel: &Kernel,
                            bind: &wgpu::BindGroup,
                            offset: u32,
                            grid: (u32, u32, u32),
                        ) {
                            self.packs += usize::from(label == "ct-quant-activation");
                            self.inner.record(label, kernel, bind, offset, grid);
                        }
                    }
                    let other = ctx.upload_f32("other-out", &vec![0.41; m * n + 6]);
                    let other2 = ctx.upload_f32("other2-out", &vec![0.41; m * n + 6]);
                    let mut sink = CountPacks {
                        inner: ctx.encoder("reuse"),
                        packs: 0,
                    };
                    kernels
                        .gemm_shared_input(
                            &mut ctx,
                            &mut sink,
                            &[Gemm { c: &other, ..args }, Gemm { c: &other2, ..args }],
                            &dummy,
                        )
                        .unwrap();
                    assert_eq!(sink.packs, 1);
                    ctx.submit(sink.inner).unwrap();
                    assert_eq!(ctx.read_f32(&other, m * n + 6).unwrap(), actual);
                    assert_eq!(ctx.read_f32(&other2, m * n + 6).unwrap(), actual);
                }
                assert_eq!(&actual[..5], &[0.41; 5]);
                assert_eq!(actual.last(), Some(&0.41));
                let max_error = actual[5..]
                    .iter()
                    .zip(target)
                    .map(|(got, exp)| (got - exp).abs())
                    .fold(0f32, f32::max);
                eprintln!("{kind:?} m={m} n={n} k={k}: max abs error {max_error}");
                // A one-LSB tie may differ with WGSL reciprocal rounding.
                assert!(
                    max_error < 0.006,
                    "{kind:?} m={m} n={n} k={k} max error {max_error}"
                );
                count += 1;
                if kind == Kind::W8 && m == 1 && n == 83 {
                    let ids = [0u32, 7, 20, 82];
                    let idbuf = ctx.upload_bytes("ids", bytemuck::cast_slice(&ids));
                    let out = ctx.storage_buffer_out("embedding", ids.len() * k * 4);
                    let mut encoder = ctx.encoder("quant-embed");
                    kernels
                        .gather(
                            &mut ctx,
                            &mut encoder,
                            &EmbedLookup {
                                rows: ids.len(),
                                dim: k,
                                vocab: n,
                                packed: true,
                                ids: &idbuf,
                                table: &wbuf,
                                out: &out,
                            },
                            &sbuf,
                        )
                        .unwrap();
                    ctx.submit(encoder).unwrap();
                    let got = ctx.read_f32(&out, ids.len() * k).unwrap();
                    for (row, token) in ids.iter().enumerate() {
                        let mut expected = vec![0.; k];
                        matrix.widen_row_into(*token as usize, &mut expected);
                        assert_eq!(&got[row * k..(row + 1) * k], &expected);
                    }
                }
            }
        }
        assert_eq!(count, 24);
    }
}
