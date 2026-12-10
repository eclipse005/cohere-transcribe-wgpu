//! One-dispatch-at-a-time timings for the shapes the encoder and decoder
//! actually dispatch, so a profile can be attributed without instrumenting the
//! forward pass.

use std::time::Instant;

use cohere_transcribe_wgpu::config::EncoderConfig;
use cohere_transcribe_wgpu::gpu::{DeviceSelector, GpuContext};
use cohere_transcribe_wgpu::gpu_engine::GpuEngine;
use cohere_transcribe_wgpu::gpu_kernels::{
    Attention, DepthwiseConv1d, FlashAttn, Gemm, Gemv, Kernels, RmsNorm, Swiglu,
};

use super::Args;

/// One timed shape.
struct Timing {
    label: &'static str,
    shape: String,
    flops: f64,
    millis: f64,
}

impl Timing {
    fn gflops(&self) -> f64 {
        if self.millis <= 0.0 {
            return 0.0;
        }
        self.flops / (self.millis * 1e6)
    }
}

/// Runs `dispatch` `reps` times inside one command encoder and returns the wall
/// clock. The ring holds 1024 uniform slots, so every 400 dispatches start a new
/// encoder (which also recycles the ring).
fn time<F>(ctx: &mut GpuContext, mut reps: usize, mut dispatch: F) -> Result<f64, String>
where
    F: FnMut(&mut GpuContext, &mut wgpu::CommandEncoder),
{
    reps = reps.max(1);
    // Warm-up dispatch so pipeline/shader caches and the first-use descriptor
    // allocations are not counted, and so the batch below knows how long one
    // dispatch takes.
    let warm = {
        let started = Instant::now();
        let mut encoder = ctx.encoder("micro-warm");
        dispatch(ctx, &mut encoder);
        ctx.submit(encoder).map_err(|error| error.to_string())?;
        started.elapsed().as_secs_f64() * 1000.0
    };
    // Bound every command buffer to ~200 ms of work: Windows resets the adapter
    // after 2 s without a completed submission, and one of these shapes (the
    // scalar pointwise convolution) is a ~100 ms dispatch, so 20 of them in one
    // submission is enough to lose the device.
    let batch = if warm > 1.0 {
        ((200.0 / warm) as usize).clamp(1, 400)
    } else {
        400
    };
    let started = Instant::now();
    let mut done = 0usize;
    while done < reps {
        let this = (reps - done).min(batch);
        let mut encoder = ctx.encoder("micro");
        for _ in 0..this {
            dispatch(ctx, &mut encoder);
        }
        ctx.submit(encoder).map_err(|error| error.to_string())?;
        done += this;
    }
    let elapsed = started.elapsed().as_secs_f64() * 1000.0;
    Ok(elapsed / reps as f64)
}

pub fn run(engine: &GpuEngine, args: &Args) -> Result<(), String> {
    let selector = args
        .device
        .clone()
        .unwrap_or_else(|| DeviceSelector::from_env().unwrap_or_default());
    let mut ctx = GpuContext::new_on(&selector).map_err(|error| error.to_string())?;
    let kernels = Kernels::new(&ctx).map_err(|error| error.to_string())?;
    println!(
        "micro: kernels compiled in {} ms on {}",
        kernels.compile_millis,
        ctx.adapter_description()
    );
    let encoder = engine.config().encoder_config.clone();
    let decoder = engine.config().decoder_config.clone();
    let hidden = encoder.hidden_size;
    let inter = encoder.intermediate_size;
    let subsample_channels = encoder.subsampling_conv_channels;
    let mel_bins = encoder.num_mel_bins;
    let subsampler_flat = encoder.subsampler_flat_width();
    let vocab = decoder.vocab_size;
    let dec_hidden = decoder.hidden_size;
    let dec_inter = decoder.intermediate_size;
    let dec_heads = decoder.num_attention_heads;
    let dec_kv_heads = decoder.num_key_value_heads;
    let dec_dim = decoder.head_dim;
    let enc_heads = encoder.num_attention_heads;
    let enc_dim = encoder.head_dim();
    let enc_kv_heads = encoder.num_kv_heads();

    let out = |ctx: &GpuContext, label: &str, floats: usize| ctx.storage_buffer(label, floats * 4);
    let packed = |ctx: &GpuContext, label: &str, words: usize| ctx.storage_buffer(label, words * 4);

    let mut timings: Vec<Timing> = Vec::new();

    // ---- encoder projections -------------------------------------------------
    // `T` values: a 7.5 s, a 15 s and a 30 s chunk (the extractor's own chunk
    // length), plus four 30 s chunks packed along `M`.
    let mut shapes = vec![
        ("qkv+o", hidden, hidden),
        ("ffn-gate-up", inter * 2, hidden),
        ("ffn-down", hidden, inter),
        ("conv-pw1", hidden * 2, hidden),
        ("conv-pw2", hidden, hidden),
        ("subsampler", hidden, subsampler_flat),
    ];
    shapes.dedup();
    for t in [94usize, 188, 375, 1500, 3840] {
        let a = out(&ctx, "micro-a", t * subsampler_flat.max(hidden));
        for (label, n, k) in &shapes {
            let w = packed(&ctx, "micro-w", n * k / 2);
            let c = out(&ctx, "micro-c", t * n);
            // Enough dispatches that the measurement is not one cold, clock-
            // ramping call: 64 GFLOP of work, but never fewer than 16 and never
            // more than 200 (the 200 ms-per-submission bound in `time` splits
            // anything longer into several command buffers).
            let reps = (64_000_000_000u64 / (2 * (t * n * k) as u64)).clamp(16, 200) as usize;
            let millis = time(&mut ctx, reps.min(200), |ctx, e| {
                let _ = kernels.gemm_bf16(
                    ctx,
                    e,
                    &Gemm {
                        scale: None,
                        m: t,
                        n: *n,
                        k: *k,
                        a: &a,
                        w: &w,
                        bias: None,
                        c: &c,
                        alpha: 1.0,
                        beta: 0.0,
                        a_offset: 0,
                        c_offset: 0,
                    },
                );
            })?;
            timings.push(Timing {
                label,
                shape: format!("m={t:4} n={n:5} k={k:5}"),
                flops: 2.0 * (t * n * k) as f64,
                millis,
            });
        }
    }

    // ---- GEMM tiers ----------------------------------------------------------
    // Every tier the adapter compiled, on the shape that decides the encoder's
    // time (`ffn-gate-up`, the widest projection). This is what picks the ladder
    // in `gemm_wgsl::TILES`, so it is measured rather than assumed.
    for t in [375usize, 1500, 3840] {
        let (n, k) = (inter * 2, hidden);
        let a = out(&ctx, "tier-a", t * k);
        let w = packed(&ctx, "tier-w", n * k / 2);
        let c = out(&ctx, "tier-c", t * n);
        let reps = (40_000_000_000u64 / (2 * (t * n * k) as u64)).clamp(8, 200) as usize;
        for (tile, _) in &kernels.gemm_bf16_tiers {
            let label = tile.name();
            let millis = time(&mut ctx, reps.min(200), |ctx, e| {
                let _ = kernels.gemm_bf16_tier(
                    ctx,
                    e,
                    &Gemm {
                        scale: None,
                        m: t,
                        n,
                        k,
                        a: &a,
                        w: &w,
                        bias: None,
                        c: &c,
                        alpha: 1.0,
                        beta: 0.0,
                        a_offset: 0,
                        c_offset: 0,
                    },
                    *tile,
                );
            })?;
            timings.push(Timing {
                label,
                shape: format!("m={t:4} n={n:5} k={k:5}"),
                flops: 2.0 * (t * n * k) as f64,
                millis,
            });
        }
        // And the `f32` ladder on the CTC head's own shape (`n = vocab`).
        let a32 = out(&ctx, "tier-a32", t * hidden);
        let w32 = out(&ctx, "tier-w32", vocab * hidden);
        let c32 = out(&ctx, "tier-c32", t * vocab);
        let reps = (40_000_000_000u64 / (2 * (t * vocab * hidden) as u64)).clamp(8, 200) as usize;
        for (tile, _) in &kernels.gemm_f32_tiers {
            let label = tile.name();
            let millis = time(&mut ctx, reps.min(200), |ctx, e| {
                let _ = kernels.gemm_f32_tier(
                    ctx,
                    e,
                    &Gemm {
                        scale: None,
                        m: t,
                        n: vocab,
                        k: hidden,
                        a: &a32,
                        w: &w32,
                        bias: None,
                        c: &c32,
                        alpha: 1.0,
                        beta: 0.0,
                        a_offset: 0,
                        c_offset: 0,
                    },
                    *tile,
                );
            })?;
            timings.push(Timing {
                label: "ctc-head tier",
                shape: format!("{label:12} m={t:4} n={vocab:5} k={hidden}"),
                flops: 2.0 * (t * vocab * hidden) as f64,
                millis,
            });
        }
    }

    // ---- f32 GEMM (alignment heads) -----------------------------------------
    for t in [188usize, 375] {
        let a = out(&ctx, "micro-a32", t * hidden);
        let w = out(&ctx, "micro-w32", vocab * hidden);
        let c = out(&ctx, "micro-c32", t * vocab);
        let reps = (64_000_000_000u64 / (2 * (t * vocab * hidden) as u64)).clamp(16, 200) as usize;
        let millis = time(&mut ctx, reps.min(200), |ctx, e| {
            let _ = kernels.gemm_f32(
                ctx,
                e,
                &Gemm {
                    scale: None,
                    m: t,
                    n: vocab,
                    k: hidden,
                    a: &a,
                    w: &w,
                    bias: None,
                    c: &c,
                    alpha: 1.0,
                    beta: 0.0,
                    a_offset: 0,
                    c_offset: 0,
                },
            );
        })?;
        timings.push(Timing {
            label: "ctc-head",
            shape: format!("m={t:4} n={vocab:5} k={hidden:5}"),
            flops: 2.0 * (t * vocab * hidden) as f64,
            millis,
        });
    }

    // ---- encoder attention --------------------------------------------------
    // The FlashAttention-2 kernel the encoder actually dispatches when its
    // geometry fits, plus the shared-memory fallback for comparison.
    for t in [188usize, 375] {
        let q = out(&ctx, "micro-q", t * enc_heads * enc_dim);
        let k = out(&ctx, "micro-k", t * enc_kv_heads * enc_dim);
        let v = out(&ctx, "micro-v", t * enc_kv_heads * enc_dim);
        let o = out(&ctx, "micro-o", t * enc_heads * enc_dim);
        let slot = ctx.upload_bytes("micro-slot", bytemuck::cast_slice(&[0u32; 1u32 as usize]));
        let millis = time(&mut ctx, 20, |ctx, e| {
            let _ = kernels.encoder_attn(
                ctx,
                e,
                &Attention {
                    slots: 1,
                    q_len: t,
                    heads: enc_heads,
                    kv_heads: enc_kv_heads,
                    head_dim: enc_dim,
                    kv_len: t,
                    kv_alloc: t,
                    kv_valid: t,
                    kv_valid_per_lane: None,
                    pos_offset: 0,
                    q_offset: 0,
                    kv_offset: 0,
                    scale: (enc_dim as f32).powf(-0.5),
                    causal: false,
                    q: &q,
                    k: &k,
                    v: &v,
                    kv_packed: false,
                    finished: None,
                    slot_map: &slot,
                    out: &o,
                },
            );
        })?;
        // QK^T + scores @ V.
        let flops = 2.0 * 2.0 * (t * t * enc_heads * enc_dim) as f64;
        timings.push(Timing {
            label: "enc-attn",
            shape: format!("t={t:4} h={enc_heads} d={enc_dim}"),
            flops,
            millis,
        });
        // FlashAttention-2 over one chunk: `[t, 3 * hidden]` QKV in, `[t, hidden]`
        // out. This is the kernel the encoder runs when the context resolves
        // a tile for this head width, so its time is what the encoder's
        // attention block actually costs.
        if let Some(tile) = ctx.flash_tile(enc_dim) {
            let qkv = out(&ctx, "micro-qkv", t * 3 * enc_heads * enc_dim);
            let out_buf = out(&ctx, "micro-fao", t * enc_heads * enc_dim);
            let spans = ctx.upload_bytes("micro-spans", bytemuck::cast_slice(&[0u32, t as u32]));
            let millis = time(&mut ctx, 20, |ctx, e| {
                let _ = kernels.flash_attn(
                    ctx,
                    e,
                    &FlashAttn {
                        tile,
                        hidden: enc_heads * enc_dim,
                        heads: enc_heads,
                        head_dim: enc_dim,
                        frames: t,
                        chunks: 1,
                        scale: (enc_dim as f32).powf(-0.5),
                        qkv: &qkv,
                        spans: &spans,
                        out: &out_buf,
                    },
                );
            })?;
            timings.push(Timing {
                label: "flash-attn",
                shape: format!("t={t:4} h={enc_heads} d={enc_dim}"),
                flops,
                millis,
            });
        }
    }

    // ---- convolution module -------------------------------------------------
    for t in [188usize, 375] {
        let x = out(&ctx, "micro-dwx", t * hidden);
        let w = out(&ctx, "micro-dww", encoder.conv_kernel_size * hidden);
        let b = out(&ctx, "micro-dwb", hidden);
        let o = out(&ctx, "micro-dwo", t * hidden);
        let millis = time(&mut ctx, 20, |ctx, e| {
            let _ = kernels.depthwise_conv1d_silu(
                ctx,
                e,
                &DepthwiseConv1d {
                    frames: t,
                    channels: hidden,
                    kernel: encoder.conv_kernel_size,
                    padding: encoder.conv_kernel_size / 2,
                    frame_offset: 0,
                    x: &x,
                    weight: &w,
                    bias: &b,
                    out: &o,
                    spans: None,
                },
            );
        })?;
        timings.push(Timing {
            label: "dw-conv",
            shape: format!("t={t:4} c={hidden}"),
            flops: 2.0 * (t * hidden * encoder.conv_kernel_size) as f64,
            millis,
        });
    }

    // ---- norms and activations ----------------------------------------------
    {
        let t = 375usize;
        let x = out(&ctx, "micro-rx", t * hidden);
        let w = out(&ctx, "micro-rw", hidden);
        let o = out(&ctx, "micro-ro", t * hidden);
        let millis = time(&mut ctx, 200, |ctx, e| {
            let _ = kernels.rms_norm(
                ctx,
                e,
                &RmsNorm {
                    rows: t,
                    dim: hidden,
                    eps: 1e-6,
                    x: &x,
                    weight: &w,
                    out: &o,
                },
            );
        })?;
        timings.push(Timing {
            label: "rms_norm",
            shape: format!("rows={t} dim={hidden}"),
            flops: 4.0 * (t * hidden) as f64,
            millis,
        });
        let gate = out(&ctx, "micro-sw", t * 2 * inter);
        let act = out(&ctx, "micro-sa", t * inter);
        let act_out = out(&ctx, "micro-sao", t * inter);
        let millis = time(&mut ctx, 200, |ctx, e| {
            let _ = kernels.swiglu(
                ctx,
                e,
                &Swiglu {
                    rows: t,
                    width: inter,
                    concatenated: true,
                    gate: &gate,
                    up: &act,
                    out: &act_out,
                },
            );
        })?;
        timings.push(Timing {
            label: "swiglu",
            shape: format!("rows={t} width={inter}"),
            flops: 6.0 * (t * inter) as f64,
            millis,
        });
    }

    // ---- subsampler convolutions -------------------------------------------
    {
        let t = 1500usize;
        let freq = mel_bins;
        let pw_in = out(&ctx, "micro-pw", (t / 2) * subsample_channels * (freq / 2));
        let pw_w = out(&ctx, "micro-pww", subsample_channels * subsample_channels);
        let pw_b = out(&ctx, "micro-pwb", subsample_channels);
        let pw_o = out(&ctx, "micro-pwo", (t / 2) * subsample_channels * (freq / 2));
        let millis = time(&mut ctx, 20, |ctx, e| {
            let _ = kernels.conv2d(
                ctx,
                e,
                &cohere_transcribe_wgpu::gpu_kernels::SubsamplerConv {
                    time: t / 2,
                    freq: freq / 2,
                    in_ch: subsample_channels,
                    out_ch: subsample_channels,
                    kernel: 1,
                    stride: 1,
                    padding: 0,
                    groups: 1,
                    valid: t / 2,
                    silu: true,
                    x: &pw_in,
                    weight: &pw_w,
                    bias: Some(&pw_b),
                    out: &pw_o,
                },
            );
        })?;
        let pixels = (t / 2) * (freq / 2);
        timings.push(Timing {
            label: "sub-pw(1x1)",
            shape: format!("pix={pixels} ch={subsample_channels}"),
            flops: 2.0 * (pixels * subsample_channels * subsample_channels) as f64,
            millis,
        });
    }

    // ---- decoder GEMV (one token, one lane) --------------------------------
    {
        let mut kinds = vec![
            ("self-qkv+o", dec_hidden, dec_hidden),
            ("cross-q+o", dec_hidden, dec_hidden),
            ("mlp-gate-up", dec_inter * 2, dec_hidden),
            ("mlp-down", dec_hidden, dec_inter),
            ("proj-out", vocab, dec_hidden),
        ];
        kinds.dedup();
        for slots in [1usize, 8, 16, 30] {
            // `k` runs up to the decoder's intermediate width, so the activation
            // buffer has to be the widest of the shapes, not `hidden`.
            let x = out(&ctx, "micro-gx", slots * dec_inter.max(dec_hidden));
            for (label, n, k) in &kinds {
                let w = packed(&ctx, "micro-gw", n * k / 2);
                let y = out(&ctx, "micro-gy", slots * n);
                let millis = time(&mut ctx, 200, |ctx, e| {
                    let _ = kernels.gemv_bf16_batch(
                        ctx,
                        e,
                        &Gemv {
                            scale: None,
                            slots,
                            k: *k,
                            n: *n,
                            x: &x,
                            w: &w,
                            bias: None,
                            y: &y,
                            alpha: 1.0,
                            beta: 0.0,
                        },
                    );
                })?;
                timings.push(Timing {
                    label,
                    shape: format!("s={slots:2} n={n:5} k={k:4}"),
                    flops: 2.0 * (slots * n * k) as f64,
                    millis,
                });
            }
        }
        let _ = (dec_heads, dec_kv_heads, dec_dim);
    }

    // ---- decoder linear layers as a small-M GEMM ---------------------------
    {
        let mut kinds = vec![
            ("self-qkv+o", dec_hidden, dec_hidden),
            ("cross-q+o", dec_hidden, dec_hidden),
            ("mlp-gate-up", dec_inter * 2, dec_hidden),
            ("mlp-down", dec_hidden, dec_inter),
            ("proj-out", vocab, dec_hidden),
        ];
        kinds.dedup();
        for m in [4usize, 8, 16, 30] {
            let a = out(&ctx, "micro-ga", m * dec_inter.max(dec_hidden));
            for (label, n, k) in &kinds {
                let w = packed(&ctx, "micro-gw", n * k / 2);
                let c = out(&ctx, "micro-gc", m * n);
                let millis = time(&mut ctx, 200, |ctx, e| {
                    let _ = kernels.gemm_bf16(
                        ctx,
                        e,
                        &Gemm {
                            scale: None,
                            m,
                            n: *n,
                            k: *k,
                            a: &a,
                            w: &w,
                            bias: None,
                            c: &c,
                            alpha: 1.0,
                            beta: 0.0,
                            a_offset: 0,
                            c_offset: 0,
                        },
                    );
                })?;
                timings.push(Timing {
                    label,
                    shape: format!("gemm m={m:2} n={n:5} k={k:4}"),
                    flops: 2.0 * (m * n * k) as f64,
                    millis,
                });
            }
        }
    }

    // ---- per-dispatch overhead ---------------------------------------------
    {
        let small = out(&ctx, "micro-e0", 4);
        let small2 = out(&ctx, "micro-e1", 4);
        let millis = time(&mut ctx, 2000, |ctx, e| {
            let _ = kernels.copy(ctx, e, 4, &small, &small2);
        })?;
        timings.push(Timing {
            label: "dispatch(1wg)",
            shape: "4 floats".to_string(),
            flops: 0.0,
            millis,
        });
        let t = 375usize;
        let x = out(&ctx, "micro-rx", t * hidden);
        let w = out(&ctx, "micro-rw", hidden);
        let o = out(&ctx, "micro-ro", t * hidden);
        // One trivial dispatch per submission: the cost of a submit round trip.
        let started = Instant::now();
        for _ in 0..500 {
            let mut encoder = ctx.encoder("micro-one");
            let _ = kernels.copy(&mut ctx, &mut encoder, 4, &small, &small2);
            ctx.submit(encoder).map_err(|error| error.to_string())?;
        }
        timings.push(Timing {
            label: "submit+1disp",
            shape: "4 floats".to_string(),
            flops: 0.0,
            millis: started.elapsed().as_secs_f64() * 1000.0 / 500.0,
        });
        // Same dispatch with an already-retired submission: isolates the CPU
        // side of encoding one dispatch from the GPU side.
        let started = Instant::now();
        for _ in 0..500 {
            let mut encoder = ctx.encoder("micro-encode");
            let _ = kernels.rms_norm(
                &mut ctx,
                &mut encoder,
                &RmsNorm {
                    rows: t,
                    dim: hidden,
                    eps: 1e-6,
                    x: &x,
                    weight: &w,
                    out: &o,
                },
            );
        }
        timings.push(Timing {
            label: "encode(1disp)",
            shape: format!("rms_norm {t}x{hidden}"),
            flops: 0.0,
            millis: started.elapsed().as_secs_f64() * 1000.0 / 500.0,
        });
    }

    println!();
    println!(
        "{:<16} {:<24} {:>10} {:>10} {:>9}",
        "op", "shape", "ms", "GFLOP/s", "GB/s(w)"
    );
    for t in &timings {
        // Weight traffic: the packed BF16 weight stream, which is what limits
        // the single-token GEMV shapes.
        println!(
            "{:<16} {:<24} {:>10.3} {:>10.1} {:>9.1}",
            t.label,
            t.shape,
            t.millis,
            t.gflops(),
            if t.millis > 0.0 {
                t.flops / 2.0 / (t.millis * 1e6)
            } else {
                0.0
            }
        );
    }
    let _: &EncoderConfig = &encoder;
    Ok(())
}
