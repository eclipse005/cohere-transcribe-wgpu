//! GPU kernel parity tests: every kernel is checked against the CPU `f32`
//! reference in [`crate::cpu_ops`] / [`crate::alignment`] on the geometries the
//! two published checkpoints actually use (Nano `H=768, head_dim=96`, 2B
//! `H=1280, head_dim=160`) plus the decoder's (`H=1024, head_dim=128,
//! kv_heads=4`).
//!
//! Without a `wgpu` adapter (a headless CI runner) every test prints a skip line
//! and returns; a discrete GPU runs the whole set and the timing
//! test prints measured TFLOP/s and GB/s.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use bytes::Bytes;
use safetensors::Dtype;

use crate::cpu_ops::{
    self, Bf16Matrix, Conv1d as CpuConv1d, Conv2d, Dense, DepthwiseConv1d as CpuDepthwiseConv1d,
    F32Matrix, RopeTable,
};
use crate::gpu::{DeviceSelector, GpuBackend, GpuContext};
use crate::gpu_kernels::*;
use crate::weights::{RawTensor, WeightStore};

// ---------------------------------------------------------------------------
// Deterministic inputs
// ---------------------------------------------------------------------------

/// xorshift64*: deterministic, no dependency, uniform enough for parity checks.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in `[-1, 1)`.
    fn signed(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32;
        bits * 2.0 - 1.0
    }

    fn values(&mut self, count: usize) -> Vec<f32> {
        (0..count).map(|_| self.signed()).collect()
    }

    fn small(&mut self, count: usize) -> Vec<f32> {
        (0..count).map(|_| self.signed() * 0.25).collect()
    }
}

fn narrow(value: f32) -> u16 {
    half::bf16::from_f32(value).to_bits()
}

fn widen(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// A BF16 matrix in both shapes the two paths want: the CPU's raw
/// `[n, k]` BF16 bytes and the GPU's packed `u32` pair words.
struct Bf16 {
    bytes: Vec<u8>,
    words: Vec<u8>,
    wide: Vec<f32>,
}

impl Bf16 {
    fn random(rng: &mut Rng, n: usize, k: usize) -> Self {
        let mut bytes = Vec::with_capacity(n * k * 2);
        let mut words = Vec::with_capacity(n * k * 2);
        let mut wide = Vec::with_capacity(n * k);
        let mut packed = Vec::with_capacity(k / 2);
        for _ in 0..n {
            packed.clear();
            for _ in 0..k {
                let bits = narrow(rng.signed());
                bytes.extend_from_slice(&bits.to_le_bytes());
                wide.push(widen(bits));
                packed.push(bits);
            }
            for pair in packed.as_chunks::<2>().0 {
                words.extend_from_slice(
                    &(u32::from(pair[0]) | u32::from(pair[1]) << 16).to_le_bytes(),
                );
            }
        }
        Self { bytes, words, wide }
    }

    fn cpu_dense(&self, n: usize, k: usize) -> Dense {
        Dense::Bf16(Bf16Matrix::new(Bytes::from(self.bytes.clone()), n, k).expect("bf16 matrix"))
    }
}

// ---------------------------------------------------------------------------
// One shared device
// ---------------------------------------------------------------------------

struct TestGpu {
    ctx: GpuContext,
    kernels: Kernels,
}

static REGISTRY: OnceLock<Mutex<Option<TestGpu>>> = OnceLock::new();

fn build() -> Option<TestGpu> {
    let ctx = match GpuContext::new_on(&DeviceSelector::from_env().ok()?) {
        Ok(ctx) => ctx,
        Err(error) => {
            eprintln!("gpu tests skipped: no adapter ({error})");
            return None;
        }
    };
    println!("GPU adapter: {}", ctx.adapter_description());
    println!(
        "  backend={} device_type={:?} driver={} {}",
        ctx.info().backend,
        ctx.info().device_type,
        ctx.info().driver,
        ctx.info().driver_info
    );
    if let Ok(devices) = crate::gpu::list_devices() {
        println!("  visible adapters: {}", devices.len());
        for device in &devices {
            println!("    {}", device.describe());
        }
    }
    println!(
        "  subgroup={} (advertised={}) range={}..{} pipeline_cache={:?}",
        ctx.subgroup_enabled(),
        ctx.features().contains(wgpu::Features::SUBGROUP),
        ctx.subgroup_range().0,
        ctx.subgroup_range().1,
        ctx.pipeline_cache_path()
    );
    println!(
        "  workgroup storage budget = {} B, storage binding = {} MiB",
        ctx.limits().max_compute_workgroup_storage_size,
        ctx.limits().max_storage_buffer_binding_size / (1024 * 1024)
    );
    let kernels = match Kernels::new(&ctx) {
        Ok(kernels) => kernels,
        Err(error) => {
            eprintln!("gpu tests skipped: kernel compile failed ({error})");
            return None;
        }
    };
    println!(
        "  pipelined compile (18 kernels) = {} ms",
        kernels.compile_millis
    );
    ctx.save_pipeline_cache();
    Some(TestGpu { ctx, kernels })
}

fn registry() -> Option<&'static Mutex<Option<TestGpu>>> {
    let cell = REGISTRY.get_or_init(|| Mutex::new(build()));
    {
        let guard = cell.lock().unwrap_or_else(|error| error.into_inner());
        if guard.is_none() {
            return None;
        }
    }
    Some(cell)
}

fn with_gpu(label: &str, body: impl FnOnce(&mut GpuContext, &Kernels)) {
    let Some(cell) = registry() else {
        eprintln!("skip {label}: no GPU adapter");
        return;
    };
    let mut guard = cell.lock().unwrap_or_else(|error| error.into_inner());
    let Some(gpu) = guard.as_mut() else {
        eprintln!("skip {label}: no GPU");
        return;
    };
    let TestGpu { ctx, kernels } = gpu;
    body(ctx, kernels);
}

fn assert_close(label: &str, got: &[f32], want: &[f32], tolerance: f32) {
    assert_eq!(got.len(), want.len(), "{label}: length");
    let mut worst = 0.0f32;
    let mut at = 0usize;
    for (index, (got, want)) in got.iter().zip(want).enumerate() {
        assert!(
            got.is_finite() && want.is_finite(),
            "{label}: non-finite value at index {index} (gpu {got}, cpu {want})"
        );
        let diff = (got - want).abs();
        if diff > worst {
            worst = diff;
            at = index;
        }
    }
    println!(
        "  {label}: max_abs_diff={worst:.3e} (n={}, at {at})",
        got.len()
    );
    assert!(
        worst <= tolerance,
        "{label}: max |gpu - cpu| = {worst:.3e} > {tolerance:.0e} at index {at} \
         (gpu {}, cpu {})",
        got[at],
        want[at]
    );
}

// ---------------------------------------------------------------------------
// Synthetic checkpoints
// ---------------------------------------------------------------------------

fn store_of(tensors: &[(&str, Vec<f32>, Vec<usize>)]) -> WeightStore {
    let mut map = HashMap::new();
    for (name, values, shape) in tensors {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        map.insert(
            (*name).to_string(),
            RawTensor {
                data: Bytes::from(bytes),
                shape: shape.clone(),
                dtype: Dtype::F32,
            },
        );
    }
    WeightStore::from_tensors(map).expect("synthetic store")
}

// ---------------------------------------------------------------------------
// GEMM
// ---------------------------------------------------------------------------

#[test]
fn gemm_bf16_matches_the_cpu_reference() {
    with_gpu("gemm_bf16", |ctx, kernels| {
        let shapes = [
            (1usize, 768usize, 768usize),
            (1, 16384, 1024),
            (6, 1280, 1024),
            (6, 3840, 1280),
            (17, 2304, 768),
            (64, 1280, 1280),
            (129, 3840, 1024),
            (375, 3840, 1280),
            (375, 2304, 2304),
        ];
        for (m, n, k) in shapes {
            let mut rng = Rng::new(0x5eed_0000 ^ (m as u64) << 20 ^ (n as u64) << 8 ^ k as u64);
            let a = rng.values(m * k);
            let w = Bf16::random(&mut rng, n, k);
            let bias = rng.values(n);
            let carry = rng.values(m * n);

            let a_buf = ctx.upload_f32("a", &a);
            let w_buf = ctx.upload_bytes("w", &w.words);
            let bias_buf = ctx.upload_f32("bias", &bias);
            let c_buf = ctx.upload_f32("c", &carry);

            let mut encoder = ctx.encoder("gemm_bf16");
            kernels
                .gemm_bf16(
                    ctx,
                    &mut encoder,
                    &Gemm {
                        scale: None,
                        m,
                        n,
                        k,
                        a: &a_buf,
                        w: &w_buf,
                        bias: Some(&bias_buf),
                        c: &c_buf,
                        // The fused residual contract:
                        // `C = (acc + bias) * alpha + beta * C_old`, which is
                        // what makes `ff_scale * (x @ W^T + bias) + residual` a
                        // single dispatch.
                        alpha: 0.5,
                        beta: 1.0,
                        a_offset: 0,
                        c_offset: 0,
                    },
                )
                .expect("gemm dispatch");
            ctx.submit(encoder).expect("submit");
            let got = ctx.read_f32(&c_buf, m * n).expect("readback");

            // `y = a @ w^T`, then `(y + bias) * 0.5 + 1.0 * carry`.
            let mut want = vec![0.0f32; m * n];
            w.cpu_dense(n, k).linear(&a, m, &mut want, None);
            for ((want, carry), bias) in want
                .iter_mut()
                .zip(&carry)
                .zip((0..m * n).map(|index| bias[index % n]))
            {
                *want = (*want + bias) * 0.5 + *carry;
            }
            assert_close(&format!("gemm_bf16[{m}x{n}x{k}]"), &got, &want, 1e-3);
            assert_eq!(w.wide.len(), n * k);
        }
    });
}

#[test]
fn gemm_bf16_shape_sweep() {
    with_gpu("gemm_sweep", |ctx, kernels| {
        for (m, n, k) in [
            (9usize, 1280usize, 768usize),
            (16, 1280, 768),
            (17, 1280, 768),
            (24, 1280, 768),
            (33, 1280, 768),
            (40, 1280, 768),
            (48, 1280, 768),
            (64, 1280, 768),
        ] {
            let mut rng = Rng::new(0xbeef ^ (m as u64) << 16 ^ (n as u64) << 8 ^ k as u64);
            let a = rng.values(m * k);
            let w = Bf16::random(&mut rng, n, k);
            let a_buf = ctx.upload_f32("a", &a);
            let w_buf = ctx.upload_bytes("w", &w.words);
            let c_buf = ctx.upload_f32("c", &vec![0.0f32; m * n]);
            let mut encoder = ctx.encoder("gemm_sweep");
            kernels
                .gemm_bf16(
                    ctx,
                    &mut encoder,
                    &Gemm {
                        scale: None,
                        m,
                        n,
                        k,
                        a: &a_buf,
                        w: &w_buf,
                        bias: None,
                        c: &c_buf,
                        alpha: 1.0,
                        beta: 0.0,
                        a_offset: 0,
                        c_offset: 0,
                    },
                )
                .expect("dispatch");
            ctx.submit(encoder).expect("submit");
            let got = ctx.read_f32(&c_buf, m * n).expect("readback");
            let mut want = vec![0.0f32; m * n];
            w.cpu_dense(n, k).linear(&a, m, &mut want, None);
            let (worst, at) =
                got.iter()
                    .zip(&want)
                    .enumerate()
                    .fold((0.0f32, 0usize), |acc, (index, (a, b))| {
                        let diff = (a - b).abs();
                        if diff > acc.0 { (diff, index) } else { acc }
                    });
            let mut per_block = vec![0usize; n.div_ceil(64)];
            for (index, (a, b)) in got.iter().zip(&want).enumerate() {
                if (a - b).abs() > 1e-4 {
                    per_block[(index % n) / 64] += 1;
                }
            }
            eprintln!(
                "sweep [{m}x{n}x{k}]: {worst:.3e} at row {} col {} blocks {:?}",
                at / n,
                at % n,
                per_block
            );
        }
    });
}

#[test]
fn gemm_bf16_without_bias_or_carry() {
    with_gpu("gemm_bf16_no_bias", |ctx, kernels| {
        let (m, n, k) = (17usize, 768usize, 1024usize);
        let mut rng = Rng::new(41);
        let a = rng.values(m * k);
        let w = Bf16::random(&mut rng, n, k);
        let a_buf = ctx.upload_f32("a", &a);
        let w_buf = ctx.upload_bytes("w", &w.words);
        let c_buf = ctx.upload_f32("c", &vec![0.0f32; m * n]);
        let mut encoder = ctx.encoder("gemm_bf16_no_bias");
        kernels
            .gemm_bf16(
                ctx,
                &mut encoder,
                &Gemm {
                    scale: None,
                    m,
                    n,
                    k,
                    a: &a_buf,
                    w: &w_buf,
                    bias: None,
                    c: &c_buf,
                    alpha: 1.0,
                    beta: 0.0,
                    a_offset: 0,
                    c_offset: 0,
                },
            )
            .expect("gemm dispatch");
        ctx.submit(encoder).expect("submit");
        let got = ctx.read_f32(&c_buf, m * n).expect("readback");
        let mut want = vec![0.0f32; m * n];
        w.cpu_dense(n, k).linear(&a, m, &mut want, None);
        assert_close("gemm_bf16 no bias", &got, &want, 1e-3);
    });
}

#[test]
fn gemm_i8_matches_the_cpu_reference() {
    let selector = crate::gpu::DeviceSelector::from_env().unwrap();
    let mut ctx = match GpuContext::new_on(&selector) {
        Ok(ctx) => ctx,
        Err(error) => {
            eprintln!("gpu tests skipped: no adapter ({error})");
            return;
        }
    };
    let kernels = Kernels::new_with_int8(&ctx, true).expect("kernels");
    // (17, 256, 128) exercises the guarded staging path (partial tiles);
    // (150, 512, 256) exercises the full-tile fast path; (65, 128, 64) is
    // the narrow/small shape sweep.
    for (m, n, k) in [
        (17usize, 256usize, 128usize),
        (150, 512, 256),
        (65, 128, 64),
    ] {
        let mut rng = Rng::new(0x18_0000 ^ (m as u64) << 20 ^ (n as u64) << 8 ^ k as u64);
        let a = rng.values(m * k);
        let w_f32 = rng.values(n * k);
        let bias = rng.values(n);
        let carry = rng.values(m * n);
        // Per-row symmetric RTN quantization, exactly like the exporter.
        let mut q_bytes = vec![0u8; n * k];
        let mut scales = vec![0.0f32; n];
        for row in 0..n {
            let maxabs = w_f32[row * k..(row + 1) * k]
                .iter()
                .fold(0.0f32, |acc, x| acc.max(x.abs()));
            let s = (maxabs / 127.0).max(1e-8);
            scales[row] = s;
            for col in 0..k {
                let q = (w_f32[row * k + col] / s).round().clamp(-127.0, 127.0) as i8;
                q_bytes[row * k + col] = q as u8;
            }
        }
        let a_buf = ctx.upload_f32("a", &a);
        let w_buf = ctx.upload_bytes("w_i8", &q_bytes);
        let scale_buf = ctx.upload_f32("scales", &scales);
        let bias_buf = ctx.upload_f32("bias", &bias);
        let c_buf = ctx.upload_f32("c", &carry);
        let mut encoder = ctx.encoder("gemm_i8");
        kernels
            .gemm_i8(
                &mut ctx,
                &mut encoder,
                &Gemm {
                    scale: Some(&scale_buf),
                    m,
                    n,
                    k,
                    a: &a_buf,
                    w: &w_buf,
                    bias: Some(&bias_buf),
                    c: &c_buf,
                    alpha: 0.5,
                    beta: 1.0,
                    a_offset: 0,
                    c_offset: 0,
                },
            )
            .expect("gemm_i8 dispatch");
        ctx.submit(encoder).expect("submit");
        let got = ctx.read_f32(&c_buf, m * n).expect("readback");
        let mut want = vec![0.0f32; m * n];
        for row in 0..m {
            for col in 0..n {
                let mut acc = 0.0f32;
                for t in 0..k {
                    acc += a[row * k + t] * (q_bytes[col * k + t] as i8) as f32 * scales[col];
                }
                want[row * n + col] = (acc + bias[col]) * 0.5 + carry[row * n + col];
            }
        }
        assert_close(&format!("gemm_i8[{m}x{n}x{k}]"), &got, &want, 1e-3);
    }
}

#[test]
fn gemm_f32_matches_the_cpu_reference() {
    with_gpu("gemm_f32", |ctx, kernels| {
        for (m, n, k) in [
            (1usize, 256usize, 128usize),
            (9, 256, 1024),
            (375, 14965, 256),
            (123, 256, 1280),
        ] {
            let mut rng = Rng::new(77 ^ (n as u64) << 9 ^ m as u64);
            let a = rng.values(m * k);
            let w = rng.values(n * k);
            let bias = rng.values(n);
            let a_buf = ctx.upload_f32("a", &a);
            let w_buf = ctx.upload_f32("w", &w);
            let bias_buf = ctx.upload_f32("bias", &bias);
            let c_buf = ctx.upload_f32("c", &vec![0.0f32; m * n]);
            let mut encoder = ctx.encoder("gemm_f32");
            kernels
                .gemm_f32(
                    ctx,
                    &mut encoder,
                    &Gemm {
                        scale: None,
                        m,
                        n,
                        k,
                        a: &a_buf,
                        w: &w_buf,
                        bias: Some(&bias_buf),
                        c: &c_buf,
                        alpha: 1.0,
                        beta: 0.0,
                        a_offset: 0,
                        c_offset: 0,
                    },
                )
                .expect("gemm dispatch");
            ctx.submit(encoder).expect("submit");
            let got = ctx.read_f32(&c_buf, m * n).expect("readback");
            let cpu = Dense::F32(F32Matrix::new(w, n, k).expect("f32 matrix"));
            let mut want = vec![0.0f32; m * n];
            cpu.linear(&a, m, &mut want, Some(&bias));
            assert_close(&format!("gemm_f32[{m}x{n}x{k}]"), &got, &want, 1e-4);
        }
    });
}

// ---------------------------------------------------------------------------
// GEMV
// ---------------------------------------------------------------------------

#[test]
fn gemv_bf16_batch_matches_the_cpu_reference() {
    with_gpu("gemv_bf16_batch", |ctx, kernels| {
        for slots in [1usize, 2, 4, 8] {
            for (k, n) in [(1024usize, 1024usize), (3072, 3072), (1024, 16384)] {
                let mut rng = Rng::new(0xbeef ^ (slots as u64) << 24 ^ n as u64);
                let x = rng.values(slots * k);
                let w = Bf16::random(&mut rng, n, k);
                let bias = rng.values(n);
                let carry = rng.values(slots * n);

                let x_buf = ctx.upload_f32("x", &x);
                let w_buf = ctx.upload_bytes("w", &w.words);
                let bias_buf = ctx.upload_f32("bias", &bias);
                let y_buf = ctx.upload_f32("y", &carry);

                let mut encoder = ctx.encoder("gemv");
                kernels
                    .gemv_bf16_batch(
                        ctx,
                        &mut encoder,
                        &Gemv {
                            scale: None,
                            slots,
                            k,
                            n,
                            x: &x_buf,
                            w: &w_buf,
                            bias: Some(&bias_buf),
                            y: &y_buf,
                            alpha: 1.0,
                            beta: 1.0,
                        },
                    )
                    .expect("gemv dispatch");
                ctx.submit(encoder).expect("submit");
                let got = ctx.read_f32(&y_buf, slots * n).expect("readback");

                let cpu = w.cpu_dense(n, k);
                let mut want = vec![0.0f32; slots * n];
                for slot in 0..slots {
                    let mut row = vec![0.0f32; n];
                    cpu.linear(&x[slot * k..(slot + 1) * k], 1, &mut row, Some(&bias));
                    for index in 0..n {
                        want[slot * n + index] = row[index] + carry[slot * n + index];
                    }
                }
                assert_close(
                    &format!("gemv_bf16_batch[s={slots} k={k} n={n}]"),
                    &got,
                    &want,
                    1e-3,
                );
            }
        }
    });
}

#[test]
fn gemv_i8_batch_matches_the_cpu_reference() {
    with_gpu("gemv_i8_batch", |ctx, kernels| {
        // slots 1..=2 take the direct-L1 shader, 4..=8 the staged one.
        for slots in [1usize, 2, 4, 8] {
            for (k, n) in [(1024usize, 1024usize), (256, 768)] {
                let mut rng = Rng::new(0x18_6e17 ^ (slots as u64) << 24 ^ n as u64);
                let x = rng.values(slots * k);
                let w_f32 = rng.values(n * k);
                let bias = rng.values(n);
                let carry = rng.values(slots * n);
                let mut q_bytes = vec![0u8; n * k];
                let mut scales = vec![0.0f32; n];
                for row in 0..n {
                    let maxabs = w_f32[row * k..(row + 1) * k]
                        .iter()
                        .fold(0.0f32, |acc, v| acc.max(v.abs()));
                    let s = (maxabs / 127.0).max(1e-8);
                    scales[row] = s;
                    for col in 0..k {
                        let q = (w_f32[row * k + col] / s).round().clamp(-127.0, 127.0) as i8;
                        q_bytes[row * k + col] = q as u8;
                    }
                }
                let x_buf = ctx.upload_f32("x", &x);
                let w_buf = ctx.upload_bytes("w_i8", &q_bytes);
                let scale_buf = ctx.upload_f32("scales", &scales);
                let bias_buf = ctx.upload_f32("bias", &bias);
                let y_buf = ctx.upload_f32("y", &carry);
                let mut encoder = ctx.encoder("gemv_i8");
                kernels
                    .gemv_i8_batch(
                        ctx,
                        &mut encoder,
                        &Gemv {
                            scale: Some(&scale_buf),
                            slots,
                            k,
                            n,
                            x: &x_buf,
                            w: &w_buf,
                            bias: Some(&bias_buf),
                            y: &y_buf,
                            alpha: 1.0,
                            beta: 1.0,
                        },
                    )
                    .expect("gemv_i8 dispatch");
                ctx.submit(encoder).expect("submit");
                let got = ctx.read_f32(&y_buf, slots * n).expect("readback");
                let mut want = vec![0.0f32; slots * n];
                for slot in 0..slots {
                    for col in 0..n {
                        let mut acc = 0.0f32;
                        for t in 0..k {
                            acc += x[slot * k + t] * (q_bytes[col * k + t] as i8) as f32;
                        }
                        want[slot * n + col] =
                            acc * scales[col] + bias[col] + carry[slot * n + col];
                    }
                }
                assert_close(
                    &format!("gemv_i8_batch[s={slots} k={k} n={n}]"),
                    &got,
                    &want,
                    1e-3,
                );
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Norms and RoPE
// ---------------------------------------------------------------------------

#[test]
fn rms_norm_matches_the_cpu_reference() {
    with_gpu("rms_norm", |ctx, kernels| {
        for (rows, dim, eps) in [
            (17usize, 768usize, 2.441_406_3e-10f32),
            (375, 1280, 2.441_406_3e-10),
            (30, 256, 1e-5),
            (6, 1024, 1e-5),
        ] {
            let mut rng = Rng::new(0x1234 ^ rows as u64 ^ (dim as u64) << 8);
            let x = rng.values(rows * dim);
            let weight = rng.values(dim);
            let x_buf = ctx.upload_f32("x", &x);
            let weight_buf = ctx.upload_f32("weight", &weight);
            let out_buf = ctx.upload_f32("out", &vec![0.0f32; rows * dim]);
            let mut encoder = ctx.encoder("rms_norm");
            kernels
                .rms_norm(
                    ctx,
                    &mut encoder,
                    &RmsNorm {
                        rows,
                        dim,
                        eps,
                        x: &x_buf,
                        weight: &weight_buf,
                        out: &out_buf,
                    },
                )
                .expect("rms dispatch");
            ctx.submit(encoder).expect("submit");
            let got = ctx.read_f32(&out_buf, rows * dim).expect("readback");
            let mut want = x.clone();
            cpu_ops::rms_norm_rows(&mut want, rows, &weight, eps);
            assert_close(&format!("rms_norm[{rows}x{dim}]"), &got, &want, 1e-5);
        }
    });
}

/// `cos`/`sin` half tables, `[max_positions, head_dim/2]`, from the same
/// `theta^(-2i/head_dim)` recipe [`RopeTable`] uses (it keeps them private).
fn rope_halves(head_dim: usize, theta: f64, positions: usize) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|index| (1.0 / theta.powf((2 * index) as f64 / head_dim as f64)) as f32)
        .collect();
    let mut cos = Vec::with_capacity(positions * half);
    let mut sin = Vec::with_capacity(positions * half);
    for position in 0..positions {
        for freq in &inv_freq {
            let angle = position as f32 * freq;
            cos.push(angle.cos());
            sin.push(angle.sin());
        }
    }
    (cos, sin)
}

fn reference_qk(
    x: &[f32],
    weight: &[f32],
    heads: usize,
    head_dim: usize,
    rows: usize,
    eps: f32,
    rope: Option<(&RopeTable, usize)>,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * heads * head_dim];
    for row in 0..rows {
        for head in 0..heads {
            let base = (row * heads + head) * head_dim;
            let mut vector = x[base..base + head_dim].to_vec();
            cpu_ops::rms_norm_inplace(&mut vector, weight, eps);
            if let Some((table, offset)) = rope {
                table.apply_frame(&mut vector, 1, offset + row);
            }
            out[base..base + head_dim].copy_from_slice(&vector);
        }
    }
    out
}

#[test]
fn qk_norm_rope_matches_the_cpu_reference() {
    with_gpu("qk_norm_rope", |ctx, kernels| {
        for (heads, head_dim) in [(12usize, 96usize), (8, 128), (8, 160)] {
            let rows = 17usize;
            let positions = 128usize;
            let mut rng = Rng::new(0xcafe ^ head_dim as u64);
            let x = rng.values(rows * heads * head_dim);
            let weight = rng.values(head_dim);
            let (cos, sin) = rope_halves(head_dim, 10_000.0, positions);
            let x_buf = ctx.upload_f32("x", &x);
            let weight_buf = ctx.upload_f32("weight", &weight);
            let cos_buf = ctx.upload_f32("cos", &cos);
            let sin_buf = ctx.upload_f32("sin", &sin);
            let out_buf = ctx.upload_f32("out", &vec![0.0f32; rows * heads * head_dim]);
            let eps = 2.441_406_3e-10f32;

            let mut encoder = ctx.encoder("qk_norm_rope");
            kernels
                .qk_norm_rope(
                    ctx,
                    &mut encoder,
                    &QkNorm {
                        rows,
                        heads,
                        head_dim,
                        pos_offset: 3,
                        eps,
                        rope: true,
                        broadcast_position: false,
                        x_offset: 0,
                        out_offset: 0,
                        x: &x_buf,
                        weight: &weight_buf,
                        cos: &cos_buf,
                        sin: &sin_buf,
                        out: &out_buf,
                        cache: kernels.scratch(),
                        scatter: None,
                    },
                )
                .expect("qk dispatch");
            ctx.submit(encoder).expect("submit");
            let got = ctx
                .read_f32(&out_buf, rows * heads * head_dim)
                .expect("readback");
            let table = RopeTable::new(head_dim, 10_000.0, positions).expect("rope");
            let want = reference_qk(&x, &weight, heads, head_dim, rows, eps, Some((&table, 3)));
            assert_close(
                &format!("qk_norm_rope[heads={heads} dim={head_dim}]"),
                &got,
                &want,
                1e-5,
            );

            // Same kernel without RoPE, the decoder cross-attention Q/K path.
            let out2 = ctx.upload_f32("out2", &vec![0.0f32; rows * heads * head_dim]);
            let mut encoder = ctx.encoder("qk_norm_only");
            kernels
                .qk_norm_only(
                    ctx,
                    &mut encoder,
                    &QkNorm {
                        rows,
                        heads,
                        head_dim,
                        pos_offset: 0,
                        eps,
                        rope: false,
                        broadcast_position: false,
                        x_offset: 0,
                        out_offset: 0,
                        x: &x_buf,
                        weight: &weight_buf,
                        cos: &cos_buf,
                        sin: &sin_buf,
                        out: &out2,
                        cache: kernels.scratch(),
                        scatter: None,
                    },
                )
                .expect("qk dispatch");
            ctx.submit(encoder).expect("submit");
            let got = ctx
                .read_f32(&out2, rows * heads * head_dim)
                .expect("readback");
            let want = reference_qk(&x, &weight, heads, head_dim, rows, eps, None);
            assert_close(
                &format!("qk_norm_only[heads={heads} dim={head_dim}]"),
                &got,
                &want,
                1e-5,
            );

            // Scatter straight into a KV cache lane, then read it back.
            let kv_heads = 4usize;
            let max_len = 64usize;
            let lanes = 2usize;
            let scatter_rows = 6usize;
            let kx = rng.values(scatter_rows * kv_heads * head_dim);
            let kx_buf = ctx.upload_f32("kx", &kx);
            let cache = ctx.upload_f32(
                "cache",
                &vec![0.0f32; lanes * max_len * kv_heads * head_dim],
            );
            let cache_pos = 5usize;
            let mut encoder = ctx.encoder("qk_scatter");
            kernels
                .qk_norm_rope(
                    ctx,
                    &mut encoder,
                    &QkNorm {
                        rows: scatter_rows,
                        heads: kv_heads,
                        head_dim,
                        pos_offset: cache_pos,
                        eps,
                        rope: true,
                        broadcast_position: false,
                        x_offset: 0,
                        out_offset: 0,
                        x: &kx_buf,
                        weight: &weight_buf,
                        cos: &cos_buf,
                        sin: &sin_buf,
                        out: kernels.scratch(),
                        cache: &cache,
                        scatter: Some(Scatter {
                            lane: 1,
                            cache_pos,
                            max_len,
                            kv_heads,
                            per_row: false,
                        }),
                    },
                )
                .expect("qk dispatch");
            ctx.submit(encoder).expect("submit");
            let got = ctx
                .read_f32(&cache, lanes * max_len * kv_heads * head_dim)
                .expect("readback");
            let want = reference_qk(
                &kx,
                &weight,
                kv_heads,
                head_dim,
                scatter_rows,
                eps,
                Some((&table, cache_pos)),
            );
            let mut expected = vec![0.0f32; lanes * max_len * kv_heads * head_dim];
            for row in 0..scatter_rows {
                for head in 0..kv_heads {
                    let src = (row * kv_heads + head) * head_dim;
                    let dst = ((max_len + cache_pos + row) * kv_heads + head) * head_dim;
                    expected[dst..dst + head_dim].copy_from_slice(&want[src..src + head_dim]);
                }
            }
            assert_close(
                &format!("qk_norm_rope scatter[dim={head_dim}]"),
                &got,
                &expected,
                1e-5,
            );
        }
    });
}

// ---------------------------------------------------------------------------
// Attention
// ---------------------------------------------------------------------------

/// A GQA-aware transcription of [`cpu_ops::attention`] over per-lane KV caches.
///
/// Keys and values are `[lanes, kv_heads, kv_len, head_dim]`; `lane_of_slot`
/// maps a query slot to its KV lane, which is exactly what `slot_map` does on
/// the GPU. `mha_matches_cpu_attention` proves this helper agrees with the
/// repository's own reference for `kv_heads == heads`.
#[allow(clippy::too_many_arguments)]
fn reference_attention(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    slots: usize,
    q_len: usize,
    heads: usize,
    kv_heads: usize,
    kv_len: usize,
    kv_valid: usize,
    head_dim: usize,
    scale: f32,
    causal: bool,
    pos_offset: usize,
    lane_of_slot: &[usize],
) -> Vec<f32> {
    let groups = heads / kv_heads;
    let mut out = vec![0.0f32; slots * q_len * heads * head_dim];
    for (slot, &lane) in lane_of_slot.iter().enumerate().take(slots) {
        for q_index in 0..q_len {
            let limit = if causal {
                (pos_offset + q_index + 1).min(kv_len)
            } else {
                kv_len
            }
            .min(kv_valid);
            for head in 0..heads {
                let kv_head = head / groups;
                let q_base = ((slot * q_len + q_index) * heads + head) * head_dim;
                let mut scores = vec![0.0f32; limit];
                for (index, score) in scores.iter_mut().enumerate() {
                    let k_base = ((lane * kv_heads + kv_head) * kv_len + index) * head_dim;
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += query[q_base + d] * key[k_base + d];
                    }
                    *score = dot * scale;
                }
                cpu_ops::softmax_inplace(&mut scores);
                for (index, weight) in scores.iter().enumerate() {
                    if *weight == 0.0 {
                        continue;
                    }
                    let v_base = ((lane * kv_heads + kv_head) * kv_len + index) * head_dim;
                    for d in 0..head_dim {
                        out[q_base + d] += weight * value[v_base + d];
                    }
                }
            }
        }
    }
    out
}

#[test]
fn mha_matches_cpu_attention() {
    let mut rng = Rng::new(9);
    let (queries, keys, heads, head_dim) = (5usize, 11usize, 3usize, 16usize);
    let query = rng.values(queries * heads * head_dim);
    let key = rng.values(heads * keys * head_dim);
    let value = rng.values(heads * keys * head_dim);
    let scale = 0.25;
    for causal in [false, true] {
        let mut reference = vec![0.0f32; queries * heads * head_dim];
        let mask: Vec<bool> = (0..keys).map(|index| index < 9).collect();
        cpu_ops::attention(
            &query,
            &key,
            &value,
            queries,
            keys,
            heads,
            head_dim,
            scale,
            causal,
            2,
            Some(&mask),
            &mut reference,
        );
        let mine = reference_attention(
            &query,
            &key,
            &value,
            1,
            queries,
            heads,
            heads,
            keys,
            9,
            head_dim,
            scale,
            causal,
            2,
            &[0],
        );
        assert_close(
            &format!("cpu attention agrees (causal={causal})"),
            &mine,
            &reference,
            1e-6,
        );
    }
}

#[test]
fn encoder_attn_matches_the_cpu_reference() {
    with_gpu("encoder_attn", |ctx, kernels| {
        for (heads, head_dim) in [(8usize, 96usize), (8, 160)] {
            for frames in [17usize, 129, 375] {
                for valid in [frames - 7, frames] {
                    let mut rng = Rng::new(0xacdc ^ frames as u64 ^ head_dim as u64 ^ valid as u64);
                    let q = rng.values(frames * heads * head_dim);
                    // `[keys, kv_heads, head_dim]` arena, one lane.
                    let k_arena = rng.values(frames * heads * head_dim);
                    let v_arena = rng.values(frames * heads * head_dim);
                    // The CPU reference wants `[heads, keys, head_dim]`.
                    let to_cpu = |arena: &[f32]| {
                        let mut out = vec![0.0f32; heads * frames * head_dim];
                        for index in 0..frames {
                            for head in 0..heads {
                                for d in 0..head_dim {
                                    out[(head * frames + index) * head_dim + d] =
                                        arena[(index * heads + head) * head_dim + d];
                                }
                            }
                        }
                        out
                    };
                    let key = to_cpu(&k_arena);
                    let value = to_cpu(&v_arena);

                    let q_buf = ctx.upload_f32("q", &q);
                    let k_buf = ctx.upload_f32("k", &k_arena);
                    let v_buf = ctx.upload_f32("v", &v_arena);
                    let map_buf = ctx.upload_bytes("map", bytemuck::cast_slice(&[0u32]));
                    let out_buf = ctx.upload_f32("out", &vec![0.0f32; frames * heads * head_dim]);
                    let scale = 1.0 / (head_dim as f32).sqrt();

                    let mut encoder = ctx.encoder("encoder_attn");
                    kernels
                        .encoder_attn(
                            ctx,
                            &mut encoder,
                            &Attention {
                                slots: 1,
                                q_len: frames,
                                heads,
                                kv_heads: heads,
                                head_dim,
                                kv_len: frames,
                                kv_alloc: frames,
                                kv_valid: valid,
                                kv_valid_per_lane: None,
                                pos_offset: 0,
                                q_offset: 0,
                                kv_offset: 0,
                                scale,
                                causal: false,
                                q: &q_buf,
                                k: &k_buf,
                                v: &v_buf,
                                kv_packed: false,
                                finished: None,
                                slot_map: &map_buf,
                                out: &out_buf,
                            },
                        )
                        .expect("attn dispatch");
                    ctx.submit(encoder).expect("submit");
                    let got = ctx
                        .read_f32(&out_buf, frames * heads * head_dim)
                        .expect("readback");

                    let mut want = vec![0.0f32; frames * heads * head_dim];
                    let mask: Vec<bool> = (0..frames).map(|index| index < valid).collect();
                    cpu_ops::attention(
                        &q,
                        &key,
                        &value,
                        frames,
                        frames,
                        heads,
                        head_dim,
                        scale,
                        false,
                        0,
                        Some(&mask),
                        &mut want,
                    );
                    assert_close(
                        &format!(
                            "encoder_attn[heads={heads} dim={head_dim} t={frames} valid={valid}]"
                        ),
                        &got,
                        &want,
                        1e-4,
                    );
                }
            }
        }
    });
}

#[test]
fn flash_attn_matches_the_cpu_reference() {
    with_gpu("flash_attn", |ctx, kernels| {
        for (frames, heads, head_dim) in [
            (1usize, 8usize, 96usize),
            (2, 2, 96),
            (7, 4, 96),
            (17, 2, 96),
            (33, 8, 96),
            (188, 2, 96),
            (9, 2, 160),
            (33, 2, 160),
            (7, 4, 64),
        ] {
            let mut rng = Rng::new(0xf1a5 ^ (frames as u64) << 8 ^ head_dim as u64);
            let hidden = heads * head_dim;
            let q = rng.values(frames * hidden);
            let k = rng.values(frames * hidden);
            let v = rng.values(frames * hidden);
            // The packed `qkv` layout the encoder produces.
            let mut qkv = vec![0.0f32; frames * 3 * hidden];
            for row in 0..frames {
                let dst = row * 3 * hidden;
                qkv[dst..dst + hidden].copy_from_slice(&q[row * hidden..(row + 1) * hidden]);
                qkv[dst + hidden..dst + 2 * hidden]
                    .copy_from_slice(&k[row * hidden..(row + 1) * hidden]);
                qkv[dst + 2 * hidden..dst + 3 * hidden]
                    .copy_from_slice(&v[row * hidden..(row + 1) * hidden]);
            }
            let qkv_buf = ctx.upload_f32("flash-qkv", &qkv);
            let out_buf = ctx.upload_f32("flash-out", &vec![0.0f32; frames * hidden]);
            let spans =
                ctx.upload_bytes("flash-spans", bytemuck::cast_slice(&[0u32, frames as u32]));
            let scale = (head_dim as f32).powf(-0.5);
            // No tile fitting this adapter is a supported configuration: the
            // encoder then keeps its streaming attention. A 32 KiB Apple GPU
            // has no `smem` tile for `head_dim = 160`, for instance.
            let Some(tile) = ctx.flash_tile(head_dim) else {
                eprintln!(
                    "flash_attn[d={head_dim}]: no tile fits this adapter's \
                     {} B of workgroup storage; skipped",
                    ctx.limits().max_compute_workgroup_storage_size
                );
                continue;
            };
            let mut encoder = ctx.encoder("flash_attn");
            kernels
                .flash_attn(
                    ctx,
                    &mut encoder,
                    &FlashAttn {
                        tile,
                        hidden,
                        heads,
                        head_dim,
                        frames,
                        chunks: 1,
                        scale,
                        qkv: &qkv_buf,
                        spans: &spans,
                        out: &out_buf,
                    },
                )
                .expect("flash dispatch");
            ctx.submit(encoder).expect("submit");
            let got = ctx.read_f32(&out_buf, frames * hidden).expect("readback");
            // `reference_attention` takes the query row-major (`[row][head][dim]`,
            // the same layout as `out`) but indexes its key/value arena head-major
            // (`[head][row][dim]`), so only `k`/`v` are transposed here.
            let transposed = |x: &[f32]| -> Vec<f32> {
                let mut out = vec![0.0f32; x.len()];
                for row in 0..frames {
                    for head in 0..heads {
                        let src = (row * heads + head) * head_dim;
                        let dst = (head * frames + row) * head_dim;
                        out[dst..dst + head_dim].copy_from_slice(&x[src..src + head_dim]);
                    }
                }
                out
            };
            let want = reference_attention(
                &q,
                &transposed(&k),
                &transposed(&v),
                1,
                frames,
                heads,
                heads,
                frames,
                frames,
                head_dim,
                scale,
                false,
                0,
                &[0],
            );
            let mut worst = (0.0f32, 0usize);
            let mut bad_rows = 0usize;
            for row in 0..frames {
                let mut row_bad = false;
                for head in 0..heads {
                    for d in 0..head_dim {
                        let index = (row * heads + head) * head_dim + d;
                        let diff = (got[index] - want[index]).abs();
                        if diff > 2e-4 {
                            row_bad = true;
                        }
                        if diff > worst.0 {
                            worst = (diff, index);
                        }
                    }
                }
                if row_bad {
                    bad_rows += 1;
                }
            }
            let head0: f32 = (0..frames)
                .flat_map(|row| (0..head_dim).map(move |d| (row, d)))
                .map(|(row, d)| {
                    (got[row * heads * head_dim + d] - want[row * heads * head_dim + d]).abs()
                })
                .fold(0.0, f32::max);
            eprintln!("flash head0 worst {head0:.3e}");
            eprintln!(
                "flash f={frames} h={heads} d={head_dim}: worst {:.3e} at row {} head {} dim {} ({bad_rows} bad rows)",
                worst.0,
                worst.1 / (heads * head_dim),
                (worst.1 % (heads * head_dim)) / head_dim,
                worst.1 % head_dim
            );
            assert_close(
                &format!("flash_attn[f={frames} h={heads} d={head_dim}]"),
                &got,
                &want,
                2e-4,
            );
        }
    });
}

#[test]
fn decoder_self_attn_prefill_and_decode_match_the_cpu_reference() {
    with_gpu("decoder_self_attn", |ctx, kernels| {
        let (slots, heads, kv_heads, head_dim, max_len) =
            (4usize, 8usize, 4usize, 128usize, 40usize);
        let lanes = slots;
        let mut rng = Rng::new(0xdec0);
        let cache_k = rng.values(lanes * kv_heads * max_len * head_dim);
        let cache_v = rng.values(lanes * kv_heads * max_len * head_dim);
        // GPU layout is `[lanes, max_len, kv_heads, head_dim]`.
        let to_arena = |cpu: &[f32]| {
            let mut out = vec![0.0f32; lanes * max_len * kv_heads * head_dim];
            for lane in 0..lanes {
                for kv_head in 0..kv_heads {
                    for position in 0..max_len {
                        for d in 0..head_dim {
                            let src =
                                ((lane * kv_heads + kv_head) * max_len + position) * head_dim + d;
                            let dst =
                                ((lane * max_len + position) * kv_heads + kv_head) * head_dim + d;
                            out[dst] = cpu[src];
                        }
                    }
                }
            }
            out
        };
        let k_buf = ctx.upload_f32("k", &to_arena(&cache_k));
        let v_buf = ctx.upload_f32("v", &to_arena(&cache_v));
        let map_buf = ctx.upload_bytes("map", bytemuck::cast_slice(&[0u32, 1, 2, 3]));
        let scale = 1.0 / (head_dim as f32).sqrt();
        let lane_of_slot: Vec<usize> = (0..slots).collect();

        // Prefill: six query rows at positions 0..=5.
        let prefill = 6usize;
        let q = rng.values(slots * prefill * heads * head_dim);
        let q_buf = ctx.upload_f32("q", &q);
        let out_buf = ctx.upload_f32("out", &vec![0.0f32; slots * prefill * heads * head_dim]);
        let mut encoder = ctx.encoder("decoder_self_prefill");
        kernels
            .decoder_self_attn(
                ctx,
                &mut encoder,
                &Attention {
                    slots,
                    q_len: prefill,
                    heads,
                    kv_heads,
                    head_dim,
                    kv_len: prefill,
                    kv_alloc: max_len,
                    kv_valid: prefill,
                    kv_valid_per_lane: None,
                    pos_offset: 0,
                    q_offset: 0,
                    kv_offset: 0,
                    scale,
                    causal: true,
                    q: &q_buf,
                    k: &k_buf,
                    v: &v_buf,
                    kv_packed: false,
                    finished: None,
                    slot_map: &map_buf,
                    out: &out_buf,
                },
            )
            .expect("attn dispatch");
        ctx.submit(encoder).expect("submit");
        let got = ctx
            .read_f32(&out_buf, slots * prefill * heads * head_dim)
            .expect("readback");
        let want = reference_attention(
            &q,
            &cache_k,
            &cache_v,
            slots,
            prefill,
            heads,
            kv_heads,
            max_len,
            prefill,
            head_dim,
            scale,
            true,
            0,
            &lane_of_slot,
        );
        assert_close("decoder_self_attn prefill", &got, &want, 1e-4);

        // Incremental decode: one row per step, positions 6..30.
        for position in prefill..30 {
            let q = rng.values(slots * heads * head_dim);
            let q_buf = ctx.upload_f32("q", &q);
            let out_buf = ctx.upload_f32("out", &vec![0.0f32; slots * heads * head_dim]);
            let mut encoder = ctx.encoder("decoder_self_step");
            kernels
                .decoder_self_attn(
                    ctx,
                    &mut encoder,
                    &Attention {
                        slots,
                        q_len: 1,
                        heads,
                        kv_heads,
                        head_dim,
                        kv_len: position + 1,
                        kv_alloc: max_len,
                        kv_valid: position + 1,
                        kv_valid_per_lane: None,
                        pos_offset: position,
                        q_offset: 0,
                        kv_offset: 0,
                        scale,
                        causal: true,
                        q: &q_buf,
                        k: &k_buf,
                        v: &v_buf,
                        kv_packed: false,
                        finished: None,
                        slot_map: &map_buf,
                        out: &out_buf,
                    },
                )
                .expect("attn dispatch");
            ctx.submit(encoder).expect("submit");
            let got = ctx
                .read_f32(&out_buf, slots * heads * head_dim)
                .expect("readback");
            let want = reference_attention(
                &q,
                &cache_k,
                &cache_v,
                slots,
                1,
                heads,
                kv_heads,
                max_len,
                position + 1,
                head_dim,
                scale,
                true,
                position,
                &lane_of_slot,
            );
            assert_close(
                &format!("decoder_self_attn step@{position}"),
                &got,
                &want,
                1e-4,
            );
        }
    });
}

#[test]
fn decoder_cross_attn_shares_a_source_cache_between_beams() {
    with_gpu("decoder_cross_attn", |ctx, kernels| {
        let (slots, heads, kv_heads, head_dim) = (4usize, 8usize, 4usize, 128usize);
        let src_len = 123usize;
        let valid = 111usize;
        let mut rng = Rng::new(0xc0de);
        // One source lane, four beams reading it through `slot_map`.
        let cache_k = rng.values(kv_heads * src_len * head_dim);
        let cache_v = rng.values(kv_heads * src_len * head_dim);
        let to_arena = |cpu: &[f32]| {
            let mut out = vec![0.0f32; src_len * kv_heads * head_dim];
            for kv_head in 0..kv_heads {
                for position in 0..src_len {
                    for d in 0..head_dim {
                        let src = (kv_head * src_len + position) * head_dim + d;
                        let dst = (position * kv_heads + kv_head) * head_dim + d;
                        out[dst] = cpu[src];
                    }
                }
            }
            out
        };
        let k_buf = ctx.upload_f32("k", &to_arena(&cache_k));
        let v_buf = ctx.upload_f32("v", &to_arena(&cache_v));
        let map_buf = ctx.upload_bytes("map", bytemuck::cast_slice(&[0u32, 0, 0, 0]));
        let q_len = 3usize;
        let q = rng.values(slots * q_len * heads * head_dim);
        let q_buf = ctx.upload_f32("q", &q);
        let out_buf = ctx.upload_f32("out", &vec![0.0f32; slots * q_len * heads * head_dim]);
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut encoder = ctx.encoder("decoder_cross_attn");
        kernels
            .decoder_cross_attn(
                ctx,
                &mut encoder,
                &Attention {
                    slots,
                    q_len,
                    heads,
                    kv_heads,
                    head_dim,
                    kv_len: src_len,
                    kv_alloc: src_len,
                    kv_valid: valid,
                    kv_valid_per_lane: None,
                    pos_offset: 0,
                    q_offset: 0,
                    kv_offset: 0,
                    scale,
                    causal: false,
                    q: &q_buf,
                    k: &k_buf,
                    v: &v_buf,
                    kv_packed: false,
                    finished: None,
                    slot_map: &map_buf,
                    out: &out_buf,
                },
            )
            .expect("attn dispatch");
        ctx.submit(encoder).expect("submit");
        let got = ctx
            .read_f32(&out_buf, slots * q_len * heads * head_dim)
            .expect("readback");
        let want = reference_attention(
            &q,
            &cache_k,
            &cache_v,
            slots,
            q_len,
            heads,
            kv_heads,
            src_len,
            valid,
            head_dim,
            scale,
            false,
            0,
            &[0, 0, 0, 0],
        );
        assert_close("decoder_cross_attn", &got, &want, 1e-4);
    });
}

// ---------------------------------------------------------------------------
// Subsampler
// ---------------------------------------------------------------------------

/// Runs one subsampler stage on the CPU: conv, zero masked frames, activation.
fn cpu_subsampler_stage(
    conv: &Conv2d,
    x: &[f32],
    time: usize,
    freq: usize,
    valid: usize,
    silu: bool,
) -> (Vec<f32>, usize, usize) {
    let mut y = conv.forward(x, time, freq);
    let (tout, fout) = conv.output_shape(time, freq);
    let out_channels = conv.out_channels();
    let valid = conv.output_shape(valid, 1).0;
    for frame in valid.min(tout)..tout {
        y[frame * out_channels * fout..(frame + 1) * out_channels * fout].fill(0.0);
    }
    if silu {
        for value in y.iter_mut() {
            *value = cpu_ops::silu(*value);
        }
    }
    (y, tout, fout)
}

/// `[time, channel, freq]` (the CPU reference's layout) -> `[time, freq, channel]`
/// (the layout the GPU subsampler keeps, so its pointwise stage is a GEMM).
fn to_channel_innermost(values: &[f32], time: usize, channels: usize, freq: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; values.len()];
    for t in 0..time {
        for c in 0..channels {
            for f in 0..freq {
                out[(t * freq + f) * channels + c] = values[(t * channels + c) * freq + f];
            }
        }
    }
    out
}

/// A checkpoint weight as packed BF16 (`u32` pairs). Both staging paths the GPU
/// takes store the dense weights this way, so the kernel test feeds the same
/// representation.
fn pack_bf16(values: &[f32]) -> Vec<u8> {
    let packed: Vec<u16> = values
        .iter()
        .map(|value| half::bf16::from_f32(*value).to_bits())
        .collect();
    bytemuck::cast_slice(&packed).to_vec()
}

#[test]
fn subsampler_convs_and_flatten_match_the_cpu_reference() {
    with_gpu("subsampler", |ctx, kernels| {
        let (time, freq) = (41usize, 128usize);
        let channels = 32usize;
        let kernel = 3usize;
        let stride = 2usize;
        let padding = 1usize;
        let valid = 33usize;
        let mut rng = Rng::new(0x5ab);
        let features = rng.values(time * freq);

        let input_w = rng.values(channels * kernel * kernel);
        let input_b = rng.values(channels);
        let dw_w = rng.values(channels * kernel * kernel);
        let dw_b = rng.values(channels);
        // The pointwise stage runs as a GEMM over packed BF16 weights (which is
        // how the loader stages every dense projection), so round the reference
        // weights to BF16 as well: then the only difference left to measure is
        // accumulation order, not weight quantisation.
        let pw_w: Vec<f32> = rng
            .values(channels * channels)
            .into_iter()
            .map(|value| f32::from(half::bf16::from_f32(value)))
            .collect();
        let pw_b = rng.values(channels);

        let store = store_of(&[
            (
                "l0.weight",
                input_w.clone(),
                vec![channels, 1, kernel, kernel],
            ),
            ("l0.bias", input_b.clone(), vec![channels]),
            ("l1.weight", dw_w.clone(), vec![channels, 1, kernel, kernel]),
            ("l1.bias", dw_b.clone(), vec![channels]),
            ("l2.weight", pw_w.clone(), vec![channels, channels, 1, 1]),
            ("l2.bias", pw_b.clone(), vec![channels]),
        ]);
        let input_conv = Conv2d::from_store(&store, "l0.weight", 1, stride, padding).expect("l0");
        let dw_conv =
            Conv2d::from_store(&store, "l1.weight", channels, stride, padding).expect("l1");
        let pw_conv = Conv2d::from_store(&store, "l2.weight", 1, 1, 0).expect("l2");

        // Masked input: frames at or past `valid` are zero, like the reference.
        let mut masked = features.clone();
        for frame in valid..time {
            masked[frame * freq..(frame + 1) * freq].fill(0.0);
        }
        let x_buf = ctx.upload_f32("x", &masked);
        let w0 = ctx.upload_f32("w0", &input_w);
        let b0 = ctx.upload_f32("b0", &input_b);
        let w1 = ctx.upload_f32("w1", &dw_w);
        let b1 = ctx.upload_f32("b1", &dw_b);
        let b2 = ctx.upload_f32("b2", &pw_b);

        let t0 = SubsamplerConv {
            time,
            freq,
            in_ch: 1,
            out_ch: channels,
            kernel,
            stride,
            padding,
            groups: 1,
            valid,
            silu: true,
            x: &x_buf,
            weight: &w0,
            bias: Some(&b0),
            out: &x_buf,
        };
        let (tout0, fout0) = (t0.tout(), t0.fout());
        let y0 = ctx.upload_f32("y0", &vec![0.0f32; tout0 * channels * fout0]);
        let mut encoder = ctx.encoder("subsampler_conv0");
        kernels
            .subsampler_conv2d(ctx, &mut encoder, &SubsamplerConv { out: &y0, ..t0 })
            .expect("conv0");
        ctx.submit(encoder).expect("submit");
        let got0 = ctx
            .read_f32(&y0, tout0 * channels * fout0)
            .expect("readback");
        let (want0, tout_cpu, fout_cpu) =
            cpu_subsampler_stage(&input_conv, &masked, time, freq, valid, true);
        assert_eq!((tout0, fout0), (tout_cpu, fout_cpu));
        let want0_cf = to_channel_innermost(&want0, tout0, channels, fout0);
        assert_close("subsampler conv0 + silu", &got0, &want0_cf, 1e-4);

        // Depthwise, using the CPU's per-stage masked output as its input.
        let valid0 = (valid + 2 * padding).saturating_sub(kernel) / stride + 1;
        let y1 = ctx.upload_f32("y1", &vec![0.0f32; tout0 * channels * fout0]);
        let mut encoder = ctx.encoder("subsampler_dw");
        kernels
            .subsampler_dw_conv2d(
                ctx,
                &mut encoder,
                &SubsamplerConv {
                    time: tout0,
                    freq: fout0,
                    in_ch: channels,
                    out_ch: channels,
                    kernel,
                    stride,
                    padding,
                    groups: channels,
                    valid: valid0,
                    silu: true,
                    x: &y0,
                    weight: &w1,
                    bias: Some(&b1),
                    out: &y1,
                },
            )
            .expect("dw");
        ctx.submit(encoder).expect("submit");
        let (tout1, fout1) = dw_conv.output_shape(tout0, fout0);
        let got1 = ctx
            .read_f32(&y1, tout1 * channels * fout1)
            .expect("readback");
        let (want1, _, _) = cpu_subsampler_stage(&dw_conv, &want0, tout0, fout0, valid0, true);
        let want1_cf = to_channel_innermost(&want1, tout1, channels, fout1);
        assert_close("subsampler depthwise + silu", &got1, &want1_cf, 1e-4);

        // The pointwise stage is one SiLU-fused GEMM over `[time * freq, in]`.
        let valid1 = (valid0 + 2 * padding).saturating_sub(kernel) / stride + 1;
        let y2 = ctx.upload_f32("y2", &vec![0.0f32; tout1 * channels * fout1]);
        let pw_packed = ctx.upload_bytes("pw_packed", &pack_bf16(&pw_w));
        let mut encoder = ctx.encoder("subsampler_pw");
        kernels
            .gemm_bf16_silu(
                ctx,
                &mut encoder,
                &Gemm {
                    scale: None,
                    m: tout1 * fout1,
                    n: channels,
                    k: channels,
                    a: &y1,
                    w: &pw_packed,
                    bias: Some(&b2),
                    c: &y2,
                    alpha: 1.0,
                    beta: 0.0,
                    a_offset: 0,
                    c_offset: 0,
                },
            )
            .expect("pw");
        kernels
            .mask_zero_rows(ctx, &mut encoder, tout1, valid1, channels * fout1, &y2)
            .expect("pw mask");
        ctx.submit(encoder).expect("submit");
        let got2 = ctx
            .read_f32(&y2, tout1 * channels * fout1)
            .expect("readback");
        let (want2, _, _) = cpu_subsampler_stage(&pw_conv, &want1, tout1, fout1, valid1, true);
        let want2_cf = to_channel_innermost(&want2, tout1, channels, fout1);
        assert_close("subsampler pointwise + silu", &got2, &want2_cf, 1e-4);

        // Flatten `[T', C, F'] -> [T', C * F']` is a copy of the same bytes.
        let flat = ctx.upload_f32("flat", &vec![0.0f32; tout1 * channels * fout1]);
        let mut encoder = ctx.encoder("subsampler_flatten");
        kernels
            .subsampler_flatten(ctx, &mut encoder, tout1 * channels * fout1, &y2, &flat)
            .expect("flatten");
        ctx.submit(encoder).expect("submit");
        let got = ctx
            .read_f32(&flat, tout1 * channels * fout1)
            .expect("readback");
        assert_close("subsampler flatten", &got, &got2, 0.0);
    });
}

// ---------------------------------------------------------------------------
// Conformer convolution module
// ---------------------------------------------------------------------------

#[test]
fn glu_mask_and_depthwise_conv1d_match_the_cpu_reference() {
    with_gpu("conv_module", |ctx, kernels| {
        for channels in [768usize, 1280] {
            let frames = 23usize;
            let valid = 20usize;
            let kernel = 9usize;
            let mut rng = Rng::new(0x91u64 ^ channels as u64);
            let x = rng.values(frames * 2 * channels);
            let x_buf = ctx.upload_f32("x", &x);
            let glu_buf = ctx.upload_f32("glu", &vec![0.0f32; frames * channels]);
            let mut encoder = ctx.encoder("glu_mask");
            kernels
                .glu_mask(
                    ctx,
                    &mut encoder,
                    &GluMask {
                        frames,
                        hidden: channels,
                        valid,
                        frame_offset: 0,
                        x: &x_buf,
                        out: &glu_buf,
                        spans: None,
                    },
                )
                .expect("glu");
            ctx.submit(encoder).expect("submit");
            let got = ctx.read_f32(&glu_buf, frames * channels).expect("readback");
            let mut want = vec![0.0f32; frames * channels];
            for frame in 0..frames {
                if frame >= valid {
                    continue;
                }
                for channel in 0..channels {
                    let first = x[frame * 2 * channels + channel];
                    let second = x[frame * 2 * channels + channels + channel];
                    want[frame * channels + channel] = first * cpu_ops::sigmoid(second);
                }
            }
            assert_close(&format!("glu_mask[H={channels}]"), &got, &want, 1e-4);

            // Folded depthwise conv: `[C, 1, k]` for the CPU, `[k, C]` for the GPU.
            let raw_w = rng.values(channels * kernel);
            let bias = rng.values(channels);
            let mut folded = vec![0.0f32; kernel * channels];
            for channel in 0..channels {
                for tap in 0..kernel {
                    folded[tap * channels + channel] = raw_w[channel * kernel + tap];
                }
            }
            let dw =
                CpuDepthwiseConv1d::new(&raw_w, &[channels, 1, kernel], &bias, kernel, kernel / 2)
                    .expect("depthwise");
            let mut dw_want = dw.forward(&want, frames);
            for value in dw_want.iter_mut() {
                *value = cpu_ops::silu(*value);
            }
            let folded_buf = ctx.upload_f32("folded", &folded);
            let bias_buf = ctx.upload_f32("bias", &bias);
            let dw_buf = ctx.upload_f32("dw", &vec![0.0f32; frames * channels]);
            let mut encoder = ctx.encoder("dw_conv1d");
            kernels
                .depthwise_conv1d_silu(
                    ctx,
                    &mut encoder,
                    &DepthwiseConv1d {
                        frames,
                        channels,
                        kernel,
                        padding: kernel / 2,
                        frame_offset: 0,
                        x: &glu_buf,
                        weight: &folded_buf,
                        bias: &bias_buf,
                        out: &dw_buf,
                        spans: None,
                    },
                )
                .expect("dw");
            ctx.submit(encoder).expect("submit");
            let got = ctx.read_f32(&dw_buf, frames * channels).expect("readback");
            assert_close(
                &format!("depthwise_conv1d_silu[H={channels}]"),
                &got,
                &dw_want,
                1e-4,
            );
        }
    });
}

// ---------------------------------------------------------------------------
// Elementwise and utility kernels
// ---------------------------------------------------------------------------

#[test]
fn swiglu_and_residual_add_match_the_cpu_reference() {
    with_gpu("swiglu", |ctx, kernels| {
        let (rows, width) = (17usize, 3840usize);
        let mut rng = Rng::new(0x5177);
        let gate = rng.values(rows * width);
        let up = rng.values(rows * width);
        let gate_buf = ctx.upload_f32("gate", &gate);
        let up_buf = ctx.upload_f32("up", &up);
        let out_buf = ctx.upload_f32("out", &vec![0.0f32; rows * width]);
        let mut want = vec![0.0f32; rows * width];
        for index in 0..rows * width {
            want[index] = cpu_ops::silu(gate[index]) * up[index];
        }
        let mut encoder = ctx.encoder("swiglu");
        kernels
            .swiglu(
                ctx,
                &mut encoder,
                &Swiglu {
                    rows,
                    width,
                    concatenated: false,
                    gate: &gate_buf,
                    up: &up_buf,
                    out: &out_buf,
                },
            )
            .expect("swiglu");
        ctx.submit(encoder).expect("submit");
        let got = ctx.read_f32(&out_buf, rows * width).expect("readback");
        assert_close("swiglu split", &got, &want, 1e-6);

        // Concatenated `[rows, 2 * width]` layout.
        let mut concat = vec![0.0f32; rows * 2 * width];
        for row in 0..rows {
            concat[row * 2 * width..row * 2 * width + width]
                .copy_from_slice(&gate[row * width..(row + 1) * width]);
            concat[row * 2 * width + width..(row + 1) * 2 * width]
                .copy_from_slice(&up[row * width..(row + 1) * width]);
        }
        let concat_buf = ctx.upload_f32("concat", &concat);
        let out2 = ctx.upload_f32("out2", &vec![0.0f32; rows * width]);
        let mut encoder = ctx.encoder("swiglu_concat");
        kernels
            .swiglu(
                ctx,
                &mut encoder,
                &Swiglu {
                    rows,
                    width,
                    concatenated: true,
                    gate: &concat_buf,
                    up: &gate_buf,
                    out: &out2,
                },
            )
            .expect("swiglu");
        ctx.submit(encoder).expect("submit");
        let got = ctx.read_f32(&out2, rows * width).expect("readback");
        assert_close("swiglu concatenated", &got, &want, 1e-6);

        // `dst += 0.5 * src`.
        let src = rng.values(rows * width);
        let dst = rng.values(rows * width);
        let src_buf = ctx.upload_f32("src", &src);
        let dst_buf = ctx.upload_f32("dst", &dst);
        let mut encoder = ctx.encoder("residual_add");
        kernels
            .residual_add(
                ctx,
                &mut encoder,
                &ResidualAdd {
                    count: rows * width,
                    scale: 0.5,
                    src: &src_buf,
                    dst: &dst_buf,
                },
            )
            .expect("add");
        ctx.submit(encoder).expect("submit");
        let got = ctx.read_f32(&dst_buf, rows * width).expect("readback");
        let want: Vec<f32> = dst.iter().zip(&src).map(|(d, s)| d + 0.5 * s).collect();
        assert_close("residual_add", &got, &want, 1e-6);
    });
}

#[test]
fn embed_lookup_argmax_and_kv_reorder_match_the_cpu_reference() {
    with_gpu("utility", |ctx, kernels| {
        // Embedding gather, packed BF16.
        let (vocab, dim, rows) = (128usize, 64usize, 9usize);
        let mut rng = Rng::new(0xe3b);
        let table = Bf16::random(&mut rng, vocab, dim);
        let ids: Vec<u32> = (0..rows)
            .map(|_| (rng.next_u64() % vocab as u64) as u32)
            .collect();
        let ids_u32 = bytemuck::cast_slice(&ids).to_vec();
        let ids_buf = ctx.upload_bytes("ids", &ids_u32);
        let table_buf = ctx.upload_bytes("table", &table.words);
        let out_buf = ctx.upload_f32("out", &vec![0.0f32; rows * dim]);
        let mut encoder = ctx.encoder("embed_lookup");
        kernels
            .embed_lookup(
                ctx,
                &mut encoder,
                &EmbedLookup {
                    rows,
                    dim,
                    vocab,
                    packed: true,
                    ids: &ids_buf,
                    table: &table_buf,
                    out: &out_buf,
                },
            )
            .expect("embed");
        ctx.submit(encoder).expect("submit");
        let got = ctx.read_f32(&out_buf, rows * dim).expect("readback");
        let mut want = vec![0.0f32; rows * dim];
        for row in 0..rows {
            let token = ids[row] as usize;
            want[row * dim..(row + 1) * dim]
                .copy_from_slice(&table.wide[token * dim..(token + 1) * dim]);
        }
        assert_close("embed_lookup", &got, &want, 1e-6);

        // Greedy argmax with deliberate ties.
        let (slot_rows, cols) = (5usize, 16384usize);
        let mut logits = rng.small(slot_rows * cols);
        for row in 0..slot_rows {
            let peak = 3.0 + row as f32;
            logits[row * cols + 7 + row] = peak;
            logits[row * cols + 9000] = peak;
        }
        let logits_buf = ctx.upload_f32("logits", &logits);
        let index_buf = ctx.upload_f32("index", &vec![0.0f32; slot_rows]);
        let mut encoder = ctx.encoder("argmax_rows");
        kernels
            .argmax_rows(ctx, &mut encoder, slot_rows, cols, &logits_buf, &index_buf)
            .expect("argmax");
        ctx.submit(encoder).expect("submit");
        let got = ctx.read_u32(&index_buf, slot_rows).expect("readback");
        let want: Vec<u32> = (0..slot_rows)
            .map(|row| {
                let mut best = 0usize;
                for index in 0..cols {
                    if logits[row * cols + index] > logits[row * cols + best] {
                        best = index;
                    }
                }
                best as u32
            })
            .collect();
        println!("  argmax_rows: gpu={got:?} cpu={want:?}");
        assert_eq!(got, want, "argmax_rows");

        // KV cache lane reorder.
        let (lanes, max_len, kv_heads, head_dim) = (4usize, 8usize, 2usize, 16usize);
        let lane_len = max_len * kv_heads * head_dim;
        let src = rng.values(lanes * lane_len);
        let map: Vec<u32> = vec![2, 0, 3, 1];
        let src_buf = ctx.upload_f32("src", &src);
        let map_buf = ctx.upload_bytes("map", bytemuck::cast_slice(&map));
        let dst_buf = ctx.upload_f32("dst", &vec![0.0f32; lanes * lane_len]);
        let mut encoder = ctx.encoder("kv_reorder");
        kernels
            .kv_reorder(
                ctx,
                &mut encoder,
                &KvReorder {
                    max_len,
                    kv_heads,
                    head_words: head_dim,
                    map: &map_buf,
                    src: &src_buf,
                    dst: &dst_buf,
                },
            )
            .expect("reorder");
        ctx.submit(encoder).expect("submit");
        let got = ctx.read_f32(&dst_buf, lanes * lane_len).expect("readback");
        let mut want = vec![0.0f32; lanes * lane_len];
        for lane in 0..lanes {
            let source = map[lane] as usize;
            want[lane * lane_len..(lane + 1) * lane_len]
                .copy_from_slice(&src[source * lane_len..(source + 1) * lane_len]);
        }
        assert_close("kv_reorder", &got, &want, 0.0);
    });
}

#[test]
fn packed_fp16_decoder_kv_and_attention_match_the_cpu_reference() {
    with_gpu("packed_fp16_decoder_kv", |ctx, kernels| {
        let mut rng = Rng::new(0x16f1);
        let head_dim = 128usize;
        let eps = 1e-5f32;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let weight = rng.values(head_dim);
        let weight_buf = ctx.upload_f32("k-norm-w", &weight);
        let (cos_vals, sin_vals) =
            crate::gpu_encoder::rope_halves(head_dim, 10_000.0, 256).expect("rope");
        let cos_buf = ctx.upload_f32("cos", &cos_vals);
        let sin_buf = ctx.upload_f32("sin", &sin_vals);

        // 1. Cross-attention: `slots = 1` (triggers 4-warp split over `kv_len >= 64`)
        //    and `slots = 6` (single-warp per `(slot, head)` + per-lane `kv_valid`
        //    + `finished` early-exit).
        for (slots, kv_len) in [(1usize, 140usize), (6usize, 96usize)] {
            let heads = 8usize;
            let k_cache =
                ctx.storage_buffer_out("cross-k", slots * kv_len * heads * (head_dim / 2) * 4);
            let v_cache =
                ctx.storage_buffer_out("cross-v", slots * kv_len * heads * (head_dim / 2) * 4);
            let mut cpu_k = vec![0.0f32; slots * heads * kv_len * head_dim];
            let mut cpu_v = vec![0.0f32; slots * heads * kv_len * head_dim];
            let valid_lens: Vec<usize> = (0..slots).map(|s| (kv_len - s * 7).max(16)).collect();
            let valid_u32: Vec<u32> = valid_lens.iter().map(|&v| v as u32).collect();
            for lane in 0..slots {
                let raw_k = rng.values(kv_len * heads * head_dim);
                let raw_v = rng.values(kv_len * heads * head_dim);
                let k_in = ctx.upload_f32("k-in", &raw_k);
                let v_in = ctx.upload_f32("v-in", &raw_v);
                let mut enc = ctx.encoder("pack-cross");
                kernels
                    .dec_kv_pack(
                        ctx,
                        &mut enc,
                        &DecKvPack {
                            rows: kv_len,
                            heads,
                            head_dim,
                            max_len: kv_len,
                            rows_per_lane: 1,
                            positions: PackedPositions::RowIndex,
                            pos_offset: 0,
                            fixed_lane: Some(lane),
                            rope: false,
                            eps,
                            k_in: &k_in,
                            v_in: &v_in,
                            k_offset: 0,
                            v_offset: 0,
                            weight: &weight_buf,
                            cos: &cos_buf,
                            sin: &sin_buf,
                            k_cache: &k_cache,
                            v_cache: &v_cache,
                        },
                    )
                    .expect("dec_kv_pack cross");
                ctx.submit(enc).expect("submit");
                let mut normed_k = raw_k.clone();
                cpu_ops::rms_norm_rows(&mut normed_k, kv_len * heads, &weight, eps);
                for pos in 0..kv_len {
                    for h in 0..heads {
                        for d in 0..head_dim {
                            let src = (pos * heads + h) * head_dim + d;
                            let dst = ((lane * heads + h) * kv_len + pos) * head_dim + d;
                            cpu_k[dst] = normed_k[src];
                            cpu_v[dst] = raw_v[src];
                        }
                    }
                }
            }
            let q = rng.values(slots * heads * head_dim);
            let q_buf = ctx.upload_f32("q", &q);
            let slot_ids: Vec<u32> = (0..slots as u32).collect();
            let map_buf = ctx.upload_bytes("map", bytemuck::cast_slice(&slot_ids));
            let valid_buf = ctx.upload_bytes("valid", bytemuck::cast_slice(&valid_u32));
            let mut fin_flags = vec![0u32; slots];
            if slots > 2 {
                fin_flags[slots - 1] = 1;
            }
            let fin_buf = ctx.upload_bytes("fin", bytemuck::cast_slice(&fin_flags));
            let sentinel = vec![-99.0f32; slots * heads * head_dim];
            let out_buf = ctx.upload_f32("out", &sentinel);
            let mut enc = ctx.encoder("dec-cross-packed");
            kernels
                .decoder_cross_attn(
                    ctx,
                    &mut enc,
                    &Attention {
                        slots,
                        q_len: 1,
                        heads,
                        kv_heads: heads,
                        head_dim,
                        kv_len,
                        kv_alloc: kv_len,
                        kv_valid: kv_len,
                        kv_valid_per_lane: Some(&valid_buf),
                        pos_offset: 0,
                        q_offset: 0,
                        kv_offset: 0,
                        scale,
                        causal: false,
                        q: &q_buf,
                        k: &k_cache,
                        v: &v_cache,
                        kv_packed: true,
                        finished: Some(&fin_buf),
                        slot_map: &map_buf,
                        out: &out_buf,
                    },
                )
                .expect("decoder_cross_attn");
            ctx.submit(enc).expect("submit");
            let got = ctx
                .read_f32(&out_buf, slots * heads * head_dim)
                .expect("read");
            for s in 0..slots {
                let slice = &got[s * heads * head_dim..(s + 1) * heads * head_dim];
                if fin_flags[s] != 0 {
                    // Finished lane returns early without touching `out`.
                    assert!(slice.iter().all(|&v| v == -99.0), "finished lane touched");
                    continue;
                }
                let want = reference_attention(
                    &q[s * heads * head_dim..(s + 1) * heads * head_dim],
                    &cpu_k[s * heads * kv_len * head_dim..(s + 1) * heads * kv_len * head_dim],
                    &cpu_v[s * heads * kv_len * head_dim..(s + 1) * heads * kv_len * head_dim],
                    1,
                    1,
                    heads,
                    heads,
                    kv_len,
                    valid_lens[s],
                    head_dim,
                    scale,
                    false,
                    0,
                    &[0],
                );
                assert_close(
                    &format!("packed cross_attn[slots={slots} lane={s}]"),
                    slice,
                    &want,
                    2e-3,
                );
            }
        }

        // 2. Self-attention (GQA 8:4, causal, RoPE) packed via `dec_kv_pack`.
        let (slots, heads, kv_heads, max_len, cur_pos) = (4usize, 8usize, 4usize, 32usize, 19usize);
        let rope = cpu_ops::RopeTable::new(head_dim, 10_000.0, 256).expect("rope");
        let k_cache =
            ctx.storage_buffer_out("self-k", slots * max_len * kv_heads * (head_dim / 2) * 4);
        let v_cache =
            ctx.storage_buffer_out("self-v", slots * max_len * kv_heads * (head_dim / 2) * 4);
        let raw_k = rng.values(slots * (cur_pos + 1) * kv_heads * head_dim);
        let raw_v = rng.values(slots * (cur_pos + 1) * kv_heads * head_dim);
        let k_in = ctx.upload_f32("sk-in", &raw_k);
        let v_in = ctx.upload_f32("sv-in", &raw_v);
        let mut enc = ctx.encoder("pack-self");
        kernels
            .dec_kv_pack(
                ctx,
                &mut enc,
                &DecKvPack {
                    rows: slots * (cur_pos + 1),
                    heads: kv_heads,
                    head_dim,
                    max_len,
                    rows_per_lane: cur_pos + 1,
                    positions: PackedPositions::PerRow,
                    pos_offset: 0,
                    fixed_lane: None,
                    rope: true,
                    eps,
                    k_in: &k_in,
                    v_in: &v_in,
                    k_offset: 0,
                    v_offset: 0,
                    weight: &weight_buf,
                    cos: &cos_buf,
                    sin: &sin_buf,
                    k_cache: &k_cache,
                    v_cache: &v_cache,
                },
            )
            .expect("dec_kv_pack self");
        ctx.submit(enc).expect("submit");
        let mut cpu_k = vec![0.0f32; slots * kv_heads * max_len * head_dim];
        let mut cpu_v = vec![0.0f32; slots * kv_heads * max_len * head_dim];
        for lane in 0..slots {
            let mut lane_k = raw_k[lane * (cur_pos + 1) * kv_heads * head_dim
                ..(lane + 1) * (cur_pos + 1) * kv_heads * head_dim]
                .to_vec();
            cpu_ops::rms_norm_rows(&mut lane_k, (cur_pos + 1) * kv_heads, &weight, eps);
            rope.apply(&mut lane_k, cur_pos + 1, kv_heads, 0);
            for pos in 0..=cur_pos {
                for kh in 0..kv_heads {
                    for d in 0..head_dim {
                        let src = (pos * kv_heads + kh) * head_dim + d;
                        let dst = ((lane * kv_heads + kh) * max_len + pos) * head_dim + d;
                        cpu_k[dst] = lane_k[src];
                        cpu_v[dst] = raw_v[(lane * (cur_pos + 1) + pos) * kv_heads * head_dim
                            + kh * head_dim
                            + d];
                    }
                }
            }
        }
        let q = rng.values(slots * heads * head_dim);
        let q_buf = ctx.upload_f32("sq", &q);
        let map_buf = ctx.upload_bytes("smap", bytemuck::cast_slice(&[0u32, 1, 2, 3]));
        let out_buf = ctx.upload_f32("sout", &vec![0.0f32; slots * heads * head_dim]);
        let mut enc = ctx.encoder("dec-self-packed");
        kernels
            .decoder_self_attn(
                ctx,
                &mut enc,
                &Attention {
                    slots,
                    q_len: 1,
                    heads,
                    kv_heads,
                    head_dim,
                    kv_len: cur_pos + 1,
                    kv_alloc: max_len,
                    kv_valid: cur_pos + 1,
                    kv_valid_per_lane: None,
                    pos_offset: cur_pos,
                    q_offset: 0,
                    kv_offset: 0,
                    scale,
                    causal: true,
                    q: &q_buf,
                    k: &k_cache,
                    v: &v_cache,
                    kv_packed: true,
                    finished: None,
                    slot_map: &map_buf,
                    out: &out_buf,
                },
            )
            .expect("decoder_self_attn");
        ctx.submit(enc).expect("submit");
        let got = ctx
            .read_f32(&out_buf, slots * heads * head_dim)
            .expect("read");
        let want = reference_attention(
            &q,
            &cpu_k,
            &cpu_v,
            slots,
            1,
            heads,
            kv_heads,
            max_len,
            cur_pos + 1,
            head_dim,
            scale,
            true,
            cur_pos,
            &[0, 1, 2, 3],
        );
        assert_close("packed self_attn GQA", &got, &want, 2e-3);
    });
}

// ---------------------------------------------------------------------------
// Alignment heads
// ---------------------------------------------------------------------------

#[test]
fn alignment_projector_matches_the_cpu_reference() {
    with_gpu("alignment_projector", |ctx, kernels| {
        let (t_enc, t_mel) = (29usize, 117usize);
        let subframes = 4usize;
        let width = 256usize;
        let enc_hidden = 128usize;
        let mel_bins = 128usize;
        let mut rng = Rng::new(0xa11);

        let hidden = rng.values(t_enc * enc_hidden);
        let enc_w = rng.values(width * enc_hidden);
        let enc_b = rng.values(width);
        let subframe = rng.values(subframes * width);
        let mel_w = rng.values(width * mel_bins * 5);
        let mel_b = rng.values(width);
        let features = rng.values(t_mel * mel_bins);

        let store = store_of(&[
            (
                "alignment_head.projector.encoder_projection.weight",
                enc_w.clone(),
                vec![width, enc_hidden],
            ),
            (
                "alignment_head.projector.encoder_projection.bias",
                enc_b.clone(),
                vec![width],
            ),
            (
                "alignment_head.projector.subframe_embeddings",
                subframe.clone(),
                vec![subframes, width],
            ),
            (
                "alignment_head.projector.mel_projection.weight",
                mel_w.clone(),
                vec![width, mel_bins, 5],
            ),
            (
                "alignment_head.projector.mel_projection.bias",
                mel_b.clone(),
                vec![width],
            ),
        ]);
        let projection =
            Dense::F32(F32Matrix::new(enc_w.clone(), width, enc_hidden).expect("enc proj"));
        let mel_projection = CpuConv1d::from_store(
            &store,
            "alignment_head.projector.mel_projection.weight",
            "alignment_head.projector.mel_projection.bias",
            5,
            1,
        )
        .expect("mel projection");

        // Transcription of `alignment::Projector::forward`.
        let projected = projection.linear_alloc(&hidden, t_enc, Some(&enc_b));
        let mut want = vec![0.0f32; t_mel * width];
        let produced = t_enc * subframes;
        for frame in 0..produced.min(t_mel) {
            let source = frame / subframes;
            let sub = frame % subframes;
            for column in 0..width {
                want[frame * width + column] =
                    projected[source * width + column] + subframe[sub * width + column];
            }
        }
        let mel = mel_projection.forward(&features, t_mel);
        for (value, mel) in want.iter_mut().zip(&mel) {
            *value += mel;
        }

        let hidden_buf = ctx.upload_f32("hidden", &hidden);
        let enc_w_buf = ctx.upload_f32("enc_w", &enc_w);
        let enc_b_buf = ctx.upload_f32("enc_b", &enc_b);
        let subframe_buf = ctx.upload_f32("subframe", &subframe);
        let mel_b_buf = ctx.upload_f32("mel_b", &mel_b);
        let features_buf = ctx.upload_f32("features", &features);
        let projected_buf = ctx.upload_f32("projected", &vec![0.0f32; t_enc * width]);
        let out_buf = ctx.upload_f32("out", &vec![0.0f32; t_mel * width]);
        // The kernel takes the `[out, k, in]` repack the loader builds, not the
        // checkpoint's `[out, in, k]` order.
        let mut repacked = vec![0.0f32; width * 5 * mel_bins];
        for o in 0..width {
            for tap in 0..5 {
                for c in 0..mel_bins {
                    repacked[(o * 5 + tap) * mel_bins + c] = mel_w[(o * mel_bins + c) * 5 + tap];
                }
            }
        }
        let mel_w_buf = ctx.upload_f32("mel_w", &repacked);
        let im2col_buf = ctx.upload_f32("im2col", &vec![0.0f32; t_mel * 5 * width]);
        let mut encoder = ctx.encoder("alignment_projector");
        kernels
            .alignment_projector(
                ctx,
                &mut encoder,
                &AlignmentProjector {
                    t_enc,
                    t_mel,
                    subframes,
                    width,
                    enc_hidden,
                    mel_bins,
                    hidden: &hidden_buf,
                    hidden_offset: 0,
                    enc_proj: &enc_w_buf,
                    enc_bias: Some(&enc_b_buf),
                    subframe: &subframe_buf,
                    mel_proj: &mel_w_buf,
                    mel_bias: Some(&mel_b_buf),
                    kernel: 5,
                    im2col: &im2col_buf,
                    features: &features_buf,
                    features_offset: 0,
                    projected: &projected_buf,
                    out: &out_buf,
                },
            )
            .expect("projector");
        ctx.submit(encoder).expect("submit");
        let got = ctx.read_f32(&out_buf, t_mel * width).expect("readback");
        assert_close("alignment_projector", &got, &want, 1e-4);
    });
}

#[test]
fn ctc_log_probs_gather_matches_the_cpu_reference() {
    with_gpu("ctc_log_probs_gather", |ctx, kernels| {
        // A real alignment vocabulary width, a chunk's worth of frames, and the
        // ~800 classes a transcript actually emits (blank included, last).
        let (frames, vocab) = (37usize, 14965usize);
        let mut rng = Rng::new(0xc7c_u64);
        let logits = rng.values(frames * vocab);
        let mut active: Vec<usize> = (0..vocab).step_by(19).collect();
        active.push(vocab - 1);
        active.sort_unstable();
        active.dedup();

        let logits_buf = ctx.upload_f32("ctc-logits", &logits);
        let active_u32: Vec<u32> = active.iter().map(|id| *id as u32).collect();
        let active_buf = ctx.upload_bytes("ctc-active", bytemuck::cast_slice(&active_u32));
        let out_buf = ctx.upload_f32("ctc-logprobs", &vec![0.0f32; frames * active.len()]);
        let mut encoder = ctx.encoder("ctc_log_probs_gather");
        kernels
            .ctc_log_probs_gather(
                ctx,
                &mut encoder,
                &CtcLogProbsGather {
                    frames,
                    vocab,
                    logits: &logits_buf,
                    active: &active_buf,
                    num_active: active.len(),
                    out: &out_buf,
                },
            )
            .expect("gather");
        ctx.submit(encoder).expect("submit");
        let got = ctx
            .read_f32(&out_buf, frames * active.len())
            .expect("readback");

        // The same contract `AlignmentLogits::frame_log_probs_for` implements:
        // the log-sum-exp covers the whole vocabulary, then the classes are
        // selected.
        let want = crate::alignment::AlignmentLogits {
            word_timestamp: logits.clone(),
            word_boundary: Vec::new(),
            frames,
            mel_frames: 0,
            active_classes: None,
        }
        .frame_log_probs_for(frames, &active);
        assert_close("ctc_log_probs_gather", &got, &want, 1e-5);
    });
}

#[test]
fn masked_group_norm_matches_the_cpu_reference() {
    with_gpu("masked_group_norm", |ctx, kernels| {
        let (frames, channels, groups) = (37usize, 256usize, 1usize);
        let eps = 1e-5f32;
        let valid = 30usize;
        let mut rng = Rng::new(0x9_0d4_u64 ^ 3);
        let x = rng.values(frames * channels);
        let weight = rng.values(channels);
        let bias = rng.values(channels);
        let mask: Vec<bool> = (0..frames).map(|frame| frame < valid).collect();

        let mut want = x.clone();
        cpu_ops::masked_group_norm(
            &mut want,
            frames,
            channels,
            groups,
            Some(&mask),
            Some(&weight),
            Some(&bias),
            eps,
        )
        .expect("cpu group norm");

        let x_buf = ctx.upload_f32("x", &x);
        let weight_buf = ctx.upload_f32("weight", &weight);
        let bias_buf = ctx.upload_f32("bias", &bias);
        let mask_u32: Vec<u32> = mask.iter().map(|keep| u32::from(*keep)).collect();
        let mask_buf = ctx.upload_bytes("mask", bytemuck::cast_slice(&mask_u32));
        let out_buf = ctx.upload_f32("group-norm-out", &vec![0.0f32; frames * channels]);
        let mut encoder = ctx.encoder("masked_group_norm");
        kernels
            .masked_group_norm(
                ctx,
                &mut encoder,
                &MaskedGroupNorm {
                    frames,
                    channels,
                    groups,
                    eps,
                    mask: Some(&mask_buf),
                    weight: &weight_buf,
                    bias: &bias_buf,
                    x: &x_buf,
                    out: &out_buf,
                },
            )
            .expect("group norm");
        ctx.submit(encoder).expect("submit");
        let got = ctx.read_f32(&out_buf, frames * channels).expect("readback");
        assert_close("masked_group_norm", &got, &want, 1e-4);

        // Without a mask the statistics run over all frames.
        let mut want = x.clone();
        cpu_ops::masked_group_norm(
            &mut want,
            frames,
            channels,
            groups,
            None,
            Some(&weight),
            Some(&bias),
            eps,
        )
        .expect("cpu group norm");
        let x2 = ctx.upload_f32("x2", &x);
        let out2 = ctx.upload_f32("group-norm-out2", &vec![0.0f32; frames * channels]);
        let mut encoder = ctx.encoder("masked_group_norm_unmasked");
        kernels
            .masked_group_norm(
                ctx,
                &mut encoder,
                &MaskedGroupNorm {
                    frames,
                    channels,
                    groups,
                    eps,
                    mask: None,
                    weight: &weight_buf,
                    bias: &bias_buf,
                    x: &x2,
                    out: &out2,
                },
            )
            .expect("group norm");
        ctx.submit(encoder).expect("submit");
        let got = ctx.read_f32(&out2, frames * channels).expect("readback");
        assert_close("masked_group_norm unmasked", &got, &want, 1e-4);
    });
}

#[test]
fn dilated_conv1d_gelu_matches_the_cpu_reference() {
    with_gpu("conv1d_gelu", |ctx, kernels| {
        let frames = 61usize;
        let channels = 256usize;
        let kernel = 5usize;
        for dilation in [1usize, 2, 4, 8] {
            let mut rng = Rng::new(0xd11u64 ^ dilation as u64);
            let x = rng.values(frames * channels);
            let w = rng.values(channels * channels * kernel);
            let b = rng.values(channels);
            let store = store_of(&[
                (
                    "blk.conv.weight",
                    w.clone(),
                    vec![channels, channels, kernel],
                ),
                ("blk.conv.bias", b.clone(), vec![channels]),
            ]);
            let conv =
                CpuConv1d::from_store(&store, "blk.conv.weight", "blk.conv.bias", kernel, dilation)
                    .expect("conv1d");
            let mut want = conv.forward(&x, frames);
            for value in want.iter_mut() {
                *value = cpu_ops::gelu_exact(*value);
            }

            let x_buf = ctx.upload_f32("x", &x);
            let w_buf = ctx.upload_f32("w", &w);
            let b_buf = ctx.upload_f32("b", &b);
            let out_buf = ctx.upload_f32("out", &vec![0.0f32; frames * channels]);
            let mut encoder = ctx.encoder("conv1d_gelu");
            kernels
                .dilated_conv1d_gelu(
                    ctx,
                    &mut encoder,
                    &Conv1d {
                        frames,
                        in_ch: channels,
                        out_ch: channels,
                        kernel,
                        dilation,
                        padding: dilation * (kernel / 2),
                        x_offset: 0,
                        gelu: true,
                        x: &x_buf,
                        weight: &w_buf,
                        bias: Some(&b_buf),
                        out: &out_buf,
                    },
                )
                .expect("conv1d");
            ctx.submit(encoder).expect("submit");
            let got = ctx.read_f32(&out_buf, frames * channels).expect("readback");
            assert_close(
                &format!("dilated_conv1d_gelu[d={dilation}]"),
                &got,
                &want,
                1e-4,
            );
        }
    });
}

#[test]
fn mask_zero_rows_matches_the_cpu_reference() {
    with_gpu("mask_zero_rows", |ctx, kernels| {
        let (frames, width) = (23usize, 2usize);
        let valid = 19usize;
        let mut rng = Rng::new(0x2e0);
        let x = rng.values(frames * width);
        let x_buf = ctx.upload_f32("x", &x);
        let mut encoder = ctx.encoder("mask_zero_rows");
        kernels
            .mask_zero_rows(ctx, &mut encoder, frames, valid, width, &x_buf)
            .expect("mask");
        ctx.submit(encoder).expect("submit");
        let got = ctx.read_f32(&x_buf, frames * width).expect("readback");
        let mut want = x.clone();
        for frame in valid..frames {
            want[frame * width..(frame + 1) * width].fill(0.0);
        }
        assert_close("mask_zero_rows", &got, &want, 0.0);
    });
}

// ---------------------------------------------------------------------------
// Timing
// ---------------------------------------------------------------------------

#[test]
fn reports_modern_throughput_on_this_adapter() {
    with_gpu("timing", |ctx, kernels| {
        // Warm up, then measure the 128x128 tile over the encoder's shapes.
        for (m, n, k) in [(375usize, 3840usize, 1280usize), (750, 3840, 1280)] {
            let mut rng = Rng::new(0x7777 ^ m as u64);
            let a = rng.values(m * k);
            let w = Bf16::random(&mut rng, n, k);
            let a_buf = ctx.upload_f32("a", &a);
            let w_buf = ctx.upload_bytes("w", &w.words);
            let c_buf = ctx.upload_f32("c", &vec![0.0f32; m * n]);
            let repeats = 10;
            // One warm-up submission.
            for _ in 0..2 {
                let mut encoder = ctx.encoder("gemm_bench_warmup");
                kernels
                    .gemm_bf16(
                        ctx,
                        &mut encoder,
                        &Gemm {
                            scale: None,
                            m,
                            n,
                            k,
                            a: &a_buf,
                            w: &w_buf,
                            bias: None,
                            c: &c_buf,
                            alpha: 1.0,
                            beta: 0.0,
                            a_offset: 0,
                            c_offset: 0,
                        },
                    )
                    .expect("gemm");
                ctx.submit(encoder).expect("submit");
            }
            let mut encoder = ctx.encoder("gemm_bench");
            for _ in 0..repeats {
                kernels
                    .gemm_bf16(
                        ctx,
                        &mut encoder,
                        &Gemm {
                            scale: None,
                            m,
                            n,
                            k,
                            a: &a_buf,
                            w: &w_buf,
                            bias: None,
                            c: &c_buf,
                            alpha: 1.0,
                            beta: 0.0,
                            a_offset: 0,
                            c_offset: 0,
                        },
                    )
                    .expect("gemm");
            }
            let started = std::time::Instant::now();
            ctx.submit(encoder).expect("submit");
            let seconds = started.elapsed().as_secs_f64() / repeats as f64;
            let flops = 2.0 * m as f64 * n as f64 * k as f64;
            println!(
                "gemm_bf16[{m}x{n}x{k}]: {:.2} ms/iter -> {:.2} TFLOP/s",
                seconds * 1e3,
                flops / seconds / 1e12
            );
        }

        // Submission floor: an empty encoder + poll is pure round-trip cost, so
        // the GEMV numbers below are reported against GPU-only time.
        {
            let repeats = 20;
            let started = std::time::Instant::now();
            for _ in 0..repeats {
                let encoder = ctx.encoder("floor");
                ctx.submit(encoder).expect("submit");
            }
            let seconds = started.elapsed().as_secs_f64() / repeats as f64;
            println!(
                "submit floor (empty encoder + poll): {:.3} ms",
                seconds * 1e3
            );
        }

        // Batched GEMV bandwidth: the weights are the traffic.
        for slots in [1usize, 4, 8] {
            let (k, n) = (1024usize, 16384usize);
            let mut rng = Rng::new(0x6666 ^ slots as u64);
            let x = rng.values(slots * k);
            let w = Bf16::random(&mut rng, n, k);
            let x_buf = ctx.upload_f32("x", &x);
            let w_buf = ctx.upload_bytes("w", &w.words);
            let y_buf = ctx.upload_f32("y", &vec![0.0f32; slots * n]);
            for _ in 0..2 {
                let mut encoder = ctx.encoder("gemv_warmup");
                kernels
                    .gemv_bf16_batch(
                        ctx,
                        &mut encoder,
                        &Gemv {
                            scale: None,
                            slots,
                            k,
                            n,
                            x: &x_buf,
                            w: &w_buf,
                            bias: None,
                            y: &y_buf,
                            alpha: 1.0,
                            beta: 0.0,
                        },
                    )
                    .expect("gemv");
                ctx.submit(encoder).expect("submit");
            }
            // One submission carrying many dispatches, so the round-trip cost is
            // amortised and the number is the kernel's own throughput.
            let repeats = 20;
            let mut encoder = ctx.encoder("gemv_bench");
            for _ in 0..repeats {
                kernels
                    .gemv_bf16_batch(
                        ctx,
                        &mut encoder,
                        &Gemv {
                            scale: None,
                            slots,
                            k,
                            n,
                            x: &x_buf,
                            w: &w_buf,
                            bias: None,
                            y: &y_buf,
                            alpha: 1.0,
                            beta: 0.0,
                        },
                    )
                    .expect("gemv");
            }
            let started = std::time::Instant::now();
            ctx.submit(encoder).expect("submit");
            let seconds = started.elapsed().as_secs_f64() / repeats as f64;
            let bytes = (n * k * 2) as f64;
            let per_slot = (slots * k * 4) as f64;
            println!(
                "gemv_bf16_batch[s={slots} k={k} n={n}]: {:.3} ms/iter -> {:.1} GB/s weight stream \
                 ({:.1} GB/s including activation reads)",
                seconds * 1e3,
                bytes / seconds / 1e9,
                (bytes + per_slot * n as f64) / seconds / 1e9
            );
        }
    });
}

#[test]
fn reports_cold_and_warm_pipeline_compile_time() {
    let Some(selector) = DeviceSelector::from_env().ok() else {
        eprintln!("skip compile timing: bad selector");
        return;
    };
    // The shared context already warmed the on-disk cache; a second context
    // then measures the warm-cache path.
    if registry().is_none() {
        eprintln!("skip compile timing: no GPU adapter");
        return;
    }
    let Ok(ctx) = GpuContext::new_on(&selector) else {
        eprintln!("skip compile timing: no adapter");
        return;
    };
    let started = std::time::Instant::now();
    let kernels = Kernels::new(&ctx).expect("kernels");
    let elapsed = started.elapsed();
    println!(
        "pipeline compile (warm cache {:?}): {} ms (harness reported {} ms cold-ish)",
        ctx.pipeline_cache_path(),
        elapsed.as_millis(),
        kernels.compile_millis
    );
    ctx.save_pipeline_cache();
    if let Ok(devices) = crate::gpu::enumerate_devices(&selector) {
        println!("enumerated {} adapter(s) for {:?}", devices.len(), selector);
    }
    assert_eq!(
        crate::gpu::BackendPlan::for_selector(&DeviceSelector::Backend(GpuBackend::Vulkan))
            .tiers
            .len(),
        1
    );
}

#[test]
fn argmax_step_repetition_guard_matches_cpu() {
    use crate::cpu_decoder::RepetitionGuard;

    with_gpu("argmax_step_guard", |ctx, kernels| {
        let lanes = 4usize;
        let vocab = 128usize;
        let (eos, pad) = (3u32, 2u32);
        let guard = RepetitionGuard::DEFAULT;

        // Build 4 distinct lane histories:
        // lane 0: normal varied tokens (no ban)
        // lane 1: 10x consecutive token 42 (p=1 ban on 42)
        // lane 2: 4x period-3 cycle [10, 11, 12] (p=3 ban on 10)
        // lane 3: 48-token window dominated by token 77 (28 occurrences -> ban 77)
        let mut h_lane3 = Vec::new();
        for sep in [91u32, 92, 93, 94, 95] {
            h_lane3.extend(std::iter::repeat_n(77u32, 7));
            h_lane3.push(sep);
        }
        h_lane3.extend(std::iter::repeat_n(77u32, 8));
        let histories: [Vec<u32>; 4] = [
            (20..35).collect(),
            vec![42; 10],
            vec![10, 11, 12, 10, 11, 12, 10, 11, 12, 10, 11, 12],
            h_lane3,
        ];

        // Logits: make the token that *should* be banned the #1 logit on lanes 1..3,
        // with a clean known runner-up (#2) so we verify exact masking + selection.
        let mut logits = vec![-10.0f32; lanes * vocab];
        let set = |logits: &mut [f32], lane: usize, tok: usize, val: f32| {
            logits[lane * vocab + tok] = val;
        };
        set(&mut logits, 0, 55, 5.0);
        set(&mut logits, 1, 42, 9.0);
        set(&mut logits, 1, 61, 4.0);
        set(&mut logits, 2, 10, 9.0);
        set(&mut logits, 2, 62, 4.0);
        set(&mut logits, 3, 77, 9.0);
        set(&mut logits, 3, 63, 4.0);

        let stride = RepetitionGuard::HISTORY_CAP + 1;
        let mut hist_words = vec![0u32; lanes * stride];
        for (lane, seq) in histories.iter().enumerate() {
            let base = lane * stride;
            hist_words[base] = seq.len() as u32;
            for (pos, &tok) in seq.iter().enumerate() {
                hist_words[base + 1 + (pos & (RepetitionGuard::HISTORY_CAP - 1))] = tok;
            }
        }

        let logits_buf = ctx.upload_f32("am-logits", &logits);
        let finished_buf = ctx.upload_bytes("am-fin", bytemuck::cast_slice(&vec![0u32; lanes]));
        let next_buf = ctx.upload_bytes("am-next", bytemuck::cast_slice(&vec![pad; lanes]));
        let ring_buf = ctx.upload_bytes("am-ring", bytemuck::cast_slice(&vec![0u32; lanes]));
        let hist_buf = ctx.upload_bytes("am-hist", bytemuck::cast_slice(&hist_words));

        let mut encoder = ctx.encoder("argmax-guard");
        kernels
            .argmax_step(
                ctx,
                &mut encoder,
                lanes,
                vocab,
                0,
                eos,
                pad,
                guard,
                &logits_buf,
                &finished_buf,
                &next_buf,
                &ring_buf,
                &hist_buf,
            )
            .expect("argmax_step");
        ctx.submit(encoder).expect("submit");

        let got = ctx.read_u32(&ring_buf, lanes).expect("read ring");
        assert_eq!(got, vec![55, 61, 62, 63], "GPU masked argmax per lane");

        // Verify the history buffer updated cleanly on the GPU for all 4 lanes.
        let updated = ctx.read_u32(&hist_buf, lanes * stride).expect("read hist");
        for (lane, seq) in histories.iter().enumerate() {
            let base = lane * stride;
            assert_eq!(updated[base] as usize, seq.len() + 1);
            let slot = 1 + (seq.len() & (RepetitionGuard::HISTORY_CAP - 1));
            assert_eq!(updated[base + slot], got[lane]);
        }

        // Cross-check against CPU `banned_tokens` on every lane.
        for (lane, seq) in histories.iter().enumerate() {
            let (banned, count) = guard.banned_tokens(seq, eos, pad);
            let row = &logits[lane * vocab..(lane + 1) * vocab];
            let mut best = None;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in row.iter().enumerate() {
                if banned[..count].contains(&(i as u32)) {
                    continue;
                }
                if v > best_v || best.is_none() {
                    best_v = v;
                    best = Some(i as u32);
                }
            }
            assert_eq!(got[lane], best.unwrap(), "lane {lane} GPU vs CPU parity");
        }
    });
}
