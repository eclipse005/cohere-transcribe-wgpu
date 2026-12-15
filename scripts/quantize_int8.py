"""Per-row symmetric INT8 export for Cohere Transcribe checkpoints (RTN).

Self-use format for the wgpu engine (mirrors the Qwen3-ASR exporter in
D:\\Qwen3-ASR\\scripts\\quantize_int8.py, NOT transformers/compressed-tensors):
  - each target weight keeps its original name, dtype I8, range [-127, 127]
  - per-row scale stored as `<name without .weight>.weight_scale`, F32 [out]
  - everything else (norms, biases, depthwise convs, subsampler convs,
    alignment heads, configs, tokenizer files) copied unchanged

Targets are the dense [out, in] (or [out, in, 1]) linears that dominate
residency: every encoder self-attention / feed-forward / pointwise-conv
projection, the subsampler output linear, every decoder self/cross
attention and ffn projection, the encoder bridge, and the (tied) token
embedding. Both the original training spellings and the canonical
`transformers` spellings are matched, so either checkpoint flavour exports.
A tensor whose reconstruction cosine is below 0.99 aborts the export
rather than writing a half-quantized file.

Usage (conda env cohere-asr-py312):
  python scripts/quantize_int8.py --model <checkpoint-dir> --out <int8-dir>
  python scripts/quantize_int8.py --model <checkpoint-dir> --dry-run
"""
import argparse
import os
import re
import shutil
import sys
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

# Original training spellings (as stored in the published checkpoints).
TARGET_RES = (
    re.compile(
        r"^encoder\.layers\.\d+\.self_attn\.linear_(q|k|v|out)\.weight$"
    ),
    re.compile(
        r"^encoder\.layers\.\d+\.feed_forward[12]\.(gate_proj|up_proj|down_proj)\.weight$"
    ),
    re.compile(r"^encoder\.layers\.\d+\.conv\.pointwise_conv[12]\.weight$"),
    re.compile(r"^encoder\.pre_encode\.out\.weight$"),
    re.compile(
        r"^transf_decoder\._decoder\.layers\.\d+\."
        r"(self_attention|cross_attention)\.(q_proj|k_proj|v_proj|o_proj)\.weight$"
    ),
    re.compile(
        r"^transf_decoder\._decoder\.layers\.\d+\.ffn\.(gate_proj|up_proj|down_proj)\.weight$"
    ),
    re.compile(r"^transf_decoder\._decoder\.encoder_bridge\.weight$"),
    re.compile(r"^transf_decoder\._decoder\.embedding\.token_embedding\.weight$"),
)
# Canonical `transformers` spellings of the same tensors.
CANONICAL_RES = (
    re.compile(
        r"^model\.encoder\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.weight$"
    ),
    re.compile(
        r"^model\.encoder\.layers\.\d+\.(feed_forward1|feed_forward2)\.(gate_proj|up_proj|down_proj)\.weight$"
    ),
    re.compile(r"^model\.encoder\.layers\.\d+\.conv\.pointwise_conv[12]\.weight$"),
    re.compile(r"^model\.encoder\.subsampler\.linear\.weight$"),
    re.compile(
        r"^model\.decoder\.layers\.\d+\."
        r"(self_attn|encoder_attn)\.(q_proj|k_proj|v_proj|o_proj)\.weight$"
    ),
    re.compile(
        r"^model\.decoder\.layers\.\d+\.mlp\.(gate_proj|up_proj|down_proj)\.weight$"
    ),
    re.compile(r"^multi_modal_projector\.linear\.weight$"),
    re.compile(r"^model\.decoder\.embed_tokens\.weight$"),
)

WEIGHT_FILE = "model.safetensors"
SCALE_SUFFIX = ".weight_scale"
MIN_COSINE = 0.99


def is_target(name: str) -> bool:
    return any(rx.match(name) for rx in TARGET_RES + CANONICAL_RES)


def quant_per_row(w_f32: torch.Tensor):
    """Symmetric per-output-row INT8 over the flattened [out, in*...] view."""
    rows = w_f32.shape[0]
    w2 = w_f32.reshape(rows, -1)
    scale = w2.abs().amax(dim=1) / 127.0
    scale = torch.clamp(scale, min=1e-8)
    q = torch.clamp(torch.round(w2 / scale[:, None]), -127, 127)
    return q.to(torch.int8).reshape(w_f32.shape), scale.to(torch.float32)


def cosine(w_f32: torch.Tensor, q: torch.Tensor, scale: torch.Tensor) -> float:
    rows = w_f32.shape[0]
    dq = q.reshape(rows, -1).to(torch.float32) * scale[:, None]
    w2 = w_f32.reshape(rows, -1)
    num = torch.dot(w2.reshape(-1), dq.reshape(-1))
    den = w2.norm() * dq.norm()
    return (num / den.clamp_min(1e-8)).item()


def main() -> int:
    ap = argparse.ArgumentParser(description="Per-row symmetric INT8 export for Cohere Transcribe checkpoints (RTN).")
    ap.add_argument("--model", required=True, help="input checkpoint dir")
    ap.add_argument("--out", required=True, help="output int8 checkpoint dir")
    ap.add_argument("--dry-run", action="store_true", help="stats only, write nothing")
    ap.add_argument("--min-cosine", type=float, default=MIN_COSINE)
    args = ap.parse_args()

    src = os.path.abspath(args.model)
    wfile = os.path.join(src, WEIGHT_FILE)
    if not os.path.isfile(wfile):
        print(f"ERROR: single-file checkpoint expected: {wfile} not found", flush=True)
        return 2
    if os.path.isfile(os.path.join(src, "model.safetensors.index.json")):
        print("ERROR: sharded checkpoints not supported yet (single model.safetensors only)", flush=True)
        return 2
    out = os.path.abspath(args.out)
    if os.path.isdir(out):
        print(f"ERROR: output dir exists: {out} (remove it first)", flush=True)
        return 2
    try:
        nested = os.path.commonpath([src, out]) == src
    except ValueError:
        nested = False
    if nested:
        print(f"ERROR: output dir must not be the model dir or inside it: {out}", flush=True)
        return 2

    with safe_open(wfile, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        meta = f.metadata()

    targets = sorted(k for k in keys if is_target(k))
    if not targets:
        print(f"ERROR: no quant targets found in {src} - wrong checkpoint flavour?", flush=True)
        return 2
    target_set = set(targets)
    print(f"src: {src}\ntotal tensors: {len(keys)}, quant targets: {len(targets)}", flush=True)
    if args.dry_run:
        print("out: (dry run, nothing written)", flush=True)

    out_tensors = {}
    cosines = {}
    worst_cos, worst_cos_name = 1.0, ""
    worst_rel, worst_rel_name = 0.0, ""
    total_q_params = 0
    t0 = time.time()

    with safe_open(wfile, framework="pt", device="cpu") as f:
        for name in keys:
            t = f.get_tensor(name)
            if name not in target_set:
                if not args.dry_run:
                    out_tensors[name] = t.contiguous()
                continue
            if t.ndim < 2:
                print(f"ERROR: {name} shape {tuple(t.shape)} is not at least 2D", flush=True)
                return 2
            rows = t.shape[0]
            cols = t.numel() // rows
            if cols % 4 != 0:
                print(f"ERROR: {name} flattened cols {cols} is not a multiple of 4", flush=True)
                return 2
            w = t.to(torch.float32)
            q, scale = quant_per_row(w)
            cos = cosine(w, q, scale)
            cosines[name] = cos
            if cos < worst_cos:
                worst_cos, worst_cos_name = cos, name
            if cos < args.min_cosine:
                print(f"ERROR: {name} reconstruction cosine {cos:.4f} < {args.min_cosine}", flush=True)
                return 2
            dq = q.reshape(rows, -1).to(torch.float32) * scale[:, None]
            denom = w.reshape(rows, -1).abs().amax().clamp_min(1e-8).item()
            rel = (w.reshape(rows, -1) - dq).abs().amax().item() / denom
            if rel > worst_rel:
                worst_rel, worst_rel_name = rel, name
            total_q_params += w.numel()
            if not args.dry_run:
                out_tensors[name] = q.contiguous()
                out_tensors[name[: -len(".weight")] + SCALE_SUFFIX] = scale.contiguous()
        elapsed = time.time() - t0

    print(
        f"quantized {len(targets)} targets, {total_q_params / 1e9:.3f}B params "
        f"in {elapsed:.1f}s\n"
        f"worst cosine {worst_cos:.5f} ({worst_cos_name})\n"
        f"worst max-abs rel err {worst_rel:.4f} ({worst_rel_name})",
        flush=True,
    )
    if args.dry_run:
        return 0

    os.makedirs(out)
    for entry in os.listdir(src):
        if entry == WEIGHT_FILE:
            continue
        s = os.path.join(src, entry)
        d = os.path.join(out, entry)
        if os.path.isdir(s):
            shutil.copytree(s, d, symlinks=True)
        else:
            shutil.copy2(s, d)
    save_file(out_tensors, os.path.join(out, WEIGHT_FILE), metadata=meta)
    src_bytes = os.path.getsize(wfile)
    dst_bytes = os.path.getsize(os.path.join(out, WEIGHT_FILE))
    print(f"wrote {out}\nsafetensors {src_bytes / 2**30:.2f} GiB -> {dst_bytes / 2**30:.2f} GiB", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
