"""Dump reference tensors and transcripts from the HuggingFace model.

`ct-verify layers|transcribe|timestamps|align --ref DIR` compares against the
output of this script: one flat `tensors.bin` of `f32` values, an `index.json`
of `name -> {offset, shape}` and a `meta.json` holding the reference
transcripts and word times.

The model runs in `float32` on CPU so the comparison isolates this crate's
arithmetic rather than a dtype difference.

Usage:
    python tools/reference_dump.py <model_dir> <out_dir> <wav> [language] [--no-layers]

`--no-layers` skips the per-block captures (`enc_layer_*`, `blk0_*`,
`dec_layer_*`), which are only needed by `ct-verify layers` and cost one tensor
per block. Use it for long audio, where the transcripts and word times are what
matters.

For example (from the repository root):

    python tools/reference_dump.py \
        D:/cohere-transcribe/models/cohere-transcribe-2.0-nano \
        .tmp/ref/nano "D:/Qwen3-ASR/fixtures/30s_zh.wav" zh
"""
import importlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import numpy as np  # noqa: E402

torch = importlib.import_module("torch")
transformers = importlib.import_module("transformers")
AutoModelForSpeechSeq2Seq = transformers.AutoModelForSpeechSeq2Seq
CohereAsrV2Processor = transformers.CohereAsrV2Processor

torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def main() -> int:
    model_dir = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    wav = sys.argv[3]
    language = sys.argv[4] if len(sys.argv) > 4 else "en"
    lang = None if language in ("", "none", "unklang") else language
    keep_layers = "--no-layers" not in sys.argv
    tag = Path(wav).stem + "_" + (lang or "auto")
    dest = out_dir / tag
    dest.mkdir(parents=True, exist_ok=True)

    processor = CohereAsrV2Processor.from_pretrained(str(model_dir))
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        str(model_dir), dtype=torch.float32, device_map="cpu", trust_remote_code=True
    )
    model.eval()
    cfg = model.config

    inputs = processor.apply_transcription_request(wav, language=lang, transcript_mode="verbatim")
    input_features = inputs["input_features"].float()
    attention_mask = inputs["attention_mask"].long()
    decoder_input_ids = inputs["decoder_input_ids"].long()

    tensors = {
        "input_features": input_features.numpy(),
        "attention_mask": attention_mask.numpy(),
        "decoder_input_ids": decoder_input_ids.numpy(),
    }

    captured = {}

    def hook(name):
        def fn(_module, _inp, out):
            value = out[0] if isinstance(out, tuple) else out
            captured[name] = value.detach().float()

        return fn

    encoder = model.model.encoder
    handles = [encoder.subsampler.register_forward_hook(hook("subsampler"))]
    if keep_layers:
        for i, layer in enumerate(encoder.layers):
            handles.append(layer.register_forward_hook(hook(f"enc_layer_{i}")))
    handles.append(encoder.out_norm.register_forward_hook(hook("enc_out_norm")))
    first = encoder.layers[0]
    if keep_layers:
        for name in ("norm_feed_forward1", "feed_forward1", "norm_self_att", "self_attn",
                     "norm_conv", "conv", "feed_forward2", "norm_feed_forward2"):
            handles.append(getattr(first, name).register_forward_hook(hook(f"blk0_{name}")))
        for name in ("pointwise_conv1", "depthwise_conv", "norm", "pointwise_conv2"):
            handles.append(getattr(first.conv, name).register_forward_hook(hook(f"blk0_conv_{name}")))
        handles.append(first.conv.activation.register_forward_hook(hook("blk0_conv_act")))

    with torch.inference_mode():
        enc = encoder(input_features, attention_mask=attention_mask, output_hidden_states=True)
    for h in handles:
        h.remove()
    tensors["enc_last_hidden_state"] = enc.last_hidden_state.numpy()
    tensors["enc_output_mask"] = enc.attention_mask.numpy()
    if keep_layers:
        for i in range(cfg.encoder_config.num_hidden_layers):
            tensors[f"enc_layer_{i}"] = captured[f"enc_layer_{i}"].numpy()
    tensors["subsampler"] = captured["subsampler"].numpy()
    if keep_layers:
        for name in ("norm_feed_forward1", "feed_forward1", "norm_self_att", "self_attn",
                     "norm_conv", "conv", "feed_forward2", "norm_feed_forward2"):
            tensors[f"blk0_{name}"] = captured[f"blk0_{name}"].numpy()
        for name in ("pointwise_conv1", "depthwise_conv", "norm", "pointwise_conv2", "act"):
            tensors[f"blk0_conv_{name}"] = captured[f"blk0_conv_{name}"].numpy()

    # Alignment heads (float32).
    with torch.inference_mode():
        alignment = model.get_alignment_logits(enc, input_features, attention_mask)
    tensors["word_timestamp_logits"] = alignment.word_timestamp_logits.float().numpy()
    tensors["word_boundary_logits"] = alignment.word_boundary_logits.float().numpy()

    # Decoder prefill on the prompt.
    bridge = model.model.multi_modal_projector(enc.last_hidden_state)
    tensors["bridge"] = bridge.numpy()
    dec_handles = []
    dec_captured = {}

    def dec_hook(name):
        def fn(_module, _inp, out):
            value = out[0] if isinstance(out, tuple) else out
            dec_captured[name] = value.detach().float()

        return fn

    decoder = model.model.decoder
    dec_handles.append(decoder.embed_tokens.register_forward_hook(dec_hook("embed")))
    if keep_layers:
        for i, layer in enumerate(decoder.layers):
            dec_handles.append(layer.register_forward_hook(dec_hook(f"dec_layer_{i}")))
        first_dec = decoder.layers[0]
        for name in ("input_layernorm", "self_attn", "post_attention_layernorm",
                     "encoder_attn", "final_layernorm", "mlp"):
            dec_handles.append(getattr(first_dec, name).register_forward_hook(dec_hook(f"dl0_{name}")))
    with torch.inference_mode():
        dec = decoder(
            input_ids=decoder_input_ids,
            encoder_hidden_states=bridge,
            encoder_attention_mask=enc.attention_mask,
            use_cache=True,
        )
    for h in dec_handles:
        h.remove()
    tensors["dec_last_hidden_state"] = dec.last_hidden_state.numpy()
    tensors["dec_embed"] = dec_captured["embed"].numpy()
    if keep_layers:
        for name in ("input_layernorm", "self_attn", "post_attention_layernorm", "encoder_attn",
                     "final_layernorm", "mlp"):
            tensors[f"dl0_{name}"] = dec_captured[f"dl0_{name}"].numpy()
    tensors["dec_logits"] = model.proj_out(dec.last_hidden_state).float().numpy()
    if keep_layers:
        for i in range(cfg.decoder_config.num_hidden_layers):
            tensors[f"dec_layer_{i}"] = dec_captured[f"dec_layer_{i}"].numpy()

    # Greedy + beam generation.
    results = {}
    with torch.inference_mode():
        greedy = model.generate(**inputs, return_dict_in_generate=True).sequences
        results["greedy_ids"] = greedy.tolist()
        results["greedy_text"] = processor.decode(greedy, skip_special_tokens=True)
        beam2 = model.generate(**inputs, num_beams=2, return_dict_in_generate=True).sequences
        results["beam2_ids"] = beam2.tolist()
        beam4 = model.generate(**inputs, num_beams=4, return_dict_in_generate=True).sequences
        results["beam4_ids"] = beam4.tolist()

    # Timestamps with both heads and CTC only.
    with torch.inference_mode():
        full = model.generate(**inputs, return_alignment_logits=True)
        ctc = model.generate(**inputs, return_word_timestamp_logits=True)
    transcripts = processor.decode(full.sequences, skip_special_tokens=True)
    results["generated_ids"] = full.sequences.tolist()
    results["generated_text"] = transcripts
    aligned = processor.align_word_timestamps(
        transcripts, full.alignment_logits, inputs["attention_mask"], language=lang
    )
    results["aligned"] = aligned
    ctc_aligned = processor.align_word_timestamps(
        transcripts, ctc.alignment_logits, inputs["attention_mask"], language=lang
    )
    results["ctc_aligned"] = ctc_aligned

    # Standalone forced alignment from the reference text.
    reference = results["greedy_text"][0]
    with torch.inference_mode():
        forced = processor.align_word_timestamps(
            reference,
            model.get_alignment_logits(enc, input_features, attention_mask),
            inputs["attention_mask"],
            language=lang,
            audio_chunk_index=inputs["audio_chunk_index"],
        )
    results["forced_reference"] = reference
    results["forced"] = forced

    index = {}
    offset = 0
    blob = bytearray()
    for name, tensor in tensors.items():
        array = np.ascontiguousarray(tensor, dtype=np.float32)
        index[name] = {"offset": offset, "shape": list(array.shape)}
        blob += array.tobytes()
        offset += array.nbytes
    (dest / "tensors.bin").write_bytes(bytes(blob))
    (dest / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    meta = {
        "model_dir": str(model_dir),
        "wav": str(wav),
        "language": lang,
        "num_frames": int(input_features.shape[1]),
        "mask_sum": int(attention_mask.sum()),
        "results": results,
    }
    (dest / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(json.dumps({"tag": tag, "text": results["greedy_text"], "dir": str(dest)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
