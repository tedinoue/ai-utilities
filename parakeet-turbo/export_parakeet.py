#!/usr/bin/env python3
"""Export NVIDIA Parakeet-TDT-0.6B-v3 into a single mmap-ready binary (.ptb)
for Parakeet-Turbo (C++/CUDA), plus golden reference tensors for layer-by-layer parity checks.

Binary layout (.ptb):
  [0..4]   magic = b"PKTB"
  [4..8]   version = uint32(1)
  [8..16]  header_len = uint64 (length of UTF-8 JSON header)
  [16..]   JSON header (config, vocab list, tensor directory [{name, dtype, shape, offset, nbytes}])
  [pad to 64-byte boundary]
  raw tensor bytes (each tensor 64-byte aligned from start of data section)
"""
import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import nemo.collections.asr as nemo_asr


def fold_batchnorm(w_bn: torch.Tensor, b_bn: torch.Tensor, mean: torch.Tensor, var: torch.Tensor, eps: float = 1e-5):
    scale = w_bn / torch.sqrt(var + eps)
    shift = b_bn - mean * scale
    return scale.float().contiguous(), shift.float().contiguous()


def to_bf16_bytes(t: torch.Tensor) -> bytes:
    return t.detach().cpu().to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()


def to_f32_bytes(t: torch.Tensor) -> bytes:
    return t.detach().cpu().float().contiguous().numpy().tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="./weights")
    ap.add_argument("--golden-wav", default="")
    ap.add_argument("--golden-dir", default="./golden")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    golden_dir = Path(args.golden_dir)
    if args.golden_wav:
        golden_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    m = nemo_asr.models.ASRModel.from_pretrained("nvidia/parakeet-tdt-0.6b-v3").eval()
    print(f"Loaded NeMo model in {time.perf_counter()-t0:.2f}s")

    sd = m.state_dict()
    vocab = list(m.cfg.joint.vocabulary)
    assert len(vocab) == 8192, f"Expected 8192 vocab, got {len(vocab)}"

    # Check exact featurizer & encoder hyperparameters
    feat = m.preprocessor.featurizer
    cfg = {
        "model": "nvidia/parakeet-tdt-0.6b-v3",
        "sample_rate": int(m.cfg.preprocessor.sample_rate),
        "n_fft": int(feat.n_fft),
        "win_length": int(feat.win_length),
        "hop_length": int(feat.hop_length),
        "n_mels": int(m.cfg.preprocessor.features),
        "preemph": float(feat.preemph),
        "log_zero_guard": float(feat.log_zero_guard_value),
        "subsampling_factor": int(m.cfg.encoder.subsampling_factor),
        "conv_channels": int(m.cfg.encoder.subsampling_conv_channels),
        "n_layers": int(m.cfg.encoder.n_layers),
        "d_model": int(m.cfg.encoder.d_model),
        "d_ff": int(m.cfg.encoder.d_model * m.cfg.encoder.ff_expansion_factor),
        "n_heads": int(m.cfg.encoder.n_heads),
        "conv_kernel": int(m.cfg.encoder.conv_kernel_size),
        "pred_hidden": int(m.cfg.decoder.prednet.pred_hidden),
        "pred_layers": int(m.cfg.decoder.prednet.pred_rnn_layers),
        "joint_hidden": int(m.cfg.joint.jointnet.joint_hidden),
        "vocab_size": len(vocab),
        "blank_id": len(vocab),
        "durations": [0, 1, 2, 3, 4],
        "frame_sec": (int(feat.hop_length) * int(m.cfg.encoder.subsampling_factor)) / float(m.cfg.preprocessor.sample_rate),
    }

    # Collect tensors in clean canonical order
    tensors: list[tuple[str, str, list[int], bytes]] = []

    def add_f32(name: str, t: torch.Tensor):
        t = t.detach().cpu().float().contiguous()
        tensors.append((name, "f32", list(t.shape), to_f32_bytes(t)))

    def add_bf16(name: str, t: torch.Tensor):
        t = t.detach().cpu().contiguous()
        tensors.append((name, "bf16", list(t.shape), to_bf16_bytes(t)))

    # 1. Preprocessor buffers (exact Hann window + Slaney mel filterbank)
    add_f32("prep.window", feat.window)
    add_f32("prep.fb", feat.fb.squeeze(0))  # [128, 257]

    # 2. Pre-encoder (ConvSubsampling) — small, keep FP32 for exact subsampling + BF16 for out linear
    add_f32("pre.conv0.w", sd["encoder.pre_encode.conv.0.weight"])  # [256, 1, 3, 3]
    add_f32("pre.conv0.b", sd["encoder.pre_encode.conv.0.bias"])
    add_f32("pre.conv2.w", sd["encoder.pre_encode.conv.2.weight"])  # [256, 1, 3, 3]
    add_f32("pre.conv2.b", sd["encoder.pre_encode.conv.2.bias"])
    add_f32("pre.conv3.w", sd["encoder.pre_encode.conv.3.weight"].squeeze(-1).squeeze(-1))  # [256, 256]
    add_f32("pre.conv3.b", sd["encoder.pre_encode.conv.3.bias"])
    add_f32("pre.conv5.w", sd["encoder.pre_encode.conv.5.weight"])  # [256, 1, 3, 3]
    add_f32("pre.conv5.b", sd["encoder.pre_encode.conv.5.bias"])
    add_f32("pre.conv6.w", sd["encoder.pre_encode.conv.6.weight"].squeeze(-1).squeeze(-1))  # [256, 256]
    add_f32("pre.conv6.b", sd["encoder.pre_encode.conv.6.bias"])
    add_bf16("pre.out.w", sd["encoder.pre_encode.out.weight"])      # [1024, 4096]
    add_f32("pre.out.b", sd["encoder.pre_encode.out.bias"])

    # 3. 24 Conformer layers (BF16 GEMM weights, FP32 norms/pos_biases/dwconv/folded-BN)
    for i in range(cfg["n_layers"]):
        p = f"encoder.layers.{i}."
        outp = f"L{i}."
        add_f32(outp + "norm_ff1.w", sd[p + "norm_feed_forward1.weight"])
        add_f32(outp + "norm_ff1.b", sd[p + "norm_feed_forward1.bias"])
        add_bf16(outp + "ff1.w1", sd[p + "feed_forward1.linear1.weight"])
        add_bf16(outp + "ff1.w2", sd[p + "feed_forward1.linear2.weight"])

        add_f32(outp + "norm_att.w", sd[p + "norm_self_att.weight"])
        add_f32(outp + "norm_att.b", sd[p + "norm_self_att.bias"])
        add_bf16(outp + "att.wq", sd[p + "self_attn.linear_q.weight"])
        add_bf16(outp + "att.wk", sd[p + "self_attn.linear_k.weight"])
        add_bf16(outp + "att.wv", sd[p + "self_attn.linear_v.weight"])
        add_bf16(outp + "att.wo", sd[p + "self_attn.linear_out.weight"])
        add_bf16(outp + "att.wp", sd[p + "self_attn.linear_pos.weight"])
        add_f32(outp + "att.bu", sd[p + "self_attn.pos_bias_u"])
        add_f32(outp + "att.bv", sd[p + "self_attn.pos_bias_v"])

        add_f32(outp + "norm_conv.w", sd[p + "norm_conv.weight"])
        add_f32(outp + "norm_conv.b", sd[p + "norm_conv.bias"])
        add_bf16(outp + "conv.pw1", sd[p + "conv.pointwise_conv1.weight"].squeeze(-1))  # [2048, 1024]
        add_f32(outp + "conv.dw", sd[p + "conv.depthwise_conv.weight"].squeeze(1))      # [1024, 9]
        bn_s, bn_b = fold_batchnorm(
            sd[p + "conv.batch_norm.weight"],
            sd[p + "conv.batch_norm.bias"],
            sd[p + "conv.batch_norm.running_mean"],
            sd[p + "conv.batch_norm.running_var"],
            eps=float(m.encoder.layers[i].conv.batch_norm.eps),
        )
        add_f32(outp + "conv.bn_s", bn_s)
        add_f32(outp + "conv.bn_b", bn_b)
        add_bf16(outp + "conv.pw2", sd[p + "conv.pointwise_conv2.weight"].squeeze(-1))  # [1024, 1024]

        add_f32(outp + "norm_ff2.w", sd[p + "norm_feed_forward2.weight"])
        add_f32(outp + "norm_ff2.b", sd[p + "norm_feed_forward2.bias"])
        add_bf16(outp + "ff2.w1", sd[p + "feed_forward2.linear1.weight"])
        add_bf16(outp + "ff2.w2", sd[p + "feed_forward2.linear2.weight"])

        add_f32(outp + "norm_out.w", sd[p + "norm_out.weight"])
        add_f32(outp + "norm_out.b", sd[p + "norm_out.bias"])

    # 4. TDT Prediction LSTM + Joint Network (small ~22M params — keep FP32 for exact decoding!)
    add_f32("dec.embed", sd["decoder.prediction.embed.weight"])  # [8193, 640]
    for li in range(cfg["pred_layers"]):
        add_f32(f"dec.l{li}.w_ih", sd[f"decoder.prediction.dec_rnn.lstm.weight_ih_l{li}"])
        add_f32(f"dec.l{li}.w_hh", sd[f"decoder.prediction.dec_rnn.lstm.weight_hh_l{li}"])
        # PyTorch LSTM adds bias_ih + bias_hh
        b = sd[f"decoder.prediction.dec_rnn.lstm.bias_ih_l{li}"] + sd[f"decoder.prediction.dec_rnn.lstm.bias_hh_l{li}"]
        add_f32(f"dec.l{li}.b", b)

    add_f32("joint.enc.w", sd["joint.enc.weight"])          # [640, 1024]
    add_f32("joint.enc.b", sd["joint.enc.bias"])            # [640]
    add_f32("joint.pred.w", sd["joint.pred.weight"])        # [640, 640]
    add_f32("joint.pred.b", sd["joint.pred.bias"])          # [640]
    add_f32("joint.out.w", sd["joint.joint_net.2.weight"])  # [8198, 640]
    add_f32("joint.out.b", sd["joint.joint_net.2.bias"])    # [8198]

    # Build aligned tensor directory
    directory = []
    offset = 0
    for name, dtype, shape, raw in tensors:
        aligned = (offset + 63) & ~63
        directory.append({"name": name, "dtype": dtype, "shape": shape, "offset": aligned, "nbytes": len(raw)})
        offset = aligned + len(raw)

    header_obj = {"config": cfg, "vocab": vocab, "tensors": directory}
    header_bytes = json.dumps(header_obj, ensure_ascii=False).encode("utf-8")

    ptb_path = out_dir / "parakeet_tdt_0.6b_v3.ptb"
    with open(ptb_path, "wb") as f:
        f.write(b"PKTB")
        f.write(struct.pack("<IQ", 1, len(header_bytes)))
        f.write(header_bytes)
        cur = 16 + len(header_bytes)
        data_start = (cur + 63) & ~63
        if data_start > cur:
            f.write(b"\x00" * (data_start - cur))
        rel = 0
        for entry, (_, _, _, raw) in zip(directory, tensors):
            if entry["offset"] > rel:
                f.write(b"\x00" * (entry["offset"] - rel))
                rel = entry["offset"]
            f.write(raw)
            rel += len(raw)
    print(f"Exported {ptb_path} ({ptb_path.stat().st_size / (1024**2):.1f} MB, {len(tensors)} tensors)")

    # 5. Export golden reference tensors on a 15s singing clip (20s..35s of Leave the Wine Out)
    if Path(args.golden_wav).is_file():
        wav, sr = sf.read(args.golden_wav, dtype="float32")
        assert sr == 16000
        clip = wav[20 * sr : 35 * sr].copy()
        sf.write(golden_dir / "clip_15s.wav", clip, sr)

        m = m.cuda()
        with torch.inference_mode():
            sig = torch.from_numpy(clip).unsqueeze(0).cuda()
            sig_len = torch.tensor([len(clip)], dtype=torch.long, device="cuda")
            # Disable dither for deterministic parity check
            m.preprocessor.featurizer.dither = 0.0
            mel, mel_len = m.preprocessor(input_signal=sig, length=sig_len)
            # Capture pre_encode, layer0, and full encoder output
            x = mel.transpose(1, 2)  # [1, T, 128]
            x_pre, enc_len = m.encoder.pre_encode(x=x, lengths=mel_len)
            x_pe, pos_emb = m.encoder.pos_enc(x=x_pre)
            l0_out = m.encoder.layers[0](x=x_pe, att_mask=None, pos_emb=pos_emb, pad_mask=None)
            enc_out, enc_len2 = m.encoder(audio_signal=mel, length=mel_len)
            # Also capture exact NeMo transcribe output on clip_15s.wav
            hyp = m.transcribe([str(golden_dir / "clip_15s.wav")], timestamps=True)[0]

        np.save(golden_dir / "mel.npy", mel[0].cpu().numpy())            # [128, T_mel]
        np.save(golden_dir / "pre_encode.npy", x_pre[0].cpu().numpy())   # [T_enc, 1024]
        np.save(golden_dir / "pos_emb.npy", pos_emb[0].cpu().numpy())    # [2*T_enc-1, 1024]
        np.save(golden_dir / "layer0.npy", l0_out[0].cpu().numpy())      # [T_enc, 1024]
        np.save(golden_dir / "enc_out.npy", enc_out[0].transpose(0, 1).cpu().numpy())  # [T_enc, 1024]

        gold_meta = {
            "mel_shape": list(mel[0].shape),
            "enc_shape": [int(enc_out.shape[2]), int(enc_out.shape[1])],
            "text": hyp.text,
            "words": hyp.timestamp.get("word", []) if hasattr(hyp, "timestamp") else [],
        }
        (golden_dir / "golden.json").write_text(json.dumps(gold_meta, indent=2), encoding="utf-8")
        print(f"Saved golden reference in {golden_dir}: mel={gold_meta['mel_shape']}, enc={gold_meta['enc_shape']}")
        print(f"Golden text: {gold_meta['text']!r}")


if __name__ == "__main__":
    main()
