#!/usr/bin/env python3
"""Drop-in FP8 E4M3 + CUDA Graph FlowHead engine for GroovaMusic (libgroova_dit_fp8.so)."""
import argparse
import ctypes
import json
import os
import sys
import time
import wave
from contextlib import closing
from pathlib import Path

import torch

LIB_PATH = str(Path(__file__).resolve().parent / "libgroova_dit_fp8.so")


def _import_groova(groova_repo: str | None = None):
    repo = groova_repo or os.environ.get("GROOVA_REPO", "")
    if repo:
        p = os.path.expanduser(repo)
        if p not in sys.path:
            sys.path.insert(0, p)
    from groova import GroovaMusic, Msvae
    return GroovaMusic, Msvae


def _bf16_host_ptr(t: torch.Tensor):
    buf = t.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    return buf, ctypes.c_void_p(buf.data_ptr())


class GroovaDitFP8(torch.nn.Module):
    """Drop-in replacement for FlowHead backed by libgroova_dit_fp8.so (FP8 E4M3 + CUDA Graph)."""

    def __init__(self, orig_flow_head: torch.nn.Module, lib_path: str = LIB_PATH):
        super().__init__()
        self.lib = ctypes.CDLL(lib_path)
        self.lib.groova_dit_create.restype = ctypes.c_void_p
        self.lib.groova_dit_set_io_weights.restype = ctypes.c_int
        self.lib.groova_dit_set_layer_weights.restype = ctypes.c_int
        self.lib.groova_dit_capture_graph.restype = ctypes.c_int
        self.lib.groova_dit_forward_dev.restype = ctypes.c_int
        self.lib.groova_dit_forward_dev.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]

        self.handle = self.lib.groova_dit_create()
        if not self.handle:
            raise RuntimeError("groova_dit_create() failed")

        io_tensors = [
            orig_flow_head.in_proj.weight, orig_flow_head.in_proj.bias,
            orig_flow_head.cond_proj.weight, orig_flow_head.cond_proj.bias,
            orig_flow_head.out_proj.weight, orig_flow_head.out_proj.bias,
            orig_flow_head.time_mlp.linear_1.weight, orig_flow_head.time_mlp.linear_1.bias,
            orig_flow_head.time_mlp.linear_2.weight, orig_flow_head.time_mlp.linear_2.bias,
            orig_flow_head.delta_time_mlp.linear_1.weight, orig_flow_head.delta_time_mlp.linear_1.bias,
            orig_flow_head.delta_time_mlp.linear_2.weight, orig_flow_head.delta_time_mlp.linear_2.bias,
            orig_flow_head.decoder.norm.weight,
        ]
        keep, ptrs = [], []
        for t in io_tensors:
            b, p = _bf16_host_ptr(t)
            keep.append(b)
            ptrs.append(p)
        if self.lib.groova_dit_set_io_weights(ctypes.c_void_p(self.handle), *ptrs) != 0:
            raise RuntimeError("groova_dit_set_io_weights() failed")

        for idx, layer in enumerate(orig_flow_head.decoder.layers):
            lt = [
                layer.input_layernorm.weight,
                layer.post_attention_layernorm.weight,
                layer.self_attn.q_proj.weight,
                layer.self_attn.k_proj.weight,
                layer.self_attn.v_proj.weight,
                layer.self_attn.o_proj.weight,
                layer.mlp.gate_proj.weight,
                layer.mlp.up_proj.weight,
                layer.mlp.down_proj.weight,
            ]
            lkeep, lptrs = [], []
            for t in lt:
                b, p = _bf16_host_ptr(t)
                lkeep.append(b)
                lptrs.append(p)
            if self.lib.groova_dit_set_layer_weights(ctypes.c_void_p(self.handle), ctypes.c_int(idx), *lptrs) != 0:
                raise RuntimeError(f"groova_dit_set_layer_weights({idx}) failed")

        if self.lib.groova_dit_capture_graph(ctypes.c_void_p(self.handle)) != 0:
            raise RuntimeError("groova_dit_capture_graph() failed")
        self._out_buf = torch.empty((2, 64, 4), device="cuda", dtype=torch.bfloat16)

    def forward(self, x, mu, t, cond, dt):
        x = x.to(dtype=torch.bfloat16).contiguous()
        mu = mu.to(dtype=torch.bfloat16).contiguous()
        t = t.to(dtype=torch.bfloat16).contiguous()
        cond = cond.to(dtype=torch.bfloat16).contiguous()
        dt = dt.to(dtype=torch.bfloat16).contiguous()
        torch.cuda.current_stream().synchronize()
        rc = self.lib.groova_dit_forward_dev(
            ctypes.c_void_p(self.handle),
            ctypes.c_void_p(x.data_ptr()),
            ctypes.c_void_p(mu.data_ptr()),
            ctypes.c_void_p(t.data_ptr()),
            ctypes.c_void_p(cond.data_ptr()),
            ctypes.c_void_p(dt.data_ptr()),
            ctypes.c_void_p(self._out_buf.data_ptr()),
        )
        if rc != 0:
            raise RuntimeError("groova_dit_forward_dev() failed")
        return self._out_buf.clone()


def load_uncompiled_groova(GroovaMusic, model_dir: Path):
    """Load GroovaMusic without torch.compile so startup is instant."""
    orig_compile = torch.compile
    torch.compile = lambda m, *a, **kw: m
    try:
        gm = GroovaMusic(model_dir, backend="native")
    finally:
        torch.compile = orig_compile
    return gm


def verify_against_bf16(gm):
    orig = gm.model.feat_decoder.estimator
    fp8 = GroovaDitFP8(orig)
    torch.manual_seed(42)
    x = torch.randn((2, 64, 4), device="cuda", dtype=torch.bfloat16)
    mu = torch.randn((2, 3072), device="cuda", dtype=torch.bfloat16)
    t = torch.tensor([0.5, 0.5], device="cuda", dtype=torch.bfloat16)
    cond = torch.randn((2, 64, 16), device="cuda", dtype=torch.bfloat16)
    dt = torch.zeros((2,), device="cuda", dtype=torch.bfloat16)

    with torch.inference_mode():
        ref = orig(x, mu, t, cond, dt)
        got = fp8(x, mu, t, cond, dt)
        torch.cuda.synchronize()

        cos = torch.nn.functional.cosine_similarity(ref.float().flatten(), got.float().flatten(), dim=0).item()
        max_err = (ref.float() - got.float()).abs().max().item()
        mean_err = (ref.float() - got.float()).abs().mean().item()

        t0 = time.perf_counter()
        for _ in range(100):
            orig(x, mu, t, cond, dt)
        torch.cuda.synchronize()
        py_ms = (time.perf_counter() - t0) * 1000.0 / 100.0

        t0 = time.perf_counter()
        for _ in range(100):
            fp8(x, mu, t, cond, dt)
        torch.cuda.synchronize()
        cu_ms = (time.perf_counter() - t0) * 1000.0 / 100.0

    alloc_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
    res_gib = torch.cuda.max_memory_reserved() / (1024 ** 3)
    print(f"VERIFY FlowHead BF16 vs FP8-CUDA-Graph: cosine={cos:.6f} mean_err={mean_err:.5f} max_err={max_err:.5f}")
    print(f"SPEED  FlowHead: PyTorch-BF16={py_ms:.3f} ms/step  vs  CUDA-FP8-Graph={cu_ms:.3f} ms/step  ({py_ms/cu_ms:.2f}x speedup)")
    print(f"VRAM   Peak CUDA memory: allocated={alloc_gib:.2f} GiB  reserved={res_gib:.2f} GiB")
    return fp8


def main():
    ap = argparse.ArgumentParser(description="Run GroovaMusic with the FP8 E4M3 CUDA-Graph FlowHead engine.")
    ap.add_argument("--model-dir", type=Path, required=True, help="Path to local inclusionAI/GroovaMusic weights")
    ap.add_argument("--groova-repo", type=str, default=None, help="Optional path to GroovaMusic source repo (or set GROOVA_REPO)")
    ap.add_argument("--input", type=Path, help="JSON file containing style_prompt and lyrics")
    ap.add_argument("--output-dir", type=Path, help="Output directory for song.wav")
    ap.add_argument("--cot", action="store_true", help="Enable ABC-notation chain-of-thought planning")
    ap.add_argument("--streaming", action="store_true", help="Stream decoded audio chunks to WAV")
    ap.add_argument("--verify", action="store_true", help="Verify numerical parity and step timing against PyTorch BF16")
    args = ap.parse_args()

    GroovaMusic, Msvae = _import_groova(args.groova_repo)

    t_load = time.perf_counter()
    gm = load_uncompiled_groova(GroovaMusic, args.model_dir)
    print(f"Loaded base model in {time.perf_counter() - t_load:.2f}s", flush=True)

    if args.verify:
        fp8 = verify_against_bf16(gm)
    else:
        fp8 = GroovaDitFP8(gm.model.feat_decoder.estimator)

    gm.model.feat_decoder.estimator = fp8
    torch.cuda.empty_cache()

    if not args.input or not args.output_dir:
        return

    prompt = json.loads(args.input.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    song_path = args.output_dir / "song.wav"

    t0 = time.perf_counter()
    opts = {"style_prompt": prompt["style_prompt"], "lyrics": prompt["lyrics"], "cot": args.cot}
    if args.streaming:
        stream = gm.generate_stream(**opts)
        with closing(stream), wave.open(str(song_path), "wb") as wav:
            wav.setparams((Msvae.channels, 2, Msvae.sample_rate, 0, "NONE", "not compressed"))
            for index, (waveform, final) in enumerate(stream):
                chunk = Msvae(Msvae.encode(waveform, normalize=False), index, final)
                wav.writeframes(chunk.pcm)
                print(f"Decoded chunk {chunk.index + 1} ({chunk.duration:.2f}s) at t={time.perf_counter()-t0:.1f}s", flush=True)
    else:
        waveform = gm.generate(**opts)
        Msvae(Msvae.encode(waveform, normalize=True)).save(song_path)
    print(f"TOTAL generation took {time.perf_counter() - t0:.2f}s -> {song_path}", flush=True)


if __name__ == "__main__":
    main()
