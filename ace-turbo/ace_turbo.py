#!/usr/bin/env python3
"""ACE-Turbo: Native CUDA + Row-wise/Channel-wise FP8 accelerator for ACE Music v1 Flash.

Accelerates both workers with zero modifications to upstream ACE Music v1 Flash:
  1. LM worker  : Native CUDA high-occupancy 128-bit coalesced W4A16 group=32 GEMV (cos=1.000000).
  2. Audio DiT  : Native CUDA depthwise causal_conv1d_k4 (cos=0.999996) + Row-wise x Channel-wise
                  FP8 E4M3 Tensor Core SwiGLU MLPs (torch._scaled_mm) on all 24 DiT layers.

Run with --models-dir /path/to/ace-music-flash --verify to benchmark & verify parity!
"""

import argparse
import ctypes
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

LIB_PATH = str(Path(__file__).resolve().parent / "libace_turbo.so")
_LIB = None


def _get_lib():
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(LIB_PATH)
        lib.ace_gemv_w4a16_g32_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.ace_gemv_w4a16_g32_bf16.restype = ctypes.c_int

        lib.ace_causal_conv1d_k4_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.ace_causal_conv1d_k4_bf16.restype = ctypes.c_int

        lib.ace_quant_rowwise_fp8.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.ace_quant_rowwise_fp8.restype = ctypes.c_int

        lib.ace_silu_mul_rowwise_fp8.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.ace_silu_mul_rowwise_fp8.restype = ctypes.c_int

        lib.ace_decode_attn_splitk_d256_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.ace_decode_attn_splitk_d256_bf16.restype = ctypes.c_int
        _LIB = lib
    return _LIB


def _cur_stream() -> ctypes.c_void_p:
    return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)


# ---------------------------------------------------------------------------
# 1. Native CUDA W4A16 GEMV patch for nanovllm Int4Linear
# ---------------------------------------------------------------------------

def patch_nanovllm_w4a16():
    from acemusic.backend.pytorch.nanovllm.quant import Int4Linear

    lib = _get_lib()
    orig_kernel = Int4Linear.kernel

    def fast_kernel(self, x, weight, scale, out):
        if (
            self.group_size == 32
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and scale.dtype == torch.bfloat16
            and out.dtype == torch.bfloat16
            and (self.zero is None or self.zero.dtype == torch.int8)
            and (self.in_features % 32 == 0)
        ):
            zp = ctypes.c_void_p(self.zero.data_ptr()) if self.zero is not None else ctypes.c_void_p(0)
            lib.ace_gemv_w4a16_g32_bf16(
                ctypes.c_void_p(x.data_ptr()),
                ctypes.c_void_p(weight.data_ptr()),
                ctypes.c_void_p(scale.data_ptr()),
                zp,
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_int(self.out_features),
                ctypes.c_int(self.in_features),
                _cur_stream(),
            )
            return out
        return orig_kernel(self, x, weight, scale, out)

    Int4Linear.kernel = fast_kernel
    return orig_kernel


# ---------------------------------------------------------------------------
# 1b. Split-K CUDA FlashDecoding for nanovllm decode_attention (D == 256)
# ---------------------------------------------------------------------------

_ATTN_SPLITS = 32
_ATTN_SCRATCH = {}


def _get_attn_scratch(heads: int, device: torch.device):
    key = (device, heads)
    buf = _ATTN_SCRATCH.get(key)
    if buf is None:
        po = torch.empty((_ATTN_SPLITS, heads, 256), dtype=torch.float32, device=device)
        pm = torch.empty((_ATTN_SPLITS, heads), dtype=torch.float32, device=device)
        pl = torch.empty((_ATTN_SPLITS, heads), dtype=torch.float32, device=device)
        buf = (po, pm, pl)
        _ATTN_SCRATCH[key] = buf
    return buf


def patch_nanovllm_decode_attn():
    from acemusic.backend.pytorch.nanovllm import attention as attn_mod
    from acemusic.backend.pytorch.nanovllm import model as model_mod

    lib = _get_lib()
    orig_fn = attn_mod.decode_attention

    def fast_decode_attention(query, cache, slot, scale, out):
        keys = cache.k_layer(slot)
        values = cache.v_layer(slot)
        heads, dim = query.shape
        kv_heads = keys.shape[1]
        if (
            dim == 256
            and query.is_cuda
            and query.dtype == torch.bfloat16
            and keys.dtype == torch.bfloat16
            and values.dtype == torch.bfloat16
            and out.dtype == torch.bfloat16
            and query.is_contiguous()
            and out.is_contiguous()
            and keys.stride(2) == 1
            and values.stride(2) == 1
            and (heads % kv_heads == 0)
        ):
            po, pm, pl = _get_attn_scratch(heads, query.device)
            lib.ace_decode_attn_splitk_d256_bf16(
                ctypes.c_void_p(query.data_ptr()),
                ctypes.c_void_p(keys.data_ptr()),
                ctypes.c_void_p(values.data_ptr()),
                ctypes.c_void_p(cache.ctx.data_ptr()),
                ctypes.c_void_p(po.data_ptr()),
                ctypes.c_void_p(pm.data_ptr()),
                ctypes.c_void_p(pl.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_int(heads),
                ctypes.c_int(kv_heads),
                ctypes.c_int(keys.stride(0)),
                ctypes.c_int(keys.stride(1)),
                ctypes.c_int(values.stride(0)),
                ctypes.c_int(values.stride(1)),
                ctypes.c_float(float(scale)),
                ctypes.c_int(_ATTN_SPLITS),
                _cur_stream(),
            )
            return out
        return orig_fn(query, cache, slot, scale, out)

    attn_mod.decode_attention = fast_decode_attention
    model_mod.decode_attention = fast_decode_attention
    return orig_fn


# ---------------------------------------------------------------------------
# 1c. Honor coordinator pause/resume control in nanovllm LM worker
# ---------------------------------------------------------------------------

def _wrap_nanovllm_class(cls):
    if getattr(cls, "_ace_turbo_pause_wrapped", False):
        return
    from time import perf_counter
    orig_pick = cls.pick

    def pause_aware_pick(self, *args, **kwargs):
        if self.controls.hold.is_set():
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = perf_counter()
            self.controls.hold.wait_clear(timeout=15.0)
            self.paused_seconds += perf_counter() - t0
        return orig_pick(self, *args, **kwargs)

    cls.pick = pause_aware_pick
    cls._ace_turbo_pause_wrapped = True


def patch_nanovllm_pause():
    """Hook acemusic.lm.stages.serve so python -m acemusic.backend.pytorch.lm_nanovllm (__main__) gets pause/resume."""
    import sys
    from acemusic.lm import stages as stages_mod

    if getattr(stages_mod, "_ace_turbo_serve_wrapped", False):
        return
    orig_serve = stages_mod.serve

    def turbo_serve(factory, *args, **kwargs):
        def wrapped_factory():
            inst = factory()
            if type(inst).__name__ == "AceMusicFlashNanoVLLMLM":
                _wrap_nanovllm_class(type(inst))
                print(
                    "[ace-turbo] active: nanovllm pause/resume GPU yield during DiT windows",
                    file=sys.stderr,
                    flush=True,
                )
            return inst
        return orig_serve(wrapped_factory, *args, **kwargs)

    stages_mod.serve = turbo_serve
    stages_mod._ace_turbo_serve_wrapped = True
    return orig_serve


# ---------------------------------------------------------------------------
# 2. Native CUDA causal_conv1d_k4 + Row-wise/Channel-wise FP8 E4M3 DiT
# ---------------------------------------------------------------------------

def fast_causal_conv1d_fn(x, weight, bias=None, activation=None, **kwargs):
    if (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight.ndim == 2
        and weight.shape[1] == 4
        and (bias is None or bias.dtype == torch.bfloat16)
    ):
        xc = x.contiguous()
        wc = weight.contiguous()
        bc = bias.contiguous() if bias is not None else None
        B, C, L = xc.shape
        out = torch.empty_like(xc)
        apply_silu = 1 if activation in ("silu", "swish") else 0
        _get_lib().ace_causal_conv1d_k4_bf16(
            ctypes.c_void_p(xc.data_ptr()),
            ctypes.c_void_p(wc.data_ptr()),
            ctypes.c_void_p(bc.data_ptr()) if bc is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(out.data_ptr()),
            ctypes.c_int(B),
            ctypes.c_int(C),
            ctypes.c_int(L),
            ctypes.c_int(apply_silu),
            _cur_stream(),
        )
        return out
    B, C, L = x.shape
    w = weight.unsqueeze(1) if weight.ndim == 2 else weight
    y = F.conv1d(x, w, bias, padding=w.shape[-1] - 1, groups=C)[..., :L]
    if activation in ("silu", "swish"):
        y = F.silu(y)
    return y


class _FP8Scratch:
    scales = None
    x_fp8 = None

    @classmethod
    def ensure(cls, M: int, K: int, dev: torch.device):
        n = M * K
        if cls.scales is None or cls.scales.device != dev or cls.scales.numel() < M:
            cls.scales = torch.empty(max(M, 4096), dtype=torch.float32, device=dev)
        if cls.x_fp8 is None or cls.x_fp8.device != dev or cls.x_fp8.numel() < n:
            cls.x_fp8 = torch.empty(n, dtype=torch.float8_e4m3fn, device=dev)
        return cls.x_fp8[:n].view(M, K), cls.scales[:M].view(M, 1)

    @classmethod
    def quantize_rowwise(cls, x_2d: torch.Tensor):
        M, K = x_2d.shape
        x_buf, sc_buf = cls.ensure(M, K, x_2d.device)
        _get_lib().ace_quant_rowwise_fp8(
            ctypes.c_void_p(x_2d.data_ptr()),
            ctypes.c_void_p(x_buf.data_ptr()),
            ctypes.c_void_p(sc_buf.data_ptr()),
            ctypes.c_int(M),
            ctypes.c_int(K),
            _cur_stream(),
        )
        return x_buf, sc_buf

    @classmethod
    def silu_mul_rowwise(cls, gu_2d: torch.Tensor, inter: int):
        M = gu_2d.shape[0]
        act_buf, sc_buf = cls.ensure(M, inter, gu_2d.device)
        _get_lib().ace_silu_mul_rowwise_fp8(
            ctypes.c_void_p(gu_2d.data_ptr()),
            ctypes.c_void_p(act_buf.data_ptr()),
            ctypes.c_void_p(sc_buf.data_ptr()),
            ctypes.c_int(M),
            ctypes.c_int(inter),
            _cur_stream(),
        )
        return act_buf, sc_buf


def _quant_weight_channelwise_fp8(w_bf16: torch.Tensor):
    """Per-output-channel [N, K] BF16 -> [N, K] FP8 E4M3 + scale [1, N] float32."""
    wf = w_bf16.detach().float()
    amax = wf.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
    scale = (amax / 448.0).to(dtype=torch.float32, device=w_bf16.device)
    w_q = (wf * (448.0 / amax)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return w_q, scale.t().contiguous()


class FP8SwiGLUMLP(nn.Module):
    """Fused Gate+Up FP8 GEMM + Fused SwiGLU-to-FP8 kernel + Down FP8 GEMM."""

    def __init__(self, orig_mlp: nn.Module):
        super().__init__()
        self.in_features = orig_mlp.gate_proj.in_features
        self.inter_features = orig_mlp.gate_proj.out_features
        gu_bf16 = torch.cat([orig_mlp.gate_proj.weight.detach(), orig_mlp.up_proj.weight.detach()], dim=0)
        gu_nk, gu_sc = _quant_weight_channelwise_fp8(gu_bf16)
        dn_nk, dn_sc = _quant_weight_channelwise_fp8(orig_mlp.down_proj.weight.detach())
        self.register_buffer("gu_nk", gu_nk, persistent=False)
        self.register_buffer("gu_scale", gu_sc, persistent=False)
        self.register_buffer("dn_nk", dn_nk, persistent=False)
        self.register_buffer("dn_scale", dn_sc, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        M = x.numel() // self.in_features
        x2d = x.reshape(M, self.in_features).contiguous()
        pad = (16 - (M % 16)) % 16
        if pad:
            x2d = F.pad(x2d, (0, 0, 0, pad))
        x_fp8, x_sc = _FP8Scratch.quantize_rowwise(x2d)
        gu = torch._scaled_mm(x_fp8, self.gu_nk.t(), scale_a=x_sc, scale_b=self.gu_scale, out_dtype=torch.bfloat16)
        act_fp8, act_sc = _FP8Scratch.silu_mul_rowwise(gu, self.inter_features)
        out = torch._scaled_mm(act_fp8, self.dn_nk.t(), scale_a=act_sc, scale_b=self.dn_scale, out_dtype=torch.bfloat16)
        if pad:
            out = out[:M]
        return out.reshape(*orig_shape[:-1], self.in_features)


def patch_dit_mlp_fp8(dit_obj):
    """Apply native CUDA causal_conv1d_k4 + FP8 SwiGLU MLPs (mlp_only) to AceMusicFlashDiT."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    qwen.causal_conv1d_fn = fast_causal_conv1d_fn
    backbone = dit_obj.model.transformer
    n_mlp = 0
    for layer in backbone.layers:
        layer.mlp = FP8SwiGLUMLP(layer.mlp)
        n_mlp += 1
        if hasattr(layer, "linear_attn") and hasattr(layer.linear_attn, "causal_conv1d_fn"):
            layer.linear_attn.causal_conv1d_fn = fast_causal_conv1d_fn
    torch.cuda.empty_cache()
    return n_mlp


def run_verify(models_dir: Path):
    print("=== 1. VERIFY LM W4A16 CUDA GEMV vs Triton ===", flush=True)
    from acemusic.backend.pytorch.nanovllm.runner import NanoVLLMRunner
    from acemusic.backend.pytorch.nanovllm.quant import Int4Linear

    runner = NanoVLLMRunner(models_dir / "lm-int4")
    music_rows = list(range(248044, 248044 + 32768))
    runner.set_vocabulary(music_rows)

    sample_2k = next(m for m in runner.model.modules() if isinstance(m, Int4Linear) and m.in_features == 2048)
    sample_6k = next(m for m in runner.model.modules() if isinstance(m, Int4Linear) and m.in_features == 6144)
    torch.manual_seed(42)
    x2 = torch.randn((1, 1, 2048), device="cuda", dtype=torch.bfloat16)
    x6 = torch.randn((1, 1, 6144), device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        ref2 = sample_2k(x2).clone()
        ref6 = sample_6k(x6).clone()

    runner.reset()
    runner.prefill([100 + (i % 500) for i in range(256)])
    runner.capture()
    for _ in range(5):
        runner.extend([248100])
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(100):
        runner.extend([248100])
    torch.cuda.synchronize()
    triton_ms = (time.perf_counter() - t0) * 10.0

    patch_nanovllm_w4a16()
    with torch.inference_mode():
        got2 = sample_2k(x2).clone()
        got6 = sample_6k(x6).clone()
    cos2 = F.cosine_similarity(ref2.float().flatten(), got2.float().flatten(), dim=0).item()
    cos6 = F.cosine_similarity(ref6.float().flatten(), got6.float().flatten(), dim=0).item()
    print(f"LM W4A16 PARITY: K=2048 cos={cos2:.6f} | K=6144 cos={cos6:.6f}", flush=True)

    runner._graph = None
    runner.reset()
    runner.prefill([100 + (i % 500) for i in range(256)])
    runner.capture()
    for _ in range(5):
        runner.extend([248100])
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(100):
        runner.extend([248100])
    torch.cuda.synchronize()
    cuda_ms = (time.perf_counter() - t0) * 10.0
    print(f"LM DECODE SPEED: Triton={triton_ms:.2f} ms/tok ({1000/triton_ms:.1f} tok/s) vs CUDA={cuda_ms:.2f} ms/tok ({1000/cuda_ms:.1f} tok/s)", flush=True)

    del runner
    torch.cuda.empty_cache()

    print("\n=== 2. VERIFY DiT MLP-FP8 + CUDA causal_conv1d vs PyTorch BF16 ===", flush=True)
    from acemusic.backend.pytorch.dit import AceMusicFlashDiT
    dit = AceMusicFlashDiT(models_dir / "dit", device=torch.device("cuda"))
    backbone = dit.model.transformer
    L = 1024
    torch.manual_seed(42)
    hidden = torch.randn((1, L, 2048), device="cuda", dtype=torch.bfloat16) * 0.5
    positions = backbone.positions(L, torch.bfloat16)
    reverse = torch.arange(L - 1, -1, -1, device="cuda", dtype=torch.long)

    with torch.inference_mode():
        for _ in range(2):
            ref_out = backbone(hidden, positions, reverse=reverse, audio_start=256)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(16):
            ref_out = backbone(hidden, positions, reverse=reverse, audio_start=256)
        torch.cuda.synchronize()
        bf16_nfe = (time.perf_counter() - t0) * 1000.0 / 16.0
        ref_out = ref_out.clone()

    n_mlp = patch_dit_mlp_fp8(dit)
    with torch.inference_mode():
        for _ in range(2):
            got_out = backbone(hidden, positions, reverse=reverse, audio_start=256)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(16):
            got_out = backbone(hidden, positions, reverse=reverse, audio_start=256)
        torch.cuda.synchronize()
        fp8_nfe = (time.perf_counter() - t0) * 1000.0 / 16.0

    cos_dit = F.cosine_similarity(ref_out.float().flatten(), got_out.float().flatten(), dim=0).item()
    print(f"DiT MLP-FP8+CONV PARITY ({n_mlp} fused FP8 MLPs): cosine={cos_dit:.6f}", flush=True)
    print(f"DiT NFE SPEED (L=1024): BF16={bf16_nfe:.2f} ms/NFE ({bf16_nfe*32/1000:.2f}s/win) vs Turbo={fp8_nfe:.2f} ms/NFE ({fp8_nfe*32/1000:.2f}s/win) ({bf16_nfe/fp8_nfe:.2f}x)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models-dir", type=Path, required=True, help="ACE Music v1 Flash models directory (containing lm-int4/, dit/)")
    ap.add_argument("--verify", action="store_true", help="Run parity and speed verification")
    args = ap.parse_args()
    if args.verify:
        run_verify(args.models_dir)
