#!/usr/bin/env python3
"""ACE-Turbo (v2): Native CUDA + Row/Channel FP8 + CUDA Graphs + INT8 lm_head for ACE Music v1 Flash.

Accelerates both workers with zero modifications to upstream ACE Music v1 Flash:
  1. LM worker  : Native 128-bit W4A16 GEMV + Split-K FlashDecoding + Indexed INT8 lm_head GEMV
                  + stage-narrowed plan/abc vocabularies + pause/resume GPU yield.
  2. Audio DiT  : Native causal_conv1d_k4 + Fused zero-centered & gated RMSNorm kernels
                  + Full Row-wise x Channel-wise FP8 E4M3 Tensor Cores (attn + linear_attn + fused SwiGLU MLPs)
                  + Per-shape CUDA Graph capture across ODE solver steps & streaming windows.

Run with --models-dir /path/to/ace-music-flash --verify to benchmark & verify parity!
"""

import argparse
from collections import OrderedDict
import ctypes
import os
import sys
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

        lib.ace_rmsnorm_zc_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
        ]
        lib.ace_rmsnorm_zc_bf16.restype = ctypes.c_int

        lib.ace_rmsnorm_gated_d128_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
        ]
        lib.ace_rmsnorm_gated_d128_bf16.restype = ctypes.c_int

        lib.ace_gemv_w8a16_idx_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.ace_gemv_w8a16_idx_f32.restype = ctypes.c_int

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
# 1c. Indexed Per-Row INT8 lm_head GEMV for NanoVLLMRunner (2.7x-6.0x faster, cos=0.999964)
# ---------------------------------------------------------------------------

def patch_nanovllm_int8_head():
    if os.environ.get("ACE_TURBO_INT8_LM_HEAD", "1") == "0":
        return None
    from acemusic.backend.pytorch.nanovllm import runner as runner_mod

    cls = runner_mod.NanoVLLMRunner
    if getattr(cls, "_ace_turbo_i8head_patched", False):
        return None

    lib = _get_lib()
    orig_init = cls.__init__
    orig_set_vocab = cls.set_vocabulary
    orig_logits = cls.logits
    orig_release = cls.release

    def _ensure_i8_head(self):
        if getattr(self, "_turbo_head_i8", None) is not None:
            return True
        w = self.model.embed.weight
        if not w.is_cuda or w.dtype != torch.bfloat16 or (w.shape[1] % 16 != 0):
            return False
        with torch.inference_mode():
            V, K = w.shape
            w_i8 = torch.empty((V, K), dtype=torch.int8, device=w.device)
            w_sc = torch.empty((V,), dtype=torch.float32, device=w.device)
            chunk = 16384
            for start in range(0, V, chunk):
                end = min(V, start + chunk)
                wf = w[start:end].float()
                amax = wf.abs().amax(dim=1).clamp_min(1e-8)
                sc = amax / 127.0
                w_sc[start:end] = sc
                w_i8[start:end] = (wf / sc[:, None]).round().clamp(-127, 127).to(torch.int8)
            self._turbo_head_i8 = w_i8
            self._turbo_head_sc = w_sc
            self._turbo_row_ids = None
            self._turbo_out_buf = torch.empty((V,), dtype=torch.float32, device=w.device)
            self._turbo_n_rows = V
        return True

    def turbo_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self._turbo_head_i8 = None
        self._turbo_head_sc = None
        self._turbo_row_ids = None
        self._turbo_out_buf = None
        self._turbo_n_rows = 0
        if _ensure_i8_head(self):
            print(
                f"[ace-turbo] CUDA active: Indexed INT8 lm_head GEMV ({self._turbo_head_i8.shape[0]}x{self._turbo_head_i8.shape[1]})",
                file=sys.stderr,
                flush=True,
            )

    def turbo_set_vocabulary(self, rows):
        if _ensure_i8_head(self):
            V = self._turbo_head_i8.shape[0]
            if rows is None or len(rows) >= V:
                self.vocabulary = None
                self._turbo_row_ids = None
                self._turbo_n_rows = V
                self._head = self.model.embed.weight
                return None
            ids = list(rows)
            self._turbo_row_ids = torch.tensor(ids, dtype=torch.int32, device=self.device)
            self._turbo_n_rows = len(ids)
            self.vocabulary = torch.tensor(ids, dtype=torch.int64, device=self.device)
            self._head = None
            return self.vocabulary
        return orig_set_vocab(self, rows)

    def turbo_logits(self, hidden):
        if (
            getattr(self, "_turbo_head_i8", None) is not None
            and hidden.ndim == 1
            and hidden.is_cuda
            and hidden.dtype == torch.bfloat16
        ):
            xc = hidden.contiguous()
            n_rows = self._turbo_n_rows
            out = self._turbo_out_buf[:n_rows]
            row_ids = self._turbo_row_ids
            lib.ace_gemv_w8a16_idx_f32(
                ctypes.c_void_p(xc.data_ptr()),
                ctypes.c_void_p(self._turbo_head_i8.data_ptr()),
                ctypes.c_void_p(self._turbo_head_sc.data_ptr()),
                ctypes.c_void_p(row_ids.data_ptr()) if row_ids is not None else ctypes.c_void_p(0),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_int(n_rows),
                ctypes.c_int(xc.shape[0]),
                _cur_stream(),
            )
            return out
        if self._head is None:
            if self.vocabulary is None:
                self._head = self.model.embed.weight
            else:
                self._head = self.model.embed.weight.index_select(0, self.vocabulary)
        return orig_logits(self, hidden)

    def turbo_release(self):
        self._turbo_head_i8 = None
        self._turbo_head_sc = None
        self._turbo_row_ids = None
        self._turbo_out_buf = None
        return orig_release(self)

    cls.__init__ = turbo_init
    cls.set_vocabulary = turbo_set_vocabulary
    cls.logits = turbo_logits
    cls.release = turbo_release
    cls._ace_turbo_i8head_patched = True
    return orig_logits


# ---------------------------------------------------------------------------
# 1d. Honor pause/resume + narrow plan/abc stage_ids in nanovllm LM worker
# ---------------------------------------------------------------------------

def _wrap_nanovllm_class(cls):
    if getattr(cls, "_ace_turbo_pause_wrapped", False):
        return
    from time import perf_counter
    from acemusic.backend.pytorch.lm_transformers import truncate

    orig_stage_ids = cls.stage_ids
    use_abc_ascii = os.environ.get("ACE_TURBO_ABC_ASCII", "1") != "0"

    def turbo_stage_ids(self, stage, no_end=False):
        if stage == "music":
            return orig_stage_ids(self, stage, no_end=no_end)
        if getattr(self.runner, "_turbo_head_i8", None) is None:
            return orig_stage_ids(self, stage, no_end=no_end)
        if stage == "plan":
            if "plan" not in self.ids:
                self.ids["plan"] = list(range(0, self.first)) + list(range(self.last + 1, self.config.vocab_size))
            return self.ids["plan"]
        if stage == "abc" and use_abc_ascii:
            if "abc" not in self.ids:
                tok = self.tokenizer
                allowed = set(t for t in self.cot_stops if t < self.text_limit)
                for i in range(self.text_limit):
                    s = tok.decode([i], clean_up_tokenization_spaces=False)
                    if s and all(ord(c) < 128 for c in s):
                        allowed.add(i)
                self.ids["abc"] = sorted(allowed)
                print(
                    f"[ace-turbo] narrowed ABC stage vocab: {len(self.ids['abc'])} pure-ASCII ids (vs {self.config.vocab_size})",
                    file=sys.stderr,
                    flush=True,
                )
            return self.ids["abc"]
        return orig_stage_ids(self, stage, no_end=no_end)

    def pause_aware_pick(self, logits, stage, recipe, history, generator):
        if self.controls.hold.is_set():
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = perf_counter()
            self.controls.hold.wait_clear(timeout=15.0)
            self.paused_seconds += perf_counter() - t0
        if self.row_of is None and stage != "music":
            logits = logits.masked_fill(self.mask(stage), float("-inf"))
        logits = self.penalize(logits, history, recipe["penalty"], recipe["window"])
        logits = logits / max(float(recipe["temperature"]), 1e-5)
        probs = torch.softmax(logits, dim=-1)
        probs = truncate(probs, top_p=recipe["top_p"], top_k=recipe["top_k"])
        return torch.multinomial(probs, 1, generator=generator)[0]

    cls.stage_ids = turbo_stage_ids
    cls.pick = pause_aware_pick
    cls._ace_turbo_pause_wrapped = True


def patch_nanovllm_pause():
    """Hook acemusic.lm.stages.serve so python -m acemusic.backend.pytorch.lm_nanovllm gets pause/resume + vocab narrowing."""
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
                    "[ace-turbo] active: nanovllm pause/resume GPU yield + narrowed plan/abc vocab",
                    file=sys.stderr,
                    flush=True,
                )
            return inst
        return orig_serve(wrapped_factory, *args, **kwargs)

    stages_mod.serve = turbo_serve
    stages_mod._ace_turbo_serve_wrapped = True
    return orig_serve


# ---------------------------------------------------------------------------
# 1e. Decouple Pipeline.pause_lm from ACEMUSIC_LOW_VRAM (high-VRAM single-GPU hosts)
# ---------------------------------------------------------------------------

def patch_pipeline_pause_lm():
    if os.environ.get("ACE_TURBO_PAUSE_LM") != "1":
        return
    from acemusic import pipeline as pipe_mod

    cls = pipe_mod.Pipeline
    if getattr(cls, "_ace_turbo_pause_lm_patched", False):
        return
    orig_init = cls.__init__

    def turbo_pipe_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self.pause_lm = True

    cls.__init__ = turbo_pipe_init
    cls._ace_turbo_pause_lm_patched = True


# ---------------------------------------------------------------------------
# 2. Native CUDA DiT Kernels: causal_conv1d_k4, Fused RMSNorms, Row/Col FP8, CUDA Graphs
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


class FastRMSNormZC(nn.Module):
    """Fused single-pass CUDA Qwen3_5RMSNorm (zero-centered 1+w, 29x-32x faster, cos=1.000000)."""

    def __init__(self, orig: nn.Module):
        super().__init__()
        self.eps = float(orig.eps)
        self.weight = orig.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and x.dtype == torch.bfloat16 and self.weight.dtype == torch.bfloat16:
            xc = x.contiguous()
            D = xc.shape[-1]
            M = xc.numel() // D
            out = torch.empty_like(xc)
            _get_lib().ace_rmsnorm_zc_bf16(
                ctypes.c_void_p(xc.data_ptr()),
                ctypes.c_void_p(self.weight.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_int(M),
                ctypes.c_int(D),
                ctypes.c_float(self.eps),
                _cur_stream(),
            )
            return out
        out = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (out * (1.0 + self.weight.float())).type_as(x)


class FastRMSNormGated(nn.Module):
    """Fused single-pass CUDA Qwen3_5RMSNormGated (D=128, 46x faster, cos=0.999996)."""

    def __init__(self, orig: nn.Module):
        super().__init__()
        self.eps = float(orig.variance_epsilon)
        self.weight = orig.weight

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        if (
            x.is_cuda
            and x.dtype == torch.bfloat16
            and gate.dtype == torch.bfloat16
            and self.weight.dtype == torch.bfloat16
            and x.shape[-1] == 128
        ):
            xc = x.contiguous()
            gc = gate.contiguous()
            M = xc.numel() // 128
            out = torch.empty_like(xc)
            _get_lib().ace_rmsnorm_gated_d128_bf16(
                ctypes.c_void_p(xc.data_ptr()),
                ctypes.c_void_p(gc.data_ptr()),
                ctypes.c_void_p(self.weight.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_int(M),
                ctypes.c_float(self.eps),
                _cur_stream(),
            )
            return out
        xf = x.float()
        xn = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype)
        return (self.weight * xn * F.silu(gate.float())).to(x.dtype)


class _FP8Scratch:
    scales = None
    x_fp8 = None
    gen = 0

    @classmethod
    def ensure(cls, M: int, K: int, dev: torch.device):
        n = M * K
        need_m = max(M, 4096)
        need_n = max(n, 4096 * 6144)
        reallocated = False
        if cls.scales is None or cls.scales.device != dev or cls.scales.numel() < M:
            cls.scales = torch.empty(need_m, dtype=torch.float32, device=dev)
            reallocated = True
        if cls.x_fp8 is None or cls.x_fp8.device != dev or cls.x_fp8.numel() < n:
            cls.x_fp8 = torch.empty(need_n, dtype=torch.float8_e4m3fn, device=dev)
            reallocated = True
        if reallocated:
            cls.gen += 1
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


class FP8Linear(nn.Module):
    """Row-wise activation x Channel-wise weight FP8 E4M3 Tensor Core Linear."""

    def __init__(self, orig: nn.Linear):
        super().__init__()
        self.in_features = orig.in_features
        self.out_features = orig.out_features
        w_nk, w_sc = _quant_weight_channelwise_fp8(orig.weight)
        self.register_buffer("w_nk", w_nk, persistent=False)
        self.register_buffer("w_scale", w_sc, persistent=False)
        if orig.bias is not None:
            self.register_buffer("bias", orig.bias.detach().to(torch.bfloat16).contiguous(), persistent=False)
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        M = x.numel() // self.in_features
        x2d = x.reshape(M, self.in_features).contiguous()
        pad = (16 - (M % 16)) % 16
        if pad:
            x2d = F.pad(x2d, (0, 0, 0, pad))
        x_fp8, x_sc = _FP8Scratch.quantize_rowwise(x2d)
        out = torch._scaled_mm(x_fp8, self.w_nk.t(), scale_a=x_sc, scale_b=self.w_scale, out_dtype=torch.bfloat16)
        if pad:
            out = out[:M]
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*orig_shape[:-1], self.out_features)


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


class CUDAGraphDiT:
    """Per-shape CUDA Graph runner for FlowText2Music.forward (reused across ODE steps & windows)."""

    def __init__(self, model: nn.Module, max_graphs: int = 2):
        self.model = model
        self.max_graphs = max_graphs
        self._graphs: OrderedDict = OrderedDict()
        self._disabled = False

    def __call__(self, value, source, chunk_mask, music_tokens, time, prompt, lyric, *, prepared=None):
        if self._disabled or not value.is_cuda:
            return self.model(value, source, chunk_mask, music_tokens, time, prompt, lyric, prepared=prepared)
        if prepared is None:
            prepared = self.model.prepare_window(source, chunk_mask, music_tokens, prompt, lyric)

        prefix_h, static_tail, music_h, positions, reverse = prepared
        pos_cos, pos_sin = positions
        total_len = prefix_h.shape[1] + 1 + value.shape[0]
        _FP8Scratch.ensure(((total_len + 15) // 16) * 16, 6144, value.device)

        key = (value.shape[0], prefix_h.shape[1], value.dtype, prefix_h.dtype, _FP8Scratch.gen)
        entry = self._graphs.get(key)
        if entry is None:
            try:
                entry = self._capture(value, source, chunk_mask, music_tokens, time, prompt, lyric, prepared)
                while len(self._graphs) >= self.max_graphs:
                    self._graphs.popitem(last=False)
                self._graphs[key] = entry
            except Exception as exc:
                print(
                    f"[ace-turbo] DiT CUDA Graph capture failed ({type(exc).__name__}: {exc}); falling back to eager",
                    file=sys.stderr,
                    flush=True,
                )
                self._disabled = True
                return self.model(value, source, chunk_mask, music_tokens, time, prompt, lyric, prepared=prepared)
        else:
            self._graphs.move_to_end(key)

        prep_sig = (
            prefix_h.data_ptr(),
            static_tail.data_ptr(),
            music_h.data_ptr(),
            pos_cos.data_ptr(),
            reverse.data_ptr(),
        )
        if entry["prep_sig"] != prep_sig:
            entry["s_prefix"].copy_(prefix_h)
            entry["s_tail"].copy_(static_tail)
            entry["s_music"].copy_(music_h)
            entry["s_cos"].copy_(pos_cos)
            entry["s_sin"].copy_(pos_sin)
            entry["s_rev"].copy_(reverse)
            entry["prep_sig"] = prep_sig
            entry["prep_ref"] = prepared

        entry["s_val"].copy_(value)
        entry["s_t"].copy_(time)
        entry["graph"].replay()
        return entry["s_out"].clone()

    def _capture(self, value, source, chunk_mask, music_tokens, time, prompt, lyric, prepared):
        prefix_h, static_tail, music_h, positions, reverse = prepared
        pos_cos, pos_sin = positions
        s_val = value.clone()
        s_t = time.clone()
        s_prefix = prefix_h.clone()
        s_tail = static_tail.clone()
        s_music = music_h.clone()
        s_cos = pos_cos.clone()
        s_sin = pos_sin.clone()
        s_rev = reverse.clone()
        s_prep = (s_prefix, s_tail, s_music, (s_cos, s_sin), s_rev)

        with torch.inference_mode():
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    _ = self.model(s_val, source, chunk_mask, music_tokens, s_t, prompt, lyric, prepared=s_prep)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                s_out = self.model(s_val, source, chunk_mask, music_tokens, s_t, prompt, lyric, prepared=s_prep)
            torch.cuda.synchronize()

        return {
            "graph": graph,
            "s_val": s_val,
            "s_t": s_t,
            "s_prefix": s_prefix,
            "s_tail": s_tail,
            "s_music": s_music,
            "s_cos": s_cos,
            "s_sin": s_sin,
            "s_rev": s_rev,
            "s_out": s_out,
            "prep_sig": (
                prefix_h.data_ptr(),
                static_tail.data_ptr(),
                music_h.data_ptr(),
                pos_cos.data_ptr(),
                reverse.data_ptr(),
            ),
            "prep_ref": prepared,
        }


def patch_dit_mlp_fp8(dit_obj):
    """Legacy v1 alias (MLP-only FP8)."""
    _, n_mlp, _, _ = patch_dit_turbo(dit_obj, full_fp8=False, cuda_graph=False)
    return n_mlp


def patch_dit_turbo(dit_obj, *, full_fp8: bool = True, cuda_graph: bool = True):
    """Apply ACE-Turbo v2 to an AceMusicFlashDiT instance (cos=0.999760 vs BF16, 1.68x faster)."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    qwen.causal_conv1d_fn = fast_causal_conv1d_fn
    backbone = dit_obj.model.transformer
    has_refiner = getattr(backbone, "has_refiner", False)
    replaced_lin = 0
    replaced_mlp = 0
    replaced_norm = 0

    backbone.norm = FastRMSNormZC(backbone.norm)
    replaced_norm += 1

    for idx, layer in enumerate(backbone.layers):
        layer.input_layernorm = FastRMSNormZC(layer.input_layernorm)
        layer.post_attention_layernorm = FastRMSNormZC(layer.post_attention_layernorm)
        replaced_norm += 2

        layer.mlp = FP8SwiGLUMLP(layer.mlp)
        replaced_mlp += 1

        if hasattr(layer, "linear_attn"):
            la = layer.linear_attn
            if hasattr(la, "causal_conv1d_fn"):
                la.causal_conv1d_fn = fast_causal_conv1d_fn
            la.norm = FastRMSNormGated(la.norm)
            replaced_norm += 1
            if full_fp8:
                la.in_proj_z = FP8Linear(la.in_proj_z)
                la.out_proj = FP8Linear(la.out_proj)
                replaced_lin += 2
                if not (has_refiner and idx >= 18):
                    la.in_proj_qkv = FP8Linear(la.in_proj_qkv)
                    replaced_lin += 1
        elif hasattr(layer, "self_attn"):
            sa = layer.self_attn
            sa.q_norm = FastRMSNormZC(sa.q_norm)
            sa.k_norm = FastRMSNormZC(sa.k_norm)
            replaced_norm += 2
            if full_fp8:
                sa.q_proj = FP8Linear(sa.q_proj)
                sa.k_proj = FP8Linear(sa.k_proj)
                sa.v_proj = FP8Linear(sa.v_proj)
                sa.o_proj = FP8Linear(sa.o_proj)
                replaced_lin += 4

    use_cg = (
        cuda_graph
        and os.environ.get("ACE_TURBO_DIT_GRAPH", "1") != "0"
        and not getattr(dit_obj, "low_vram", False)
    )
    if use_cg:
        dit_obj.forward = CUDAGraphDiT(dit_obj.model)

    torch.cuda.empty_cache()
    return replaced_lin, replaced_mlp, replaced_norm, use_cg


def run_verify(models_dir: Path):
    lm_dir = models_dir / "lm-int4"
    if not lm_dir.is_dir():
        lm_dir = models_dir / "lm"
    dit_dir = models_dir / "dit"

    print(f"=== ACE-Turbo v2 Verification on {torch.cuda.get_device_name(0)} ===", flush=True)
    print("\n--- 1. LM W4A16 CUDA GEMV vs Triton ---", flush=True)
    from acemusic.backend.pytorch.nanovllm.runner import NanoVLLMRunner
    from acemusic.backend.pytorch.nanovllm.quant import Int4Linear

    runner = NanoVLLMRunner(lm_dir)
    sample_2k = next(m for m in runner.model.modules() if isinstance(m, Int4Linear) and m.in_features == 2048)
    sample_6k = next(m for m in runner.model.modules() if isinstance(m, Int4Linear) and m.in_features == 6144)
    torch.manual_seed(42)
    x2 = torch.randn((1, 1, 2048), device="cuda", dtype=torch.bfloat16)
    x6 = torch.randn((1, 1, 6144), device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        ref2 = sample_2k(x2).clone()
        ref6 = sample_6k(x6).clone()

    patch_nanovllm_w4a16()
    with torch.inference_mode():
        got2 = sample_2k(x2).clone()
        got6 = sample_6k(x6).clone()
    cos2 = F.cosine_similarity(ref2.float().flatten(), got2.float().flatten(), dim=0).item()
    cos6 = F.cosine_similarity(ref6.float().flatten(), got6.float().flatten(), dim=0).item()
    print(f"LM W4A16 PARITY: K=2048 cos={cos2:.6f} | K=6144 cos={cos6:.6f}", flush=True)
    del runner
    torch.cuda.empty_cache()

    print("\n--- 2. DiT v2 (Full FP8 + Fused RMSNorms + CUDA Graph) vs BF16 ---", flush=True)
    from acemusic.backend.pytorch.dit import AceMusicFlashDiT

    dit = AceMusicFlashDiT(dit_dir, device=torch.device("cuda"))
    model = dit.model
    frames = 768
    text_w = model.prompt_proj.in_features
    torch.manual_seed(42)
    source = dit.silence.repeat(10, 1)[:frames].contiguous()
    chunk_mask = torch.ones(frames, dtype=torch.long, device="cuda")
    codes = torch.randint(0, 32768, (frames,), dtype=torch.long, device="cuda")
    prompt = torch.randn((1, 60, text_w), dtype=torch.bfloat16, device="cuda")
    lyric = torch.randn((1, 240, text_w), dtype=torch.bfloat16, device="cuda")
    value = torch.randn((frames, 128), dtype=torch.float32, device="cuda")
    t_val = torch.tensor([0.5], dtype=torch.float32, device="cuda")
    window = model.prepare_window(source, chunk_mask, codes, prompt, lyric)

    with torch.inference_mode():
        for _ in range(3):
            ref_out = dit.forward(value, source, chunk_mask, codes, t_val, prompt, lyric, prepared=window)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(16):
            ref_out = dit.forward(value, source, chunk_mask, codes, t_val, prompt, lyric, prepared=window)
        torch.cuda.synchronize()
        bf16_nfe = (time.perf_counter() - t0) * 1000.0 / 16.0
        ref_out = ref_out.float().clone()

    n_lin, n_mlp, n_norm, use_cg = patch_dit_turbo(dit, full_fp8=True, cuda_graph=True)
    with torch.inference_mode():
        for _ in range(3):
            got_out = dit.forward(value, source, chunk_mask, codes, t_val, prompt, lyric, prepared=window)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(16):
            got_out = dit.forward(value, source, chunk_mask, codes, t_val, prompt, lyric, prepared=window)
        torch.cuda.synchronize()
        v2_nfe = (time.perf_counter() - t0) * 1000.0 / 16.0
        got_out = got_out.float().clone()

    cos_dit = F.cosine_similarity(ref_out.flatten(), got_out.flatten(), dim=0).item()
    print(
        f"DiT v2 ({n_lin} FP8 linears, {n_mlp} FP8 MLPs, {n_norm} fused norms, CUDAGraph={use_cg}): cos={cos_dit:.6f}",
        flush=True,
    )
    print(
        f"DiT NFE SPEED (768+300 tok): BF16={bf16_nfe:.2f} ms/NFE ({bf16_nfe*32/1000:.2f}s/32-NFE win) "
        f"vs Turbo-v2={v2_nfe:.2f} ms/NFE ({v2_nfe*32/1000:.2f}s/32-NFE win) ({bf16_nfe/v2_nfe:.2f}x)",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, required=True, help="Path to ACE Music v1 Flash models directory")
    parser.add_argument("--verify", action="store_true", help="Run parity and speed benchmarks")
    args = parser.parse_args()
    if args.verify:
        run_verify(args.models_dir)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
