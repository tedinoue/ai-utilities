"""Zero-touch auto-hook for ACE-Turbo (v2) into ACE Music v1 Flash child worker processes.

Activated only when ACE_TURBO=1 is set and this directory is on PYTHONPATH.
Leaves upstream ACE Music v1 Flash untouched on disk.
"""
import os

if os.environ.get("ACE_TURBO") == "1":
    import builtins
    import sys

    _orig_import = builtins.__import__
    _done = {
        "dit": False,
        "lm": False,
        "lm_attn": False,
        "lm_head": False,
        "lm_pause": False,
        "pipeline": False,
        "qwen": False,
    }

    def _hooked_import(name, globals=None, locals=None, fromlist=(), level=0):
        mod = _orig_import(name, globals, locals, fromlist, level)

        if not _done["qwen"] and "transformers.models.qwen3_5.modeling_qwen3_5" in sys.modules:
            _done["qwen"] = True
            try:
                import ace_turbo

                qwen_mod = sys.modules["transformers.models.qwen3_5.modeling_qwen3_5"]
                qwen_mod.causal_conv1d_fn = ace_turbo.fast_causal_conv1d_fn
            except Exception as e:
                print(f"[ace-turbo] qwen conv1d patch skipped: {e}", file=sys.stderr, flush=True)

        if not _done["dit"] and "acemusic.backend.pytorch.dit" in sys.modules:
            dit_mod = sys.modules["acemusic.backend.pytorch.dit"]
            if hasattr(dit_mod, "AceMusicFlashDiT"):
                _done["dit"] = True
                try:
                    import ace_turbo

                    orig_init = dit_mod.AceMusicFlashDiT.__init__

                    def turbo_init(self, *args, **kwargs):
                        orig_init(self, *args, **kwargs)
                        if getattr(self.device, "type", "") == "cuda":
                            import torch
                            torch.backends.cudnn.benchmark = True
                            full_fp8 = os.environ.get("ACE_TURBO_FULL_FP8", "1") != "0"
                            n_lin, n_mlp, n_norm, use_cg = ace_turbo.patch_dit_turbo(
                                self, full_fp8=full_fp8, cuda_graph=True
                            )
                            print(
                                f"[ace-turbo] CUDA v2 active: causal_conv1d_k4 + {n_norm} fused RMSNorms "
                                f"+ {n_lin} FP8 attn/gdn + {n_mlp} FP8 SwiGLU MLPs + CUDAGraph={use_cg}",
                                file=sys.stderr,
                                flush=True,
                            )

                    dit_mod.AceMusicFlashDiT.__init__ = turbo_init
                except Exception as e:
                    print(f"[ace-turbo] DiT patch skipped: {e}", file=sys.stderr, flush=True)

        if not _done["lm"] and "acemusic.backend.pytorch.nanovllm.quant" in sys.modules:
            q_mod = sys.modules["acemusic.backend.pytorch.nanovllm.quant"]
            if hasattr(q_mod, "Int4Linear"):
                _done["lm"] = True
                try:
                    import ace_turbo

                    ace_turbo.patch_nanovllm_w4a16()
                    print(
                        "[ace-turbo] CUDA active: native 128-bit W4A16 LM GEMV",
                        file=sys.stderr,
                        flush=True,
                    )
                except Exception as e:
                    print(f"[ace-turbo] LM patch skipped: {e}", file=sys.stderr, flush=True)

        if not _done["lm_attn"] and "acemusic.backend.pytorch.nanovllm.model" in sys.modules:
            m_mod = sys.modules["acemusic.backend.pytorch.nanovllm.model"]
            if hasattr(m_mod, "decode_attention"):
                _done["lm_attn"] = True
                try:
                    import ace_turbo

                    ace_turbo.patch_nanovllm_decode_attn()
                    print(
                        "[ace-turbo] CUDA active: Split-K FlashDecoding (32 splits x 8 heads)",
                        file=sys.stderr,
                        flush=True,
                    )
                except Exception as e:
                    print(f"[ace-turbo] LM decode_attention patch skipped: {e}", file=sys.stderr, flush=True)

        if not _done["lm_head"] and "acemusic.backend.pytorch.nanovllm.runner" in sys.modules:
            r_mod = sys.modules["acemusic.backend.pytorch.nanovllm.runner"]
            if hasattr(r_mod, "NanoVLLMRunner"):
                _done["lm_head"] = True
                try:
                    import ace_turbo

                    ace_turbo.patch_nanovllm_int8_head()
                except Exception as e:
                    print(f"[ace-turbo] LM INT8 head patch skipped: {e}", file=sys.stderr, flush=True)

        if not _done["lm_pause"] and "acemusic.lm.stages" in sys.modules:
            st_mod = sys.modules["acemusic.lm.stages"]
            if hasattr(st_mod, "serve"):
                _done["lm_pause"] = True
                try:
                    import ace_turbo

                    ace_turbo.patch_nanovllm_pause()
                except Exception as e:
                    print(f"[ace-turbo] LM pause patch skipped: {e}", file=sys.stderr, flush=True)

        if not _done["pipeline"] and "acemusic.pipeline" in sys.modules:
            p_mod = sys.modules["acemusic.pipeline"]
            if hasattr(p_mod, "Pipeline"):
                _done["pipeline"] = True
                try:
                    import ace_turbo

                    ace_turbo.patch_pipeline_pause_lm()
                except Exception as e:
                    print(f"[ace-turbo] Pipeline pause_lm patch skipped: {e}", file=sys.stderr, flush=True)

        return mod

    builtins.__import__ = _hooked_import
