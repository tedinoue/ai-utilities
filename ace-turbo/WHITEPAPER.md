# ACE-Turbo Architecture Whitepaper

**Portable NVIDIA CUDA + Row-Wise/Channel-Wise FP8 Acceleration for ACE Music v1 Flash**

---

## 1. Problem Statement & Profiling Findings

[ACE Music v1 Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash) generates 48 kHz stereo vocal tracks via a split two-process pipeline:

1. **LM Worker (`nanovllm` INT4 CUDA Graph):** Plans structure, generates an optional ABC musical score, and streams discrete music tokens from a 32,768-entry audio vocabulary.
2. **Audio Worker (`AceMusicFlashDiT` + 48 kHz Codec Decoder):** Runs a 24-layer Qwen3.5 hybrid backbone (Gated DeltaNet linear-attention layers + full attention + SwiGLU MLPs) over 32 Euler flow-matching steps (NFE) per audio window, then decodes latents to 48 kHz stereo PCM.

Profiling the stock pipeline on a single-GPU NVIDIA Blackwell system (DGX Spark GB10, `sm_121`, 273 GB/s unified LPDDR5X) revealed three distinct bottlenecks — and one critical architectural surprise:

### Finding A: Dual-Process Single-GPU CUDA Contention (The 3×–5× Silent Tax)

By default, ACE Music v1 Flash launches `lm` and `audio` as two separate Python processes sharing one GPU without CUDA MPS. While streaming music tokens, the LM worker continuously replays a CUDA Graph at high frequency while the Audio worker concurrently launches 32-step DiT diffusion windows.

On a single GPU without MPS, the hardware scheduler time-slices two independent CUDA contexts at coarse granularity:

| Metric | Isolated (Uncontended) | Concurrent Dual-Process | Slowdown |
|---|---|---|---|
| LM music-token decode | `143.8 tok/s` (`6.95 ms/tok`) | `35–45 tok/s` | **3.4× slower** |
| DiT 768-frame window (BF16) | `~2.4 s` | `~12.8 s` | **5.3× slower** |

Upstream already ships a turn-taking gate (`pause_lm=True` in `acemusic/pipeline.py`), activated by `ACEMUSIC_LOW_VRAM=1`, which sends `{"control": "pause"}` to the LM worker during DiT window synthesis. However, upstream only wired `self.controls.hold` into `acemusic/backend/pytorch/lm.py` (`vllm`), **omitting it in `lm_nanovllm.py`** (`paused_seconds = 0.0` even with `ACEMUSIC_LOW_VRAM=1`!). `ace-turbo` hooks `acemusic.lm.stages.serve` so `AceMusicFlashNanoVLLMLM` synchronizes CUDA and waits on `self.controls.hold` cleanly during each audio window — restoring `141.5 tok/s` active LM decode, `1.07 s` 768-frame DiT windows (`9.7×` faster than `10.4 s` contended), and `0.87 s` decoder windows (`3.2×` faster than `2.78 s` contended).

### Finding A2: Serial 8-CTA Decode Attention in `nanovllm/attention.py`

In Qwen3.5 (`num_attention_heads = 8`, `num_key_value_heads = 2`, `head_dim = 256`), upstream's Triton `_decode_kernel[(heads,)]` launches only **8 thread blocks total** across the entire GPU, looping serially `while start < ctx` in `BLOCK = 128` tiles. On long 5-minute tracks (`ctx` growing from `3,501` to `11,450` tokens), ~83% of SMs sit idle while each full-attention layer takes `271–425 µs` (`2.2–3.4 ms/tok` across 8 layers). Our two-stage CUDA-Graph-safe **Split-K FlashDecoding** kernel (`32 splits × 8 heads = 256 CTAs`, 4 warps/block, 128-bit `uint4` K/V loads, reading live `*ctx_ptr` on device) cuts decode attention to **`36.5 µs` at 8K (`7.43×`)** and **`82.9 µs` at 12K (`5.12×`)** with bit-identical parity (`cos = 1.000000`, `0.00000` max error).

### Finding B: Missing `causal-conv1d` Fallback on Gated DeltaNet Layers

The 24-layer Qwen3.5 DiT backbone includes Gated DeltaNet (`linear_attn`) blocks with a depthwise causal 1D convolution of kernel width `k = 4` followed by SiLU. When the optional third-party `causal-conv1d` wheel is absent (common on ARM64 Linux and newly released Blackwell toolkits), `transformers` silently falls back to unfused PyTorch `F.conv1d` + padding slice + `F.silu`.

### Finding C: DiT SwiGLU MLPs Dominate Compute & Bandwidth

In each 32-NFE window (`L = 768..1024`, hidden dim `2048`, MLP intermediate `6144`), the 24 SwiGLU MLPs account for the majority of FLOPs and weight bandwidth. Upstream's `MUSA.md` noted that quantizing only MLPs (`mlp_only`) on Moore Threads GPUs preserved quality while accelerating DiT; no equivalent NVIDIA FP8 path existed in the PyTorch backend.

### Finding D: LM Decode Is Purely Memory-Bandwidth Bound

Each LM music-token step touches **~1.73 GiB** of weights (32 logical layer visits over 24 physical W4A16 layers plus the 32,768-row music output head). On a 273 GB/s bus:

$$\frac{1.73\text{ GiB}}{273\text{ GB/s}} \approx 6.34\text{ ms/tok} \quad (\text{physical roof } \approx 158\text{ tok/s})$$

At `6.95 ms/tok` (`143.8 tok/s`), both Triton and our native CUDA W4A16 kernel achieve **~92% of physical DRAM bandwidth**, confirming that speculative/drafting or weight-size reductions (not further W4A16 GEMV micro-tuning) are the only way past `~150 tok/s` on GB10.

---

## 2. Precision Analysis: Why `mlp_only` Row-Wise × Channel-Wise FP8?

Naïve per-tensor FP8 E4M3 quantization across all DiT linear layers degrades 24-layer hidden-state fidelity because Qwen3.5 attention and Gated DeltaNet projections exhibit sharp activation outlier channels:

| DiT Quantization Strategy | 24-Layer Output Cosine vs BF16 | Decision |
|---|---|---|
| Per-tensor FP8 on all linears | `0.9509` | Rejected — visible outlier clipping |
| Row-wise × Channel-wise FP8 on **MLPs only** (`mlp_only`) + BF16 attention/GDN + CUDA `causal_conv1d_k4` | **`0.987360`** (`0.997948` single MLP) | **Selected** — transparent audio parity, `1.31×` DiT speedup, `-1.7 GiB` VRAM |

By computing a dedicated float32 scale per token row (`scales[M]`) for activations and a static float32 scale per output channel (`scale[1, N]`) for weights, outlier tokens never crush the dynamic range of quiet frames, and outlier weight channels never crush neighboring channels.

---

## 3. Kernel Architecture (`ace_turbo_cuda.cu`)

All four kernels compile into a single ~200 KB shared library (`libace_turbo.so`) with zero third-party headers beyond standard `<cuda_bf16.h>`, `<cuda_fp8.h>`, and `<cuda_runtime.h>`, invoked directly on `torch.cuda.current_stream()` via `ctypes`:

### 3.1 `k_gemv_w4a16_g32` — High-Occupancy 128-Bit Coalesced W4A16 GEMV
- **Target:** `nanovllm.quant.Int4Linear` (`group_size = 32`, `K % 32 == 0`, BF16 activations/scales, optional `int8` zero points).
- **Layout:** Loads activation vector `x` once into BF16 shared memory via vectorized `uint4` (`__ldg`) loads (`4 KB` for `K=2048`, `12 KB` for `K=6144` — half the shared memory of FP32 caching).
- **Parallelism:** 4 warps/block (`128` threads), 1 warp per output row, warp-stride across 32-element groups. Each lane fetches an entire 32-nibble group in a single 128-bit `uint4` coalesced load, unpacks into FMA chains in registers against `__nv_bfloat162` shared-memory pairs, and finishes with a 5-step `__shfl_down_sync` reduction.
- **Accuracy:** `cos = 1.000000`, `0.00000` max absolute error vs Triton reference across both `K=2048` and `K=6144`.

### 3.2 `k_causal_conv1d_k4` — Native Depthwise Causal Conv1d (`k=4`) + Optional SiLU
- **Target:** `transformers.models.qwen3_5.modeling_qwen3_5.causal_conv1d_fn` and each `layer.linear_attn.causal_conv1d_fn`.
- **Execution:** 2D grid `((L + 63) / 64, B * C)` with 64 threads/block; computes the 4-tap left-padded causal sum in FP32, adds optional bias, applies optional `__expf`-based SiLU, and writes BF16 in a single pass.
- **Accuracy:** `cos = 0.999996` vs PyTorch `F.conv1d` + `F.silu`.

### 3.3 `k_quant_rowwise_bf16_to_fp8` — Single-Pass Register-Resident Row-Wise Quantizer
- **Target:** Input projection of `FP8SwiGLUMLP` (`[M, K] BF16 → [M, K] FP8 E4M3 + [M] FP32 scales`).
- **Design:** 1 block (`256` threads) per row — zero global atomics, zero `cudaMemset`. For `K == 2048` (every DiT MLP input), each thread loads 8 BF16 values via one `uint4`, keeps all 8 floats in registers during the 256-thread shared-memory `amax` tree reduction, clamps to `[-448, 448]`, converts to `__nv_fp8_e4m3`, and stores 8 bytes via a single `uint2` write — **one DRAM read, one DRAM write**.

### 3.4 `k_silu_mul_rowwise_fp8` — Fused SwiGLU + Row-Wise FP8 Quantizer
- **Target:** Mid-MLP transition between fused `gate_proj + up_proj` output `gu[M, 2*I]` and `down_proj` FP8 input `act_fp8[M, I]`.
- **Design:** Reads `gate` and `up` halves of `gu` directly, computes `silu(g) * u` and its row-wise `amax`, and writes quantized `float8_e4m3fn` + `scales[M]` directly. Eliminates writing and re-reading the `[M, 6144]` BF16 intermediate tensor entirely.

### 3.5 `FP8SwiGLUMLP` Execution Flow
1. Pad `M` to a multiple of `16` (required by cuBLASLt FP8 `torch._scaled_mm`).
2. `x_fp8, x_sc = _FP8Scratch.quantize_rowwise(x2d)` (reusable preallocated GPU scratch buffers — zero per-step allocations).
3. `gu = torch._scaled_mm(x_fp8, gu_nk.t(), scale_a=x_sc, scale_b=gu_scale, out_dtype=torch.bfloat16)` (fused gate+up GEMM).
4. `act_fp8, act_sc = _FP8Scratch.silu_mul_rowwise(gu, inter)` (fused SwiGLU + row-wise quant).
5. `out = torch._scaled_mm(act_fp8, dn_nk.t(), scale_a=act_sc, scale_b=dn_scale, out_dtype=torch.bfloat16)`.
6. Unpad to `M` and reshape.

---

## 4. Zero-Touch Subprocess Injection (`sitecustomize.py`)

ACE Music v1 Flash spawns `lm` and `audio` as separate child Python processes via `subprocess.Popen`. Rather than maintaining a brittle fork of upstream `acemusic/`, `ace-turbo` uses Python's standard `sitecustomize.py` mechanism gated strictly by `ACE_TURBO=1`:

- If `ACE_TURBO != "1"`, `sitecustomize.py` is a complete no-op.
- When `ACE_TURBO == "1"`, a lightweight one-shot hook intercepts the first import of:
  1. `transformers.models.qwen3_5.modeling_qwen3_5` → replaces `causal_conv1d_fn`.
  2. `acemusic.backend.pytorch.dit` → wraps `AceMusicFlashDiT.__init__` to call `patch_dit_mlp_fp8(self)` on CUDA devices and reclaim freed BF16 MLP weight memory via `torch.cuda.empty_cache()`.
  3. `acemusic.backend.pytorch.nanovllm.quant` → calls `patch_nanovllm_w4a16()`.
- Once each target module is patched, its flag flips to `True` so steady-state imports incur zero overhead.
- If `libace_turbo.so` fails to load or the device is not CUDA, each patch catches and logs a single warning to `stderr` and falls back cleanly to stock PyTorch/Triton.

---

## 5. Failure Modes & Invariants

| Condition | Behavior |
|---|---|
| GPU older than `sm_89` (e.g., Ampere `sm_80`/`sm_86`) | Does not support hardware FP8 `torch._scaled_mm`; `ACEMUSIC_LOW_VRAM=1` still gives the 3×–5× anti-thrash win, while FP8 MLPs require `sm_89+`. |
| `M` not divisible by 16 | `FP8SwiGLUMLP` pads rows to a multiple of 16 before `_scaled_mm` and slices back to `M` afterward. |
| All-zero row during FP8 quantization | `amax` is clamped to `1e-8f` (`scale = 1e-8 / 448`) to prevent division by zero or `NaN` propagation. |
| `Int4Linear` with `group_size != 32` or non-BF16 dtype | `fast_kernel` automatically delegates back to upstream `orig_kernel`. |
| Upstream `acemusic` updates | Because injection keys only on `AceMusicFlashDiT.model.transformer.layers[*].mlp` and `Int4Linear.kernel`, upstream updates apply cleanly without merge conflicts. |
