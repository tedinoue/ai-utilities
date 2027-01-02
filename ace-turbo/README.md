# ACE-Turbo (`ace-turbo`)

A zero-dependency, zero-patch NVIDIA CUDA + Row-wise/Channel-wise FP8 accelerator for **[ACE Music v1 Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash)** on Ada, Hopper, and Blackwell GPUs (`sm_89` / `sm_90` / `sm_120` / `sm_121`).

Delivers **2.2×–7× faster** warm song generation on single-GPU NVIDIA systems (**~2× faster than real time** on an NVIDIA GB10 — an 89-second stereo 48 kHz vocal track with full ABC score planning renders in **45.4 seconds** wall-clock) while saving **~1.7 GiB VRAM** and requiring **zero modifications** to upstream `ACE-Music-V1-Flash`.

## What It Does

1. **Fixes Missing `pause`/`resume` in `nanovllm` (`lm_nanovllm.py`) + Eliminates Single-GPU CUDA Thrashing (`ACEMUSIC_LOW_VRAM=1`)** — By default, ACE Music v1 Flash runs `lm` (CUDA Graph) and `audio` (DiT) concurrently in two separate CUDA processes. Even with `ACEMUSIC_LOW_VRAM=1`, upstream only checked `self.controls.hold` in the `vllm` worker (`lm.py`) — **`lm_nanovllm.py` never checked `self.controls.hold`**, leaving `paused_seconds = 0.0` and causing continuous dual-context GPU thrashing (`10.4 s` DiT windows, `2.78 s` decoder, `28–33 tok/s` LM on 5-minute tracks). `ace-turbo` hooks `acemusic.lm.stages.serve` to honor `self.controls.hold` cleanly (`torch.cuda.synchronize()` before waiting), cutting 768-frame DiT windows from **`10.4 s → 1.07 s` (`9.7×`)**, decoder from **`2.78 s → 0.87 s` (`3.2×`)**, and restoring active LM decode to **`141.5 tok/s`**!
2. **Split-K CUDA FlashDecoding for `nanovllm` (`cos = 1.000000`, up to `7.43×` faster at 8K–12K context)** — Replaces upstream's serial 8-CTA Triton `_decode_kernel[(heads,)]` with a CUDA-Graph-capture-safe 32-split × 8-head Split-K FlashDecoding kernel (`128`-bit `uint4` K/V loads), eliminating the 2× end-of-song slowdown on long 5-minute tracks.
3. **Native CUDA `causal_conv1d_k4` (`cos = 0.999996`)** — Replaces the slow PyTorch `F.conv1d` fallback on Qwen3.5 Gated DeltaNet layers when the optional `causal-conv1d` wheel isn't installed (especially painful on ARM64 / Blackwell).
4. **Row-Wise × Channel-Wise FP8 E4M3 SwiGLU MLPs (`mlp_only`, `cos = 0.987360`, `1.31×` DiT speedup)** — Single-pass register-resident row-wise BF16→FP8 quantization + fused SwiGLU-to-FP8 kernel + `torch._scaled_mm` FP8 Tensor Cores across all 24 DiT MLP blocks, leaving attention/GDN projections in BF16 to protect outlier channels and audio fidelity.
5. **Native 128-bit Coalesced W4A16 LM GEMV (`cos = 1.000000`)** — Drops into `nanovllm`'s `Int4Linear` for group-size-32 decode GEMV, hitting ~92% of physical memory bandwidth (`143.8 tok/s` uncontended on GB10).
6. **Zero-Touch Injection (`sitecustomize.py`)** — Prepend `ace-turbo/` to `PYTHONPATH` and set `ACE_TURBO=1`; ACE's spawned `lm` and `audio` worker subprocesses pick up all kernels automatically with zero edits to upstream files.

## Requirements

- **NVIDIA GPU with FP8 Tensor Cores (`sm_89+`)**: RTX 40-series (Ada, `sm_89`), H100/H200 (Hopper, `sm_90`), RTX 50-series / B200 (Blackwell, `sm_120`), or DGX Spark GB10 (`sm_121`).
- **CUDA Toolkit (`nvcc`)** matching your PyTorch CUDA version (CUDA 12.4+ recommended; CUDA 13.x supported).
- **PyTorch 2.5+** with `torch._scaled_mm` row-wise × channel-wise FP8 support and an existing **ACE Music v1 Flash** installation.

## Quick Start

### 1. Build `libace_turbo.so`

```bash
cd ace-turbo
make
```

`Makefile` auto-detects your GPU via `nvidia-smi`. To target a specific architecture or build a fat binary:

```bash
make ARCH=sm_89    # RTX 4090 / L40S (Ada)
make ARCH=sm_90    # H100 / H200 (Hopper)
make ARCH=sm_120   # RTX 5090 / B200 (Blackwell)
make ARCH=sm_121   # DGX Spark GB10 (Blackwell)
make ARCH=all      # Fat binary (sm_89 + sm_90 + sm_120 + sm_121)
```

### 2. Verify Parity & Benchmark on Your GPU

```bash
python3 ace_turbo.py --models-dir /path/to/ace-music-flash-models --verify
```

### 3. Run ACE Music v1 Flash with ACE-Turbo

```bash
export ACEMUSIC_LOW_VRAM=1
export ACE_TURBO=1
export PYTHONPATH="/path/to/ai-utilities/ace-turbo${PYTHONPATH:+:$PYTHONPATH}"

# Run upstream ACE CLI or server normally — workers auto-hook on startup:
acemusic generate --caption "warm indie acoustic folk" --lyrics "..." --abc --out ./out
```

Confirm activation in stderr logs:

```text
[ace-turbo] CUDA active: Split-K FlashDecoding (32 splits x 8 heads)
[ace-turbo] CUDA active: native 128-bit W4A16 LM GEMV
[ace-turbo] active: nanovllm pause/resume GPU yield during DiT windows
[ace-turbo] CUDA active: causal_conv1d_k4 + 24 FP8 SwiGLU MLPs
```

### Automatic Integration with `spark-music-studio`

If you run [`../spark-music-studio/`](../spark-music-studio/) from a clone of `ai-utilities`, simply run `make` inside `ace-turbo/`. `spark-music-studio/ace_worker.py` automatically sets `ACEMUSIC_LOW_VRAM=1`, detects `../ace-turbo/libace_turbo.so`, and injects `ACE_TURBO=1` into the resident ACE workers on startup.

## Measured Benchmarks (NVIDIA DGX Spark GB10, `sm_121`, 273 GB/s LPDDR5X)

### Kernel-Level Parity & Speed (Isolated, Uncontended)

| Kernel / Stage | Reference | ACE-Turbo | Cosine Parity | Speedup / Notes |
|---|---|---|---|---|
| **LM W4A16 GEMV** (`K=2048`, `K=6144`) | Triton (`6.95 ms/tok`) | Native 128-bit CUDA (`6.95 ms/tok`, `143.8 tok/s`) | `1.000000` (`0.00000` max err) | ~92% of 273 GB/s DRAM ceiling |
| **LM Decode Attention (`ctx=4K / 8K / 12K`)** | Triton 8-CTA (`136.7 / 271.0 / 424.9 µs`) | Split-K 32×8 CUDA (`21.5 / 36.5 / 82.9 µs`) | `1.000000` (`0.00000` max err) | **6.35× / 7.43× / 5.12×** faster (CUDA-Graph safe) |
| **DiT `causal_conv1d_k4`** | PyTorch `F.conv1d` fallback | Native CUDA `k=4` + SiLU | `0.999996` | Zero external wheel needed |
| **Single `FP8SwiGLUMLP`** | PyTorch BF16 SwiGLU | Row×Col FP8 + fused SwiGLU-FP8 | `0.997948` | Eliminates `[M, 6144]` BF16 round-trip |
| **Full 24-layer DiT (`L=1024`)** | PyTorch BF16 (`101.2 ms/NFE`) | `mlp_only` FP8 + CUDA conv1d (`77.5 ms/NFE`) | `0.987360` | **1.31×** faster, **-1.7 GiB** VRAM |

### End-to-End Warm Generation (90.0 s Track with `--abc` Score Planning, GB10 `sm_121`)

| Stage | Stock Dual-Process (Contended `nanovllm`) | ACE-Turbo + `nanovllm` Pause + Split-K | Speedup |
|---|---|---|---|
| **Active Music Decode** | 28–45 tok/s | **141.5 tok/s** (`15.9 s` active + `6.0 s` paused) | **3.1×–5.0×** |
| **DiT Window (768 frames, 16 NFE)** | ~10.4 s (contended) | **1.07 s** | **~9.7×** |
| **48 kHz Decoder Window** | ~2.78 s (contended) | **0.87 s** | **~3.2×** |
| **Music + Audio Phase (90.0 s audio)** | ~80+ s | **21.9 s (`4.1×` real time)** | **~3.7×** |
| **Total Warm Wall Time (incl. 1,093-tok ABC)** | ~140+ s | **44.2 s (`2.04×` real time)** | **~3.2×** |

## Drop-In AI Agent Setup Prompt

Paste this to any coding agent on a machine with ACE Music v1 Flash installed:

> Clone `https://github.com/tedinoue/ai-utilities`, build `ace-turbo` with `make` (matching the local NVIDIA `sm_89+` GPU), run `python3 ace_turbo.py --models-dir <ACE_MODELS_DIR> --verify` to confirm kernel parity, and configure my ACE Music v1 Flash launcher (or `spark-music-studio`) with `ACEMUSIC_LOW_VRAM=1`, `ACE_TURBO=1`, and `PYTHONPATH=<path>/ace-turbo:$PYTHONPATH`.

## Architecture

See [WHITEPAPER.md](WHITEPAPER.md) for the full performance analysis, single-GPU thrashing root cause, FP8 quantization precision trade-offs (`all_linear` vs `mlp_only`), and CUDA kernel design.

## License

MIT — see [../LICENSE](../LICENSE). Upstream ACE Music v1 Flash code and weights remain under their respective licenses.
