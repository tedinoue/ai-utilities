# ACE-Turbo (`ace-turbo`)

A zero-dependency, zero-patch NVIDIA CUDA + Row-wise/Channel-wise FP8 + CUDA Graph accelerator for **[ACE Music v1 Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash)** on Ada, Hopper, and Blackwell GPUs (`sm_89` / `sm_90` / `sm_120` / `sm_121`).

Delivers **2.2×–7× faster** warm song generation on single-GPU NVIDIA systems (**>2.1×–2.6× faster than real time** on an NVIDIA GB10 even with full `--abc` score planning AND 32-NFE `midpoint` mastering!) while saving VRAM and requiring **zero modifications** to upstream `ACE-Music-V1-Flash`.

## What It Does (v2)

1. **Decoupled `pause`/`resume` in `nanovllm` (`ACE_TURBO_PAUSE_LM=1`) + Resident Audio on >=16 GiB GPUs** — By default, ACE Music v1 Flash runs `lm` (CUDA Graph) and `audio` (DiT) concurrently in two separate CUDA processes. Even with `ACEMUSIC_LOW_VRAM=1`, upstream only checked `self.controls.hold` in the `vllm` worker (`lm.py`) — **`lm_nanovllm.py` never checked `self.controls.hold`**, causing continuous dual-context GPU thrashing. Worse, on high-VRAM GPUs (>=16 GiB), `ACEMUSIC_LOW_VRAM=1` also parked and re-uploaded DiT + Decoder weights **28 times per song** and capped the audio worker allocator at 4 GiB. `ace-turbo` hooks both `acemusic.lm.stages.serve` and `acemusic.pipeline.Pipeline` so the LM cleanly yields during DiT windows while DiT + Decoder stay permanently GPU-resident (with one-shot text encoders parked via `ACEMUSIC_PARK_ENCODERS=1`).
2. **Indexed Per-Row INT8 `lm_head` CUDA GEMV (`cos = 0.999964`) + Stage Vocabulary Narrowing** — Upstream's `plan` and `abc` stages multiplied `lm_head` against all `280,845` BF16 rows (`1.15 GiB/token`, `6.48 ms/tok` on GB10). `ace-turbo` quantizes the tied output head once per row to INT8 with an indexed CUDA GEMV kernel (`zero` stage-switch tensor copying) and narrows `plan` (non-music rows) and `abc` (`127,786` pure-ASCII tokens), speeding up `lm_head` **2.7×–6.0×** (`abc` jumps from **`76 → 121.5 tok/s`**, `music` jumps from **`126 → 148 tok/s`**).
3. **Split-K CUDA FlashDecoding for `nanovllm` (`cos = 1.000000`, up to `7.43×` faster at 8K–12K context)** — Replaces upstream's serial 8-CTA Triton `_decode_kernel[(heads,)]` with a CUDA-Graph-capture-safe 32-split × 8-head Split-K FlashDecoding kernel (`128`-bit `uint4` K/V loads), maintaining **141+ tok/s** even past 8K–12K tokens on 5-minute tracks.
4. **Fused Single-Pass CUDA RMSNorm Kernels (`Qwen3_5RMSNorm` + `Qwen3_5RMSNormGated`, `cos = 1.000000 / 0.999996`)** — Collapses 81 calls/NFE of 10-kernel PyTorch FP32/BF16 cast-and-normalize chains into single-pass register-resident CUDA kernels (**29×–46× faster**, eliminating ~19 ms/NFE of pure memory-copy overhead).
5. **Full Row-Wise × Channel-Wise FP8 E4M3 DiT + Native `causal_conv1d_k4` + Per-Shape DiT CUDA Graphs (`cos = 0.999760` vs BF16, `1.68×` faster)** — Combines native `causal_conv1d_k4`, 74 FP8 attention/GDN projections, 24 fused SwiGLU-to-FP8 MLPs, 79 fused RMSNorms, and per-`(frames, prefix_len)` CUDA Graph capture (`~54 ms` one-time capture, reused across all 32 `midpoint` evaluations × 13+ windows).
6. **Native 128-bit Coalesced W4A16 LM GEMV (`cos = 1.000000`)** — Drops into `nanovllm`'s `Int4Linear` for group-size-32 decode GEMV, hitting ~95% of physical memory bandwidth (`148 tok/s` uncontended on GB10).
7. **Zero-Touch Injection (`sitecustomize.py`)** — Prepend `ace-turbo/` to `PYTHONPATH` and set `ACE_TURBO=1`; ACE's spawned `lm` and `audio` worker subprocesses pick up all kernels automatically with zero edits to upstream files.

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

On **>=16 GiB GPUs** (DGX Spark, RTX 4090/5090, A100/H100):

```bash
export ACE_TURBO=1
export ACE_TURBO_PAUSE_LM=1
export ACEMUSIC_PARK_ENCODERS=1
export PYTHONPATH="/path/to/ai-utilities/ace-turbo${PYTHONPATH:+:$PYTHONPATH}"

acemusic generate --caption "warm indie acoustic folk" --lyrics "..." --abc --out ./out
```

On **8–12 GiB GPUs** (laptops, RTX 4060/4070):

```bash
export ACEMUSIC_LOW_VRAM=1
export ACE_TURBO=1
export PYTHONPATH="/path/to/ai-utilities/ace-turbo${PYTHONPATH:+:$PYTHONPATH}"
```

Confirm activation in stderr logs:

```text
[ace-turbo] CUDA active: Split-K FlashDecoding (32 splits x 8 heads)
[ace-turbo] CUDA active: native 128-bit W4A16 LM GEMV
[ace-turbo] CUDA active: Indexed INT8 lm_head GEMV (280845x2048)
[ace-turbo] active: nanovllm pause/resume GPU yield + narrowed plan/abc vocab
[ace-turbo] CUDA v2 active: causal_conv1d_k4 + 79 fused RMSNorms + 74 FP8 attn/gdn + 24 FP8 SwiGLU MLPs + CUDAGraph=True
```

Optional environment toggles (all default `1`):
- `ACE_TURBO_INT8_LM_HEAD=0` — keep BF16 `lm_head`
- `ACE_TURBO_ABC_ASCII=0` — disable pure-ASCII narrowing on `abc` stage
- `ACE_TURBO_FULL_FP8=0` — use MLP-only FP8 on DiT (leave attn/GDN linears in BF16)
- `ACE_TURBO_DIT_GRAPH=0` — disable DiT CUDA Graph capture

### Automatic Integration with `spark-music-studio`

If you run [`../spark-music-studio/`](../spark-music-studio/) from a clone of `ai-utilities`, simply run `make` inside `ace-turbo/`. `spark-music-studio/ace_worker.py` automatically detects `../ace-turbo/libace_turbo.so`, detects GPU VRAM (`>=16 GiB` vs low-VRAM), and injects all ACE-Turbo v2 settings into the resident ACE workers on startup.

## Measured Benchmarks (NVIDIA DGX Spark GB10, `sm_121`, 273 GB/s LPDDR5X)

### Kernel-Level Parity & Speed (Isolated, Uncontended)

| Kernel / Stage | Reference | ACE-Turbo v2 | Cosine Parity | Speedup |
|---|---|---|---|---|
| **LM W4A16 GEMV** (`K=2048`, `K=6144`) | Triton (`6.95 ms/tok`) | Native 128-bit CUDA | `1.000000` | ~95% of 273 GB/s DRAM ceiling |
| **LM Decode Attention (`ctx=4K / 8K / 12K`)** | Triton 8-CTA (`136.7 / 271.0 / 424.9 µs`) | Split-K 32×8 CUDA (`21.5 / 36.5 / 82.9 µs`) | `1.000000` | **6.35× / 7.43× / 5.12×** |
| **LM `lm_head` (`plan` 280k / `abc` 128k / `music` 32.7k)** | BF16 `F.linear` (`6.48 / 6.48 / 0.89 ms`) | Indexed INT8 CUDA (`2.38 / 1.07 / 0.30 ms`) | `0.999964` | **2.72× / 6.05× / 2.94×** |
| **DiT `Qwen3_5RMSNorm` (`D=2048` / `D=256`)** | PyTorch (`0.20 / 0.21 ms`) | Single-pass CUDA (`0.007 / 0.007 ms`) | `1.000000` | **28.7× / 31.7×** |
| **DiT `Qwen3_5RMSNormGated` (`D=128`)** | PyTorch (`0.39 ms`) | Single-pass CUDA (`0.008 ms`) | `0.999996` | **45.8×** |
| **DiT `causal_conv1d_k4`** | PyTorch `F.conv1d` fallback | Native CUDA `k=4` + SiLU | `0.999996` | Zero external wheel needed |
| **Full 24-layer DiT (`768+300` tok, 32-NFE `midpoint`)** | Pure BF16 (`83.01 ms/NFE`, `2.66 s/win`) | v2 Full FP8 + Fused Norms + CUDAGraph (`49.55 ms/NFE`, `1.59 s/win`) | `0.999760` | **1.68×** vs BF16 (**1.42×** vs v1) |

### End-to-End Warm Generation: 4:50 (`290 s`) Vocal Track with `--abc` + `midpoint` (32 NFE/win, 1,088-token lyrics, GB10)

| Stage | ACE-Turbo v1 (`ACEMUSIC_LOW_VRAM=1`) | ACE-Turbo v2 (Full Stack) | Speedup / Savings |
|---|---|---|---|
| **ABC Score Generation** | `76 tok/s` (`40.8 s` for `2,718` tok) | **`121.5 tok/s`** (`~24.4 s` equiv., `30.6 s` for `3,481` tok) | **1.60×** (`~16 s` saved) |
| **Music LM Active (`7,250` tok, up to 11.8K ctx)** | `126 tok/s` (`57.6 s`) | **`141–148 tok/s`** (`51.4 s`) | **+12–18%** (`6.2 s` saved) |
| **DiT `midpoint` (14 windows × 32 NFEs)** | `4.28 s/win` avg, `4.86 s` w0 (`59.9 s`) | **`3.01 s/win`** steady (`42.7 s`) | **1.40×–1.62×** (`17.2 s` saved) |
| **48 kHz Audio Decoder (14 windows)** | `0.94 s/win` (`13.2 s`) | **`0.86 s/win`** warm (`11.9 s`) | **1.09×** (`1.3 s` saved) |
| **Total Warm Wall Time (290 s audio)** | `171.5 s` (`1.69×` real time) | **`~130–136 s`** (**`2.13×–2.23×` real time**) | **`~35–41 s` faster** |

## Drop-In AI Agent Setup Prompt

Paste this to any coding agent on a machine with ACE Music v1 Flash installed:

> Clone `https://github.com/tedinoue/ai-utilities`, build `ace-turbo` with `make` (matching the local NVIDIA `sm_89+` GPU), run `python3 ace_turbo.py --models-dir <ACE_MODELS_DIR> --verify` to confirm kernel parity, and configure my ACE Music v1 Flash launcher (or `spark-music-studio`) with `ACE_TURBO=1`, `ACE_TURBO_PAUSE_LM=1`, `ACEMUSIC_PARK_ENCODERS=1` (or `ACEMUSIC_LOW_VRAM=1` on <16 GiB GPUs), and `PYTHONPATH=<path>/ace-turbo:$PYTHONPATH`.

## Architecture

See [WHITEPAPER.md](WHITEPAPER.md) for the full performance analysis, single-GPU thrashing root cause, FP8 quantization precision trade-offs, and CUDA kernel design.

## License

MIT — see [../LICENSE](../LICENSE). Upstream ACE Music v1 Flash code and weights remain under their respective licenses.
