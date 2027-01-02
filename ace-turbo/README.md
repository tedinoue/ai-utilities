# ACE-Turbo (`ace-turbo`)

A zero-dependency, zero-patch NVIDIA CUDA + Row-wise/Channel-wise FP8 + CUDA Graph + Speculative Decoding accelerator for **[ACE Music v1 Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash)** on Ada, Hopper, and Blackwell GPUs (`sm_89` / `sm_90` / `sm_120` / `sm_121`).

Delivers **2.75×–3.3× faster than real time** warm song generation on single-GPU NVIDIA systems (a full **4:50 / 290 s** 48 kHz stereo vocal track with full `--abc` score planning renders in **105 s** warm with `ab3`, or **~87 s** on melody-preserving remixes; a 3-minute track finishes in **~60 s**) while preserving exact acoustic fidelity and requiring **zero modifications** to upstream `ACE-Music-V1-Flash`.

## What It Does (v3)

1. **DSpark Speculative Decoding for ABC (`K=5`, exact lossless sampling, up to `216+ tok/s`)** — Auto-detects ACE's official `drafter/` checkpoint (when present) and accelerates `abc` score planning with 4 custom CUDA/FP8 components:
   - **Causal Split-K Block-Verify FlashDecoding (`ace_extend_attn_splitk_d256_bf16`, `cos = 0.999996`)**: Replaces upstream's 24,576-row masked SDPA `extend_attention` (**11.4× faster**, `1.73 ms → 0.15 ms`).
   - **Fused Multi-Token GDN Block Step + `O(1)` Commit Replay (`ace_gdn_block_step_kd128_vd128`, `cos = 1.000000`)**: Loads each head's float32 recurrent state into registers **once** across all `M=6` verify steps (`0.71 ms` total across all 24 visits) and replaces upstream's `31.5 ms` full-model rollback re-run with a **`0.28 ms` state-only replay (112× faster `commit()`)**.
   - **CUDA-Graphed Target Verify (`M=6`) + FP8 5-Layer Drafter + INT8 Markov Head + Zero-Sync Vectorized Rejection Sampling**: Cuts a full DSpark round from `81.7 ms → 17.9 ms` (**4.6× faster**), speeding up ABC from **`76 tok/s` (v1) → `149–226 tok/s` (v3)** while leaving high-entropy `music` tokens on our `143–148 tok/s` single-token CUDA Graph.
2. **Decoupled `pause`/`resume` in `nanovllm` (`ACE_TURBO_PAUSE_LM=1`) + Resident Audio on >=16 GiB GPUs** — Hooks `acemusic.lm.stages.serve` and `acemusic.pipeline.Pipeline` so the LM cleanly yields during DiT windows while DiT + Decoder stay permanently GPU-resident (avoiding `ACEMUSIC_LOW_VRAM=1`'s 28×/song weight re-uploads and 4 GiB allocator cap, while still parking the one-shot 2.8 GiB text encoders via `ACEMUSIC_PARK_ENCODERS=1`).
3. **Indexed Per-Row INT8 `lm_head` CUDA GEMV/GEMM (`cos = 0.999964`) + Stage Vocabulary Narrowing + Fast `top-k`** — Quantizes the tied output head per row to INT8 (zero stage-switch tensor copying), narrows `plan` (non-music) and `abc` (`127,786` pure-ASCII tokens), and replaces full-vocab `torch.sort` with `O(N + K log K)` `torch.topk` (**2.7×–6.0× faster `lm_head`**).
4. **Split-K CUDA FlashDecoding for `nanovllm` (`cos = 1.000000`, up to `7.43×` faster at 8K–12K context)** — Replaces upstream's serial 8-CTA Triton `_decode_kernel[(heads,)]` with a CUDA-Graph-capture-safe 32-split × 8-head Split-K FlashDecoding kernel (`128`-bit `uint4` K/V loads), maintaining **142+ tok/s** even past 11K context on 5-minute tracks.
5. **Fused Single-Pass CUDA RMSNorm Kernels (`Qwen3_5RMSNorm` + `Qwen3_5RMSNormGated`, `cos = 1.000000 / 0.999996`)** — Collapses 81 calls/NFE of 10-kernel PyTorch FP32/BF16 cast-and-normalize chains into single-pass register-resident CUDA kernels (**29×–46× faster**).
6. **Full Row-Wise × Channel-Wise FP8 E4M3 DiT + Native `causal_conv1d_k4` + Per-Shape DiT CUDA Graphs (`cos = 0.999760` vs BF16, `1.68×` faster)** — Combines native `causal_conv1d_k4`, 74 FP8 attention/GDN projections, 24 fused SwiGLU-to-FP8 MLPs, 79 fused RMSNorms, `cudnn.benchmark = True`, and per-`(frames, prefix_len)` CUDA Graph capture (`~54 ms` capture, reused across all ODE steps × 14 windows).
7. **Native 128-bit Coalesced W4A16 LM GEMV (`cos = 1.000000`)** — Drops into `nanovllm`'s `Int4Linear` for group-size-32 decode GEMV, hitting ~95% of physical memory bandwidth (`143–148 tok/s` uncontended on GB10).
8. **Zero-Touch Injection (`sitecustomize.py`)** — Prepend `ace-turbo/` to `PYTHONPATH` and set `ACE_TURBO=1`; ACE's spawned `lm` and `audio` worker subprocesses pick up all kernels automatically with zero edits to upstream files.

## Requirements

- **NVIDIA GPU with FP8 Tensor Cores (`sm_89+`)**: RTX 40-series (Ada, `sm_89`), H100/H200 (Hopper, `sm_90`), RTX 50-series / B200 (Blackwell, `sm_120`), or DGX Spark GB10 (`sm_121`).
- **CUDA Toolkit (`nvcc`)** matching your PyTorch CUDA version (CUDA 12.4+ recommended; CUDA 13.x supported).
- **PyTorch 2.5+** with `torch._scaled_mm` row-wise × channel-wise FP8 support and an existing **ACE Music v1 Flash** installation.
- *(Optional, for speculative ABC)* Download ACE's official `drafter/` folder from `ACE-Music/ACE-Music-V1-Flash` into `<MODELS_DIR>/drafter/`. If absent, `ace-turbo` skips speculative decoding cleanly and runs standard narrowed INT8 ABC (`121+ tok/s`).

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

acemusic generate --caption "warm indie acoustic folk" --lyrics "..." --abc --sampler ab3 --out ./out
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
[ace-turbo] CUDA v3 active: DSpark speculative ABC (K=5, 5 FP8 layers, INT8 markov, CUDA Graph verify)
[ace-turbo] CUDA v2 active: causal_conv1d_k4 + 79 fused RMSNorms + 74 FP8 attn/gdn + 24 FP8 SwiGLU MLPs + CUDAGraph=True
```

Optional environment toggles (all default `1` unless noted):
- `ACE_TURBO_SPEC_DECODE=0` — disable DSpark speculative ABC
- `ACE_TURBO_SPEC_K=5` — number of draft proposals per round (`2..8`, default `5`)
- `ACE_TURBO_DRAFTER=/path/to/drafter` — explicit DSpark drafter directory
- `ACE_TURBO_INT8_LM_HEAD=0` — keep BF16 `lm_head`
- `ACE_TURBO_ABC_ASCII=0` — disable pure-ASCII narrowing on `abc` stage
- `ACE_TURBO_FULL_FP8=0` — use MLP-only FP8 on DiT (leave attn/GDN linears in BF16)
- `ACE_TURBO_DIT_GRAPH=0` — disable DiT CUDA Graph capture

### Automatic Integration with `spark-music-studio`

If you run [`../spark-music-studio/`](../spark-music-studio/) from a clone of `ai-utilities`, simply run `make` inside `ace-turbo/`. `spark-music-studio/ace_worker.py` automatically detects `../ace-turbo/libace_turbo.so`, detects GPU VRAM (`>=16 GiB` vs low-VRAM), and injects all ACE-Turbo v3 settings into the resident ACE workers on startup.

## Measured Benchmarks (NVIDIA DGX Spark GB10, `sm_121`, 273 GB/s LPDDR5X)

### Kernel-Level Parity & Speed (Isolated, Uncontended)

| Kernel / Stage | Reference | ACE-Turbo v3 | Cosine Parity | Speedup |
|---|---|---|---|---|
| **LM W4A16 GEMV** (`K=2048`, `K=6144`) | Triton (`6.95 ms/tok`) | Native 128-bit CUDA | `1.000000` | ~95% of 273 GB/s DRAM ceiling |
| **LM Decode Attention (`ctx=4K / 8K / 12K`)** | Triton 8-CTA (`136.7 / 271.0 / 424.9 µs`) | Split-K 32×8 CUDA (`21.5 / 36.5 / 82.9 µs`) | `1.000000` | **6.35× / 7.43× / 5.12×** |
| **LM Block-Verify `extend_attention` (`M=9, 4K`)** | 24K masked SDPA (`1.73 ms`) | Causal Split-K CUDA (`0.15 ms`) | `0.999996` | **11.41×** |
| **LM GDN Block Step & Commit (`24 layers`)** | Eager / full-model rollback (`31.5 ms`) | Fused CUDA register state (`0.71 / 0.28 ms`) | `1.000000` | **112×** (`commit()`) |
| **LM `lm_head` (`plan` / `abc` 128k / `music`)** | BF16 `F.linear` (`6.48 / 6.48 / 0.89 ms`) | Indexed INT8 CUDA (`2.38 / 1.07 / 0.30 ms`) | `0.999964` | **2.72× / 6.05× / 2.94×** |
| **DiT `Qwen3_5RMSNorm` (`D=2048` / `D=256`)** | PyTorch (`0.20 / 0.21 ms`) | Single-pass CUDA (`0.007 / 0.007 ms`) | `1.000000` | **28.7× / 31.7×** |
| **DiT `Qwen3_5RMSNormGated` (`D=128`)** | PyTorch (`0.39 ms`) | Single-pass CUDA (`0.008 ms`) | `0.999996` | **45.8×** |
| **Full 24-layer DiT (`768+300` tok, 32-NFE)** | Pure BF16 (`83.01 ms/NFE`, `2.66 s/win`) | Full FP8 + Fused Norms + CUDAGraph (`49.55 ms/NFE`, `1.59 s/win`) | `0.999760` | **1.68×** vs BF16 (**1.42×** vs v1) |

### Controlled Same-Seed DiT Solver Spectrogram Comparison (48 kHz Stereo vs 50-NFE Ground Truth)

| Solver | DiT Time / Win (1,856 tok) | Latent Cosine vs 50-NFE GT | Latent SNR | 16–22 kHz Band Δ | Notes |
|---|---|---|---|---|---|
| **`midpoint` (32 NFE)** | `3.01 s` | `0.9996` | `30.8 dB` | `+0.40 dB` | Belt-and-suspenders mastering |
| **`ab3` (16 NFE, default)** | **`1.53 s`** | **`0.9994`** | **`29.3 dB`** | **`+0.45 dB`** | Within `±0.09 dB` of `midpoint` across 20 Hz–22 kHz at **2× speed** |
| **`euler` (16 NFE)** | `1.49 s` | `0.9985` | `25.2 dB` | `-0.90 dB` | Measurable top-octave rolloff for only 0.03 s savings |

### End-to-End Warm Generation: 4:50 (`290 s`) Vocal Track with `--abc` (1,088-token lyrics, GB10)

| Stage | ACE-Turbo v1 (`midpoint`) | ACE-Turbo v2 (`midpoint`) | ACE-Turbo v3 (`ab3` + DSpark ABC) | Total Savings |
|---|---|---|---|---|
| **Plan + ABC Score** | `40.8 s` (`76 tok/s`) | `~27.6 s` (`121.5 tok/s`) | **`21.0 s`** (`149–226 tok/s`, DSpark `K=5`) | **-19.8 s (1.94×)** |
| **Music LM Active (`7,245` tok)** | `57.6 s` (`126 tok/s`) | `51.4 s` (`141 tok/s`) | **`50.7 s`** (`142.8 tok/s` past 11K ctx) | **-6.9 s** |
| **DiT (14 windows)** | `59.9 s` (`4.28 s/win`) | `42.7 s` (`3.01 s/win`) | **`22.1 s`** (`1.53 s/win`, `ab3`) | **-37.8 s (2.71×)** |
| **48 kHz Audio Decoder (14 win)** | `13.2 s` (`0.94 s/win`) | `11.9 s` (`0.86 s/win`) | **`11.6 s`** (`0.83 s/win`) | **-1.6 s** |
| **Total Warm Wall Time (290 s audio)** | **`171.5 s`** (`1.69× RT`) | **`133.6 s`** (`2.17× RT`) | **`105.4 s`** (**`2.75× RT`**) | **`-66.1 s` (1.63× faster vs v1!)** |

*(Remixes reusing `score.abc` finish 4:50 audio in **~87 s / 3.3× real time**; fresh 3:00 tracks with ABC finish in **~60 s / 3.0× real time**.)*

## Drop-In AI Agent Setup Prompt

Paste this to any coding agent on a machine with ACE Music v1 Flash installed:

> Clone `https://github.com/tedinoue/ai-utilities`, build `ace-turbo` with `make` (matching the local NVIDIA `sm_89+` GPU), optionally download `drafter/` from `ACE-Music/ACE-Music-V1-Flash` into `<ACE_MODELS_DIR>/drafter/` for speculative ABC acceleration, run `python3 ace_turbo.py --models-dir <ACE_MODELS_DIR> --verify` to confirm kernel parity, and configure my ACE Music v1 Flash launcher (or `spark-music-studio`) with `ACE_TURBO=1`, `ACE_TURBO_PAUSE_LM=1`, `ACEMUSIC_PARK_ENCODERS=1` (or `ACEMUSIC_LOW_VRAM=1` on <16 GiB GPUs), and `PYTHONPATH=<path>/ace-turbo:$PYTHONPATH`.

## Architecture

See [WHITEPAPER.md](WHITEPAPER.md) for the full performance analysis, single-GPU thrashing root cause, FP8 quantization precision trade-offs, and CUDA kernel design.

## License

MIT — see [../LICENSE](../LICENSE). Upstream ACE Music v1 Flash code and weights remain under their respective licenses.
