# `parakeet-turbo`

A pure C++/CUDA inference engine for **[NVIDIA Parakeet-TDT-0.6B-v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)** — **~1.4 MB binary**, zero Python, zero PyTorch, and zero NeMo runtime dependencies.

Runs at **550–700× real-time** on NVIDIA DGX Spark (GB10) with **~0.40 s cold start** and **exact parity** with NeMo PyTorch (`cos_sim = 0.9996` after all 24 FastConformer layers), emitting native word-level timestamps in a single pass.

---

## Measured Benchmarks (NVIDIA DGX Spark GB10, `sm_121`)

| Metric | CPU WhisperX (`small`) | Stock NeMo Parakeet-TDT-0.6B-v3 (GPU) | **`parakeet-turbo` (C++/CUDA)** | Speedup |
|---|---:|---:|---:|---|
| **Cold start** (load + JIT) | ~3–5 s | `~14.8 s` (`7.3 s` load + `7.5 s` JIT) | **`0.40 s`** | **37× vs NeMo** |
| **15 s vocal clip** (warm) | — | ~0.61 s | **`21.4 ms`** (`702× RT`) | **28× vs NeMo** |
| **3:37 song** (*48 kHz 24-bit stereo*, warm) | `34.7 s` | `1.56 s` (`139× RT`) | **`345.8 ms`** (`627× RT`) | **4.5× vs NeMo · 100× vs WhisperX** |
| **4:19 song** (*48 kHz 24-bit stereo*, warm) | `44.1 s` | `2.66 s` (`97× RT`) | **`467.8 ms`** (`554× RT`) | **5.7× vs NeMo · 94× vs WhisperX** |
| **End-to-end lyric sync** (cold + resample + DP align) | `34.7–44.1 s` | `~16–18 s` (cold) | **`1.09–1.19 s`** (cold) | **~35–40× vs WhisperX** |

### Per-Stage Profile Breakdown (3:37 song, `T_enc = 2,711` frames, warm)

| Stage | Time |
|---|---:|
| GPU STFT + 128-bin Slaney log-mel frontend (`cuFFT` + `cuBLAS`) | `1.9 ms` |
| 8× Depthwise-Separable Conv2d subsampling (`pre_encode`) | `14.2 ms` |
| 24-layer FastConformer BF16 Tensor Core encoder | `212.5 ms` |
| 2-layer LSTM + per-row INT8 TDT greedy decode (`1,032` steps, `607` tokens) | `117.1 ms` |
| **Total warm GPU inference** | **`345.8 ms` (`627× RT`)** |

### Layer-by-Layer Numerical Parity vs NeMo PyTorch (15 s clip)

| Stage | Shape | Cosine Similarity | Mean Abs Diff |
|---|---|---:|---:|
| Log-mel frontend (`mel`) | `(1501, 128)` | `1.000000` | `0.00000` |
| 8× ConvSubsampling (`pre_encode`) | `(188, 1024)` | `0.999999` | `0.43192` *(range ±6360)* |
| Conformer Layer 0 (`layer0`) | `(188, 1024)` | `0.999998` | `0.01605` |
| Full 24-layer Encoder (`enc_out`) | `(188, 1024)` | `0.999595` | `0.00027` |
| Decoded text | 27 words | **Exact character-for-character match** | — |

---

## How the Optimizations Work

1. **Zero-Python / Zero-NeMo Native Binary (`~1.4 MB`, 37× faster cold start):**
   Stock NeMo pays `~7.3 s` to import Python/PyTorch/NeMo and unpack the `.nemo` archive, plus `~7.5 s` of first-call cuDNN/Lhotse JIT overhead (`~14.8 s` total). `parakeet-turbo` links only `libcudart`, `libcublas`, and `libcufft`, and loads a single 64-byte-aligned binary weight file (`.ptb`, `1.23 GB`).
2. **Double-Buffered 32 MB Pinned Streaming Weight Loader (`4.0 s → 0.40 s`):**
   Naive `cudaMemcpy` from unpinned `mmap` pages faults 4 KB pages through CUDA's staging buffer (`~3.6–4.2 s`). Streaming `pread` into two alternating 32 MB `cudaMallocHost` pinned buffers overlapped with `cudaMemcpyAsync` drops full model upload to **`~400 ms`** on both unified-memory DGX Spark and discrete PCIe GPUs (e.g., RTX 3060/4090).
3. **100% GPU Mel Frontend (`1.9 ms`):**
   Preemphasis (`0.97`), zero-padding, centered 400-pt Hann windowing, batched 512-pt `cufftExecR2C`, power spectrum, cuBLAS Slaney mel filterbank GEMM, and unbiased per-feature normalization all run on GPU with exact `cos_sim = 1.000000` match to NeMo's featurizer.
4. **Export-Time BatchNorm Folding + BF16 Tensor Core FastConformer (`212.5 ms` for 24 layers):**
   - All 24 Conformer Conv-module `BatchNorm1d` layers are folded at export time into `scale * x + shift`.
   - Every large projection (`Q/K/V/P/O`, `FFN1/FFN2`, `PWConv1/PWConv2`, `pre_encode.out`) runs in BF16 Tensor Cores (`cublasGemmEx` / `cublasGemmStridedBatchedEx` with `CUBLAS_COMPUTE_32F` FP32 accumulation).
   - Overflow-safe `safe_sigmoid` (`exp(-|x|)`) prevents `expf(+146)` NaNs on FastConformer's large intermediate activations (`±150`).
5. **Zero-Copy Fused `rel_shift` + Half-Bandwidth BF16 RelPos Attention:**
   NeMo's `rel_shift` allocates a padded tensor, reshapes, and slices every layer. Algebraically, `rel_shift(BD)[h, q, k] == BD[h, q, (T - 1) - q + k]`. Our fused `k_relpos_softmax_bf16` kernel reads that offset directly with zero copies, while storing intermediate `AC` and `BD` score matrices in BF16 (cutting attention-score DRAM traffic in **half** across all 24 layers, while keeping softmax max/exp/sum in FP32).
6. **Fused Depthwise Conv1d + Folded BatchNorm + Swish:**
   `k_dwconv1d_k9_bn_swish_bf16` executes `k=9` depthwise convolution, folded BatchNorm, and Swish in a single coalesced `[T, D]` kernel launch.
7. **Per-Row INT8 Vectorized `joint.out` TDT Greedy Decoder (`117 ms` for 1,032 steps):**
   - All `T_enc` encoder frames are projected into joint space (`1024 → 640`) in one upfront GEMM.
   - The `8198 × 640` joint output classifier (`21 MB` in FP32) is quantized once at load time to **per-row INT8 + FP32 scale** (`5.25 MB` — **4× less DRAM bandwidth per step**), executed via warp-parallel 128-bit `int4` loads (16 weights per lane) + single-block GPU argmax, skipping frames natively via TDT duration predictions (`[0, 1, 2, 3, 4]`).
8. **Automatic Long-Audio Streaming:**
   Runs full-context attention single-shot up to `5 min` (`310 s`, ideal for songs) and automatically chunks longer recordings (e.g., 1-hour audiobook chapters) in overlapping 5-minute windows with `<1.8 GB` peak VRAM.

---

## Quick Start

### 1. Export weights once (requires Python + NeMo)
```bash
python3 export_parakeet.py --out-dir ./weights
```
This downloads `nvidia/parakeet-tdt-0.6b-v3` (if not cached), folds BatchNorms, packs BF16/FP32 tensors, and writes `./weights/parakeet_tdt_0.6b_v3.ptb` (`1.23 GB`).

### 2. Build (compiles in ~4 s on any CUDA GPU: `sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_121`, …)
```bash
make              # targets your local GPU via -arch=native
# or specify an architecture explicitly:
make ARCH=sm_86   # e.g. RTX 3060 / Ampere
make ARCH=sm_121  # e.g. DGX Spark GB10
```

### 3. Run
```bash
# Plain text transcription (supports 16/24/32-bit WAV directly, auto-resamples to 16 kHz,
# and falls back to ffmpeg for MP3/M4A/FLAC/OGG)
./parakeet-turbo song.wav --model ./weights/parakeet_tdt_0.6b_v3.ptb

# Word-level JSON timestamps
./parakeet-turbo song.wav --json

# Profile per-stage GPU timings
./parakeet-turbo song.wav --warmup 1 --profile

# Persistent resident daemon (one audio path per line on stdin -> JSON line on stdout)
./parakeet-turbo --serve --model ./weights/parakeet_tdt_0.6b_v3.ptb
```

### Integration with `spark-music-studio`
[`../spark-music-studio/sync_lyrics.py`](../spark-music-studio/sync_lyrics.py) automatically discovers `../parakeet-turbo/parakeet-turbo` (or `~/.local/bin/parakeet-turbo` / `PARAKEET_TURBO_BIN`) and uses it with zero Python ML imports — falling back transparently to WhisperX on machines without CUDA.
