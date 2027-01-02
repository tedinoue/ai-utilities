# Parakeet-Turbo

Pure C++/CUDA inference engine for **NVIDIA Parakeet-TDT-0.6B-v3** — zero Python, zero PyTorch, and zero NeMo runtime dependencies.

## Highlights

- **Exact parity with NeMo PyTorch:** 100% GPU STFT + 128-bin Slaney log-mel frontend (`cos_sim = 1.000000`), 8× depthwise-separable Conv2d subsampling (`cos_sim = 0.999999`), 24-layer FastConformer BF16 Tensor Core encoder with zero-copy fused `rel_shift` attention (`cos_sim = 0.9996`), and 2-layer LSTM + per-row INT8 TDT greedy decoder with native word timestamps.
- **Zero-dependency runtime:** Only `libcudart`, `libcublas`, and `libcufft`. Includes a built-in 16/24/32-bit PCM & IEEE float WAV loader with windowed-sinc 16 kHz resampling (and automatic `ffmpeg` fallback for MP3/M4A/FLAC/OGG).
- **Automatic long-audio chunking:** Runs single-shot up to 5 minutes (`310 s`) and streams longer recordings (e.g., 1-hour audiobook chapters) in overlapping 5-minute windows with `<1.8 GB` peak VRAM.
- **CLI + Resident Daemon (`--serve`):** One-shot CLI for scripts (`--json`) or persistent stdin/stdout JSON server (`--serve`) for sub-second per-file latency.

## Measured Performance (NVIDIA DGX Spark GB10, `sm_121`)

| Audio | CPU WhisperX (`small`) | NeMo PyTorch (warm GPU) | **Parakeet-Turbo (cold)** | **Parakeet-Turbo (warm)** | Speedup vs WhisperX |
|---|---:|---:|---:|---:|---:|
| 15 s singing clip | — | ~0.61 s | `0.42 s` | **`21.4 ms`** (`702× RT`) | — |
| 3:37 song (*48 kHz 24-bit stereo*) | `34.7 s` | `1.56 s` (`139× RT`) | `0.85 s` | **`345.8 ms`** (`627× RT`) | **100× warm / 41× cold** |
| 4:19 song (*48 kHz 24-bit stereo*) | `44.1 s` | `2.66 s` (`97× RT`) | `0.99 s` | **`467.8 ms`** (`554× RT`) | **94× warm / 45× cold** |

*Cold model load: `~400 ms` (32 MB double-buffered pinned streaming upload of `1.23 GB` weights, vs `~15 s` cold start in NeMo).*

## Quick Start

### 1. Export weights once (requires NeMo)
```bash
python3 export_parakeet.py --out-dir ./weights
```

### 2. Build (works on `sm_121` DGX Spark, `sm_86` RTX 3060, `sm_89` RTX 4090, etc.)
```bash
make            # native GPU architecture
# or: make ARCH=sm_86
```

### 3. Run
```bash
# Plain text transcription
./parakeet-turbo song.wav --model ./weights/parakeet_tdt_0.6b_v3.ptb

# Word-level JSON timestamps
./parakeet-turbo song.wav --json

# Persistent resident daemon (one audio path per line on stdin -> JSON per line on stdout)
./parakeet-turbo --serve --model ./weights/parakeet_tdt_0.6b_v3.ptb
```
