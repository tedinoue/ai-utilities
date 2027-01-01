# `groova-dit-fp8`

A standalone C++/CUDA **FP8 E4M3 + CUDA Graph** FlowHead DiT accelerator (`libgroova_dit_fp8.so`) for **[GroovaMusic](https://github.com/inclusionAI/GroovaMusic)** — delivering a **3.4× end-to-end speedup** (`1.82×` per FlowHead step) with **`0.999668` cosine similarity** against PyTorch BF16 and **~6.3 GiB loaded / ~7.5–8.0 GiB peak VRAM**, fitting comfortably on 8–12 GB GPUs.

See [WHITEPAPER.md](WHITEPAPER.md) for the complete architecture, tensor geometry, fused FP8 GEMM layout, CUDA Graph capture strategy, and VRAM budget breakdown.

## Benchmarks (NVIDIA DGX Spark GB10 `sm_121`)

| Metric | PyTorch BF16 | `libgroova_dit_fp8.so` (FP8 E4M3 + CUDA Graph) | Delta |
|---|---|---|---|
| **FlowHead step latency** | `7.604 ms/step` | **`4.172 ms/step`** | **1.82× faster** |
| **End-to-end 3.5–4 min song** | `926.1 s` | **`269.7 s`** (~12.4 s per 10 s of audio) | **3.4× faster** |
| **Numerical parity vs BF16** | reference | **`cosine = 0.999668`** (`mean_err = 0.04534`, `max_err = 0.28125`) | zero audible loss |
| **Peak CUDA VRAM (`--verify`)** | — | **`6.02 GiB` allocated / `6.30 GiB` reserved** (~7.5–8.0 GiB full song w/ KV + MSVAE) | fits 8–12 GB GPUs |

## Hardware & License Requirements

- **GPU:** NVIDIA **Ada (`sm_89`, RTX 40xx)**, **Hopper (`sm_90`, H100/H200)**, or **Blackwell (`sm_120`/`sm_121`, RTX 50xx / DGX Spark)** with CUDA 12+ (`cuBLASLt` FP8 E4M3 Tensor Cores). *Ampere (`sm_86`, RTX 30xx) does not support native FP8 Tensor Cores.*
- **License split:** This CUDA engine and Python wrapper are **MIT licensed**. Upstream `inclusionAI/GroovaMusic` model weights carry a **non-commercial academic/research license** — check upstream terms before any commercial use.

---

## Build & Verify

```bash
# Auto-detects local GPU SM via nvidia-smi (or pass ARCH=sm_89 | sm_90 | sm_120 | sm_121 | all)
make

# Verify numerical parity, step latency, and peak VRAM against PyTorch BF16
python3 run_groova_fp8.py \
  --model-dir /path/to/GroovaMusic \
  --groova-repo /path/to/groova-music \
  --verify
```

## Generate a Track

Create a JSON prompt file (`prompt.json`):
```json
{
  "style_prompt": "Warm acoustic folk ballad, 88 BPM, fingerpicked acoustic guitar, intimate close harmonies",
  "lyrics": "[Verse 1]\nMorning light across the floor\nCoffee cooling by the door..."
}
```

Run with ABC-notation chain-of-thought planning (`--cot`):
```bash
python3 run_groova_fp8.py \
  --model-dir /path/to/GroovaMusic \
  --groova-repo /path/to/groova-music \
  --input prompt.json \
  --output-dir ./out \
  --cot
```

## Drop-In Python Usage

```python
from run_groova_fp8 import GroovaDitFP8

# Replace FlowHead on any loaded GroovaMusic instance:
gm.model.feat_decoder.estimator = GroovaDitFP8(gm.model.feat_decoder.estimator)
torch.cuda.empty_cache()
```

---

## License

MIT — see [../LICENSE](../LICENSE).
