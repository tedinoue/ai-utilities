# `groova-dit-fp8`: Fused FP8 E4M3 + CUDA Graph Accelerator for the GroovaMusic FlowHead DiT

## 1. Bottleneck & Design Goals

**GroovaMusic** combines an autoregressive language model with a 16-layer MiniCPM4-style flow-matching Diffusion Transformer (**FlowHead**) that generates continuous acoustic latents decoded at 48 kHz stereo by MSVAE. In native PyTorch eager/BF16 execution, FlowHead dominates wall-clock latency because each 10-second audio segment invokes dozens of tiny sequential transformer passes (`batch=2` CFG × `L=23` tokens = `M=46`), leaving GPU Tensor Cores underutilized and incurring heavy Python/CUDA kernel launch overhead.

`groova-dit-fp8` replaces the entire 16-layer FlowHead forward pass with a single zero-dependency C++/CUDA shared library (`libgroova_dit_fp8.so`) invoked via `ctypes`:

- **Fused FP8 E4M3 Tensor Core GEMMs (`cuBLASLt`):** Quantizes all 16 transformer layer weights once at load time to FP8 E4M3 with per-tensor scale factors, fusing `Q/K/V` into one `[48, 1536] × [4608, 1536]^T` GEMM and `Gate+Up` into one `[48, 1536] × [12288, 1536]^T` GEMM.
- **Zero Python overhead via full CUDA Graph capture:** Captures all 16 transformer layers, RMSNorms, RoPE/attention, SwiGLU, dynamic activation quantization, and I/O projections into a single `cudaGraphExec_t`, launched in one call per diffusion step.
- **Instant startup:** Bypasses `torch.compile` warm-up completely; uploading weights, quantizing to FP8, and capturing the graph completes in under a second.

---

## 2. Exact Tensor Geometry & Alignment

FlowHead operates on fixed CFG-batched latent chunks:

| Parameter | Value | Notes |
|---|---|---|
| `B_SZ` | `2` | Classifier-free guidance batch |
| `L_SEQ` | `23` | `3` prefix/time + `16` condition + `4` target tokens |
| `M_REAL` | `46` | Active rows (`2 × 23`) |
| `M_PAD` | `48` | Zero-padded to 16-row alignment required by FP8 Tensor Cores |
| `H_DIM` | `1536` | Hidden dimension (`16` heads × `96` head dim) |
| `I_DIM` | `6144` | SwiGLU MLP intermediate width |
| `N_LAYERS` | `16` | MiniCPM4 transformer blocks |

Padding `M_REAL=46` to `M_PAD=48` inside the FP8 quantization kernel satisfies `cuBLASLt` 16-byte alignment constraints while zeroing rows `46..47` so they never pollute output reductions.

---

## 3. Kernel-Level Optimizations

1. **Fused RMSNorm + Multi-Block Atomic Absmax (`k_rmsnorm_and_amax`):** Computes layer normalization and simultaneously tracks the activation `absmax` using IEEE-754 positive-float `atomicMax` across thread blocks — eliminating a separate reduction pass and avoiding single-SM bottlenecks.
2. **Fused QKV and Gate+Up FP8 GEMMs:** Packs `[W_q; W_k; W_v]` (`4608 × 1536`) and `[W_gate; W_up]` (`12288 × 1536`) contiguously at load time, cutting transformer GEMM dispatches from 7 per layer to **4 per layer** (`QKV`, `O`, `Gate+Up`, `Down`).
3. **cuBLAS BF16 Tensor Core I/O Projections:** Keeps low-rank/boundary layers (`in_proj`, `cond_proj`, `out_proj`, `time_mlp`, `delta_time_mlp`) in BF16 via `cublasGemmEx` to preserve boundary precision where quantization error is most sensitive.
4. **Full 16-Layer CUDA Graph Capture (`groova_dit_capture_graph`):** Copies device input pointers into fixed graph buffers, replays the entire forward graph on a dedicated stream, and writes directly to the caller's pre-allocated PyTorch BF16 output tensor (`groova_dit_forward_dev`).

---

## 4. Verification & Memory Footprint

On an NVIDIA DGX Spark (Blackwell GB10 `sm_121`):

- **Parity (`--verify`, 100-step benchmark vs PyTorch BF16):**
  - `cosine = 0.999668`, `mean_err = 0.04534`, `max_err = 0.28125`
  - Step time: `7.604 ms/step` (PyTorch BF16) → `4.172 ms/step` (FP8 CUDA Graph) = **1.82×**
- **End-to-end 3.5–4 min song (`--cot`):**
  - `926.1 s` (BF16) → `269.7 s` (FP8 CUDA Graph) = **3.4×**
- **VRAM budget:**
  - `--verify` peak CUDA memory: **`6.02 GiB` allocated / `6.30 GiB` reserved**
  - Full song generation (including autoregressive KV cache + 434 MB MSVAE decoder): **~7.5–8.0 GiB** peak, fitting comfortably on 8–12 GB Ada/Hopper/Blackwell GPUs.

---

## 5. Hardware & Licensing Scope

- Requires **Ada (`sm_89`)**, **Hopper (`sm_90`)**, or **Blackwell (`sm_120`/`sm_121`)** for native `cuBLASLt` FP8 E4M3 Tensor Core GEMMs.
- `groova_dit_fp8.cu`, `run_groova_fp8.py`, and `Makefile` are released under **MIT**. Upstream `inclusionAI/GroovaMusic` weights remain subject to their upstream non-commercial academic research license.
