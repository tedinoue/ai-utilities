#pragma once
// Custom CUDA kernels for Parakeet-Turbo (FastConformer-TDT-0.6B-v3)

#include <cmath>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cufft.h>

namespace pk {

// ---- 1. Mel Spectrogram Frontend ----

// Preemphasis + zero-pad (pad=256 on each side) + centered 400-pt Hann window -> [T_total, 512]
__global__ void k_preemph_frame_window(
    const float* __restrict__ audio, int n_samples,
    const float* __restrict__ win400,
    float* __restrict__ frames, int T_total, float preemph
) {
    int t = blockIdx.x;
    int k = threadIdx.x; // 0..511
    if (t >= T_total || k >= 512) return;
    // Hann(400) centered in 512 -> nonzero only for k in [56..455]
    if (k < 56 || k >= 456) {
        frames[(size_t)t * 512 + k] = 0.0f;
        return;
    }
    int idx = t * 160 + k - 256; // unpadded sample index
    float val = 0.0f;
    if (idx >= 0 && idx < n_samples) {
        float cur = audio[idx];
        val = (idx == 0) ? cur : (cur - preemph * audio[idx - 1]);
    }
    frames[(size_t)t * 512 + k] = val * win400[k - 56];
}

// Complex R2C output [T_total, 257] -> Power spectrum [T_total, 257]
__global__ void k_power_spec(const cufftComplex* __restrict__ spec, float* __restrict__ power, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        cufftComplex c = spec[i];
        power[i] = c.x * c.x + c.y * c.y;
    }
}

// Log + per-feature normalize over T_valid (unbiased std + 1e-5), zero >= T_valid
// Input mel_in is [T_total, 128] row-major (produced by SGEMM power[T,257] @ fb[128,257]^T)
// Output mel_out is [T_total, 128] row-major (ready for Conv2d over (T, F))
__global__ void k_log_mel_norm(
    const float* __restrict__ mel_in,
    float* __restrict__ mel_out,
    int T_total, int T_valid, int n_mels, float guard
) {
    int m = blockIdx.x; // 0..127
    if (m >= n_mels) return;

    __shared__ float smem[256];
    int tid = threadIdx.x;

    // Pass 1: mean over [0..T_valid-1]
    float sum = 0.0f;
    for (int t = tid; t < T_valid; t += blockDim.x) {
        float v = logf(mel_in[(size_t)t * n_mels + m] + guard);
        mel_out[(size_t)t * n_mels + m] = v;
        sum += v;
    }
    smem[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float mean = smem[0] / (float)T_valid;
    __syncthreads();

    // Pass 2: unbiased variance over [0..T_valid-1]
    float var = 0.0f;
    for (int t = tid; t < T_valid; t += blockDim.x) {
        float d = mel_out[(size_t)t * n_mels + m] - mean;
        var += d * d;
    }
    smem[tid] = var;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float denom = (T_valid > 1) ? (float)(T_valid - 1) : 1.0f;
    float inv_std = 1.0f / (sqrtf(smem[0] / denom) + 1e-5f);
    __syncthreads();

    // Pass 3: normalize valid frames, zero out tail frames >= T_valid
    for (int t = tid; t < T_total; t += blockDim.x) {
        if (t < T_valid) {
            mel_out[(size_t)t * n_mels + m] = (mel_out[(size_t)t * n_mels + m] - mean) * inv_std;
        } else {
            mel_out[(size_t)t * n_mels + m] = 0.0f;
        }
    }
}

// ---- 2. 8x Depthwise-Separable Conv2d Subsampling ----

// Conv2d(1 -> C_out, k=3, s=2, p=1) + bias + ReLU
// Input:  [H_in, W_in] (single channel)
// Weight: [C_out, 3, 3], Bias: [C_out]
// Output: [H_out, W_out, C_out] (NHWC layout makes subsequent 1x1 pointwise GEMMs zero-copy!)
__global__ void k_conv2d_1_to_c_s2_relu(
    const float* __restrict__ in, int H_in, int W_in,
    const float* __restrict__ w, const float* __restrict__ b,
    float* __restrict__ out, int H_out, int W_out, int C_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = H_out * W_out * C_out;
    if (idx >= total) return;
    int c = idx % C_out;
    int tmp = idx / C_out;
    int ow = tmp % W_out;
    int oh = tmp / W_out;

    const float* wc = w + c * 9;
    float acc = b[c];
    #pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
        int ih = oh * 2 + kh - 1;
        if (ih < 0 || ih >= H_in) continue;
        #pragma unroll
        for (int kw = 0; kw < 3; ++kw) {
            int iw = ow * 2 + kw - 1;
            if (iw >= 0 && iw < W_in) {
                acc += in[(size_t)ih * W_in + iw] * wc[kh * 3 + kw];
            }
        }
    }
    out[idx] = acc > 0.0f ? acc : 0.0f;
}

// Depthwise Conv2d(C, groups=C, k=3, s=2, p=1) + bias in NHWC layout
__global__ void k_dwconv2d_s2_nhwc(
    const float* __restrict__ in, int H_in, int W_in,
    const float* __restrict__ w, const float* __restrict__ b,
    float* __restrict__ out, int H_out, int W_out, int C
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = H_out * W_out * C;
    if (idx >= total) return;
    int c = idx % C;
    int tmp = idx / C;
    int ow = tmp % W_out;
    int oh = tmp / W_out;

    const float* wc = w + c * 9;
    float acc = b[c];
    #pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
        int ih = oh * 2 + kh - 1;
        if (ih < 0 || ih >= H_in) continue;
        #pragma unroll
        for (int kw = 0; kw < 3; ++kw) {
            int iw = ow * 2 + kw - 1;
            if (iw >= 0 && iw < W_in) {
                acc += in[((size_t)ih * W_in + iw) * C + c] * wc[kh * 3 + kw];
            }
        }
    }
    out[idx] = acc;
}

// Add channel bias + ReLU in-place on [N, C]
__global__ void k_add_bias_relu(float* __restrict__ x, const float* __restrict__ b, int N, int C) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (size_t)N * C) {
        float v = x[idx] + b[idx % C];
        x[idx] = v > 0.0f ? v : 0.0f;
    }
}

// Reorder [H, W=16, C=256] (NHWC) -> [H, C*W=4096] BF16 (matching PyTorch [C, H, W].transpose(1,2).reshape(H, C*W))
__global__ void k_nhwc_to_tcf_bf16(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, int H, int W, int C) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)H * C * W;
    if (idx >= total) return;
    int w = (int)(idx % W);
    size_t tmp = idx / W;
    int c = (int)(tmp % C);
    int h = (int)(tmp / C);
    out[idx] = __float2bfloat16(in[((size_t)h * W + w) * C + c]);
}

// Add bias to FP32 [T, D]
__global__ void k_add_bias_f32(float* __restrict__ x, const float* __restrict__ b, int T, int D) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (size_t)T * D) x[idx] += b[idx % D];
}

// ---- 3. RelPositionalEncoding ----

// Builds [2*T-1, D] in BF16: row r corresponds to pos = (T - 1) - r
__global__ void k_build_pos_emb_bf16(__nv_bfloat16* __restrict__ pos, int T, int D) {
    int r = blockIdx.x; // 0 .. 2*T-2
    int d = threadIdx.x; // 0 .. D/2 - 1 (512 threads for D=1024)
    if (r >= 2 * T - 1 || d >= D / 2) return;
    float p = (float)((T - 1) - r);
    float div_term = expf((float)(2 * d) * (-logf(10000.0f) / (float)D));
    float ang = p * div_term;
    pos[(size_t)r * D + 2 * d]     = __float2bfloat16(sinf(ang));
    pos[(size_t)r * D + 2 * d + 1] = __float2bfloat16(cosf(ang));
}

// ---- 4. Conformer Primitives ----

// LayerNorm FP32 [T, D] -> BF16 [T, D] (D=1024, 256 threads/block)
__global__ void k_layernorm_to_bf16(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int T, int D
) {
    int t = blockIdx.x;
    if (t >= T) return;
    const float* row = x + (size_t)t * D;
    __nv_bfloat16* orow = out + (size_t)t * D;

    __shared__ float smem[256];
    int tid = threadIdx.x;

    float sum = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) sum += row[i];
    smem[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float mean = smem[0] / (float)D;
    __syncthreads();

    float var = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float d = row[i] - mean;
        var += d * d;
    }
    smem[tid] = var;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float inv_std = rsqrtf(smem[0] / (float)D + 1e-5f);
    __syncthreads();

    for (int i = tid; i < D; i += blockDim.x) {
        float y = (row[i] - mean) * inv_std * w[i] + b[i];
        orow[i] = __float2bfloat16(y);
    }
}

// LayerNorm FP32 [T, D] -> FP32 [T, D] in-place (for norm_out)
__global__ void k_layernorm_f32_inplace(
    float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    int T, int D
) {
    int t = blockIdx.x;
    if (t >= T) return;
    float* row = x + (size_t)t * D;

    __shared__ float smem[256];
    int tid = threadIdx.x;

    float sum = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) sum += row[i];
    smem[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float mean = smem[0] / (float)D;
    __syncthreads();

    float var = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float d = row[i] - mean;
        var += d * d;
    }
    smem[tid] = var;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float inv_std = rsqrtf(smem[0] / (float)D + 1e-5f);
    __syncthreads();

    for (int i = tid; i < D; i += blockDim.x) {
        row[i] = (row[i] - mean) * inv_std * w[i] + b[i];
    }
}

__device__ __forceinline__ float safe_sigmoid(float x) {
    if (x >= 0.0f) {
        float e = expf(-x);
        return 1.0f / (1.0f + e);
    } else {
        float e = expf(x);
        return e / (1.0f + e);
    }
}

// Swish (SiLU) in-place on BF16 (overflow-safe for |v| > 88)
__global__ void k_swish_bf16(__nv_bfloat16* __restrict__ x, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = __bfloat162float(x[i]);
        x[i] = __float2bfloat16(v * safe_sigmoid(v));
    }
}

// Residual add: dst[i] += scale * src[i] (FP32 += scale * BF16)
__global__ void k_res_add_bf16(float* __restrict__ dst, const __nv_bfloat16* __restrict__ src, float scale, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += scale * __bfloat162float(src[i]);
}

// Split Q/K/V [T, H*Dk] -> q_u, q_v, k_h, v_h [H, T, Dk] in BF16 (adding pos_bias_u/v to Q!)
__global__ void k_split_qkv_heads(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const float* __restrict__ bias_u,
    const float* __restrict__ bias_v,
    __nv_bfloat16* __restrict__ q_u,
    __nv_bfloat16* __restrict__ q_v,
    __nv_bfloat16* __restrict__ k_h,
    __nv_bfloat16* __restrict__ v_h,
    int T, int H, int Dk
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)T * H * Dk;
    if (idx >= total) return;
    int d = (int)(idx % Dk);
    size_t tmp = idx / Dk;
    int h = (int)(tmp % H);
    int t = (int)(tmp / H);

    size_t out_idx = ((size_t)h * T + t) * Dk + d;
    float qval = __bfloat162float(q_in[idx]);
    int bidx = h * Dk + d;
    q_u[out_idx] = __float2bfloat16(qval + bias_u[bidx]);
    q_v[out_idx] = __float2bfloat16(qval + bias_v[bidx]);
    k_h[out_idx] = k_in[idx];
    v_h[out_idx] = v_in[idx];
}

// Split P [L, H*Dk] -> [H, L, Dk] BF16
__global__ void k_split_p_heads(
    const __nv_bfloat16* __restrict__ p_in,
    __nv_bfloat16* __restrict__ p_h,
    int L, int H, int Dk
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)L * H * Dk;
    if (idx >= total) return;
    int d = (int)(idx % Dk);
    size_t tmp = idx / Dk;
    int h = (int)(tmp % H);
    int l = (int)(tmp / H);
    p_h[((size_t)h * L + l) * Dk + d] = p_in[idx];
}

// Fused zero-copy rel_shift + score sum + 1/sqrt(Dk) scale + softmax -> BF16 [H, T, T]
// Each block handles one (head h, query row q) across all keys k in [0..T-1].
// ac: [H, T, T] BF16; bd: [H, T, 2*T-1] BF16 (2x less DRAM bandwidth; FP32 softmax math!)
__global__ void k_relpos_softmax_bf16(
    const __nv_bfloat16* __restrict__ ac,
    const __nv_bfloat16* __restrict__ bd,
    __nv_bfloat16* __restrict__ probs,
    int H, int T, float inv_sqrt_dk
) {
    int row_id = blockIdx.x; // 0 .. H*T - 1
    int q = row_id % T;
    int L = 2 * T - 1;

    const __nv_bfloat16* ac_row = ac + (size_t)row_id * T;
    const __nv_bfloat16* bd_row = bd + (size_t)row_id * L;
    __nv_bfloat16* out_row = probs + (size_t)row_id * T;
    int bd_off = (T - 1) - q;

    __shared__ float smem[256];
    int tid = threadIdx.x;

    // 1. Row max
    float mx = -1e30f;
    for (int k = tid; k < T; k += blockDim.x) {
        float s = (__bfloat162float(ac_row[k]) + __bfloat162float(bd_row[bd_off + k])) * inv_sqrt_dk;
        if (s > mx) mx = s;
    }
    smem[tid] = mx;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s && smem[tid + s] > smem[tid]) smem[tid] = smem[tid + s];
        __syncthreads();
    }
    mx = smem[0];
    __syncthreads();

    // 2. Sum exp
    float sum = 0.0f;
    for (int k = tid; k < T; k += blockDim.x) {
        float s = (__bfloat162float(ac_row[k]) + __bfloat162float(bd_row[bd_off + k])) * inv_sqrt_dk;
        sum += expf(s - mx);
    }
    smem[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float inv_sum = 1.0f / smem[0];
    __syncthreads();

    // 3. Write BF16 probabilities
    for (int k = tid; k < T; k += blockDim.x) {
        float s = (__bfloat162float(ac_row[k]) + __bfloat162float(bd_row[bd_off + k])) * inv_sqrt_dk;
        out_row[k] = __float2bfloat16(expf(s - mx) * inv_sum);
    }
}

// Merge [H, T, Dk] BF16 -> [T, H*Dk] BF16
__global__ void k_merge_heads_bf16(
    const __nv_bfloat16* __restrict__ in,
    __nv_bfloat16* __restrict__ out,
    int T, int H, int Dk
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)T * H * Dk;
    if (idx >= total) return;
    int d = (int)(idx % Dk);
    size_t tmp = idx / Dk;
    int h = (int)(tmp % H);
    int t = (int)(tmp / H);
    out[idx] = in[((size_t)h * T + t) * Dk + d];
}

// Conformer Conv Module: GLU [T, 2*D] BF16 -> [T, D] FP32
// Note: PyTorch GLU along channel dim splits [0..D-1] and [D..2D-1]
__global__ void k_glu_to_f32(const __nv_bfloat16* __restrict__ in, float* __restrict__ out, int T, int D) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)T * D;
    if (idx >= total) return;
    int d = (int)(idx % D);
    int t = (int)(idx / D);
    const __nv_bfloat16* row = in + (size_t)t * (2 * D);
    float a = __bfloat162float(row[d]);
    float b = __bfloat162float(row[D + d]);
    out[idx] = a * safe_sigmoid(b);
}

// Fused Depthwise Conv1d (k=9, pad=4) + Folded BatchNorm + Swish -> BF16 [T, D]
// Input & output both [T, D] row-major (coalesced across D = 1024!)
__global__ void k_dwconv1d_k9_bn_swish_bf16(
    const float* __restrict__ in,
    const float* __restrict__ w_dw,   // [D, 9]
    const float* __restrict__ bn_s,   // [D]
    const float* __restrict__ bn_b,   // [D]
    __nv_bfloat16* __restrict__ out,
    int T, int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)T * D;
    if (idx >= total) return;
    int d = (int)(idx % D);
    int t = (int)(idx / D);
    const float* wd = w_dw + d * 9;
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        int ti = t + k - 4;
        if (ti >= 0 && ti < T) {
            acc += in[(size_t)ti * D + d] * wd[k];
        }
    }
    float y = acc * bn_s[d] + bn_b[d];
    y = y * safe_sigmoid(y); // Swish
    out[idx] = __float2bfloat16(y);
}

// ---- 5. TDT Decoder & Joint Network Kernels (GPU-resident, ultra-low-latency!) ----

// Single LSTM layer step (H=640):
// gates = W_ih @ x + W_hh @ h_prev + b  (computed via fast warp-parallel GEMV)
// PyTorch LSTM gate order: [i, f, g, o] (each size H)
__global__ void k_lstm_step(
    const float* __restrict__ x,      // [H]
    const float* __restrict__ h_in,   // [H]
    const float* __restrict__ c_in,   // [H]
    const float* __restrict__ w_ih,   // [4*H, H]
    const float* __restrict__ w_hh,   // [4*H, H]
    const float* __restrict__ bias,   // [4*H]
    float* __restrict__ h_out,        // [H]
    float* __restrict__ c_out,        // [H]
    int H
) {
    // 1 block of 128 threads handles 1 output hidden index j = blockIdx.x (H=640 blocks -> fills SM!)
    int j = blockIdx.x;
    if (j >= H) return;
    int tid = threadIdx.x;

    // Accumulate all 4 gates simultaneously in registers!
    float gi = 0.0f, gf = 0.0f, gg = 0.0f, go = 0.0f;
    const float* wih_i = w_ih + (size_t)(j) * H;
    const float* wih_f = w_ih + (size_t)(H + j) * H;
    const float* wih_g = w_ih + (size_t)(2 * H + j) * H;
    const float* wih_o = w_ih + (size_t)(3 * H + j) * H;

    const float* whh_i = w_hh + (size_t)(j) * H;
    const float* whh_f = w_hh + (size_t)(H + j) * H;
    const float* whh_g = w_hh + (size_t)(2 * H + j) * H;
    const float* whh_o = w_hh + (size_t)(3 * H + j) * H;

    for (int k = tid; k < H; k += blockDim.x) {
        float xv = x[k];
        float hv = h_in[k];
        gi += wih_i[k] * xv + whh_i[k] * hv;
        gf += wih_f[k] * xv + whh_f[k] * hv;
        gg += wih_g[k] * xv + whh_g[k] * hv;
        go += wih_o[k] * xv + whh_o[k] * hv;
    }

    __shared__ float s_i[128], s_f[128], s_g[128], s_o[128];
    s_i[tid] = gi; s_f[tid] = gf; s_g[tid] = gg; s_o[tid] = go;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s_i[tid] += s_i[tid + s];
            s_f[tid] += s_f[tid + s];
            s_g[tid] += s_g[tid + s];
            s_o[tid] += s_o[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        float i_gate = safe_sigmoid(s_i[0] + bias[j]);
        float f_gate = safe_sigmoid(s_f[0] + bias[H + j]);
        float g_gate = tanhf(s_g[0] + bias[2 * H + j]);
        float o_gate = safe_sigmoid(s_o[0] + bias[3 * H + j]);
        float c_new = f_gate * c_in[j] + i_gate * g_gate;
        c_out[j] = c_new;
        h_out[j] = o_gate * tanhf(c_new);
    }
}

// Joint pred projection: pred_proj[j] = dot(joint.pred.w[j], h1) + joint.pred.b[j]
__global__ void k_gemv_bias(
    const float* __restrict__ w,    // [M, K]
    const float* __restrict__ x,    // [K]
    const float* __restrict__ bias, // [M]
    float* __restrict__ y,          // [M]
    int M, int K
) {
    // 1 warp (32 threads) per output row
    int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    int lane = threadIdx.x & 31;
    if (row >= M) return;
    const float* wr = w + (size_t)row * K;
    float sum = 0.0f;
    for (int k = lane; k < K; k += 32) sum += wr[k] * x[k];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFF, sum, off);
    if (lane == 0) y[row] = sum + bias[row];
}

// ReLU(enc_proj[t] + pred_proj) -> joint_h [640]
__global__ void k_joint_add_relu(
    const float* __restrict__ enc_t,
    const float* __restrict__ pred_p,
    float* __restrict__ out,
    int H
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < H) {
        float v = enc_t[i] + pred_p[i];
        out[i] = v > 0.0f ? v : 0.0f;
    }
}

// Quantize FP32 matrix [M, K] -> INT8 per-row + FP32 row scale (runs once at load in <1ms)
__global__ void k_quantize_rows_i8(
    const float* __restrict__ src,
    int8_t* __restrict__ dst,
    float* __restrict__ scales,
    int M, int K
) {
    int row = blockIdx.x;
    if (row >= M) return;
    const float* s = src + (size_t)row * K;
    int8_t* d = dst + (size_t)row * K;
    __shared__ float smem[256];
    int tid = threadIdx.x;
    float amax = 0.0f;
    for (int k = tid; k < K; k += blockDim.x) {
        float v = fabsf(s[k]);
        if (v > amax) amax = v;
    }
    smem[tid] = amax;
    __syncthreads();
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (tid < st && smem[tid + st] > smem[tid]) smem[tid] = smem[tid + st];
        __syncthreads();
    }
    float sc = smem[0] > 1e-8f ? (smem[0] / 127.0f) : 1.0f;
    float inv_sc = 1.0f / sc;
    if (tid == 0) scales[row] = sc;
    for (int k = tid; k < K; k += blockDim.x) {
        int q = __float2int_rn(s[k] * inv_sc);
        d[k] = (int8_t)(q > 127 ? 127 : (q < -127 ? -127 : q));
    }
}

// Ultra-fast INT8 Joint Out GEMV (8198 x 640): 128-bit int4 loads (16 weights per lane!)
// Uses only 5.25 MB per TDT decode step (4x less DRAM bandwidth than FP32!)
__global__ void k_joint_out_i8(
    const int8_t* __restrict__ w_q,     // [8198, 640] INT8
    const float* __restrict__ w_sc,     // [8198] FP32
    const float* __restrict__ b_out,    // [8198] FP32
    const float* __restrict__ g,        // [640] FP32
    float* __restrict__ logits,         // [8198] FP32
    int V_total, int H
) {
    // 1 warp per output row, H=640 = 40 int4 chunks (16 int8 each) -> ~1.25 iterations per lane!
    int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    int lane = threadIdx.x & 31;
    if (row >= V_total) return;

    const int4* w4 = reinterpret_cast<const int4*>(w_q + (size_t)row * H);
    const float4* g4 = reinterpret_cast<const float4*>(g);
    int n_chunks = H >> 4; // 40 for H=640
    float sum = 0.0f;
    for (int c = lane; c < n_chunks; c += 32) {
        int4 q = w4[c];
        int base = c << 2;
        const int words[4] = {q.x, q.y, q.z, q.w};
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            int pack = words[wi];
            float4 gv = g4[base + wi];
            sum += (float)(int8_t)(pack & 0xFF) * gv.x
                 + (float)(int8_t)((pack >> 8) & 0xFF) * gv.y
                 + (float)(int8_t)((pack >> 16) & 0xFF) * gv.z
                 + (float)(int8_t)((pack >> 24) & 0xFF) * gv.w;
        }
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFF, sum, off);
    if (lane == 0) logits[row] = sum * w_sc[row] + b_out[row];
}

// Single-block argmax over logits[0..8192] (token) and logits[8193..8197] (duration) -> out_pair[2]
__global__ void k_tdt_argmax(const float* __restrict__ logits, int* __restrict__ out_pair, int V_tok, int n_dur) {
    __shared__ float s_val[256];
    __shared__ int   s_idx[256];
    int tid = threadIdx.x;
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = tid; i < V_tok; i += blockDim.x) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s && s_val[tid + s] > s_val[tid]) {
            s_val[tid] = s_val[tid + s];
            s_idx[tid] = s_idx[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_pair[0] = s_idx[0];
        float bd = -1e30f;
        int bi = 0;
        for (int d = 0; d < n_dur; ++d) {
            float v = logits[V_tok + d];
            if (v > bd) { bd = v; bi = d; }
        }
        out_pair[1] = bi;
    }
}

} // namespace pk
