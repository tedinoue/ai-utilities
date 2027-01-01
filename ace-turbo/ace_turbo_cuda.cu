// ace_turbo_cuda.cu — Portable NVIDIA CUDA (sm_89+ Ada/Hopper/Blackwell) kernels for ACE Music v1 Flash:
//   1. ace_gemv_w4a16_g32_bf16   : High-occupancy 128-bit coalesced W4A16 group=32 GEMV for nanovllm LM
//   2. ace_causal_conv1d_k4_bf16 : Native depthwise causal conv1d (k=4, optional SiLU) for DiT GDN layers
//   3. ace_quant_rowwise_fp8     : Single-pass register-resident row-wise BF16->FP8 E4M3 quantizer
//   4. ace_silu_mul_rowwise_fp8  : Fused SwiGLU + row-wise FP8 E4M3 quantize in one kernel for DiT MLPs

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>

static constexpr float FP8_MAX = 448.0f;

// ============================================================================
// 1. High-Occupancy W4A16 (group_size=32) GEMV for nanovllm Int4Linear
//    - Half-size bf16 shared memory (4 KB for K=2048, 12 KB for K=6144)
//    - 4 warps/block (128 threads) = high SM occupancy across Ada/Hopper/Blackwell
//    - 128-bit uint4 coalesced loads of qweight + bf162 loads of s_x
// ============================================================================

template <bool HAS_ZP>
__global__ void k_gemv_w4a16_g32(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ qweight,
    const __nv_bfloat16* __restrict__ scale,
    const int8_t* __restrict__ zero,
    __nv_bfloat16* __restrict__ out,
    int N, int K)
{
    extern __shared__ __nv_bfloat16 sx_bf16[];
    int tid = threadIdx.x;
    // Vectorized uint4 copy of x into shared memory (8 bf16 per uint4)
    int k8 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    uint4* sx4 = reinterpret_cast<uint4*>(sx_bf16);
    for (int i = tid; i < k8; i += blockDim.x) {
        sx4[i] = __ldg(x4 + i);
    }
    __syncthreads();

    int warp_id = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (row >= N) return;

    int groups = K >> 5;
    const uint4* w_row = reinterpret_cast<const uint4*>(qweight + (size_t)row * (K >> 1));
    const __nv_bfloat16* s_row = scale + (size_t)row * groups;
    const int8_t* z_row = HAS_ZP ? (zero + (size_t)row * groups) : nullptr;

    float acc = 0.0f;
    for (int g = lane; g < groups; g += 32) {
        uint4 pack = __ldg(w_row + g);
        float sc = __bfloat162float(__ldg(s_row + g));
        float zp = HAS_ZP ? (8.0f + (float)__ldg(z_row + g)) : 8.0f;

        const __nv_bfloat162* xlo2 = reinterpret_cast<const __nv_bfloat162*>(sx_bf16 + (g << 5));
        const __nv_bfloat162* xhi2 = xlo2 + 8;

        uint32_t words[4] = {pack.x, pack.y, pack.z, pack.w};
        float gsum = 0.0f;
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            uint32_t w32 = words[wi];
            // Pair 0 (bytes 0, 1)
            float2 xl0 = __bfloat1622float2(xlo2[wi * 2]);
            float2 xh0 = __bfloat1622float2(xhi2[wi * 2]);
            float lo0 = (float)(w32 & 0x0Fu) - zp;
            float hi0 = (float)((w32 >> 4) & 0x0Fu) - zp;
            float lo1 = (float)((w32 >> 8) & 0x0Fu) - zp;
            float hi1 = (float)((w32 >> 12) & 0x0Fu) - zp;
            gsum = fmaf(lo0, xl0.x, gsum);
            gsum = fmaf(hi0, xh0.x, gsum);
            gsum = fmaf(lo1, xl0.y, gsum);
            gsum = fmaf(hi1, xh0.y, gsum);
            // Pair 1 (bytes 2, 3)
            float2 xl1 = __bfloat1622float2(xlo2[wi * 2 + 1]);
            float2 xh1 = __bfloat1622float2(xhi2[wi * 2 + 1]);
            float lo2 = (float)((w32 >> 16) & 0x0Fu) - zp;
            float hi2 = (float)((w32 >> 20) & 0x0Fu) - zp;
            float lo3 = (float)((w32 >> 24) & 0x0Fu) - zp;
            float hi3 = (float)((w32 >> 28) & 0x0Fu) - zp;
            gsum = fmaf(lo2, xl1.x, gsum);
            gsum = fmaf(hi2, xh1.x, gsum);
            gsum = fmaf(lo3, xl1.y, gsum);
            gsum = fmaf(hi3, xh1.y, gsum);
        }
        acc = fmaf(gsum, sc, acc);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }
    if (lane == 0) {
        out[row] = __float2bfloat16(acc);
    }
}

// ============================================================================
// 2. Native Depthwise Causal Conv1d (kernel_size=4, optional SiLU) for DiT
// ============================================================================

template <bool APPLY_SILU, bool HAS_BIAS>
__global__ void k_causal_conv1d_k4(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int B, int C, int L)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int bc = blockIdx.y;
    if (t >= L || bc >= B * C) return;

    int c = bc % C;
    const __nv_bfloat16* x_row = x + (size_t)bc * L;
    const __nv_bfloat16* w_row = w + (size_t)c * 4;

    float w0 = __bfloat162float(w_row[0]);
    float w1 = __bfloat162float(w_row[1]);
    float w2 = __bfloat162float(w_row[2]);
    float w3 = __bfloat162float(w_row[3]);

    float v0 = (t >= 3) ? __bfloat162float(x_row[t - 3]) : 0.0f;
    float v1 = (t >= 2) ? __bfloat162float(x_row[t - 2]) : 0.0f;
    float v2 = (t >= 1) ? __bfloat162float(x_row[t - 1]) : 0.0f;
    float v3 = __bfloat162float(x_row[t]);

    float acc = v0 * w0 + v1 * w1 + v2 * w2 + v3 * w3;
    if (HAS_BIAS) {
        acc += __bfloat162float(bias[c]);
    }
    if (APPLY_SILU) {
        acc = acc / (1.0f + __expf(-acc));
    }
    out[(size_t)bc * L + t] = __float2bfloat16(acc);
}

// ============================================================================
// 3. Single-Pass Row-Wise BF16 -> FP8 E4M3 Quantizer (1 block per row)
//    Zero atomics, zero memset, high precision (eliminates cross-row outliers).
//    in       : [M, K] bfloat16 (K multiple of 8)
//    out_fp8  : [M, K] float8_e4m3fn
//    scales   : [M]    float32
// ============================================================================

__global__ void k_quant_rowwise_bf16_to_fp8(
    const __nv_bfloat16* __restrict__ in,
    __nv_fp8_e4m3* __restrict__ out_fp8,
    float* __restrict__ scales,
    int M, int K)
{
    int row = blockIdx.x;
    if (row >= M) return;
    __shared__ float smem[256];
    int tid = threadIdx.x;

    const __nv_bfloat16* r_in = in + (size_t)row * K;
    __nv_fp8_e4m3* r_out = out_fp8 + (size_t)row * K;

    // Fast path for K == 2048: 256 threads x 8 elements = single pass in registers
    if (K == 2048) {
        uint4 v = reinterpret_cast<const uint4*>(r_in)[tid];
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&v);
        float vals[8];
        float mx = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            vals[j] = __bfloat162float(p[j]);
            float a = fabsf(vals[j]);
            if (a > mx) mx = a;
        }
        smem[tid] = mx;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s && smem[tid + s] > smem[tid]) smem[tid] = smem[tid + s];
            __syncthreads();
        }
        float amax = smem[0];
        if (amax < 1e-8f) amax = 1e-8f;
        float inv = FP8_MAX / amax;
        if (tid == 0) scales[row] = amax / FP8_MAX;

        __nv_fp8_e4m3 q[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float xq = vals[j] * inv;
            if (xq > FP8_MAX) xq = FP8_MAX;
            if (xq < -FP8_MAX) xq = -FP8_MAX;
            q[j] = __nv_fp8_e4m3(xq);
        }
        reinterpret_cast<uint2*>(r_out)[tid] = *reinterpret_cast<const uint2*>(q);
        return;
    }

    // General K (multiple of 8)
    int k8 = K >> 3;
    float mx = 0.0f;
    for (int i = tid; i < k8; i += blockDim.x) {
        uint4 v = reinterpret_cast<const uint4*>(r_in)[i];
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&v);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float a = fabsf(__bfloat162float(p[j]));
            if (a > mx) mx = a;
        }
    }
    smem[tid] = mx;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && smem[tid + s] > smem[tid]) smem[tid] = smem[tid + s];
        __syncthreads();
    }
    float amax = smem[0];
    if (amax < 1e-8f) amax = 1e-8f;
    float inv = FP8_MAX / amax;
    if (tid == 0) scales[row] = amax / FP8_MAX;

    for (int i = tid; i < k8; i += blockDim.x) {
        uint4 v = reinterpret_cast<const uint4*>(r_in)[i];
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&v);
        __nv_fp8_e4m3 q[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float xq = __bfloat162float(p[j]) * inv;
            if (xq > FP8_MAX) xq = FP8_MAX;
            if (xq < -FP8_MAX) xq = -FP8_MAX;
            q[j] = __nv_fp8_e4m3(xq);
        }
        reinterpret_cast<uint2*>(r_out)[i] = *reinterpret_cast<const uint2*>(q);
    }
}

// ============================================================================
// 4. Fused SwiGLU + Row-Wise FP8 E4M3 Quantize for DiT MLP
//    Reads gu[M, 2*I] BF16 -> directly writes act_fp8[M, I] + scales[M].
//    Eliminates the intermediate BF16 [M, 6144] memory round-trip completely.
// ============================================================================

__global__ void k_silu_mul_rowwise_fp8(
    const __nv_bfloat16* __restrict__ gu,
    __nv_fp8_e4m3* __restrict__ out_fp8,
    float* __restrict__ scales,
    int M, int I)
{
    int row = blockIdx.x;
    if (row >= M) return;
    __shared__ float smem[256];
    int tid = threadIdx.x;

    const __nv_bfloat16* g_row = gu + (size_t)row * (2 * I);
    const __nv_bfloat16* u_row = g_row + I;
    __nv_fp8_e4m3* r_out = out_fp8 + (size_t)row * I;

    // Pass 1: find row amax of silu(g)*u
    float mx = 0.0f;
    for (int i = tid; i < I; i += blockDim.x) {
        float g = __bfloat162float(g_row[i]);
        float u = __bfloat162float(u_row[i]);
        float v = (g / (1.0f + __expf(-g))) * u;
        float a = fabsf(v);
        if (a > mx) mx = a;
    }
    smem[tid] = mx;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && smem[tid + s] > smem[tid]) smem[tid] = smem[tid + s];
        __syncthreads();
    }
    float amax = smem[0];
    if (amax < 1e-8f) amax = 1e-8f;
    float inv = FP8_MAX / amax;
    if (tid == 0) scales[row] = amax / FP8_MAX;

    // Pass 2: compute silu(g)*u and write FP8 directly
    for (int i = tid; i < I; i += blockDim.x) {
        float g = __bfloat162float(g_row[i]);
        float u = __bfloat162float(u_row[i]);
        float xq = (g / (1.0f + __expf(-g))) * u * inv;
        if (xq > FP8_MAX) xq = FP8_MAX;
        if (xq < -FP8_MAX) xq = -FP8_MAX;
        r_out[i] = __nv_fp8_e4m3(xq);
    }
}

extern "C" {

int ace_gemv_w4a16_g32_bf16(
    const void* x, const void* qweight, const void* scale, const void* zero,
    void* out, int N, int K, void* stream_ptr)
{
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    constexpr int WARPS_PER_BLK = 4;
    constexpr int THREADS = WARPS_PER_BLK * 32;
    int grid = (N + WARPS_PER_BLK - 1) / WARPS_PER_BLK;
    size_t smem = (size_t)K * sizeof(__nv_bfloat16);
    if (zero != nullptr) {
        k_gemv_w4a16_g32<true><<<grid, THREADS, smem, stream>>>(
            (const __nv_bfloat16*)x, (const uint8_t*)qweight,
            (const __nv_bfloat16*)scale, (const int8_t*)zero,
            (__nv_bfloat16*)out, N, K);
    } else {
        k_gemv_w4a16_g32<false><<<grid, THREADS, smem, stream>>>(
            (const __nv_bfloat16*)x, (const uint8_t*)qweight,
            (const __nv_bfloat16*)scale, nullptr,
            (__nv_bfloat16*)out, N, K);
    }
    return 0;
}

int ace_causal_conv1d_k4_bf16(
    const void* x, const void* w, const void* bias, void* out,
    int B, int C, int L, int apply_silu, void* stream_ptr)
{
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 block(64);
    dim3 grid((L + 63) / 64, B * C);
    if (apply_silu) {
        if (bias != nullptr) {
            k_causal_conv1d_k4<true, true><<<grid, block, 0, stream>>>(
                (const __nv_bfloat16*)x, (const __nv_bfloat16*)w,
                (const __nv_bfloat16*)bias, (__nv_bfloat16*)out, B, C, L);
        } else {
            k_causal_conv1d_k4<true, false><<<grid, block, 0, stream>>>(
                (const __nv_bfloat16*)x, (const __nv_bfloat16*)w,
                nullptr, (__nv_bfloat16*)out, B, C, L);
        }
    } else {
        if (bias != nullptr) {
            k_causal_conv1d_k4<false, true><<<grid, block, 0, stream>>>(
                (const __nv_bfloat16*)x, (const __nv_bfloat16*)w,
                (const __nv_bfloat16*)bias, (__nv_bfloat16*)out, B, C, L);
        } else {
            k_causal_conv1d_k4<false, false><<<grid, block, 0, stream>>>(
                (const __nv_bfloat16*)x, (const __nv_bfloat16*)w,
                nullptr, (__nv_bfloat16*)out, B, C, L);
        }
    }
    return 0;
}

int ace_quant_rowwise_fp8(const void* in, void* out_fp8, void* scales, int M, int K, void* stream_ptr) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    k_quant_rowwise_bf16_to_fp8<<<M, 256, 0, stream>>>(
        (const __nv_bfloat16*)in, (__nv_fp8_e4m3*)out_fp8, (float*)scales, M, K);
    return 0;
}

int ace_silu_mul_rowwise_fp8(const void* gu, void* out_fp8, void* scales, int M, int I, void* stream_ptr) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    k_silu_mul_rowwise_fp8<<<M, 256, 0, stream>>>(
        (const __nv_bfloat16*)gu, (__nv_fp8_e4m3*)out_fp8, (float*)scales, M, I);
    return 0;
}

} // extern "C"
