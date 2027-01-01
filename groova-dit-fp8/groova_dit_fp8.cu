// groova_dit_fp8.cu — Optimized Blackwell sm_121 FP8 E4M3 + CUDA Graph engine for GroovaMusic FlowHead.
// Optimizations:
//   - Fused QKV FP8 GEMM [M_PAD, 1536] x [4608, 1536]^T (1 call instead of 3)
//   - Fused Gate+Up FP8 GEMM [M_PAD, 1536] x [12288, 1536]^T (1 call instead of 2)
//   - cuBLAS BF16 Tensor Core GEMMs for time_mlp / delta_time_mlp / in_proj / cond_proj / out_proj
//   - Multi-block atomic absmax + FP8 quantize (no 1-SM bottleneck)
//   - Full 16-layer CUDA Graph capture

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK_CUDA(x) do { \
    cudaError_t _ce = (x); \
    if (_ce != cudaSuccess) { \
        fprintf(stderr, "[groova_dit_fp8] CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_ce)); \
        return -1; \
    } \
} while (0)

#define CHECK_CUBLAS(x) do { \
    cublasStatus_t _cs = (x); \
    if (_cs != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "[groova_dit_fp8] cuBLAS error %s:%d: status=%d\n", __FILE__, __LINE__, (int)_cs); \
        return -1; \
    } \
} while (0)

static constexpr int B_SZ       = 2;
static constexpr int L_SEQ      = 23;
static constexpr int M_REAL     = B_SZ * L_SEQ; // 46
static constexpr int M_PAD      = 48;           // 16-aligned for FP8 Tensor Cores
static constexpr int H_DIM      = 1536;
static constexpr int I_DIM      = 6144;
static constexpr int N_HEADS    = 16;
static constexpr int HEAD_DIM   = 96;
static constexpr int N_LAYERS   = 16;
static constexpr int COND_FREE  = 5;
static constexpr int COND_START = 3;
static constexpr int COND_END   = 19;
static constexpr int C_IN       = 64;
static constexpr int T_COND     = 16;
static constexpr int T_TARGET   = 4;
static constexpr float RMS_EPS  = 1e-6f;
static constexpr float FP8_MAX  = 448.0f;

// ---------------------------------------------------------------------------
// Fast CUDA Kernels
// ---------------------------------------------------------------------------

__global__ void k_zero_u32(uint32_t* p) { *p = 0; }

// Multi-block absmax reduction using atomicMax on positive IEEE754 float bits.
__global__ void k_absmax_multiblock(const __nv_bfloat16* __restrict__ in, int n, uint32_t* __restrict__ d_amax_bits) {
    __shared__ float smem[256];
    int tid = threadIdx.x;
    float mx = 0.0f;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x) {
        float v = fabsf(__bfloat162float(in[i]));
        if (v > mx) mx = v;
    }
    smem[tid] = mx;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && smem[tid + s] > smem[tid]) smem[tid] = smem[tid + s];
        __syncthreads();
    }
    if (tid == 0 && smem[0] > 0.0f) {
        atomicMax(d_amax_bits, __float_as_uint(smem[0]));
    }
}

__global__ void k_finalize_scale(const uint32_t* __restrict__ d_amax_bits, float* __restrict__ d_scale, float* __restrict__ d_inv_scale) {
    float amax = __uint_as_float(*d_amax_bits);
    if (amax < 1e-8f) amax = 1e-8f;
    float sc = amax / FP8_MAX;
    *d_scale = sc;
    *d_inv_scale = 1.0f / sc;
}

__global__ void k_quant_bf16_to_fp8(
    const __nv_bfloat16* __restrict__ in,
    __nv_fp8_e4m3* __restrict__ out,
    const float* __restrict__ d_inv_scale,
    int m_real, int m_pad, int k)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m_pad * k;
    if (idx >= total) return;
    int row = idx / k;
    if (row >= m_real) {
        out[idx] = __nv_fp8_e4m3(0.0f);
        return;
    }
    float v = __bfloat162float(in[idx]) * d_inv_scale[0];
    if (v > FP8_MAX) v = FP8_MAX;
    if (v < -FP8_MAX) v = -FP8_MAX;
    out[idx] = __nv_fp8_e4m3(v);
}

// Fused RMSNorm + atomic absmax! (One pass over hidden, computes norm AND its amax in parallel!)
__global__ void k_rmsnorm_and_amax(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    uint32_t* __restrict__ d_amax_bits,
    int m_real, int h)
{
    int row = blockIdx.x;
    if (row >= m_real) return;
    __shared__ float smem[256];
    int tid = threadIdx.x;
    const __nv_bfloat16* xr = x + row * h;
    __nv_bfloat16* orow = out + row * h;
    float sum = 0.0f;
    for (int i = tid; i < h; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        sum += v * v;
    }
    smem[tid] = sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float inv_rms = rsqrtf(smem[0] / (float)h + RMS_EPS);
    float mx = 0.0f;
    for (int i = tid; i < h; i += blockDim.x) {
        __nv_bfloat16 vb = __float2bfloat16(__bfloat162float(xr[i]) * inv_rms);
        float y = __bfloat162float(vb) * __bfloat162float(w[i]);
        orow[i] = __float2bfloat16(y);
        float ay = fabsf(y);
        if (ay > mx) mx = ay;
    }
    if (d_amax_bits) {
        smem[tid] = mx;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s && smem[tid + s] > smem[tid]) smem[tid] = smem[tid + s];
            __syncthreads();
        }
        if (tid == 0 && smem[0] > 0.0f) {
            atomicMax(d_amax_bits, __float_as_uint(smem[0]));
        }
    }
}

// Fused RoPE + Attention reading from fused QKV buffer [M_PAD, 3*H]
__global__ void k_rope_and_attn_qkv(
    const __nv_bfloat16* __restrict__ qkv, // [M_PAD, 3*H_DIM]
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    __nv_bfloat16* __restrict__ out,       // [M_PAD, H_DIM]
    uint32_t* __restrict__ d_amax_bits,
    int use_history_mask)
{
    int bh = blockIdx.x;
    int b  = bh / N_HEADS;
    int hd = bh % N_HEADS;
    int tid = threadIdx.x;

    __shared__ float sQ[L_SEQ][HEAD_DIM];
    __shared__ float sK[L_SEQ][HEAD_DIM];
    __shared__ float sV[L_SEQ][HEAD_DIM];
    __shared__ float sScores[L_SEQ][L_SEQ];
    __shared__ float sMax[128];

    int base_off = hd * HEAD_DIM;
    const int stride = 3 * H_DIM;
    for (int idx = tid; idx < L_SEQ * HEAD_DIM; idx += blockDim.x) {
        int t = idx / HEAD_DIM;
        int d = idx % HEAD_DIM;
        int row = b * L_SEQ + t;
        const __nv_bfloat16* r = qkv + row * stride;
        float qv = __bfloat162float(r[base_off + d]);
        float kv = __bfloat162float(r[H_DIM + base_off + d]);
        float vv = __bfloat162float(r[2 * H_DIM + base_off + d]);
        sV[t][d] = vv;
        int partner = (d < HEAD_DIM / 2) ? (d + HEAD_DIM / 2) : (d - HEAD_DIM / 2);
        float sign = (d < HEAD_DIM / 2) ? -1.0f : 1.0f;
        float qp = __bfloat162float(r[base_off + partner]);
        float kp = __bfloat162float(r[H_DIM + base_off + partner]);
        float c = rope_cos[t * HEAD_DIM + d];
        float s = rope_sin[t * HEAD_DIM + d];
        sQ[t][d] = qv * c + (sign * qp) * s;
        sK[t][d] = kv * c + (sign * kp) * s;
    }
    __syncthreads();

    const float inv_sqrt_d = rsqrtf((float)HEAD_DIM);
    for (int pair = tid; pair < L_SEQ * L_SEQ; pair += blockDim.x) {
        int tq = pair / L_SEQ;
        int tk = pair % L_SEQ;
        bool masked = false;
        if (use_history_mask) {
            bool q_is_hist = (tq >= COND_START && tq < COND_END);
            bool k_is_hist = (tk >= COND_START && tk < COND_END);
            if (!q_is_hist && k_is_hist) masked = true;
        }
        if (masked) {
            sScores[tq][tk] = -1e30f;
        } else {
            float dot = 0.0f;
            #pragma unroll 4
            for (int d = 0; d < HEAD_DIM; ++d) dot += sQ[tq][d] * sK[tk][d];
            sScores[tq][tk] = dot * inv_sqrt_d;
        }
    }
    __syncthreads();

    if (tid < L_SEQ) {
        int tq = tid;
        float mx = -1e30f;
        for (int tk = 0; tk < L_SEQ; ++tk) if (sScores[tq][tk] > mx) mx = sScores[tq][tk];
        float sum = 0.0f;
        for (int tk = 0; tk < L_SEQ; ++tk) {
            float e = expf(sScores[tq][tk] - mx);
            sScores[tq][tk] = e;
            sum += e;
        }
        float inv_s = 1.0f / sum;
        for (int tk = 0; tk < L_SEQ; ++tk) sScores[tq][tk] *= inv_s;
    }
    __syncthreads();

    float local_mx = 0.0f;
    for (int idx = tid; idx < L_SEQ * HEAD_DIM; idx += blockDim.x) {
        int tq = idx / HEAD_DIM;
        int d  = idx % HEAD_DIM;
        float acc = 0.0f;
        for (int tk = 0; tk < L_SEQ; ++tk) acc += sScores[tq][tk] * sV[tk][d];
        int row = b * L_SEQ + tq;
        out[row * H_DIM + base_off + d] = __float2bfloat16(acc);
        float aa = fabsf(acc);
        if (aa > local_mx) local_mx = aa;
    }
    sMax[tid] = local_mx;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s && sMax[tid + s] > sMax[tid]) sMax[tid] = sMax[tid + s];
        __syncthreads();
    }
    if (tid == 0 && sMax[0] > 0.0f) atomicMax(d_amax_bits, __float_as_uint(sMax[0]));
}

// Fused SwiGLU from fused Gate+Up [M_PAD, 2*I_DIM] -> [M_PAD, I_DIM] + atomic absmax
__global__ void k_swiglu_and_amax(
    const __nv_bfloat16* __restrict__ gate_up, // [M_PAD, 2*I_DIM]
    __nv_bfloat16* __restrict__ out,           // [M_PAD, I_DIM]
    uint32_t* __restrict__ d_amax_bits)
{
    __shared__ float smem[256];
    int tid = threadIdx.x;
    float mx = 0.0f;
    int total = M_REAL * I_DIM;
    for (int idx = blockIdx.x * blockDim.x + tid; idx < total; idx += gridDim.x * blockDim.x) {
        int row = idx / I_DIM;
        int col = idx % I_DIM;
        const __nv_bfloat16* r = gate_up + row * (2 * I_DIM);
        float g = __bfloat162float(r[col]);
        float u = __bfloat162float(r[I_DIM + col]);
        float y = (g / (1.0f + expf(-g))) * u;
        out[idx] = __float2bfloat16(y);
        float ay = fabsf(y);
        if (ay > mx) mx = ay;
    }
    smem[tid] = mx;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && smem[tid + s] > smem[tid]) smem[tid] = smem[tid + s];
        __syncthreads();
    }
    if (tid == 0 && smem[0] > 0.0f) atomicMax(d_amax_bits, __float_as_uint(smem[0]));
}

__global__ void k_residual_add(__nv_bfloat16* __restrict__ hidden, const __nv_bfloat16* __restrict__ delta, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) hidden[i] = __float2bfloat16(__bfloat162float(hidden[i]) + __bfloat162float(delta[i]));
}

__global__ void k_add_bias_silu(__nv_bfloat16* __restrict__ y, const __nv_bfloat16* __restrict__ b, int M, int N, int apply_silu) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;
    int col = idx % N;
    float v = __bfloat162float(y[idx]) + __bfloat162float(b[col]);
    if (apply_silu) v = v / (1.0f + expf(-v));
    y[idx] = __float2bfloat16(v);
}

__global__ void k_assemble_seq(
    const __nv_bfloat16* __restrict__ mu_in,
    const __nv_bfloat16* __restrict__ t_emb,
    const __nv_bfloat16* __restrict__ cond_proj,
    const __nv_bfloat16* __restrict__ x_proj,
    __nv_bfloat16* __restrict__ seq_out)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M_REAL * H_DIM) return;
    int row = idx / H_DIM;
    int d   = idx % H_DIM;
    int b   = row / L_SEQ;
    int pos = row % L_SEQ;
    __nv_bfloat16 v;
    if (pos < 2) v = mu_in[(b * 2 + pos) * H_DIM + d];
    else if (pos == 2) v = t_emb[b * H_DIM + d];
    else if (pos < 19) v = cond_proj[(b * T_COND + (pos - 3)) * H_DIM + d];
    else v = x_proj[(b * T_TARGET + (pos - 19)) * H_DIM + d];
    seq_out[idx] = v;
}

__global__ void k_transpose_bct_to_btc(const __nv_bfloat16* __restrict__ in, __nv_bfloat16* __restrict__ out, int B, int C, int T) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C * T) return;
    int t = idx % T;
    int c = (idx / T) % C;
    int b = idx / (C * T);
    out[(b * T + t) * C + c] = in[idx];
}

__global__ void k_slice_target(const __nv_bfloat16* __restrict__ seq, __nv_bfloat16* __restrict__ out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B_SZ * T_TARGET * H_DIM) return;
    int d = idx % H_DIM;
    int t = (idx / H_DIM) % T_TARGET;
    int b = idx / (T_TARGET * H_DIM);
    out[idx] = seq[(b * L_SEQ + (19 + t)) * H_DIM + d];
}

__global__ void k_transpose_btc_to_bct(const __nv_bfloat16* __restrict__ in, __nv_bfloat16* __restrict__ out, int B, int C, int T) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C * T) return;
    int c = idx % C;
    int t = (idx / C) % T;
    int b = idx / (T * C);
    out[(b * C + c) * T + t] = in[idx];
}

__global__ void k_sinusoidal_emb(const __nv_bfloat16* __restrict__ t_in, __nv_bfloat16* __restrict__ out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half = H_DIM / 2;
    if (idx >= B_SZ * half) return;
    int b = idx / half;
    int d = idx % half;
    float tv = __bfloat162float(t_in[b]);
    float freq = expf(-(logf(10000.0f) / (float)(half - 1)) * (float)d);
    float ang = 1000.0f * tv * freq;
    out[b * H_DIM + d]        = __float2bfloat16(sinf(ang));
    out[b * H_DIM + half + d] = __float2bfloat16(cosf(ang));
}

__global__ void k_add_bf16(const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b, __nv_bfloat16* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
}

// ---------------------------------------------------------------------------
// Engine State
// ---------------------------------------------------------------------------

struct FP8Weight {
    __nv_fp8_e4m3* data = nullptr;
    float* scale = nullptr;
    int N = 0;
    int K = 0;
};

struct LayerWeights {
    __nv_bfloat16* input_ln = nullptr;
    __nv_bfloat16* post_ln  = nullptr;
    FP8Weight qkv_proj;     // [3*H, H] fused!
    FP8Weight o_proj;       // [H, H]
    FP8Weight gate_up_proj; // [2*I, H] fused!
    FP8Weight down_proj;    // [H, I]
};

struct MatmulPlan {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layoutA = nullptr;
    cublasLtMatrixLayout_t layoutB = nullptr;
    cublasLtMatrixLayout_t layoutC = nullptr;
    cublasLtMatmulAlgo_t algo{};
};

struct GroovaDitEngine {
    cublasHandle_t blas = nullptr;
    cublasLtHandle_t lt = nullptr;
    cudaStream_t stream = nullptr;
    void* workspace = nullptr;
    size_t workspace_size = 32 * 1024 * 1024;

    __nv_bfloat16 *in_proj_w = nullptr, *in_proj_b = nullptr;
    __nv_bfloat16 *cond_proj_w = nullptr, *cond_proj_b = nullptr;
    __nv_bfloat16 *out_proj_w = nullptr, *out_proj_b = nullptr;
    __nv_bfloat16 *t_l1_w = nullptr, *t_l1_b = nullptr, *t_l2_w = nullptr, *t_l2_b = nullptr;
    __nv_bfloat16 *dt_l1_w = nullptr, *dt_l1_b = nullptr, *dt_l2_w = nullptr, *dt_l2_b = nullptr;
    __nv_bfloat16 *final_ln = nullptr;

    float *rope_cos = nullptr, *rope_sin = nullptr;
    LayerWeights layers[N_LAYERS];

    __nv_bfloat16 *d_x_in = nullptr, *d_mu_in = nullptr, *d_t_in = nullptr, *d_cond_in = nullptr, *d_dt_in = nullptr;
    __nv_bfloat16 *d_x_btc = nullptr, *d_cond_btc = nullptr;
    __nv_bfloat16 *d_x_proj = nullptr, *d_cond_proj = nullptr;
    __nv_bfloat16 *d_t_sin = nullptr, *d_dt_sin = nullptr, *d_t_mid = nullptr, *d_dt_mid = nullptr;
    __nv_bfloat16 *d_t_emb = nullptr, *d_dt_emb = nullptr, *d_t_sum = nullptr;

    __nv_bfloat16 *d_hidden = nullptr;
    __nv_bfloat16 *d_norm   = nullptr;
    __nv_fp8_e4m3 *d_act_fp8 = nullptr;
    uint32_t *d_amax_bits = nullptr;
    float *d_act_scale = nullptr, *d_act_inv_scale = nullptr;

    __nv_bfloat16 *d_qkv = nullptr;      // [M_PAD, 3*H]
    __nv_bfloat16 *d_attn_out = nullptr; // [M_PAD, H]
    __nv_bfloat16 *d_delta = nullptr;    // [M_PAD, H]
    __nv_bfloat16 *d_gate_up = nullptr;  // [M_PAD, 2*I]
    __nv_bfloat16 *d_mlp_act = nullptr;  // [M_PAD, I]
    __nv_bfloat16 *d_target_slice = nullptr;
    __nv_bfloat16 *d_out_btc = nullptr;
    __nv_bfloat16 *d_out_bct = nullptr;

    MatmulPlan plan_qkv; // [M_PAD, H] x [3*H, H]^T -> [M_PAD, 3*H]
    MatmulPlan plan_hh;  // [M_PAD, H] x [H, H]^T   -> [M_PAD, H]
    MatmulPlan plan_gu;  // [M_PAD, H] x [2*I, H]^T -> [M_PAD, 2*I]
    MatmulPlan plan_ih;  // [M_PAD, I] x [H, I]^T   -> [M_PAD, H]

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    bool graph_captured = false;
};

static int init_matmul_plan(cublasLtHandle_t lt, MatmulPlan* p, int M, int N, int K, size_t ws_sz) {
    CHECK_CUBLAS(cublasLtMatmulDescCreate(&p->desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t transA = CUBLAS_OP_T, transB = CUBLAS_OP_N;
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(p->desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)));
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(p->desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&p->layoutA, CUDA_R_8F_E4M3, K, N, K));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&p->layoutB, CUDA_R_8F_E4M3, K, M, K));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&p->layoutC, CUDA_R_16BF, N, M, N));

    cublasLtMatmulPreference_t pref = nullptr;
    CHECK_CUBLAS(cublasLtMatmulPreferenceCreate(&pref));
    CHECK_CUBLAS(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz)));
    cublasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(lt, p->desc, p->layoutA, p->layoutB, p->layoutC, p->layoutC, pref, 1, &heur, &returned);
    cublasLtMatmulPreferenceDestroy(pref);
    if (st != CUBLAS_STATUS_SUCCESS || returned == 0) return -1;
    p->algo = heur.algo;
    return 0;
}

static int run_fp8_gemm(GroovaDitEngine* e, const MatmulPlan* plan, const FP8Weight& w, __nv_bfloat16* d_out) {
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w.scale, sizeof(w.scale)));
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &e->d_act_scale, sizeof(e->d_act_scale)));
    float alpha = 1.0f, beta = 0.0f;
    CHECK_CUBLAS(cublasLtMatmul(
        e->lt, plan->desc, &alpha,
        w.data, plan->layoutA,
        e->d_act_fp8, plan->layoutB,
        &beta, d_out, plan->layoutC, d_out, plan->layoutC,
        &plan->algo, e->workspace, e->workspace_size, e->stream));
    return 0;
}

// Fast BF16 Tensor Core linear: Y[M, N] = X[M, K] @ W[N, K]^T + bias
static int run_bf16_linear(GroovaDitEngine* e, const __nv_bfloat16* X, const __nv_bfloat16* W, const __nv_bfloat16* b, __nv_bfloat16* Y, int M, int K, int N, int silu) {
    float alpha = 1.0f, beta = 0.0f;
    CHECK_CUBLAS(cublasGemmEx(
        e->blas, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        W, CUDA_R_16BF, K,
        X, CUDA_R_16BF, K,
        &beta,
        Y, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    if (b) {
        k_add_bias_silu<<<(M * N + 255) / 256, 256, 0, e->stream>>>(Y, b, M, N, silu);
    }
    return 0;
}

static int upload_bf16(const uint16_t* host, __nv_bfloat16** dev, size_t count) {
    CHECK_CUDA(cudaMalloc(dev, count * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemcpy(*dev, host, count * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    return 0;
}

static int upload_fp8_concat(const std::vector<const uint16_t*>& chunks, int chunkN, int K, FP8Weight* out) {
    int totalN = chunkN * (int)chunks.size();
    size_t count = (size_t)totalN * (size_t)K;
    std::vector<float> tmp(count);
    float amax = 1e-8f;
    size_t pos = 0;
    for (const uint16_t* src : chunks) {
        size_t n_elems = (size_t)chunkN * (size_t)K;
        for (size_t i = 0; i < n_elems; ++i) {
            uint32_t u = ((uint32_t)src[i]) << 16;
            float v;
            std::memcpy(&v, &u, sizeof(float));
            tmp[pos++] = v;
            float av = fabsf(v);
            if (av > amax) amax = av;
        }
    }
    float scale = amax / FP8_MAX;
    float inv_scale = 1.0f / scale;
    std::vector<__nv_fp8_e4m3> q(count);
    for (size_t i = 0; i < count; ++i) {
        float v = tmp[i] * inv_scale;
        if (v > FP8_MAX) v = FP8_MAX;
        if (v < -FP8_MAX) v = -FP8_MAX;
        q[i] = __nv_fp8_e4m3(v);
    }
    out->N = totalN;
    out->K = K;
    CHECK_CUDA(cudaMalloc(&out->data, count * sizeof(__nv_fp8_e4m3)));
    CHECK_CUDA(cudaMemcpy(out->data, q.data(), count * sizeof(__nv_fp8_e4m3), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&out->scale, sizeof(float)));
    CHECK_CUDA(cudaMemcpy(out->scale, &scale, sizeof(float), cudaMemcpyHostToDevice));
    return 0;
}

static int launch_dit_body(GroovaDitEngine* e) {
    cudaStream_t st = e->stream;

    // 1. Input & timestep projections via cuBLAS BF16 Tensor Cores
    k_transpose_bct_to_btc<<<(B_SZ * C_IN * T_TARGET + 255) / 256, 256, 0, st>>>(e->d_x_in, e->d_x_btc, B_SZ, C_IN, T_TARGET);
    k_transpose_bct_to_btc<<<(B_SZ * C_IN * T_COND + 255) / 256, 256, 0, st>>>(e->d_cond_in, e->d_cond_btc, B_SZ, C_IN, T_COND);
    if (run_bf16_linear(e, e->d_x_btc, e->in_proj_w, e->in_proj_b, e->d_x_proj, B_SZ * T_TARGET, C_IN, H_DIM, 0) != 0) return -1;
    if (run_bf16_linear(e, e->d_cond_btc, e->cond_proj_w, e->cond_proj_b, e->d_cond_proj, B_SZ * T_COND, C_IN, H_DIM, 0) != 0) return -1;

    k_sinusoidal_emb<<<(B_SZ * (H_DIM / 2) + 255) / 256, 256, 0, st>>>(e->d_t_in, e->d_t_sin);
    k_sinusoidal_emb<<<(B_SZ * (H_DIM / 2) + 255) / 256, 256, 0, st>>>(e->d_dt_in, e->d_dt_sin);
    if (run_bf16_linear(e, e->d_t_sin, e->t_l1_w, e->t_l1_b, e->d_t_mid, B_SZ, H_DIM, H_DIM, 1) != 0) return -1;
    if (run_bf16_linear(e, e->d_t_mid, e->t_l2_w, e->t_l2_b, e->d_t_emb, B_SZ, H_DIM, H_DIM, 0) != 0) return -1;
    if (run_bf16_linear(e, e->d_dt_sin, e->dt_l1_w, e->dt_l1_b, e->d_dt_mid, B_SZ, H_DIM, H_DIM, 1) != 0) return -1;
    if (run_bf16_linear(e, e->d_dt_mid, e->dt_l2_w, e->dt_l2_b, e->d_dt_emb, B_SZ, H_DIM, H_DIM, 0) != 0) return -1;
    k_add_bf16<<<(B_SZ * H_DIM + 255) / 256, 256, 0, st>>>(e->d_t_emb, e->d_dt_emb, e->d_t_sum, B_SZ * H_DIM);
    k_assemble_seq<<<(M_REAL * H_DIM + 255) / 256, 256, 0, st>>>(e->d_mu_in, e->d_t_sum, e->d_cond_proj, e->d_x_proj, e->d_hidden);

    // 2. 16 MiniCPM4 DiT layers in FP8 E4M3 (4 fused GEMMs/layer instead of 7!)
    for (int l = 0; l < N_LAYERS; ++l) {
        const LayerWeights& lw = e->layers[l];

        // Attention: fused RMSNorm+amax -> FP8 quant -> 1 fused QKV GEMM -> RoPE+Attn+amax -> FP8 quant -> O GEMM
        k_zero_u32<<<1, 1, 0, st>>>(e->d_amax_bits);
        k_rmsnorm_and_amax<<<M_REAL, 256, 0, st>>>(e->d_hidden, lw.input_ln, e->d_norm, e->d_amax_bits, M_REAL, H_DIM);
        k_finalize_scale<<<1, 1, 0, st>>>(e->d_amax_bits, e->d_act_scale, e->d_act_inv_scale);
        k_quant_bf16_to_fp8<<<(M_PAD * H_DIM + 255) / 256, 256, 0, st>>>(e->d_norm, e->d_act_fp8, e->d_act_inv_scale, M_REAL, M_PAD, H_DIM);

        if (run_fp8_gemm(e, &e->plan_qkv, lw.qkv_proj, e->d_qkv) != 0) return -1;

        k_zero_u32<<<1, 1, 0, st>>>(e->d_amax_bits);
        k_rope_and_attn_qkv<<<B_SZ * N_HEADS, 128, 0, st>>>(e->d_qkv, e->rope_cos, e->rope_sin, e->d_attn_out, e->d_amax_bits, l < COND_FREE ? 1 : 0);
        k_finalize_scale<<<1, 1, 0, st>>>(e->d_amax_bits, e->d_act_scale, e->d_act_inv_scale);
        k_quant_bf16_to_fp8<<<(M_PAD * H_DIM + 255) / 256, 256, 0, st>>>(e->d_attn_out, e->d_act_fp8, e->d_act_inv_scale, M_REAL, M_PAD, H_DIM);
        if (run_fp8_gemm(e, &e->plan_hh, lw.o_proj, e->d_delta) != 0) return -1;
        k_residual_add<<<(M_REAL * H_DIM + 255) / 256, 256, 0, st>>>(e->d_hidden, e->d_delta, M_REAL * H_DIM);

        // MLP: fused RMSNorm+amax -> FP8 quant -> 1 fused Gate+Up GEMM -> SwiGLU+amax -> FP8 quant -> Down GEMM
        k_zero_u32<<<1, 1, 0, st>>>(e->d_amax_bits);
        k_rmsnorm_and_amax<<<M_REAL, 256, 0, st>>>(e->d_hidden, lw.post_ln, e->d_norm, e->d_amax_bits, M_REAL, H_DIM);
        k_finalize_scale<<<1, 1, 0, st>>>(e->d_amax_bits, e->d_act_scale, e->d_act_inv_scale);
        k_quant_bf16_to_fp8<<<(M_PAD * H_DIM + 255) / 256, 256, 0, st>>>(e->d_norm, e->d_act_fp8, e->d_act_inv_scale, M_REAL, M_PAD, H_DIM);

        if (run_fp8_gemm(e, &e->plan_gu, lw.gate_up_proj, e->d_gate_up) != 0) return -1;

        k_zero_u32<<<1, 1, 0, st>>>(e->d_amax_bits);
        k_swiglu_and_amax<<<64, 256, 0, st>>>(e->d_gate_up, e->d_mlp_act, e->d_amax_bits);
        k_finalize_scale<<<1, 1, 0, st>>>(e->d_amax_bits, e->d_act_scale, e->d_act_inv_scale);
        k_quant_bf16_to_fp8<<<(M_PAD * I_DIM + 255) / 256, 256, 0, st>>>(e->d_mlp_act, e->d_act_fp8, e->d_act_inv_scale, M_REAL, M_PAD, I_DIM);
        if (run_fp8_gemm(e, &e->plan_ih, lw.down_proj, e->d_delta) != 0) return -1;
        k_residual_add<<<(M_REAL * H_DIM + 255) / 256, 256, 0, st>>>(e->d_hidden, e->d_delta, M_REAL * H_DIM);
    }

    // 3. Final RMSNorm, slice target 4 tokens, out_proj via cuBLAS BF16, transpose to [2, 64, 4]
    k_rmsnorm_and_amax<<<M_REAL, 256, 0, st>>>(e->d_hidden, e->final_ln, e->d_norm, nullptr, M_REAL, H_DIM);
    k_slice_target<<<(B_SZ * T_TARGET * H_DIM + 255) / 256, 256, 0, st>>>(e->d_norm, e->d_target_slice);
    if (run_bf16_linear(e, e->d_target_slice, e->out_proj_w, e->out_proj_b, e->d_out_btc, B_SZ * T_TARGET, H_DIM, C_IN, 0) != 0) return -1;
    k_transpose_btc_to_bct<<<(B_SZ * C_IN * T_TARGET + 255) / 256, 256, 0, st>>>(e->d_out_btc, e->d_out_bct, B_SZ, C_IN, T_TARGET);
    return 0;
}

extern "C" {

void* groova_dit_create() {
    auto* e = new GroovaDitEngine();
    if (cublasCreate(&e->blas) != CUBLAS_STATUS_SUCCESS) { delete e; return nullptr; }
    if (cublasLtCreate(&e->lt) != CUBLAS_STATUS_SUCCESS) { delete e; return nullptr; }
    if (cudaStreamCreate(&e->stream) != cudaSuccess) { delete e; return nullptr; }
    cublasSetStream(e->blas, e->stream);
    if (cudaMalloc(&e->workspace, e->workspace_size) != cudaSuccess) { delete e; return nullptr; }

    if (init_matmul_plan(e->lt, &e->plan_qkv, M_PAD, 3 * H_DIM, H_DIM, e->workspace_size) != 0) { delete e; return nullptr; }
    if (init_matmul_plan(e->lt, &e->plan_hh,  M_PAD, H_DIM,     H_DIM, e->workspace_size) != 0) { delete e; return nullptr; }
    if (init_matmul_plan(e->lt, &e->plan_gu,  M_PAD, 2 * I_DIM, H_DIM, e->workspace_size) != 0) { delete e; return nullptr; }
    if (init_matmul_plan(e->lt, &e->plan_ih,  M_PAD, H_DIM,     I_DIM, e->workspace_size) != 0) { delete e; return nullptr; }

    std::vector<float> cos_h(L_SEQ * HEAD_DIM), sin_h(L_SEQ * HEAD_DIM);
    int half = HEAD_DIM / 2;
    for (int pos = 0; pos < L_SEQ; ++pos) {
        for (int d = 0; d < half; ++d) {
            float inv_freq = 1.0f / powf(10000.0f, (float)(2 * d) / (float)HEAD_DIM);
            float ang = (float)pos * inv_freq;
            float c = cosf(ang), s = sinf(ang);
            cos_h[pos * HEAD_DIM + d] = c;
            cos_h[pos * HEAD_DIM + half + d] = c;
            sin_h[pos * HEAD_DIM + d] = s;
            sin_h[pos * HEAD_DIM + half + d] = s;
        }
    }
    cudaMalloc(&e->rope_cos, cos_h.size() * sizeof(float));
    cudaMalloc(&e->rope_sin, sin_h.size() * sizeof(float));
    cudaMemcpy(e->rope_cos, cos_h.data(), cos_h.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(e->rope_sin, sin_h.data(), sin_h.size() * sizeof(float), cudaMemcpyHostToDevice);

    cudaMalloc(&e->d_x_in, B_SZ * C_IN * T_TARGET * sizeof(__nv_bfloat16));
    cudaMalloc(&e->d_mu_in, B_SZ * 2 * H_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&e->d_t_in, B_SZ * sizeof(__nv_bfloat16));
    cudaMalloc(&e->d_cond_in, B_SZ * C_IN * T_COND * sizeof(__nv_bfloat16));
    cudaMalloc(&e->d_dt_in, B_SZ * sizeof(__nv_bfloat16));
    cudaMalloc(&e->d_x_btc, B_SZ * T_TARGET * C_IN * sizeof(__nv_bfloat16));
    cudaMalloc(&e->d_cond_btc, B_SZ * T_COND * C_IN * sizeof(__nv_bfloat16));
    cudaMalloc(&e->d_x_proj, B_SZ * T_TARGET * H_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&e->d_cond_proj, B_SZ * T_COND * H_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&e->d_t_sin, B_SZ * H_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&e->d_dt_sin, B_SZ * H_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&e->d_t_mid, B_SZ * H_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&e->d_dt_mid, B_SZ * H_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&e->d_t_emb, B_SZ * H_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&e->d_dt_emb, B_SZ * H_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&e->d_t_sum, B_SZ * H_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&e->d_hidden, M_PAD * H_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&e->d_norm, M_PAD * H_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&e->d_act_fp8, M_PAD * I_DIM * sizeof(__nv_fp8_e4m3));
    cudaMalloc(&e->d_amax_bits, sizeof(uint32_t));
    cudaMalloc(&e->d_act_scale, sizeof(float));
    cudaMalloc(&e->d_act_inv_scale, sizeof(float));
    cudaMalloc(&e->d_qkv, M_PAD * 3 * H_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&e->d_attn_out, M_PAD * H_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&e->d_delta, M_PAD * H_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&e->d_gate_up, M_PAD * 2 * I_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&e->d_mlp_act, M_PAD * I_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&e->d_target_slice, B_SZ * T_TARGET * H_DIM * sizeof(__nv_bfloat16));
    cudaMalloc(&e->d_out_btc, B_SZ * T_TARGET * C_IN * sizeof(__nv_bfloat16));
    cudaMalloc(&e->d_out_bct, B_SZ * C_IN * T_TARGET * sizeof(__nv_bfloat16));
    return e;
}

int groova_dit_set_io_weights(
    void* handle,
    const uint16_t* in_w, const uint16_t* in_b,
    const uint16_t* cond_w, const uint16_t* cond_b,
    const uint16_t* out_w, const uint16_t* out_b,
    const uint16_t* t_l1_w, const uint16_t* t_l1_b, const uint16_t* t_l2_w, const uint16_t* t_l2_b,
    const uint16_t* dt_l1_w, const uint16_t* dt_l1_b, const uint16_t* dt_l2_w, const uint16_t* dt_l2_b,
    const uint16_t* final_ln)
{
    auto* e = (GroovaDitEngine*)handle;
    if (upload_bf16(in_w, &e->in_proj_w, H_DIM * C_IN) != 0) return -1;
    if (upload_bf16(in_b, &e->in_proj_b, H_DIM) != 0) return -1;
    if (upload_bf16(cond_w, &e->cond_proj_w, H_DIM * C_IN) != 0) return -1;
    if (upload_bf16(cond_b, &e->cond_proj_b, H_DIM) != 0) return -1;
    if (upload_bf16(out_w, &e->out_proj_w, C_IN * H_DIM) != 0) return -1;
    if (upload_bf16(out_b, &e->out_proj_b, C_IN) != 0) return -1;
    if (upload_bf16(t_l1_w, &e->t_l1_w, H_DIM * H_DIM) != 0) return -1;
    if (upload_bf16(t_l1_b, &e->t_l1_b, H_DIM) != 0) return -1;
    if (upload_bf16(t_l2_w, &e->t_l2_w, H_DIM * H_DIM) != 0) return -1;
    if (upload_bf16(t_l2_b, &e->t_l2_b, H_DIM) != 0) return -1;
    if (upload_bf16(dt_l1_w, &e->dt_l1_w, H_DIM * H_DIM) != 0) return -1;
    if (upload_bf16(dt_l1_b, &e->dt_l1_b, H_DIM) != 0) return -1;
    if (upload_bf16(dt_l2_w, &e->dt_l2_w, H_DIM * H_DIM) != 0) return -1;
    if (upload_bf16(dt_l2_b, &e->dt_l2_b, H_DIM) != 0) return -1;
    if (upload_bf16(final_ln, &e->final_ln, H_DIM) != 0) return -1;
    return 0;
}

int groova_dit_set_layer_weights(
    void* handle, int layer,
    const uint16_t* input_ln, const uint16_t* post_ln,
    const uint16_t* q_w, const uint16_t* k_w, const uint16_t* v_w, const uint16_t* o_w,
    const uint16_t* gate_w, const uint16_t* up_w, const uint16_t* down_w)
{
    if (layer < 0 || layer >= N_LAYERS) return -1;
    auto* e = (GroovaDitEngine*)handle;
    LayerWeights& lw = e->layers[layer];
    if (upload_bf16(input_ln, &lw.input_ln, H_DIM) != 0) return -1;
    if (upload_bf16(post_ln, &lw.post_ln, H_DIM) != 0) return -1;
    if (upload_fp8_concat({q_w, k_w, v_w}, H_DIM, H_DIM, &lw.qkv_proj) != 0) return -1;
    if (upload_fp8_concat({o_w}, H_DIM, H_DIM, &lw.o_proj) != 0) return -1;
    if (upload_fp8_concat({gate_w, up_w}, I_DIM, H_DIM, &lw.gate_up_proj) != 0) return -1;
    if (upload_fp8_concat({down_w}, H_DIM, I_DIM, &lw.down_proj) != 0) return -1;
    return 0;
}

int groova_dit_capture_graph(void* handle) {
    auto* e = (GroovaDitEngine*)handle;
    if (launch_dit_body(e) != 0) return -1;
    CHECK_CUDA(cudaStreamSynchronize(e->stream));

    CHECK_CUDA(cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeGlobal));
    int rc = launch_dit_body(e);
    cudaError_t endErr = cudaStreamEndCapture(e->stream, &e->graph);
    if (rc != 0 || endErr != cudaSuccess) return -1;
    CHECK_CUDA(cudaGraphInstantiate(&e->graph_exec, e->graph, nullptr, nullptr, 0));
    e->graph_captured = true;
    return 0;
}

int groova_dit_forward_dev(
    void* handle,
    const void* d_x_in, const void* d_mu_in, const void* d_t_in,
    const void* d_cond_in, const void* d_dt_in,
    void* d_out_bct)
{
    auto* e = (GroovaDitEngine*)handle;
    CHECK_CUDA(cudaMemcpyAsync(e->d_x_in, d_x_in, B_SZ * C_IN * T_TARGET * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, e->stream));
    CHECK_CUDA(cudaMemcpyAsync(e->d_mu_in, d_mu_in, B_SZ * 2 * H_DIM * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, e->stream));
    CHECK_CUDA(cudaMemcpyAsync(e->d_t_in, d_t_in, B_SZ * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, e->stream));
    CHECK_CUDA(cudaMemcpyAsync(e->d_cond_in, d_cond_in, B_SZ * C_IN * T_COND * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, e->stream));
    CHECK_CUDA(cudaMemcpyAsync(e->d_dt_in, d_dt_in, B_SZ * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, e->stream));

    if (e->graph_captured) {
        CHECK_CUDA(cudaGraphLaunch(e->graph_exec, e->stream));
    } else {
        if (launch_dit_body(e) != 0) return -1;
    }

    CHECK_CUDA(cudaMemcpyAsync(d_out_bct, e->d_out_bct, B_SZ * C_IN * T_TARGET * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, e->stream));
    CHECK_CUDA(cudaStreamSynchronize(e->stream));
    return 0;
}

} // extern "C"
