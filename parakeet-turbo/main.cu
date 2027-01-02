// Parakeet-Turbo: Native C++/CUDA engine for NVIDIA Parakeet-TDT-0.6B-v3
// Zero Python, zero PyTorch, zero NeMo runtime dependencies.

#include "parakeet_kernels.cuh"
#include "ptb_loader.hpp"
#include "wav_io.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cufft.h>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#define CUDA_CHECK(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

#define CUBLAS_CHECK(expr) do { \
    cublasStatus_t _s = (expr); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error %s:%d: status=%d\n", __FILE__, __LINE__, (int)_s); \
        std::exit(1); \
    } \
} while (0)

struct LayerPtrs {
    const float* norm_ff1_w; const float* norm_ff1_b;
    const __nv_bfloat16* ff1_w1; const __nv_bfloat16* ff1_w2;

    const float* norm_att_w; const float* norm_att_b;
    const __nv_bfloat16* att_wq; const __nv_bfloat16* att_wk;
    const __nv_bfloat16* att_wv; const __nv_bfloat16* att_wo;
    const __nv_bfloat16* att_wp;
    const float* att_bu; const float* att_bv;

    const float* norm_conv_w; const float* norm_conv_b;
    const __nv_bfloat16* conv_pw1;
    const float* conv_dw; const float* conv_bn_s; const float* conv_bn_b;
    const __nv_bfloat16* conv_pw2;

    const float* norm_ff2_w; const float* norm_ff2_b;
    const __nv_bfloat16* ff2_w1; const __nv_bfloat16* ff2_w2;

    const float* norm_out_w; const float* norm_out_b;
};

struct WordStamp {
    std::string word;
    double start = 0.0;
    double end = 0.0;
};

struct TranscribeResult {
    std::string text;
    std::vector<WordStamp> words;
    double audio_sec = 0.0;
    double infer_ms = 0.0;
};

static std::string json_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '"') o += "\\\"";
        else if (c == '\\') o += "\\\\";
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c == '\t') o += "\\t";
        else if (c < 0x20) { char buf[8]; snprintf(buf, sizeof(buf), "\\u%04x", c); o += buf; }
        else o.push_back((char)c);
    }
    return o;
}

class ParakeetEngine {
public:
    ptb::ModelConfig cfg;
    std::vector<std::string> vocab;

    ParakeetEngine(const std::string& ptb_path) {
        auto t0 = std::chrono::steady_clock::now();
        ptb::PtbFile f;
        f.open(ptb_path);
        cfg = f.cfg;
        vocab = f.vocab;

        // Fast double-buffered pinned streaming upload of all 651 tensors (works on both Spark & discrete GPUs!)
        auto tm0 = std::chrono::steady_clock::now();
        weights_bytes_ = f.data_nbytes();
        CUDA_CHECK(cudaMalloc(&d_weights_, weights_bytes_));
        {
            const size_t CHUNK = 32ULL * 1024 * 1024;
            uint8_t* h_stage[2] = {nullptr, nullptr};
            CUDA_CHECK(cudaMallocHost(&h_stage[0], CHUNK));
            CUDA_CHECK(cudaMallocHost(&h_stage[1], CHUNK));
            cudaStream_t st[2];
            CUDA_CHECK(cudaStreamCreate(&st[0]));
            CUDA_CHECK(cudaStreamCreate(&st[1]));
            int fd = ::open(ptb_path.c_str(), O_RDONLY);
            size_t off = 0;
            int bi = 0;
            while (off < weights_bytes_) {
                size_t todo = std::min(CHUNK, weights_bytes_ - off);
                CUDA_CHECK(cudaStreamSynchronize(st[bi]));
                size_t got = 0;
                while (got < todo) {
                    ssize_t r = ::pread(fd, h_stage[bi] + got, todo - got, (off_t)(f.data_start + off + got));
                    if (r <= 0) break;
                    got += (size_t)r;
                }
                CUDA_CHECK(cudaMemcpyAsync(d_weights_ + off, h_stage[bi], todo, cudaMemcpyHostToDevice, st[bi]));
                off += todo;
                bi ^= 1;
            }
            CUDA_CHECK(cudaStreamSynchronize(st[0]));
            CUDA_CHECK(cudaStreamSynchronize(st[1]));
            ::close(fd);
            cudaStreamDestroy(st[0]); cudaStreamDestroy(st[1]);
            cudaFreeHost(h_stage[0]); cudaFreeHost(h_stage[1]);
        }
        auto tm1 = std::chrono::steady_clock::now();
        memcpy_ms_ = std::chrono::duration<double, std::milli>(tm1 - tm0).count();

        auto get_f32 = [&](const std::string& name) -> const float* {
            return (const float*)(d_weights_ + f.get(name).offset);
        };
        auto get_bf16 = [&](const std::string& name) -> const __nv_bfloat16* {
            return (const __nv_bfloat16*)(d_weights_ + f.get(name).offset);
        };

        prep_window_ = get_f32("prep.window");
        prep_fb_     = get_f32("prep.fb");

        pre_conv0_w_ = get_f32("pre.conv0.w"); pre_conv0_b_ = get_f32("pre.conv0.b");
        pre_conv2_w_ = get_f32("pre.conv2.w"); pre_conv2_b_ = get_f32("pre.conv2.b");
        pre_conv3_w_ = get_f32("pre.conv3.w"); pre_conv3_b_ = get_f32("pre.conv3.b");
        pre_conv5_w_ = get_f32("pre.conv5.w"); pre_conv5_b_ = get_f32("pre.conv5.b");
        pre_conv6_w_ = get_f32("pre.conv6.w"); pre_conv6_b_ = get_f32("pre.conv6.b");
        pre_out_w_   = get_bf16("pre.out.w");  pre_out_b_   = get_f32("pre.out.b");

        layers_.resize(cfg.n_layers);
        for (int i = 0; i < cfg.n_layers; ++i) {
            std::string p = "L" + std::to_string(i) + ".";
            auto& L = layers_[i];
            L.norm_ff1_w = get_f32(p + "norm_ff1.w"); L.norm_ff1_b = get_f32(p + "norm_ff1.b");
            L.ff1_w1     = get_bf16(p + "ff1.w1");    L.ff1_w2     = get_bf16(p + "ff1.w2");
            L.norm_att_w = get_f32(p + "norm_att.w"); L.norm_att_b = get_f32(p + "norm_att.b");
            L.att_wq     = get_bf16(p + "att.wq");    L.att_wk     = get_bf16(p + "att.wk");
            L.att_wv     = get_bf16(p + "att.wv");    L.att_wo     = get_bf16(p + "att.wo");
            L.att_wp     = get_bf16(p + "att.wp");
            L.att_bu     = get_f32(p + "att.bu");     L.att_bv     = get_f32(p + "att.bv");
            L.norm_conv_w= get_f32(p + "norm_conv.w");L.norm_conv_b= get_f32(p + "norm_conv.b");
            L.conv_pw1   = get_bf16(p + "conv.pw1");
            L.conv_dw    = get_f32(p + "conv.dw");
            L.conv_bn_s  = get_f32(p + "conv.bn_s");  L.conv_bn_b  = get_f32(p + "conv.bn_b");
            L.conv_pw2   = get_bf16(p + "conv.pw2");
            L.norm_ff2_w = get_f32(p + "norm_ff2.w"); L.norm_ff2_b = get_f32(p + "norm_ff2.b");
            L.ff2_w1     = get_bf16(p + "ff2.w1");    L.ff2_w2     = get_bf16(p + "ff2.w2");
            L.norm_out_w = get_f32(p + "norm_out.w"); L.norm_out_b = get_f32(p + "norm_out.b");
        }

        dec_embed_ = get_f32("dec.embed");
        dec_wih_[0] = get_f32("dec.l0.w_ih"); dec_whh_[0] = get_f32("dec.l0.w_hh"); dec_b_[0] = get_f32("dec.l0.b");
        dec_wih_[1] = get_f32("dec.l1.w_ih"); dec_whh_[1] = get_f32("dec.l1.w_hh"); dec_b_[1] = get_f32("dec.l1.b");
        joint_enc_w_ = get_f32("joint.enc.w");   joint_enc_b_ = get_f32("joint.enc.b");
        joint_pred_w_= get_f32("joint.pred.w");  joint_pred_b_= get_f32("joint.pred.b");
        joint_out_w_ = get_f32("joint.out.w");   joint_out_b_ = get_f32("joint.out.b");

        CUBLAS_CHECK(cublasCreate(&cublas_));
        CUBLAS_CHECK(cublasSetMathMode(cublas_, CUBLAS_DEFAULT_MATH));

        // Per-row INT8 quantize joint.out.w [8198, 640] once at load (5.25 MB -> 4x less bandwidth than FP32!)
        int Vtot = cfg.vocab_size + 1 + (int)cfg.durations.size(); // 8198
        int H = cfg.pred_hidden;
        CUDA_CHECK(cudaMalloc(&d_joint_out_i8_, (size_t)Vtot * H * sizeof(int8_t)));
        CUDA_CHECK(cudaMalloc(&d_joint_out_sc_, (size_t)Vtot * sizeof(float)));
        pk::k_quantize_rows_i8<<<Vtot, 256>>>(joint_out_w_, d_joint_out_i8_, d_joint_out_sc_, Vtot, H);

        // Allocate tiny persistent decoder state buffers
        CUDA_CHECK(cudaMalloc(&d_h0_, H * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_c0_, H * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_h1_, H * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_c1_, H * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_h0_tmp_, H * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_c0_tmp_, H * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_h1_tmp_, H * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_c1_tmp_, H * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pred_proj_, H * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_joint_h_, H * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_logits_, Vtot * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pair_, 2 * sizeof(int)));
        CUDA_CHECK(cudaHostAlloc(&h_pair_, 2 * sizeof(int), cudaHostAllocDefault));

        auto t1 = std::chrono::steady_clock::now();
        load_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    ~ParakeetEngine() {
        free_workspace();
        if (h_pair_) cudaFreeHost(h_pair_);
        cudaFree(d_pair_); cudaFree(d_logits_); cudaFree(d_joint_h_); cudaFree(d_pred_proj_);
        cudaFree(d_joint_out_i8_); cudaFree(d_joint_out_sc_);
        cudaFree(d_h0_); cudaFree(d_c0_); cudaFree(d_h1_); cudaFree(d_c1_);
        cudaFree(d_h0_tmp_); cudaFree(d_c0_tmp_); cudaFree(d_h1_tmp_); cudaFree(d_c1_tmp_);
        if (cublas_) cublasDestroy(cublas_);
        cudaFree(d_weights_);
    }

    double load_ms() const { return load_ms_; }
    double memcpy_ms() const { return memcpy_ms_; }
    bool profile = false;

    // Row-major GEMM: C[M, N] = A[M, K] @ B[N, K]^T (all BF16 -> BF16, FP32 accumulate)
    void gemm_bf16_nt(int M, int N, int K, const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C) {
        const float alpha = 1.0f, beta = 0.0f;
        // Column-major equivalent: C^T[N, M] = B[K, N]^T @ A[K, M]
        CUBLAS_CHECK(cublasGemmEx(
            cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K,
            &alpha,
            B, CUDA_R_16BF, K,
            A, CUDA_R_16BF, K,
            &beta,
            C, CUDA_R_16BF, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // Row-major GEMM: C[M, N] (FP32) = A[M, K] (BF16) @ B[N, K]^T (BF16)
    void gemm_bf16_nt_to_f32(int M, int N, int K, const __nv_bfloat16* A, const __nv_bfloat16* B, float* C) {
        const float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasGemmEx(
            cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K,
            &alpha,
            B, CUDA_R_16BF, K,
            A, CUDA_R_16BF, K,
            &beta,
            C, CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // Row-major FP32 GEMM: C[M, N] = A[M, K] @ B[N, K]^T
    void gemm_f32_nt(int M, int N, int K, const float* A, const float* B, float* C) {
        const float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasSgemm(
            cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K,
            &alpha, B, K, A, K, &beta, C, N));
    }

    // Transcribe arbitrary-length 16 kHz mono float audio (chunks automatically > 300s!)
    TranscribeResult transcribe(const std::vector<float>& audio, const std::string& debug_dir = "") {
        auto t0 = std::chrono::steady_clock::now();
        TranscribeResult res;
        res.audio_sec = (double)audio.size() / (double)cfg.sample_rate;
        if (audio.empty()) return res;

        // Single-shot for any song up to 310s (5m10s); chunked with 8s overlap for long audiobooks
        const size_t max_chunk = (size_t)300 * cfg.sample_rate;
        const size_t stride    = (size_t)292 * cfg.sample_rate;
        if (audio.size() <= max_chunk + (size_t)10 * cfg.sample_rate) {
            auto ch = transcribe_chunk(audio.data(), (int)audio.size(), 0.0, debug_dir);
            res.words = std::move(ch);
        } else {
            size_t pos = 0;
            while (pos < audio.size()) {
                size_t len = std::min(max_chunk, audio.size() - pos);
                double t_off = (double)pos / (double)cfg.sample_rate;
                auto ch = transcribe_chunk(audio.data() + pos, (int)len, t_off, "");
                double keep_lo = (pos == 0) ? -1.0 : (t_off + 4.0);
                double keep_hi = (pos + len >= audio.size()) ? 1e18 : (t_off + 296.0);
                for (auto& w : ch) {
                    if (w.start >= keep_lo && w.start < keep_hi) {
                        res.words.push_back(std::move(w));
                    }
                }
                if (pos + len >= audio.size()) break;
                pos += stride;
            }
        }

        // Join words into full text
        for (size_t i = 0; i < res.words.size(); ++i) {
            if (i > 0) res.text.push_back(' ');
            res.text += res.words[i].word;
        }
        auto t1 = std::chrono::steady_clock::now();
        res.infer_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return res;
    }

private:
    uint8_t* d_weights_ = nullptr;
    size_t weights_bytes_ = 0;
    double load_ms_ = 0.0;
    double memcpy_ms_ = 0.0;
    cublasHandle_t cublas_ = nullptr;

    const float *prep_window_, *prep_fb_;
    const float *pre_conv0_w_, *pre_conv0_b_, *pre_conv2_w_, *pre_conv2_b_, *pre_conv3_w_, *pre_conv3_b_;
    const float *pre_conv5_w_, *pre_conv5_b_, *pre_conv6_w_, *pre_conv6_b_, *pre_out_b_;
    const __nv_bfloat16* pre_out_w_;
    std::vector<LayerPtrs> layers_;
    const float *dec_embed_, *dec_wih_[2], *dec_whh_[2], *dec_b_[2];
    const float *joint_enc_w_, *joint_enc_b_, *joint_pred_w_, *joint_pred_b_, *joint_out_w_, *joint_out_b_;

    // Decoder state buffers
    float *d_h0_ = nullptr, *d_c0_ = nullptr, *d_h1_ = nullptr, *d_c1_ = nullptr;
    float *d_h0_tmp_ = nullptr, *d_c0_tmp_ = nullptr, *d_h1_tmp_ = nullptr, *d_c1_tmp_ = nullptr;
    float *d_pred_proj_ = nullptr, *d_joint_h_ = nullptr, *d_logits_ = nullptr;
    int8_t* d_joint_out_i8_ = nullptr;
    float*  d_joint_out_sc_ = nullptr;
    int *d_pair_ = nullptr, *h_pair_ = nullptr;

    // Reusable dynamic workspace sized to max T seen so far
    int ws_max_samples_ = 0;
    int ws_max_T_mel_ = 0;
    int ws_max_T_enc_ = 0;
    cufftHandle fft_plan_ = 0;
    int fft_plan_T_ = 0;

    float *d_audio_ = nullptr, *d_frames_ = nullptr, *d_power_ = nullptr, *d_mel_raw_ = nullptr, *d_mel_ = nullptr;
    cufftComplex* d_spec_ = nullptr;
    float *d_sub_a_ = nullptr, *d_sub_b_ = nullptr;
    __nv_bfloat16 *d_tcf_bf16_ = nullptr, *d_pos_bf16_ = nullptr;
    float *d_x_ = nullptr, *d_enc_proj_ = nullptr;
    __nv_bfloat16 *d_ln_ = nullptr, *d_ff_ = nullptr, *d_tmp_ = nullptr;
    __nv_bfloat16 *d_q_ = nullptr, *d_k_ = nullptr, *d_v_ = nullptr, *d_p_ = nullptr;
    __nv_bfloat16 *d_qu_ = nullptr, *d_qv_ = nullptr, *d_kh_ = nullptr, *d_vh_ = nullptr, *d_ph_ = nullptr;
    __nv_bfloat16 *d_ac_ = nullptr, *d_bd_ = nullptr;
    __nv_bfloat16 *d_probs_ = nullptr, *d_attn_out_ = nullptr;
    float *d_conv_glu_ = nullptr;

    void free_workspace() {
        if (fft_plan_) { cufftDestroy(fft_plan_); fft_plan_ = 0; fft_plan_T_ = 0; }
        cudaFree(d_audio_); cudaFree(d_frames_); cudaFree(d_spec_); cudaFree(d_power_);
        cudaFree(d_mel_raw_); cudaFree(d_mel_);
        cudaFree(d_sub_a_); cudaFree(d_sub_b_); cudaFree(d_tcf_bf16_); cudaFree(d_pos_bf16_);
        cudaFree(d_x_); cudaFree(d_enc_proj_); cudaFree(d_ln_); cudaFree(d_ff_); cudaFree(d_tmp_);
        cudaFree(d_q_); cudaFree(d_k_); cudaFree(d_v_); cudaFree(d_p_);
        cudaFree(d_qu_); cudaFree(d_qv_); cudaFree(d_kh_); cudaFree(d_vh_); cudaFree(d_ph_);
        cudaFree(d_ac_); cudaFree(d_bd_); cudaFree(d_probs_); cudaFree(d_attn_out_);
        cudaFree(d_conv_glu_);
        d_audio_ = d_frames_ = d_power_ = d_mel_raw_ = d_mel_ = nullptr;
        d_spec_ = nullptr; d_sub_a_ = d_sub_b_ = nullptr;
        d_tcf_bf16_ = d_pos_bf16_ = nullptr; d_x_ = d_enc_proj_ = nullptr;
        d_ln_ = d_ff_ = d_tmp_ = d_q_ = d_k_ = d_v_ = d_p_ = nullptr;
        d_qu_ = d_qv_ = d_kh_ = d_vh_ = d_ph_ = d_ac_ = d_bd_ = d_probs_ = d_attn_out_ = nullptr;
        d_conv_glu_ = nullptr;
        ws_max_samples_ = ws_max_T_mel_ = ws_max_T_enc_ = 0;
    }

    void ensure_workspace(int n_samples, int T_mel, int T_enc) {
        if (n_samples <= ws_max_samples_ && T_mel <= ws_max_T_mel_ && T_enc <= ws_max_T_enc_) return;
        free_workspace();
        ws_max_samples_ = n_samples;
        ws_max_T_mel_ = T_mel;
        ws_max_T_enc_ = T_enc;

        const int D = cfg.d_model;
        const int Dff = cfg.d_ff;
        const int H = cfg.n_heads;
        const int C = cfg.conv_channels;
        const int T1 = (T_mel + 1) / 2;
        const int L = 2 * T_enc - 1;

        CUDA_CHECK(cudaMalloc(&d_audio_, (size_t)n_samples * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_frames_, (size_t)T_mel * 512 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_spec_, (size_t)T_mel * 257 * sizeof(cufftComplex)));
        CUDA_CHECK(cudaMalloc(&d_power_, (size_t)T_mel * 257 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mel_raw_, (size_t)T_mel * 128 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mel_, (size_t)T_mel * 128 * sizeof(float)));

        CUDA_CHECK(cudaMalloc(&d_sub_a_, (size_t)T1 * 64 * C * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sub_b_, (size_t)T1 * 64 * C * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_tcf_bf16_, (size_t)T_enc * 4096 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_pos_bf16_, (size_t)L * D * sizeof(__nv_bfloat16)));

        CUDA_CHECK(cudaMalloc(&d_x_, (size_t)T_enc * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_enc_proj_, (size_t)T_enc * cfg.joint_hidden * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ln_, (size_t)T_enc * D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_ff_, (size_t)T_enc * Dff * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_tmp_, (size_t)T_enc * D * sizeof(__nv_bfloat16)));

        CUDA_CHECK(cudaMalloc(&d_q_, (size_t)T_enc * D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_k_, (size_t)T_enc * D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_v_, (size_t)T_enc * D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_p_, (size_t)L * D * sizeof(__nv_bfloat16)));

        CUDA_CHECK(cudaMalloc(&d_qu_, (size_t)T_enc * D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_qv_, (size_t)T_enc * D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_kh_, (size_t)T_enc * D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_vh_, (size_t)T_enc * D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_ph_, (size_t)L * D * sizeof(__nv_bfloat16)));

        CUDA_CHECK(cudaMalloc(&d_ac_, (size_t)H * T_enc * T_enc * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_bd_, (size_t)H * T_enc * L * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_probs_, (size_t)H * T_enc * T_enc * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_attn_out_, (size_t)T_enc * D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_conv_glu_, (size_t)T_enc * D * sizeof(float)));
    }

    void dump_f32(const std::string& path, const float* d_ptr, size_t count) {
        std::vector<float> h(count);
        CUDA_CHECK(cudaMemcpy(h.data(), d_ptr, count * sizeof(float), cudaMemcpyDeviceToHost));
        std::ofstream o(path, std::ios::binary);
        o.write((const char*)h.data(), count * sizeof(float));
    }

    void run_pred_step(int token_id) {
        const int H = cfg.pred_hidden;
        const float* emb = dec_embed_ + (size_t)token_id * H;
        // Layer 0 LSTM
        pk::k_lstm_step<<<H, 128>>>(emb, d_h0_, d_c0_, dec_wih_[0], dec_whh_[0], dec_b_[0], d_h0_tmp_, d_c0_tmp_, H);
        std::swap(d_h0_, d_h0_tmp_);
        std::swap(d_c0_, d_c0_tmp_);
        // Layer 1 LSTM
        pk::k_lstm_step<<<H, 128>>>(d_h0_, d_h1_, d_c1_, dec_wih_[1], dec_whh_[1], dec_b_[1], d_h1_tmp_, d_c1_tmp_, H);
        std::swap(d_h1_, d_h1_tmp_);
        std::swap(d_c1_, d_c1_tmp_);
        // Project into joint space: joint.pred(h1)
        int warps_per_blk = 4;
        pk::k_gemv_bias<<<(H + warps_per_blk - 1) / warps_per_blk, warps_per_blk * 32>>>(
            joint_pred_w_, d_h1_, joint_pred_b_, d_pred_proj_, H, H);
    }

    std::vector<WordStamp> transcribe_chunk(const float* samples, int n_samples, double t_offset, const std::string& debug_dir) {
        const int T_valid = n_samples / cfg.hop_length;
        const int T_mel   = T_valid + 1;
        // MaskedConvSequential runs over T_valid frames (frame T_valid is zero-masked)
        const int T1 = (T_valid + 1) / 2;
        const int T2 = (T1 + 1) / 2;
        const int T_enc = (T2 + 1) / 2;
        const int D = cfg.d_model;
        const int Dff = cfg.d_ff;
        const int H = cfg.n_heads;
        const int Dk = D / H;
        const int L = 2 * T_enc - 1;
        const int C = cfg.conv_channels;

        ensure_workspace(n_samples, T_mel, T_enc);
        if (fft_plan_T_ != T_mel) {
            if (fft_plan_) cufftDestroy(fft_plan_);
            cufftPlan1d(&fft_plan_, 512, CUFFT_R2C, T_mel);
            fft_plan_T_ = T_mel;
        }

        auto tp0 = std::chrono::steady_clock::now();
        // ---- Stage 1: Mel Spectrogram on GPU ----
        CUDA_CHECK(cudaMemcpy(d_audio_, samples, (size_t)n_samples * sizeof(float), cudaMemcpyHostToDevice));
        pk::k_preemph_frame_window<<<T_mel, 512>>>(d_audio_, n_samples, prep_window_, d_frames_, T_mel, cfg.preemph);
        cufftExecR2C(fft_plan_, d_frames_, d_spec_);
        {
            size_t np = (size_t)T_mel * 257;
            pk::k_power_spec<<<(np + 255) / 256, 256>>>(d_spec_, d_power_, np);
        }
        // mel_raw[T_mel, 128] = power[T_mel, 257] @ fb[128, 257]^T
        gemm_f32_nt(T_mel, 128, 257, d_power_, prep_fb_, d_mel_raw_);
        pk::k_log_mel_norm<<<128, 256>>>(d_mel_raw_, d_mel_, T_mel, T_valid, 128, cfg.log_zero_guard);
        if (!debug_dir.empty()) dump_f32(debug_dir + "/mel.bin", d_mel_, (size_t)T_mel * 128);
        if (profile) CUDA_CHECK(cudaDeviceSynchronize());
        auto tp1 = std::chrono::steady_clock::now();

        // ---- Stage 2: 8x Depthwise-Separable Conv2d Subsampling ----
        {
            int tot1 = T1 * 64 * C;
            pk::k_conv2d_1_to_c_s2_relu<<<(tot1 + 255) / 256, 256>>>(
                d_mel_, T_valid, 128, pre_conv0_w_, pre_conv0_b_, d_sub_a_, T1, 64, C);

            int tot2 = T2 * 32 * C;
            pk::k_dwconv2d_s2_nhwc<<<(tot2 + 255) / 256, 256>>>(
                d_sub_a_, T1, 64, pre_conv2_w_, pre_conv2_b_, d_sub_b_, T2, 32, C);
            gemm_f32_nt(T2 * 32, C, C, d_sub_b_, pre_conv3_w_, d_sub_a_);
            pk::k_add_bias_relu<<<(tot2 + 255) / 256, 256>>>(d_sub_a_, pre_conv3_b_, T2 * 32, C);

            int tot3 = T_enc * 16 * C;
            pk::k_dwconv2d_s2_nhwc<<<(tot3 + 255) / 256, 256>>>(
                d_sub_a_, T2, 32, pre_conv5_w_, pre_conv5_b_, d_sub_b_, T_enc, 16, C);
            gemm_f32_nt(T_enc * 16, C, C, d_sub_b_, pre_conv6_w_, d_sub_a_);
            pk::k_add_bias_relu<<<(tot3 + 255) / 256, 256>>>(d_sub_a_, pre_conv6_b_, T_enc * 16, C);

            pk::k_nhwc_to_tcf_bf16<<<(tot3 + 255) / 256, 256>>>(d_sub_a_, d_tcf_bf16_, T_enc, 16, C);
            gemm_bf16_nt_to_f32(T_enc, D, 4096, d_tcf_bf16_, pre_out_w_, d_x_);
            pk::k_add_bias_f32<<<((size_t)T_enc * D + 255) / 256, 256>>>(d_x_, pre_out_b_, T_enc, D);
        }
        if (!debug_dir.empty()) dump_f32(debug_dir + "/pre_encode.bin", d_x_, (size_t)T_enc * D);
        if (profile) CUDA_CHECK(cudaDeviceSynchronize());
        auto tp2 = std::chrono::steady_clock::now();

        // ---- Stage 3: RelPositionalEncoding + 24 FastConformer Layers ----
        pk::k_build_pos_emb_bf16<<<L, D / 2>>>(d_pos_bf16_, T_enc, D);

        const size_t n_td = (size_t)T_enc * D;
        const size_t n_ff = (size_t)T_enc * Dff;
        const size_t n_ld = (size_t)L * D;
        const float alpha1 = 1.0f, beta0 = 0.0f;
        const float inv_sqrt_dk = 1.0f / std::sqrt((float)Dk);

        for (int li = 0; li < cfg.n_layers; ++li) {
            const auto& ly = layers_[li];

            // 1) FFN1: x += 0.5 * W2(Swish(W1(LN(x))))
            pk::k_layernorm_to_bf16<<<T_enc, 256>>>(d_x_, ly.norm_ff1_w, ly.norm_ff1_b, d_ln_, T_enc, D);
            gemm_bf16_nt(T_enc, Dff, D, d_ln_, ly.ff1_w1, d_ff_);
            pk::k_swish_bf16<<<(n_ff + 255) / 256, 256>>>(d_ff_, n_ff);
            gemm_bf16_nt(T_enc, D, Dff, d_ff_, ly.ff1_w2, d_tmp_);
            pk::k_res_add_bf16<<<(n_td + 255) / 256, 256>>>(d_x_, d_tmp_, 0.5f, n_td);

            // 2) RelPos Multi-Head Self-Attention
            pk::k_layernorm_to_bf16<<<T_enc, 256>>>(d_x_, ly.norm_att_w, ly.norm_att_b, d_ln_, T_enc, D);
            gemm_bf16_nt(T_enc, D, D, d_ln_, ly.att_wq, d_q_);
            gemm_bf16_nt(T_enc, D, D, d_ln_, ly.att_wk, d_k_);
            gemm_bf16_nt(T_enc, D, D, d_ln_, ly.att_wv, d_v_);
            gemm_bf16_nt(L, D, D, d_pos_bf16_, ly.att_wp, d_p_);

            pk::k_split_qkv_heads<<<(n_td + 255) / 256, 256>>>(
                d_q_, d_k_, d_v_, ly.att_bu, ly.att_bv, d_qu_, d_qv_, d_kh_, d_vh_, T_enc, H, Dk);
            pk::k_split_p_heads<<<(n_ld + 255) / 256, 256>>>(d_p_, d_ph_, L, H, Dk);

            // AC[h] = q_u[h] @ K[h]^T -> [T_enc, T_enc] BF16 (FP32 accumulate)
            CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                T_enc, T_enc, Dk,
                &alpha1,
                d_kh_, CUDA_R_16BF, Dk, (long long)T_enc * Dk,
                d_qu_, CUDA_R_16BF, Dk, (long long)T_enc * Dk,
                &beta0,
                d_ac_, CUDA_R_16BF, T_enc, (long long)T_enc * T_enc,
                H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

            // BD[h] = q_v[h] @ P[h]^T -> [T_enc, L] BF16 (FP32 accumulate)
            CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                L, T_enc, Dk,
                &alpha1,
                d_ph_, CUDA_R_16BF, Dk, (long long)L * Dk,
                d_qv_, CUDA_R_16BF, Dk, (long long)T_enc * Dk,
                &beta0,
                d_bd_, CUDA_R_16BF, L, (long long)T_enc * L,
                H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

            // Fused zero-copy rel_shift + scale + softmax -> d_probs_ [H, T_enc, T_enc] BF16
            pk::k_relpos_softmax_bf16<<<H * T_enc, 256>>>(d_ac_, d_bd_, d_probs_, H, T_enc, inv_sqrt_dk);

            // O[h] = probs[h] @ V[h] -> [T_enc, Dk] BF16
            // Col-major: O^T[Dk, T_enc] = V^T[Dk, T_enc] @ probs^T[T_enc, T_enc]
            CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                cublas_, CUBLAS_OP_N, CUBLAS_OP_N,
                Dk, T_enc, T_enc,
                &alpha1,
                d_vh_, CUDA_R_16BF, Dk, (long long)T_enc * Dk,
                d_probs_, CUDA_R_16BF, T_enc, (long long)T_enc * T_enc,
                &beta0,
                d_attn_out_, CUDA_R_16BF, Dk, (long long)T_enc * Dk,
                H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

            pk::k_merge_heads_bf16<<<(n_td + 255) / 256, 256>>>(d_attn_out_, d_tmp_, T_enc, H, Dk);
            gemm_bf16_nt(T_enc, D, D, d_tmp_, ly.att_wo, d_ln_);
            pk::k_res_add_bf16<<<(n_td + 255) / 256, 256>>>(d_x_, d_ln_, 1.0f, n_td);

            // 3) Conformer Convolution Module
            pk::k_layernorm_to_bf16<<<T_enc, 256>>>(d_x_, ly.norm_conv_w, ly.norm_conv_b, d_ln_, T_enc, D);
            gemm_bf16_nt(T_enc, 2 * D, D, d_ln_, ly.conv_pw1, d_ff_);
            pk::k_glu_to_f32<<<(n_td + 255) / 256, 256>>>(d_ff_, d_conv_glu_, T_enc, D);
            pk::k_dwconv1d_k9_bn_swish_bf16<<<(n_td + 255) / 256, 256>>>(
                d_conv_glu_, ly.conv_dw, ly.conv_bn_s, ly.conv_bn_b, d_tmp_, T_enc, D);
            gemm_bf16_nt(T_enc, D, D, d_tmp_, ly.conv_pw2, d_ln_);
            pk::k_res_add_bf16<<<(n_td + 255) / 256, 256>>>(d_x_, d_ln_, 1.0f, n_td);

            // 4) FFN2: x += 0.5 * W2(Swish(W1(LN(x))))
            pk::k_layernorm_to_bf16<<<T_enc, 256>>>(d_x_, ly.norm_ff2_w, ly.norm_ff2_b, d_ln_, T_enc, D);
            gemm_bf16_nt(T_enc, Dff, D, d_ln_, ly.ff2_w1, d_ff_);
            pk::k_swish_bf16<<<(n_ff + 255) / 256, 256>>>(d_ff_, n_ff);
            gemm_bf16_nt(T_enc, D, Dff, d_ff_, ly.ff2_w2, d_tmp_);
            pk::k_res_add_bf16<<<(n_td + 255) / 256, 256>>>(d_x_, d_tmp_, 0.5f, n_td);

            // 5) Final LayerNorm
            pk::k_layernorm_f32_inplace<<<T_enc, 256>>>(d_x_, ly.norm_out_w, ly.norm_out_b, T_enc, D);

            if (li == 0 && !debug_dir.empty()) dump_f32(debug_dir + "/layer0.bin", d_x_, n_td);
        }
        if (!debug_dir.empty()) dump_f32(debug_dir + "/enc_out.bin", d_x_, n_td);
        if (profile) CUDA_CHECK(cudaDeviceSynchronize());
        auto tp3 = std::chrono::steady_clock::now();

        // ---- Stage 4: Pre-project all encoder frames into joint space [T_enc, 640] ----
        const int JH = cfg.joint_hidden;
        gemm_f32_nt(T_enc, JH, D, d_x_, joint_enc_w_, d_enc_proj_);
        pk::k_add_bias_f32<<<((size_t)T_enc * JH + 255) / 256, 256>>>(d_enc_proj_, joint_enc_b_, T_enc, JH);

        // ---- Stage 5: TDT Greedy Decode on GPU ----
        const int PH = cfg.pred_hidden;
        const int V_tok = cfg.vocab_size + 1;          // 8193 (0..8191 tokens, 8192 blank)
        const int n_dur = (int)cfg.durations.size();   // 5 ([0,1,2,3,4])
        const int V_tot = V_tok + n_dur;               // 8198
        const int warps_per_blk = 4;
        const int j_blocks = (V_tot + warps_per_blk - 1) / warps_per_blk;

        CUDA_CHECK(cudaMemset(d_h0_, 0, PH * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_c0_, 0, PH * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_h1_, 0, PH * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_c1_, 0, PH * sizeof(float)));
        // Initial SOS/blank prediction step (NeMo initializes RNNT decoder with blank_id)
        run_pred_step(cfg.blank_id);

        struct TokEmit { int id; int frame; int dur; };
        std::vector<TokEmit> emitted;
        emitted.reserve(512);

        int t = 0;
        int sym_on_frame = 0;
        int decode_steps = 0;
        const int max_sym_per_frame = 10;

        while (t < T_enc) {
            decode_steps++;
            const float* enc_t = d_enc_proj_ + (size_t)t * JH;
            pk::k_joint_add_relu<<<(JH + 255) / 256, 256>>>(enc_t, d_pred_proj_, d_joint_h_, JH);
            pk::k_joint_out_i8<<<j_blocks, warps_per_blk * 32>>>(
                d_joint_out_i8_, d_joint_out_sc_, joint_out_b_, d_joint_h_, d_logits_, V_tot, JH);
            pk::k_tdt_argmax<<<1, 256>>>(d_logits_, d_pair_, V_tok, n_dur);
            CUDA_CHECK(cudaMemcpy(h_pair_, d_pair_, 2 * sizeof(int), cudaMemcpyDeviceToHost));

            int tok = h_pair_[0];
            int dur_idx = h_pair_[1];
            int step = cfg.durations[dur_idx];

            if (tok != cfg.blank_id) {
                emitted.push_back({tok, t, step});
                run_pred_step(tok);
                if (step > 0) {
                    t += step;
                    sym_on_frame = 0;
                } else {
                    sym_on_frame++;
                    if (sym_on_frame >= max_sym_per_frame) {
                        t += 1;
                        sym_on_frame = 0;
                    }
                }
            } else {
                t += std::max(1, step);
                sym_on_frame = 0;
            }
        }

        if (profile) {
            auto tp4 = std::chrono::steady_clock::now();
            auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
            fprintf(stderr, "[profile] T_enc=%d  mel=%.1fms  sub=%.1fms  enc24=%.1fms  tdt=%.1fms (steps=%d, toks=%zu)  load=%.1fms (memcpy=%.1fms)\n",
                    T_enc, ms(tp0, tp1), ms(tp1, tp2), ms(tp2, tp3), ms(tp3, tp4), decode_steps, emitted.size(), load_ms_, memcpy_ms_);
        }

        // Convert SentencePiece tokens -> word timestamps (▁ = \xE2\x96\x81 starts a new word)
        std::vector<WordStamp> words;
        const double fsec = (double)cfg.frame_sec;
        for (size_t i = 0; i < emitted.size(); ++i) {
            const auto& e = emitted[i];
            if (e.id < 0 || e.id >= (int)vocab.size()) continue;
            const std::string& piece = vocab[e.id];
            // Skip special control tokens like <|...|> or <unk>
            if (piece.size() >= 3 && piece.front() == '<' && piece.back() == '>') continue;

            bool starts_word = (piece.size() >= 3 &&
                (unsigned char)piece[0] == 0xE2 &&
                (unsigned char)piece[1] == 0x96 &&
                (unsigned char)piece[2] == 0x81);
            std::string clean = starts_word ? piece.substr(3) : piece;
            if (clean.empty()) continue;

            double st = t_offset + e.frame * fsec;
            double en = t_offset + (e.frame + std::max(1, e.dur)) * fsec;
            if (starts_word || words.empty()) {
                words.push_back({clean, st, en});
            } else {
                words.back().word += clean;
                if (en > words.back().end) words.back().end = en;
            }
        }
        return words;
    }
};

static void print_json(const TranscribeResult& r, double load_ms) {
    printf("{\"text\":\"%s\",\"audio_sec\":%.3f,\"infer_ms\":%.2f,\"rtf\":%.1f,\"load_ms\":%.2f,\"words\":[",
           json_escape(r.text).c_str(), r.audio_sec, r.infer_ms,
           r.infer_ms > 0 ? (r.audio_sec * 1000.0 / r.infer_ms) : 0.0, load_ms);
    for (size_t i = 0; i < r.words.size(); ++i) {
        if (i > 0) putchar(',');
        printf("{\"word\":\"%s\",\"start\":%.2f,\"end\":%.2f}",
               json_escape(r.words[i].word).c_str(), r.words[i].start, r.words[i].end);
    }
    printf("]}\n");
    fflush(stdout);
}

static std::string default_model_path() {
    if (const char* env = std::getenv("PARAKEET_TURBO_MODEL")) {
        if (*env) return env;
    }
    const char* local = "weights/parakeet_tdt_0.6b_v3.ptb";
    if (access(local, R_OK) == 0) return local;
    if (const char* home = std::getenv("HOME")) {
        std::string p1 = std::string(home) + "/.local/share/parakeet-turbo/parakeet_tdt_0.6b_v3.ptb";
        if (access(p1.c_str(), R_OK) == 0) return p1;
        std::string p2 = std::string(home) + "/work/parakeet-turbo/weights/parakeet_tdt_0.6b_v3.ptb";
        if (access(p2.c_str(), R_OK) == 0) return p2;
    }
    return local;
}

int main(int argc, char** argv) {
    std::string model_path = default_model_path();
    std::string audio_path;
    std::string debug_dir;
    bool as_json = false;
    bool serve = false;
    bool profile = false;
    int warmup = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--dump-debug" && i + 1 < argc) debug_dir = argv[++i];
        else if (a == "--json") as_json = true;
        else if (a == "--serve") serve = true;
        else if (a == "--profile") profile = true;
        else if (a == "--warmup" && i + 1 < argc) warmup = std::atoi(argv[++i]);
        else if (a == "-h" || a == "--help") {
            fprintf(stderr, "Usage: parakeet-turbo <audio.wav> [--model path.ptb] [--json] [--serve] [--warmup N]\n");
            return 0;
        } else {
            audio_path = a;
        }
    }

    try {
        ParakeetEngine eng(model_path);
        eng.profile = profile;

        if (serve) {
            fprintf(stderr, "PARAKEET_TURBO_READY load_ms=%.1f\n", eng.load_ms());
            fflush(stderr);
            std::string line;
            while (std::getline(std::cin, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) line.pop_back();
                if (line.empty()) continue;
                try {
                    auto samples = wavio::load_wav_16k_mono(line);
                    auto res = eng.transcribe(samples);
                    print_json(res, eng.load_ms());
                } catch (const std::exception& ex) {
                    printf("{\"error\":\"%s\"}\n", json_escape(ex.what()).c_str());
                    fflush(stdout);
                }
            }
            return 0;
        }

        if (audio_path.empty()) {
            fprintf(stderr, "Error: specify an audio file or --serve\n");
            return 1;
        }

        auto t_wav0 = std::chrono::steady_clock::now();
        auto samples = wavio::load_wav_16k_mono(audio_path);
        double wav_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_wav0).count();

        for (int w = 0; w < warmup; ++w) (void)eng.transcribe(samples);
        auto res = eng.transcribe(samples, debug_dir);

        if (as_json) {
            print_json(res, eng.load_ms());
        } else {
            fprintf(stderr, "[parakeet-turbo] load=%.1fms  wav=%.1fms  infer=%.1fms  (%.2fs audio = %.0fx RT!)  words=%zu\n",
                    eng.load_ms(), wav_ms, res.infer_ms, res.audio_sec,
                    res.infer_ms > 0 ? (res.audio_sec * 1000.0 / res.infer_ms) : 0.0,
                    res.words.size());
            printf("%s\n", res.text.c_str());
        }
    } catch (const std::exception& ex) {
        fprintf(stderr, "FATAL: %s\n", ex.what());
        return 1;
    }
    return 0;
}
