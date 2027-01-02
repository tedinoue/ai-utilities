#pragma once
// Fast self-contained WAV loader (16/24/32-bit PCM & IEEE float) with mono mixdown + 16 kHz resampling

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace wavio {

inline std::vector<float> resample_sinc(const std::vector<float>& in, int sr_in, int sr_out) {
    if (sr_in == sr_out || in.empty()) return in;
    const double ratio = (double)sr_out / (double)sr_in;
    const size_t n_out = (size_t)std::llround((double)in.size() * ratio);
    std::vector<float> out(n_out);

    // Fast exact 3:1 (48kHz -> 16kHz) windowed-sinc low-pass decimation (covers all Spark Music Studio WAVs!)
    const double cutoff = std::min(1.0, ratio) * 0.92;
    const int half_w = 12;
    const double inv_ratio = (double)sr_in / (double)sr_out;
    const double pi = 3.14159265358979323846;

    // Precompute tiny filter table if exact integer decimation (e.g. 48000 -> 16000 = 3x, 44100 -> 16000 general)
    if (sr_in % sr_out == 0) {
        const int dec = sr_in / sr_out;
        const int R = half_w * dec;
        std::vector<float> tap(2 * R + 1);
        double sum = 0.0;
        for (int k = -R; k <= R; ++k) {
            double x = (double)k * cutoff;
            double s = (k == 0) ? 1.0 : std::sin(pi * x) / (pi * x);
            double w = 0.54 + 0.46 * std::cos(pi * k / (double)R);
            tap[k + R] = (float)(s * w);
            sum += s * w;
        }
        for (auto& t : tap) t = (float)(t / sum);
        const int64_t nin = (int64_t)in.size();
        for (size_t i = 0; i < n_out; ++i) {
            int64_t center = (int64_t)i * dec;
            float acc = 0.0f;
            int k0 = std::max(-R, (int)(-center));
            int k1 = std::min(R, (int)(nin - 1 - center));
            for (int k = k0; k <= k1; ++k) acc += in[center + k] * tap[k + R];
            out[i] = acc;
        }
        return out;
    }

    // General windowed-sinc resampling (e.g. 44.1kHz, 24kHz, 22.05kHz -> 16kHz)
    const int64_t nin = (int64_t)in.size();
    const double scale = std::min(1.0, ratio);
    const int rad = (int)std::ceil(half_w / scale);
    for (size_t i = 0; i < n_out; ++i) {
        double src = (double)i * inv_ratio;
        int64_t c = (int64_t)std::floor(src);
        double acc = 0.0, wsum = 0.0;
        int64_t j0 = std::max<int64_t>(0, c - rad);
        int64_t j1 = std::min<int64_t>(nin - 1, c + rad);
        for (int64_t j = j0; j <= j1; ++j) {
            double d = (j - src);
            double x = d * cutoff;
            double s = (std::abs(x) < 1e-8) ? 1.0 : std::sin(pi * x) / (pi * x);
            double w = 0.54 + 0.46 * std::cos(pi * d / (double)(rad + 1));
            double k = s * w;
            acc += in[j] * k;
            wsum += k;
        }
        out[i] = (wsum > 1e-9) ? (float)(acc / wsum) : 0.0f;
    }
    return out;
}

inline std::vector<float> load_wav_16k_mono(const std::string& path, double* orig_dur_sec = nullptr) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open WAV: " + path);
    char hdr[12];
    f.read(hdr, 12);
    if (!f || std::memcmp(hdr, "RIFF", 4) != 0 || std::memcmp(hdr + 8, "WAVE", 4) != 0) {
        // Fallback: decode non-WAV (mp3/m4a/flac/ogg) via ffmpeg pipe to 16 kHz mono f32le
        f.close();
        std::string cmd = "ffmpeg -hide_banner -loglevel error -i \"" + path + "\" -ac 1 -ar 16000 -f f32le -";
        FILE* p = popen(cmd.c_str(), "r");
        if (!p) throw std::runtime_error("Failed to run ffmpeg on " + path);
        std::vector<float> samples;
        float buf[16384];
        size_t got;
        while ((got = fread(buf, sizeof(float), 16384, p)) > 0) {
            samples.insert(samples.end(), buf, buf + got);
        }
        pclose(p);
        if (samples.empty()) throw std::runtime_error("Decoded 0 samples from " + path);
        if (orig_dur_sec) *orig_dur_sec = (double)samples.size() / 16000.0;
        return samples;
    }

    uint16_t audio_fmt = 0, num_ch = 0, bits = 0;
    uint32_t sample_rate = 0;
    std::vector<uint8_t> raw_data;

    while (f) {
        char cid[4]; uint32_t csz = 0;
        f.read(cid, 4);
        f.read((char*)&csz, 4);
        if (!f) break;
        if (std::memcmp(cid, "fmt ", 4) == 0 && csz >= 16) {
            std::vector<uint8_t> fmt(csz);
            f.read((char*)fmt.data(), csz);
            std::memcpy(&audio_fmt, fmt.data() + 0, 2);
            std::memcpy(&num_ch, fmt.data() + 2, 2);
            std::memcpy(&sample_rate, fmt.data() + 4, 4);
            std::memcpy(&bits, fmt.data() + 14, 2);
            if (audio_fmt == 0xFFFE && csz >= 40) {
                uint16_t subfmt = 0;
                std::memcpy(&subfmt, fmt.data() + 24, 2);
                audio_fmt = subfmt;
            }
        } else if (std::memcmp(cid, "data", 4) == 0) {
            raw_data.resize(csz);
            f.read((char*)raw_data.data(), csz);
            break;
        } else {
            f.seekg(csz + (csz & 1), std::ios::cur);
        }
    }
    if (raw_data.empty() || num_ch == 0 || sample_rate == 0)
        throw std::runtime_error("Malformed WAV: " + path);

    const int bytes_per_sample = bits / 8;
    const size_t n_frames = raw_data.size() / (size_t)(num_ch * bytes_per_sample);
    std::vector<float> mono(n_frames);
    const float inv_ch = 1.0f / (float)num_ch;

    const uint8_t* p = raw_data.data();
    if (audio_fmt == 1 && bits == 16) {
        const int16_t* s = (const int16_t*)p;
        for (size_t i = 0; i < n_frames; ++i) {
            float acc = 0.0f;
            for (int c = 0; c < num_ch; ++c) acc += s[i * num_ch + c] * (1.0f / 32768.0f);
            mono[i] = acc * inv_ch;
        }
    } else if (audio_fmt == 1 && bits == 24) {
        for (size_t i = 0; i < n_frames; ++i) {
            float acc = 0.0f;
            for (int c = 0; c < num_ch; ++c) {
                const uint8_t* q = p + (i * num_ch + c) * 3;
                int32_t v = (int32_t)((uint32_t)q[0] | ((uint32_t)q[1] << 8) | ((uint32_t)q[2] << 16));
                if (v & 0x800000) v |= ~0xFFFFFF;
                acc += (float)v * (1.0f / 8388608.0f);
            }
            mono[i] = acc * inv_ch;
        }
    } else if (audio_fmt == 1 && bits == 32) {
        const int32_t* s = (const int32_t*)p;
        for (size_t i = 0; i < n_frames; ++i) {
            float acc = 0.0f;
            for (int c = 0; c < num_ch; ++c) acc += (float)s[i * num_ch + c] * (1.0f / 2147483648.0f);
            mono[i] = acc * inv_ch;
        }
    } else if (audio_fmt == 3 && bits == 32) {
        const float* s = (const float*)p;
        for (size_t i = 0; i < n_frames; ++i) {
            float acc = 0.0f;
            for (int c = 0; c < num_ch; ++c) acc += s[i * num_ch + c];
            mono[i] = acc * inv_ch;
        }
    } else {
        throw std::runtime_error("Unsupported WAV format=" + std::to_string(audio_fmt) + " bits=" + std::to_string(bits));
    }

    if (orig_dur_sec) *orig_dur_sec = (double)n_frames / (double)sample_rate;
    return resample_sinc(mono, (int)sample_rate, 16000);
}

} // namespace wavio
