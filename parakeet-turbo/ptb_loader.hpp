#pragma once
// Zero-dependency mmap loader for Parakeet-Turbo binary weight files (.ptb)

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace ptb {

struct TensorInfo {
    std::string name;
    std::string dtype; // "f32" | "bf16"
    std::vector<int> shape;
    uint64_t offset = 0;
    uint64_t nbytes = 0;
};

struct ModelConfig {
    int sample_rate = 16000;
    int n_fft = 512;
    int win_length = 400;
    int hop_length = 160;
    int n_mels = 128;
    float preemph = 0.97f;
    float log_zero_guard = 5.960464477539063e-8f;
    int subsampling_factor = 8;
    int conv_channels = 256;
    int n_layers = 24;
    int d_model = 1024;
    int d_ff = 4096;
    int n_heads = 8;
    int conv_kernel = 9;
    int pred_hidden = 640;
    int pred_layers = 2;
    int joint_hidden = 640;
    int vocab_size = 8192;
    int blank_id = 8192;
    std::vector<int> durations = {0, 1, 2, 3, 4};
    float frame_sec = 0.08f;
};

// Tiny recursive-descent JSON reader just for the trusted .ptb header
struct JsonParser {
    const char* s;
    size_t n;
    size_t i = 0;

    void skip_ws() {
        while (i < n && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
    }
    char peek() { skip_ws(); return i < n ? s[i] : '\0'; }
    void expect(char c) {
        skip_ws();
        if (i >= n || s[i] != c) throw std::runtime_error(std::string("JSON expected ") + c);
        ++i;
    }
    std::string parse_string() {
        expect('"');
        std::string out;
        while (i < n && s[i] != '"') {
            if (s[i] == '\\') {
                ++i;
                if (i >= n) break;
                char c = s[i++];
                if (c == '"' || c == '\\' || c == '/') out.push_back(c);
                else if (c == 'n') out.push_back('\n');
                else if (c == 'r') out.push_back('\r');
                else if (c == 't') out.push_back('\t');
                else if (c == 'b') out.push_back('\b');
                else if (c == 'f') out.push_back('\f');
                else if (c == 'u' && i + 4 <= n) {
                    unsigned cp = 0;
                    for (int k = 0; k < 4; ++k) {
                        char h = s[i++];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= (h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= (h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= (h - 'A' + 10);
                    }
                    if (cp < 0x80) {
                        out.push_back((char)cp);
                    } else if (cp < 0x800) {
                        out.push_back((char)(0xC0 | (cp >> 6)));
                        out.push_back((char)(0x80 | (cp & 0x3F)));
                    } else {
                        out.push_back((char)(0xE0 | (cp >> 12)));
                        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back((char)(0x80 | (cp & 0x3F)));
                    }
                }
            } else {
                out.push_back(s[i++]);
            }
        }
        expect('"');
        return out;
    }
    double parse_number() {
        skip_ws();
        char* endp = nullptr;
        double v = std::strtod(s + i, &endp);
        if (endp == s + i) throw std::runtime_error("JSON bad number");
        i = (size_t)(endp - s);
        return v;
    }
    void skip_value() {
        char c = peek();
        if (c == '"') { parse_string(); }
        else if (c == '{') {
            expect('{');
            if (peek() != '}') {
                while (true) {
                    parse_string(); expect(':'); skip_value();
                    if (peek() == ',') { expect(','); continue; }
                    break;
                }
            }
            expect('}');
        } else if (c == '[') {
            expect('[');
            if (peek() != ']') {
                while (true) {
                    skip_value();
                    if (peek() == ',') { expect(','); continue; }
                    break;
                }
            }
            expect(']');
        } else if (c == 't') { i += 4; }
        else if (c == 'f') { i += 5; }
        else if (c == 'n') { i += 4; }
        else { parse_number(); }
    }
    std::vector<int> parse_int_array() {
        std::vector<int> out;
        expect('[');
        if (peek() != ']') {
            while (true) {
                out.push_back((int)parse_number());
                if (peek() == ',') { expect(','); continue; }
                break;
            }
        }
        expect(']');
        return out;
    }
    std::vector<std::string> parse_str_array() {
        std::vector<std::string> out;
        expect('[');
        if (peek() != ']') {
            while (true) {
                out.push_back(parse_string());
                if (peek() == ',') { expect(','); continue; }
                break;
            }
        }
        expect(']');
        return out;
    }
};

class PtbFile {
public:
    ModelConfig cfg;
    std::vector<std::string> vocab;
    std::unordered_map<std::string, TensorInfo> tensors;
    uint64_t data_start = 0;

    PtbFile() = default;
    ~PtbFile() { close(); }
    PtbFile(const PtbFile&) = delete;
    PtbFile& operator=(const PtbFile&) = delete;

    void open(const std::string& path) {
        close();
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("Cannot open weight file: " + path);
        struct stat st{};
        if (fstat(fd_, &st) != 0) throw std::runtime_error("fstat failed: " + path);
        size_ = (size_t)st.st_size;
        map_ = (const uint8_t*)mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (map_ == MAP_FAILED) { map_ = nullptr; throw std::runtime_error("mmap failed: " + path); }
        madvise((void*)map_, size_, MADV_SEQUENTIAL);

        if (size_ < 16 || std::memcmp(map_, "PKTB", 4) != 0)
            throw std::runtime_error("Invalid PKTB magic in " + path);
        uint32_t ver = 0; uint64_t hlen = 0;
        std::memcpy(&ver, map_ + 4, 4);
        std::memcpy(&hlen, map_ + 8, 8);
        if (ver != 1 || 16 + hlen > size_)
            throw std::runtime_error("Invalid PKTB header in " + path);
        data_start = ((16 + hlen) + 63ULL) & ~63ULL;

        JsonParser jp{(const char*)(map_ + 16), (size_t)hlen, 0};
        jp.expect('{');
        while (jp.peek() != '}') {
            std::string key = jp.parse_string();
            jp.expect(':');
            if (key == "config") {
                jp.expect('{');
                while (jp.peek() != '}') {
                    std::string ck = jp.parse_string();
                    jp.expect(':');
                    if (ck == "sample_rate") cfg.sample_rate = (int)jp.parse_number();
                    else if (ck == "n_fft") cfg.n_fft = (int)jp.parse_number();
                    else if (ck == "win_length") cfg.win_length = (int)jp.parse_number();
                    else if (ck == "hop_length") cfg.hop_length = (int)jp.parse_number();
                    else if (ck == "n_mels") cfg.n_mels = (int)jp.parse_number();
                    else if (ck == "preemph") cfg.preemph = (float)jp.parse_number();
                    else if (ck == "log_zero_guard") cfg.log_zero_guard = (float)jp.parse_number();
                    else if (ck == "subsampling_factor") cfg.subsampling_factor = (int)jp.parse_number();
                    else if (ck == "conv_channels") cfg.conv_channels = (int)jp.parse_number();
                    else if (ck == "n_layers") cfg.n_layers = (int)jp.parse_number();
                    else if (ck == "d_model") cfg.d_model = (int)jp.parse_number();
                    else if (ck == "d_ff") cfg.d_ff = (int)jp.parse_number();
                    else if (ck == "n_heads") cfg.n_heads = (int)jp.parse_number();
                    else if (ck == "conv_kernel") cfg.conv_kernel = (int)jp.parse_number();
                    else if (ck == "pred_hidden") cfg.pred_hidden = (int)jp.parse_number();
                    else if (ck == "pred_layers") cfg.pred_layers = (int)jp.parse_number();
                    else if (ck == "joint_hidden") cfg.joint_hidden = (int)jp.parse_number();
                    else if (ck == "vocab_size") cfg.vocab_size = (int)jp.parse_number();
                    else if (ck == "blank_id") cfg.blank_id = (int)jp.parse_number();
                    else if (ck == "frame_sec") cfg.frame_sec = (float)jp.parse_number();
                    else if (ck == "durations") cfg.durations = jp.parse_int_array();
                    else jp.skip_value();
                    if (jp.peek() == ',') jp.expect(',');
                }
                jp.expect('}');
            } else if (key == "vocab") {
                vocab = jp.parse_str_array();
            } else if (key == "tensors") {
                jp.expect('[');
                while (jp.peek() != ']') {
                    TensorInfo ti;
                    jp.expect('{');
                    while (jp.peek() != '}') {
                        std::string tk = jp.parse_string();
                        jp.expect(':');
                        if (tk == "name") ti.name = jp.parse_string();
                        else if (tk == "dtype") ti.dtype = jp.parse_string();
                        else if (tk == "shape") ti.shape = jp.parse_int_array();
                        else if (tk == "offset") ti.offset = (uint64_t)jp.parse_number();
                        else if (tk == "nbytes") ti.nbytes = (uint64_t)jp.parse_number();
                        else jp.skip_value();
                        if (jp.peek() == ',') jp.expect(',');
                    }
                    jp.expect('}');
                    tensors[ti.name] = ti;
                    if (jp.peek() == ',') jp.expect(',');
                }
                jp.expect(']');
            } else {
                jp.skip_value();
            }
            if (jp.peek() == ',') jp.expect(',');
        }
        jp.expect('}');
    }

    const uint8_t* data_ptr() const { return map_ + data_start; }
    size_t data_nbytes() const { return size_ - data_start; }

    const TensorInfo& get(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Missing tensor: " + name);
        return it->second;
    }

    void close() {
        if (map_) { munmap((void*)map_, size_); map_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
        size_ = 0;
    }

private:
    int fd_ = -1;
    size_t size_ = 0;
    const uint8_t* map_ = nullptr;
};

} // namespace ptb
