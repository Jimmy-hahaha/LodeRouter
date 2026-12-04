#pragma once

// ───────── Vela 3.1 裁判：ONNX encoder + DecisionEncoder 的 C++ 读取头 ─────────
// 只有 encoder 走 ONNX；w_o / w_q / w_p / cls_mlp / norm 从 model.safetensors
// 里按需读取（只读需要的几个张量，不会把 585MB 全载入内存）。
// 评分题固定为 5 档复杂度，按概率求 0–100 的期望值，作为连续复杂度分数。

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "../include/json/json.hpp"
#include "config.h"
#include "download.h"
#include "judge_types.h"
#include "log.h"
#include "vela_tokenizer.h"

namespace lode_vela_judge {

namespace fs = std::filesystem;
using json = nlohmann::json;

inline constexpr const char* kRepo = "vllm-sr/vela3.1-pico-150m";
inline constexpr const char* kModelDirName = "vela3.1-pico-150m";
inline constexpr const char* kOnnxRel = "onnx/encoder_q8_xdown.onnx";

struct ComplexityOption {
    const char* name;
    const char* description;
    int value;
};

// 选项描述沿用 “写代码 / 解数学题 / 做架构” 的参照系，比裸标签稳定。
inline const std::array<ComplexityOption, 5>& complexity_options() {
    static const std::array<ComplexityOption, 5> opts = {{
        {"trivial", "chitchat or a one-line lookup", 0},
        {"simple", "explain a concept or rewrite a sentence", 25},
        {"moderate", "solve a math problem or write a short function", 50},
        {"complex", "debug production code, design a service, or prove a theorem", 75},
        {"expert", "architect a distributed system, refactor a large codebase, or do novel research", 100},
    }};
    return opts;
}

inline constexpr const char* kComplexityQuestion = "How complex is this request?";

// ───────── safetensors：读 header，按名字取 float32 张量 ─────────
struct SafeTensors {
    struct Entry {
        std::string dtype;
        std::vector<int64_t> shape;
        std::uint64_t begin = 0;
        std::uint64_t end = 0;
    };

    fs::path file;
    std::uint64_t data_start = 0;
    std::unordered_map<std::string, Entry> entries;

    bool open(const fs::path& path) {
        file = path;
        std::ifstream in(path, std::ios::binary);
        if (!in) return false;
        char len_buf[8];
        in.read(len_buf, 8);
        if (in.gcount() != 8) return false;
        std::uint64_t header_len = 0;
        for (int i = 0; i < 8; ++i) {
            header_len |= static_cast<std::uint64_t>(static_cast<unsigned char>(len_buf[i])) << (8 * i);
        }
        if (header_len == 0 || header_len > 64ull * 1024 * 1024) return false;
        std::string header(header_len, '\0');
        in.read(header.data(), static_cast<std::streamsize>(header_len));
        if (!in) return false;
        data_start = 8 + header_len;
        try {
            json j = json::parse(header);
            for (auto it = j.begin(); it != j.end(); ++it) {
                if (it.key() == "__metadata__" || !it.value().is_object()) continue;
                Entry e;
                e.dtype = it.value().value("dtype", "");
                if (it.value().contains("shape")) {
                    for (const auto& d : it.value()["shape"]) e.shape.push_back(d.get<int64_t>());
                }
                if (it.value().contains("data_offsets") && it.value()["data_offsets"].size() == 2) {
                    e.begin = it.value()["data_offsets"][0].get<std::uint64_t>();
                    e.end = it.value()["data_offsets"][1].get<std::uint64_t>();
                }
                entries[it.key()] = std::move(e);
            }
        } catch (const std::exception&) {
            return false;
        }
        return true;
    }

    std::vector<float> get_f32(const std::string& name) const {
        auto it = entries.find(name);
        if (it == entries.end()) throw std::runtime_error("vela: tensor missing: " + name);
        const Entry& e = it->second;
        if (e.dtype != "F32") throw std::runtime_error("vela: tensor " + name + " is " + e.dtype);
        const std::uint64_t bytes = e.end - e.begin;
        if (bytes % 4 != 0) throw std::runtime_error("vela: tensor " + name + " is not float32");
        std::ifstream in(file, std::ios::binary);
        if (!in) throw std::runtime_error("vela: cannot open " + file.string());
        in.seekg(static_cast<std::streamoff>(data_start + e.begin));
        std::vector<float> out(static_cast<std::size_t>(bytes / 4));
        in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(bytes));
        if (!in) throw std::runtime_error("vela: short read for tensor " + name);
        return out;
    }
};

struct Head {
    int hidden = 768;
    int proj = 256;
    std::vector<float> norm_w, norm_b;
    std::vector<float> w_o, w_o_b;
    std::vector<float> w_q, w_q_b;
    std::vector<float> w_p, w_p_b;
    std::vector<float> mlp_w, mlp_b;
    std::vector<float> mlp_out_w, mlp_out_b;
    float tau = 0.0515f;
    std::array<std::int32_t, 8> markers{};  // [Q] [O] [ABS] [SEP_SCHEMA] [SEG_user] [SEG_answer] [E] [SEG_context]
    int bos = 0;
    int eos = 0;
    int max_len = 32768;

    void load(const fs::path& dir) {
        json cfg = cfg::loadJson(dir / "config.json");
        const auto& dec = cfg.at("decision");
        hidden = cfg.value("hidden_size", 768);
        proj = dec.value("proj_dim", 256);
        tau = static_cast<float>(dec.value("tau", 0.051511768251657486));
        max_len = dec.value("max_len", 32768);
        const auto& mk = dec.at("marker_ids");
        markers = {
            mk.at("[Q]").get<std::int32_t>(),
            mk.at("[O]").get<std::int32_t>(),
            mk.at("[ABS]").get<std::int32_t>(),
            mk.at("[SEP_SCHEMA]").get<std::int32_t>(),
            mk.at("[SEG_user]").get<std::int32_t>(),
            mk.at("[SEG_answer]").get<std::int32_t>(),
            mk.at("[E]").get<std::int32_t>(),
            mk.at("[SEG_context]").get<std::int32_t>(),
        };
        bos = cfg.value("bos_token_id", 0);
        eos = cfg.value("eos_token_id", 0);

        SafeTensors st;
        if (!st.open(dir / "model.safetensors")) {
            throw std::runtime_error("vela: cannot read model.safetensors");
        }
        norm_w = st.get_f32("norm.weight");
        norm_b = st.get_f32("norm.bias");
        w_o = st.get_f32("w_o.weight");
        w_o_b = st.get_f32("w_o.bias");
        w_q = st.get_f32("w_q.weight");
        w_q_b = st.get_f32("w_q.bias");
        w_p = st.get_f32("w_p.weight");
        w_p_b = st.get_f32("w_p.bias");
        mlp_w = st.get_f32("cls_mlp.0.weight");
        mlp_b = st.get_f32("cls_mlp.0.bias");
        mlp_out_w = st.get_f32("cls_mlp.3.weight");
        mlp_out_b = st.get_f32("cls_mlp.3.bias");
        if (st.entries.contains("log_tau")) {
            const auto lt = st.get_f32("log_tau");
            if (!lt.empty()) tau = std::exp(lt[0]);
        }
        if (static_cast<int>(norm_w.size()) != hidden || static_cast<int>(w_o.size()) != proj * hidden ||
            static_cast<int>(mlp_w.size()) != 2 * hidden * hidden) {
            throw std::runtime_error("vela: unexpected head tensor shapes");
        }
    }
};

inline void layer_norm(const std::vector<float>& x, const std::vector<float>& gamma,
                       const std::vector<float>& beta, std::vector<float>& out) {
    const std::size_t n = x.size();
    out.resize(n);
    double mean = 0.0;
    for (float v : x) mean += v;
    mean /= static_cast<double>(n);
    double var = 0.0;
    for (float v : x) var += (v - mean) * (v - mean);
    var /= static_cast<double>(n);
    const double denom = std::sqrt(var + 1e-5);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = static_cast<float>(((x[i] - mean) / denom) * gamma[i] + beta[i]);
    }
}

inline void normalize_inplace(std::vector<float>& v) {
    double sum = 0.0;
    for (float x : v) sum += static_cast<double>(x) * x;
    if (sum <= 1e-24) return;
    const float inv = static_cast<float>(1.0 / std::sqrt(sum));
    for (float& x : v) x *= inv;
}

inline void linear(const std::vector<float>& w, const std::vector<float>& b,
                   const std::vector<float>& x, std::vector<float>& out) {
    const std::size_t rows = b.size();
    const std::size_t cols = x.size();
    out.resize(rows);
    for (std::size_t r = 0; r < rows; ++r) {
        double acc = b[r];
        const float* row = w.data() + r * cols;
        for (std::size_t c = 0; c < cols; ++c) acc += static_cast<double>(row[c]) * x[c];
        out[r] = static_cast<float>(acc);
    }
}

// ───────── 运行时：一个 ONNX session + 词表 + 头权重 ─────────
struct Runtime {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "loderouter-vela"};
    Ort::SessionOptions options;
    Ort::Session session{nullptr};
    Ort::MemoryInfo memory{nullptr};
    lode_vela::VelaTokenizer tokenizer;
    Head head;
    std::vector<std::string> input_names;
    std::vector<std::string> output_names;
    std::mutex mutex;
    fs::path dir;

    explicit Runtime(const fs::path& model_dir) : tokenizer(lode_vela::VelaTokenizer::load((model_dir / "tokenizer.json").string())),
                                                 memory(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)),
                                                 dir(model_dir) {
        options.SetIntraOpNumThreads(4);
        options.SetInterOpNumThreads(1);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        const std::string onnx = (model_dir / kOnnxRel).string();
        session = Ort::Session(env, onnx.c_str(), options);
        head.load(model_dir);

        Ort::AllocatorWithDefaultOptions alloc;
        for (std::size_t i = 0; i < session.GetInputCount(); ++i) {
            input_names.emplace_back(session.GetInputNameAllocated(i, alloc).get());
        }
        for (std::size_t i = 0; i < session.GetOutputCount(); ++i) {
            output_names.emplace_back(session.GetOutputNameAllocated(i, alloc).get());
        }
        log_info("vela judge: inputs=" + join(input_names) + " outputs=" + join(output_names));
    }

    static std::string join(const std::vector<std::string>& names) {
        std::string out;
        for (const auto& n : names) {
            if (!out.empty()) out += ",";
            out += n;
        }
        return out;
    }

    struct Encoded {
        std::vector<std::int64_t> ids;
        std::vector<std::size_t> opt_pos;
    };

    Encoded encode(const std::string& state) const {
        Encoded e;
        e.ids.push_back(head.bos);
        e.ids.push_back(head.markers[0]);  // [Q]
        const auto q_ids = tokenizer.encode(kComplexityQuestion);
        e.ids.insert(e.ids.end(), q_ids.begin(), q_ids.end());
        for (const auto& opt : complexity_options()) {
            e.opt_pos.push_back(e.ids.size());
            e.ids.push_back(head.markers[1]);  // [O]
            const std::string block = std::string(opt.name) + ": " + opt.description;
            const auto ids = tokenizer.encode(block);
            e.ids.insert(e.ids.end(), ids.begin(), ids.end());
        }
        e.ids.push_back(head.markers[3]);  // [SEP_SCHEMA]
        e.ids.push_back(head.markers[4]);  // [SEG_user]
        const auto s_ids = tokenizer.encode(state);
        e.ids.insert(e.ids.end(), s_ids.begin(), s_ids.end());
        e.ids.push_back(head.eos);
        return e;
    }

    std::vector<float> run_encoder(const std::vector<std::int64_t>& ids) {
        const std::int64_t seq = static_cast<std::int64_t>(ids.size());
        std::vector<std::int64_t> mask(ids.size(), 1);
        std::array<std::int64_t, 2> shape{1, seq};

        std::vector<Ort::Value> inputs;
        std::vector<const char*> names;
        for (const auto& name : input_names) {
            if (name.find("attention_mask") != std::string::npos) {
                inputs.push_back(Ort::Value::CreateTensor<std::int64_t>(
                    memory, mask.data(), mask.size(), shape.data(), shape.size()));
            } else if (name.find("input_ids") != std::string::npos) {
                inputs.push_back(Ort::Value::CreateTensor<std::int64_t>(
                    memory, const_cast<std::int64_t*>(ids.data()), ids.size(), shape.data(),
                    shape.size()));
            } else {
                throw std::runtime_error("vela: unsupported input " + name);
            }
            names.push_back(name.c_str());
        }
        std::vector<const char*> out_names;
        for (const auto& n : output_names) out_names.push_back(n.c_str());

        auto outputs = session.Run(Ort::RunOptions{nullptr}, names.data(), inputs.data(),
                                   inputs.size(), out_names.data(), out_names.size());
        auto info = outputs[0].GetTensorTypeAndShapeInfo();
        auto out_shape = info.GetShape();
        if (out_shape.size() != 3 || out_shape[0] != 1) {
            throw std::runtime_error("vela: unexpected encoder output shape");
        }
        const std::size_t count = static_cast<std::size_t>(out_shape[1] * out_shape[2]);
        const float* data = outputs[0].GetTensorData<float>();
        return std::vector<float>(data, data + count);
    }

    JudgeOutcome ask(const std::string& state, double confidence_threshold) {
        std::lock_guard<std::mutex> lock(mutex);
        Encoded e = encode(state);
        if (static_cast<int>(e.ids.size()) > head.max_len) {
            return {Level::Middle, JudgeReason::JudgeFailed, 0.0f, "vela input too long",
                    -1.0f};
        }
        const int seq = static_cast<int>(e.ids.size());
        const int hidden = head.hidden;
        const std::vector<float> H = run_encoder(e.ids);

        auto row = [&](int pos) {
            std::vector<float> out(hidden);
            std::memcpy(out.data(), H.data() + static_cast<std::size_t>(pos) * hidden,
                        sizeof(float) * hidden);
            return out;
        };

        std::vector<float> normed;
        layer_norm(row(1), head.norm_w, head.norm_b, normed);  // [Q]
        std::vector<float> uq;
        linear(head.w_q, head.w_q_b, normed, uq);

        // [SEP_SCHEMA] 在最后一个 option 之后；pool 从 [SEG_user] 开始（与 Python 的 ps 一致）。
        int sep = -1;
        for (int i = static_cast<int>(e.ids.size()) - 1; i >= 0; --i) {
            if (e.ids[static_cast<std::size_t>(i)] == head.markers[3]) { sep = i; break; }
        }
        const int pool_start = sep + 1;

        std::vector<float> pooled(hidden, 0.0f);
        int count = 0;
        for (int i = pool_start; i < seq - 1; ++i) {  // 不含 EOS
            const float* h = H.data() + static_cast<std::size_t>(i) * hidden;
            for (int d = 0; d < hidden; ++d) pooled[d] += h[d];
            ++count;
        }
        if (count > 0) {
            for (float& v : pooled) v /= static_cast<float>(count);
        }
        std::vector<float> pooled_norm;
        layer_norm(pooled, head.norm_w, head.norm_b, pooled_norm);
        std::vector<float> v;
        linear(head.w_p, head.w_p_b, pooled_norm, v);
        normalize_inplace(v);

        std::vector<float> logits;
        for (std::size_t pi = 0; pi < e.opt_pos.size(); ++pi) {
            const int pos = static_cast<int>(e.opt_pos[pi]);
            const std::vector<float> hpos = row(pos);
            std::vector<float> hn;
            layer_norm(hpos, head.norm_w, head.norm_b, hn);
            std::vector<float> u;
            linear(head.w_o, head.w_o_b, hn, u);
            for (std::size_t d = 0; d < u.size(); ++d) u[d] += uq[d];
            normalize_inplace(u);
            double dot = 0.0;
            for (std::size_t d = 0; d < u.size(); ++d) dot += static_cast<double>(u[d]) * v[d];
            const float cos_logit = static_cast<float>(dot / head.tau);

            std::vector<float> hidden_mlp(2 * hidden);
            for (int r = 0; r < 2 * hidden; ++r) {
                double acc = head.mlp_b[static_cast<std::size_t>(r)];
                const float* wrow = head.mlp_w.data() + static_cast<std::size_t>(r) * hidden;
                for (int d = 0; d < hidden; ++d) {
                    acc += static_cast<double>(wrow[d]) * hpos[static_cast<std::size_t>(d)];
                }
                hidden_mlp[static_cast<std::size_t>(r)] = static_cast<float>(acc);
            }
            for (float& x : hidden_mlp) x = std::max(0.0f, x);
            double mlp = head.mlp_out_b[0];
            for (int d = 0; d < 2 * hidden; ++d) {
                mlp += static_cast<double>(head.mlp_out_w[static_cast<std::size_t>(d)]) *
                       hidden_mlp[static_cast<std::size_t>(d)];
            }
            logits.push_back(cos_logit + static_cast<float>(mlp));
        }

        const float max_logit = *std::max_element(logits.begin(), logits.end());
        double sum = 0.0;
        std::vector<float> probs(logits.size());
        for (std::size_t i = 0; i < logits.size(); ++i) {
            probs[i] = std::exp(logits[i] - max_logit);
            sum += probs[i];
        }
        for (float& p : probs) p = static_cast<float>(p / sum);

        float confidence = *std::max_element(probs.begin(), probs.end());
        double score = 0.0;
        for (std::size_t i = 0; i < probs.size(); ++i) {
            score += static_cast<double>(probs[i]) * complexity_options()[i].value;
        }
        if (confidence < confidence_threshold) score = std::min(100.0, score + 12.0);

        std::string detail = "vela expected=" + std::to_string(static_cast<int>(std::round(score)));
        detail += " conf=" + std::to_string(confidence);
        return {Level::Middle, JudgeReason::Ok, confidence, detail, static_cast<float>(score)};
    }
};

inline std::mutex g_vela_mutex;
inline std::shared_ptr<Runtime> g_vela;
inline std::atomic<bool> g_downloading{false};

inline bool looks_like_vela_dir(const fs::path& dir) {
    std::error_code ec;
    return fs::is_regular_file(dir / "config.json", ec) &&
           fs::is_regular_file(dir / "tokenizer.json", ec) &&
           fs::is_regular_file(dir / "model.safetensors", ec) &&
           fs::is_regular_file(dir / kOnnxRel, ec);
}

inline fs::path cache_dir() {
    return cfg::getUserCacheDir("LodeRouter") / kModelDirName;
}

inline fs::path auto_detect_dir() {
    std::vector<fs::path> candidates;
    if (const char* env = std::getenv("LODE_VELA_DIR"); env && *env) {
        candidates.emplace_back(env);
    }
    fs::path exe = cfg::getExecutablePath().parent_path();
    if (!exe.empty()) {
        candidates.push_back(exe / "vela");
        candidates.push_back(exe / kModelDirName);
        candidates.push_back(exe / ".." / kModelDirName);
    }
    std::error_code ec;
    fs::path cwd = fs::current_path(ec);
    if (!ec) {
        candidates.push_back(cwd / kModelDirName);
        candidates.push_back(cwd / "laya-vela");
        candidates.push_back(cwd / ".." / kModelDirName);
    }
    candidates.push_back(cache_dir());
    for (const auto& c : candidates) {
        if (looks_like_vela_dir(c)) return c;
    }
    return {};
}

inline fs::path resolve_dir(const Config& c) {
    if (!c.judge_vela_dir.empty() && looks_like_vela_dir(c.judge_vela_dir)) {
        return c.judge_vela_dir;
    }
    return auto_detect_dir();
}

inline bool download_vela_dir(const fs::path& dir) {
    const std::string endpoint = std::string("https://modelscope.cn/models/") + kRepo + "/resolve";
    if (!lode_dl::probe(endpoint, "master/tokenizer.json")) {
        log_error("vela judge: cannot reach modelscope.cn");
        return false;
    }
    log_info("vela judge: downloading Vela 3.1 (~800 MB, one time only) to " + dir.string());
    const std::vector<std::pair<std::string, fs::path>> files = {
        {"master/onnx/encoder_q8_xdown.onnx", dir / kOnnxRel},
        {"master/tokenizer.json", dir / "tokenizer.json"},
        {"master/config.json", dir / "config.json"},
        {"master/model.safetensors", dir / "model.safetensors"},
    };
    std::string err;
    if (!lode_dl::download_files(endpoint, files, err)) {
        log_error("vela judge: download failed: " + err);
        return false;
    }
    return looks_like_vela_dir(dir);
}

inline bool init_vela_judge() {
    const Config c = config_snapshot();
    fs::path dir = resolve_dir(c);
    if (dir.empty()) {
        if (!c.vela_auto_download) {
            log_error("vela judge: model dir not found; set judge_vela_dir / LODE_VELA_DIR or "
                      "enable vela_auto_download");
            return false;
        }
        if (g_downloading.exchange(true)) return false;
        std::thread([] {
            const fs::path target = cache_dir();
            if (download_vela_dir(target)) {
                try {
                    auto rt = std::make_shared<Runtime>(target);
                    std::lock_guard<std::mutex> lock(g_vela_mutex);
                    g_vela = std::move(rt);
                    log_info("vela judge ready");
                } catch (const std::exception& e) {
                    log_error("vela judge init failed: " + std::string(e.what()));
                }
            }
            g_downloading.store(false);
        }).detach();
        return false;
    }

    try {
        auto rt = std::make_shared<Runtime>(dir);
        std::lock_guard<std::mutex> lock(g_vela_mutex);
        g_vela = std::move(rt);
        log_info("vela judge loaded from " + dir.string());
        return true;
    } catch (const std::exception& e) {
        log_error("vela judge init failed: " + std::string(e.what()));
        return false;
    }
}

inline JudgeOutcome ask_vela(const std::string& text, double confidence_threshold) {
    std::shared_ptr<Runtime> rt;
    {
        std::lock_guard<std::mutex> lock(g_vela_mutex);
        rt = g_vela;
    }
    if (!rt) {
        return {Level::Middle, JudgeReason::JudgeFailed, 0.0f, "vela runtime not ready", -1.0f};
    }
    try {
        return rt->ask(text, confidence_threshold);
    } catch (const std::exception& e) {
        return {Level::Middle, JudgeReason::JudgeFailed, 0.0f, e.what(), -1.0f};
    }
}

}  // namespace lode_vela_judge
