#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "laya.h"
#include "config.h"
#include "download.h"
#include "judge_types.h"
#include "log.h"

// ───────── laya 裁判：用微调后的 ONNX 模型把输入判成 闲聊 / 数学 / 代码 ─────────
namespace lode_judge_laya {

// ───────── 三分类问法：必须与 finetune/data 训练时的 instruction/levels 逐字一致 ─────────
inline const std::vector<std::string>& levels() {
    static const std::vector<std::string> lv = {
        "chitchat: casual conversation, greetings, small talk, jokes, feelings, opinions",
        "math: mathematics, arithmetic, algebra, geometry, calculus, probability, proofs",
        "code: programming, debugging, refactoring, software design, APIs, databases, tooling",
    };
    return lv;
}

inline constexpr const char* instruction = "Which category does this request belong to?";
inline constexpr const char* kModelDirName = "laya";

// ───────── 引擎池：4 个实例轮询，每个只开 1 个 intra-op 线程 ─────────
struct EnginePool {
    std::mutex mutex;
    std::vector<std::unique_ptr<laya::Engine>> engines;
    std::atomic<std::size_t> next{0};
    fs::path dir;
};

inline EnginePool pool;
inline std::atomic<int> consecutive_failures{0};
inline std::atomic<std::int64_t> circuit_open_until_ms{0};
inline std::atomic<bool> download_in_progress{false};

inline std::int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

inline bool circuit_open() {
    return now_ms() < circuit_open_until_ms.load();
}

inline std::size_t engine_count() {
    std::lock_guard<std::mutex> lock(pool.mutex);
    return pool.engines.size();
}

inline bool judge_ready() {
    return engine_count() > 0;
}

// ───────── 目录探测：微调模型名固定，构建时路径 → 可执行文件旁 → 工作目录 ─────────
inline bool looks_like_model_dir(const fs::path& dir) {
    std::error_code ec;
    return fs::is_regular_file(dir / "model.onnx", ec) &&
           fs::is_regular_file(dir / "tokenizer.json", ec);
}

inline fs::path normalize(const fs::path& p) {
    std::error_code ec;
    fs::path abs = fs::weakly_canonical(p, ec);
    return ec ? p : abs;
}

inline fs::path auto_detect_model_dir() {
    std::vector<fs::path> candidates;

#ifdef LODEROUTER_LAYA_MODEL_DIR
    candidates.emplace_back(LODEROUTER_LAYA_MODEL_DIR);
#endif
    fs::path exe_dir = cfg::getExecutablePath().parent_path();
    if (!exe_dir.empty()) {
        candidates.push_back(exe_dir / kModelDirName);
        candidates.push_back(exe_dir / ".." / "laya" / kModelDirName);
    }
    std::error_code ec;
    fs::path cwd = fs::current_path(ec);
    if (!ec) {
        candidates.push_back(cwd / kModelDirName);
        candidates.push_back(cwd / ".." / "laya" / kModelDirName);
        candidates.push_back(cwd / ".cache" / "laya-ft" / kModelDirName);
    }

    for (const auto& c : candidates) {
        fs::path p = normalize(c);
        if (looks_like_model_dir(p)) return p;
    }
    return {};
}

// ───────── 自动下载（默认关闭）：开启后取的是基础 laya 模型，不是三分类微调模型 ─────────
inline constexpr const char* kHfRepo = "techtheist/laya-onnx/resolve/main/multilingual";

inline fs::path downloaded_model_dir() {
    return cfg::getUserCacheDir("LodeRouter") / "laya-onnx-multilingual";
}

inline bool download_laya_model() {
    log_warn("laya judge: auto download fetches the BASE laya model (difficulty levels), "
             "not the fine-tuned chitchat/math/code model; prefer judge_model_dir");
    const std::string prefix = kHfRepo;
    const fs::path dir = downloaded_model_dir();
    const std::vector<std::pair<std::string, fs::path>> files = {
        {prefix + "/model_int8.onnx", dir / "model.onnx"},
        {prefix + "/tokenizer.json", dir / "tokenizer.json"},
    };

    std::string chosen;
    for (const auto& ep : lode_dl::candidates()) {
        if (lode_dl::probe(ep, prefix + "/rl_agent_config.json")) {
            chosen = ep;
            break;
        }
        log_warn("laya judge: cannot reach " + ep + ", trying the next download mirror");
    }
    if (chosen.empty()) {
        log_error("laya judge: no download mirror is reachable (tried hf-mirror.com and "
                  "huggingface.co); set HF_ENDPOINT to a working mirror, or download manually "
                  "(see README)");
        return false;
    }

    log_info("laya judge: downloading from " + chosen + " (about 873 MB, one time only)");
    std::string err;
    if (!lode_dl::download_files(chosen, files, err)) {
        log_error("laya judge: download failed: " + err);
        return false;
    }
    return looks_like_model_dir(dir);
}

inline fs::path resolve_model_dir(const Config& c) {
    std::string explicit_dir = c.judge_model_dir;
    if (const char* env = std::getenv("LODE_JUDGE_MODEL_DIR"); env && *env) {
        explicit_dir = env;
    }

    if (!explicit_dir.empty()) {
        fs::path p = normalize(explicit_dir);
        if (!looks_like_model_dir(p)) {
            log_error("laya judge: '" + p.string() + "' is not a laya model dir (need model.onnx + tokenizer.json)");
            return {};
        }
        return p;
    }

    fs::path p = auto_detect_model_dir();
    if (!p.empty()) return p;

    // 不探测基础 laya 模型缓存：它有难度分档，没有三分类微调。
    return {};
}

inline bool load_pool(const fs::path& dir, int size) {
    size = std::clamp(size, 1, 8);
    laya::EngineOptions options;
    options.intra_op_threads = 1;
    options.inter_op_threads = 1;
    options.enable_all_optimizations = true;

    std::vector<std::unique_ptr<laya::Engine>> engines;
    engines.reserve(static_cast<std::size_t>(size));
    for (int i = 0; i < size; ++i) {
        try {
            engines.push_back(std::make_unique<laya::Engine>(dir.string(), options));
        } catch (const std::exception& e) {
            log_error("laya judge: engine " + std::to_string(i + 1) + "/" +
                      std::to_string(size) + " init failed: " + std::string(e.what()));
            return false;
        }
    }

    {
        std::lock_guard<std::mutex> lock(pool.mutex);
        pool.engines = std::move(engines);
        pool.dir = dir;
    }
    consecutive_failures.store(0);
    circuit_open_until_ms.store(0);
    log_info("laya judge loaded " + std::to_string(size) + " engine(s) from " + dir.string());
    return true;
}

inline void start_background_download(std::size_t pool_size) {
    if (download_in_progress.exchange(true)) return;
    std::thread([pool_size]() {
        if (!download_laya_model()) {
            log_error("laya judge: automatic download failed; see README for manual download, "
                      "or set judge_model_dir (judgement keeps falling back to rules)");
            download_in_progress.store(false);
            return;
        }
        fs::path dir = downloaded_model_dir();
        load_pool(dir, static_cast<int>(pool_size));
        download_in_progress.store(false);
    }).detach();
}

inline bool init_laya_judge() {
    const Config c = config_snapshot();
    fs::path dir = resolve_model_dir(c);
    if (dir.empty()) {
        if (!c.judge_auto_download) {
            log_error("laya judge: model dir not found; set judge_model_dir in config or "
                      "LODE_JUDGE_MODEL_DIR (auto download is disabled)");
            return false;
        }
        log_info(std::string("laya judge: model not found locally, downloading ") + kHfRepo +
                 " in the background (about 873 MB, one time only)");
        start_background_download(static_cast<std::size_t>(c.judge_pool_size));
        return false;
    }

    return load_pool(dir, c.judge_pool_size);
}

// ───────── 判定入口：池化推理 + 置信度门控 + 连续失败熔断 ─────────
inline JudgeOutcome ask_judge_laya(const std::string& input,
                                   const std::string& primitive,
                                   double confidence_threshold,
                                   int timeout_ms) {
    if (circuit_open()) {
        return {Level::Easy, JudgeReason::JudgeFailed, 0.0f,
                "judge circuit open after repeated failures"};
    }

    laya::Engine* engine = nullptr;
    {
        std::lock_guard<std::mutex> lock(pool.mutex);
        if (pool.engines.empty()) {
            static std::atomic<bool> warned{false};
            if (!warned.exchange(true)) {
                log_warn("laya judge: engine not ready yet (fine-tuned model missing?) - "
                         "using rules until it is");
            }
            return {Level::Easy, JudgeReason::JudgeFailed, 0.0f, "engine not loaded"};
        }
        const std::size_t index = pool.next.fetch_add(1) % pool.engines.size();
        engine = pool.engines[index].get();
    }

    const auto started = std::chrono::steady_clock::now();
    try {
        Level lv = Level::Easy;
        float confidence = 0.0f;
        std::string label;
        std::string used = primitive;

        bool choice_ok = false;
        if (primitive == "choice") {
            try {
                auto ans = engine->choice(input, instruction, levels());
                lv = static_cast<Level>(std::clamp(ans.index, 0, 2));
                confidence = ans.confidence;
                label = ans.label;
                choice_ok = true;
            } catch (const std::exception& e) {
                log_warn("laya judge: choice primitive failed, trying score: " + std::string(e.what()));
            }
        }
        if (!choice_ok) {
            auto ans = engine->score(input, instruction, levels());
            lv = static_cast<Level>(std::clamp(ans.index, 0, 2));
            confidence = ans.confidence;
            label = ans.label;
            used = "score";
        }

        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::steady_clock::now() - started)
                                 .count();
        if (elapsed > timeout_ms) {
            log_error("laya judge timeout after " + std::to_string(elapsed) + "ms (limit " +
                      std::to_string(timeout_ms) + "ms)");
            return {lv, JudgeReason::JudgeTimeout, confidence,
                    "judge took " + std::to_string(elapsed) + "ms", default_complexity(lv)};
        }

        consecutive_failures.store(0);
        circuit_open_until_ms.store(0);

        JudgeReason reason = JudgeReason::Ok;
        std::string detail = used + " " + label;
        if (confidence < confidence_threshold) {
            const Level escalated = escalate(lv);
            if (escalated != lv) {
                detail += " -> escalated from " + std::string(level_name(lv));
                lv = escalated;
            }
            reason = JudgeReason::LowConfidence;
        }

        log_info(std::string(level_label(lv)) + " [" + label + "] (" +
                 std::to_string(confidence) + ") -> " + level_name(lv) +
                 " reason=" + judge_reason_name(reason) + " (" + detail + ")");
        return {lv, reason, confidence, detail, default_complexity(lv)};
    } catch (const std::exception& e) {
        const int failures = consecutive_failures.fetch_add(1) + 1;
        if (failures >= 3) {
            circuit_open_until_ms.store(now_ms() + 30'000);
            log_error("laya judge: " + std::to_string(failures) +
                      " consecutive failures; switching to rules for 30s (" + e.what() + ")");
        } else {
            log_error("laya judge: " + std::string(e.what()) +
                      " (" + std::to_string(failures) + "/3 before circuit opens)");
        }
        return {Level::Easy, JudgeReason::JudgeFailed, 0.0f, e.what()};
    }
}

}  // namespace lode_judge_laya
