#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include "../include/json/json.hpp"
#include "spdlog/spdlog.h"
#include "log.h"

#if defined(_WIN32)
#include <windows.h>
#include <io.h>
#include <conio.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#include <climits>
#include <unistd.h>
#include <termios.h>
#elif defined(__linux__)
#include <unistd.h>
#include <limits.h>
#include <termios.h>
#endif

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace cfg {

// ───────── 路径探测：定位可执行文件、家目录与平台约定的配置/缓存目录 ─────────
inline fs::path getExecutablePath() {
#if defined(_WIN32)
    wchar_t buf[MAX_PATH];
    DWORD len = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    if (len == 0 || len == MAX_PATH) return {};
    return fs::path(buf);
#elif defined(__APPLE__)
    char buf[PATH_MAX];
    uint32_t size = sizeof(buf);
    if (_NSGetExecutablePath(buf, &size) != 0) return {};
    return fs::weakly_canonical(fs::path(buf));
#elif defined(__linux__)
    char buf[PATH_MAX];
    ssize_t len = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (len <= 0) return {};
    buf[len] = '\0';
    return fs::path(buf);
#else
    return {};
#endif
}

inline fs::path getHomeDir() {
#if defined(_WIN32)
    const wchar_t* home = _wgetenv(L"USERPROFILE");
    if (home) return fs::path(home);
    const wchar_t* drive = _wgetenv(L"HOMEDRIVE");
    const wchar_t* path = _wgetenv(L"HOMEPATH");
    if (drive && path) return fs::path(std::wstring(drive) + path);
    return {};
#else
    const char* home = std::getenv("HOME");
    return home ? fs::path(home) : fs::path();
#endif
}

inline fs::path getUserConfigDir(const std::string& appName) {
#if defined(_WIN32)
    const wchar_t* appdata = _wgetenv(L"APPDATA");
    if (appdata) return fs::path(appdata) / appName;
    return {};
#elif defined(__APPLE__)
    return getHomeDir() / "Library" / "Application Support" / appName;
#elif defined(__linux__)
    const char* xdg = std::getenv("XDG_CONFIG_HOME");
    if (xdg && *xdg) return fs::path(xdg) / appName;
    return getHomeDir() / ".config" / appName;
#else
    return getHomeDir() / ("." + appName);
#endif
}

inline fs::path getUserCacheDir(const std::string& appName) {
#if defined(_WIN32)
    const wchar_t* local = _wgetenv(L"LOCALAPPDATA");
    if (local) return fs::path(local) / appName / "Cache";
    return {};
#elif defined(__APPLE__)
    return getHomeDir() / "Library" / "Caches" / appName;
#elif defined(__linux__)
    const char* xdg = std::getenv("XDG_CACHE_HOME");
    if (xdg && *xdg) return fs::path(xdg) / appName;
    return getHomeDir() / ".cache" / appName;
#else
    return getHomeDir() / ("." + appName) / "cache";
#endif
}

// ───────── 配置定位：按环境变量 → 用户配置目录 → 可执行文件旁 → 当前目录查找 ─────────
inline fs::path locateConfigFile(const std::string& appName,
                                 const std::string& fileName = "config.json") {
    if (const char* env = std::getenv("LODEROUTER_CONFIG")) {
        if (*env) return fs::path(env);
    }

    fs::path userConfig = getUserConfigDir(appName) / fileName;
    if (!userConfig.empty() && fs::exists(userConfig)) return userConfig;

    fs::path exeDir = getExecutablePath().parent_path();
    if (!exeDir.empty()) {
        fs::path exeConfig = exeDir / fileName;
        if (fs::exists(exeConfig)) return exeConfig;
    }

    fs::path cwdConfig = fs::current_path() / fileName;
    if (fs::exists(cwdConfig)) return cwdConfig;

    return userConfig;
}

// ───────── 地址规整：把 0.0.0.0 / :: 这类监听地址改写成回环地址 ─────────
inline std::string normalize_client_host(const std::string& url) {
    const size_t scheme_end = url.find("://");
    if (scheme_end == std::string::npos) return url;

    const size_t host_begin = scheme_end + 3;
    size_t host_end = url.find_first_of("/?#", host_begin);
    if (host_end == std::string::npos) host_end = url.size();

    std::string authority = url.substr(host_begin, host_end - host_begin);
    if (authority.empty()) return url;

    std::string userinfo;
    if (size_t at = authority.rfind('@'); at != std::string::npos) {
        userinfo = authority.substr(0, at + 1);
        authority = authority.substr(at + 1);
    }

    std::string host = authority, suffix;
    if (host.empty()) return url;
    if (host.front() == '[') {
        const size_t close = host.find(']');
        if (close == std::string::npos) return url;
        host = host.substr(0, close + 1);
        suffix = authority.substr(close + 1);
    } else if (size_t colon = host.rfind(':'); colon != std::string::npos) {
        host = host.substr(0, colon);
        suffix = authority.substr(colon);
    }

    std::string replacement;
    if (host == "0.0.0.0") replacement = "127.0.0.1";
    else if (host == "::" || host == "[::]") replacement = "[::1]";
    else return url;

    return url.substr(0, host_begin) + userinfo + replacement + suffix + url.substr(host_end);
}

// ───────── JSON 读写：config.json 的载入与写出 ─────────
inline json loadJson(const fs::path& file) {
    std::ifstream ifs(file);
    if (!ifs.is_open()) {
        throw std::runtime_error("unable to open config file: " + file.string());
    }
    return json::parse(ifs);
}

inline void saveJson(const fs::path& file, const json& j) {
    if (!file.parent_path().empty()) {
        fs::create_directories(file.parent_path());
    }
    std::ofstream ofs(file);
    if (!ofs.is_open()) {
        throw std::runtime_error("unable to write config file: " + file.string());
    }
    ofs << j.dump(4);
}

}  // namespace cfg

// ───────── 档位：easy / middle / hard 分别对应闲聊 / 数学 / 代码 ─────────
enum class Level { Easy = 0, Middle = 1, Hard = 2 };

inline constexpr std::array<Level, 3> kAllLevels = {Level::Easy, Level::Middle, Level::Hard};

inline const char* level_name(Level lv) {
    switch (lv) {
        case Level::Middle: return "middle";
        case Level::Hard:   return "hard";
        default:            return "easy";
    }
}

inline const char* level_label(Level lv) {
    switch (lv) {
        case Level::Middle: return "数学";
        case Level::Hard:   return "代码";
        default:            return "闲聊";
    }
}

inline std::optional<Level> parse_level(const std::string& name) {
    if (name == "easy") return Level::Easy;
    if (name == "middle") return Level::Middle;
    if (name == "hard") return Level::Hard;
    return std::nullopt;
}

inline Level escalate(Level lv) {
    if (lv == Level::Easy) return Level::Middle;
    if (lv == Level::Middle) return Level::Hard;
    return Level::Hard;
}

inline Level max_level(Level a, Level b) {
    return static_cast<int>(a) >= static_cast<int>(b) ? a : b;
}

inline int level_index(Level lv) { return static_cast<int>(lv); }

// 档位中心对应的复杂度分数（0–100），供裁判只给离散档位时使用。
inline float default_complexity(Level lv) {
    switch (lv) {
        case Level::Easy:   return 20.0f;
        case Level::Middle: return 55.0f;
        case Level::Hard:   return 88.0f;
    }
    return 50.0f;
}

// ───────── 思考强度：按判定档位往目标请求体里补一个字段 ─────────
struct ReasoningMap {
    std::string field = "reasoning_effort";  // 支持点号路径，如 thinking.budget_tokens
    std::optional<json> easy;
    std::optional<json> middle;
    std::optional<json> hard;

    bool configured() const { return !field.empty() && (easy || middle || hard); }

    const json* for_level(Level lv) const {
        const std::optional<json>* value = nullptr;
        switch (lv) {
            case Level::Easy:   value = &easy; break;
            case Level::Middle: value = &middle; break;
            case Level::Hard:   value = &hard; break;
        }
        return value && value->has_value() ? &value->value() : nullptr;
    }
};

// ───────── 目标后端：一个 target 就是一份可转发的目的地配置 ─────────
struct Target {
    std::string id;
    std::string url;
    std::string model;
    std::string api_key;
    int timeout_s = 300;
    int connect_timeout_s = 5;
    int first_byte_timeout_s = 60;
    int ctx = 0;
    bool tools = false;
    bool vision = false;
    int capability = -1;      // 0-100 能力基准分，-1 表示未配置
    double cost_in = 0.0;     // 美元 / 百万输入 token，0 表示回退到 pricing
    double cost_out = 0.0;    // 美元 / 百万输出 token
    ReasoningMap reasoning;   // 未配置时完全不改动请求体

    bool ready() const { return !url.empty() && !model.empty(); }
    bool has_capability() const { return capability >= 0; }
};

struct Pricing {
    double in = 0.0;
    double out = 0.0;
    bool configured() const { return in > 0.0 || out > 0.0; }
};

// ───────── 运行时配置：请求线程只读快照，热重载替换整份配置 ─────────
struct Config {
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string judge_backend = "vela";
    std::string judge_url;
    std::string judge_api_key;
    std::string judge_model_dir;
    std::string judge_vela_dir;
    bool judge_auto_download = false;   // laya
    bool vela_auto_download = true;     // vela
    int judge_pool_size = 4;
    std::string judge_primitive = "choice";  // choice | score
    double judge_confidence_threshold = 0.55;
    int judge_timeout_ms = 2000;
    std::string strategy = "auto";  // auto | tier | score
    double quality_margin = 0.0;
    int estimated_prompt_tokens = 1200;
    int estimated_completion_tokens = 400;
    int complexity_easy_max = 30;
    int complexity_middle_max = 65;
    bool sticky_routing = true;
    bool no_judge = false;
    bool shadow_mode = false;
    std::string shadow_target;
    int session_escalation_limit = 0;
    std::unordered_map<std::string, Target> targets;
    std::unordered_map<std::string, std::vector<std::string>> routes;
    std::unordered_map<std::string, Pricing> pricing;
    fs::path file;
    fs::file_time_type file_mtime{};
    std::chrono::steady_clock::time_point loaded_at{};
};

inline std::shared_mutex g_config_mutex;
inline Config g_config;

inline Config config_snapshot() {
    std::shared_lock<std::shared_mutex> lock(g_config_mutex);
    return g_config;
}

inline void replace_config(Config next) {
    std::unique_lock<std::shared_mutex> lock(g_config_mutex);
    g_config = std::move(next);
}

inline fs::path config_path() {
    std::shared_lock<std::shared_mutex> lock(g_config_mutex);
    return g_config.file;
}

// ───────── 解析辅助 ─────────
namespace cfg_detail {

inline std::string get_str(const json& j, const std::string& name) {
    if (j.is_object() && j.contains(name) && j[name].is_string()) {
        return j[name].get<std::string>();
    }
    return {};
}

inline int get_int(const json& j, const std::string& name, int fallback) {
    if (j.is_object() && j.contains(name) && j[name].is_number_integer()) {
        return j[name].get<int>();
    }
    return fallback;
}

inline double get_double(const json& j, const std::string& name, double fallback) {
    if (j.is_object() && j.contains(name) && j[name].is_number()) {
        return j[name].get<double>();
    }
    return fallback;
}

inline bool get_bool(const json& j, const std::string& name, bool fallback) {
    if (j.is_object() && j.contains(name) && j[name].is_boolean()) {
        return j[name].get<bool>();
    }
    return fallback;
}

inline std::vector<std::string> string_list(const json& value) {
    std::vector<std::string> out;
    if (value.is_string()) {
        if (!value.get<std::string>().empty()) out.push_back(value.get<std::string>());
    } else if (value.is_array()) {
        for (const auto& item : value) {
            if (item.is_string() && !item.get<std::string>().empty()) {
                out.push_back(item.get<std::string>());
            }
        }
    }
    return out;
}

inline ReasoningMap parse_reasoning(const json& j) {
    ReasoningMap r;
    if (!j.is_object()) return r;
    const std::string field = get_str(j, "field");
    if (!field.empty()) r.field = field;
    auto pick = [&](const char* name) -> std::optional<json> {
        if (!j.contains(name) || j[name].is_null()) return std::nullopt;
        return j[name];
    };
    r.easy = pick("easy");
    r.middle = pick("middle");
    r.hard = pick("hard");
    return r;
}

inline Target parse_target(const std::string& id, const json& j) {
    Target t;
    t.id = id;
    t.url = get_str(j, "base_url");
    if (t.url.empty()) t.url = get_str(j, "url");
    t.model = get_str(j, "model");
    t.api_key = get_str(j, "api_key");
    t.timeout_s = std::max(1, get_int(j, "timeout_s", 300));
    t.connect_timeout_s = std::max(1, get_int(j, "connect_timeout_s", 5));
    t.first_byte_timeout_s = std::max(1, get_int(j, "first_byte_timeout_s", 60));
    t.ctx = std::max(0, get_int(j, "ctx", 0));
    t.tools = get_bool(j, "tools", false);
    t.vision = get_bool(j, "vision", false);
    t.capability = std::clamp(get_int(j, "capability", -1), -1, 100);
    t.cost_in = std::max(0.0, get_double(j, "cost_in", 0.0));
    t.cost_out = std::max(0.0, get_double(j, "cost_out", 0.0));
    if (j.contains("cost") && j["cost"].is_object()) {
        if (t.cost_in == 0.0) t.cost_in = std::max(0.0, get_double(j["cost"], "in", 0.0));
        if (t.cost_out == 0.0) t.cost_out = std::max(0.0, get_double(j["cost"], "out", 0.0));
    }
    if (j.contains("reasoning")) t.reasoning = parse_reasoning(j["reasoning"]);
    return t;
}

inline void normalize_target(Target& t) {
    const std::string fixed = cfg::normalize_client_host(t.url);
    if (fixed != t.url) {
        log_warn("target '" + t.id + "' uses a listen address, using " + fixed + " instead");
        t.url = fixed;
    }
}

}  // namespace cfg_detail

// ───────── 默认配置：config.json 不存在时写出的初始内容 ─────────
inline json defaultConfig() {
    return json{
        {"host", "127.0.0.1"},
        {"port", 8080},
        {"judge_backend", "vela"},
        {"judge_url", ""},
        {"judge_api_key", ""},
        {"judge_model_dir", ""},
        {"judge_vela_dir", ""},
        {"judge_auto_download", false},
        {"vela_auto_download", true},
        {"judge_pool_size", 4},
        {"judge_primitive", "choice"},
        {"judge_confidence_threshold", 0.55},
        {"judge_timeout_ms", 2000},
        {"strategy", "auto"},
        {"quality_margin", 0.0},
        {"estimated_prompt_tokens", 1200},
        {"estimated_completion_tokens", 400},
        {"complexity_easy_max", 30},
        {"complexity_middle_max", 65},
        {"sticky_routing", true},
        {"no_judge", false},
        {"shadow_mode", false},
        {"shadow_target", ""},
        {"session_escalation_limit", 0},
        {"targets", json::object()},
        {"routes", {{"easy", json::array()},
                    {"middle", json::array()},
                    {"hard", json::array()}}},
        {"pricing", json::object()}
    };
}

// ───────── 旧配置兼容：backend_url + model_* + backends.* 合成 targets/routes ─────────
inline void synthesize_legacy(const json& j, Config& c, bool& used_legacy) {
    const std::string backend_url = cfg_detail::get_str(j, "backend_url");
    const std::string api_key = cfg_detail::get_str(j, "api_key");
    const json* backends = (j.contains("backends") && j["backends"].is_object()) ? &j["backends"] : nullptr;

    auto legacy_value = [&](const char* level, const char* field) -> std::string {
        if (backends && backends->contains(level) && (*backends)[level].is_object()) {
            const std::string v = cfg_detail::get_str((*backends)[level], field);
            if (!v.empty()) return v;
        }
        return {};
    };

    for (Level lv : kAllLevels) {
        const std::string name = level_name(lv);
        const std::string model = [&]() {
            const std::string per_level = legacy_value(name.c_str(), "model");
            if (!per_level.empty()) return per_level;
            return cfg_detail::get_str(j, std::string("model_") + name);
        }();
        std::string url = legacy_value(name.c_str(), "url");
        if (url.empty()) url = backend_url;
        std::string key = legacy_value(name.c_str(), "api_key");
        if (key.empty()) key = api_key;
        if (url.empty() && model.empty()) continue;

        Target t;
        t.id = "legacy-" + name;
        t.url = url;
        t.model = model;
        t.api_key = key;
        cfg_detail::normalize_target(t);
        c.targets[t.id] = t;
        c.routes[name] = {t.id};
        used_legacy = true;
    }
}

// ───────── 解析整份配置；targets/routes 缺省时回退到旧字段 ─────────
inline bool parse_config(const json& j, Config& c, std::string& err) {
    if (!j.is_object()) {
        err = "config is not a JSON object";
        return false;
    }

    c.host = cfg_detail::get_str(j, "host");
    if (c.host.empty()) c.host = "127.0.0.1";
    c.port = cfg_detail::get_int(j, "port", 8080);
    c.judge_backend = cfg_detail::get_str(j, "judge_backend");
    if (c.judge_backend.empty()) c.judge_backend = "vela";
    c.judge_url = cfg_detail::get_str(j, "judge_url");
    c.judge_api_key = cfg_detail::get_str(j, "judge_api_key");
    c.judge_model_dir = cfg_detail::get_str(j, "judge_model_dir");
    c.judge_vela_dir = cfg_detail::get_str(j, "judge_vela_dir");
    c.judge_auto_download = cfg_detail::get_bool(j, "judge_auto_download", false);
    c.vela_auto_download = cfg_detail::get_bool(j, "vela_auto_download", true);
    c.judge_pool_size = std::clamp(cfg_detail::get_int(j, "judge_pool_size", 4), 1, 8);
    c.judge_primitive = cfg_detail::get_str(j, "judge_primitive");
    if (c.judge_primitive.empty()) c.judge_primitive = "choice";
    if (c.judge_primitive != "choice" && c.judge_primitive != "score") {
        log_warn("unknown judge_primitive '" + c.judge_primitive + "', using 'choice'");
        c.judge_primitive = "choice";
    }
    c.judge_confidence_threshold =
        std::clamp(cfg_detail::get_double(j, "judge_confidence_threshold", 0.55), 0.0, 1.0);
    c.judge_timeout_ms = std::max(100, cfg_detail::get_int(j, "judge_timeout_ms", 2000));
    c.strategy = cfg_detail::get_str(j, "strategy");
    if (c.strategy.empty()) c.strategy = "auto";
    if (c.strategy != "auto" && c.strategy != "tier" && c.strategy != "score") {
        log_warn("unknown strategy '" + c.strategy + "', using 'auto'");
        c.strategy = "auto";
    }
    c.quality_margin = std::clamp(cfg_detail::get_double(j, "quality_margin", 0.0), 0.0, 100.0);
    c.estimated_prompt_tokens = std::max(0, cfg_detail::get_int(j, "estimated_prompt_tokens", 1200));
    c.estimated_completion_tokens =
        std::max(0, cfg_detail::get_int(j, "estimated_completion_tokens", 400));
    c.complexity_easy_max =
        std::clamp(cfg_detail::get_int(j, "complexity_easy_max", 30), 0, 100);
    c.complexity_middle_max =
        std::clamp(cfg_detail::get_int(j, "complexity_middle_max", 65),
                   c.complexity_easy_max, 100);
    c.sticky_routing = cfg_detail::get_bool(j, "sticky_routing", true);
    c.no_judge = cfg_detail::get_bool(j, "no_judge", false);
    c.shadow_mode = cfg_detail::get_bool(j, "shadow_mode", false);
    c.shadow_target = cfg_detail::get_str(j, "shadow_target");
    c.session_escalation_limit = std::max(0, cfg_detail::get_int(j, "session_escalation_limit", 0));

    c.targets.clear();
    if (j.contains("targets") && j["targets"].is_object()) {
        for (auto it = j["targets"].begin(); it != j["targets"].end(); ++it) {
            if (!it.value().is_object()) continue;
            Target t = cfg_detail::parse_target(it.key(), it.value());
            cfg_detail::normalize_target(t);
            c.targets[it.key()] = std::move(t);
        }
    }

    c.routes.clear();
    if (j.contains("routes") && j["routes"].is_object()) {
        for (Level lv : kAllLevels) {
            const std::string name = level_name(lv);
            if (!j["routes"].contains(name)) continue;
            c.routes[name] = cfg_detail::string_list(j["routes"][name]);
        }
    }

    bool used_legacy = false;
    if (c.targets.empty()) {
        synthesize_legacy(j, c, used_legacy);
    }
    if (used_legacy) {
        log_warn("deprecated config fields (backend_url/model_*/backends) were converted to "
                 "targets/routes; update the file to the new format when convenient");
    }

    // 没有 routes 时按 target 名字推断，或只有单个 target 时全部指向它。
    if (c.targets.size() == 1) {
        const std::string only = c.targets.begin()->first;
        for (Level lv : kAllLevels) {
            const std::string name = level_name(lv);
            if (!c.routes.contains(name) || c.routes[name].empty()) c.routes[name] = {only};
        }
    } else {
        for (Level lv : kAllLevels) {
            const std::string name = level_name(lv);
            if (c.routes.contains(name) && !c.routes[name].empty()) continue;
            if (c.targets.contains(name)) c.routes[name] = {name};
        }
    }

    c.pricing.clear();
    if (j.contains("pricing") && j["pricing"].is_object()) {
        for (auto it = j["pricing"].begin(); it != j["pricing"].end(); ++it) {
            if (!it.value().is_object()) continue;
            Pricing p;
            p.in = std::max(0.0, cfg_detail::get_double(it.value(), "in", 0.0));
            p.out = std::max(0.0, cfg_detail::get_double(it.value(), "out", 0.0));
            c.pricing[it.key()] = p;
        }
    }

    if (c.judge_backend != "laya" && c.judge_backend != "http" && c.judge_backend != "vela") {
        log_warn("unknown judge_backend '" + c.judge_backend + "', falling back to 'vela'");
        c.judge_backend = "vela";
    }
    const std::string fixed_judge = cfg::normalize_client_host(c.judge_url);
    if (fixed_judge != c.judge_url) {
        log_warn("judge_url uses a listen address, using " + fixed_judge + " instead");
        c.judge_url = fixed_judge;
    }

    for (const auto& [name, ids] : c.routes) {
        for (const auto& id : ids) {
            if (!c.targets.contains(id)) {
                log_error("routes." + name + " points at unknown target '" + id + "'");
            }
        }
    }
    return true;
}

// ───────── 配置加载：读取 config.json，按 targets/routes 解析并替换运行时快照 ─────────
inline bool init_config(const fs::path& explicit_file = {}) {
    fs::path file = explicit_file.empty() ? cfg::locateConfigFile("LodeRouter") : explicit_file;
    if (file.empty()) {
        log_error("unable to determine config path");
        return false;
    }

    json j;
    if (!fs::exists(file)) {
        try {
            j = defaultConfig();
            cfg::saveJson(file, j);
            log_warn("config file created, edit it or run 'LodeRouter config': " + file.string());
        } catch (const std::exception& e) {
            log_error(e.what());
            return false;
        }
    } else {
        try {
            j = cfg::loadJson(file);
        } catch (const std::exception& e) {
            log_error(e.what());
            return false;
        }
    }

    Config c;
    c.file = file;
    c.loaded_at = std::chrono::steady_clock::now();
    {
        std::error_code ec;
        c.file_mtime = fs::last_write_time(file, ec);
        if (ec) c.file_mtime = {};
    }
    std::string err;
    if (!parse_config(j, c, err)) {
        log_error(err);
        return false;
    }
    replace_config(std::move(c));
    return true;
}

// ───────── 热重载：mtime 变化时重新解析；host/port/裁判模型目录变化需重启 ─────────
inline bool reload_config_if_changed() {
    const Config old = config_snapshot();
    const fs::path file = old.file;
    if (file.empty() || !fs::exists(file)) return false;
    std::error_code ec;
    const auto mtime = fs::last_write_time(file, ec);
    if (ec) return false;
    if (old.file_mtime != fs::file_time_type{} && mtime == old.file_mtime) return false;
    if (old.file_mtime == fs::file_time_type{}) return false;

    json j;
    try {
        j = cfg::loadJson(file);
    } catch (const std::exception& e) {
        log_error("config reload failed: " + std::string(e.what()));
        return false;
    }

    Config next;
    next.file = file;
    next.file_mtime = mtime;
    next.loaded_at = std::chrono::steady_clock::now();
    std::string err;
    if (!parse_config(j, next, err)) {
        log_error("config reload failed: " + err);
        return false;
    }

    if (next.host != old.host || next.port != old.port) {
        log_warn("config reload: host/port changed; restart is required to apply it");
        next.host = old.host;
        next.port = old.port;
    }
    if (next.judge_backend != old.judge_backend ||
        next.judge_model_dir != old.judge_model_dir ||
        next.judge_vela_dir != old.judge_vela_dir ||
        next.judge_url != old.judge_url ||
        next.judge_auto_download != old.judge_auto_download ||
        next.vela_auto_download != old.vela_auto_download) {
        log_warn("config reload: judge endpoint/model changed; restart is required to reload it");
        next.judge_backend = old.judge_backend;
        next.judge_model_dir = old.judge_model_dir;
        next.judge_vela_dir = old.judge_vela_dir;
        next.judge_url = old.judge_url;
        next.judge_auto_download = old.judge_auto_download;
        next.vela_auto_download = old.vela_auto_download;
    }

    replace_config(std::move(next));
    log_info("config reloaded from " + file.string());
    return true;
}

// ───────── 目标解析：一个档位可以按 routes 配置多个候选，按顺序 fallback ─────────
inline std::vector<Target> route_targets(const Config& c, Level lv) {
    std::vector<Target> out;
    auto it = c.routes.find(level_name(lv));
    if (it != c.routes.end()) {
        for (const auto& id : it->second) {
            auto tit = c.targets.find(id);
            if (tit != c.targets.end() && tit->second.ready()) out.push_back(tit->second);
        }
    }
    if (out.empty()) {
        auto tit = c.targets.find(level_name(lv));
        if (tit != c.targets.end() && tit->second.ready()) out.push_back(tit->second);
    }
    return out;
}

inline std::optional<Target> first_ready_target(const Config& c, Level lv) {
    auto list = route_targets(c, lv);
    if (list.empty()) return std::nullopt;
    return list.front();
}

inline Pricing pricing_for(const Config& c, const std::string& model) {
    auto it = c.pricing.find(model);
    if (it != c.pricing.end()) return it->second;
    return {};
}

// ───────── 连续评分：0–100 的复杂度先落回档位，再按能力/成本挑 target ─────────
inline Level level_for_complexity(const Config& c, double complexity) {
    if (complexity < static_cast<double>(c.complexity_easy_max)) return Level::Easy;
    if (complexity < static_cast<double>(c.complexity_middle_max)) return Level::Middle;
    return Level::Hard;
}

inline double complexity_for_level(const Config& c, Level lv) {
    switch (lv) {
        case Level::Easy:   return c.complexity_easy_max / 2.0;
        case Level::Middle: return (c.complexity_easy_max + c.complexity_middle_max) / 2.0;
        case Level::Hard:   return (c.complexity_middle_max + 100.0) / 2.0;
    }
    return 50.0;
}

inline bool score_strategy_enabled(const Config& c) {
    if (c.strategy == "score") return true;
    if (c.strategy == "tier") return false;
    for (const auto& [id, target] : c.targets) {
        if (target.ready() && target.has_capability()) return true;
    }
    return false;
}

inline int default_capability_for_level(Level lv) {
    switch (lv) {
        case Level::Easy:   return 40;
        case Level::Middle: return 70;
        case Level::Hard:   return 95;
    }
    return 50;
}

inline Level route_level_of(const Config& c, const std::string& id) {
    for (Level lv : kAllLevels) {
        auto it = c.routes.find(level_name(lv));
        if (it == c.routes.end()) continue;
        if (std::find(it->second.begin(), it->second.end(), id) != it->second.end()) return lv;
    }
    return Level::Easy;
}

inline int effective_capability(const Config& c, const Target& t) {
    if (t.has_capability()) return t.capability;
    return default_capability_for_level(route_level_of(c, t.id));
}

inline double estimated_target_cost(const Config& c, const Target& t) {
    Pricing p;
    if (t.cost_in > 0.0 || t.cost_out > 0.0) {
        p.in = t.cost_in;
        p.out = t.cost_out;
    } else {
        p = pricing_for(c, t.model);
    }
    return (static_cast<double>(c.estimated_prompt_tokens) * p.in +
            static_cast<double>(c.estimated_completion_tokens) * p.out) /
           1'000'000.0;
}

inline Pricing pricing_for_target(const Config& c, const Target& t) {
    if (t.cost_in > 0.0 || t.cost_out > 0.0) return Pricing{t.cost_in, t.cost_out};
    return pricing_for(c, t.model);
}

inline bool target_supports(const Target& t, bool need_vision, bool need_tools) {
    if (need_vision && !t.vision) return false;
    if (need_tools && !t.tools) return false;
    return true;
}

// ───────── 选 target：能力达标的候选里挑最便宜；都不达标时挑能力最高的 ─────────
inline std::vector<Target> rank_targets(const Config& c, double complexity, bool need_vision,
                                        bool need_tools) {
    std::vector<Target> candidates;
    for (const auto& [id, t] : c.targets) {
        if (!t.ready() || !target_supports(t, need_vision, need_tools)) continue;
        candidates.push_back(t);
    }
    const double required = std::clamp(complexity + c.quality_margin, 0.0, 100.0);
    auto cap = [&](const Target& t) { return static_cast<double>(effective_capability(c, t)); };
    std::stable_sort(candidates.begin(), candidates.end(), [&](const Target& a, const Target& b) {
        const bool qa = cap(a) + 1e-9 >= required;
        const bool qb = cap(b) + 1e-9 >= required;
        if (qa != qb) return qa;  // 达标的排前面
        const double ca = estimated_target_cost(c, a);
        const double cb = estimated_target_cost(c, b);
        if (std::abs(ca - cb) > 1e-12) return ca < cb;
        const double ga = std::abs(cap(a) - required);
        const double gb = std::abs(cap(b) - required);
        if (std::abs(ga - gb) > 1e-12) return ga < gb;
        return a.id < b.id;
    });
    return candidates;
}

inline std::optional<Target> choose_target(const Config& c, double complexity, bool need_vision,
                                           bool need_tools) {
    auto ranked = rank_targets(c, complexity, need_vision, need_tools);
    if (ranked.empty()) return std::nullopt;
    return ranked.front();
}

inline std::optional<Target> default_shadow_target(const Config& c) {
    if (!c.shadow_target.empty()) {
        auto it = c.targets.find(c.shadow_target);
        if (it != c.targets.end() && it->second.ready()) return it->second;
    }
    if (auto t = first_ready_target(c, Level::Easy)) return t;
    if (auto t = first_ready_target(c, Level::Hard)) return t;
    if (!c.targets.empty()) {
        for (const auto& [id, t] : c.targets) {
            if (t.ready()) return t;
        }
    }
    return std::nullopt;
}

// ───────── presets：把常见拓扑写成模板，仍然只是配置 ─────────
inline bool apply_preset(Config& c, const std::string& name) {
    auto add = [&](const std::string& id, const std::string& url, const std::string& model,
                   const std::string& key, int timeout_s, int ctx, bool tools,
                   int capability = -1, double cost_in = 0.0, double cost_out = 0.0,
                   bool vision = false) {
        Target t;
        t.id = id;
        t.url = url;
        t.model = model;
        t.api_key = key;
        t.timeout_s = timeout_s;
        t.ctx = ctx;
        t.tools = tools;
        t.capability = capability;
        t.cost_in = cost_in;
        t.cost_out = cost_out;
        t.vision = vision;
        c.targets[id] = t;
    };

    if (name == "local-only") {
        c.targets.clear();
        add("local", "http://127.0.0.1:8088", "local-model", "", 300, 32768, true, 55);
        c.routes = {{"easy", {"local"}}, {"middle", {"local"}}, {"hard", {"local"}}};
        return true;
    }
    if (name == "china-cloud") {
        c.targets.clear();
        add("qwen", "https://dashscope.aliyuncs.com/compatible-mode", "qwen3-8b",
            "YOUR_DASHSCOPE_API_KEY", 120, 32768, true, 50, 0.10, 0.30);
        add("glm", "https://open.bigmodel.cn/api/paas/v4", "glm-4.6",
            "YOUR_ZHIPU_API_KEY", 120, 128000, true, 78, 0.60, 2.20);
        add("deepseek", "https://api.deepseek.com", "deepseek-chat",
            "YOUR_DEEPSEEK_API_KEY", 300, 128000, true, 92, 0.28, 1.10);
        c.routes = {{"easy", {"qwen"}}, {"middle", {"glm"}}, {"hard", {"deepseek"}}};
        c.strategy = "score";
        return true;
    }
    if (name == "anthropic-mix") {
        c.targets.clear();
        add("local", "http://127.0.0.1:8088", "local-model", "", 120, 32768, true, 50);
        add("claude", "https://api.anthropic.com/v1", "claude-sonnet-4-5",
            "YOUR_ANTHROPIC_API_KEY", 300, 200000, true, 95, 3.0, 15.0, true);
        c.routes = {{"easy", {"local"}}, {"middle", {"local"}}, {"hard", {"claude"}}};
        c.strategy = "score";
        return true;
    }
    log_error("unknown preset '" + name + "'; valid: local-only | china-cloud | anthropic-mix");
    return false;
}

// ───────── 配置写出：给 CLI / config 子命令共用 ─────────
inline json config_to_json(const Config& c) {
    json j = defaultConfig();
    j["host"] = c.host;
    j["port"] = c.port;
    j["judge_backend"] = c.judge_backend;
    j["judge_url"] = c.judge_url;
    j["judge_api_key"] = c.judge_api_key;
    j["judge_model_dir"] = c.judge_model_dir;
    j["judge_vela_dir"] = c.judge_vela_dir;
    j["judge_auto_download"] = c.judge_auto_download;
    j["vela_auto_download"] = c.vela_auto_download;
    j["judge_pool_size"] = c.judge_pool_size;
    j["judge_primitive"] = c.judge_primitive;
    j["judge_confidence_threshold"] = c.judge_confidence_threshold;
    j["judge_timeout_ms"] = c.judge_timeout_ms;
    j["strategy"] = c.strategy;
    j["quality_margin"] = c.quality_margin;
    j["estimated_prompt_tokens"] = c.estimated_prompt_tokens;
    j["estimated_completion_tokens"] = c.estimated_completion_tokens;
    j["complexity_easy_max"] = c.complexity_easy_max;
    j["complexity_middle_max"] = c.complexity_middle_max;
    j["sticky_routing"] = c.sticky_routing;
    j["no_judge"] = c.no_judge;
    j["shadow_mode"] = c.shadow_mode;
    j["shadow_target"] = c.shadow_target;
    j["session_escalation_limit"] = c.session_escalation_limit;
    j["targets"] = json::object();
    for (const auto& [id, t] : c.targets) {
        j["targets"][id] = {
            {"base_url", t.url},
            {"model", t.model},
            {"api_key", t.api_key},
            {"timeout_s", t.timeout_s},
            {"connect_timeout_s", t.connect_timeout_s},
            {"first_byte_timeout_s", t.first_byte_timeout_s},
            {"ctx", t.ctx},
            {"tools", t.tools},
            {"vision", t.vision},
            {"capability", t.capability},
            {"cost_in", t.cost_in},
            {"cost_out", t.cost_out}
        };
        if (t.reasoning.configured()) {
            json r = {{"field", t.reasoning.field}};
            if (t.reasoning.easy) r["easy"] = *t.reasoning.easy;
            if (t.reasoning.middle) r["middle"] = *t.reasoning.middle;
            if (t.reasoning.hard) r["hard"] = *t.reasoning.hard;
            j["targets"][id]["reasoning"] = std::move(r);
        }
    }
    j["routes"] = json::object();
    for (Level lv : kAllLevels) {
        const std::string name = level_name(lv);
        auto it = c.routes.find(name);
        if (it != c.routes.end()) j["routes"][name] = it->second;
        else j["routes"][name] = json::array();
    }
    j["pricing"] = json::object();
    for (const auto& [model, p] : c.pricing) {
        j["pricing"][model] = {{"in", p.in}, {"out", p.out}};
    }
    return j;
}
