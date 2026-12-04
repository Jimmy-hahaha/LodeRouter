#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <iomanip>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include "../include/json/json.hpp"
#include "config.h"
#include "judge_types.h"

using json = nlohmann::json;

// ───────── 统计：请求量、分档、原因、token、实际/基线成本 ─────────
namespace lode_stats {

struct Usage {
    int64_t prompt = 0;
    int64_t completion = 0;
    bool ok = false;
};

inline Usage usage_from_json(const json& j) {
    Usage u;
    if (!j.is_object() || !j.contains("usage") || !j["usage"].is_object()) return u;
    const auto& use = j["usage"];
    if (use.contains("prompt_tokens") && use["prompt_tokens"].is_number_integer())
        u.prompt = use["prompt_tokens"].get<int64_t>();
    if (use.contains("completion_tokens") && use["completion_tokens"].is_number_integer())
        u.completion = use["completion_tokens"].get<int64_t>();
    u.ok = use.contains("prompt_tokens") || use.contains("completion_tokens");
    return u;
}

inline Usage extract_usage(const std::string& body) {
    Usage last;
    try {
        auto j = json::parse(body);
        Usage u = usage_from_json(j);
        if (u.ok) return u;
    } catch (...) {
        // SSE / partial body: fall through.
    }

    std::size_t pos = 0;
    while ((pos = body.find("data:", pos)) != std::string::npos) {
        pos += 5;
        std::size_t end = body.find('\n', pos);
        if (end == std::string::npos) end = body.size();
        std::string line = body.substr(pos, end - pos);
        while (!line.empty() && (line.front() == ' ' || line.front() == '\r')) line.erase(line.begin());
        if (line != "[DONE]" && !line.empty()) {
            try {
                auto j = json::parse(line);
                Usage u = usage_from_json(j);
                if (u.ok) last = u;
            } catch (...) {
            }
        }
        pos = end;
    }
    if (last.ok) return last;

    // 有些后端把 usage 放在最后一个对象里，但没有 data: 前缀。
    const std::size_t key = body.rfind("\"usage\"");
    if (key != std::string::npos) {
        const std::size_t brace = body.find('{', key);
        if (brace != std::string::npos) {
            int depth = 0;
            bool in_string = false;
            bool escaped = false;
            for (std::size_t i = brace; i < body.size(); ++i) {
                const char ch = body[i];
                if (in_string) {
                    if (escaped) escaped = false;
                    else if (ch == '\\') escaped = true;
                    else if (ch == '"') in_string = false;
                    continue;
                }
                if (ch == '"') in_string = true;
                else if (ch == '{') ++depth;
                else if (ch == '}') {
                    if (--depth == 0) {
                        try {
                            auto j = json::parse(body.substr(brace, i - brace + 1));
                            return usage_from_json(j);
                        } catch (...) {
                            break;
                        }
                    }
                }
            }
        }
    }
    return last;
}

inline double cost_of(const Usage& u, const Pricing& p) {
    return (static_cast<double>(u.prompt) * p.in + static_cast<double>(u.completion) * p.out) /
           1'000'000.0;
}

struct LevelStats {
    uint64_t requests = 0;
    uint64_t prompt_tokens = 0;
    uint64_t completion_tokens = 0;
    double actual_cost = 0.0;
    double baseline_cost = 0.0;
};

struct Snapshot {
    std::chrono::system_clock::time_point started = std::chrono::system_clock::now();
    uint64_t requests = 0;
    uint64_t shadow_requests = 0;
    std::array<uint64_t, 3> routed{};
    std::array<uint64_t, 3> would_route{};
    std::unordered_map<std::string, uint64_t> reasons;
    std::unordered_map<std::string, LevelStats> levels;
    std::unordered_map<std::string, LevelStats> targets;
    uint64_t prompt_tokens = 0;
    uint64_t completion_tokens = 0;
    double actual_cost = 0.0;
    double baseline_cost = 0.0;
    uint64_t usage_samples = 0;
    double complexity_sum = 0.0;
    uint64_t complexity_count = 0;
    std::array<uint64_t, 5> complexity_buckets{};  // 0-20,20-40,40-60,60-80,80-100
};

class Stats {
public:
    void record_request() {
        std::lock_guard<std::mutex> lock(mutex_);
        roll_day_locked();
        snap_.requests++;
    }

    void record_decision(Level actual, Level would, JudgeReason reason, bool shadow,
                         float complexity = -1.0f) {
        std::lock_guard<std::mutex> lock(mutex_);
        roll_day_locked();
        if (shadow) snap_.shadow_requests++;
        snap_.routed[static_cast<std::size_t>(actual)]++;
        snap_.would_route[static_cast<std::size_t>(would)]++;
        snap_.reasons[judge_reason_name(reason)]++;
        if (complexity >= 0.0f) {
            const double c = std::clamp(static_cast<double>(complexity), 0.0, 100.0);
            snap_.complexity_sum += c;
            snap_.complexity_count++;
            const std::size_t bucket = std::min<std::size_t>(4, static_cast<std::size_t>(c / 20.0));
            snap_.complexity_buckets[bucket]++;
        }
    }

    void record_usage(Level level, const std::string& target_id, const Usage& usage,
                      const Pricing& actual_pricing, const Pricing& baseline_pricing) {
        if (!usage.ok) return;
        std::lock_guard<std::mutex> lock(mutex_);
        roll_day_locked();
        auto& ls = snap_.levels[level_name(level)];
        auto& ts = snap_.targets[target_id];
        ls.requests++;
        ts.requests++;
        ls.prompt_tokens += static_cast<uint64_t>(std::max<int64_t>(0, usage.prompt));
        ls.completion_tokens += static_cast<uint64_t>(std::max<int64_t>(0, usage.completion));
        ts.prompt_tokens += static_cast<uint64_t>(std::max<int64_t>(0, usage.prompt));
        ts.completion_tokens += static_cast<uint64_t>(std::max<int64_t>(0, usage.completion));
        const double actual = cost_of(usage, actual_pricing);
        const double baseline = cost_of(usage, baseline_pricing);
        ls.actual_cost += actual;
        ls.baseline_cost += baseline;
        ts.actual_cost += actual;
        ts.baseline_cost += baseline;
        snap_.prompt_tokens += static_cast<uint64_t>(std::max<int64_t>(0, usage.prompt));
        snap_.completion_tokens += static_cast<uint64_t>(std::max<int64_t>(0, usage.completion));
        snap_.actual_cost += actual;
        snap_.baseline_cost += baseline;
        snap_.usage_samples++;
    }

    Snapshot snapshot() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return snap_;
    }

    std::string html(const Config& cfg) const {
        const Snapshot s = snapshot();
        const double saved = s.baseline_cost > 0.0
                                 ? (s.baseline_cost - s.actual_cost) / s.baseline_cost * 100.0
                                 : 0.0;
        std::ostringstream out;
        out << "<!doctype html><html lang=\"zh-CN\"><head><meta charset=\"utf-8\">"
            << "<meta http-equiv=\"refresh\" content=\"10\">"
            << "<title>LodeRouter /stats</title><style>"
            << "body{font-family:ui-sans-serif,system-ui,sans-serif;background:#f6f5f1;color:#20201d;"
            << "margin:0;padding:32px}main{max-width:1040px;margin:auto}h1{font-size:24px;margin:0 0 4px}"
            << ".muted{color:#777}table{border-collapse:collapse;width:100%;margin:16px 0;background:#fff;"
            << "border:1px solid #e4e0d8}th,td{padding:10px 12px;border-bottom:1px solid #eee;text-align:left}"
            << "th{background:#faf9f6;font-weight:600}.grid{display:grid;grid-template-columns:repeat(4,1fr);"
            << "gap:12px;margin:20px 0}.card{background:#fff;border:1px solid #e4e0d8;padding:14px;border-radius:8px}"
            << ".num{font-size:24px;font-weight:700}.ok{color:#176b3a}.warn{color:#9a5b00}"
            << "</style></head><body><main>";
        out << "<h1>LodeRouter</h1><div class=\"muted\">自 " << time_point_text(s.started)
            << " 起 · 配置 " << cfg.file.string() << "</div>";
        out << "<div class=\"grid\">";
        card(out, "请求数", std::to_string(s.requests));
        card(out, "影子请求", std::to_string(s.shadow_requests));
        card(out, "实际成本", money(s.actual_cost));
        card(out, "节省", s.baseline_cost > 0.0 ? money(s.baseline_cost - s.actual_cost) + " (" +
                                                    fixed(saved, 1) + "%)"
                                              : "n/a");
        out << "</div>";

        out << "<h2>分档</h2><table><tr><th>档位</th><th>请求</th><th>Prompt tokens</th>"
               "<th>Completion tokens</th><th>实际成本</th><th>基线成本</th></tr>";
        for (Level lv : kAllLevels) {
            const auto idx = static_cast<std::size_t>(lv);
            const LevelStats empty;
            auto it = s.levels.find(level_name(lv));
            const LevelStats& ls = it == s.levels.end() ? empty : it->second;
            out << "<tr><td>" << level_name(lv) << " (" << level_label(lv) << ")</td><td>"
                << s.routed[idx] << "</td><td>" << ls.prompt_tokens
                << "</td><td>" << ls.completion_tokens << "</td><td>"
                << money(ls.actual_cost) << "</td><td>"
                << money(ls.baseline_cost) << "</td></tr>";
        }
        out << "<tr><td><b>合计</b></td><td><b>" << s.requests << "</b></td><td>"
            << s.prompt_tokens << "</td><td>" << s.completion_tokens << "</td><td>"
            << money(s.actual_cost) << "</td><td>" << money(s.baseline_cost) << "</td></tr></table>";

        out << "<h2>判定原因</h2><table><tr><th>reason</th><th>次数</th></tr>";
        for (const auto& [reason, count] : s.reasons) {
            out << "<tr><td>" << reason << "</td><td>" << count << "</td></tr>";
        }
        out << "</table>";

        out << "<h2>目标成本</h2><table><tr><th>target</th><th>用量样本</th><th>Prompt</th>"
               "<th>Completion</th><th>实际成本</th><th>基线成本</th></tr>";
        for (const auto& [target, ls] : s.targets) {
            out << "<tr><td>" << target << "</td><td>" << ls.requests << "</td><td>"
                << ls.prompt_tokens << "</td><td>" << ls.completion_tokens << "</td><td>"
                << money(ls.actual_cost) << "</td><td>" << money(ls.baseline_cost) << "</td></tr>";
        }
        out << "</table>";
        out << "<p class=\"muted\">usage 样本 " << s.usage_samples
            << " · 影子模式 " << (cfg.shadow_mode ? "开" : "关")
            << " · 裁判 " << cfg.judge_backend << " · <a href=\"/metrics\">/metrics</a></p>";
        out << "</main></body></html>";
        return out.str();
    }

    std::string json_text(const Config& cfg) const {
        const Snapshot s = snapshot();
        json j;
        j["started_at"] = time_point_text(s.started);
        j["requests"] = s.requests;
        j["shadow_requests"] = s.shadow_requests;
        j["routed"] = {{"easy", s.routed[0]}, {"middle", s.routed[1]}, {"hard", s.routed[2]}};
        j["would_route"] = {{"easy", s.would_route[0]},
                            {"middle", s.would_route[1]},
                            {"hard", s.would_route[2]}};
        j["reasons"] = s.reasons;
        j["prompt_tokens"] = s.prompt_tokens;
        j["completion_tokens"] = s.completion_tokens;
        j["actual_cost"] = s.actual_cost;
        j["baseline_cost"] = s.baseline_cost;
        j["saved"] = s.baseline_cost - s.actual_cost;
        j["saved_pct"] = s.baseline_cost > 0.0 ? (s.baseline_cost - s.actual_cost) / s.baseline_cost * 100.0 : 0.0;
        j["usage_samples"] = s.usage_samples;
        j["complexity_avg"] = s.complexity_count ? s.complexity_sum / s.complexity_count : 0.0;
        j["complexity_buckets"] = s.complexity_buckets;
        j["levels"] = json::object();
        for (const auto& [level, ls] : s.levels) {
            j["levels"][level] = {{"requests", ls.requests},
                                  {"prompt_tokens", ls.prompt_tokens},
                                  {"completion_tokens", ls.completion_tokens},
                                  {"actual_cost", ls.actual_cost},
                                  {"baseline_cost", ls.baseline_cost}};
        }
        j["targets"] = json::object();
        for (const auto& [target, ls] : s.targets) {
            j["targets"][target] = {{"requests", ls.requests},
                                    {"prompt_tokens", ls.prompt_tokens},
                                    {"completion_tokens", ls.completion_tokens},
                                    {"actual_cost", ls.actual_cost},
                                    {"baseline_cost", ls.baseline_cost}};
        }
        j["shadow_mode"] = cfg.shadow_mode;
        j["judge_backend"] = cfg.judge_backend;
        j["config_file"] = cfg.file.string();
        return j.dump(2);
    }

    std::string metrics() const {
        const Snapshot s = snapshot();
        std::ostringstream out;
        out << "# HELP loderouter_requests_total Total requests handled.\n"
            << "# TYPE loderouter_requests_total counter\n"
            << "loderouter_requests_total " << s.requests << "\n"
            << "# HELP loderouter_shadow_requests_total Requests handled in shadow mode.\n"
            << "# TYPE loderouter_shadow_requests_total counter\n"
            << "loderouter_shadow_requests_total " << s.shadow_requests << "\n";
        for (Level lv : kAllLevels) {
            const auto idx = static_cast<std::size_t>(lv);
            out << "loderouter_routed_total{level=\"" << level_name(lv) << "\"} "
                << s.routed[idx] << "\n";
            out << "loderouter_would_route_total{level=\"" << level_name(lv) << "\"} "
                << s.would_route[idx] << "\n";
        }
        for (const auto& [reason, count] : s.reasons) {
            out << "loderouter_judge_reason_total{reason=\"" << prom_escape(reason) << "\"} "
                << count << "\n";
        }
        out << "loderouter_tokens_total{kind=\"prompt\"} " << s.prompt_tokens << "\n"
            << "loderouter_tokens_total{kind=\"completion\"} " << s.completion_tokens << "\n"
            << "loderouter_cost_usd_total{kind=\"actual\"} " << fixed(s.actual_cost, 6) << "\n"
            << "loderouter_cost_usd_total{kind=\"baseline\"} " << fixed(s.baseline_cost, 6) << "\n"
            << "loderouter_usage_samples_total " << s.usage_samples << "\n"
            << "loderouter_complexity_avg " << fixed(s.complexity_count ? s.complexity_sum / s.complexity_count : 0.0, 2) << "\n";
        return out.str();
    }

private:
    static std::string fixed(double v, int digits) {
        std::ostringstream o;
        o << std::fixed << std::setprecision(digits) << v;
        return o.str();
    }
    static std::string money(double v) { return "$" + fixed(v, 6); }
    static std::string prom_escape(const std::string& s) {
        std::string out;
        for (char c : s) {
            if (c == '\\' || c == '"') out += '\\';
            out += c;
        }
        return out;
    }
    static std::string time_point_text(std::chrono::system_clock::time_point tp) {
        std::time_t t = std::chrono::system_clock::to_time_t(tp);
        std::tm tm{};
#if defined(_WIN32)
        localtime_s(&tm, &t);
#else
        localtime_r(&t, &tm);
#endif
        char buf[32];
        std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &tm);
        return buf;
    }
    static void card(std::ostringstream& out, const std::string& label, const std::string& value) {
        out << "<div class=\"card\"><div class=\"muted\">" << label
            << "</div><div class=\"num\">" << value << "</div></div>";
    }
    static std::string today() {
        std::time_t t = std::time(nullptr);
        std::tm tm{};
#if defined(_WIN32)
        localtime_s(&tm, &t);
#else
        localtime_r(&t, &tm);
#endif
        char buf[16];
        std::strftime(buf, sizeof(buf), "%Y-%m-%d", &tm);
        return buf;
    }
    void roll_day_locked() {
        const std::string now = today();
        if (day_.empty()) {
            day_ = now;
            return;
        }
        if (day_ == now) return;
        day_ = now;
        const auto started = snap_.started;
        snap_ = Snapshot{};
        snap_.started = started;
    }

    mutable std::mutex mutex_;
    Snapshot snap_;
    std::string day_;
};

inline Stats g_stats;

}  // namespace lode_stats
