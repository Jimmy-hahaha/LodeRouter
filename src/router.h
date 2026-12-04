#pragma once

#define CPPHTTPLIB_OPENSSL_SUPPORT
#include "../include/cpp-httplib/httplib.h"
#include "../include/json/json.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <exception>
#include <iomanip>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>
#include "compress.h"
#include "config.h"
#include "judge.h"
#include "judge_types.h"
#include "log.h"
#include "rules.h"
#include "stats.h"
#include "upstream.h"

using json = nlohmann::json;

// ───────── 路由服务：规则/裁判定档，再按 targets + routes 转发 ─────────
namespace loderouter {

struct Probe {
    bool ok = false;
    std::string detail;
};

inline std::string endpoint_of(const httplib::Client& cli) {
    return cli.host() + ":" + std::to_string(cli.port());
}

// ───────── 可用性探测：只看 /v1/models 是否 200，不解析 body ─────────
inline Probe probe_models(const std::string& base_url, int timeout_s = 5) {
    if (base_url.empty()) return {false, "url is empty"};
    httplib::Client cli(base_url);
    cli.set_connection_timeout(std::min(5, std::max(1, timeout_s)));
    cli.set_read_timeout(std::max(1, timeout_s));
    if (!cli.is_valid()) return {false, "invalid url '" + base_url + "'"};

    auto res = cli.Get("/v1/models");
    if (!res) {
        return {false, "cannot reach " + endpoint_of(cli) + " (" +
                       httplib::to_string(res.error()) + ")"};
    }
    if (res->status != 200) {
        return {false, endpoint_of(cli) + " answered HTTP " +
                       std::to_string(res->status) + " for /v1/models"};
    }
    return {true, {}};
}

// ───────── 端口冲突检查：后端与本机监听地址重合属于配置错误 ─────────
inline bool is_local_host(const std::string& h) {
    return h.empty() || h == "0.0.0.0" || h == "127.0.0.1" || h == "localhost" ||
           h == "::" || h == "::1" || h == "[::1]";
}

inline Probe check_router_port_conflict(const std::string& base_url, const std::string& host,
                                        int port) {
    if (base_url.empty() || !is_local_host(host)) return {true, {}};
    httplib::Client cli(base_url);
    if (!cli.is_valid() || !is_local_host(cli.host()) || cli.port() != port) return {true, {}};
    return {false, endpoint_of(cli) + " is the same address this router listens on (" +
                   host + ":" + std::to_string(port) +
                   "); change port or point it at the real backend"};
}

// ───────── 启动自检：按 url 去重，多个 target 共用一个网关只探一次 ─────────
inline std::vector<Target> distinct_targets(const Config& cfg) {
    std::vector<Target> out;
    std::set<std::string> seen;
    for (const auto& [id, target] : cfg.targets) {
        if (!target.ready()) continue;
        if (seen.insert(target.url).second) out.push_back(target);
    }
    return out;
}

// ───────── 会话状态：粘性、重复问升档、会话预算 ─────────
struct SessionState {
    Level max_level = Level::Easy;
    int escalations = 0;
    std::unordered_map<size_t, int> repeats;
    std::chrono::steady_clock::time_point last_seen = std::chrono::steady_clock::now();
};

inline std::mutex g_sessions_mutex;
inline std::unordered_map<size_t, SessionState> g_sessions;
constexpr size_t kSessionLimit = 2048;

inline size_t conversation_key(const json& messages) {
    std::string anchor;
    for (const auto& m : messages) {
        if (!m.is_object()) continue;
        const std::string role = m.value("role", "");
        anchor += role;
        anchor += '\x1f';
        if (m.contains("content")) anchor += m["content"].dump();
        anchor += '\n';
        if (role == "user") break;
    }
    return std::hash<std::string>{}(anchor);
}

inline size_t question_key(const json& messages) {
    size_t h = conversation_key(messages);
    std::string last;
    if (messages.is_array()) {
        for (auto it = messages.rbegin(); it != messages.rend(); ++it) {
            if (!it->is_object() || it->value("role", "") != "user") continue;
            if (it->contains("content")) last = lode_ctx::content_text((*it)["content"]);
            break;
        }
    }
    h ^= std::hash<std::string>{}(last) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}

inline std::string format_confidence(float confidence) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(2) << confidence;
    return out.str();
}

// ───────── 会话层：先重复问升档，再粘性只升不降，最后会话预算封顶 ─────────
inline JudgeOutcome apply_session(JudgeOutcome decision, const Config& cfg, const json& messages) {
    if (!messages.is_array() || messages.empty()) return decision;
    const size_t key = conversation_key(messages);
    const size_t qkey = question_key(messages);

    std::lock_guard<std::mutex> lock(g_sessions_mutex);
    if (g_sessions.size() > kSessionLimit) g_sessions.clear();
    SessionState& st = g_sessions[key];
    st.last_seen = std::chrono::steady_clock::now();

    const int repeats = ++st.repeats[qkey];
    if (repeats >= 3) {
        const Level before = decision.level;
        decision.level = escalate(decision.level);
        if (decision.level != before) {
            decision.reason = JudgeReason::Repeat;
            decision.detail += "; repeated question " + std::to_string(repeats) + "x";
        }
    }

    if (cfg.sticky_routing && decision.level < st.max_level) {
        decision.level = st.max_level;
        decision.reason = JudgeReason::Sticky;
        decision.detail += "; sticky kept " + std::string(level_name(st.max_level));
    }

    if (decision.level > st.max_level) {
        if (cfg.session_escalation_limit > 0 && st.escalations >= cfg.session_escalation_limit) {
            decision.level = st.max_level;
            decision.detail += "; session escalation limit reached";
        } else {
            st.escalations++;
        }
    }
    st.max_level = max_level(st.max_level, decision.level);
    // 连续分数跟最终档位保持一致：升档后把分数抬到该档中心。
    if (decision.complexity < 0) decision.complexity = default_complexity(decision.level);
    if (decision.level > level_for_complexity(cfg, decision.complexity)) {
        decision.complexity = static_cast<float>(complexity_for_level(cfg, decision.level));
    }
    return decision;
}

// ───────── 连续复杂度：裁判给分后，再用规则特征兜底（代码/报错/数学/长对话） ─────────
inline JudgeOutcome refine_complexity(JudgeOutcome out, const json& reqj,
                                      const lode_ctx::Summary& ctx, const Config& cfg) {
    if (out.complexity < 0.0f) out.complexity = default_complexity(out.level);
    float score = std::clamp(out.complexity, 0.0f, 100.0f);

    const json messages = reqj.value("messages", json::array());
    const std::string user_text = lode_rules::last_user_text(messages);
    const bool code = lode_ctx::contains_any(ctx.text, lode_ctx::error_keys()) ||
                      lode_ctx::contains_any(user_text, lode_rules::code_keys());
    const bool complex_task = lode_ctx::contains_any(user_text, lode_rules::complexity_keys());
    const bool math = lode_ctx::contains_any(user_text, lode_rules::math_keys());
    if (code) score = std::max(score, 72.0f);
    else if (complex_task) score = std::max(score, 70.0f);
    else if (math) score = std::max(score, 45.0f);
    if (ctx.turns >= 6) score = std::min(100.0f, score + 4.0f);
    if (ctx.text.size() > 3000) score = std::min(100.0f, score + 5.0f);

    out.complexity = score;
    out.level = level_for_complexity(cfg, score);
    return out;
}

// ───────── 判定：规则前置 → 裁判 → 失败关键词兜底 ─────────
inline JudgeOutcome decide(const json& reqj, const lode_ctx::Summary& ctx, const Config& cfg) {
    if (cfg.no_judge) {
        return refine_complexity({Level::Easy, JudgeReason::Rule, 0.0f, "signals=[no_judge]"},
                                 reqj, ctx, cfg);
    }
    if (auto rule = lode_rules::apply(reqj, ctx)) {
        return refine_complexity(*rule, reqj, ctx, cfg);
    }
    if (ctx.text.empty()) {
        return refine_complexity(
            {Level::Easy, JudgeReason::Rule, 0.0f, "signals=[empty_context]"}, reqj, ctx, cfg);
    }

    JudgeOutcome out = ask_judge(ctx.text);
    if (out.reason == JudgeReason::JudgeFailed || out.reason == JudgeReason::JudgeTimeout) {
        JudgeOutcome fallback = lode_rules::keyword_fallback(ctx.text);
        fallback.reason = out.reason;
        fallback.detail = out.detail + "; " + fallback.detail;
        return refine_complexity(fallback, reqj, ctx, cfg);
    }
    return refine_complexity(out, reqj, ctx, cfg);
}

inline Level level_for_target(const Config& cfg, const std::string& id) {
    for (Level lv : kAllLevels) {
        auto it = cfg.routes.find(level_name(lv));
        if (it == cfg.routes.end()) continue;
        if (std::find(it->second.begin(), it->second.end(), id) != it->second.end()) return lv;
    }
    return Level::Easy;
}

inline Pricing baseline_pricing(const Config& cfg) {
    if (auto t = first_ready_target(cfg, Level::Hard)) {
        Pricing p = pricing_for(cfg, t->model);
        if (p.configured()) return p;
    }
    Pricing best;
    for (const auto& [model, p] : cfg.pricing) {
        if (p.out > best.out) best = p;
    }
    return best;
}

// ───────── 思考强度注入：客户端没给的字段才补，字段名支持点号路径 ─────────
inline bool json_path_present(const json& j, const std::string& path) {
    if (!j.is_object()) return true;  // 中间节点被客户端占成非对象，视为已设置
    const auto dot = path.find('.');
    const std::string head = path.substr(0, dot);
    if (!j.contains(head)) return false;
    if (dot == std::string::npos) return true;
    return json_path_present(j[head], path.substr(dot + 1));
}

inline void json_set_path(json& j, const std::string& path, const json& value) {
    const auto dot = path.find('.');
    if (dot == std::string::npos) {
        j[path] = value;
        return;
    }
    const std::string head = path.substr(0, dot);
    if (!j.contains(head) || !j[head].is_object()) j[head] = json::object();
    json_set_path(j[head], path.substr(dot + 1), value);
}

// 返回是否真的写入了字段，供日志记录。
inline bool apply_reasoning(json& outgoing, const json& original, const Target& target,
                            Level level) {
    const ReasoningMap& map = target.reasoning;
    if (!map.configured()) return false;
    const json* value = map.for_level(level);
    if (!value) return false;
    if (json_path_present(original, map.field)) return false;  // 客户端显式设置优先
    json_set_path(outgoing, map.field, *value);
    return true;
}

// ───────── 转发：流式带首字节计时与 fallback，非流式保留状态码 ─────────
inline void forward(httplib::Response& res, const httplib::Request& req, const json& reqj,
                    const Config& cfg, Level actual_level, Level would_level,
                    JudgeReason reason, float confidence, const std::string& detail,
                    float complexity = -1.0f, bool need_vision = false,
                    bool need_tools = false,
                    std::optional<Target> forced_target = std::nullopt,
                    std::optional<Level> reasoning_level = std::nullopt) {
    std::vector<Target> targets;
    if (forced_target) {
        targets.push_back(*forced_target);
    } else if (score_strategy_enabled(cfg)) {
        // 连续评分模式：所有 target 按「能力达标 → 成本 → 能力接近度」排序
        targets = rank_targets(cfg, complexity < 0 ? complexity_for_level(cfg, actual_level)
                                                   : complexity,
                               need_vision, need_tools);
    } else {
        for (const auto& t : route_targets(cfg, actual_level)) {
            if (target_supports(t, need_vision, need_tools)) targets.push_back(t);
        }
        if (targets.empty()) {
            targets = rank_targets(cfg, complexity_for_level(cfg, actual_level),
                                   need_vision, need_tools);
        }
    }

    if (targets.empty()) {
        res.status = 502;
        res.set_content(
            "{\"error\":{\"message\":\"no ready backend for this level; check targets/routes\","
            "\"type\":\"api_error\"}}",
            "application/json");
        log_error("no ready backend for " + std::string(level_name(actual_level)));
        return;
    }

    const bool stream = reqj.value("stream", false);
    const Pricing baseline = baseline_pricing(cfg);
    std::string last_error;

    for (const auto& target : targets) {
        httplib::Headers headers;
        if (!target.api_key.empty()) headers.emplace("Authorization", "Bearer " + target.api_key);
        const std::string content_type = req.get_header_value("Content-Type");
        headers.emplace("Content-Type", content_type.empty() ? "application/json" : content_type);
        const std::string accept = req.get_header_value("Accept");
        if (!accept.empty()) headers.emplace("Accept", accept);

        json outgoing = reqj;
        if (!target.model.empty()) outgoing["model"] = target.model;
        const bool reasoning_applied =
            reasoning_level ? apply_reasoning(outgoing, reqj, target, *reasoning_level) : false;
        const std::string body = outgoing.dump();
        const Pricing actual_pricing = pricing_for_target(cfg, target);

        if (stream) {
            auto bridge = post_stream(
                g_clients.acquire(target), target, body, headers,
                [actual_level, target, actual_pricing, baseline](const std::string& tail) {
                    const auto usage = lode_stats::extract_usage(tail);
                    lode_stats::g_stats.record_usage(actual_level, target.id, usage,
                                                     actual_pricing, baseline);
                });

            if (!bridge->wait_first(std::chrono::seconds(target.first_byte_timeout_s))) {
                bridge->abort();
                last_error = "target " + target.id + " sent no first byte within " +
                             std::to_string(target.first_byte_timeout_s) + "s";
                log_error(last_error);
                continue;
            }

            log_info(std::string(level_label(actual_level)) + "(" + level_name(actual_level) +
                     ") -> " + target.id + " @ " + target.url + " model=" + target.model +
                     " reason=" + judge_reason_name(reason) + " conf=" +
                     format_confidence(confidence) + " complexity=" +
                     format_confidence(complexity) +
                     (actual_level != would_level
                          ? " shadow_actual=" + std::string(level_name(actual_level)) +
                                " would_route=" + std::string(level_name(would_level))
                          : "") +
                     (reasoning_applied ? " reasoning=" + target.reasoning.field : "") +
                     " (" + detail + ")");

            const int timeout_s = target.timeout_s;
            res.status = 200;
            res.set_chunked_content_provider(
                "text/event-stream",
                [bridge, timeout_s](size_t, httplib::DataSink& sink) {
                    std::string chunk;
                    if (!bridge->pop(chunk, std::chrono::seconds(timeout_s))) {
                        bridge->abort();
                        sink.done();
                        return true;
                    }
                    if (!sink.write(chunk.data(), chunk.size())) {
                        bridge->abort();
                        return false;
                    }
                    return true;
                });
            return;
        }

        auto handle = g_clients.acquire(target);
        BufferedResponse out = post_buffered(handle, target, body, headers);
        if (out.ok || (out.status >= 400 && out.status < 500)) {
            res.status = out.status;
            res.set_content(out.body, out.content_type);
            const auto usage = lode_stats::extract_usage(out.body);
            lode_stats::g_stats.record_usage(actual_level, target.id, usage, actual_pricing,
                                             baseline);
            log_info(std::string(level_label(actual_level)) + "(" + level_name(actual_level) +
                     ") -> " + target.id + " @ " + target.url + " model=" + target.model +
                     " reason=" + judge_reason_name(reason) + " conf=" +
                     format_confidence(confidence) + " complexity=" +
                     format_confidence(complexity) +
                     (reasoning_applied ? " reasoning=" + target.reasoning.field : "") +
                     " (" + detail + ")");
            return;
        }
        last_error = "target " + target.id + " answered " +
                     (out.status ? "HTTP " + std::to_string(out.status) : out.error);
        log_error(last_error);
    }

    res.status = 504;
    res.set_content("{\"error\":{\"message\":\"" +
                        json(last_error.empty() ? "all targets failed" : last_error).get<std::string>() +
                        "\",\"type\":\"timeout_error\"}}",
                    "application/json");
}

inline void add_model_entry(json& data, const std::string& id, const std::string& owner,
                            const std::optional<Target>& target) {
    json item = {{"id", id}, {"object", "model"}, {"created", 0}, {"owned_by", owner}};
    if (target) {
        item["metadata"] = {
            {"target", target->id},
            {"model", target->model},
            {"ctx", target->ctx},
            {"tools", target->tools},
            {"vision", target->vision},
            {"capability", target->capability},
            {"cost_in", target->cost_in},
            {"cost_out", target->cost_out}
        };
    }
    data.push_back(std::move(item));
}

inline int run_router() {
    const Config startup = config_snapshot();
    if (startup.targets.empty()) {
        log_error("no targets configured; add targets + routes to " + startup.file.string());
    }

    for (const auto& [id, target] : startup.targets) {
        if (target.url.empty()) log_error("targets." + id + ".base_url is empty");
        else if (target.model.empty()) log_error("targets." + id + ".model is empty");
        if (auto c = check_router_port_conflict(target.url, startup.host, startup.port); !c.ok) {
            log_error("targets." + id + ".base_url " + c.detail);
            return 1;
        }
    }
    if (startup.judge_backend == "http") {
        if (auto c = check_router_port_conflict(startup.judge_url, startup.host, startup.port); !c.ok) {
            log_error("judge_url " + c.detail);
            return 1;
        }
    }

    for (const auto& target : distinct_targets(startup)) {
        if (auto p = probe_models(target.url); !p.ok) {
            log_error("target " + target.id + " not reachable: " + p.detail +
                      " (check targets." + target.id + ".base_url)");
        } else {
            log_info("target " + target.id + " is reachable: " + target.url + " -> " +
                     target.model);
        }
    }
    if (startup.judge_backend == "http") {
        if (auto p = probe_models(startup.judge_url); !p.ok)
            log_error("judge not reachable: " + p.detail);
        else
            log_info("judge is reachable: " + startup.judge_url);
    } else if (startup.judge_backend == "vela") {
        if (!lode_vela_judge::init_vela_judge())
            log_warn("vela judge is not ready yet; rules/keywords will be used");
        else
            log_info("vela judge is ready");
    } else {
        if (!lode_judge_laya::init_laya_judge())
            log_warn("judge model is not ready yet; rules/keywords will be used");
        else
            log_info("judge model is ready (" + std::to_string(lode_judge_laya::engine_count()) +
                     " engine(s))");
    }

    httplib::Server svr;
    svr.new_task_queue = [] { return new httplib::ThreadPool(16, 64); };
    svr.set_socket_options([](socket_t sock) {
        httplib::set_socket_opt(sock, SOL_SOCKET, SO_REUSEADDR, 1);
    });
    svr.set_default_headers({
        {"Access-Control-Allow-Origin", "*"},
        {"Access-Control-Allow-Methods", "GET, POST, OPTIONS"},
        {"Access-Control-Allow-Headers", "Content-Type, Authorization"}
    });
    svr.Options("/.*", [](const httplib::Request&, httplib::Response& res) {
        res.status = 204;
    });

    // ───────── 模型列表：固定返回 auto/easy/middle/hard，并带能力标注 ─────────
    svr.Get("/v1/models", [](const httplib::Request&, httplib::Response& res) {
        const Config cfg = config_snapshot();
        json resp = {{"object", "list"}, {"data", json::array()}};
        add_model_entry(resp["data"], "auto", "router", first_ready_target(cfg, Level::Hard));
        for (Level lv : kAllLevels) {
            add_model_entry(resp["data"], level_name(lv),
                            std::string("router-") + level_name(lv),
                            first_ready_target(cfg, lv));
        }
        res.set_content(resp.dump(), "application/json");
    });

    // ───────── 统计页：HTML 给人和浏览器，JSON 给 CLI ─────────
    svr.Get("/stats", [](const httplib::Request& req, httplib::Response& res) {
        const Config cfg = config_snapshot();
        if (req.get_param_value("format") == "json") {
            res.set_content(lode_stats::g_stats.json_text(cfg), "application/json");
        } else {
            res.set_content(lode_stats::g_stats.html(cfg), "text/html; charset=utf-8");
        }
    });
    svr.Get("/metrics", [](const httplib::Request&, httplib::Response& res) {
        res.set_content(lode_stats::g_stats.metrics(), "text/plain; version=0.0.4");
    });
    svr.Get("/", [](const httplib::Request&, httplib::Response& res) {
        res.status = 302;
        res.set_header("Location", "/stats");
    });

    // ───────── 转发接口：model 三路解析 + 规则/裁判 + 影子模式 ─────────
    svr.Post("/v1/chat/completions", [](const httplib::Request& req, httplib::Response& res) {
        try {
            json reqj = json::parse(req.body);
            const Config cfg = config_snapshot();
            lode_stats::g_stats.record_request();

            std::string model = reqj.value("model", "auto");
            if (model.empty()) model = "auto";

            JudgeOutcome decision;
            std::optional<Target> forced;
            std::optional<Level> reasoning_level;  // 仅 auto 判定请求按得分注入思考强度
            bool shadow = false;
            Level would_level = Level::Easy;
            const json messages = reqj.value("messages", json::array());
            const bool need_vision = lode_rules::has_image_block(messages);
            const bool need_tools = lode_rules::has_tools(reqj);

            if (model == "auto") {
                const lode_ctx::Summary ctx = lode_ctx::summarize(messages);
                decision = decide(reqj, ctx, cfg);
                decision = apply_session(decision, cfg, messages);
                decision.requires_vision = decision.requires_vision || need_vision;
                decision.requires_tools = decision.requires_tools || need_tools;
                would_level = decision.level;
                reasoning_level = would_level;
                shadow = cfg.shadow_mode;
                if (shadow) {
                    forced = default_shadow_target(cfg);
                    if (forced) {
                        decision.detail += "; shadow would_route=" +
                                           std::string(level_name(decision.level));
                        decision.level = level_for_target(cfg, forced->id);
                        decision.reason = JudgeReason::Shadow;
                    }
                }
                log_info("decision " + std::string(level_name(decision.level)) +
                         " reason=" + judge_reason_name(decision.reason) +
                         " conf=" + format_confidence(decision.confidence) +
                         " complexity=" + format_confidence(decision.complexity) +
                         " signals=[turn=" + std::to_string(ctx.turns) +
                         ", err=" + std::to_string(ctx.error_patches) +
                         ", tokens=" + std::to_string(ctx.tokens) +
                         (need_vision ? ", vision" : "") +
                         (need_tools ? ", tools" : "") + "]" +
                         (shadow ? " shadow=1 would_route=" +
                                       std::string(level_name(would_level))
                                 : "") +
                         " (" + decision.detail + ")");
            } else if (auto lv = parse_level(model)) {
                decision = {*lv, JudgeReason::Explicit, 1.0f, "model=" + model,
                            static_cast<float>(complexity_for_level(cfg, *lv)), need_vision,
                            need_tools};
                would_level = *lv;
                log_info("decision " + std::string(level_name(*lv)) +
                         " reason=explicit model=" + model +
                         " complexity=" + format_confidence(decision.complexity));
            } else {
                forced = default_shadow_target(cfg);
                if (!forced) {
                    res.status = 502;
                    res.set_content(
                        "{\"error\":{\"message\":\"unknown model and no default target\","
                        "\"type\":\"api_error\"}}",
                        "application/json");
                    lode_stats::g_stats.record_decision(Level::Easy, Level::Easy,
                                                        JudgeReason::NoBackend, false, -1.0f);
                    return;
                }
                decision = {level_for_target(cfg, forced->id), JudgeReason::Passthrough, 1.0f,
                            "model=" + model,
                            static_cast<float>(complexity_for_level(
                                cfg, level_for_target(cfg, forced->id))),
                            need_vision, need_tools};
                would_level = decision.level;
                log_info("decision passthrough model=" + model + " -> " + forced->id);
            }

            lode_stats::g_stats.record_decision(decision.level, would_level,
                                                decision.reason, shadow, decision.complexity);
            forward(res, req, reqj, cfg, decision.level, would_level, decision.reason,
                    decision.confidence, decision.detail, decision.complexity,
                    decision.requires_vision, decision.requires_tools, forced, reasoning_level);
        } catch (const json::exception& e) {
            res.status = 400;
            res.set_content("{\"error\":{\"message\":\"invalid JSON: " +
                                std::string(e.what()) + "\",\"type\":\"invalid_request_error\"}}",
                            "application/json");
        } catch (const std::exception& e) {
            res.status = 500;
            res.set_content("{\"error\":{\"message\":\"" + std::string(e.what()) +
                                "\",\"type\":\"api_error\"}}",
                            "application/json");
        }
    });

    svr.set_exception_handler([](const httplib::Request&, httplib::Response& res,
                                 std::exception_ptr ep) {
        std::string message = "unknown error";
        try {
            if (ep) std::rethrow_exception(ep);
        } catch (const std::exception& e) {
            message = e.what();
        }
        res.status = 500;
        res.set_content("{\"error\":{\"message\":\"" + message + "\",\"type\":\"api_error\"}}",
                        "application/json");
    });

    // ───────── 热重载：mtime 轮询，改档位不用重启 925MB 模型 ─────────
    std::jthread reloader([](std::stop_token stop) {
        while (!stop.stop_requested()) {
            std::this_thread::sleep_for(std::chrono::seconds(2));
            reload_config_if_changed();
        }
    });

    if (!svr.bind_to_port(startup.host, startup.port)) {
        log_error("failed to listen on " + startup.host + ":" + std::to_string(startup.port) +
                  " (port already in use?)");
        return 1;
    }
    log_info("router listening on " + startup.host + ":" + std::to_string(startup.port));
    log_info("stats: http://" + startup.host + ":" + std::to_string(startup.port) + "/stats");
    svr.listen_after_bind();
    return 0;
}

}  // namespace loderouter

inline int run_router() { return loderouter::run_router(); }
