#pragma once

#include <optional>
#include <string>
#include <vector>
#include "../include/json/json.hpp"
#include "compress.h"
#include "config.h"
#include "judge_types.h"

using json = nlohmann::json;

// ───────── 规则前置：不跑裁判也能定档的请求，先在这里分掉 ─────────
namespace lode_rules {

inline const std::vector<std::string>& code_keys() {
    static const std::vector<std::string> k = {
        "代码", "编程", "函数", "编译", "调试", "重构", "接口", "数据库", "依赖",
        "报错", "异常", "堆栈", "单元测试", "算法", "脚本", "仓库", "部署",
        "python", "Python", "c++", "C++", "javascript", "TypeScript", "react", "React",
        "sql", "SQL", "git", "Git", "docker", "Docker", "api", "API", "bug", "Bug",
        "debug", "compile", "refactor", "function", "class", "import", "npm", "cmake",
        "undefined", "exception", "traceback", "segmentation", "panic"
    };
    return k;
}

inline const std::vector<std::string>& math_keys() {
    static const std::vector<std::string> k = {
        "数学", "计算", "算一下", "方程", "代数", "几何", "概率", "统计", "积分", "导数",
        "证明", "定理", "矩阵", "向量", "函数图像", "求值", "等于多少", "多少", "求解",
        "math", "algebra", "geometry", "probability", "calculus", "integral", "derivative",
        "proof", "theorem", "matrix", "equation", "solve", "compute"
    };
    return k;
}

inline const std::vector<std::string>& chitchat_keys() {
    static const std::vector<std::string> k = {
        "你好", "您好", "hi", "Hi", "hello", "Hello", "谢谢", "在吗", "聊天", "心情",
        "陪我", "早安", "晚安", "哈哈", "再见", "thanks", "thank you", "how are you"
    };
    return k;
}

inline const std::vector<std::string>& complexity_keys() {
    static const std::vector<std::string> k = {
        "设计", "架构", "分布式", "并发", "一致性", "优化", "重构", "证明", "算法",
        "从零", "完整实现", "系统", "协议", "编译器", "数据库", "迁移", "压测",
        "architecture", "distributed", "concurrent", "consistency", "optimize",
        "refactor", "prove", "compiler", "protocol", "migration", "benchmark"
    };
    return k;
}

inline bool has_tools(const json& req) {
    if (!req.is_object()) return false;
    if (req.contains("tools") && req["tools"].is_array() && !req["tools"].empty()) return true;
    if (req.contains("tool_choice")) return true;
    const auto messages = req.value("messages", json::array());
    if (!messages.is_array()) return false;
    for (const auto& m : messages) {
        if (!m.is_object()) continue;
        if (m.value("role", "") == "tool") return true;
        if (m.contains("tool_calls")) return true;
    }
    return false;
}

inline bool has_image_block(const json& messages) {
    if (!messages.is_array()) return false;
    for (const auto& m : messages) {
        if (!m.is_object() || !m.contains("content")) continue;
        if (m["content"].is_array()) {
            for (const auto& part : m["content"]) {
                if (!part.is_object()) continue;
                const std::string type = part.value("type", "");
                if (type.find("image") != std::string::npos || part.contains("image_url")) return true;
            }
        } else if (m["content"].is_string()) {
            const std::string text = m["content"].get<std::string>();
            if (text.find("data:image/") != std::string::npos) return true;
        }
    }
    return false;
}

inline std::string last_user_text(const json& messages) {
    if (!messages.is_array()) return {};
    for (auto it = messages.rbegin(); it != messages.rend(); ++it) {
        if (!it->is_object() || it->value("role", "") != "user") continue;
        if (it->contains("content")) return lode_ctx::content_text((*it)["content"]);
    }
    return {};
}

inline constexpr float kEasyComplexity = 20.0f;
inline constexpr float kMiddleComplexity = 55.0f;
inline constexpr float kHardComplexity = 88.0f;

// ───────── 规则入口：命中返回结果，未命中返回 nullopt 交给裁判 ─────────
inline std::optional<JudgeOutcome> apply(const json& req, const lode_ctx::Summary& ctx) {
    const json messages = req.value("messages", json::array());
    const bool image = has_image_block(messages);
    const bool tools = has_tools(req);

    if (image) {
        JudgeOutcome out{Level::Hard, JudgeReason::Rule, 1.0f, "signals=[image_block]",
                         kHardComplexity, true, tools};
        return out;
    }

    const bool has_error = ctx.error_patches > 0 ||
                           lode_ctx::contains_any(ctx.text, lode_ctx::error_keys());
    if (has_error) {
        return JudgeOutcome{Level::Hard, JudgeReason::Rule, 1.0f,
                            "signals=[error_block, err=" + std::to_string(ctx.error_patches) + "]",
                            kHardComplexity, false, tools};
    }

    if (tools) {
        return JudgeOutcome{Level::Middle, JudgeReason::Rule, 1.0f,
                            "signals=[tools, turn=" + std::to_string(ctx.turns) + "]",
                            kMiddleComplexity, false, true};
    }

    const std::string user_text = last_user_text(messages);
    const bool short_request = ctx.turns <= 1 && user_text.size() <= 120;
    const bool constrained = lode_ctx::contains_any(ctx.text, lode_ctx::constraint_keys());
    const bool looks_code = lode_ctx::contains_any(user_text, code_keys());
    const bool looks_math = lode_ctx::contains_any(user_text, math_keys());
    const bool small_talk = lode_ctx::contains_any(user_text, chitchat_keys());
    if (short_request && !constrained && !looks_code && !looks_math &&
        (user_text.size() <= 30 || small_talk)) {
        return JudgeOutcome{Level::Easy, JudgeReason::Rule, 1.0f,
                            "signals=[small_talk, no_constraints, no_code_or_math]",
                            kEasyComplexity};
    }

    return std::nullopt;
}

// ───────── 裁判不可用时的关键词兜底：宁可保守，也不要让服务挂掉 ─────────
inline JudgeOutcome keyword_fallback(const std::string& text) {
    if (lode_ctx::contains_any(text, lode_ctx::error_keys()) ||
        lode_ctx::contains_any(text, code_keys())) {
        return {Level::Hard, JudgeReason::Rule, 0.0f, "keyword fallback: error/code",
                kHardComplexity};
    }
    if (lode_ctx::contains_any(text, math_keys())) {
        return {Level::Middle, JudgeReason::Rule, 0.0f, "keyword fallback: math",
                kMiddleComplexity};
    }
    return {Level::Easy, JudgeReason::Rule, 0.0f, "keyword fallback: chitchat",
            kEasyComplexity};
}

}  // namespace lode_rules
