#pragma once

#define CPPHTTPLIB_OPENSSL_SUPPORT
#include "../include/cpp-httplib/httplib.h"
#include "../include/json/json.hpp"
#include <algorithm>
#include <cctype>
#include <string>
#include "config.h"
#include "judge_laya.h"
#include "judge_types.h"
#include "log.h"
#include "vela_judge.h"

using json = nlohmann::json;

// ───────── http 裁判：调 judge_url 上的 OpenAI 兼容接口，按回复里的词判类别 ─────────
inline JudgeOutcome ask_judge_http(const std::string& input) {
    const Config c = config_snapshot();
    if (c.judge_url.empty()) {
        return {Level::Easy, JudgeReason::JudgeFailed, 0.0f, "judge_url is empty"};
    }

    json req = {
        {"messages", {
            {{"role", "user"}, {"content", "给下面的请求分类，只回答一个词：chitchat(闲聊)、math(数学)、code(代码)。\n请求：" + input}}
        }},
        {"max_tokens", 5}
    };
    httplib::Headers headers;
    if (!c.judge_api_key.empty()) { headers.emplace("Authorization", "Bearer " + c.judge_api_key); }
    httplib::Client cli(c.judge_url);
    cli.set_connection_timeout(5);
    cli.set_read_timeout(std::max(1, (c.judge_timeout_ms + 999) / 1000));
    auto res = cli.Post("/v1/chat/completions", headers, req.dump(), "application/json");
    if (!res) {
        log_error("judge unreachable: " + c.judge_url + " (" + httplib::to_string(res.error()) + ")");
        return {Level::Easy, JudgeReason::JudgeFailed, 0.0f, "judge unreachable"};
    }
    if (res->status != 200) {
        log_error("judge answered HTTP " + std::to_string(res->status) + ": " + c.judge_url);
        return {Level::Easy, JudgeReason::JudgeFailed, 0.0f,
                "judge HTTP " + std::to_string(res->status)};
    }
    try {
        auto resp = json::parse(res->body);
        std::string result = resp["choices"][0]["message"]["content"];
        std::transform(result.begin(), result.end(), result.begin(),
                       [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
        if (result.find("code") != std::string::npos)
            return {Level::Hard, JudgeReason::Ok, 1.0f, "http judge: code"};
        if (result.find("math") != std::string::npos)
            return {Level::Middle, JudgeReason::Ok, 1.0f, "http judge: math"};
        if (result.find("chitchat") != std::string::npos)
            return {Level::Easy, JudgeReason::Ok, 1.0f, "http judge: chitchat"};
        log_error("judge returned an unknown category: " + result);
    } catch (const std::exception& e) {
        log_error("judge response parse failed: " + std::string(e.what()));
    }
    return {Level::Easy, JudgeReason::JudgeFailed, 0.0f, "judge returned no usable category"};
}

// ───────── 裁判分派：按 judge_backend 选本地 laya / vela 或 http 接口 ─────────
inline JudgeOutcome ask_judge(const std::string& input) {
    const Config c = config_snapshot();
    if (c.judge_backend == "http") return ask_judge_http(input);
    if (c.judge_backend == "vela") {
        return lode_vela_judge::ask_vela(input, c.judge_confidence_threshold);
    }
    return lode_judge_laya::ask_judge_laya(
        input, c.judge_primitive, c.judge_confidence_threshold, c.judge_timeout_ms);
}
