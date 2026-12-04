#pragma once

#include <string>
#include "config.h"

// ───────── 判定原因：日志和统计都按这个分类，不再用“失败一律 easy”糊过去 ─────────
enum class JudgeReason {
    Ok,
    Rule,
    LowConfidence,
    Repeat,
    JudgeFailed,
    JudgeTimeout,
    NoBackend,
    Explicit,
    Sticky,
    Shadow,
    Passthrough,
};

inline const char* judge_reason_name(JudgeReason r) {
    switch (r) {
        case JudgeReason::Ok:            return "judge";
        case JudgeReason::Rule:          return "rule";
        case JudgeReason::LowConfidence: return "low_confidence";
        case JudgeReason::Repeat:        return "repeat";
        case JudgeReason::JudgeFailed:   return "judge_failed";
        case JudgeReason::JudgeTimeout:  return "judge_timeout";
        case JudgeReason::NoBackend:     return "no_backend";
        case JudgeReason::Explicit:      return "explicit";
        case JudgeReason::Sticky:        return "sticky";
        case JudgeReason::Shadow:        return "shadow";
        case JudgeReason::Passthrough:   return "passthrough";
    }
    return "unknown";
}

struct JudgeOutcome {
    Level level = Level::Easy;
    JudgeReason reason = JudgeReason::JudgeFailed;
    float confidence = 0.0f;
    std::string detail;
    // 连续复杂度（0–100）；-1 表示裁判没有给出，按档位中心补齐。
    float complexity = -1.0f;
    bool requires_vision = false;
    bool requires_tools = false;
};
