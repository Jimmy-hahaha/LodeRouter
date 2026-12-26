#pragma once
#include <cstdlib>
#include <string>
#include <vector>
#include <memory>
#include "spdlog/spdlog.h"
#include "../include/spdlog/sinks/basic_file_sink.h"
#include "../include/spdlog/sinks/null_sink.h"
#include "../include/spdlog/sinks/stdout_color_sinks.h"

// ───────── 日志：默认只写终端，不落盘；设 LODE_LOG_FILE 才写文件，LODE_LOG_CONSOLE=0 可关终端 ─────────
inline std::string logFilePath() {
    if (const char* env = std::getenv("LODE_LOG_FILE"); env && *env) {
        return env;
    }
    return {};
}

inline void init_logger(spdlog::level::level_enum level = spdlog::level::info) {
    std::vector<spdlog::sink_ptr> sinks;
    const std::string file = logFilePath();
    if (!file.empty()) {
        try {
            sinks.push_back(std::make_shared<spdlog::sinks::basic_file_sink_mt>(file));
        } catch (const spdlog::spdlog_ex&) {
        }
    }

    const char* console_env = std::getenv("LODE_LOG_CONSOLE");
    bool console = !(console_env && (std::string(console_env) == "0" ||
                                     std::string(console_env) == "off"));
    if (console) {
        sinks.push_back(std::make_shared<spdlog::sinks::stderr_color_sink_mt>());
    }
    if (sinks.empty()) {
        sinks.push_back(std::make_shared<spdlog::sinks::null_sink_mt>());
    }

    auto logger = std::make_shared<spdlog::logger>("router", sinks.begin(), sinks.end());
    logger->set_pattern("[%Y-%m-%d %H:%M:%S.%e] [%^%l%$] %v");
    logger->set_level(level);
    logger->flush_on(spdlog::level::warn);
    spdlog::register_logger(logger);
}

// ───────── 输出封装：info / warn / error 三个级别，统一走 "router" logger ─────────
inline void log_info(const std::string& msg) {
    auto logger = spdlog::get("router");
    if (logger) logger->info("{}", msg);
    else spdlog::info("{}", msg);
}

inline void log_warn(const std::string& msg) {
    auto logger = spdlog::get("router");
    if (logger) logger->warn("{}", msg);
    else spdlog::warn("{}", msg);
}

inline void log_error(const std::string& msg) {
    auto logger = spdlog::get("router");
    if (logger) logger->error("{}", msg);
    else spdlog::error("{}", msg);
}
