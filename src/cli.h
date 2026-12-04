#pragma once

#include <algorithm>
#include <cstdlib>
#include <string>
#include "CLI/CLI.hpp"
#include "commands.h"
#include "config.h"
#include "log.h"
#include "router.h"
#include "ui.h"

namespace lode_cli {

inline spdlog::level::level_enum parse_log_level(const std::string& value) {
    if (value == "trace") return spdlog::level::trace;
    if (value == "debug") return spdlog::level::debug;
    if (value == "info") return spdlog::level::info;
    if (value == "warn" || value == "warning") return spdlog::level::warn;
    if (value == "error") return spdlog::level::err;
    if (value == "off" || value == "none") return spdlog::level::off;
    return spdlog::level::info;
}

inline void apply_overrides(Config& c, int port, const std::string& host,
                            const std::string& model_dir, int pool_size, bool no_judge,
                            bool shadow, const std::string& shadow_target,
                            const std::string& preset, const std::string& backend,
                            const std::string& model_easy, const std::string& model_middle,
                            const std::string& model_hard, const std::string& judge,
                            const std::string& vela_dir, const std::string& strategy,
                            double quality_margin) {
    if (port > 0) c.port = port;
    if (!host.empty()) c.host = host;
    if (!model_dir.empty()) c.judge_model_dir = model_dir;
    if (!vela_dir.empty()) c.judge_vela_dir = vela_dir;
    if (pool_size > 0) c.judge_pool_size = std::clamp(pool_size, 1, 8);
    if (!judge.empty()) {
        if (judge == "laya" || judge == "vela" || judge == "http") c.judge_backend = judge;
        else log_error("unknown --judge '" + judge + "'; valid: laya | vela | http");
    }
    if (!strategy.empty()) {
        if (strategy == "auto" || strategy == "tier" || strategy == "score") c.strategy = strategy;
        else log_error("unknown --strategy '" + strategy + "'; valid: auto | tier | score");
    }
    if (quality_margin >= 0.0) c.quality_margin = std::min(100.0, quality_margin);
    if (no_judge) c.no_judge = true;
    if (shadow) c.shadow_mode = true;
    if (!shadow_target.empty()) c.shadow_target = shadow_target;

    if (!preset.empty()) {
        if (!apply_preset(c, preset)) {
            log_error("preset '" + preset + "' could not be applied");
        }
    }

    if (!backend.empty()) {
        struct LevelModel {
            Level level;
            const std::string& model;
        };
        const LevelModel models[] = {
            {Level::Easy, model_easy}, {Level::Middle, model_middle}, {Level::Hard, model_hard}};
        c.targets.clear();
        c.routes.clear();
        for (const auto& item : models) {
            Target t;
            t.id = std::string("cli-") + level_name(item.level);
            t.url = backend;
            t.model = item.model.empty() ? std::string("model-") + level_name(item.level) : item.model;
            t.timeout_s = 300;
            t.ctx = 32768;
            t.tools = true;
            c.targets[t.id] = t;
            c.routes[level_name(item.level)] = {t.id};
        }
    } else if (!model_easy.empty() || !model_middle.empty() || !model_hard.empty()) {
        auto set_model = [&](Level lv, const std::string& model) {
            if (model.empty()) return;
            auto it = c.routes.find(level_name(lv));
            if (it == c.routes.end() || it->second.empty()) return;
            auto tit = c.targets.find(it->second.front());
            if (tit != c.targets.end()) tit->second.model = model;
        };
        set_model(Level::Easy, model_easy);
        set_model(Level::Middle, model_middle);
        set_model(Level::Hard, model_hard);
    }
}

inline int run_cli(int argc, char** argv) {
    CLI::App app{"LodeRouter · 先判断类别，再挑模型", "LodeRouter"};
    app.set_version_flag("-V,--version", "1.0.0");
    app.require_subcommand(0, 1);

    std::string config_path;
    int verbose = 0;
    std::string log_level = "info";
    app.add_option("-c,--config", config_path, "配置文件（env: LODEROUTER_CONFIG）")
        ->envname("LODEROUTER_CONFIG");
    app.add_flag("-v,--verbose", verbose, "详细日志（可重复：-vv 更详细）");
    app.add_option("--log-level", log_level, "trace|debug|info|warn|error|off");

    // ───────── serve ─────────
    auto* serve = app.add_subcommand("serve", "启动路由服务（默认子命令）");
    int port = 0;
    std::string host;
    std::string model_dir;
    int pool_size = 0;
    bool no_judge = false;
    bool shadow = false;
    std::string shadow_target;
    std::string preset;
    std::string backend;
    std::string model_easy;
    std::string model_middle;
    std::string model_hard;
    std::string judge;
    std::string vela_dir;
    std::string strategy;
    double quality_margin = -1.0;
    serve->add_option("-p,--port", port, "监听端口（默认 8080）");
    serve->add_option("--host", host, "监听地址（默认 127.0.0.1）");
    serve->add_option("--model-dir", model_dir, "laya 裁判模型目录");
    serve->add_option("--judge", judge, "裁判后端：laya | vela | http");
    serve->add_option("--vela-dir", vela_dir, "Vela 3.1 模型目录");
    serve->add_option("--strategy", strategy, "选路策略：auto | tier | score");
    serve->add_option("--quality-margin", quality_margin, "能力分要求的安全余量（0–100）");
    serve->add_option("--pool-size", pool_size, "裁判引擎池大小（默认 4）");
    serve->add_flag("--no-judge", no_judge, "关闭判档，全部按 easy 透传");
    serve->add_flag("--shadow", shadow, "影子模式：只判档并记录，不切换后端");
    serve->add_option("--shadow-target", shadow_target, "影子模式实际转发到的 target");
    serve->add_option("--preset", preset, "local-only | china-cloud | anthropic-mix");
    auto* backend_group = serve->add_option_group("backend", "后端配置");
    backend_group->add_option("--backend", backend, "单上游 URL，三档共用");
    backend_group->add_option("--model-easy", model_easy, "easy 档模型名");
    backend_group->add_option("--model-middle", model_middle, "middle 档模型名");
    backend_group->add_option("--model-hard", model_hard, "hard 档模型名");

    // ───────── check / config / models / stats / version ─────────
    auto* check = app.add_subcommand("check", "体检：配置 / 裁判 / 后端 / 端口");
    auto* config = app.add_subcommand("config", "生成或查看配置");
    bool show = false;
    config->add_flag("--show", show, "只打印当前配置");
    std::string config_preset;
    config->add_option("--preset", config_preset, "覆盖配置为预设");
    auto* models = app.add_subcommand("models", "列出档位 -> target 映射");
    auto* stats = app.add_subcommand("stats", "查询运行中的统计");
    auto* version = app.add_subcommand("version", "版本与构建信息");

    try {
        app.parse(argc, argv);
    } catch (const CLI::ParseError& e) {
        return app.exit(e);
    }

    spdlog::level::level_enum level = parse_log_level(log_level);
    if (verbose >= 2) level = spdlog::level::debug;
    if (verbose >= 3) level = spdlog::level::trace;
    init_logger(level);

    const fs::path explicit_file = config_path.empty() ? fs::path{} : fs::path(config_path);

    if (check->parsed()) return run_check_command(explicit_file);
    if (config->parsed()) {
        if (!config_preset.empty()) {
            if (!init_config(explicit_file)) return 1;
            Config c = config_snapshot();
            if (!apply_preset(c, config_preset)) return 1;
            try {
                cfg::saveJson(c.file, config_to_json(c));
                std::cout << "saved preset '" << config_preset << "' to " << c.file << "\n";
            } catch (const std::exception& e) {
                log_error(e.what());
                return 1;
            }
            if (show) std::cout << config_to_json(c).dump(4) << "\n";
            return 0;
        }
        return run_config_command(explicit_file, show);
    }
    if (models->parsed()) return run_models_command(explicit_file);
    if (stats->parsed()) return run_stats_command(explicit_file);
    if (version->parsed()) return run_version_command();

    // 无子命令或显式 serve
    if (serve->parsed()) show_logo();
    if (!init_config(explicit_file)) return 1;
    Config c = config_snapshot();
    apply_overrides(c, port, host, model_dir, pool_size, no_judge, shadow, shadow_target,
                    preset, backend, model_easy, model_middle, model_hard, judge, vela_dir,
                    strategy, quality_margin);
    replace_config(std::move(c));
    return run_router();
}

}  // namespace lode_cli
