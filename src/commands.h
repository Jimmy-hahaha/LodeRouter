#pragma once

#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include "config.h"
#include "judge.h"
#include "judge_laya.h"
#include "router.h"

#if defined(_WIN32)
#include <conio.h>
#include <io.h>
#else
#include <termios.h>
#include <unistd.h>
#endif

namespace lode_cli {

inline std::string ask(const std::string& name, const std::string& fallback = {}) {
    std::cout << name;
    if (!fallback.empty()) std::cout << " [" << fallback << "]";
    std::cout << ": " << std::flush;
    std::string value;
    std::getline(std::cin, value);
    return value.empty() ? fallback : value;
}

inline std::string read_masked() {
    std::string s;
#if defined(_WIN32)
    std::cout << std::flush;
    int ch;
    while ((ch = _getch()) != '\r' && ch != '\n') {
        if (ch == '\b' || ch == 0x7f) {
            if (!s.empty()) {
                s.pop_back();
                std::cout << "\b \b" << std::flush;
            }
        } else {
            s.push_back(static_cast<char>(ch));
            std::cout << '*' << std::flush;
        }
    }
    std::cout << '\n';
#else
    termios oldt{}, newt{};
    if (tcgetattr(STDIN_FILENO, &oldt) != 0) {
        std::getline(std::cin, s);
        return s;
    }
    newt = oldt;
    newt.c_lflag &= ~(ECHO | ICANON);
    tcsetattr(STDIN_FILENO, TCSANOW, &newt);
    char c;
    while (std::cin.get(c)) {
        if (c == '\n' || c == '\r') break;
        if (c == '\b' || c == 127) {
            if (!s.empty()) {
                s.pop_back();
                std::cout << "\b \b" << std::flush;
            }
            continue;
        }
        s.push_back(c);
        std::cout << '*' << std::flush;
    }
    tcsetattr(STDIN_FILENO, TCSANOW, &oldt);
    std::cout << '\n';
#endif
    return s;
}

inline int run_config_command(const fs::path& explicit_file = {}, bool show_only = false) {
    fs::path file = explicit_file.empty() ? cfg::locateConfigFile("LodeRouter") : explicit_file;
    if (file.empty()) {
        log_error("unable to determine config path");
        return 1;
    }

    Config c;
    c.file = file;
    if (fs::exists(file)) {
        try {
            std::string err;
            if (!parse_config(cfg::loadJson(file), c, err)) {
                log_error(err);
                return 1;
            }
        } catch (const std::exception& e) {
            log_error(e.what());
            return 1;
        }
    } else {
        c.file = file;
    }

    if (show_only) {
        std::cout << config_to_json(c).dump(4) << std::endl;
        return 0;
    }

    std::cout << "LodeRouter 配置向导（直接回车保留当前值）\n";
    c.host = ask("host", c.host);
    const std::string port_text = ask("port", std::to_string(c.port));
    try {
        c.port = std::stoi(port_text);
    } catch (...) {
        std::cout << "invalid port, keeping " << c.port << "\n";
    }

    c.judge_backend = ask("judge_backend (laya|vela|http)", c.judge_backend);
    if (c.judge_backend != "laya" && c.judge_backend != "vela" &&
        c.judge_backend != "http") {
        c.judge_backend = "laya";
    }
    c.judge_url = ask("judge_url", c.judge_url);
    const std::string judge_key = ask("judge_api_key (leave empty to keep)", "");
    if (!judge_key.empty()) c.judge_api_key = judge_key;
    c.judge_model_dir = ask("judge_model_dir (laya)", c.judge_model_dir);
    c.judge_vela_dir = ask("judge_vela_dir (vela)", c.judge_vela_dir);
    const std::string pool = ask("judge_pool_size", std::to_string(c.judge_pool_size));
    try {
        c.judge_pool_size = std::clamp(std::stoi(pool), 1, 8);
    } catch (...) {
    }

    const auto old_targets = c.targets;
    c.targets.clear();
    c.routes.clear();
    std::cout << "\n每档配置一个 target；base_url 留空表示复用上一档。\n";
    std::string previous_url;
    for (Level lv : kAllLevels) {
        const std::string name = level_name(lv);
        std::cout << "-- " << name << " (" << level_label(lv) << ") --\n";
        std::string id = ask("target id", name);
        if (id.empty()) id = name;
        std::string url = ask("base_url", previous_url);
        if (!url.empty()) previous_url = url;
        std::string model = ask("model", id);
        std::cout << "api_key (leave empty to keep)";
        std::string key = read_masked();
        if (key.empty()) {
            auto old = old_targets.find(id);
            if (old != old_targets.end()) key = old->second.api_key;
        }
        Target t;
        t.id = id;
        t.url = url;
        t.model = model;
        t.api_key = key;
        t.timeout_s = 300;
        t.ctx = 32768;
        t.tools = ask("supports tools (true/false)", "true") == "true";
        t.vision = ask("supports vision (true/false)", "false") == "true";
        const std::string cap = ask("capability 0-100 (empty = auto)", "");
        if (!cap.empty()) {
            try { t.capability = std::clamp(std::stoi(cap), 0, 100); } catch (...) {}
        }
        const std::string cin = ask("cost_in USD/1M tokens", "0");
        const std::string cout = ask("cost_out USD/1M tokens", "0");
        try { t.cost_in = std::max(0.0, std::stod(cin)); } catch (...) {}
        try { t.cost_out = std::max(0.0, std::stod(cout)); } catch (...) {}
        // 向导不编辑思考强度映射，沿用同名 target 的旧配置，避免保存时丢失。
        if (auto old = old_targets.find(id); old != old_targets.end()) {
            t.reasoning = old->second.reasoning;
        }
        c.targets[id] = t;
        c.routes[name] = {id};
    }

    c.strategy = ask("strategy (auto|tier|score)", c.strategy);
    if (c.strategy != "auto" && c.strategy != "tier" && c.strategy != "score") c.strategy = "auto";
    c.shadow_mode = ask("shadow_mode (true/false)", c.shadow_mode ? "true" : "false") == "true";
    const std::string limit = ask("session_escalation_limit (0 = unlimited)",
                                  std::to_string(c.session_escalation_limit));
    try {
        c.session_escalation_limit = std::max(0, std::stoi(limit));
    } catch (...) {
    }

    try {
        cfg::saveJson(file, config_to_json(c));
        log_info("config saved to " + file.string());
        std::cout << "saved: " << file.string() << std::endl;
    } catch (const std::exception& e) {
        log_error(e.what());
        return 1;
    }
    return 0;
}

inline int run_models_command(const fs::path& explicit_file = {}) {
    if (!init_config(explicit_file)) return 1;
    const Config c = config_snapshot();
    std::cout << "config: " << c.file.string() << "\n\n";
    for (Level lv : kAllLevels) {
        std::cout << level_name(lv) << " (" << level_label(lv) << "):";
        auto it = c.routes.find(level_name(lv));
        if (it == c.routes.end() || it->second.empty()) {
            std::cout << " (none)\n";
            continue;
        }
        std::cout << "\n";
        for (const auto& id : it->second) {
            auto tit = c.targets.find(id);
            if (tit == c.targets.end()) {
                std::cout << "  - " << id << " (missing)\n";
                continue;
            }
            const Target& t = tit->second;
            std::cout << "  - " << id << "  " << t.url << "  model=" << t.model
                      << "  timeout=" << t.timeout_s << "s"
                      << "  ctx=" << t.ctx << "  tools=" << (t.tools ? "yes" : "no")
                      << "  vision=" << (t.vision ? "yes" : "no")
                      << "  capability=" << (t.capability >= 0 ? std::to_string(t.capability)
                                                              : std::string("auto"))
                      << "  cost=" << t.cost_in << "/" << t.cost_out << "\n";
        }
    }
    return 0;
}

inline int run_check_command(const fs::path& explicit_file = {}) {
    if (!init_config(explicit_file)) return 1;
    const Config c = config_snapshot();
    int ok = 0, warn = 0, error = 0;
    auto pad = [](std::string text, std::size_t width) {
        if (text.size() < width) text.append(width - text.size(), ' ');
        else text += "  ";
        return text;
    };
    auto line = [&](const std::string& name, const std::string& value, const std::string& state,
                    const std::string& note = {}) {
        std::ostringstream row;
        row << pad(name, 18) << pad(value, 42) << state;
        if (!note.empty()) row << "  " << note;
        std::cout << row.str() << "\n";
        if (state == "OK") ++ok;
        else if (state == "WARN") ++warn;
        else ++error;
    };

    std::cout << "LodeRouter check\n\n";
    line("config", c.file.string(), fs::exists(c.file) ? "OK" : "ERROR");

    if (c.judge_backend == "laya") {
        fs::path dir = lode_judge_laya::resolve_model_dir(c);
        if (dir.empty()) {
            line("judge", "laya (model dir missing)", "ERROR",
                 "set judge_model_dir or LODE_JUDGE_MODEL_DIR");
        } else {
            line("judge", "laya (" + dir.string() + ")", "OK");
        }
    } else if (c.judge_backend == "vela") {
        fs::path dir = lode_vela_judge::resolve_dir(c);
        if (dir.empty()) {
            line("judge", "vela (model dir missing)", "ERROR",
                 "set judge_vela_dir / LODE_VELA_DIR or enable judge_auto_download");
        } else {
            line("judge", "vela (" + dir.string() + ")", "OK");
        }
    } else {
        auto p = loderouter::probe_models(c.judge_url);
        line("judge", c.judge_url, p.ok ? "OK" : "ERROR", p.detail);
    }

    for (const auto& target : loderouter::distinct_targets(c)) {
        auto p = loderouter::probe_models(target.url);
        auto conflict = loderouter::check_router_port_conflict(target.url, c.host, c.port);
        if (!conflict.ok) {
            line("target." + target.id, target.url + "  " + target.model, "ERROR", conflict.detail);
        } else {
            line("target." + target.id, target.url + "  " + target.model,
                 p.ok ? "OK" : "ERROR", p.detail);
        }
    }
    if (c.targets.empty()) line("targets", "(none)", "ERROR", "add targets + routes");

    line("port", std::to_string(c.port), "OK", "listen " + c.host);
    std::cout << "\n" << ok << " ok, " << warn << " warning, " << error << " error\n";
    return error == 0 ? 0 : 1;
}

inline int run_stats_command(const fs::path& explicit_file = {}) {
    if (!init_config(explicit_file)) return 1;
    const Config c = config_snapshot();
    httplib::Client cli(cfg::normalize_client_host("http://" + c.host + ":" + std::to_string(c.port)));
    cli.set_connection_timeout(3);
    cli.set_read_timeout(5);
    auto res = cli.Get("/stats?format=json");
    if (!res) {
        std::cerr << "cannot reach router at " << c.host << ":" << c.port
                  << " (" << httplib::to_string(res.error()) << ")\n";
        return 1;
    }
    if (res->status != 200) {
        std::cerr << "router answered HTTP " << res->status << "\n";
        return 1;
    }
    try {
        auto j = json::parse(res->body);
        std::cout << "LodeRouter stats\n\n";
        std::cout << "requests        " << j.value("requests", 0) << "\n";
        std::cout << "shadow          " << j.value("shadow_requests", 0) << "\n";
        std::cout << "prompt tokens   " << j.value("prompt_tokens", 0) << "\n";
        std::cout << "completion      " << j.value("completion_tokens", 0) << "\n";
        std::cout << "actual cost     $" << std::fixed << std::setprecision(6)
                  << j.value("actual_cost", 0.0) << "\n";
        std::cout << "baseline cost   $" << j.value("baseline_cost", 0.0) << "\n";
        std::cout << "saved           $" << j.value("saved", 0.0) << " ("
                  << std::setprecision(1) << j.value("saved_pct", 0.0) << "%)\n";
        std::cout << "\nrouted: " << j["routed"].dump() << "\n";
        std::cout << "reasons: " << j["reasons"].dump() << "\n";
    } catch (const std::exception& e) {
        std::cerr << "invalid stats response: " << e.what() << "\n";
        return 1;
    }
    return 0;
}

inline int run_version_command() {
    std::cout << "LodeRouter 1.0.0\n"
              << "C++20 · onnxruntime · cpp-httplib\n"
              << "build: " << __DATE__ << " " << __TIME__ << "\n";
    return 0;
}

}  // namespace lode_cli
