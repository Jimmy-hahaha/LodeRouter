<div align="center">

# LodeRouter — Full Documentation

Judges each request's category locally with a fine-tuned Laya model (chitchat / math / code) and routes it to the matching model, keeping answer quality high while cutting inference cost.

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](../../LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)]()

**English** · [简体中文](../zh-CN/README.md)

</div>

## Contents

- [Quick start](#quick-start)
- [The judge model](#the-judge-model)
- [Configuration](#configuration)
- [Running and usage](#running-and-usage)
- [What the judge receives](#what-the-judge-receives)
- [Other behaviour](#other-behaviour)
- [Project structure](#project-structure)

## Quick start

```bash
mkdir build && cd build
cmake .. && cmake --build .
./LodeRouter config   # generate the config interactively
./LodeRouter check    # check config / judge / backends
./LodeRouter          # same as serve; listens on 127.0.0.1:8080
```

Requires CMake ≥ 3.20, a C++20 compiler, OpenSSL, Threads and onnxruntime; optional `fmt` (enabled when present) and the `mold` linker (auto-detected, or `-DLODEROUTER_LINKER=`). The judge's pure C++ runtime lives in-tree at `laya/cpp` (next to the exported model in `laya/`) and is built with the router; override with `-DLAYA_DIR=` to use an external laya project.

## The judge model

The default judge is **Vela 3.1 pico 150M** (`vllm-sr/vela3.1-pico-150m`, Apache-2.0): an int8 ONNX encoder plus a small decision head read from `model.safetensors`, running entirely in C++. It returns a continuous 0–100 complexity score instead of three labels.

When the model is missing it is downloaded from ModelScope to `~/.cache/LodeRouter/vela3.1-pico-150m` (about 800 MB, one time); set `judge_vela_dir` / `LODE_VELA_DIR` to use another directory. It needs `onnx/encoder_q8_xdown.onnx`, `tokenizer.json`, `config.json`, and `model.safetensors`.

### Using laya instead (optional)

The older laya three-class model is still supported with `"judge_backend": "laya"`; it ships in `laya/` through Git LFS (`git lfs install && git lfs pull`). laya only returns discrete levels, mapped to complexity centres 20 / 55 / 88 before the same cost-quality selection.

### Fine-tune and export laya (optional)

`finetune/` holds the reproducible data and commands: download the `convaiinnovations/laya-multilingual` base weights, fine-tune on 1,350 three-class samples on CPU, then export ONNX:

```bash
python3 finetune/build_dataset.py
# see finetune/README.md: download weights → laya-train → export_onnx.py
```

The export directory holds `model.onnx` and `tokenizer.json`; the trained **int8** model is committed at the repository root in `laya/` (about 925 MB, single file), which auto-detection picks up, or point at it explicitly:

```json
{ "judge_model_dir": "/home/you/laya" }
```

(The `LODE_JUDGE_MODEL_DIR` environment variable takes precedence.) If the fine-tuned model is missing, requests fall back to `easy` (chitchat) and a log line is written.

### Original laya (not recommended)

`techtheist/laya-onnx`'s `multilingual` is the original difficulty model (873 MB): trivial/easy/moderate/hard, with no chitchat-vs-code split. Auto-download is off by default; for debugging, fetch it manually:

```bash
BASE=https://hf-mirror.com/techtheist/laya-onnx/resolve/main/multilingual
curl -L -o tokenizer.json "$BASE/tokenizer.json"
curl -L -C - -o model.onnx "$BASE/model_int8.onnx"   # 873 MB; -C - resumes
```

Then set `"judge_model_dir"` to that directory, or set `"judge_auto_download": true` to fetch it into the cache (Linux `~/.cache/LodeRouter/laya-onnx-multilingual`). The original model misclassifies math and code as difficulty levels; debugging only.

### Bring your own model

Any laya-format ONNX directory works (`model.onnx` + `tokenizer.json`, with `<bos>` / `<eos>` / `<mask>` in the tokenizer). You can also export one from another checkpoint:

```bash
edgejev build --backend laya --model <HF id or local path> --out ./my-laya-onnx
```

## Configuration

Generate it with `LodeRouter config`, or write `~/.config/LodeRouter/config.json` by hand (macOS `~/Library/Application Support/LodeRouter`, Windows `%APPDATA%\LodeRouter`). `config --show` prints it; `config --preset local-only|china-cloud|anthropic-mix` applies a preset; complete files live in `presets/`. All fields:

```json
{
  "host": "127.0.0.1",
  "port": 8080,
  "judge_backend": "vela",
  "judge_url": "",
  "judge_api_key": "",
  "judge_model_dir": "",
  "judge_vela_dir": "",
  "vela_auto_download": true,
  "strategy": "score",
  "judge_auto_download": false,
  "judge_pool_size": 4,
  "judge_primitive": "choice",
  "judge_confidence_threshold": 0.55,
  "judge_timeout_ms": 2000,
  "sticky_routing": true,
  "no_judge": false,
  "shadow_mode": false,
  "shadow_target": "",
  "session_escalation_limit": 0,
  "targets": {
    "local":  { "base_url": "http://127.0.0.1:8088", "model": "<small model>", "capability": 45, "cost_in": 0, "cost_out": 0 },
    "cloud":  { "base_url": "https://api.example.com", "model": "<large model>", "api_key": "sk-...", "capability": 92, "cost_in": 0.28, "cost_out": 1.10, "vision": true }
  },
  "routes": {
    "easy":   ["local"],
    "middle": ["local", "cloud"],
    "hard":   ["cloud"]
  },
  "pricing": {
    "<large model>": { "in": 3.0, "out": 15.0 }
  }
}
```

| Field | Default | Meaning |
| --- | --- | --- |
| `host` / `port` | `127.0.0.1` / `8080` | Listen address and port. The port must not collide with any backend or judge address |
| `judge_backend` | `vela` | `vela` (continuous complexity), `laya` (three classes), or `http` (an OpenAI-compatible `judge_url`) |
| `judge_url` / `judge_api_key` | empty | Judge endpoint and key when `judge_backend` is `http` |
| `judge_model_dir` | empty | laya directory containing `model.onnx` and `tokenizer.json` |
| `judge_vela_dir` | empty | Vela directory; auto-detection checks `LODE_VELA_DIR`, the executable directory, the working directory, then the cache |
| `vela_auto_download` | `true` | Download Vela from ModelScope when it is missing |
| `strategy` | `auto` | `auto` (score when any target has `capability`), `tier` (routes only), or `score` (force cost-quality selection) |
| `quality_margin` | `0` | Required capability = complexity + this margin |
| `estimated_prompt_tokens` / `estimated_completion_tokens` | `1200` / `400` | Token estimate used for cost comparison |
| `judge_auto_download` | `false` | Download the **base** laya model when the fine-tuned one is missing (difficulty levels only; debugging only) |
| `judge_pool_size` | `4` | Number of judge engines (1–8), each with one intra-op thread |
| `judge_primitive` | `choice` | `choice` (argmax + confidence) or `score` (expected level) |
| `judge_confidence_threshold` | `0.55` | Below this confidence the decision is escalated one level |
| `judge_timeout_ms` | `2000` | Per-decision budget; timeouts fall back to keyword rules |
| `sticky_routing` | `true` | A session only moves up, never back down |
| `no_judge` | `false` | Disable judging and pass everything through as `easy` (debugging) |
| `shadow_mode` | `false` | Judge and record, but keep forwarding to `shadow_target`; `/stats` shows both `routed` and `would_route` |
| `shadow_target` | empty | Target used in shadow mode; defaults to the easy target |
| `session_escalation_limit` | `0` | Max escalations per session, `0` = unlimited |
| `targets.<id>` | — | One upstream: `base_url`, `model`, `api_key`, `timeout_s`, `ctx`, `tools`, `vision`, `capability`, `cost_in`, `cost_out`, `reasoning` |
| `routes.<level>` | — | Targets for an explicit level; score mode ignores the hardcoded tier mapping |
| `pricing.<model>` | — | USD per million input / output tokens, used by `/stats` |

### Per-level targets

```json
{
  "targets": {
    "local":  { "base_url": "http://127.0.0.1:8088", "model": "<small model>", "ctx": 32768, "tools": true },
    "cloud":  { "base_url": "https://<cloud endpoint>", "model": "<large model>", "api_key": "<key>", "timeout_s": 300 }
  },
  "routes": {
    "easy":   ["local"],
    "middle": ["local", "cloud"],
    "hard":   ["cloud"]
  }
}
```

A target can serve several levels. When a level lists multiple targets they are tried in order: the next one is used only after a connection failure or a 5xx. Timeouts are per target, so a local target can use 120s while a cloud target uses 300s without affecting each other.

### Reasoning effort from the complexity score

Each target can carry a `reasoning` map that writes the `model: "auto"` level into the upstream request body:

```json
"targets": {
  "deepseek": {
    "base_url": "https://api.deepseek.com",
    "model": "deepseek-reasoner",
    "reasoning": { "field": "reasoning_effort", "easy": "low", "middle": "medium", "hard": "high" }
  },
  "claude": {
    "base_url": "https://api.anthropic.com/v1",
    "model": "claude-sonnet-4-5",
    "reasoning": { "field": "thinking.budget_tokens", "easy": 1024, "middle": 4096, "hard": 16384 }
  }
}
```

`field` defaults to `reasoning_effort` and accepts dotted paths such as `a.b`; the per-level values can be any JSON. Three rules:

- Only `model: "auto"` requests are touched; explicit `easy` / `middle` / `hard` or passthrough model names stay as sent
- If the client already set that field it is never overwritten; only the gap is filled
- A level without a value is skipped; a target without `reasoning` leaves the body untouched

With `capability` and costs configured, score mode chooses the cheapest target whose capability is at least `complexity + quality_margin`. Image requests only consider `vision: true` targets, and requests carrying tools only consider `tools: true` targets. If nothing qualifies, the highest-capability target is used.

The legacy format (`backend_url` + `model_easy/middle/hard` + `backends.*`) still works; it is converted to `targets/routes` at startup with a deprecation warning.

## Running and usage

```bash
./LodeRouter
```

Every level's service must speak an **OpenAI-compatible API** (`/v1/chat/completions`). Point the client's `base_url` at the router, put anything in `api_key` (not validated) and use `auto` as `model`:

```json
{ "base_url": "http://127.0.0.1:8080", "api_key": "anything", "model": "auto" }
```

| Behaviour | Details |
| --- | --- |
| Model replacement | The request's `model` is replaced with the model of the chosen class; a request without `messages` falls back to `easy` (chitchat) and keeps the client's `model` |
| Sticky sessions | With `sticky_routing: true`, one conversation (identified by the system message plus the first user message) only moves **up**: once it reaches a higher class it stays there. A short "thanks" can no longer bounce it back to the small model and then up again, which used to invalidate the backend's prefix cache every other turn. Set it to `false` for the original behaviour |
| Cache passthrough | The request body is forwarded as-is except for `model`; cache-related fields such as `cache_prompt`, `chat_template_kwargs` and `stream_options` are all preserved |
| `GET /v1/models` | Returns `auto` plus each class's model name (`owned_by` marks the class: `闲聊-backend` / `数学-backend` / `代码-backend`) |
| Response style | Upstream responses are always relayed as SSE (`text/event-stream`), so enable streaming on the client |
| Logging | Every decision is logged: `数学(middle) -> cloud-mid @ http://127.0.0.1:8095 (ctx 59 tok / 3 turn / 3 err)` |

## What the judge receives

The judge does not see the last user message alone but a **structured summary** compressed from the whole conversation:

```text
[轮次] 第 4 轮
[任务] 再试一次
[报错] 编译报错了：undefined reference to `parse_config'
[约束] 必须保持 ABI 兼容，不能升级依赖
```

Patches are kept in priority order `[任务] > [报错] > [约束] > [失败] > [起点] > [上文]` within a 256-token budget (laya's `state` slot has 445 tokens available; a 20-turn conversation measured 207 in practice). So the same `hi` is 「闲聊」(`easy`) in a single-turn chat but 「代码」(`hard`) when the context carries "retried 3 times + error".

## Other behaviour

| Item | Details |
| --- | --- |
| Config lookup order | `LODEROUTER_CONFIG` → user config directory → the executable's directory → the current working directory (the in-repo `config/config.json` is a template) |
| Logging | Prints to the terminal only by default and creates no log file; set `LODE_LOG_FILE` to also write a log file, `LODE_LOG_CONSOLE=0` disables terminal output |
| Startup probe | Every class's backend is probed by url and logged as `闲聊(easy)/数学(middle)/代码(hard) backend is found: <url> -> <model>` |
| Missing config | A level missing `url` / `model` is only logged; a request actually landing on it returns `502` |
| Failure handling | A judge that fails to load or an unreachable backend is a warning — only an address colliding with the listen address aborts startup |

## Project structure

```text
├── CMakeLists.txt
├── config/config.json              # config template
├── finetune/                       # three-class data, fine-tuning and ONNX export
├── docs/{en,zh-CN}/README.md       # full documentation
├── include/{cpp-httplib,json,spdlog}
├── laya/                           # fine-tuned ONNX model + laya/cpp pure C++ runtime
└── src/                            # compress config cli commands download judge judge_laya judge_types log main router rules stats upstream
```

## Open source license

[MIT License](../../LICENSE)
