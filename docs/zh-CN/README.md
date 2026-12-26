<div align="center">

# LodeRouter 完整文档

以本地微调的 Laya 裁判判断请求类别（闲聊 / 数学 / 代码），自动路由到对应模型，在保证回答质量的同时降低推理成本。

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](../../LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)]()

[English](../en/README.md) · **简体中文**

</div>

## 目录

- [快速开始](#快速开始)
- [裁判模型](#裁判模型)
- [配置项](#配置项)
- [运行与使用](#运行与使用)
- [类别判断的输入](#类别判断的输入)
- [其他行为](#其他行为)
- [项目结构](#项目结构)

## 快速开始

```bash
mkdir build && cd build
cmake .. && cmake --build .
./LodeRouter config   # 问答式生成配置
./LodeRouter check    # 体检配置 / 裁判 / 后端
./LodeRouter          # 等价于 serve，默认监听 127.0.0.1:8080
```

依赖 CMake ≥ 3.20、支持 C++20 的编译器、OpenSSL、Threads、onnxruntime；可选 `fmt`（存在时自动启用）与 `mold` 链接器（自动探测，也可用 `-DLODEROUTER_LINKER=` 指定）。裁判的纯 C++ 运行时在仓库内 `laya/cpp`（与 `laya/` 里的模型配套），构建时会一并编译；也可用 `-DLAYA_DIR=` 指定外部 laya 项目。

## 裁判模型

默认裁判是 **Vela 3.1 pico 150M**（`vllm-sr/vela3.1-pico-150m`，Apache-2.0）：int8 ONNX encoder + 从 `model.safetensors` 读取的小型 decision head，纯 C++ 推理。它输出 0–100 的连续复杂度，不再只给三个标签。

本地没有模型时会从 ModelScope 下载到 `~/.cache/LodeRouter/vela3.1-pico-150m`（约 800 MB，一次性）；也可以设 `judge_vela_dir` / `LODE_VELA_DIR`。目录需要 `onnx/encoder_q8_xdown.onnx`、`tokenizer.json`、`config.json`、`model.safetensors`。

### 继续使用 laya（可选）

旧的 laya 三分类模型仍然支持：`"judge_backend": "laya"`，模型通过 Git LFS 放在 `laya/`（克隆后 `git lfs install && git lfs pull`）。laya 只给离散档位，会映射成 20 / 55 / 88 的复杂度中心值，再走同一套成本-质量选路。

### 微调并导出 laya（可选）

`finetune/` 里有可复现的数据与命令：下载 `convaiinnovations/laya-multilingual` 基础权重，在本机 CPU 上用 1350 条三分类样本微调，再导出 ONNX：

```bash
python3 finetune/build_dataset.py
# 详见 finetune/README.md：下载权重 → laya-train → export_onnx.py
```

导出目录包含 `model.onnx` 与 `tokenizer.json`，默认放在仓库根 `laya/`（构建时自动探测），也可以写：

```json
{ "judge_model_dir": "/home/you/laya" }
```

（环境变量 `LODE_JUDGE_MODEL_DIR` 优先级更高。）找不到微调模型时请求按 `easy`（闲聊）处理并写日志。

### 原版 laya（不推荐）

`techtheist/laya-onnx` 的 `multilingual` 是原版难度模型（873 MB），只分 trivial/easy/moderate/hard，不区分闲聊和代码。自动下载默认关闭；需要临时调试时手动取一份：

```bash
BASE=https://hf-mirror.com/techtheist/laya-onnx/resolve/main/multilingual
curl -L -o tokenizer.json "$BASE/tokenizer.json"
curl -L -C - -o model.onnx "$BASE/model_int8.onnx"   # 873 MB，-C - 断了可续传
```

再设 `"judge_model_dir"` 指向该目录；或把 `"judge_auto_download"` 设为 `true`，让它下载到缓存目录（Linux `~/.cache/LodeRouter/laya-onnx-multilingual`）。原版会把数学和代码误判成难度挡位，仅用于调试。

### 自己的模型

任何 laya 格式的 ONNX 目录都能用（`model.onnx` + `tokenizer.json`，tokenizer 里有 `<bos>` / `<eos>` / `<mask>`）。也可以从别的 checkpoint 导出：

```bash
edgejev build --backend laya --model <HF id 或本地路径> --out ./my-laya-onnx
```

## 配置

用 `LodeRouter config` 问答式生成，或手写 `~/.config/LodeRouter/config.json`（macOS `~/Library/Application Support/LodeRouter`、Windows `%APPDATA%\LodeRouter`）。`config --show` 只打印，`config --preset local-only|china-cloud|anthropic-mix` 应用预设；`presets/` 里也有完整文件。全部字段：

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
    "local":  { "base_url": "http://127.0.0.1:8088", "model": "<小模型名>", "capability": 45, "cost_in": 0, "cost_out": 0 },
    "cloud":  { "base_url": "https://api.example.com", "model": "<大模型名>", "api_key": "sk-...", "capability": 92, "cost_in": 0.28, "cost_out": 1.10, "vision": true }
  },
  "routes": {
    "easy":   ["local"],
    "middle": ["local", "cloud"],
    "hard":   ["cloud"]
  },
  "pricing": {
    "<大模型名>": { "in": 3.0, "out": 15.0 }
  }
}
```

| 字段 | 默认值 | 说明 |
| --- | --- | --- |
| `host` / `port` | `127.0.0.1` / `8080` | 监听地址与端口。端口不能与任何后端 / 裁判地址重合，否则启动即报错 |
| `judge_backend` | `vela` | `vela`（连续复杂度）、`laya`（三分类）或 `http`（`judge_url` 的 OpenAI 兼容接口） |
| `judge_url` / `judge_api_key` | 空 | `judge_backend` 为 `http` 时的裁判地址与 Key |
| `judge_model_dir` | 空 | laya 模型目录（需含 `model.onnx` 与 `tokenizer.json`） |
| `judge_vela_dir` | 空 | Vela 模型目录；留空时按 `LODE_VELA_DIR` → 可执行文件旁 → 工作目录 → 缓存目录探测 |
| `vela_auto_download` | `true` | Vela 模型缺失时是否自动从 ModelScope 下载 |
| `strategy` | `auto` | `auto`（有 capability 就连续评分） / `tier`（只用 routes） / `score`（强制成本-质量选路） |
| `quality_margin` | `0` | 能力要求 = 复杂度 + 该余量 |
| `estimated_prompt_tokens` / `estimated_completion_tokens` | `1200` / `400` | 选路时估算成本用的 token 数 |
| `judge_auto_download` | `false` | 本地没有微调模型时是否自动下载**原版** laya（只分难度，不分工况；仅用于调试） |
| `judge_pool_size` | `4` | 裁判引擎池大小（1–8），每个实例只开 1 个 intra-op 线程 |
| `judge_primitive` | `choice` | `choice`（argmax + 置信度）或 `score`（期望档位） |
| `judge_confidence_threshold` | `0.55` | 置信度低于该值时升一档 |
| `judge_timeout_ms` | `2000` | 单次判定预算；超时按失败处理并走关键词兜底 |
| `sticky_routing` | `true` | 同一会话只升不降，减少模型来回切换 |
| `no_judge` | `false` | 关闭判档，全部按 `easy` 透传（排障用） |
| `shadow_mode` | `false` | 只判档并记录，实际仍走 `shadow_target`；`/stats` 会同时给出 `routed` 与 `would_route` |
| `shadow_target` | 空 | 影子模式实际转发的 target；留空时取 easy 档 target |
| `session_escalation_limit` | `0` | 单会话最多升档次数，`0` 表示不限 |
| `targets.<id>` | — | 一个上游：`base_url`、`model`、`api_key`、`timeout_s`、`ctx`、`tools`、`vision`、`capability`、`cost_in`、`cost_out`、`reasoning` |
| `routes.<level>` | — | 显式档位对应的 target 列表；连续评分模式会忽略档位硬映射 |
| `pricing.<model>` | — | 每百万 token 的输入 / 输出美元价，用于 `/stats` 成本与节省 |

### 三档指向不同服务

```json
{
  "targets": {
    "local":  { "base_url": "http://127.0.0.1:8088", "model": "<小模型名>",   "ctx": 32768,  "tools": true },
    "cloud":  { "base_url": "https://<云端地址>",     "model": "<大模型名>",   "api_key": "<key>", "timeout_s": 300 }
  },
  "routes": {
    "easy":   ["local"],
    "middle": ["local", "cloud"],
    "hard":   ["cloud"]
  }
}
```

同一个 target 可以被多个档位复用；一档写多个 target 时按顺序尝试，前一个连接失败 / 返回 5xx 才换下一个。`timeout_s` 跟 target 走：本地可以 120s，云端 300s，互不影响。

### 按复杂度自动切换思考强度

每个 target 可以配一份 `reasoning` 映射，把 `model: "auto"` 判定出的档位写成上游请求体里的字段：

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

`field` 默认 `reasoning_effort`，支持 `a.b` 形式的点号路径，值可以是任意 JSON。三条规则：

- 只对 `model: "auto"` 的请求生效；显式 `easy` / `middle` / `hard` 或透传模型名时保持原样
- 客户端请求里已经带了该字段就不覆盖，只补缺省
- 某档没配值就不注入；target 不配 `reasoning` 则完全不改请求体

旧格式（`backend_url` + `model_easy/middle/hard` + `backends.*`）仍然可用，启动时会自动转换成 `targets/routes` 并打印弃用提示。

## 运行与使用

```bash
./LodeRouter
```

每个挡位的服务都要支持 **OpenAI 兼容 API**（`/v1/chat/completions`）。客户端把 `base_url` 指向路由器地址、`api_key` 随便填（不校验）、`model` 填 `auto`：

```json
{ "base_url": "http://127.0.0.1:8080", "api_key": "anything", "model": "auto" }
```

| 行为 | 说明 |
| --- | --- |
| 模型替换 | 请求里的 `model` 会被换成判定类别的模型名；没有 `messages` 时按 `easy`（闲聊）处理，并保留客户端给的 `model` |
| 会话粘性 | `sticky_routing: true` 时，同一段对话（按 system + 第一条 user 消息识别）**只升不降**：一旦升到更高挡位就留在那里，避免「谢谢」这类短句把会话打回小模型、下一轮再切回来，让后端的前缀缓存反复作废；设成 `false` 则恢复原逻辑 |
| 缓存透传 | 请求体原样转发，只改写 `model`；`cache_prompt`、`chat_template_kwargs`、`stream_options` 等缓存相关字段都会透传，不会被丢掉 |
| `GET /v1/models` | 返回 `auto` 与三个挡位各自的模型名（`owned_by` 标出挡位：`闲聊-backend` / `数学-backend` / `代码-backend`） |
| 响应方式 | 上游响应始终以 SSE（`text/event-stream`）透传，客户端需要开启流式接收 |
| 日志 | 每次判定都记录：`数学(middle) -> cloud-mid @ http://127.0.0.1:8095 (ctx 59 tok / 3 turn / 3 err)` |

## 类别判断的输入

裁判看到的不是最后一句用户消息，而是整段对话压缩出来的**结构化概要**：

```text
[轮次] 第 4 轮
[任务] 再试一次
[报错] 编译报错了：undefined reference to `parse_config'
[约束] 必须保持 ABI 兼容，不能升级依赖
```

按 `[任务] > [报错] > [约束] > [失败] > [起点] > [上文]` 的优先级在预算内裁剪，同一句话不会重复占位；预算 256 token（laya 的 `state` 槽可用 445 token，实测 20 轮长会话也只压到 207）。所以同一句「hi」，单轮判「闲聊」（`easy`），带「失败重试 3 次 + 报错」上下文则判「代码」（`hard`）。

## 其他行为

| 项目 | 说明 |
| --- | --- |
| 配置查找顺序 | `LODEROUTER_CONFIG` → 用户配置目录 → 可执行文件所在目录 → 当前工作目录（仓库内 `config/config.json` 是模板） |
| 日志 | 默认只打印到终端、不创建日志文件；`LODE_LOG_FILE` 指定路径后才会写文件，`LODE_LOG_CONSOLE=0` 关闭终端输出 |
| 启动探测 | 按 url 逐档探测后端，打印 `闲聊(easy)/数学(middle)/代码(hard) backend is found: <url> -> <model>` |
| 缺配置 | 某档缺 `url` / `model` 只打日志，请求真落到该档才返回 `502` |
| 失败处理 | 裁判或后端探测失败都只告警，只有地址与监听地址重合时才退出 |

## 项目结构

```text
├── CMakeLists.txt
├── config/config.json              # 配置模板
├── finetune/                       # 三分类数据、微调与 ONNX 导出
├── docs/{en,zh-CN}/README.md       # 完整文档
├── include/{cpp-httplib,json,spdlog}
├── laya/                           # 微调后的 ONNX 模型 + laya/cpp 纯 C++ 运行时
└── src/                            # compress config cli commands download judge judge_laya judge_types log main router rules stats upstream
```

## 开源协议

[MIT License](../../LICENSE)
