<div align="center">

# LodeRouter

**先判断类别，再挑模型。**

闲聊交给小模型，数学和代码交给更合适的模型，回答质量不变、推理成本更低。

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)]()
[![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey.svg)]()

[English](./docs/en/README.md) · [简体中文](./docs/zh-CN/README.md)

</div>

## 工作方式

```mermaid
flowchart LR
    C[客户端] --> R[LodeRouter]
    R --> J{本地 Vela 3.1 裁判<br/>连续复杂度 0–100}
    J --> S{能力达标 + 成本最低}
    S --> A[小模型 / 闲聊]
    S --> M[中等模型 / 数学]
    S --> H[大模型 / 代码]
```

| 挡位 | 复杂度区间 | 典型请求 | 后端示例 |
| --- | --- | --- | --- |
| `easy` | 0–30 | 问候、寒暄、简单事实 | 本地小模型 |
| `middle` | 30–65 | 多步推理、数学题、小段代码 | 中等模型 |
| `hard` | 65–100 | 调试、架构、证明、长代码改动 | 大模型 / 云端 API |

四个要点：

- **本地连续评分** —— Vela 3.1 裁判跑在本机 ONNX Runtime 上，输出 0–100 的复杂度，不是只给三个标签
- **成本-质量联合选路** —— 每个 target 配 `capability`（0–100）和每百万 token 成本；先筛能力达标，再挑最便宜的
- **元数据规则兜底** —— 图片请求要求 `vision` target，带 `tools` / `tool_calls` 的请求要求 `tools` target；裁判不读图片
- **看整段对话** —— 裁判输入是整段会话压缩出的概要（256 token 预算），不是最后一句

## 快速开始

### 1. 编译

```bash
mkdir build && cd build
cmake .. && cmake --build .
```

或用 Meson：

```bash
meson setup build-meson
meson compile -C build-meson
```

需要 CMake ≥ 3.20 或 Meson ≥ 1.1、C++20 编译器、OpenSSL、Threads、onnxruntime。裁判的纯 C++ 运行时在仓库内 `laya/cpp`（与 `laya/` 里的模型配套），构建时一并编译；也可用 `-DLAYA_DIR=`（Meson：`-Dlaya_dir=`）指向外部的 laya 项目。Meson 下还可用 `-Donnxruntime_root=` 指定 ONNX Runtime 前缀、`-Dlaya_model_dir=` 指定编译期默认模型目录。

需要尽量自包含的二进制时加 `-DLODEROUTER_STATIC=ON`（静态链接 libstdc++/libgcc）。ONNX Runtime 通常只提供动态库，所以裁判运行时仍需要 `libonnxruntime.so`；要完全自包含请用 Docker。

### 2. 裁判模型

默认使用 **Vela 3.1 pico 150M**（`vllm-sr/vela3.1-pico-150m`，Apache-2.0）：int8 ONNX encoder + 从 `model.safetensors` 读取的小型 decision head，纯 C++ 推理，不调用任何模型 API。

首次启动且本地没有模型时，会从 ModelScope 下载到 `~/.cache/LodeRouter/vela3.1-pico-150m`（约 800 MB，一次性）。也可以手动指定：

```bash
export LODE_VELA_DIR=/path/to/vela3.1-pico-150m
# 或配置 "judge_vela_dir": "/path/to/vela3.1-pico-150m"
```

目录里需要：`onnx/encoder_q8_xdown.onnx`、`tokenizer.json`、`config.json`、`model.safetensors`。

仍支持原来的 laya 三分类模型（`judge_backend: "laya"`，模型通过 Git LFS 放在 `laya/`，克隆后 `git lfs install && git lfs pull`）。laya 没有连续分数，会映射成 20 / 55 / 88 三个中心值，再走同一套成本-质量选路。

### 3. 配置

```bash
./LodeRouter config              # 问答式生成/修改配置
./LodeRouter config --show       # 只打印当前配置
./LodeRouter config --preset china-cloud
./LodeRouter models              # 查看档位 -> target 映射
./LodeRouter check               # 体检：配置 / 裁判 / 后端 / 端口
```

配置默认在 `~/.config/LodeRouter/config.json`（`LODEROUTER_CONFIG` 可覆盖）。`targets` 描述「往哪里转发」，`routes` 是显式档位和兜底顺序；连续评分模式会在所有 target 里按能力/成本挑：

```json
{
  "strategy": "score",
  "targets": {
    "local": {
      "base_url": "http://127.0.0.1:8088",
      "model": "<小模型名>",
      "capability": 45,
      "cost_in": 0,
      "cost_out": 0,
      "tools": true
    },
    "cloud": {
      "base_url": "https://api.example.com",
      "model": "<大模型名>",
      "api_key": "sk-...",
      "capability": 92,
      "cost_in": 0.28,
      "cost_out": 1.10,
      "vision": true
    }
  },
  "routes": {
    "easy":   ["local"],
    "middle": ["local", "cloud"],
    "hard":   ["cloud"]
  }
}
```

`strategy` 三选一：`auto`（有 target 配了 `capability` 就启用连续评分，否则保持档位路由）、`tier`（只用 routes）、`score`（强制连续评分）。能力要求 = 复杂度 + `quality_margin`；达标候选里按预估成本排序，成本相同再选能力更接近的。

每个 target 还可以配一份 `reasoning` 映射，把 `auto` 判定出的档位写成上游请求里的思考强度字段（如 `reasoning_effort` 或 `thinking.budget_tokens`）。只对 `auto` 请求生效，客户端自己给了就不覆盖。详见 [中文文档](./docs/zh-CN/README.md#按复杂度自动切换思考强度)。

旧格式（`backend_url` + `model_easy/middle/hard` + `backends.*`）仍可直接使用，启动时会自动转换成 `targets/routes` 并给出弃用提示。常用预设见 [`presets/`](./presets/)：`local-only`、`china-cloud`、`anthropic-mix`。

### 4. 启动，接上客户端

```bash
./LodeRouter                      # 等价于 serve
./LodeRouter serve --port 8080
./LodeRouter serve --judge vela --vela-dir /path/to/vela
./LodeRouter serve --strategy score
./LodeRouter serve --shadow       # 影子模式：只判档并记录，实际仍走 shadow_target
./LodeRouter stats                # 从运行中的实例读 /stats
```

把客户端的 `base_url` 指向它、`model` 填 `auto`，`api_key` 随便填（不校验）：

```json
{ "base_url": "http://127.0.0.1:8080", "api_key": "anything", "model": "auto" }
```

`model` 还可以直接写 `easy` / `middle` / `hard` 强制走对应档位；写其他模型名则原样透传到默认 target。各档服务都需要支持 OpenAI 兼容 API。响应以 SSE 透传，客户端记得开启流式接收；每次判定到哪一档、复杂度多少、选了哪个 target，都会写进日志。

`/v1/models` 固定返回 `auto` / `easy` / `middle` / `hard` 四个模型，并带上 `metadata.ctx`、`metadata.tools`、`metadata.vision`、`metadata.capability`、`metadata.cost_in/out`。`/stats` 是给人看的 HTML（加 `?format=json` 给 CLI），`/metrics` 输出 Prometheus 文本，包含复杂度均值和分桶。

### 5. Docker

```bash
docker build -t loderouter .
docker run --rm -p 8080:8080 -v "$PWD/config:/data" loderouter
```

容器内监听 `0.0.0.0:8080`，配置从 `/data/config.json` 读取。上游不在容器里时，把 `base_url` 指向宿主机地址（Linux 可加 `--add-host=host.docker.internal:host-gateway`）。

## 接入 Claude Code（CCR 两跳）

LodeRouter 只做 OpenAI 兼容入站；Claude Code 走 [claude-code-router](https://github.com/musistudio/claude-code-router)（CCR）做 Anthropic → OpenAI 的协议转换：

```text
Claude Code → CCR :3456 → LodeRouter :8080 ─┬─ easy   → 小模型
                                            ├─ middle → 中等模型
                                            └─ hard   → 大模型
```

CCR 的 `~/.claude-code-router/config.json`：

```json
{
  "Providers": [{
    "name": "loderouter",
    "api_base_url": "http://127.0.0.1:8080/v1/chat/completions",
    "api_key": "any",
    "models": ["auto", "easy", "middle", "hard"]
  }],
  "Router": {
    "default": "loderouter,auto",
    "background": "loderouter,easy",
    "think": "loderouter,hard",
    "longContext": "loderouter,auto",
    "longContextThreshold": 60000,
    "webSearch": "loderouter,auto"
  }
}
```

注意 `api_base_url` 必须带 `/v1/chat/completions`（CCR 不会自动补路径）。接第三方端点时把思考档位设为「低」，否则 reasoning token 容易暴涨触发 429。

## 裁判看到什么

不是最后一句用户消息，而是整段对话压缩出的概要：

```text
[轮次] 第 4 轮
[任务] 再试一次
[报错] 编译报错了：undefined reference to `parse_config'
[约束] 必须保持 ABI 兼容，不能升级依赖
```

所以同一句「hi」，单轮会话判「闲聊」（`easy`），带着「重试 3 次 + 报错」的上下文就判「代码」（`hard`）。

## 文档

| 文档 | 内容 |
| --- | --- |
| [完整文档（简体中文）](./docs/zh-CN/README.md) | 全部配置项、模型获取方式、日志与启动行为 |
| [Full documentation (English)](./docs/en/README.md) | Everything above, in English |

## 开源协议

[MIT License](LICENSE)
