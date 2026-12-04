#!/usr/bin/env python3
"""Continuous-score routing test with the Vela 3.1 judge.

Requires a prepared Vela directory (see README): config.json, tokenizer.json,
model.safetensors and onnx/encoder_q8_xdown.onnx. Starts three mock backends,
routes by capability/cost, and checks chitchat / math / code / vision / tools.

Usage (from the repository root):
    python3 tools/router_e2e/run_vela_score.py --vela-dir /path/to/vela
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from mock_backend import MockBackend  # noqa: E402

LEVELS = ("easy", "middle", "hard")


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def request(url: str, payload: dict | None = None, timeout: float = 60.0) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        raw = response.read().decode("utf-8", "replace")
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"_raw": raw}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default=str(REPO / "build" / "LodeRouter"))
    parser.add_argument("--vela-dir", default=str(REPO / "vela3.1-pico-150m"))
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args(argv)

    binary = Path(args.binary)
    vela = Path(args.vela_dir)
    if not binary.is_file():
        print(f"run_vela_score: missing router binary: {binary}", file=sys.stderr)
        return 2
    required = [vela / "config.json", vela / "tokenizer.json", vela / "model.safetensors",
                vela / "onnx" / "encoder_q8_xdown.onnx"]
    if not all(path.is_file() for path in required):
        print(f"run_vela_score: incomplete Vela directory: {vela}", file=sys.stderr)
        return 2

    backends = {level: MockBackend(level).start() for level in LEVELS}
    port = free_port()
    base_url = f"http://127.0.0.1:{port}"
    config = {
        "host": "127.0.0.1",
        "port": port,
        "judge_backend": "vela",
        "judge_vela_dir": str(vela.resolve()),
        "strategy": "score",
        "quality_margin": 0,
        "targets": {
            "mini": {"base_url": backends["easy"].base_url, "model": backends["easy"].model,
                     "capability": 45, "cost_in": 0, "cost_out": 0, "tools": True},
            "mid": {"base_url": backends["middle"].base_url, "model": backends["middle"].model,
                    "capability": 70, "cost_in": 0.6, "cost_out": 2.2, "tools": True},
            "big": {"base_url": backends["hard"].base_url, "model": backends["hard"].model,
                    "capability": 95, "cost_in": 3, "cost_out": 15, "tools": True,
                    "vision": True},
        },
        "routes": {"easy": ["mini"], "middle": ["mid"], "hard": ["big"]},
    }
    handle = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
    json.dump(config, handle, ensure_ascii=False)
    handle.close()
    env = dict(os.environ, LODEROUTER_CONFIG=handle.name)
    proc = subprocess.Popen([str(binary)], cwd=str(REPO), env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    passed = True
    try:
        deadline = time.time() + args.timeout
        while time.time() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"LodeRouter exited with code {proc.returncode}")
            try:
                request(base_url + "/v1/models", timeout=2.0)
                break
            except Exception:  # noqa: BLE001 - readiness probe
                time.sleep(0.25)
        else:
            raise RuntimeError("LodeRouter did not become ready")

        cases = [
            ("chitchat", [{"role": "user", "content": "你好呀，今天心情不错，陪我聊聊天吧"}],
             "easy", None),
            ("math", [{"role": "user", "content": "帮我算一下 17×23 等于多少，要有步骤"}],
             "middle", None),
            ("code", [{"role": "user", "content": "用 Python 写一个快速排序，并给出单元测试"}],
             "hard", None),
            ("architecture",
             [{"role": "user", "content": "设计一个支持千万级并发的分布式限流系统，并分析一致性权衡"}],
             "hard", None),
            ("vision",
             [{"role": "user", "content": [
                 {"type": "text", "text": "这张图里是什么？"},
                 {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
             ]}], "hard", None),
            ("tools", [{"role": "user", "content": "北京现在天气怎么样？"}], "middle",
             [{"type": "function", "function": {"name": "weather",
                                                "parameters": {"type": "object"}}}]),
        ]
        for name, messages, expected, tools in cases:
            payload = {"model": "auto", "messages": messages}
            if tools is not None:
                payload["tools"] = tools
            reply = request(base_url + "/v1/chat/completions", payload)
            served = reply.get("mock_backend")
            ok = served == expected
            passed &= ok
            print(f"{'PASS' if ok else 'FAIL'} {name}: expected {expected}, served_by={served}")

        stats = request(base_url + "/stats?format=json")
        ok = stats.get("complexity_avg", 0) > 0 and isinstance(stats.get("complexity_buckets"), list)
        passed &= ok
        print(f"{'PASS' if ok else 'FAIL'} complexity_avg={stats.get('complexity_avg')} "
              f"buckets={stats.get('complexity_buckets')}")
        return 0 if passed else 1
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        for backend in backends.values():
            backend.stop()
        try:
            Path(handle.name).unlink()
        except OSError:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
