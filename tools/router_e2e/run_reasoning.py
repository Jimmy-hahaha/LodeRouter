#!/usr/bin/env python3
"""End-to-end test for difficulty-driven reasoning effort injection.

Starts three OpenAI-compatible mock backends, a temporary config that maps each
level to its own target, and launches ./build/LodeRouter with the real laya
judge. Asserts that for `model: "auto"` the router writes the judged level into
the upstream request body via targets.<id>.reasoning, without overwriting
client values, while explicit tiers and passthrough model names stay untouched.

Usage (from the repository root):
    python3 tools/router_e2e/run_reasoning.py
    python3 tools/router_e2e/run_reasoning.py --binary build/LodeRouter --json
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
import urllib.error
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


def post_json(url: str, payload: dict, timeout: float = 30.0) -> tuple[int, dict]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def wait_until_ready(base_url: str, proc: subprocess.Popen, deadline: float) -> None:
    last_error = None
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"LodeRouter exited with code {proc.returncode}")
        try:
            with urllib.request.urlopen(base_url + "/v1/models", timeout=2.0) as response:
                if response.status == 200:
                    return
        except Exception as exc:  # noqa: BLE001 - readiness probe
            last_error = str(exc)
        time.sleep(0.25)
    raise RuntimeError(f"LodeRouter did not become ready: {last_error}")


def last_request(backend: MockBackend) -> dict:
    requests = backend.snapshot_requests()
    return requests[-1] if requests else {}


def reasoning_config(backends: dict[str, MockBackend]) -> dict:
    effort = {"easy": "low", "middle": "medium", "hard": "high"}
    return {
        "host": "127.0.0.1",
        "port": 0,  # filled in by main()
        "judge_backend": "laya",
        "judge_model_dir": "",
        "judge_auto_download": False,
        "targets": {
            "easy": {
                "base_url": backends["easy"].base_url,
                "model": backends["easy"].model,
                # dotted path + nested object value
                "reasoning": {"field": "thinking.budget_tokens", "easy": 1024, "hard": 4096},
            },
            "middle": {
                "base_url": backends["middle"].base_url,
                "model": backends["middle"].model,
                "reasoning": {"field": "reasoning_effort", **effort},
            },
            "hard": {
                "base_url": backends["hard"].base_url,
                "model": backends["hard"].model,
                "reasoning": {"field": "reasoning_effort", **effort},
            },
        },
        "routes": {"easy": ["easy"], "middle": ["middle"], "hard": ["hard"]},
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default=str(REPO / "build" / "LodeRouter"))
    parser.add_argument("--model-dir", default=str(REPO / "laya"))
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--json", action="store_true", help="print a JSON report")
    args = parser.parse_args(argv)

    binary = Path(args.binary)
    model_dir = Path(args.model_dir)
    if not binary.is_file():
        print(f"run_reasoning: missing router binary: {binary}", file=sys.stderr)
        return 2
    if not (model_dir / "model.onnx").is_file():
        print(f"run_reasoning: missing model: {model_dir / 'model.onnx'}", file=sys.stderr)
        return 2

    backends = {level: MockBackend(level).start() for level in LEVELS}
    router_port = free_port()
    router_base = f"http://127.0.0.1:{router_port}"
    report = {"cases": [], "passed": False}
    log_file = tempfile.NamedTemporaryFile(prefix="loderouter-reasoning-", suffix=".log")
    config = tempfile.NamedTemporaryFile(
        prefix="loderouter-reasoning-", suffix=".json", mode="w", encoding="utf-8"
    )
    proc = None
    try:
        payload = reasoning_config(backends)
        payload["port"] = router_port
        payload["judge_model_dir"] = str(model_dir.resolve())
        json.dump(payload, config, ensure_ascii=False)
        config.flush()

        env = dict(os.environ, LODEROUTER_CONFIG=config.name)
        proc = subprocess.Popen(
            [str(binary)],
            cwd=str(REPO),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        wait_until_ready(router_base, proc, time.time() + args.timeout)

        cases = [
            (
                "auto-code",
                {"model": "auto", "messages": [{"role": "user", "content": "用 Python 写一个快速排序"}]},
                "hard",
                lambda rec: rec.get("reasoning_effort") == "high",
            ),
            (
                "auto-chitchat-nested",
                {"model": "auto", "messages": [{"role": "user", "content": "你好呀，今天心情不错"}]},
                "easy",
                lambda rec: (rec.get("thinking") or {}).get("budget_tokens") == 1024,
            ),
            (
                "explicit-hard-untouched",
                {"model": "hard", "messages": [{"role": "user", "content": "debug this"}]},
                "hard",
                lambda rec: rec.get("reasoning_effort") is None,
            ),
            (
                "client-override",
                {
                    "model": "auto",
                    "messages": [{"role": "user", "content": "用 Python 写一个快速排序"}],
                    "reasoning_effort": "client-value",
                },
                "hard",
                lambda rec: rec.get("reasoning_effort") == "client-value",
            ),
            (
                "passthrough-untouched",
                {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
                "easy",
                lambda rec: rec.get("reasoning_effort") is None,
            ),
        ]

        for name, request, expected, check in cases:
            status, body = post_json(router_base + "/v1/chat/completions", request)
            served = body.get("mock_backend") if isinstance(body, dict) else None
            record = last_request(backends[expected])
            ok = status == 200 and served == expected and check(record)
            report["cases"].append(
                {
                    "name": name,
                    "expected": expected,
                    "served_by": served,
                    "status": status,
                    "reasoning_effort": record.get("reasoning_effort"),
                    "thinking": record.get("thinking"),
                    "ok": ok,
                }
            )
            print(
                f"{'PASS' if ok else 'FAIL'} {name}: expected {expected}, "
                f"served_by={served}, status={status}"
            )

        report["passed"] = all(case["ok"] for case in report["cases"])
        return 0 if report["passed"] else 1
    except Exception as exc:  # noqa: BLE001 - test driver reports any failure
        print(f"run_reasoning: {type(exc).__name__}: {exc}", file=sys.stderr)
        report["error"] = f"{type(exc).__name__}: {exc}"
        return 1
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        for backend in backends.values():
            backend.stop()
        config.close()
        log_file.close()
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
