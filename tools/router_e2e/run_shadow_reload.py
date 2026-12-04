#!/usr/bin/env python3
"""Shadow-mode and config hot-reload regression test.

Starts three mock backends, launches LodeRouter with a normal targets/routes
config, then:

1. rewrites routes.easy to the hard target and checks that the running router
   picks the change up without a restart (hot reload);
2. enables shadow mode with shadow_target=middle and checks that a code request
   is actually served by middle while /stats records would_route=hard.

Usage (from the repository root):
    python3 tools/router_e2e/run_shadow_reload.py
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


def request(url: str, payload: dict | None = None) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as response:
        raw = response.read().decode("utf-8", "replace")
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"_raw": raw}


def chat(base_url: str, text: str) -> dict:
    return request(
        base_url + "/v1/chat/completions",
        {"model": "auto", "messages": [{"role": "user", "content": text}]},
    )


def write_config(path: Path, port: int, model_dir: Path, backends: dict,
                 routes: dict, shadow: bool = False, shadow_target: str = "") -> None:
    config = {
        "host": "127.0.0.1",
        "port": port,
        "judge_backend": "laya",
        "judge_model_dir": str(model_dir),
        "shadow_mode": shadow,
        "shadow_target": shadow_target,
        "targets": {
            level: {"base_url": backend.base_url, "model": backend.model, "timeout_s": 60}
            for level, backend in backends.items()
        },
        "routes": routes,
    }
    path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default=str(REPO / "build" / "LodeRouter"))
    parser.add_argument("--model-dir", default=str(REPO / "laya"))
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args(argv)

    binary = Path(args.binary)
    model_dir = Path(args.model_dir)
    if not binary.is_file():
        print(f"run_shadow_reload: missing router binary: {binary}", file=sys.stderr)
        return 2

    backends = {level: MockBackend(level).start() for level in LEVELS}
    port = free_port()
    base_url = f"http://127.0.0.1:{port}"
    fd, name = tempfile.mkstemp(prefix="loderouter-shadow-", suffix=".json")
    os.close(fd)
    config = Path(name)

    routes = {"easy": ["easy"], "middle": ["middle"], "hard": ["hard"]}
    write_config(config, port, model_dir.resolve(), backends, routes)
    env = dict(os.environ, LODEROUTER_CONFIG=str(config))
    proc = subprocess.Popen(
        [str(binary)], cwd=str(REPO), env=env,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    passed = True
    try:
        deadline = time.time() + args.timeout
        while time.time() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"LodeRouter exited with code {proc.returncode}")
            try:
                request(base_url + "/v1/models")
                break
            except Exception:  # noqa: BLE001 - readiness probe
                time.sleep(0.25)
        else:
            raise RuntimeError("LodeRouter did not become ready")

        reply = chat(base_url, "你好呀，今天心情不错，陪我聊聊天吧")
        ok = reply.get("mock_backend") == "easy"
        passed &= ok
        print(f"{'PASS' if ok else 'FAIL'} initial chitchat -> {reply.get('mock_backend')} (expected easy)")

        routes["easy"] = ["hard"]
        write_config(config, port, model_dir.resolve(), backends, routes)
        time.sleep(4)
        reply = chat(base_url, "你好呀，今天心情不错，陪我聊聊天吧")
        ok = reply.get("mock_backend") == "hard"
        passed &= ok
        print(f"{'PASS' if ok else 'FAIL'} hot reload easy->hard -> {reply.get('mock_backend')} (expected hard)")

        write_config(config, port, model_dir.resolve(), backends, routes,
                     shadow=True, shadow_target="middle")
        time.sleep(4)
        before = backends["middle"].request_count()
        reply = chat(base_url, "用 Python 写一个快速排序，并给出单元测试")
        served = reply.get("mock_backend")
        delta = backends["middle"].request_count() - before
        ok = served == "middle" and delta == 1
        passed &= ok
        print(f"{'PASS' if ok else 'FAIL'} shadow request served by {served} (expected middle)")

        stats = request(base_url + "/stats?format=json")
        ok = (
            stats.get("shadow_requests") == 1
            and stats.get("would_route", {}).get("hard") == 1
            and "middle" in stats.get("levels", {})
            and "middle" in stats.get("targets", {})
        )
        passed &= ok
        print(
            f"{'PASS' if ok else 'FAIL'} stats shadow_requests={stats.get('shadow_requests')} "
            f"routed={stats.get('routed')} would_route={stats.get('would_route')}"
        )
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
            config.unlink()
        except OSError:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
