"""P3：ServerController 命令构造、健康检查与进程启停（CPU）。"""

from __future__ import annotations

import socket
import sys
from pathlib import Path

import pytest

from tools.benchkit.server_ctl import (
    ServerController,
    base_url_from_config,
    build_server_command,
    check_health,
)

_FAKE_SERVER = """
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

port = int(sys.argv[1])

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        if self.path == "/v1":
            body = json.dumps({"status": "ok"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

print("fake server ready", flush=True)
HTTPServer(("127.0.0.1", port), Handler).serve_forever()
"""


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_build_server_command() -> None:
    cmd = build_server_command(
        {
            "model": "Qwen/Qwen3-0.6B",
            "device": "cuda:1",
            "page_size": 16,
            "cache_type": "radix",
            "silent_output": True,
            "log_level": None,
            "stats_interval": 0.2,
            "sched_policy": "decode_first",
        },
        python_executable="/usr/bin/python",
    )
    assert cmd[:3] == ["/usr/bin/python", "-m", "minisgl"]
    assert "--model" in cmd and cmd[cmd.index("--model") + 1] == "Qwen/Qwen3-0.6B"
    assert cmd[cmd.index("--page-size") + 1] == "16"
    assert cmd[cmd.index("--cache-type") + 1] == "radix"
    assert "--silent-output" in cmd
    assert "--log-level" not in cmd
    assert cmd[cmd.index("--stats-interval") + 1] == "0.2"
    assert cmd[cmd.index("--sched-policy") + 1] == "decode_first"
    assert base_url_from_config({"host": "0.0.0.0", "port": 3000}) == "http://0.0.0.0:3000"
    assert base_url_from_config({}) == "http://127.0.0.1:1919"
    with pytest.raises(KeyError, match="unknown server config key"):
        build_server_command({"not_a_flag": 1})


def test_server_controller_start_health_stop(tmp_path: Path) -> None:
    script = tmp_path / "fake_server.py"
    script.write_text(_FAKE_SERVER, encoding="utf-8")
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    log_path = tmp_path / "logs" / "server.log"
    controller = ServerController(
        [sys.executable, str(script), str(port)],
        base_url=base_url,
        log_path=log_path,
        startup_timeout=10.0,
        startup_poll_s=0.05,
    )
    with controller:
        assert controller.process is not None
        assert check_health(base_url)
        assert not check_health(f"http://127.0.0.1:{_free_port()}", timeout_s=0.1)
    assert controller.process is None
    assert log_path.exists()
    assert "fake server ready" in log_path.read_text(encoding="utf-8")
    assert not check_health(base_url, timeout_s=0.2)


def test_server_controller_early_exit_and_timeout(tmp_path: Path) -> None:
    log_path = tmp_path / "early.log"
    controller = ServerController(
        [sys.executable, "-c", "import sys; print('boom', flush=True); sys.exit(3)"],
        base_url="http://127.0.0.1:9",
        log_path=log_path,
        startup_timeout=5.0,
        startup_poll_s=0.05,
    )
    controller.start()
    with pytest.raises(RuntimeError, match="code=3"):
        controller.wait_ready()
    assert "boom" in controller.log_tail()
    assert controller.process is None

    sleeper = ServerController(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        base_url="http://127.0.0.1:9",
        log_path=tmp_path / "timeout.log",
        startup_timeout=0.2,
        startup_poll_s=0.05,
    )
    sleeper.start()
    with pytest.raises(TimeoutError):
        sleeper.wait_ready()
    assert sleeper.process is None
