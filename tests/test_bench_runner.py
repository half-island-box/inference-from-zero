"""P3：统一 runner 端到端（假服务 / 启动子进程 / 矩阵 / 基线回归 / 精确 prompt）。"""

from __future__ import annotations

import json
import socket
import sys
from pathlib import Path

import pytest

pytest.importorskip("aiohttp")
pytest.importorskip("zmq")

from fake_openai_server import fake_openai_server  # noqa: E402

from tools.benchkit import datasets, runner  # noqa: E402
from tools.benchkit.profiles import Profile, load_profile  # noqa: E402
from tools.benchkit.server_ctl import check_health  # noqa: E402
from tools.benchkit.store import RunStore  # noqa: E402

_FAKE_MINISGL = """
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

port = int(sys.argv[1])

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _json(self, data, status=200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/v1":
            self._json({"status": "ok"})
        elif self.path == "/stats":
            self._json({
                "available": True,
                "num_running_reqs": 1,
                "num_waiting_reqs": 0,
                "kv_total_pages": 100,
                "kv_free_pages": 90,
                "kv_used_pages": 10,
                "kv_cache_pages": 5,
                "prefix_cache_hit_rate": 0.0,
                "gpu_memory_reserved_bytes": 256 * 1024 * 1024,
            })
        else:
            self._json({"error": "not found"}, status=404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for token in ("A", "B"):
            chunk = {
                "id": "chatcmpl-test",
                "choices": [{"index": 0, "delta": {"content": token}, "finish_reason": None}],
            }
            self.wfile.write(f"data: {json.dumps(chunk)}\\n\\n".encode())
            self.wfile.flush()
        end = {
            "id": "chatcmpl-test",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
        }
        self.wfile.write(f"data: {json.dumps(end)}\\n\\n".encode())
        usage = {
            "id": "chatcmpl-test",
            "choices": [],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        }
        self.wfile.write(f"data: {json.dumps(usage)}\\n\\n".encode())
        self.wfile.write(b"data: [DONE]\\n\\n")
        self.wfile.flush()

print("fake minisgl ready", flush=True)
ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
"""


def _write_profile(
    tmp_path: Path,
    *,
    name: str = "runner-test",
    mode: str = "serving",
    bench: dict | None = None,
    server: dict | None = None,
    offline: dict | None = None,
    tags: list[str] | None = None,
) -> Path:
    data: dict = {
        "name": name,
        "mode": mode,
        "server": server or {"model": "test-model"},
        "bench": bench
        or {
            "num_requests": 2,
            "concurrency": 2,
            "input_len": 8,
            "output_len": 3,
            "warmup": 1,
            "sample_interval": 0.02,
        },
        "tags": tags or [],
    }
    if offline is not None:
        data["offline"] = offline
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_runner_serving_with_existing_server(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    profile_path = _write_profile(tmp_path, tags=["custom"])
    bench_dir = tmp_path / "bench"
    log_path = tmp_path / "log.md"
    stats = {
        "num_running_reqs": 2,
        "kv_total_pages": 100,
        "kv_free_pages": 80,
        "kv_used_pages": 20,
        "gpu_memory_reserved_bytes": 512 * 1024**2,
    }
    with fake_openai_server(tokens=("A", "B", "C"), token_delay_s=0.005, stats=stats) as server:
        rc = runner.main(
            [
                "--profile",
                str(profile_path),
                "--base-url",
                server.base_url,
                "--bench-dir",
                str(bench_dir),
                "--run-label",
                "serving-test",
                "--tag",
                "ci",
                "--append-log",
                "--log-path",
                str(log_path),
                "--log-stage",
                "6",
                "--log-note",
                "p3 e2e",
            ]
        )
    assert rc == 0
    out = capsys.readouterr().out
    assert "[serving]" in out
    assert "run_id=" in out

    store = RunStore(bench_dir)
    rows = store.list_runs()
    assert len(rows) == 1
    row = rows[0]
    assert row["label"] == "serving-test"
    assert set(row["tags"]) == {"custom", "ci", "profile:runner-test"}
    assert row["peak_memory_gb"] == pytest.approx(0.5)

    record = store.get(row["run_id"])
    assert record is not None
    assert record.meta.notes == "p3 e2e"
    assert record.meta.mode == "serving"
    assert record.config["launch_server"] is False
    assert record.config["base_url"]
    assert record.config["profile"] == "runner-test"
    assert len(record.requests) == 2
    assert all(record.requests[i].output_tokens == 3 for i in range(2))
    assert len(record.server_stats) >= 1
    assert record.server_stats[0]["kv_free_pages"] == 80
    log_text = log_path.read_text(encoding="utf-8")
    assert row["run_id"] in log_text
    assert "p3 e2e" in log_text


def test_runner_concurrency_sweep_override(tmp_path: Path) -> None:
    profile_path = _write_profile(tmp_path)
    bench_dir = tmp_path / "bench"
    with fake_openai_server(tokens=("A", "B"), token_delay_s=0.001) as server:
        rc = runner.main(
            [
                "--profile",
                str(profile_path),
                "--base-url",
                server.base_url,
                "--bench-dir",
                str(bench_dir),
                "--concurrency",
                "1,2",
                "--sample-interval",
                "0",
            ]
        )
    assert rc == 0
    rows = RunStore(bench_dir).list_runs()
    assert len(rows) == 2
    assert len({row["run_id"] for row in rows}) == 2
    records = [RunStore(bench_dir).get(row["run_id"]) for row in rows]
    assert {rec.config["concurrency"] for rec in records if rec is not None} == {1, 2}


def test_runner_baseline_latest_detects_regression(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    profile_path = _write_profile(
        tmp_path,
        bench={
            "num_requests": 2,
            "concurrency": 2,
            "input_len": 8,
            "output_len": 4,
            "warmup": 0,
            "sample_interval": 0.02,
        },
    )
    bench_dir = tmp_path / "bench"
    common = [
        "--profile",
        str(profile_path),
        "--bench-dir",
        str(bench_dir),
    ]
    with fake_openai_server(tokens=("A", "B", "C", "D"), token_delay_s=0.001) as server1:
        assert runner.main(common + ["--base-url", server1.base_url]) == 0
    capsys.readouterr()
    with fake_openai_server(tokens=("A", "B", "C", "D"), token_delay_s=0.03) as server2:
        rc = runner.main(common + ["--base-url", server2.base_url, "--baseline", "latest"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "REGRESSED" in out
    assert "FAIL" in out
    assert len(RunStore(bench_dir).list_runs()) == 2


def test_runner_launches_and_stops_server(tmp_path: Path, monkeypatch, capsys) -> None:  # type: ignore[no-untyped-def]
    script = tmp_path / "fake_minisgl.py"
    script.write_text(_FAKE_MINISGL, encoding="utf-8")
    port = _free_port()
    profile_path = _write_profile(
        tmp_path,
        server={"model": "test-model", "port": port, "startup_timeout": 10.0},
        bench={
            "num_requests": 2,
            "concurrency": 2,
            "input_len": 8,
            "output_len": 2,
            "warmup": 0,
            "sample_interval": 0.02,
        },
    )
    monkeypatch.setattr(
        runner,
        "build_server_command",
        lambda config: [sys.executable, str(script), str(config["port"])],
    )
    bench_dir = tmp_path / "bench"
    rc = runner.main(
        [
            "--profile",
            str(profile_path),
            "--bench-dir",
            str(bench_dir),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0, out
    store = RunStore(bench_dir)
    rows = store.list_runs()
    assert len(rows) == 1
    record = store.get(rows[0]["run_id"])
    assert record is not None
    assert record.config["launch_server"] is True
    log_path = Path(record.config["server_log"])
    assert log_path.exists()
    assert "fake minisgl ready" in log_path.read_text(encoding="utf-8")
    assert not check_health(f"http://127.0.0.1:{port}", timeout_s=0.2)


def test_runner_exact_input_uses_tokenizer(tmp_path: Path) -> None:
    class CharTokenizer:
        vocab_size = 64

        def apply_chat_template(self, messages, tokenize, add_generation_prompt):  # type: ignore[no-untyped-def]
            return "<" + messages[0]["content"] + ">"

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [ord(ch) - 33 for ch in text]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "".join(chr(i + 33) for i in ids)

    tokenizer = CharTokenizer()
    profile = Profile.from_dict(
        {
            "name": "exact-test",
            "mode": "serving",
            "server": {"model": "test-model"},
            "bench": {
                "num_requests": 2,
                "concurrency": 1,
                "input_len": 12,
                "output_len": 2,
                "warmup": 0,
                "exact_input": True,
                "sample_interval": 0,
            },
        }
    )
    bench_dir = tmp_path / "bench"
    with fake_openai_server(tokens=("A", "B"), token_delay_s=0.0) as server:
        records, _comparisons, exit_code = runner.run_profile(
            profile,
            bench_dir=bench_dir,
            base_url=server.base_url,
            tokenizer=tokenizer,
            printer=lambda _msg: None,
        )
        payloads = list(server.payloads)
    assert exit_code == 0
    assert len(records) == 1
    assert len(payloads) == 2
    for payload in payloads:
        content = payload["messages"][0]["content"]
        assert datasets.count_chat_tokens(tokenizer, content) == 12


def test_runner_derives_offline_profile_and_lists_profiles(
    tmp_path: Path, capsys, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    assert runner.main(["--list-profiles"]) == 0
    out = capsys.readouterr().out
    assert "smoke" in out and "offline" in out

    profile = load_profile("smoke")
    args = runner.parse_args(["--profile", "smoke", "--mode", "offline"])
    runner._apply_cli_overrides(profile, args, "offline")
    assert profile.mode == "offline"
    assert profile.offline["model"] == "Qwen/Qwen3-0.6B"
    assert profile.offline["max_running_req"] == 32
    assert profile.server == {}

    # 未知 profile 返回 1
    assert runner.main(["--profile", "unknown-profile", "--bench-dir", str(tmp_path)]) == 1
    assert "error:" in capsys.readouterr().err
