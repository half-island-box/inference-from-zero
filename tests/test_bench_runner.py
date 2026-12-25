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


def test_runner_writes_v2_spec_and_sweep_metadata(tmp_path: Path) -> None:
    profile_path = _write_profile(tmp_path)
    bench_dir = tmp_path / "bench"
    with fake_openai_server(tokens=("A", "B"), token_delay_s=0.0) as server:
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
    records = [RunStore(bench_dir).get(row["run_id"]) for row in rows]
    assert all(record is not None for record in records)
    valid_records = [record for record in records if record is not None]
    assert len(valid_records) == 2
    assert len({record.experiment_id for record in valid_records}) == 1
    assert len({record.case_id for record in valid_records}) == 2
    for record in valid_records:
        assert record.schema_version == 2
        assert record.workload["scenario"] == "custom"
        assert record.workload["sweep_axis"] == {
            "name": "concurrency",
            "value": record.workload["concurrency"],
        }
        assert record.engine["model"]["id"] == "test-model"
        assert record.engine["attention"]["backend"] == "torch"
        assert record.engine["kv_cache"]["management"] == "paged"
        assert record.engine["parallelism"]["type"] == "single"
        assert record.engine["cuda_graph"]["enabled"] is False
        assert record.environment["torch_version"]
        assert all(req.cache_phase == "none" for req in record.requests)


def test_runner_prefix_cache_phases_and_metrics(tmp_path: Path) -> None:
    profile_path = tmp_path / "prefix.json"
    profile_path.write_text(
        json.dumps(
            {
                "name": "prefix-test",
                "mode": "serving",
                "engine": {"model": "test-model", "cache_type": "radix", "page_size": 16},
                "workload": {
                    "scenario": "prefix_cache",
                    "num_requests": 3,
                    "concurrency": 1,
                    "input_len": 8,
                    "shared_prefix_len": 4,
                    "output_len": 3,
                    "cache_state": "mixed",
                    "warmup": 0,
                    "sample_interval": 0,
                },
            }
        ),
        encoding="utf-8",
    )
    bench_dir = tmp_path / "bench"
    with fake_openai_server(tokens=("A", "B", "C"), token_delay_s=0.002) as server:
        rc = runner.main(
            [
                "--profile",
                str(profile_path),
                "--base-url",
                server.base_url,
                "--bench-dir",
                str(bench_dir),
            ]
        )
    assert rc == 0
    record = RunStore(bench_dir).get(RunStore(bench_dir).list_runs()[0]["run_id"])
    assert record is not None
    assert record.workload["scenario"] == "prefix_cache"
    assert record.workload["shared_prefix_len"] == 4
    assert [req.cache_phase for req in record.requests] == ["cold", "warm", "warm"]
    assert record.summary.prefix_cache is not None
    prefix = record.summary.prefix_cache
    assert prefix["cold_ttft_p50_ms"] is not None
    assert prefix["warm_ttft_p50_ms"] is not None
    assert prefix["cold_ttft_p95_ms"] is not None
    assert prefix["warm_ttft_p95_ms"] is not None
    assert "p95" in record.summary.ttft_ms


def test_assign_cache_phases_prefers_cached_tokens() -> None:
    from tools.benchkit.schema import RequestRecord

    records = [
        RequestRecord(index=0, ok=True, cached_tokens=0),
        RequestRecord(index=1, ok=True, cached_tokens=4),
        RequestRecord(index=2, ok=True, cached_tokens=4),
    ]
    runner._assign_cache_phases(records, "prefix_cache", "cold")
    assert [record.cache_phase for record in records] == ["cold", "warm", "warm"]
    runner._assign_cache_phases(records, "custom", "warm")
    assert all(record.cache_phase == "none" for record in records)


def test_runner_uses_runtime_engine_info(tmp_path: Path) -> None:
    profile_path = tmp_path / "engine-info.json"
    profile_path.write_text(
        json.dumps(
            {
                "name": "runtime-engine",
                "mode": "serving",
                "engine": {
                    "model": "fallback-model",
                    "page_size": 16,
                    "cache_type": "radix",
                    "scheduler_policy": "prefill_first",
                },
                "workload": {
                    "num_requests": 2,
                    "concurrency": 2,
                    "input_len": 8,
                    "output_len": 3,
                    "sample_interval": 0,
                },
            }
        ),
        encoding="utf-8",
    )
    engine_info = {
        "model": {
            "id": "runtime-model",
            "dtype": "bfloat16",
            "quantization": {"method": "none", "bits": None, "group_size": None},
        },
        "attention": {
            "backend": "fa",
            "prefill_backend": "fa",
            "decode_backend": "fa",
            "page_size": 32,
            "extra": {},
        },
        "kv_cache": {
            "management": "radix",
            "prefix_cache_type": "radix",
            "page_size": 32,
            "num_pages": 123,
            "token_capacity": 3936,
            "memory_ratio": 0.75,
            "gpu_memory_utilization": 0.75,
            "quantization": {"method": "none", "bits": None},
        },
        "scheduler": {
            "mode": "continuous_batching",
            "policy": "interleave",
            "chunked_prefill": True,
            "max_extend_tokens": 512,
            "max_running_req": 8,
            "pd_separation": {"enabled": False},
        },
        "parallelism": {
            "type": "single",
            "tp_size": 1,
            "dp_size": 1,
            "pp_size": 1,
            "world_size": 1,
        },
        "cuda_graph": {
            "enabled": False,
            "captured_batch_sizes": [],
            "max_capture_batch_size": None,
        },
    }
    environment = {
        "gpu_model": "RTX 3090",
        "gpu_count": 1,
        "gpu_total_memory_bytes": 24 * 1024**3,
        "torch_version": "2.11.0",
    }
    bench_dir = tmp_path / "bench"
    with fake_openai_server(
        tokens=("A", "B", "C"),
        token_delay_s=0.0,
        engine_info=engine_info,
        environment=environment,
    ) as server:
        rc = runner.main(
            [
                "--profile",
                str(profile_path),
                "--base-url",
                server.base_url,
                "--bench-dir",
                str(bench_dir),
            ]
        )
    assert rc == 0
    record = RunStore(bench_dir).get(RunStore(bench_dir).list_runs()[0]["run_id"])
    assert record is not None
    assert record.engine["model"]["id"] == "runtime-model"
    assert record.engine["attention"]["backend"] == "fa"
    assert record.engine["attention"]["page_size"] == 32
    assert record.engine["kv_cache"]["num_pages"] == 123
    assert record.engine["kv_cache"]["token_capacity"] == 3936
    assert record.engine["kv_cache"]["memory_ratio"] == 0.75
    assert record.engine["scheduler"]["policy"] == "interleave"
    assert record.engine["scheduler"]["max_running_req"] == 8
    assert record.environment["gpu_model"] == "RTX 3090"
    assert record.environment["gpu_total_memory_gb"] == pytest.approx(24.0)


def test_runner_rejects_unimplemented_engine_features(tmp_path: Path) -> None:
    profile_path = tmp_path / "bad-feature.json"
    profile_path.write_text(
        json.dumps(
            {
                "name": "bad-feature",
                "mode": "serving",
                "engine": {
                    "model": "test-model",
                    "model_quantization": {"method": "gptq", "bits": 4},
                },
                "workload": {"num_requests": 1, "sample_interval": 0},
            }
        ),
        encoding="utf-8",
    )
    bench_dir = tmp_path / "bench"
    with fake_openai_server(tokens=("A",), token_delay_s=0.0) as server:
        rc = runner.main(
            [
                "--profile",
                str(profile_path),
                "--base-url",
                server.base_url,
                "--bench-dir",
                str(bench_dir),
            ]
        )
    assert rc == 1
    assert RunStore(bench_dir).list_runs() == []


def test_runner_cuda_device_option_normalization_and_override() -> None:
    args = runner.parse_args(["--profile", "smoke", "--cuda-device", "1"])
    assert args.cuda_device == "cuda:1"
    assert runner.parse_args(["--gpu", "cuda:2"]).cuda_device == "cuda:2"
    assert runner.parse_args(["--cuda-device", "0"]).cuda_device == "cuda:0"
    assert runner.parse_args(["--cuda-device", "cuda"]).cuda_device == "cuda"
    with pytest.raises(SystemExit):
        runner.parse_args(["--cuda-device", "bad-card"])

    serving = load_profile("smoke")
    serving_args = runner.parse_args(["--profile", "smoke", "--cuda-device", "1"])
    runner._apply_cli_overrides(serving, serving_args, "serving")
    assert serving.engine["device"] == "cuda:1"

    offline = load_profile("smoke")
    offline_args = runner.parse_args(["--profile", "smoke", "--mode", "offline", "--gpu", "1"])
    runner._apply_cli_overrides(offline, offline_args, "offline")
    assert offline.engine["device"] == "cuda:1"
    offline_cfg = runner.build_offline_config(offline.engine, offline.cases()[0])
    assert offline_cfg.device == "cuda:1"

    # 兼容旧 --device cuda:N 写法
    legacy = load_profile("smoke")
    legacy_args = runner.parse_args(["--profile", "smoke", "--device", "cuda:2"])
    runner._apply_cli_overrides(legacy, legacy_args, "serving")
    assert legacy.engine["device"] == "cuda:2"

    conflict = load_profile("smoke")
    conflict_args = runner.parse_args(
        ["--profile", "smoke", "--device", "cuda:0", "--cuda-device", "1"]
    )
    with pytest.raises(ValueError, match="mutually exclusive"):
        runner._apply_cli_overrides(conflict, conflict_args, "serving")
    assert runner.main(["--profile", "smoke", "--device", "cuda:0", "--cuda-device", "1"]) == 1
