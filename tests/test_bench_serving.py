"""阶段 6：压测脚本的纯 CPU 工具函数。"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location(
    "bench_serving", ROOT / "scripts" / "bench_serving.py"
)
assert _spec is not None and _spec.loader is not None
bench = importlib.util.module_from_spec(_spec)
# dataclass 解析字符串注解时需要能从 sys.modules 找到所属模块
sys.modules["bench_serving"] = bench
_spec.loader.exec_module(bench)


def test_percentile() -> None:
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert bench.percentile(values, 50) == 3.0
    assert bench.percentile(values, 99) == 5.0
    assert bench.percentile([], 50) == 0.0


def test_make_payload_stream_flag() -> None:
    payload = json.loads(bench.make_payload("m", "hello", 8, True))
    assert payload["stream"] is True
    assert payload["max_tokens"] == 8
    assert payload["ignore_eos"] is True
    assert payload["messages"][0]["content"] == "hello"


def test_make_prompt_approximates_length() -> None:
    prompt = bench.make_prompt(10)
    assert prompt.count("fox") >= 1


def test_summarize_reports_failures() -> None:
    class Args:
        input_len = 10
        output_len = 4

    results = [
        bench.RequestResult(True, 10.0, [1.0, 1.0], 3),
        bench.RequestResult(False, 0.0, error="boom"),
    ]
    summary = bench.summarize(results, Args())  # type: ignore[arg-type]
    assert summary["ok"] == 1
    assert summary["failed"] == 1
    assert summary["first_error"] == "boom"
    assert summary["tokens"] == 3


def test_record_and_append_log_end_to_end(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import pytest

    pytest.importorskip("aiohttp")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from fake_openai_server import fake_openai_server

    from tools.benchkit.store import RunStore

    bench_dir = tmp_path / "bench"
    log_path = tmp_path / "log.md"
    with fake_openai_server(tokens=("A", "B", "C"), token_delay_s=0.002) as server:
        rc = bench.main(
            [
                "--base-url",
                server.base_url,
                "--num-requests",
                "2",
                "--concurrency",
                "2",
                "--input-len",
                "20",
                "--output-len",
                "3",
                "--record",
                "--bench-dir",
                str(bench_dir),
                "--run-label",
                "serving",
                "--tag",
                "ci",
                "--append-log",
                "--log-path",
                str(log_path),
                "--log-stage",
                "6",
                "--log-note",
                "e2e",
            ]
        )
    assert rc == 0

    store = RunStore(bench_dir)
    runs = store.list_runs()
    assert len(runs) == 1
    row = runs[0]
    assert row["label"] == "serving"
    assert row["tags"] == ["ci"]
    assert row["ok"] == 2 and row["failed"] == 0
    assert row["output_throughput_tok_s"] > 0

    run_id = row["run_id"]
    for name in ("config.json", "metrics.json", "requests.jsonl", "server_stats.jsonl"):
        assert (bench_dir / "runs" / run_id / name).exists()
    record = store.get(run_id)
    assert record is not None
    assert record.meta.notes == "e2e"
    assert record.config["concurrency"] == 2
    assert len(record.requests) == 2
    assert record.summary.output_tokens == 6
    assert record.schema_version == 2
    assert record.workload["scenario"] == "custom"
    assert record.workload["concurrency"] == 2
    assert record.engine["model"]["id"] == "Qwen/Qwen3-0.6B"
    assert record.engine["parallelism"]["type"] == "single"
    assert record.environment["torch_version"]

    log_text = log_path.read_text(encoding="utf-8")
    assert "服务化压测" in log_text
    assert run_id in log_text


def test_record_failed_run_exit_code(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import pytest

    pytest.importorskip("aiohttp")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from fake_openai_server import fake_openai_server

    from tools.benchkit.store import RunStore

    bench_dir = tmp_path / "bench"
    with fake_openai_server(mode="error", status=503) as server:
        rc = bench.main(
            [
                "--base-url",
                server.base_url,
                "--num-requests",
                "1",
                "--concurrency",
                "1",
                "--record",
                "--bench-dir",
                str(bench_dir),
            ]
        )
    assert rc == 1
    runs = RunStore(bench_dir).list_runs()
    assert len(runs) == 1
    assert runs[0]["failed"] == 1


def test_record_collects_server_stats_and_peak_memory(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import pytest

    pytest.importorskip("aiohttp")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from fake_openai_server import fake_openai_server

    from tools.benchkit.store import RunStore

    bench_dir = tmp_path / "bench"
    stats = {
        "num_running_reqs": 2,
        "num_waiting_reqs": 0,
        "kv_total_pages": 100,
        "kv_free_pages": 80,
        "kv_used_pages": 20,
        "kv_cache_pages": 10,
        "prefix_cache_hit_rate": 0.25,
        "gpu_memory_reserved_bytes": 512 * 1024**2,
    }
    with fake_openai_server(tokens=("A", "B", "C"), token_delay_s=0.02, stats=stats) as server:
        rc = bench.main(
            [
                "--base-url",
                server.base_url,
                "--num-requests",
                "2",
                "--concurrency",
                "2",
                "--input-len",
                "20",
                "--output-len",
                "3",
                "--record",
                "--bench-dir",
                str(bench_dir),
                "--sample-interval",
                "0.02",
            ]
        )
    assert rc == 0
    store = RunStore(bench_dir)
    runs = store.list_runs()
    assert len(runs) == 1
    assert runs[0]["peak_memory_gb"] == pytest.approx(0.5)
    record = store.get(runs[0]["run_id"])
    assert record is not None
    assert len(record.server_stats) >= 1
    sample = record.server_stats[0]
    assert sample["num_running_reqs"] == 2
    assert sample["kv_free_pages"] == 80
    assert sample["prefix_cache_hit_rate"] == 0.25
    assert sample["t_s"] >= 0
    assert record.summary.peak_memory_gb == pytest.approx(0.5)
