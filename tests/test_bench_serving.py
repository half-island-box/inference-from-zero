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
