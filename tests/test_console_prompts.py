"""控制台请求 prompt 还原（方案 A）：按配置/产物派生 prompt 与详情交互资源。"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

import console.prompts as prompts_mod
from console.server import create_app
from tools.benchkit import datasets
from tools.benchkit.schema import MetricSummary, RequestRecord, RunMeta, RunRecord
from tools.benchkit.store import RunStore


def _record(
    run_id: str,
    *,
    mode: str = "serving",
    config: dict,
    num_requests: int = 2,
    model: str = "Qwen/Qwen3-0.6B",
) -> RunRecord:
    return RunRecord(
        meta=RunMeta(
            run_id=run_id,
            created_at="2026-12-20T12:00:00Z",
            label="prompt-test",
            mode=mode,
            model=model,
            git_commit="abc1234",
        ),
        config=config,
        summary=MetricSummary(ok=num_requests, total=num_requests, wall_time_s=1.0),
        requests=[
            RequestRecord(
                index=index,
                ok=True,
                ttft_ms=10.0,
                itl_ms=[2.0, 3.0],
                output_tokens=3,
                input_tokens=16,
                finish_reason="length",
            )
            for index in range(num_requests)
        ],
    )


class _FakeTokenizer:
    vocab_size = 30000

    def __init__(self) -> None:
        self.decode_calls = 0

    def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=True):
        return messages[0]["content"]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(char) for char in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        self.decode_calls += 1
        return "".join(chr(int(item)) for item in ids)


def test_serving_text_prompt_derived_and_metadata(tmp_path: Path) -> None:
    params = {
        "scenario": "prefix_cache",
        "num_requests": 3,
        "input_len": 60,
        "output_len": 4,
        "shared_prefix": 10,
        "shared_prefix_len": 10,
        "seed": 7,
        "exact_input": False,
    }
    config = {"mode": "serving", "bench": params, **params}
    store = RunStore(tmp_path)
    artifact_dir = store.save(_record("run-text", config=config, num_requests=3))
    client = TestClient(create_app(tmp_path))

    expected = datasets.make_text_prompts(60, 3, shared_prefix=10, seed=7)
    detail = client.get("/api/runs/run-text").json()
    assert len(detail["requests"]) == 3
    for index, request in enumerate(detail["requests"]):
        assert request["index"] == index
        assert request["prompt_source"] == "derived"
        assert request["prompt_kind"] == "text"
        assert request["prompt_preview"] == expected[index][:200] + "…"
        assert request["prompt_chars"] == len(expected[index])
        assert request["prompt_token_count"] is None
        assert request["prompt_reason"] is None

    response = client.get("/api/runs/run-text/requests/2/prompt")
    assert response.status_code == 200
    payload = response.json()
    assert payload["run_id"] == "run-text"
    assert payload["index"] == 2
    assert payload["source"] == "derived"
    assert payload["kind"] == "text"
    assert payload["prompt"] == expected[2]
    assert payload["prompt_preview"] == expected[2][:200] + "…"
    assert payload["token_ids"] is None
    assert payload["reason"] is None

    assert client.get("/api/runs/run-text/requests/3/prompt").status_code == 404
    assert client.get("/api/runs/missing/requests/0/prompt").status_code == 404

    # 方案 A 只读：产物文件不写入 prompt 元数据
    raw_request = json.loads(
        (Path(artifact_dir) / "requests.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert "prompt_preview" not in raw_request
    assert "prompt_source" not in raw_request


def test_legacy_bench_serving_prompt_uses_make_prompt(tmp_path: Path) -> None:
    config = {
        "model": "Qwen/Qwen3-0.6B",
        "num_requests": 2,
        "concurrency": 2,
        "input_len": 30,
        "output_len": 8,
        "warmup": 0,
    }
    RunStore(tmp_path).save(_record("run-legacy-serving", config=config))
    client = TestClient(create_app(tmp_path))

    expected = datasets.make_prompt(30)
    detail = client.get("/api/runs/run-legacy-serving").json()
    assert detail["requests"][0]["prompt_source"] == "derived"
    assert detail["requests"][0]["prompt_preview"] == expected[:200] + (
        "…" if len(expected) > 200 else ""
    )
    payload = client.get("/api/runs/run-legacy-serving/requests/1/prompt").json()
    assert payload["source"] == "derived"
    assert payload["kind"] == "text"
    assert payload["prompt"] == expected


def test_exact_input_is_lazy_and_resolves_with_tokenizer(tmp_path: Path, monkeypatch) -> None:
    fake = _FakeTokenizer()
    calls: list[tuple[str, str]] = []

    def fake_loader(model: str, model_source: str):
        calls.append((model, model_source))
        return fake

    monkeypatch.setattr(prompts_mod, "load_tokenizer", fake_loader)
    params = {
        "scenario": "interactive",
        "num_requests": 2,
        "input_len": 16,
        "output_len": 4,
        "seed": 5,
        "exact_input": True,
    }
    config = {
        "mode": "serving",
        "bench": params,
        "server": {"model": "Qwen/Qwen3-0.6B", "model_source": "modelscope"},
        **params,
    }
    RunStore(tmp_path).save(_record("run-exact", config=config))
    client = TestClient(create_app(tmp_path))

    detail = client.get("/api/runs/run-exact").json()
    assert calls == []
    assert detail["requests"][0]["prompt_source"] == "lazy"
    assert detail["requests"][0]["prompt_preview"] is None
    assert detail["requests"][0]["prompt_reason"] is None

    expected = datasets.make_exact_chat_prompts(fake, 16, 2, seed=5)
    payload = client.get("/api/runs/run-exact/requests/1/prompt").json()
    assert payload["source"] == "derived"
    assert payload["kind"] == "text"
    assert payload["prompt"] == expected[1]
    assert payload["prompt_chars"] == len(expected[1])
    assert calls == [("Qwen/Qwen3-0.6B", "modelscope")]

    payload_zero = client.get("/api/runs/run-exact/requests/0/prompt").json()
    assert payload_zero["prompt"] == expected[0]
    assert len(calls) == 1


def test_exact_input_tokenizer_unavailable_and_invalid_shared_prefix(
    tmp_path: Path, monkeypatch
) -> None:
    def failing_loader(model: str, model_source: str):
        raise SystemExit("modelscope is required")

    monkeypatch.setattr(prompts_mod, "load_tokenizer", failing_loader)
    params = {
        "num_requests": 1,
        "input_len": 16,
        "output_len": 4,
        "seed": 0,
        "exact_input": True,
    }
    RunStore(tmp_path).save(
        _record(
            "run-no-tokenizer",
            config={"mode": "serving", "bench": params, **params},
            num_requests=1,
        )
    )
    client = TestClient(create_app(tmp_path))

    payload = client.get("/api/runs/run-no-tokenizer/requests/0/prompt").json()
    assert payload["source"] == "unavailable"
    assert payload["prompt"] is None
    assert "tokenizer" in payload["reason"]
    assert "modelscope is required" in payload["reason"]

    bad_params = {**params, "shared_prefix_len": 4}
    RunStore(tmp_path).save(
        _record(
            "run-bad-exact",
            config={"mode": "serving", "bench": bad_params, **bad_params},
            num_requests=1,
        )
    )
    detail = client.get("/api/runs/run-bad-exact").json()
    assert detail["requests"][0]["prompt_source"] == "unavailable"
    assert "shared_prefix" in detail["requests"][0]["prompt_reason"]
    payload_bad = client.get("/api/runs/run-bad-exact/requests/0/prompt").json()
    assert payload_bad["source"] == "unavailable"
    assert "shared_prefix" in payload_bad["reason"]


def test_offline_prompt_returns_token_ids(tmp_path: Path) -> None:
    params = {
        "num_requests": 2,
        "input_len": 12,
        "output_len": 4,
        "shared_prefix": 4,
        "seed": 3,
        "exact_input": False,
    }
    config = {
        "mode": "offline",
        "model": "Qwen/Qwen3-0.6B",
        "offline": {"model": "Qwen/Qwen3-0.6B", "model_source": "modelscope"},
        "bench": params,
        **params,
    }
    RunStore(tmp_path).save(_record("run-offline", mode="offline", config=config, num_requests=2))
    client = TestClient(create_app(tmp_path))

    expected = datasets.make_token_prompts(12, 2, 151936, shared_prefix=4, seed=3)
    detail = client.get("/api/runs/run-offline").json()
    assert detail["requests"][0]["prompt_source"] == "derived"
    assert detail["requests"][0]["prompt_kind"] == "tokens"
    assert detail["requests"][0]["prompt_token_count"] == 12
    assert detail["requests"][0]["prompt_preview"].startswith("[")
    assert detail["requests"][0]["prompt_chars"] is None

    payload = client.get("/api/runs/run-offline/requests/1/prompt").json()
    assert payload["source"] == "derived"
    assert payload["kind"] == "tokens"
    assert payload["prompt"] is None
    assert payload["token_ids"] == expected[1]
    assert payload["token_count"] == 12


def test_legacy_artifact_cases_prompt_and_token_fallback(tmp_path: Path) -> None:
    cases = [
        {
            "id": "p00",
            "prompt": "hello prompt",
            "input_ids": [1, 2],
            "output_ids": [3],
            "stop_reason": "length",
            "timing": {"ttft_ms": 10.0, "itl_ms": [2.0]},
        },
        {
            "id": "p01",
            "input_ids": [4, 5],
            "output_ids": [6],
            "stop_reason": "length",
            "timing": {"ttft_ms": 12.0, "itl_ms": [2.0]},
        },
    ]
    payload = {
        "kind": "continuous",
        "created_at": "2026-12-20T13:00:00Z",
        "meta": {"model": "Qwen/Qwen3-0.6B"},
        "cases": cases,
    }
    artifact_path = tmp_path / "continuous" / "Qwen__Qwen3-0.6B" / "golden.json"
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    client = TestClient(create_app(tmp_path))

    detail = client.get("/api/runs/legacy-continuous-continuous__Qwen__Qwen3-0.6B").json()
    assert detail["requests"][0]["prompt_source"] == "artifact"
    assert detail["requests"][0]["prompt_kind"] == "text"
    assert detail["requests"][0]["prompt_preview"] == "hello prompt"
    assert detail["requests"][1]["prompt_source"] == "artifact"
    assert detail["requests"][1]["prompt_kind"] == "tokens"
    assert detail["requests"][1]["prompt_preview"] == "[4, 5]"

    first = client.get(
        "/api/runs/legacy-continuous-continuous__Qwen__Qwen3-0.6B/requests/0/prompt"
    ).json()
    assert first["source"] == "artifact"
    assert first["prompt"] == "hello prompt"
    second = client.get(
        "/api/runs/legacy-continuous-continuous__Qwen__Qwen3-0.6B/requests/1/prompt"
    ).json()
    assert second["source"] == "artifact"
    assert second["token_ids"] == [4, 5]


def test_missing_prompt_config_is_unavailable(tmp_path: Path) -> None:
    RunStore(tmp_path).save(
        _record(
            "run-no-config",
            config={"mode": "serving", "bench": {"num_requests": 1}},
            num_requests=1,
        )
    )
    client = TestClient(create_app(tmp_path))
    detail = client.get("/api/runs/run-no-config").json()
    assert detail["requests"][0]["prompt_source"] == "unavailable"
    assert "input_len" in detail["requests"][0]["prompt_reason"]
    payload = client.get("/api/runs/run-no-config/requests/0/prompt").json()
    assert payload["source"] == "unavailable"
    assert "input_len" in payload["reason"]


def test_frontend_prompt_hover_and_modal_assets() -> None:
    root = Path(__file__).resolve().parents[1]
    html = (root / "console" / "static" / "index.html").read_text(encoding="utf-8")
    js = (root / "console" / "static" / "app.js").read_text(encoding="utf-8")
    css = (root / "console" / "static" / "styles.css").read_text(encoding="utf-8")
    for dom_id in (
        "request-modal",
        "request-modal-title",
        "request-modal-body",
        "request-modal-close",
        "request-modal-backdrop",
    ):
        assert f'id="{dom_id}"' in html
    assert "pointerenter" in js
    assert "fetchRequestPrompt" in js
    assert "/requests/${index}/prompt" in js
    assert "request-modal" in js
    assert "prompt-tooltip" in js
    assert ".tooltip.prompt-tooltip" in css
    assert ".modal-panel" in css


def test_qwen3_8b_vocab_size_registered() -> None:
    assert prompts_mod._MODEL_VOCAB_SIZES["Qwen/Qwen3-8B"] == 151936
