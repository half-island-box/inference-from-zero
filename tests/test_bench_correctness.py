"""Gap 3：正确性模块（golden / serving-vs-offline / outputs 与 runner 集成）。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.benchkit import correctness
from tools.benchkit.adapters import compare_artifacts
from tools.workloads import PROMPTS


class FakeLLM:
    tokenizer = None

    def __init__(
        self,
        *,
        text: str = "AB",
        token_ids: list[int] | None = None,
        failure: int | None = None,
        logits: object = None,
    ) -> None:
        self.text = text
        self.token_ids = token_ids if token_ids is not None else [1, 2]
        self.failure = failure
        self.logits = logits

    def generate(self, prompts, params):  # type: ignore[no-untyped-def]
        results = []
        for index, _ in enumerate(prompts):
            token_ids = list(self.token_ids)
            output_ids = token_ids
            if self.failure is not None and index == self.failure:
                token_ids = token_ids[:-1] + [99]
            results.append(
                {
                    "token_ids": token_ids,
                    "output_ids": output_ids,
                    "text": self.text,
                    "stop_reason": "length",
                    "prefill_logits": self.logits,
                }
            )
        return results


def test_normalize_mode_and_config_validation() -> None:
    assert correctness.normalize_mode("offline_golden") == "golden"
    assert correctness.normalize_mode("serving_vs_offline") == "serving-offline"
    assert correctness.normalize_mode(None) == "none"
    with pytest.raises(ValueError, match="unknown correctness mode"):
        correctness.normalize_mode("bad")
    cfg = correctness.CorrectnessConfig.from_mapping(
        {"mode": "outputs", "limit": 2, "max_tokens": 3, "force_bench": True}
    )
    assert cfg.mode == "outputs" and cfg.enabled
    assert cfg.limit == 2 and cfg.max_tokens == 3 and cfg.force_bench is True
    with pytest.raises(ValueError, match="limit"):
        correctness.CorrectnessConfig(limit=0)


def test_compare_outputs_tokens_and_text() -> None:
    base = [
        {"id": "p00", "token_ids": [1, 2, 3], "text": "abc"},
        {"id": "p01", "token_ids": [4, 5], "text": "de"},
    ]
    same = correctness.compare_outputs(base, [dict(item) for item in base])
    assert same["comparable"] is True
    assert same["matched"] == 2 and same["total"] == 2
    assert correctness.outputs_match(same)

    changed = [dict(base[0]), {"id": "p01", "token_ids": [4, 6], "text": "df"}]
    result = correctness.compare_outputs(base, changed)
    assert result["matched"] == 1
    assert result["mismatches"] == [
        {"id": "p01", "first_diff": 1, "baseline_len": 2, "candidate_len": 2}
    ]
    assert not correctness.outputs_match(result)

    text_only = [
        {"id": "p00", "text": "abc", "token_ids": None},
        {"id": "p01", "text": "abd", "token_ids": None},
    ]
    text_result = correctness.compare_outputs(text_only, text_only)
    assert text_result["matched"] == 2
    assert text_result["token_exact"] is None

    missing = correctness.compare_outputs([base[0], base[1]], [base[0]])
    assert missing["missing_in_candidate"] == ["p01"]
    assert not correctness.outputs_match(missing)
    assert correctness.compare_outputs([], base)["comparable"] is False


def test_offline_golden_tokens_and_logits(tmp_path: Path) -> None:
    import numpy as np

    golden_path = tmp_path / "golden.json"
    golden = {
        "kind": "golden",
        "logits_file": "logits.npz",
        "cases": [
            {
                "id": "p00",
                "prompt": PROMPTS[0],
                "input_ids": [1],
                "output_ids": [1, 2],
                "stop_reason": "length",
            },
            {
                "id": "p01",
                "prompt": PROMPTS[1],
                "input_ids": [1],
                "output_ids": [1, 2],
                "stop_reason": "length",
            },
        ],
    }
    golden_path.write_text(json.dumps(golden), encoding="utf-8")
    np.savez(
        tmp_path / "logits.npz",
        p00=np.zeros(4, dtype=np.float32),
        p01=np.zeros(4, dtype=np.float32),
    )
    cfg = correctness.CorrectnessConfig(mode="golden", limit=2, max_tokens=2, logits_tolerance=1e-2)

    result, outputs = correctness.check_offline_golden(
        FakeLLM(logits=np.zeros(4, dtype=np.float32)), cfg, model="m", golden_path=golden_path
    )
    assert result["passed"] is True
    assert result["matched"] == 2 and result["total"] == 2
    assert result["token_exact"] is True
    assert result["logits"]["checked"] is True
    assert result["logits"]["max_abs_diff"] == pytest.approx(0.0)
    assert outputs[0]["matched"] is True
    assert outputs[0]["token_ids"] == [1, 2]

    mismatch, outputs = correctness.check_offline_golden(
        FakeLLM(failure=1), cfg, model="m", golden_path=golden_path
    )
    assert mismatch["passed"] is False
    assert mismatch["matched"] == 1
    assert mismatch["mismatches"][0]["id"] == "p01"
    assert outputs[1]["matched"] is False

    logits_bad, _ = correctness.check_offline_golden(
        FakeLLM(logits=np.full(4, 0.5, dtype=np.float32)), cfg, model="m", golden_path=golden_path
    )
    assert logits_bad["passed"] is False
    assert len(logits_bad["logits"]["failures"]) == 2

    missing, outputs = correctness.check_offline_golden(
        FakeLLM(), cfg, model="m", golden_path=tmp_path / "missing.json"
    )
    assert missing["passed"] is False
    assert "missing golden" in missing["error"]
    assert outputs == []


def test_serving_vs_offline_with_fake_server() -> None:
    pytest.importorskip("aiohttp")
    from fake_openai_server import fake_openai_server

    cfg = correctness.CorrectnessConfig(
        mode="serving-offline", limit=2, max_tokens=2, concurrency=1
    )
    offline_outputs = [
        {"id": "p00", "prompt": PROMPTS[0], "prompt_hash": "h0", "token_ids": None, "text": "AB"},
        {"id": "p01", "prompt": PROMPTS[1], "prompt_hash": "h1", "token_ids": None, "text": "AB"},
    ]
    with fake_openai_server(tokens=("A", "B"), token_delay_s=0.0) as server:
        result, outputs = correctness.check_serving_vs_offline(
            server.base_url, offline_outputs, cfg
        )
        assert result["passed"] is True
        assert result["matched"] == 2 and result["total"] == 2
        assert result["mode"] == "serving-offline"
        assert outputs[0]["text"] == "AB"
        assert outputs[0]["id"] == "p00"

    with fake_openai_server(tokens=("A", "C"), token_delay_s=0.0) as server:
        result, _ = correctness.check_serving_vs_offline(server.base_url, offline_outputs, cfg)
        assert result["passed"] is False
        assert result["mismatches"][0]["first_diff"] == 1


def test_capture_outputs_and_compare_artifacts(tmp_path: Path) -> None:
    cfg = correctness.CorrectnessConfig(mode="outputs", limit=2, max_tokens=2)
    result, outputs = correctness.capture_offline_outputs(FakeLLM(token_ids=[1, 2]), cfg)
    assert result["passed"] is True
    assert result["total"] == 2
    assert outputs[0]["token_ids"] == [1, 2]

    pytest.importorskip("aiohttp")
    from fake_openai_server import fake_openai_server

    with fake_openai_server(tokens=("A", "B"), token_delay_s=0.0) as server:
        served_result, served_outputs = correctness.capture_serving_outputs(server.base_url, cfg)
        assert served_result["passed"] is True
        assert served_outputs[0]["text"] == "AB"

    def artifact(run_id: str, outputs_payload: list[dict]) -> dict:
        return {
            "meta": {
                "run_id": run_id,
                "created_at": "2026-12-20T12:00:00Z",
                "label": "smoke",
                "mode": "serving",
                "model": "m",
                "git_commit": "abc1234",
            },
            "config": {"concurrency": 1},
            "summary": {
                "ok": 2,
                "failed": 0,
                "total": 2,
                "ttft_ms": {"p50": 10.0, "p95": 10.0, "p99": 10.0},
                "output_throughput_tok_s": 100.0,
            },
            "source": "bench_store",
            "artifact_kind": "serving",
            "capabilities": {"timing": "full", "correctness": True},
            "correctness": {"passed": True, "mode": "outputs"},
            "correctness_outputs": outputs_payload,
            "workload": {
                "scenario": "custom",
                "concurrency": 1,
                "input_len": 16,
                "output_len": 4,
                "num_requests": 2,
                "shared_prefix_len": 0,
                "cache_state": "none",
            },
            "engine": {},
        }

    base_outputs = [{"id": "p00", "token_ids": [1, 2], "text": "ab"}]
    same = compare_artifacts(
        artifact("base", base_outputs),
        artifact("cand", [{"id": "p00", "token_ids": [1, 2], "text": "ab"}]),
    )
    assert same["correctness"]["comparable"] is True
    assert same["correctness"]["matched"] == 1
    assert same["comparison_mode"] == "performance+correctness"
    assert same["passed"] is True

    bad = compare_artifacts(
        artifact("base", base_outputs),
        artifact("cand", [{"id": "p00", "token_ids": [1, 3], "text": "ac"}]),
    )
    assert bad["correctness"]["matched"] == 0
    assert bad["passed"] is False

    failed_internal = artifact("cand2", [{"id": "p00", "token_ids": [1, 2], "text": "ab"}])
    failed_internal["correctness"] = {"passed": False, "mode": "golden"}
    bad_internal = compare_artifacts(artifact("base", base_outputs), failed_internal)
    assert bad_internal["correctness_failures"] == ["candidate"]
    assert bad_internal["passed"] is False


def test_runner_correctness_serving_offline_pass_and_fail(tmp_path: Path) -> None:
    pytest.importorskip("aiohttp")
    from fake_openai_server import fake_openai_server

    from tools.benchkit.profiles import Profile
    from tools.benchkit.runner import run_profile
    from tools.benchkit.store import RunStore

    profile = Profile.from_dict(
        {
            "name": "corr",
            "mode": "serving",
            "server": {"model": "m"},
            "bench": {
                "num_requests": 2,
                "concurrency": 1,
                "input_len": 8,
                "output_len": 2,
                "warmup": 0,
                "sample_interval": 0,
            },
            "correctness": {
                "mode": "serving-offline",
                "limit": 2,
                "max_tokens": 2,
                "concurrency": 1,
            },
        }
    )
    bench_dir = tmp_path / "bench"
    with fake_openai_server(tokens=("A", "B"), token_delay_s=0.0) as server:
        records, comparisons, rc = run_profile(
            profile,
            bench_dir=bench_dir,
            base_url=server.base_url,
            llm=FakeLLM(text="AB"),
            printer=lambda _msg: None,
        )
    assert rc == 0 and comparisons == []
    assert len(records) == 1
    record = records[0]
    assert record.correctness is not None
    assert record.correctness["passed"] is True
    assert record.correctness["matched"] == 2
    assert len(record.correctness_outputs) == 2
    assert (bench_dir / "runs" / record.meta.run_id / "correctness_outputs.jsonl").exists()
    restored = RunStore(bench_dir).get(record.meta.run_id)
    assert restored is not None and len(restored.correctness_outputs) == 2

    bench_fail = tmp_path / "bench-fail"
    with fake_openai_server(tokens=("A", "B"), token_delay_s=0.0) as server:
        records, _comparisons, rc = run_profile(
            profile,
            bench_dir=bench_fail,
            base_url=server.base_url,
            llm=FakeLLM(text="ZZ"),
            printer=lambda _msg: None,
        )
    assert rc == 1
    assert len(records) == 1
    assert records[0].correctness["passed"] is False
    assert records[0].config.get("correctness_skipped") is True
    assert records[0].summary.total == 0

    profile_force = Profile.from_dict(
        {
            **{
                "name": "corr",
                "mode": "serving",
                "server": {"model": "m"},
                "bench": profile.workload,
            },
            "correctness": {
                "mode": "serving-offline",
                "limit": 2,
                "max_tokens": 2,
                "concurrency": 1,
                "force_bench": True,
            },
        }
    )
    bench_force = tmp_path / "bench-force"
    with fake_openai_server(tokens=("A", "B"), token_delay_s=0.0) as server:
        records, _comparisons, rc = run_profile(
            profile_force,
            bench_dir=bench_force,
            base_url=server.base_url,
            llm=FakeLLM(text="ZZ"),
            printer=lambda _msg: None,
        )
    assert rc == 1
    assert records[0].summary.total == 2
    assert records[0].correctness["passed"] is False


def test_runner_correctness_offline_outputs_with_tiny_model(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    from minisgl.llm import LLM
    from minisgl.models import ModelConfig, convert_hf_state_dict, create_model

    from tools.benchkit.profiles import Profile
    from tools.benchkit.runner import run_profile
    from tools.benchkit.store import RunStore

    torch.manual_seed(0)
    config = transformers.Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        tie_word_embeddings=True,
    )
    hf_model = transformers.AutoModelForCausalLM.from_config(
        config, attn_implementation="sdpa"
    ).eval()
    model_config = ModelConfig.from_hf(hf_model.config)
    model = create_model(model_config, architecture="Qwen3ForCausalLM")
    model.load_state_dict(
        convert_hf_state_dict(
            hf_model.state_dict(), tie_word_embeddings=model_config.tie_word_embeddings
        )
    )
    llm = LLM(
        model=model,
        model_config=model_config,
        device="cpu",
        dtype=torch.float32,
        page_size=4,
        max_running_req=8,
        num_pages=512,
        max_seq_len=256,
        max_extend_tokens=64,
        cache_type="radix",
    )

    class DummyTokenizer:
        eos_token_id = None

        def __call__(self, text, add_special_tokens=False):  # type: ignore[no-untyped-def]
            return {"input_ids": [1, 2, 3, 4]}

        def decode(self, ids):  # type: ignore[no-untyped-def]
            return "".join(str(token) for token in ids)

    llm.tokenizer = DummyTokenizer()  # type: ignore[assignment]
    profile = Profile.from_dict(
        {
            "name": "offline-corr",
            "mode": "offline",
            "offline": {"model": "tiny"},
            "bench": {
                "num_requests": 2,
                "input_len": 8,
                "output_len": 2,
                "warmup": 0,
                "seed": 0,
            },
            "correctness": {"mode": "outputs", "limit": 2, "max_tokens": 2},
        }
    )
    bench_dir = tmp_path / "bench"
    records, _comparisons, rc = run_profile(
        profile, bench_dir=bench_dir, llm=llm, printer=lambda _msg: None
    )
    assert rc == 0
    assert len(records) == 1
    correct = records[0].correctness
    assert correct is not None and correct["mode"] == "outputs"
    assert correct["passed"] is True and correct["total"] == 2
    assert len(records[0].correctness_outputs) == 2
    restored = RunStore(bench_dir).get(records[0].meta.run_id)
    assert restored is not None and restored.correctness_outputs[0]["token_ids"]
