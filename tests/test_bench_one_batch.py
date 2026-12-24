"""Gap 4：固定形状单 batch 微基准（prefill/decode 单步）与 profiler trace。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from minisgl.llm import LLM  # noqa: E402
from minisgl.models import ModelConfig, convert_hf_state_dict, create_model  # noqa: E402

from tools.benchkit import compare, one_batch, runner  # noqa: E402
from tools.benchkit.profiles import Profile  # noqa: E402
from tools.benchkit.store import RunStore  # noqa: E402


def _tiny_llm(**overrides) -> LLM:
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
    values = {
        "model": model,
        "model_config": model_config,
        "device": "cpu",
        "dtype": torch.float32,
        "page_size": 4,
        "max_running_req": 8,
        "num_pages": 512,
        "max_seq_len": 256,
        "max_extend_tokens": 64,
        "cache_type": "naive",
    }
    values.update(overrides)
    return LLM(**values)


def _config(**overrides) -> one_batch.OneBatchConfig:
    values = {
        "model": "tiny",
        "device": "cpu",
        "dtype": "float32",
        "page_size": 4,
        "max_running_req": 8,
        "num_pages": 512,
        "max_seq_len": 256,
        "max_extend_tokens": 64,
        "cache_type": "naive",
        "batch_sizes": [1, 2],
        "input_len": 8,
        "output_len": 3,
        "warmup": 1,
        "repeats": 2,
        "seed": 0,
    }
    values.update(overrides)
    return one_batch.OneBatchConfig(**values)


def test_one_batch_config_validation() -> None:
    cfg = _config()
    cfg.validate()
    with pytest.raises(ValueError, match="batch_sizes"):
        _config(batch_sizes=[]).validate()
    with pytest.raises(ValueError, match="input_len"):
        _config(input_len=0).validate()
    with pytest.raises(ValueError, match="warmup"):
        _config(repeats=0).validate()
    with pytest.raises(ValueError, match="max_running_req"):
        _config(batch_sizes=[9]).validate()
    with pytest.raises(ValueError, match="profile_step"):
        _config(profile_step="other").validate()


def test_run_one_batch_metrics_store_and_compare(tmp_path: Path) -> None:
    llm = _tiny_llm()
    cfg = _config()
    cfg.validate()
    records = one_batch.run_one_batch(
        cfg, llm=llm, bench_dir=tmp_path, printer=lambda _msg: None, experiment_id="exp-ob"
    )
    assert len(records) == 2
    assert [record.case_id for record in records] == ["b1-in8-out3", "b2-in8-out3"]
    for record in records:
        assert record.meta.mode == "one_batch"
        assert record.experiment_id == "exp-ob"
        assert record.workload["scenario"] == "one_batch"
        assert record.workload["extra"]["batch_size"] == record.summary.one_batch["batch_size"]
        assert record.repeat_count == 2
        data = record.summary.one_batch
        assert data["verified"] is True
        assert data["input_len"] == 8 and data["output_len"] == 3
        assert data["decode_steps"] == 2
        assert data["prefill_ms"]["median"] > 0
        assert data["prefill_ms"]["p95"] >= data["prefill_ms"]["median"]
        assert data["decode_step_ms"]["median"] > 0
        assert data["decode_step_ms"]["n"] == cfg.repeats * (cfg.output_len - 1)
        assert data["prefill_tokens_per_s"] > 0
        assert data["decode_tokens_per_s"] > 0
        assert (
            data["prefill_tokens"] == cfg.repeats * cfg.batch_sizes[0] * 8
            if record is records[0]
            else data["prefill_tokens"] == cfg.repeats * 2 * 8
        )
    llm.scheduler.check_integrity()

    store = RunStore(tmp_path)
    rows = store.list_runs(mode="one_batch")
    assert len(rows) == 2
    assert all(row["scenario"] == "one_batch" for row in rows)
    assert all(row["one_batch_prefill_ms"] > 0 for row in rows)
    assert all(row["one_batch_decode_step_ms"] > 0 for row in rows)
    assert all(row["one_batch_decode_tokens_per_s"] > 0 for row in rows)

    base = store.get(records[0].meta.run_id)
    cand = store.get(records[1].meta.run_id)
    assert base is not None and cand is not None
    result = compare.compare_runs(base, cand)
    names = {metric.name for metric in result.metrics}
    assert {
        "one_batch_prefill_ms",
        "one_batch_prefill_tokens_per_s",
        "one_batch_decode_step_ms",
        "one_batch_decode_tokens_per_s",
    } <= names


def test_one_batch_profile_trace(tmp_path: Path) -> None:
    llm = _tiny_llm()
    traces = tmp_path / "profiles"
    cfg = _config(
        batch_sizes=[1],
        input_len=4,
        output_len=2,
        warmup=0,
        repeats=1,
        profile_trace_dir=str(traces),
        profile_step="prefill",
    )
    records = one_batch.run_one_batch(cfg, llm=llm, bench_dir=tmp_path, printer=lambda _msg: None)
    trace = records[0].config["profile_trace"]
    assert trace is not None
    path = Path(trace)
    assert path.exists() and path.parent == traces
    data = json.loads(path.read_text(encoding="utf-8"))
    assert "traceEvents" in data
    assert records[0].summary.one_batch["profile_trace"] == trace


def test_runner_one_batch_profile(tmp_path: Path) -> None:
    llm = _tiny_llm()
    profile = Profile.from_dict(
        {
            "name": "one-batch-test",
            "mode": "one_batch",
            "engine": {
                "model": "tiny",
                "device": "cpu",
                "dtype": "float32",
                "page_size": 4,
                "max_running_req": 8,
                "num_pages": 512,
                "max_seq_len": 256,
                "max_extend_tokens": 64,
                "cache_type": "naive",
            },
            "workload": {
                "batch_sizes": [1, 2],
                "input_len": 8,
                "output_len": 2,
                "warmup": 0,
            },
            "repeats": 1,
        }
    )
    records, comparisons, rc = runner.run_profile(
        profile,
        bench_dir=tmp_path / "bench",
        llm=llm,
        printer=lambda _msg: None,
        append_log=False,
        log_path=tmp_path / "log.md",
        experiment_id="exp-runner-ob",
    )
    assert rc == 0
    assert len(records) == 2 and comparisons == []
    assert {record.experiment_id for record in records} == {"exp-runner-ob"}
    assert all(record.meta.mode == "one_batch" for record in records)

    # CLI 参数解析
    args = one_batch.parse_args(
        ["--batch-sizes", "1,2", "--input-len", "16", "--output-len", "4", "--repeat", "3"]
    )
    assert one_batch._parse_batch_sizes(args.batch_sizes) == [1, 2]
    assert args.repeats == 3
