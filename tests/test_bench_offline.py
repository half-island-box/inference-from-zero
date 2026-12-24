"""P3：离线引擎基准适配（CPU 小模型）。"""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from minisgl.llm import LLM  # noqa: E402
from minisgl.models import ModelConfig, convert_hf_state_dict, create_model  # noqa: E402

from tools.benchkit import aggregate, offline  # noqa: E402
from tools.benchkit.profiles import Profile  # noqa: E402
from tools.benchkit.runner import execute_offline_run, run_profile  # noqa: E402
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
        "cache_type": "radix",
    }
    values.update(overrides)
    return LLM(**values)


def _offline_cfg(**overrides) -> offline.OfflineConfig:
    values = {
        "model": "tiny",
        "num_requests": 3,
        "input_len": 8,
        "output_len": 4,
        "warmup": 1,
        "shared_prefix": 0,
        "seed": 0,
    }
    values.update(overrides)
    return offline.OfflineConfig(**values)


def test_run_offline_requests_records() -> None:
    llm = _tiny_llm()
    cfg = _offline_cfg()
    output = offline.run_offline_requests(llm, cfg)

    assert len(output.requests) == 3
    assert output.wall_time_s > 0
    for index, record in enumerate(output.requests):
        assert record.index == index
        assert record.ok is True
        assert record.input_tokens == cfg.input_len
        assert record.output_tokens == cfg.output_len
        assert record.finish_reason == "length"
        assert record.ttft_ms is not None and record.ttft_ms > 0
        assert len(record.itl_ms) == cfg.output_len - 1
        assert record.start_s >= 0
        assert record.end_s >= record.start_s
        assert record.latency_ms > 0

    summary = aggregate.summarize(output.requests, output.wall_time_s)
    assert summary.ok == 3
    assert summary.input_tokens == 3 * cfg.input_len
    assert summary.output_tokens == 3 * cfg.output_len
    assert summary.steady_state_output_throughput_tok_s is not None
    assert summary.steady_state_output_throughput_tok_s > 0
    llm.scheduler.check_integrity()


def test_run_offline_requests_injected_prompts_and_validation() -> None:
    llm = _tiny_llm()
    cfg = _offline_cfg(num_requests=2, warmup=0)
    prompts = [[1, 2, 3, 4], [5, 6, 7, 8]]
    output = offline.run_offline_requests(llm, cfg, prompts=prompts)
    assert len(output.requests) == 2
    assert all(record.input_tokens == 4 for record in output.requests)

    with pytest.raises(ValueError, match="not enough prompts"):
        offline.run_offline_requests(llm, cfg, prompts=[[1, 2]])
    with pytest.raises(ValueError, match="num_requests"):
        offline.run_offline_requests(llm, _offline_cfg(num_requests=0))
    with pytest.raises(ValueError, match="max_seq_len"):
        offline.run_offline_requests(llm, _offline_cfg(input_len=250, output_len=10))


def test_execute_offline_run_and_run_profile(tmp_path: Path) -> None:
    llm = _tiny_llm()
    profile = Profile.from_dict(
        {
            "name": "offline-test",
            "mode": "offline",
            "offline": {"model": "tiny"},
            "bench": {
                "num_requests": 2,
                "input_len": 8,
                "output_len": 3,
                "warmup": 0,
                "seed": 2,
            },
            "tags": ["unit"],
        }
    )
    params = profile.cases()[0]
    store = RunStore(tmp_path)
    record = execute_offline_run(
        profile=profile,
        params=params,
        engine_config={"model": "tiny"},
        bench_dir=tmp_path,
        run_label="offline-test",
        tags=["unit"],
        llm=llm,
        store=store,
    )
    assert record.meta.mode == "offline"
    assert record.meta.model == "tiny"
    assert record.config["mode"] == "offline"
    assert record.schema_version == 2
    assert record.experiment_id is None
    assert record.case_id
    assert record.workload["scenario"] == "custom"
    assert record.workload["num_requests"] == 2
    assert record.engine["model"]["id"] == "tiny"
    assert record.engine["attention"]["backend"] == "torch"
    assert record.engine["kv_cache"]["management"] == "radix"
    assert record.engine["kv_cache"]["page_size"] == 4
    assert record.engine["kv_cache"]["token_capacity"] == 512 * 4
    assert record.engine["scheduler"]["policy"] == "prefill_first"
    assert record.engine["parallelism"]["type"] == "single"
    assert record.engine["cuda_graph"]["enabled"] is False
    assert record.environment["torch_version"]
    assert record.summary.ok == 2
    assert record.summary.steady_state_output_throughput_tok_s is not None
    assert record.summary.prompt_throughput_tok_s > 0
    saved = store.get(record.meta.run_id)
    assert saved is not None
    assert saved.meta.run_id == record.meta.run_id

    records, comparisons, exit_code = run_profile(
        profile,
        bench_dir=tmp_path / "profile_run",
        llm=llm,
        printer=lambda _msg: None,
    )
    assert exit_code == 0
    assert len(records) == 1
    assert comparisons == []
    assert records[0].meta.mode == "offline"
    assert RunStore(tmp_path / "profile_run").get(records[0].meta.run_id) is not None
