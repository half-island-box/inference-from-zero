"""P2：Scheduler 统计埋点、前缀命中、usage 回调与快照（CPU）。"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from minisgl.core import SamplingParams  # noqa: E402
from minisgl.llm import LLM  # noqa: E402
from minisgl.models import ModelConfig, convert_hf_state_dict, create_model  # noqa: E402


def _tiny_model():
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
    return model, model_config


def _make_llm(model, config, **overrides) -> LLM:
    values = {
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
    return LLM(model=model, model_config=config, **values)


def test_lifecycle_stats_usage_and_snapshot() -> None:
    model, config = _tiny_model()
    llm = _make_llm(model, config)
    scheduler = llm.scheduler
    usages: list[tuple[int, int, int, int]] = []
    scheduler.usage_sink = lambda uid, prompt, completion, cached: usages.append(
        (uid, prompt, completion, cached)
    )

    initial = scheduler.stats_snapshot()
    assert initial["available"] is True
    assert initial["num_running_reqs"] == 0
    assert initial["num_waiting_reqs"] == 0
    assert initial["steps_total"] == 0
    assert initial["kv_total_pages"] == 512
    assert initial["kv_free_pages"] == 512
    assert initial["kv_used_pages"] == 0
    assert initial["kv_cache_pages"] == 0
    assert initial["page_size"] == 4
    assert initial["cache_type"] == "radix"
    assert initial["sched_policy"] == "prefill_first"
    assert initial["max_running_req"] == 8
    assert initial["max_seq_len"] == 256
    assert initial["gpu_memory_allocated_bytes"] is None
    assert initial["gpu_memory_reserved_bytes"] is None
    assert initial["prefill_time_ms_total"] == 0.0
    assert initial["token_capacity"] == 512 * 4
    assert initial["attention_backend"] == "torch"
    assert initial["engine"]["model"]["quantization"]["method"] == "none"
    assert initial["engine"]["attention"]["backend"] == "torch"
    assert initial["engine"]["kv_cache"]["management"] == "radix"
    assert initial["engine"]["kv_cache"]["prefix_cache_type"] == "radix"
    assert initial["engine"]["kv_cache"]["token_capacity"] == 2048
    assert initial["engine"]["kv_cache"]["memory_ratio"] == 0.9
    assert initial["engine"]["scheduler"]["policy"] == "prefill_first"
    assert initial["engine"]["scheduler"]["mode"] == "continuous_batching"
    assert initial["engine"]["parallelism"]["type"] == "single"
    assert initial["engine"]["cuda_graph"]["enabled"] is False
    assert initial["environment"]["gpu_count"] == 0
    assert initial["environment"]["torch_version"]

    prompt = [1, 2, 3, 4, 5]
    uid = scheduler.add_request(prompt, SamplingParams(max_tokens=3))
    queued = scheduler.stats_snapshot()
    assert queued["requests_added_total"] == 1
    assert queued["num_waiting_reqs"] == 1
    assert queued["num_running_reqs"] == 0

    assert scheduler.step() is True
    mid = scheduler.stats_snapshot()
    assert mid["num_waiting_reqs"] == 0
    assert mid["num_running_reqs"] == 1
    assert mid["prefill_steps_total"] == 1
    assert mid["decode_steps_total"] == 0
    assert mid["prefill_tokens_total"] == len(prompt)
    assert mid["last_phase"] == "prefill"
    assert mid["last_prefill_tokens"] == len(prompt)
    assert mid["last_decode_tokens"] == 0
    assert mid["last_batch_size"] == 1
    assert mid["last_step_ms"] > 0
    assert mid["prefill_time_ms_total"] > 0
    assert mid["kv_used_pages"] > 0
    assert mid["prompt_tokens_total"] == len(prompt)
    assert mid["cache_hit_tokens_total"] == 0
    assert usages == []

    scheduler.run_until_complete()
    final = scheduler.stats_snapshot()
    assert final["num_running_reqs"] == 0
    assert final["num_waiting_reqs"] == 0
    assert final["requests_finished_total"] == 1
    assert final["steps_total"] == 3
    assert final["prefill_steps_total"] == 1
    assert final["decode_steps_total"] == 2
    assert final["decode_tokens_total"] == 2
    assert final["avg_step_ms"] > 0
    assert final["avg_step_ms"] <= final["max_step_ms"]
    assert final["kv_free_pages"] + final["kv_cache_pages"] == final["kv_total_pages"]
    assert final["kv_used_pages"] == final["kv_cache_pages"]
    assert usages == [(uid, len(prompt), 3, 0)]
    scheduler.check_integrity()


def test_abort_counter_and_no_usage_for_aborted() -> None:
    model, config = _tiny_model()
    llm = _make_llm(model, config)
    scheduler = llm.scheduler
    usages: list[tuple[int, int, int, int]] = []
    scheduler.usage_sink = lambda uid, prompt, completion, cached: usages.append(
        (uid, prompt, completion, cached)
    )

    uid = scheduler.add_request([1, 2, 3, 4], SamplingParams(max_tokens=20))
    scheduler.step()
    assert scheduler.abort_request(uid) is True
    assert scheduler.abort_request(uid) is False
    snapshot = scheduler.stats_snapshot()
    assert snapshot["requests_added_total"] == 1
    assert snapshot["requests_aborted_total"] == 1
    assert snapshot["requests_finished_total"] == 0
    assert snapshot["num_running_reqs"] == 0
    assert usages == []
    scheduler.check_integrity()


def test_prefix_cache_hit_rate_with_radix() -> None:
    model, config = _tiny_model()
    llm = _make_llm(model, config, page_size=4, cache_type="radix")
    scheduler = llm.scheduler
    prompt = list(range(8, 24))

    first = llm.generate([prompt], [SamplingParams(max_tokens=1)])[0]
    after_first = scheduler.stats_snapshot()
    assert len(first["token_ids"]) == 1
    assert after_first["prompt_tokens_total"] == len(prompt)
    assert after_first["cache_hit_tokens_total"] == 0
    assert after_first["prefix_cache_hit_rate"] == 0.0
    assert after_first["kv_cache_pages"] > 0

    usages: list[tuple[int, int, int, int]] = []
    scheduler.usage_sink = lambda uid, prompt, completion, cached: usages.append(
        (uid, prompt, completion, cached)
    )
    llm.generate([prompt], [SamplingParams(max_tokens=1)])
    after_second = scheduler.stats_snapshot()
    assert usages and usages[-1][3] > 0
    assert scheduler.states[usages[-1][0]].cached_tokens == usages[-1][3]
    assert after_second["prompt_tokens_total"] == 2 * len(prompt)
    assert after_second["cache_hit_tokens_total"] > 0
    assert after_second["prefix_cache_hit_rate"] == pytest.approx(
        after_second["cache_hit_tokens_total"] / after_second["prompt_tokens_total"]
    )
    assert after_second["kv_free_pages"] + after_second["kv_cache_pages"] == 512
    scheduler.check_integrity()
