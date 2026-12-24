"""Schema v2 spec：工作负载 / 引擎组件校验与默认值（CPU）。"""

from __future__ import annotations

import pytest

from tools.benchkit.spec import (
    EngineSpec,
    WorkloadSpec,
    build_engine_spec_dict,
    build_environment_spec,
    build_workload_spec_dict,
    ensure_supported_engine_features,
    validate_specs,
)


def test_workload_spec_validation_and_aliases() -> None:
    spec = WorkloadSpec(
        scenario="prefix_cache",
        num_requests=4,
        concurrency=1,
        input_len=128,
        output_len=16,
        shared_prefix_len=64,
        cache_state="mixed",
    )
    spec.validate()
    assert WorkloadSpec.from_dict(spec.to_dict()) == spec

    built = build_workload_spec_dict(
        {
            "scenario": "concurrency_sweep",
            "num_requests": 8,
            "concurrency": 4,
            "input_len": 64,
            "output_len": 8,
            "shared_prefix": 16,
            "warmup": 1,
        },
        sweep_axis={"name": "concurrency", "value": 4},
    )
    assert built["shared_prefix_len"] == 16
    assert built["sweep_axis"] == {"name": "concurrency", "value": 4}

    for bad in (
        {"scenario": "bad"},
        {"cache_state": "bad"},
        {"arrival_pattern": "bad"},
        {"num_requests": 0},
        {"concurrency": 0},
        {"shared_prefix_len": 10, "input_len": 5},
    ):
        data = WorkloadSpec().to_dict()
        data.update(bad)
        with pytest.raises(ValueError):
            WorkloadSpec.from_dict(data).validate()


def test_engine_spec_defaults_and_validation() -> None:
    default = EngineSpec.from_dict({})
    default.validate()
    assert default.model.id == "unknown"
    assert default.attention.backend == "unknown"
    assert default.kv_cache.management == "unknown"
    assert default.scheduler.mode == "continuous_batching"
    assert default.parallelism.type == "single"
    assert default.cuda_graph.enabled is False

    payload = {
        "model": {
            "id": "Qwen/Qwen3-0.6B",
            "dtype": "bfloat16",
            "quantization": {"method": "none"},
        },
        "attention": {
            "backend": "hybrid",
            "prefill_backend": "fi",
            "decode_backend": "fa",
            "page_size": 16,
        },
        "kv_cache": {
            "management": "radix",
            "prefix_cache_type": "radix",
            "page_size": 16,
            "num_pages": 100,
            "token_capacity": 1600,
            "memory_ratio": 0.9,
            "quantization": {"method": "none"},
        },
        "scheduler": {
            "mode": "continuous_batching",
            "policy": "interleave",
            "chunked_prefill": True,
            "max_extend_tokens": 2048,
            "max_running_req": 32,
            "pd_separation": {"enabled": False},
        },
        "parallelism": {"type": "single", "tp_size": 1, "dp_size": 1, "pp_size": 1},
        "cuda_graph": {"enabled": False, "captured_batch_sizes": []},
    }
    spec = EngineSpec.from_dict(payload)
    spec.validate()
    assert spec.attention.backend == "hybrid"
    assert spec.kv_cache.token_capacity == 1600
    assert spec.scheduler.policy == "interleave"

    for bad in (
        {"attention": {"backend": "bad"}},
        {"kv_cache": {"management": "bad"}},
        {"scheduler": {"policy": "bad"}},
        {"parallelism": {"type": "bad"}},
        {"model": {"quantization": {"method": "bad"}}},
        {"kv_cache": {"quantization": {"method": "bad"}}},
        {"cuda_graph": {"enabled": False, "max_capture_batch_size": 0}},
    ):
        merged = EngineSpec.from_dict(payload).to_dict()
        for key, value in bad.items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key].update(value)
            else:
                merged[key] = value
        with pytest.raises(ValueError):
            EngineSpec.from_dict(merged).validate()


def test_build_engine_spec_from_config_and_runtime() -> None:
    cfg = {
        "model": "Qwen/Qwen3-0.6B",
        "dtype": "bfloat16",
        "attention_backend": "fi,fa",
        "page_size": 16,
        "cache_type": "radix",
        "num_pages": 100,
        "max_running_requests": 32,
        "max_extend_tokens": 2048,
        "sched_policy": "decode_first",
        "memory_ratio": 0.8,
    }
    fallback = build_engine_spec_dict(cfg)
    assert fallback["model"]["id"] == "Qwen/Qwen3-0.6B"
    assert fallback["attention"]["backend"] == "hybrid"
    assert fallback["attention"]["prefill_backend"] == "fi"
    assert fallback["attention"]["decode_backend"] == "fa"
    assert fallback["attention"]["page_size"] == 16
    assert fallback["kv_cache"]["management"] == "radix"
    assert fallback["kv_cache"]["prefix_cache_type"] == "radix"
    assert fallback["kv_cache"]["num_pages"] == 100
    assert fallback["kv_cache"]["token_capacity"] == 1600
    assert fallback["kv_cache"]["memory_ratio"] == 0.8
    assert fallback["kv_cache"]["gpu_memory_utilization"] == 0.8
    assert fallback["scheduler"]["policy"] == "decode_first"
    assert fallback["scheduler"]["max_running_req"] == 32
    assert fallback["scheduler"]["chunked_prefill"] is True
    assert fallback["parallelism"]["type"] == "single"

    runtime = {
        "engine": {
            "model": {
                "id": "Qwen/Qwen3-0.6B",
                "dtype": "bfloat16",
                "quantization": {"method": "none"},
            },
            "attention": {
                "backend": "fa",
                "prefill_backend": "fa",
                "decode_backend": "fa",
                "page_size": 16,
            },
            "kv_cache": {
                "management": "radix",
                "prefix_cache_type": "radix",
                "page_size": 16,
                "num_pages": 1450,
                "token_capacity": 23200,
                "memory_ratio": 0.9,
                "gpu_memory_utilization": 0.9,
                "quantization": {"method": "none"},
            },
            "scheduler": {
                "mode": "continuous_batching",
                "policy": "decode_first",
                "chunked_prefill": True,
                "max_extend_tokens": 2048,
                "max_running_req": 32,
            },
            "parallelism": {"type": "single"},
            "cuda_graph": {"enabled": False},
        }
    }
    merged = build_engine_spec_dict(cfg, runtime=runtime)
    assert merged["attention"]["backend"] == "fa"
    assert merged["kv_cache"]["num_pages"] == 1450
    assert merged["kv_cache"]["token_capacity"] == 23200
    assert merged["kv_cache"]["memory_ratio"] == 0.9

    # 阶段 8：平铺 CLI 字段 / 嵌套 spec 都能写入 engine.cuda_graph
    by_max = build_engine_spec_dict({"model": "m", "cuda_graph_max_bs": 16})
    assert by_max["cuda_graph"] == {
        "enabled": True,
        "captured_batch_sizes": [],
        "max_capture_batch_size": 16,
    }
    by_list = build_engine_spec_dict({"model": "m", "cuda_graph_bs": [4, 1, 2, 2]})
    assert by_list["cuda_graph"] == {
        "enabled": True,
        "captured_batch_sizes": [1, 2, 4],
        "max_capture_batch_size": 4,
    }
    disabled = build_engine_spec_dict({"model": "m", "cuda_graph_max_bs": 0})
    assert disabled["cuda_graph"]["enabled"] is False


def test_ensure_supported_engine_features() -> None:
    base = build_engine_spec_dict({"model": "m"})
    ensure_supported_engine_features(base)
    # 阶段 8：CUDA Graph 已支持（显式开启）
    ensure_supported_engine_features(
        {
            **base,
            "cuda_graph": {
                "enabled": True,
                "captured_batch_sizes": [1, 2, 4],
                "max_capture_batch_size": 4,
            },
        }
    )
    for override in (
        {"model": {"quantization": {"method": "gptq"}}},
        {"kv_cache": {"quantization": {"method": "turboquant"}}},
        {"parallelism": {"type": "tp", "tp_size": 2}},
        {
            "scheduler": {
                "mode": "pd_disaggregated",
                "pd_separation": {"enabled": True},
            }
        },
    ):
        bad = dict(base)
        for key, value in override.items():
            bad[key] = value
        with pytest.raises(ValueError):
            ensure_supported_engine_features(bad)


def test_validate_specs_and_environment() -> None:
    workload, engine = validate_specs(
        build_workload_spec_dict(
            {"num_requests": 2, "concurrency": 1, "input_len": 8, "output_len": 4}
        ),
        build_engine_spec_dict({"model": "m"}),
    )
    assert workload["num_requests"] == 2
    assert engine["model"]["id"] == "m"

    env = build_environment_spec(
        runtime={
            "environment": {
                "gpu_model": "RTX 3090",
                "gpu_count": 1,
                "gpu_total_memory_bytes": 24 * 1024**3,
                "torch_version": "2.11",
            }
        },
        samples=[{"gpu_util_percent": 90}],
        device="cuda:0",
    )
    assert env["gpu_model"] == "RTX 3090"
    assert env["gpu_count"] == 1
    assert env["gpu_total_memory_gb"] == pytest.approx(24.0)
    assert env["torch_version"] == "2.11"
    assert env["transformers_version"]
