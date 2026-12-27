"""Bench profile 配置与负载矩阵展开（schema v2：workload / engine 分离）。"""

from __future__ import annotations

import copy
import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

WORKLOAD_DEFAULTS: dict[str, Any] = {
    "scenario": "custom",
    "num_requests": 4,
    "concurrency": 1,
    "input_len": 64,
    "output_len": 8,
    "shared_prefix": 0,
    "cache_state": "none",
    "arrival_pattern": "closed_loop",
    "warmup": 0,
    "stream": True,
    "seed": 0,
    "sample_interval": 0.2,
    "slo": None,
    "exact_input": False,
    "temperature": 0.0,
    "timeout_s": 600.0,
}
BENCH_DEFAULTS = WORKLOAD_DEFAULTS

_DEFAULT_ENGINE: dict[str, Any] = {
    "model": "Qwen/Qwen3-0.6B",
    "model_source": "modelscope",
    "device": "cuda",
    "dtype": "bfloat16",
    "page_size": 16,
    "cache_type": "radix",
    "max_running_requests": 50,
    "port": 1919,
    "stats_interval": 0.2,
}

BUILTIN_PROFILES: dict[str, dict[str, Any]] = {
    "smoke": {
        "description": "最小服务化压测：少量请求，验证 runner 闭环",
        "mode": "serving",
        "engine": {
            **_DEFAULT_ENGINE,
            "max_running_requests": 32,
        },
        "workload": {
            "scenario": "custom",
            "num_requests": 4,
            "concurrency": 2,
            "input_len": 64,
            "output_len": 8,
            "warmup": 1,
            "stream": True,
            "slo": {"ttft": 500.0, "tpot": 50.0, "e2el": 2000.0},
            "sample_interval": 0.2,
        },
        "repeats": 1,
        "tags": ["smoke"],
    },
    "matrix": {
        "description": "服务化负载矩阵：并发 × 输入长度",
        "mode": "serving",
        "engine": dict(_DEFAULT_ENGINE),
        "workload": {
            "scenario": "concurrency_sweep",
            "num_requests": 16,
            "concurrency": [1, 4, 16],
            "input_len": [128, 512],
            "output_len": 32,
            "warmup": 1,
            "stream": True,
            "slo": {"ttft": 1000.0, "tpot": 50.0, "e2el": 5000.0},
            "sample_interval": 0.2,
        },
        "repeats": 1,
        "tags": ["matrix"],
    },
    "interactive": {
        "description": "交互式场景：并发 1，prompt≈1K，output=256",
        "mode": "serving",
        "engine": dict(_DEFAULT_ENGINE),
        "workload": {
            "scenario": "interactive",
            "num_requests": 20,
            "concurrency": 1,
            "input_len": 1024,
            "output_len": 256,
            "warmup": 1,
            "exact_input": True,
            "slo": {"ttft": 1000.0, "tpot": 50.0, "e2el": 20000.0},
            "sample_interval": 0.2,
        },
        "repeats": 1,
        "tags": ["interactive"],
    },
    "long_context": {
        "description": "长上下文：prompt 8K/16K/32K/64K 扫描",
        "mode": "serving",
        "engine": {
            **_DEFAULT_ENGINE,
            "max_running_requests": 8,
            "max_extend_tokens": 2048,
            "max_seq_len": 65536,
        },
        "workload": {
            "scenario": "long_context",
            "num_requests": 2,
            "concurrency": 1,
            "input_len": [8192, 16384, 32768, 65536],
            "output_len": 16,
            "warmup": 0,
            "exact_input": True,
            "sample_interval": 0.2,
        },
        "repeats": 1,
        "tags": ["long_context"],
    },
    "concurrency_sweep": {
        "description": "并发扫描：1 → 128，观察吞吐与延迟退化",
        "mode": "serving",
        "engine": {
            **_DEFAULT_ENGINE,
            "max_running_requests": 128,
        },
        "workload": {
            "scenario": "concurrency_sweep",
            "num_requests": "auto",
            "requests_per_concurrency": 2,
            "concurrency": [1, 2, 4, 8, 16, 32, 64, 128],
            "input_len": 1024,
            "output_len": 64,
            "warmup": 1,
            "exact_input": True,
            "slo": {"ttft": 2000.0, "tpot": 100.0, "e2el": 30000.0},
            "sample_interval": 0.2,
        },
        "repeats": 1,
        "tags": ["concurrency_sweep"],
    },
    "prefix_cache": {
        "description": "前缀缓存场景：共享长前缀，对比冷/热 TTFT",
        "mode": "serving",
        "engine": dict(_DEFAULT_ENGINE),
        "workload": {
            "scenario": "prefix_cache",
            "num_requests": 8,
            "concurrency": 1,
            "input_len": 4160,
            "shared_prefix_len": 4096,
            "output_len": 16,
            "cache_state": "mixed",
            "warmup": 0,
            "exact_input": False,
            "sample_interval": 0.2,
        },
        "repeats": 1,
        "tags": ["prefix_cache"],
    },
    "one_batch": {
        "description": "固定形状单 batch 微基准：prefill/decode 单步延迟",
        "mode": "one_batch",
        "engine": {
            "model": "Qwen/Qwen3-0.6B",
            "model_source": "modelscope",
            "device": "cuda",
            "dtype": "bfloat16",
            "page_size": 16,
            "cache_type": "naive",
            "max_running_req": 64,
            "attention_backend": "torch",
            "max_extend_tokens": 8192,
            "memory_ratio": 0.9,
            "sched_policy": "prefill_first",
        },
        "workload": {
            "batch_sizes": [1, 4, 16, 32],
            "input_len": 1024,
            "output_len": 32,
            "warmup": 1,
            "seed": 0,
        },
        "repeats": 1,
        "tags": ["one_batch"],
    },
    "offline": {
        "description": "离线引擎基准（同一 RunRecord schema）",
        "mode": "offline",
        "engine": {
            "model": "Qwen/Qwen3-0.6B",
            "model_source": "modelscope",
            "device": "cuda",
            "dtype": "bfloat16",
            "page_size": 16,
            "cache_type": "radix",
            "max_running_req": 16,
            "max_extend_tokens": 2048,
        },
        "workload": {
            "scenario": "custom",
            "num_requests": 8,
            "input_len": 128,
            "output_len": 32,
            "warmup": 1,
            "shared_prefix": 0,
            "seed": 0,
        },
        "repeats": 1,
        "tags": ["offline"],
    },
}


@dataclass
class Profile:
    name: str
    description: str = ""
    mode: str = "serving"
    workload: dict[str, Any] = field(default_factory=dict)
    engine: dict[str, Any] = field(default_factory=dict)
    repeats: int = 1
    tags: list[str] = field(default_factory=list)
    correctness: dict[str, Any] = field(default_factory=dict)
    optimization: dict[str, Any] = field(default_factory=dict)

    @property
    def server(self) -> dict[str, Any]:
        return self.engine if self.mode == "serving" else {}

    @property
    def offline(self) -> dict[str, Any]:
        return self.engine if self.mode == "offline" else {}

    @property
    def bench(self) -> dict[str, Any]:
        return self.workload

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, name: str | None = None) -> Profile:
        mode = str(data.get("mode", "serving"))
        if "workload" in data or "engine" in data:
            workload = dict(data.get("workload") or {})
            engine = dict(data.get("engine") or {})
        else:
            workload = dict(data.get("bench") or {})
            if mode == "offline":
                engine = dict(data.get("offline") or {})
            else:
                engine = dict(data.get("server") or {})
        profile = cls(
            name=str(name or data.get("name") or "profile"),
            description=str(data.get("description", "")),
            mode=mode,
            workload=workload,
            engine=engine,
            repeats=int(data.get("repeats", 1)),
            tags=[str(tag) for tag in data.get("tags") or []],
            correctness=dict(data.get("correctness") or {}),
            optimization=dict(data.get("optimization") or {}),
        )
        profile.validate()
        return profile

    def validate(self) -> None:
        if self.mode not in ("serving", "offline", "one_batch"):
            raise ValueError(f"unknown profile mode: {self.mode!r}")
        if self.repeats < 1:
            raise ValueError("repeats must be >= 1")
        if not self.workload:
            raise ValueError(f"profile {self.name!r} has empty bench/workload config")
        if self.mode == "serving" and not self.engine.get("model"):
            raise ValueError(f"profile {self.name!r} is missing server.model / engine.model")
        if self.mode == "offline" and not self.engine.get("model"):
            raise ValueError(f"profile {self.name!r} is missing offline.model / engine.model")
        if self.optimization:
            from tools.benchkit.spec import normalize_optimization

            normalize_optimization(self.optimization)

    def cases(self) -> list[dict[str, Any]]:
        """展开 workload 中的 list 字段为笛卡尔积负载矩阵。"""
        sweep_keys = [key for key, value in self.workload.items() if isinstance(value, list)]
        for key in sweep_keys:
            if not self.workload[key]:
                raise ValueError(f"bench sweep {key!r} must not be empty")
        base = dict(WORKLOAD_DEFAULTS)
        base.update(self.workload)
        if not sweep_keys:
            return [self._finalize_case(base)]
        cases: list[dict[str, Any]] = []
        values = [self.workload[key] for key in sweep_keys]
        for combo in itertools.product(*values):
            params = dict(base)
            for key, value in zip(sweep_keys, combo, strict=True):
                params[key] = value
            cases.append(self._finalize_case(params))
        return cases

    @staticmethod
    def _finalize_case(params: dict[str, Any]) -> dict[str, Any]:
        if params.get("scenario") == "concurrency_sweep" and params.get("num_requests") in (
            None,
            "auto",
            0,
        ):
            concurrency = int(params.get("concurrency") or 1)
            ratio = int(params.get("requests_per_concurrency") or 2)
            params["num_requests"] = max(4, concurrency * ratio)
        return params


def load_profile(spec: str) -> Profile:
    path = Path(spec)
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"profile file must contain a JSON object: {path}")
        return Profile.from_dict(data, name=data.get("name") or path.stem)
    if spec in BUILTIN_PROFILES:
        data = copy.deepcopy(BUILTIN_PROFILES[spec])
        return Profile.from_dict(data, name=spec)
    builtin = ", ".join(sorted(BUILTIN_PROFILES))
    raise ValueError(f"unknown profile {spec!r}; builtin profiles: {builtin}; or pass a .json path")


def available_profiles() -> list[str]:
    return sorted(BUILTIN_PROFILES)
