"""Bench profile 配置与负载矩阵展开（P3）。"""

from __future__ import annotations

import copy
import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

BENCH_DEFAULTS: dict[str, Any] = {
    "num_requests": 4,
    "concurrency": 1,
    "input_len": 64,
    "output_len": 8,
    "warmup": 0,
    "stream": True,
    "seed": 0,
    "shared_prefix": 0,
    "sample_interval": 0.2,
    "slo": None,
    "exact_input": False,
    "temperature": 0.0,
    "timeout_s": 600.0,
}

BUILTIN_PROFILES: dict[str, dict[str, Any]] = {
    "smoke": {
        "description": "最小服务化压测：少量请求，验证 runner 闭环",
        "mode": "serving",
        "server": {
            "model": "Qwen/Qwen3-0.6B",
            "model_source": "modelscope",
            "device": "cuda",
            "dtype": "bfloat16",
            "page_size": 16,
            "cache_type": "radix",
            "max_running_requests": 32,
            "port": 1919,
            "stats_interval": 0.2,
        },
        "bench": {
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
        "server": {
            "model": "Qwen/Qwen3-0.6B",
            "model_source": "modelscope",
            "device": "cuda",
            "dtype": "bfloat16",
            "page_size": 16,
            "cache_type": "radix",
            "max_running_requests": 50,
            "port": 1919,
            "stats_interval": 0.2,
        },
        "bench": {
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
    "offline": {
        "description": "离线引擎基准（同一 RunRecord schema）",
        "mode": "offline",
        "offline": {
            "model": "Qwen/Qwen3-0.6B",
            "model_source": "modelscope",
            "device": "cuda",
            "dtype": "bfloat16",
            "page_size": 16,
            "cache_type": "radix",
            "max_running_req": 16,
            "max_extend_tokens": 2048,
        },
        "bench": {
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
    server: dict[str, Any] = field(default_factory=dict)
    offline: dict[str, Any] = field(default_factory=dict)
    bench: dict[str, Any] = field(default_factory=dict)
    repeats: int = 1
    tags: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, name: str | None = None) -> Profile:
        profile = cls(
            name=str(name or data.get("name") or "profile"),
            description=str(data.get("description", "")),
            mode=str(data.get("mode", "serving")),
            server=dict(data.get("server") or {}),
            offline=dict(data.get("offline") or {}),
            bench=dict(data.get("bench") or {}),
            repeats=int(data.get("repeats", 1)),
            tags=[str(tag) for tag in data.get("tags") or []],
        )
        profile.validate()
        return profile

    def validate(self) -> None:
        if self.mode not in ("serving", "offline"):
            raise ValueError(f"unknown profile mode: {self.mode!r}")
        if self.repeats < 1:
            raise ValueError("repeats must be >= 1")
        if not self.bench:
            raise ValueError(f"profile {self.name!r} has empty bench config")
        if self.mode == "serving" and not self.server.get("model"):
            raise ValueError(f"profile {self.name!r} is missing server.model")
        if self.mode == "offline" and not self.offline.get("model"):
            raise ValueError(f"profile {self.name!r} is missing offline.model")

    def cases(self) -> list[dict[str, Any]]:
        """展开 bench 中的 list 字段为笛卡尔积负载矩阵。"""
        sweep_keys = [key for key, value in self.bench.items() if isinstance(value, list)]
        for key in sweep_keys:
            if not self.bench[key]:
                raise ValueError(f"bench sweep {key!r} must not be empty")
        base = dict(BENCH_DEFAULTS)
        base.update(self.bench)
        if not sweep_keys:
            return [dict(base)]
        cases: list[dict[str, Any]] = []
        values = [self.bench[key] for key in sweep_keys]
        for combo in itertools.product(*values):
            params = dict(base)
            for key, value in zip(sweep_keys, combo, strict=True):
                params[key] = value
            cases.append(params)
        return cases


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
