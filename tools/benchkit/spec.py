"""Bench schema v2：工作负载与推理引擎组件的强类型 spec。"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Mapping, Sequence

WORKLOAD_SCENARIOS = (
    "interactive",
    "long_context",
    "concurrency_sweep",
    "prefix_cache",
    "one_batch",
    "custom",
)
CACHE_STATES = ("cold", "warm", "mixed", "none")
ARRIVAL_PATTERNS = ("closed_loop", "poisson")
ATTENTION_BACKENDS = ("torch", "fi", "fa", "hybrid", "unknown")
SINGLE_ATTENTION_BACKENDS = ("torch", "fi", "fa", "unknown")
KV_MANAGEMENTS = ("paged", "radix", "unknown")
PREFIX_CACHE_TYPES = ("naive", "radix", "none", "unknown")
SCHEDULER_MODES = ("continuous_batching", "pd_disaggregated", "unknown")
SCHEDULER_POLICIES = ("prefill_first", "decode_first", "interleave", "unknown")
PARALLELISM_TYPES = ("single", "tp", "dp", "tp_dp", "unknown")
MODEL_QUANT_METHODS = ("none", "smoothquant", "gptq", "unknown")
KV_QUANT_METHODS = ("none", "turboquant", "unknown")


def _filter_fields(cls: type, data: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(data, Mapping):
        raise ValueError(f"{cls.__name__} expects a mapping")
    names = {item.name for item in fields(cls)}
    return {key: value for key, value in data.items() if key in names}


def _non_negative(name: str, value: int | float | None) -> None:
    if value is not None and value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")


def _parse_size_list(value: Any) -> list[int]:
    if value is None:
        return []
    if isinstance(value, str):
        parts = [part.strip() for part in value.split(",") if part.strip()]
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        parts = list(value)
    else:
        parts = [value]
    return [int(part) for part in parts]


def _cuda_graph_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """从平铺 CLI 字段或嵌套 cuda_graph spec 解析 CUDA Graph 配置。"""
    has_flat = "cuda_graph_max_bs" in cfg or "cuda_graph_bs" in cfg
    if has_flat:
        bs_value = cfg.get("cuda_graph_bs")
        sizes = sorted(set(_parse_size_list(bs_value))) if bs_value is not None else []
        if sizes:
            return {
                "enabled": True,
                "captured_batch_sizes": sizes,
                "max_capture_batch_size": max(sizes),
            }
        max_bs = cfg.get("cuda_graph_max_bs")
        if isinstance(max_bs, int) and max_bs > 0:
            return {
                "enabled": True,
                "captured_batch_sizes": [],
                "max_capture_batch_size": max_bs,
            }
        return {"enabled": False, "captured_batch_sizes": [], "max_capture_batch_size": None}
    nested = cfg.get("cuda_graph")
    return dict(nested) if isinstance(nested, Mapping) else {}


@dataclass
class WorkloadSpec:
    scenario: str = "custom"
    num_requests: int = 1
    concurrency: int = 1
    input_len: int = 0
    output_len: int = 0
    shared_prefix_len: int = 0
    cache_state: str = "none"
    arrival_pattern: str = "closed_loop"
    seed: int = 0
    warmup: int = 0
    sweep_axis: dict[str, Any] | None = None
    requests_per_concurrency: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.scenario not in WORKLOAD_SCENARIOS:
            raise ValueError(f"unknown workload.scenario: {self.scenario!r}")
        if self.cache_state not in CACHE_STATES:
            raise ValueError(f"unknown workload.cache_state: {self.cache_state!r}")
        if self.arrival_pattern not in ARRIVAL_PATTERNS:
            raise ValueError(f"unknown workload.arrival_pattern: {self.arrival_pattern!r}")
        if self.num_requests < 1 or self.concurrency < 1:
            raise ValueError("num_requests and concurrency must be >= 1")
        if self.input_len < 0 or self.output_len < 0 or self.warmup < 0:
            raise ValueError("input_len, output_len and warmup must be >= 0")
        if self.shared_prefix_len < 0 or (
            self.input_len > 0 and self.shared_prefix_len > self.input_len
        ):
            raise ValueError("shared_prefix_len must be in [0, input_len]")
        if self.requests_per_concurrency is not None and self.requests_per_concurrency < 1:
            raise ValueError("requests_per_concurrency must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WorkloadSpec:
        return cls(**_filter_fields(cls, data or {}))


@dataclass
class ModelQuantSpec:
    method: str = "none"
    bits: int | None = None
    group_size: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.method not in MODEL_QUANT_METHODS:
            raise ValueError(f"unknown model quantization method: {self.method!r}")
        if self.bits is not None and self.bits <= 0:
            raise ValueError("quantization bits must be > 0")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelQuantSpec:
        if not isinstance(data, Mapping):
            raise ValueError("model.quantization expects a mapping")
        return cls(**_filter_fields(cls, data))


@dataclass
class ModelSpec:
    id: str = "unknown"
    dtype: str = "unknown"
    quantization: ModelQuantSpec = field(default_factory=ModelQuantSpec)

    def validate(self) -> None:
        self.quantization.validate()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelSpec:
        if not isinstance(data, Mapping):
            raise ValueError("engine.model expects a mapping")
        return cls(
            id=str(data.get("id", "unknown")),
            dtype=str(data.get("dtype", "unknown")),
            quantization=ModelQuantSpec(
                **_filter_fields(ModelQuantSpec, data.get("quantization") or {})
            ),
        )


@dataclass
class AttentionSpec:
    backend: str = "unknown"
    prefill_backend: str = "unknown"
    decode_backend: str = "unknown"
    page_size: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.backend not in ATTENTION_BACKENDS:
            raise ValueError(f"unknown attention.backend: {self.backend!r}")
        if self.prefill_backend not in SINGLE_ATTENTION_BACKENDS:
            raise ValueError(f"unknown attention.prefill_backend: {self.prefill_backend!r}")
        if self.decode_backend not in SINGLE_ATTENTION_BACKENDS:
            raise ValueError(f"unknown attention.decode_backend: {self.decode_backend!r}")
        if self.page_size is not None and self.page_size < 1:
            raise ValueError("attention.page_size must be >= 1")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AttentionSpec:
        if not isinstance(data, Mapping):
            raise ValueError("engine.attention expects a mapping")
        return cls(**_filter_fields(cls, data))


@dataclass
class KVCacheQuantSpec:
    method: str = "none"
    bits: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.method not in KV_QUANT_METHODS:
            raise ValueError(f"unknown kv_cache quantization method: {self.method!r}")
        if self.bits is not None and self.bits <= 0:
            raise ValueError("kv quantization bits must be > 0")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> KVCacheQuantSpec:
        if not isinstance(data, Mapping):
            raise ValueError("kv_cache.quantization expects a mapping")
        return cls(**_filter_fields(cls, data))


@dataclass
class KVCacheSpec:
    management: str = "unknown"
    prefix_cache_type: str = "unknown"
    page_size: int | None = None
    num_pages: int | None = None
    token_capacity: int | None = None
    num_pages_override: int | None = None
    memory_ratio: float | None = None
    gpu_memory_utilization: float | None = None
    quantization: KVCacheQuantSpec = field(default_factory=KVCacheQuantSpec)
    extra: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.management not in KV_MANAGEMENTS:
            raise ValueError(f"unknown kv_cache.management: {self.management!r}")
        if self.prefix_cache_type not in PREFIX_CACHE_TYPES:
            raise ValueError(f"unknown kv_cache.prefix_cache_type: {self.prefix_cache_type!r}")
        _non_negative("kv_cache.page_size", self.page_size)
        _non_negative("kv_cache.num_pages", self.num_pages)
        _non_negative("kv_cache.token_capacity", self.token_capacity)
        if self.page_size == 0 or self.num_pages == 0:
            raise ValueError("kv_cache.page_size / num_pages must be > 0 when provided")
        if self.memory_ratio is not None and not (0 < self.memory_ratio <= 1):
            raise ValueError("kv_cache.memory_ratio must be in (0, 1]")
        if self.gpu_memory_utilization is not None and not (0 < self.gpu_memory_utilization <= 1):
            raise ValueError("kv_cache.gpu_memory_utilization must be in (0, 1]")
        self.quantization.validate()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> KVCacheSpec:
        if not isinstance(data, Mapping):
            raise ValueError("engine.kv_cache expects a mapping")
        payload = _filter_fields(cls, data)
        payload["quantization"] = KVCacheQuantSpec(
            **_filter_fields(KVCacheQuantSpec, data.get("quantization") or {})
        )
        return cls(**payload)


@dataclass
class SchedulerSpec:
    mode: str = "continuous_batching"
    policy: str = "prefill_first"
    chunked_prefill: bool = False
    max_extend_tokens: int | None = None
    max_running_req: int | None = None
    overlap_scheduling: bool | None = None
    pd_separation: dict[str, Any] = field(default_factory=lambda: {"enabled": False})

    def validate(self) -> None:
        if self.mode not in SCHEDULER_MODES:
            raise ValueError(f"unknown scheduler.mode: {self.mode!r}")
        if self.policy not in SCHEDULER_POLICIES:
            raise ValueError(f"unknown scheduler.policy: {self.policy!r}")
        if self.overlap_scheduling is not None and not isinstance(self.overlap_scheduling, bool):
            raise ValueError("scheduler.overlap_scheduling must be a bool or null")
        _non_negative("scheduler.max_extend_tokens", self.max_extend_tokens)
        _non_negative("scheduler.max_running_req", self.max_running_req)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SchedulerSpec:
        if not isinstance(data, Mapping):
            raise ValueError("engine.scheduler expects a mapping")
        payload = _filter_fields(cls, data)
        if "pd_separation" in payload and not isinstance(payload["pd_separation"], dict):
            raise ValueError("scheduler.pd_separation expects a mapping")
        return cls(**payload)


@dataclass
class ParallelismSpec:
    type: str = "single"
    tp_size: int = 1
    dp_size: int = 1
    pp_size: int = 1
    world_size: int = 1

    def validate(self) -> None:
        if self.type not in PARALLELISM_TYPES:
            raise ValueError(f"unknown parallelism.type: {self.type!r}")
        if min(self.tp_size, self.dp_size, self.pp_size, self.world_size) < 1:
            raise ValueError("parallelism sizes must be >= 1")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ParallelismSpec:
        if not isinstance(data, Mapping):
            raise ValueError("engine.parallelism expects a mapping")
        return cls(**_filter_fields(cls, data))


@dataclass
class CudaGraphSpec:
    enabled: bool = False
    captured_batch_sizes: list[int] = field(default_factory=list)
    max_capture_batch_size: int | None = None

    def validate(self) -> None:
        if self.max_capture_batch_size is not None and self.max_capture_batch_size < 1:
            raise ValueError("cuda_graph.max_capture_batch_size must be >= 1")
        if any(size < 1 for size in self.captured_batch_sizes):
            raise ValueError("cuda_graph.captured_batch_sizes must be >= 1")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CudaGraphSpec:
        if not isinstance(data, Mapping):
            raise ValueError("engine.cuda_graph expects a mapping")
        return cls(**_filter_fields(cls, data))


@dataclass
class EngineSpec:
    model: ModelSpec = field(default_factory=ModelSpec)
    attention: AttentionSpec = field(default_factory=AttentionSpec)
    kv_cache: KVCacheSpec = field(default_factory=KVCacheSpec)
    scheduler: SchedulerSpec = field(default_factory=SchedulerSpec)
    parallelism: ParallelismSpec = field(default_factory=ParallelismSpec)
    cuda_graph: CudaGraphSpec = field(default_factory=CudaGraphSpec)

    def validate(self) -> None:
        self.model.validate()
        self.attention.validate()
        self.kv_cache.validate()
        self.scheduler.validate()
        self.parallelism.validate()
        self.cuda_graph.validate()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EngineSpec:
        if not isinstance(data, Mapping):
            raise ValueError("engine expects a mapping")
        return cls(
            model=ModelSpec.from_dict(data.get("model") or {}),
            attention=AttentionSpec.from_dict(data.get("attention") or {}),
            kv_cache=KVCacheSpec.from_dict(data.get("kv_cache") or {}),
            scheduler=SchedulerSpec.from_dict(data.get("scheduler") or {}),
            parallelism=ParallelismSpec.from_dict(data.get("parallelism") or {}),
            cuda_graph=CudaGraphSpec.from_dict(data.get("cuda_graph") or {}),
        )


@dataclass
class OptimizationSwitchSpec:
    key: str | None = None
    value: Any = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> OptimizationSwitchSpec:
        if data is None:
            return cls()
        if not isinstance(data, Mapping):
            raise ValueError("optimization.switch expects a mapping")
        return cls(
            key=None if data.get("key") is None else str(data.get("key")),
            value=data.get("value"),
        )


@dataclass
class OptimizationSpec:
    module: str = ""
    variant: str = ""
    pair_id: str | None = None
    switch: OptimizationSwitchSpec = field(default_factory=OptimizationSwitchSpec)

    @property
    def active(self) -> bool:
        return bool(self.module or self.variant or self.pair_id or self.switch.key)

    def validate(self) -> None:
        self.module = str(self.module or "").strip()
        self.variant = str(self.variant or "").strip().lower()
        if self.pair_id is not None:
            self.pair_id = str(self.pair_id).strip() or None
        if self.switch.key is not None:
            self.switch.key = str(self.switch.key).strip() or None
        if self.switch.value is not None and not self.switch.key:
            raise ValueError("optimization.switch.key is required when switch.value is set")
        if self.active and not self.module:
            raise ValueError("optimization.module is required when optimization metadata is set")

    def to_dict(self) -> dict[str, Any]:
        return {
            "module": self.module,
            "variant": self.variant,
            "pair_id": self.pair_id,
            "switch": {"key": self.switch.key, "value": self.switch.value},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OptimizationSpec:
        if not isinstance(data, Mapping):
            raise ValueError("optimization expects a mapping")
        return cls(
            module=str(data.get("module") or ""),
            variant=str(data.get("variant") or ""),
            pair_id=data.get("pair_id"),
            switch=OptimizationSwitchSpec.from_dict(data.get("switch")),
        )


def normalize_optimization(
    data: Mapping[str, Any] | OptimizationSpec | None,
) -> dict[str, Any] | None:
    if data is None:
        return None
    if isinstance(data, OptimizationSpec):
        spec = data
    elif isinstance(data, Mapping):
        if not data:
            return None
        spec = OptimizationSpec.from_dict(data)
    else:
        raise ValueError("optimization expects a mapping")
    spec.validate()
    if not spec.active:
        return None
    return spec.to_dict()


_OPTIMIZATION_VARIANT_TOKENS = ("on", "off")
_OPTIMIZATION_MODULE_ALIASES = {
    "overlap": "overlap_scheduling",
    "overlap_scheduling": "overlap_scheduling",
    "overlapscheduling": "overlap_scheduling",
    "graph": "cuda_graph",
    "cuda_graph": "cuda_graph",
    "cudagraph": "cuda_graph",
    "cg": "cuda_graph",
    "radix": "prefix_cache",
    "prefix": "prefix_cache",
    "prefix_cache": "prefix_cache",
}
_EXPERIMENT_STOP_TOKENS = {"exp", "srv", "cs", "ob", "onebatch", "one_batch"}
_STAGE_TOKEN_RE = re.compile(r"^(?:stage\d+|b\d+|v\d+|r\d+)$")


def _name_tokens(text: str) -> list[str]:
    return [token for token in re.split(r"[-_\s]+", text.strip().lower()) if token]


def _label_variant(label: str) -> tuple[str, str]:
    tokens = _name_tokens(label)
    if len(tokens) >= 2 and tokens[-1] in _OPTIMIZATION_VARIANT_TOKENS:
        return "-".join(tokens[:-1]), tokens[-1]
    return "", ""


def _experiment_variant(experiment_id: str) -> tuple[str, str, list[str]]:
    tokens = _name_tokens(experiment_id)
    variant = ""
    pair_tokens: list[str] = []
    base_tokens: list[str] = []
    for token in tokens:
        if not variant and token in _OPTIMIZATION_VARIANT_TOKENS:
            variant = token
            continue
        base_tokens.append(token)
        pair_tokens.append(token)
    if not variant:
        return "", "", tokens
    if pair_tokens and pair_tokens[0] == "exp":
        pair_tokens = pair_tokens[1:]
    return variant, "-".join(pair_tokens), base_tokens


def _infer_module(
    label_base: str,
    experiment_tokens: list[str],
    row: Mapping[str, Any],
    variant: str,
) -> str | None:
    if label_base:
        normalized = label_base.replace("-", "_").replace(" ", "_")
        if normalized in _OPTIMIZATION_MODULE_ALIASES:
            return _OPTIMIZATION_MODULE_ALIASES[normalized]
        for token in reversed(_name_tokens(label_base)):
            mapped = _OPTIMIZATION_MODULE_ALIASES.get(token)
            if mapped:
                return mapped
        return normalized
    for token in experiment_tokens:
        mapped = _OPTIMIZATION_MODULE_ALIASES.get(token)
        if mapped:
            return mapped
    meaningful = [
        token
        for token in experiment_tokens
        if token not in _EXPERIMENT_STOP_TOKENS and not _STAGE_TOKEN_RE.fullmatch(token)
    ]
    if meaningful:
        token = meaningful[0]
        return _OPTIMIZATION_MODULE_ALIASES.get(token, token)
    overlap = row.get("overlap_scheduling")
    cuda_graph = row.get("cuda_graph_enabled")
    if cuda_graph is not None and overlap is None:
        return "cuda_graph"
    if overlap is not None and cuda_graph is None:
        return "overlap_scheduling"
    if overlap is not None and cuda_graph is not None:
        if variant == "off" and not bool(overlap):
            return "overlap_scheduling"
        if variant == "on" and bool(cuda_graph) and not bool(overlap):
            return "cuda_graph"
    return None


def infer_optimization(row: Mapping[str, Any]) -> dict[str, Any] | None:
    """从旧 run 的 label / experiment_id / engine 维度推断 optimization 元数据。"""
    if row.get("optimization_module"):
        return None
    label = str(row.get("label") or "")
    experiment_id = str(row.get("experiment_id") or "")
    label_base, label_variant = _label_variant(label)
    exp_variant, exp_pair, exp_base_tokens = _experiment_variant(experiment_id)
    variant = str(row.get("optimization_variant") or "").strip().lower()
    variant = variant or label_variant or exp_variant
    if not variant:
        # 没有 on/off 线索的普通 run 不做推断，避免误把默认 overlap_scheduling=on 当成优化记录
        return None
    semantic_tokens = [token for token in exp_base_tokens if token != "exp"]
    module = _infer_module(label_base, semantic_tokens, row, variant)
    if not module:
        return None
    pair_id = row.get("optimization_pair_id") or exp_pair or None
    if not pair_id and experiment_id:
        tokens = _name_tokens(experiment_id)
        if tokens and tokens[0] == "exp":
            tokens = tokens[1:]
        pair_id = "-".join(tokens) or None
    switch_key = row.get("optimization_switch_key")
    switch_value = row.get("optimization_switch_value")
    if not switch_key:
        if module == "overlap_scheduling" and variant in _OPTIMIZATION_VARIANT_TOKENS:
            switch_key = "disable_overlap_scheduling"
            switch_value = variant == "off"
        elif module == "cuda_graph" and variant in _OPTIMIZATION_VARIANT_TOKENS:
            switch_key = "cuda_graph_enabled"
            switch_value = variant == "on"
    return normalize_optimization(
        {
            "module": module,
            "variant": variant,
            "pair_id": pair_id,
            "switch": {"key": switch_key, "value": switch_value},
        }
    )


def flatten_optimization(optimization: Mapping[str, Any] | None) -> dict[str, str | None]:
    """把 optimization 字典展开为 SQLite/控制台使用的扁平字段。"""
    if not isinstance(optimization, Mapping):
        return {
            "optimization_module": None,
            "optimization_variant": None,
            "optimization_pair_id": None,
            "optimization_switch_key": None,
            "optimization_switch_value": None,
        }
    switch = optimization.get("switch")
    switch = switch if isinstance(switch, Mapping) else {}
    value = switch.get("value")
    if value is None:
        value_text = None
    elif isinstance(value, bool):
        value_text = "true" if value else "false"
    elif isinstance(value, (int, float)):
        value_text = str(value)
    elif isinstance(value, str):
        value_text = value
    else:
        value_text = json.dumps(value, ensure_ascii=False)
    return {
        "optimization_module": optimization.get("module") or None,
        "optimization_variant": optimization.get("variant") or None,
        "optimization_pair_id": optimization.get("pair_id") or None,
        "optimization_switch_key": switch.get("key") or None,
        "optimization_switch_value": value_text,
    }


def parse_optimization_switch(text: str) -> dict[str, Any]:
    if "=" not in text:
        raise ValueError(f"invalid optimization switch {text!r}; expected KEY=VALUE")
    key, raw = text.split("=", 1)
    key = key.strip()
    if not key:
        raise ValueError(f"invalid optimization switch {text!r}; key must not be empty")
    raw = raw.strip()
    lower = raw.lower()
    if lower == "true":
        value: Any = True
    elif lower == "false":
        value = False
    elif lower in ("null", "none"):
        value = None
    else:
        try:
            value = int(raw)
        except ValueError:
            try:
                value = float(raw)
            except ValueError:
                value = raw
    return {"key": key, "value": value}


def normalize_workload_spec(data: Mapping[str, Any]) -> dict[str, Any]:
    spec = WorkloadSpec.from_dict(data)
    return spec.to_dict()


def normalize_engine_spec(data: Mapping[str, Any]) -> dict[str, Any]:
    spec = EngineSpec.from_dict(data)
    return spec.to_dict()


def validate_specs(workload: Mapping[str, Any], engine: Mapping[str, Any]) -> tuple[dict, dict]:
    workload_spec = WorkloadSpec.from_dict(workload)
    engine_spec = EngineSpec.from_dict(engine)
    workload_spec.validate()
    engine_spec.validate()
    return workload_spec.to_dict(), engine_spec.to_dict()


def describe_attention_backend_names(
    requested: str | None, runtime: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """根据运行期快照或请求值生成 attention spec 字段。"""
    if isinstance(runtime, Mapping) and runtime.get("attention"):
        return dict(runtime["attention"])
    req = (requested or "torch").strip()
    if req == "auto":
        return {
            "backend": "unknown",
            "prefill_backend": "unknown",
            "decode_backend": "unknown",
        }
    if "," in req:
        parts = [item.strip() for item in req.split(",", 1)]
        pre, dec = parts[0], parts[1]
        if pre == dec:
            return {"backend": pre, "prefill_backend": pre, "decode_backend": dec}
        return {"backend": "hybrid", "prefill_backend": pre, "decode_backend": dec}
    if req in SINGLE_ATTENTION_BACKENDS:
        return {"backend": req, "prefill_backend": req, "decode_backend": req}
    return {"backend": "unknown", "prefill_backend": "unknown", "decode_backend": "unknown"}


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = _deep_merge(dict(result[key]), value)
        elif value is not None:
            result[key] = value
    return result


def build_workload_spec_dict(
    params: Mapping[str, Any],
    *,
    sweep_axis: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    shared_prefix = params.get("shared_prefix_len")
    if shared_prefix is None:
        shared_prefix = params.get("shared_prefix", 0)
    spec = WorkloadSpec(
        scenario=str(params.get("scenario") or "custom"),
        num_requests=int(params["num_requests"]),
        concurrency=int(params["concurrency"]),
        input_len=int(params["input_len"]),
        output_len=int(params["output_len"]),
        shared_prefix_len=int(shared_prefix or 0),
        cache_state=str(params.get("cache_state") or "none"),
        arrival_pattern=str(params.get("arrival_pattern") or "closed_loop"),
        seed=int(params.get("seed", 0) or 0),
        warmup=int(params.get("warmup", 0) or 0),
        sweep_axis=dict(sweep_axis) if sweep_axis else None,
        requests_per_concurrency=(
            int(params["requests_per_concurrency"])
            if params.get("requests_per_concurrency") is not None
            else None
        ),
    )
    spec.validate()
    return spec.to_dict()


def build_engine_spec_dict(
    engine_config: Mapping[str, Any],
    *,
    runtime: Mapping[str, Any] | None = None,
    num_pages: int | None = None,
    token_capacity: int | None = None,
    max_running_req: int | None = None,
    max_extend_tokens: int | None = None,
    sched_policy: str | None = None,
    attention_backend: str | None = None,
    page_size: int | None = None,
    cache_type: str | None = None,
    memory_ratio: float | None = None,
    dtype: str | None = None,
) -> dict[str, Any]:
    """在运行期快照与配置之间合并出 EngineSpec dict（实际值优先）。"""
    cfg = dict(engine_config)
    runtime = runtime or {}
    runtime_engine = runtime.get("engine")
    if not isinstance(runtime_engine, Mapping):
        runtime_engine = runtime if "model" in runtime or "attention" in runtime else {}

    model_id = str(cfg.get("model") or cfg.get("id") or "unknown")
    model_dtype = str(dtype or cfg.get("dtype") or "unknown")
    req_attn = attention_backend or cfg.get("attention_backend") or cfg.get("attn")
    attn_info = describe_attention_backend_names(req_attn)
    effective_page_size = page_size or cfg.get("page_size")
    attn_info["page_size"] = int(effective_page_size) if effective_page_size is not None else None
    attn_info["extra"] = {"flashinfer_use_tensor_cores": cfg.get("flashinfer_use_tensor_cores")}

    effective_cache_type = cache_type or cfg.get("cache_type") or "naive"
    management = "radix" if effective_cache_type == "radix" else "paged"
    effective_num_pages = num_pages if num_pages is not None else cfg.get("num_pages")
    effective_capacity = token_capacity
    if (
        effective_capacity is None
        and effective_num_pages is not None
        and effective_page_size is not None
    ):
        effective_capacity = int(effective_num_pages) * int(effective_page_size)
    effective_memory_ratio = memory_ratio
    if effective_memory_ratio is None and isinstance(cfg.get("memory_ratio"), (int, float)):
        effective_memory_ratio = float(cfg["memory_ratio"])
    effective_max_running = max_running_req
    if effective_max_running is None:
        value = cfg.get(
            "max_running_requests", cfg.get("max_running_reqs", cfg.get("max_running_req"))
        )
        if isinstance(value, int):
            effective_max_running = value
    effective_max_extend = max_extend_tokens
    if effective_max_extend is None and isinstance(cfg.get("max_extend_tokens"), int):
        effective_max_extend = cfg["max_extend_tokens"]
    effective_policy = (
        sched_policy or cfg.get("sched_policy") or cfg.get("scheduler_policy") or "prefill_first"
    )
    overlap_scheduling = cfg.get("overlap_scheduling")
    if overlap_scheduling is None and "disable_overlap_scheduling" in cfg:
        overlap_scheduling = not bool(cfg.get("disable_overlap_scheduling"))

    parallel_cfg = cfg.get("parallelism") or {}
    quant_cfg = cfg.get("model_quantization") or {}
    kv_quant_cfg = cfg.get("kv_cache_quantization") or cfg.get("kv_quantization") or {}
    cuda_cfg = _cuda_graph_config(cfg)

    fallback = EngineSpec(
        model=ModelSpec(
            id=model_id,
            dtype=model_dtype,
            quantization=ModelQuantSpec.from_dict(
                quant_cfg if isinstance(quant_cfg, Mapping) else {}
            ),
        ),
        attention=AttentionSpec(
            backend=str(attn_info["backend"]),
            prefill_backend=str(attn_info["prefill_backend"]),
            decode_backend=str(attn_info["decode_backend"]),
            page_size=attn_info["page_size"],
            extra=attn_info["extra"],
        ),
        kv_cache=KVCacheSpec(
            management=management,
            prefix_cache_type=(
                effective_cache_type if effective_cache_type in PREFIX_CACHE_TYPES else "unknown"
            ),
            page_size=attn_info["page_size"],
            num_pages=int(effective_num_pages) if effective_num_pages is not None else None,
            token_capacity=int(effective_capacity) if effective_capacity is not None else None,
            num_pages_override=cfg.get("num_pages_override"),
            memory_ratio=effective_memory_ratio,
            gpu_memory_utilization=effective_memory_ratio,
            quantization=KVCacheQuantSpec.from_dict(
                kv_quant_cfg if isinstance(kv_quant_cfg, Mapping) else {}
            ),
        ),
        scheduler=SchedulerSpec(
            mode="continuous_batching",
            policy=str(effective_policy),
            chunked_prefill=bool(effective_max_extend),
            max_extend_tokens=effective_max_extend,
            max_running_req=effective_max_running,
            overlap_scheduling=(
                bool(overlap_scheduling) if overlap_scheduling is not None else None
            ),
            pd_separation={"enabled": False},
        ),
        parallelism=ParallelismSpec.from_dict(
            parallel_cfg if isinstance(parallel_cfg, Mapping) else {}
        ),
        cuda_graph=CudaGraphSpec.from_dict(cuda_cfg if isinstance(cuda_cfg, Mapping) else {}),
    ).to_dict()

    if runtime_engine:
        merged = _deep_merge(fallback, runtime_engine)
        engine = EngineSpec.from_dict(merged)
        if not engine.model.id or engine.model.id == "unknown":
            engine.model.id = model_id
        if engine.model.dtype == "unknown":
            engine.model.dtype = model_dtype
    else:
        engine = EngineSpec.from_dict(fallback)
    engine.validate()
    return engine.to_dict()


def ensure_supported_engine_features(engine: Mapping[str, Any]) -> None:
    """当前引擎支持的部分：单卡（CUDA Graph 需显式开启）、无量化、无 PD 分离。"""
    spec = EngineSpec.from_dict(engine)
    spec.validate()
    if spec.model.quantization.method not in ("none", "unknown"):
        raise ValueError(
            f"model quantization {spec.model.quantization.method!r} is not implemented yet"
        )
    if spec.kv_cache.quantization.method not in ("none", "unknown"):
        raise ValueError(
            f"kv cache quantization {spec.kv_cache.quantization.method!r} is not implemented yet"
        )
    if (
        spec.parallelism.type not in ("single", "unknown")
        or max(spec.parallelism.tp_size, spec.parallelism.dp_size, spec.parallelism.pp_size) > 1
    ):
        raise ValueError(f"parallelism {spec.parallelism.type!r} is not implemented yet")
    if spec.scheduler.mode == "pd_disaggregated" or bool(
        spec.scheduler.pd_separation.get("enabled")
    ):
        raise ValueError("PD separation is not implemented yet")


def build_environment_spec(
    *,
    runtime: Mapping[str, Any] | None = None,
    samples: Sequence[Mapping[str, Any]] | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    import importlib.metadata

    runtime = runtime or {}
    env = runtime.get("environment")
    env = dict(env) if isinstance(env, Mapping) else {}
    gpu_model = env.get("gpu_model")
    gpu_count = env.get("gpu_count")
    gpu_total_bytes = env.get("gpu_total_memory_bytes")
    for sample in samples or []:
        if gpu_model is None and isinstance(sample.get("gpu_model"), str):
            gpu_model = sample["gpu_model"]
        if gpu_total_bytes is None and isinstance(
            sample.get("gpu_memory_total_bytes"), (int, float)
        ):
            gpu_total_bytes = sample["gpu_memory_total_bytes"]
        if gpu_total_bytes is None and isinstance(sample.get("gpu_mem_total_mb"), (int, float)):
            gpu_total_bytes = sample["gpu_mem_total_mb"] * 1024**2
    try:
        torch_version = importlib.metadata.version("torch")
    except Exception:
        torch_version = "unknown"
    try:
        transformers_version = importlib.metadata.version("transformers")
    except Exception:
        transformers_version = "unknown"
    gpu_total_gb = (
        float(gpu_total_bytes) / 1024**3 if isinstance(gpu_total_bytes, (int, float)) else None
    )
    return {
        "gpu_model": gpu_model or "unknown",
        "gpu_count": (
            gpu_count if gpu_count is not None else (1 if (device or "").startswith("cuda") else 0)
        ),
        "gpu_total_memory_gb": gpu_total_gb,
        "driver_version": env.get("driver_version") or "unknown",
        "torch_version": str(env.get("torch_version") or torch_version),
        "transformers_version": transformers_version,
    }
