"""离线引擎基准适配（P3）：复用 Scheduler 产出的时间戳转换为 RequestRecord。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from tools.benchkit.datasets import make_token_prompts
from tools.benchkit.schema import BenchOutput, RequestRecord


@dataclass
class OfflineConfig:
    model: str = "Qwen/Qwen3-0.6B"
    model_source: str = "modelscope"
    device: str = "cuda"
    dtype: str = "bfloat16"
    page_size: int = 16
    max_running_req: int = 16
    num_pages: int | None = None
    max_seq_len: int | None = None
    max_extend_tokens: int = 8192
    memory_ratio: float = 0.9
    cache_type: str = "radix"
    attention_backend: str = "torch"
    sched_policy: str = "prefill_first"
    cuda_graph_max_bs: int = 0
    cuda_graph_bs: list[int] | None = None
    disable_overlap_scheduling: bool | None = None
    num_requests: int = 8
    input_len: int = 128
    output_len: int = 32
    warmup: int = 1
    shared_prefix: int = 0
    seed: int = 0
    slo_ms: dict[str, float] | None = None
    record_prefill_logits: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


def _torch_dtype(dtype: str) -> Any:
    import torch

    mapping = {
        "auto": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    if dtype not in mapping:
        raise ValueError(f"unsupported dtype: {dtype!r}")
    return mapping[dtype]


def build_llm(cfg: OfflineConfig) -> Any:
    from minisgl.llm import LLM

    return LLM(
        model_path=cfg.model,
        model_source=cfg.model_source,
        device=cfg.device,
        dtype=_torch_dtype(cfg.dtype),
        page_size=cfg.page_size,
        max_running_req=cfg.max_running_req,
        num_pages=cfg.num_pages,
        max_seq_len=cfg.max_seq_len,
        max_extend_tokens=cfg.max_extend_tokens,
        memory_ratio=cfg.memory_ratio,
        cache_type=cfg.cache_type,
        attention_backend=cfg.attention_backend,
        sched_policy=cfg.sched_policy,
        record_prefill_logits=cfg.record_prefill_logits,
        retain_states=True,
        cuda_graph_max_bs=cfg.cuda_graph_max_bs,
        cuda_graph_bs=cfg.cuda_graph_bs,
        disable_overlap_scheduling=cfg.disable_overlap_scheduling,
    )


def _vocab_size(llm: Any) -> int:
    try:
        return int(llm.engine.model_config.vocab_size)
    except Exception:
        return 151936


def make_offline_prompts(cfg: OfflineConfig, vocab_size: int) -> list[list[int]]:
    return make_token_prompts(
        cfg.input_len,
        cfg.num_requests,
        vocab_size,
        shared_prefix=cfg.shared_prefix,
        seed=cfg.seed,
    )


def run_offline_requests(
    llm: Any,
    cfg: OfflineConfig,
    prompts: Sequence[Sequence[int]] | None = None,
) -> BenchOutput:
    """直接用 LLM 内部的 Scheduler 跑一批离线请求，产出与在线一致的记录。"""
    from minisgl.core import SamplingParams

    if cfg.num_requests < 1 or cfg.input_len < 1 or cfg.output_len < 1:
        raise ValueError("num_requests, input_len and output_len must be >= 1")
    if cfg.warmup < 0:
        raise ValueError("warmup must be >= 0")
    max_seq_len = int(getattr(llm.engine, "max_seq_len", cfg.input_len + cfg.output_len))
    if cfg.input_len + cfg.output_len > max_seq_len:
        raise ValueError("input_len + output_len exceeds engine max_seq_len")

    scheduler = llm.scheduler
    if not scheduler.is_idle:
        scheduler.run_until_complete()
    scheduler.clear_results()

    vocab_size = _vocab_size(llm)
    if prompts is None:
        prompt_list = make_offline_prompts(cfg, vocab_size)
    else:
        prompt_list = [list(item) for item in prompts[: cfg.num_requests]]
        if len(prompt_list) < cfg.num_requests:
            raise ValueError("not enough prompts for num_requests")

    if cfg.warmup > 0:
        warmup_prompt = prompt_list[0]
        warmup_params = SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=cfg.output_len)
        for _ in range(cfg.warmup):
            scheduler.add_request(list(warmup_prompt), warmup_params)
            scheduler.run_until_complete()
        scheduler.clear_results()

    params = SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=cfg.output_len)
    uids: list[int] = []
    for prompt in prompt_list:
        uids.append(scheduler.add_request(list(prompt), params))
    bench_start = min(scheduler.states[uid].arrival_time for uid in uids)

    scheduler.run_until_complete()

    records: list[RequestRecord] = []
    for index, uid in enumerate(uids):
        state = scheduler.states[uid]
        arrival = state.arrival_time
        token_times = state.token_times
        finish = (
            state.finished_time
            if state.finished_time is not None
            else (token_times[-1] if token_times else arrival)
        )
        finish = max(finish, arrival)
        ok = state.stop_reason in ("length", "eos")
        records.append(
            RequestRecord(
                index=index,
                ok=ok,
                start_s=arrival - bench_start,
                end_s=finish - bench_start,
                latency_ms=(finish - arrival) * 1e3,
                ttft_ms=state.ttft_ms,
                itl_ms=list(state.itl_ms),
                output_tokens=len(state.output_ids),
                input_tokens=len(state.input_ids),
                finish_reason=state.stop_reason,
                error=None if ok else f"stop_reason={state.stop_reason}",
                cached_tokens=state.cached_tokens,
            )
        )
    wall_time_s = max((record.end_s for record in records), default=0.0)
    return BenchOutput(requests=records, wall_time_s=wall_time_s)


def offline_peak_memory_gb(llm: Any) -> float | None:
    try:
        import torch

        device = torch.device(llm.device)
        if device.type != "cuda":
            return None
        return float(torch.cuda.max_memory_allocated(device)) / (1024**3)
    except Exception:
        return None
