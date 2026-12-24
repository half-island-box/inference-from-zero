"""连续批处理调度器：每个 iteration 动态决定 prefill / decode 的 batch。

主循环：prefill 有 pending 就优先组一个 prefill batch，否则跑所有 running 请求的
decode batch；完成 / 中止的请求立即释放槽位与页。
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from minisgl.attention import describe_attention_backend
from minisgl.core import Batch, Req, SamplingParams
from minisgl.engine import Engine, ForwardOutput
from minisgl.env import ENV
from minisgl.message import (
    AbortBackendMsg,
    BaseBackendMsg,
    BatchBackendMsg,
    ExitMsg,
    ProfileBackendMsg,
    UserMsg,
)
from minisgl.metrics import SchedulerStats

from .batch import prepare_batch
from .cache import CacheManager
from .decode import DecodeManager
from .prefill import ChunkedReq, PrefillManager
from .table import TableManager
from .utils import RequestState

SCHED_POLICIES = ("prefill_first", "decode_first", "interleave")


class Scheduler:
    def __init__(
        self,
        engine: Engine,
        *,
        max_extend_tokens: int = 8192,
        cache_type: str = "naive",
        eos_token_id: int | None = None,
        record_prefill_logits: bool = False,
        sched_policy: str = "prefill_first",
        result_sink: Callable[[list[tuple[int, int, bool, bool]]], None] | None = None,
        usage_sink: Callable[[int, int, int, int], None] | None = None,
        retain_states: bool = True,
        model_id: str = "unknown",
        memory_ratio: float | None = None,
        num_pages_override: int | None = None,
        profile_dir: str = "out/profiles",
    ) -> None:
        if sched_policy not in SCHED_POLICIES:
            raise ValueError(f"sched_policy must be one of {SCHED_POLICIES}, got {sched_policy!r}")
        self.engine = engine
        self.eos_token_id = eos_token_id
        self.record_prefill_logits = record_prefill_logits
        self.sched_policy = sched_policy
        self._prefer_prefill = True
        self.last_phase: str | None = None
        # 服务化模式：每个 token 通过回调送给 detokenizer；离线模式保留全部状态
        self.result_sink = result_sink
        self.usage_sink = usage_sink
        self.retain_states = retain_states
        self.cache_type = cache_type
        self.model_id = model_id
        self.memory_ratio = memory_ratio
        self.num_pages_override = num_pages_override
        self.profile_dir = profile_dir
        self._profiler: Any = None
        self._profiler_active = False
        self._last_profile_trace: str | None = None
        self.stats = SchedulerStats()

        self.table_manager = TableManager(engine.max_running_req, engine.page_table)
        self.cache_manager = CacheManager(
            engine.num_pages, engine.page_size, engine.page_table, type=cache_type
        )
        self.decode_manager = DecodeManager(engine.page_size)
        self.prefill_manager = PrefillManager(
            cache_manager=self.cache_manager,
            table_manager=self.table_manager,
            decode_manager=self.decode_manager,
            max_seq_len=engine.max_seq_len,
            max_extend_tokens=max_extend_tokens,
            stats=self.stats,
            admission_sink=self._record_prefill_admission,
        )
        self.token_pool = self.table_manager.token_pool

        self.states: dict[int, RequestState] = {}
        self._next_uid = 0

    def _record_prefill_admission(self, uid: int, prompt_tokens: int, cached_tokens: int) -> None:
        state = self.states.get(uid)
        if state is not None:
            state.cached_tokens = cached_tokens

    # ------------------------------------------------------------------ 请求
    def add_request(
        self,
        input_ids: list[int] | torch.Tensor,
        sampling_params: SamplingParams | None = None,
        *,
        uid: int | None = None,
    ) -> int:
        if isinstance(input_ids, torch.Tensor):
            if input_ids.is_cuda:
                raise ValueError("input_ids must be a CPU tensor")
            ids = input_ids.to(torch.long).flatten()
        else:
            ids = torch.tensor(input_ids, dtype=torch.long)
        if ids.numel() == 0:
            raise ValueError("input_ids must not be empty")
        if len(ids) > self.engine.max_seq_len:
            raise ValueError(
                f"input length {len(ids)} exceeds max_seq_len {self.engine.max_seq_len}"
            )

        if uid is None:
            uid = self._next_uid
        if uid in self.states:
            raise ValueError(f"duplicate request uid: {uid}")
        self._next_uid = max(self._next_uid, uid + 1)

        params = sampling_params or SamplingParams()
        self.states[uid] = RequestState(uid=uid, input_ids=ids.tolist(), sampling_params=params)
        self.prefill_manager.add_req(uid, ids, params)
        self.stats.record_request_added()
        return uid

    def abort_request(self, uid: int) -> bool:
        state = self.states.get(uid)
        if state is None or state.finished:
            return False

        req = self.prefill_manager.abort_req(uid)
        if req is None:
            req = self.decode_manager.abort_req(uid)
        if req is not None:
            self._free_req(req)
        state.stop_reason = "aborted"
        state.finished = True
        state.finished_time = time.perf_counter()
        self.stats.record_request_aborted()
        if not self.retain_states:
            # pending / running 请求不会经过 _process_output，需要在这里清理
            self.states.pop(uid, None)
        return True

    def clear_results(self) -> None:
        if not self.is_idle:
            raise RuntimeError("cannot clear results while requests are still running")
        self.states.clear()

    def handle_message(self, msg: BaseBackendMsg) -> None:
        """处理来自 tokenizer 的控制消息；ExitMsg 通过 KeyboardInterrupt 退出循环。"""
        if isinstance(msg, BatchBackendMsg):
            for item in msg.data:
                self.handle_message(item)
            return
        if isinstance(msg, ExitMsg):
            raise KeyboardInterrupt
        if isinstance(msg, UserMsg):
            max_output = self.engine.max_seq_len - len(msg.input_ids)
            if max_output <= 0:
                logging.getLogger(__name__).warning(
                    "input length %d exceeds max_seq_len %d, drop request %d",
                    len(msg.input_ids),
                    self.engine.max_seq_len,
                    msg.uid,
                )
                if self.result_sink is not None:
                    # 回一个 finished，避免前端永久等待
                    self.result_sink([(msg.uid, self.eos_token_id or 0, True, True)])
                return
            msg.sampling_params.max_tokens = min(msg.sampling_params.max_tokens, max_output)
            self.add_request(msg.input_ids, msg.sampling_params, uid=msg.uid)
            return
        if isinstance(msg, AbortBackendMsg):
            if self.abort_request(msg.uid) and self.result_sink is not None:
                # 通知 detokenizer 清理 uid 状态，并让前端挂起的流正常结束
                self.result_sink([(msg.uid, self.eos_token_id or 0, True, True)])
            return
        if isinstance(msg, ProfileBackendMsg):
            try:
                if msg.action == "start":
                    self.start_profile(msg.trace_dir)
                elif msg.action == "stop":
                    self.stop_profile()
                else:
                    raise ValueError(f"unknown profile action: {msg.action!r}")
            except Exception:
                logging.getLogger(__name__).exception("profile control failed")
            return
        raise NotImplementedError(f"unknown backend message: {type(msg)!r}")

    # ------------------------------------------------------------------ profiler
    def start_profile(self, trace_dir: str | None = None) -> str:
        if self._profiler is not None:
            raise RuntimeError("profiler is already active")
        import torch
        from torch.profiler import ProfilerActivity, profile

        activities = [ProfilerActivity.CPU]
        if torch.cuda.is_available():
            activities.append(ProfilerActivity.CUDA)
        profiler = profile(activities=activities, record_shapes=False, with_stack=False)
        profiler.__enter__()
        self._profiler = profiler
        self._profile_dir = Path(trace_dir or self.profile_dir)
        self._profiler_active = True
        return str(self._profile_dir)

    def stop_profile(self) -> str | None:
        if self._profiler is None:
            return self._last_profile_trace
        profiler = self._profiler
        exit_error: BaseException | None = None
        try:
            profiler.__exit__(None, None, None)
        except BaseException as exc:  # pragma: no cover - 取决于 torch 版本
            exit_error = exc
        self._profiler = None
        self._profiler_active = False
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        trace_path = self._profile_dir / f"server-{stamp}.json"
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            profiler.export_chrome_trace(str(trace_path))
            self._last_profile_trace = str(trace_path)
        except Exception:
            logging.getLogger(__name__).exception("failed to export profile trace")
        if exit_error is not None:
            raise exit_error
        return self._last_profile_trace

    # ------------------------------------------------------------------ 主循环
    def _schedule_batch(self) -> Batch | None:
        prefill_ready = self.prefill_manager.runnable
        decode_ready = self.decode_manager.runnable
        if not prefill_ready:
            return self.decode_manager.schedule_next_batch() if decode_ready else None
        if not decode_ready or self.sched_policy == "prefill_first":
            prefill_batch = self.prefill_manager.schedule_next_batch()
            return prefill_batch or self.decode_manager.schedule_next_batch()
        if self.sched_policy == "decode_first":
            decode_batch = self.decode_manager.schedule_next_batch()
            return decode_batch or self.prefill_manager.schedule_next_batch()

        # interleave：两边都有活时交替，让 decode 插在两个 chunk 之间
        prefer_prefill = self._prefer_prefill
        self._prefer_prefill = not prefer_prefill
        if prefer_prefill:
            prefill_batch = self.prefill_manager.schedule_next_batch()
            return prefill_batch or self.decode_manager.schedule_next_batch()
        decode_batch = self.decode_manager.schedule_next_batch()
        return decode_batch or self.prefill_manager.schedule_next_batch()

    def step(self) -> bool:
        step_start = time.perf_counter()
        batch = self._schedule_batch()
        if batch is None:
            if ENV.CHECK_INTEGRITY and self.is_idle:
                self.cache_manager.check_integrity()
            return False

        self.last_phase = batch.phase
        # 先按 CUDA Graph 桶补齐 dummy 请求，再只为真实请求分配页
        self.engine.graph_runner.pad_batch(batch)
        # 写回位置在 forward 前确定：采样出的 token 供下一次 decode 读取
        write_positions = [req.device_len for req in batch.reqs]
        step_tokens = sum(req.extend_len for req in batch.reqs) if batch.is_prefill else batch.size
        self.cache_manager.allocate_paged(batch.reqs)
        prepare_batch(batch, self.engine.page_table, self.token_pool)
        self.engine.attn_backend.prepare_metadata(batch)
        sample_args = self.engine.sampler.prepare(batch)
        output = self.engine.forward_batch(batch, sample_args)
        self._process_output(batch, output, write_positions)

        if batch.is_prefill:
            for req in batch.reqs:
                # chunked 请求还没完成 prefill，继续留在 pending 队列
                if isinstance(req, ChunkedReq):
                    continue
                state = self.states.get(req.uid)
                if state is None or state.finished:
                    continue
                self.decode_manager.add_req(req)
        self.stats.record_step(
            phase=batch.phase,
            batch_size=batch.size,
            num_tokens=step_tokens,
            elapsed_ms=(time.perf_counter() - step_start) * 1e3,
        )
        return True

    def run_until_complete(self) -> None:
        while self.step():
            pass
        if not self.is_idle:
            raise RuntimeError(
                "scheduler is stuck: pending requests cannot be admitted "
                "(insufficient KV pages or request slots)"
            )
        if ENV.CHECK_INTEGRITY:
            self.cache_manager.check_integrity()

    @property
    def is_idle(self) -> bool:
        return not self.prefill_manager.runnable and not self.decode_manager.runnable

    # ------------------------------------------------------------------ 结果
    def _process_output(
        self,
        batch: Batch,
        output: ForwardOutput,
        write_positions: list[int],
    ) -> None:
        if output.copy_done_event is not None:
            output.copy_done_event.synchronize()
        now = time.perf_counter()
        tokens = output.next_tokens_cpu.tolist()

        if batch.is_prefill and self.record_prefill_logits:
            logits = output.logits.float().cpu()
            for index, req in enumerate(batch.reqs):
                if isinstance(req, ChunkedReq):
                    continue
                self.states[req.uid].prefill_logits = logits[index]

        replies: list[tuple[int, int, bool, bool]] = []
        finished_usages: list[tuple[int, int, int, int]] = []
        for index, req in enumerate(batch.reqs):
            if isinstance(req, ChunkedReq):
                # 中间 chunk 不采样、不产出 token，也不推进请求状态
                continue
            state = self.states[req.uid]
            token = int(tokens[index])
            finished = False
            skip_token = False
            if req.output_len == 0:
                self._finish(req, state, "length", now)
                finished = True
                skip_token = True
            else:
                is_eos = (
                    self.eos_token_id is not None
                    and not req.sampling_params.ignore_eos
                    and token == self.eos_token_id
                )
                if is_eos:
                    # EOS 不输出
                    self._finish(req, state, "eos", now)
                    finished = True
                    skip_token = True
                elif not req.can_decode:
                    state.output_ids.append(token)
                    state.token_times.append(now)
                    self._finish(req, state, "length", now)
                    finished = True
                else:
                    state.output_ids.append(token)
                    state.token_times.append(now)
                    self.token_pool[req.table_idx, write_positions[index]] = token
                    req.append_host(torch.tensor([token], dtype=torch.long))
            replies.append((req.uid, token, finished, skip_token))
            if finished:
                finished_usages.append(
                    (req.uid, len(state.input_ids), len(state.output_ids), state.cached_tokens)
                )
            if finished and not self.retain_states:
                # 服务化模式不再需要请求状态，避免长期运行后字典无限增长
                self.states.pop(req.uid, None)

        if batch.is_prefill:
            for req in batch.reqs:
                # chunked 请求只有完整 prefill 结束后才插入前缀缓存
                if isinstance(req, ChunkedReq):
                    continue
                current = self.states.get(req.uid)
                if current is None or current.finished:
                    continue
                self.cache_manager.cache_req(req, finished=False)

        if self.usage_sink is not None:
            for uid, prompt_tokens, completion_tokens, cached_tokens in finished_usages:
                self.usage_sink(uid, prompt_tokens, completion_tokens, cached_tokens)
        if replies and self.result_sink is not None:
            self.result_sink(replies)

    def _finish(self, req: Req, state: RequestState, reason: str, now: float) -> None:
        state.stop_reason = reason
        state.finished = True
        state.finished_time = now
        self.stats.record_request_finished()
        self.decode_manager.remove_req(req)
        self._free_req(req)

    def _free_req(self, req: Req) -> None:
        self.table_manager.free(req.table_idx)
        self.cache_manager.cache_req(req, finished=True)

    def check_integrity(self) -> None:
        self.cache_manager.check_integrity()

    def stats_snapshot(self) -> dict[str, Any]:
        manager = self.cache_manager
        size_info = manager.prefix_cache.size_info
        total_pages = manager.num_pages
        free_pages = len(manager.free_slots)
        page_size = manager.page_size
        mem_allocated: int | None = None
        mem_reserved: int | None = None
        gpu_total: int | None = None
        gpu_free: int | None = None
        gpu_name: str | None = None
        device = self.engine.device
        if device.type == "cuda":
            try:
                mem_allocated = int(torch.cuda.memory_allocated(device))
                mem_reserved = int(torch.cuda.memory_reserved(device))
                free_info, total_info = torch.cuda.mem_get_info(device)
                gpu_free = int(free_info)
                gpu_total = int(total_info)
                gpu_name = str(torch.cuda.get_device_name(device))
            except Exception:
                mem_allocated = mem_reserved = None
        attn_info = describe_attention_backend(self.engine.attn_backend)
        cuda_graph_info = self.engine.cuda_graph_info()
        kv_pool_bytes = int(self.engine.num_pages) * int(self.engine.per_page_bytes())
        token_capacity = int(self.engine.num_pages) * page_size
        dtype_name = str(self.engine.dtype).replace("torch.", "")
        engine_info = {
            "model": {
                "id": self.model_id,
                "dtype": dtype_name,
                "quantization": {"method": "none", "bits": None, "group_size": None},
            },
            "attention": {
                **attn_info,
                "page_size": page_size,
                "extra": {
                    "flashinfer_use_tensor_cores": ENV.FLASHINFER_USE_TENSOR_CORES,
                },
            },
            "kv_cache": {
                "management": "radix" if self.cache_type == "radix" else "paged",
                "prefix_cache_type": self.cache_type,
                "page_size": page_size,
                "num_pages": int(self.engine.num_pages),
                "token_capacity": token_capacity,
                "num_pages_override": self.num_pages_override,
                "memory_ratio": self.memory_ratio,
                "gpu_memory_utilization": self.memory_ratio,
                "quantization": {"method": "none", "bits": None},
                "pool_bytes": kv_pool_bytes,
            },
            "scheduler": {
                "mode": "continuous_batching",
                "policy": self.sched_policy,
                "chunked_prefill": self.prefill_manager.max_extend_tokens > 0,
                "max_extend_tokens": self.prefill_manager.max_extend_tokens,
                "max_running_req": int(self.engine.max_running_req),
                "pd_separation": {"enabled": False},
            },
            "parallelism": {
                "type": "single",
                "tp_size": 1,
                "dp_size": 1,
                "pp_size": 1,
                "world_size": 1,
            },
            "cuda_graph": cuda_graph_info,
        }
        environment_info = {
            "gpu_model": gpu_name,
            "gpu_count": torch.cuda.device_count() if device.type == "cuda" else 0,
            "gpu_total_memory_bytes": gpu_total,
            "torch_version": torch.__version__,
        }
        return self.stats.snapshot(
            num_running_reqs=len(self.decode_manager.running_reqs),
            num_waiting_reqs=len(self.prefill_manager.pending_list),
            kv_total_pages=total_pages,
            kv_free_pages=free_pages,
            kv_cache_pages=size_info.total_size // page_size,
            kv_evictable_pages=size_info.evictable_size // page_size,
            kv_protected_pages=size_info.protected_size // page_size,
            gpu_memory_allocated_bytes=mem_allocated,
            gpu_memory_reserved_bytes=mem_reserved,
            extra={
                "num_pages": self.engine.num_pages,
                "page_size": page_size,
                "token_capacity": token_capacity,
                "kv_pool_bytes": kv_pool_bytes,
                "max_running_req": self.engine.max_running_req,
                "max_seq_len": self.engine.max_seq_len,
                "cache_type": self.cache_type,
                "sched_policy": self.sched_policy,
                "attention_backend": attn_info["backend"],
                "prefill_backend": attn_info["prefill_backend"],
                "decode_backend": attn_info["decode_backend"],
                "gpu_memory_total_bytes": gpu_total,
                "gpu_memory_free_bytes": gpu_free,
                "gpu_memory_used_bytes": (
                    gpu_total - gpu_free if gpu_total is not None and gpu_free is not None else None
                ),
                "gpu_memory_headroom_bytes": gpu_free,
                "engine": engine_info,
                "environment": environment_info,
                "profile_active": self._profiler_active,
                "profile_trace_path": self._last_profile_trace,
            },
        )
