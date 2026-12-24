"""连续批处理调度器：每个 iteration 动态决定 prefill / decode 的 batch。

阶段 9 起提供两条执行路径：

- ``normal_loop`` / ``step``：同步执行（调度 -> forward -> 等待结果 -> 处理结果）；
- ``overlap_loop``：双 CUDA stream 流水线（scheduler stream 准备下一轮 metadata，
  engine stream 执行上一轮 forward，CPU 处理上上轮结果）。开关为
  ``MINISGL_DISABLE_OVERLAP_SCHEDULING=1`` 或 ``disable_overlap_scheduling=True``。
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NamedTuple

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

from .cache import CacheManager
from .decode import DecodeManager
from .prefill import ChunkedReq, PrefillManager
from .table import TableManager
from .utils import RequestState

SCHED_POLICIES = ("prefill_first", "decode_first", "interleave")

Indice2D = tuple[torch.Tensor, torch.Tensor]


class ForwardInput(NamedTuple):
    """冻结某轮 forward 所需的全部输入，避免下一次调度覆盖。"""

    batch: Batch
    sample_args: Any
    input_tuple: Indice2D  # (token_mapping, positions)
    write_tuple: Indice2D  # (req_mapping, write_positions or -1)
    continues: list[bool]  # batch.reqs 在本次 complete_one 之后是否还能继续 decode
    step_tokens: int
    scheduled_at: float


# (ForwardInput, ForwardOutput)：在途 batch 的输入与异步输出
ForwardData = tuple[ForwardInput, ForwardOutput]


def _stream_context(stream: torch.cuda.Stream | None):  # noqa: ANN202
    return torch.cuda.stream(stream) if stream is not None else nullcontext()


def _pinned_tensor(values: list[int], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    host = torch.tensor(values, dtype=dtype, pin_memory=device.type == "cuda")
    if device.type == "cuda":
        return host.to(device, non_blocking=True)
    return host.to(device)


def _make_positions(batch: Batch, device: torch.device) -> torch.Tensor:
    """按请求拼出 positions；用 pinned host 构造后异步 H2D，避免逐请求 GPU kernel。"""
    needed = sum(req.extend_len for req in batch.padded_reqs)
    host = torch.empty(needed, dtype=torch.long, pin_memory=device.type == "cuda")
    offset = 0
    for req in batch.padded_reqs:
        length = req.extend_len
        torch.arange(
            req.cached_len, req.device_len, dtype=torch.long, out=host[offset : offset + length]
        )
        offset += length
    if device.type == "cuda":
        return host.to(device, non_blocking=True)
    return host.to(device)


def _make_input_tuple(batch: Batch, device: torch.device) -> Indice2D:
    rows: list[int] = []
    for req in batch.padded_reqs:
        rows.extend([req.table_idx] * req.extend_len)
    mapping = _pinned_tensor(rows, torch.long, device)
    return mapping, batch.positions


def _make_write_tuple(batch: Batch, device: torch.device, continues: list[bool]) -> Indice2D:
    mapping = _pinned_tensor([req.table_idx for req in batch.reqs], torch.long, device)
    positions = [req.device_len if continues[index] else -1 for index, req in enumerate(batch.reqs)]
    write_pos = _pinned_tensor(positions, torch.long, device)
    return mapping, write_pos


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
        disable_overlap_scheduling: bool | None = None,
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

        if disable_overlap_scheduling is None:
            disable_overlap_scheduling = ENV.DISABLE_OVERLAP_SCHEDULING
        self.overlap_enabled = not disable_overlap_scheduling
        # 由 serve_forever 注入：blocking=True 时应阻塞等待新消息
        self.receive_messages: Callable[[bool], list[BaseBackendMsg]] | None = None
        self._scheduler_stream: torch.cuda.Stream | None = None
        self._engine_stream: torch.cuda.Stream | None = None
        if engine.device.type == "cuda":
            self._engine_stream = getattr(engine, "stream", None)
            if self._engine_stream is None:
                with torch.cuda.device(engine.device):
                    self._engine_stream = torch.cuda.Stream(device=engine.device)
            if self.overlap_enabled:
                with torch.cuda.device(engine.device):
                    self._scheduler_stream = torch.cuda.Stream(device=engine.device)
            else:
                # 关闭重叠时退化为单 stream，行为与阶段 8 一致
                self._scheduler_stream = self._engine_stream
        self._inflight_reqs: set[Req] = set()
        self._inflight_by_uid: dict[int, Req] = {}
        self._deferred_reqs: set[Req] = set()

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
        if req is None:
            # 非 chunk prefill 且刚 launch 完时可能暂时不在两个 manager 里
            req = self._inflight_by_uid.get(uid)
        if req is not None:
            if req in self._inflight_reqs:
                # GPU 仍在执行包含该请求的 batch：延迟到结果处理阶段释放
                self._deferred_reqs.add(req)
            else:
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

    def _poll_messages(self, blocking: bool) -> list[BaseBackendMsg]:
        if self.receive_messages is None:
            return []
        messages = self.receive_messages(blocking)
        for message in messages:
            self.handle_message(message)
        return messages

    def _set_inflight(self, reqs: Iterable[Req]) -> None:
        self._inflight_reqs = set(reqs)
        self._inflight_by_uid = {req.uid: req for req in self._inflight_reqs}

    def _prepare_batch(self, batch: Batch) -> ForwardInput:
        scheduled_at = time.perf_counter()
        # 先按 CUDA Graph 桶补齐 dummy 请求，再只为真实请求分配页
        self.engine.graph_runner.pad_batch(batch)
        self.cache_manager.allocate_paged(batch.reqs)

        # complete_one 之后是否还能继续 decode（在下一轮调度改写 req 状态前冻结）
        continues = [
            (not isinstance(req, ChunkedReq)) and (req.max_device_len > req.device_len + 1)
            for req in batch.reqs
        ]
        device = self.engine.device
        batch.positions = _make_positions(batch, device)
        input_tuple = _make_input_tuple(batch, device)
        write_tuple = _make_write_tuple(batch, device, continues)
        batch.out_loc = self.engine.page_table[input_tuple].to(torch.long)
        self.engine.attn_backend.prepare_metadata(batch)
        sample_args = self.engine.sampler.prepare(batch)
        step_tokens = sum(req.extend_len for req in batch.reqs) if batch.is_prefill else batch.size
        return ForwardInput(
            batch=batch,
            sample_args=sample_args,
            input_tuple=input_tuple,
            write_tuple=write_tuple,
            continues=continues,
            step_tokens=step_tokens,
            scheduled_at=scheduled_at,
        )

    def _schedule_next_batch(self) -> ForwardInput | None:
        batch = self._schedule_batch()
        if batch is None:
            return None
        return self._prepare_batch(batch)

    def _forward(self, forward_input: ForwardInput) -> ForwardOutput:
        batch = forward_input.batch
        input_mapping = forward_input.input_tuple
        two_streams = (
            self._engine_stream is not None
            and self._scheduler_stream is not None
            and self._engine_stream is not self._scheduler_stream
        )
        context = (
            torch.cuda.stream(self._engine_stream)
            if two_streams and self._engine_stream is not None
            else nullcontext()
        )
        with context:
            if two_streams and self._scheduler_stream is not None:
                assert self._engine_stream is not None
                # 等 scheduler stream 上的页表 / 位置 / metadata / H2D 就绪
                self._engine_stream.wait_stream(self._scheduler_stream)
            # input_ids 在 engine stream 上 gather，避免与前一 batch 写 token_pool 竞态
            batch.input_ids = self.token_pool[input_mapping].to(torch.long)
            output = self.engine.forward_batch(batch, forward_input.sample_args)
            # 采样出的 token 写回 token_pool，供下一轮 decode 作为输入
            write_mapping, write_positions = forward_input.write_tuple
            if write_mapping.numel() > 0:
                self.token_pool[write_mapping, write_positions] = output.next_tokens_gpu
            if output.copy_done_event is not None:
                # 事件覆盖写回 kernel：结果处理前同步即可确保 token 与 KV 都完成
                output.copy_done_event.record(torch.cuda.current_stream(self.engine.device))
        # forward 内已对 batch.reqs 调用 complete_one；据此更新 decode 集合
        self.decode_manager.filter_reqs(batch.reqs)
        self._set_inflight(batch.reqs)
        return output

    def overlap_loop(self, last_data: ForwardData | None) -> ForwardData | None:
        """重叠调度的一轮：收消息 -> 准备/launch 下一轮 -> 处理上一轮结果。"""
        blocking = last_data is None and self.is_idle
        if blocking and ENV.CHECK_INTEGRITY:
            self.cache_manager.check_integrity()
        self._poll_messages(blocking=blocking)
        with _stream_context(self._scheduler_stream):
            forward_input = self._schedule_next_batch()
            ongoing: ForwardData | None = None
            if forward_input is not None:
                ongoing = (forward_input, self._forward(forward_input))
            next_inflight = set(forward_input.batch.reqs) if forward_input is not None else set()
            self._process_last_data(last_data, next_inflight_reqs=next_inflight)
        return ongoing

    def normal_loop(self) -> bool:
        """非重叠路径的一轮：收消息后同步跑一个 batch。"""
        blocking = self.is_idle
        if blocking and ENV.CHECK_INTEGRITY:
            self.cache_manager.check_integrity()
        self._poll_messages(blocking=blocking)
        return self.step()

    def step(self) -> bool:
        with _stream_context(self._scheduler_stream):
            forward_input = self._schedule_next_batch()
            if forward_input is None:
                if ENV.CHECK_INTEGRITY and self.is_idle:
                    self.cache_manager.check_integrity()
                return False
            output = self._forward(forward_input)
            self._process_last_data((forward_input, output), next_inflight_reqs=set())
        return True

    def run_until_complete(self) -> None:
        if self.overlap_enabled:
            data: ForwardData | None = None
            while data is not None or not self.is_idle:
                next_data = self.overlap_loop(data)
                if next_data is None and data is None:
                    break
                data = next_data
        else:
            while self.step():
                pass
        if self._deferred_reqs:
            raise RuntimeError("scheduler finished with deferred requests")
        if not self.is_idle:
            raise RuntimeError(
                "scheduler is stuck: pending requests cannot be admitted "
                "(insufficient KV pages or request slots)"
            )
        if ENV.CHECK_INTEGRITY:
            self.cache_manager.check_integrity()

    @property
    def is_idle(self) -> bool:
        return (
            not self.prefill_manager.runnable
            and not self.decode_manager.runnable
            and not self._inflight_reqs
            and not self._deferred_reqs
        )

    # ------------------------------------------------------------------ 结果
    def _process_last_data(
        self,
        last_data: ForwardData | None,
        *,
        next_inflight_reqs: set[Req] | None = None,
    ) -> None:
        if last_data is None:
            return
        if next_inflight_reqs is None:
            next_inflight_reqs = set()
        forward_input, output = last_data
        batch = forward_input.batch
        if output.copy_done_event is not None:
            output.copy_done_event.synchronize()
        now = time.perf_counter()
        tokens = output.next_tokens_cpu.tolist()

        if batch.is_prefill and self.record_prefill_logits:
            logits = output.logits.float().cpu()
            for index, req in enumerate(batch.reqs):
                if isinstance(req, ChunkedReq) or req in self._deferred_reqs:
                    continue
                state = self.states.get(req.uid)
                if state is not None:
                    state.prefill_logits = logits[index]

        replies: list[tuple[int, int, bool, bool]] = []
        finished_usages: list[tuple[int, int, int, int]] = []
        with self.cache_manager.lazy_free_region():
            for index, req in enumerate(batch.reqs):
                if req in self._deferred_reqs:
                    # 已完成 / 已中止请求在本轮只是重叠调度下的投机 batch，安全释放
                    self._deferred_reqs.remove(req)
                    self._free_req(req)
                    continue
                if isinstance(req, ChunkedReq):
                    # 中间 chunk 不采样、不产出 token，也不推进请求状态
                    continue
                state = self.states.get(req.uid)
                if state is None or state.finished:
                    continue
                token = int(tokens[index])
                finished = False
                skip_token = False
                reason = "length"
                if req.output_len == 0:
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
                        finished = True
                        skip_token = True
                        reason = "eos"
                    elif not forward_input.continues[index]:
                        state.output_ids.append(token)
                        state.token_times.append(now)
                        finished = True
                    else:
                        state.output_ids.append(token)
                        state.token_times.append(now)
                        req.append_host(torch.tensor([token], dtype=torch.long))
                replies.append((req.uid, token, finished, skip_token))
                if finished:
                    finished_usages.append(
                        (req.uid, len(state.input_ids), len(state.output_ids), state.cached_tokens)
                    )
                    defer = req in next_inflight_reqs
                    if defer:
                        # 下一轮 batch 仍包含该请求（如 EOS 结果尚未处理），等其执行完再释放
                        self._deferred_reqs.add(req)
                    self._finish(req, state, reason, now, defer_free=defer)
                    if not self.retain_states:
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
        self._set_inflight(next_inflight_reqs)
        self.last_phase = batch.phase
        self.stats.record_step(
            phase=batch.phase,
            batch_size=batch.size,
            num_tokens=forward_input.step_tokens,
            elapsed_ms=(time.perf_counter() - forward_input.scheduled_at) * 1e3,
        )

    def _finish(
        self,
        req: Req,
        state: RequestState,
        reason: str,
        now: float,
        *,
        defer_free: bool = False,
    ) -> None:
        state.stop_reason = reason
        state.finished = True
        state.finished_time = now
        self.stats.record_request_finished()
        self.decode_manager.remove_req(req)
        if not defer_free:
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
                "overlap_scheduling": self.overlap_enabled,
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
