"""启动 API、Tokenizer/Detokenizer 与 Scheduler 多进程。"""

from __future__ import annotations

import multiprocessing as mp
import os
import signal
import sys
import threading
import traceback
from typing import Any

from minisgl.utils import init_logger, set_log_level

from .args import ServerArgs, parse_args


def _run_scheduler(args: ServerArgs, ack_queue: mp.Queue) -> None:
    import torch

    from minisgl.llm import LLM
    from minisgl.scheduler.io import SchedulerIO, serve_forever
    from minisgl.utils import ZmqPubQueue

    logger = init_logger(__name__, "scheduler")
    set_log_level("WARNING" if args.silent_output else args.log_level)
    try:
        with torch.inference_mode():
            llm = LLM(
                model_path=args.model_path,
                device=args.device,
                dtype=args.torch_dtype(),
                model_source=args.model_source,
                page_size=args.page_size,
                max_running_req=args.max_running_req,
                num_pages=args.num_page_override,
                max_seq_len=args.max_seq_len_override,
                max_extend_tokens=args.max_extend_tokens,
                memory_ratio=args.memory_ratio,
                cache_type=args.cache_type,
                attention_backend=args.attention_backend,
                sched_policy=args.sched_policy,
                retain_states=False,
                cuda_graph_max_bs=args.cuda_graph_max_bs,
                cuda_graph_bs=args.cuda_graph_bs,
                disable_overlap_scheduling=args.disable_overlap_scheduling,
            )
            io = SchedulerIO(
                args.zmq_backend_addr,
                args.zmq_detokenizer_addr,
                create_detokenizer=args.backend_create_detokenizer_link,
            )
            stats_pub = (
                ZmqPubQueue(args.zmq_stats_addr, create=True, encoder=lambda x: x)
                if args.stats_interval > 0
                else None
            )
            llm.scheduler.result_sink = io.send_result
            llm.scheduler.usage_sink = io.record_usage
            ack_queue.put("Scheduler is ready")
            try:
                serve_forever(
                    llm.scheduler,
                    io,
                    stats_publisher=stats_pub,
                    stats_interval_s=args.stats_interval,
                )
            except KeyboardInterrupt:
                logger.info("Scheduler exiting")
            finally:
                io.close()
                if stats_pub is not None:
                    stats_pub.stop()
                if llm.scheduler.is_idle:
                    llm.scheduler.check_integrity()
                if torch.cuda.is_available() and args.device.startswith("cuda"):
                    torch.cuda.synchronize(torch.device(args.device))
    except Exception:
        ack_queue.put(f"Scheduler failed:\n{traceback.format_exc()}")
        raise


def _run_tokenizer(kwargs: dict[str, Any]) -> None:
    from minisgl.tokenizer import tokenize_worker

    tokenize_worker(**kwargs)


def _start_processes(args: ServerArgs, ack_queue: mp.Queue) -> list[mp.Process]:
    procs: list[mp.Process] = []
    procs.append(
        mp.Process(
            target=_run_scheduler,
            args=(args, ack_queue),
            name="minisgl-scheduler",
        )
    )

    common = {
        "tokenizer_path": args.model_path,
        "backend_addr": args.zmq_backend_addr,
        "frontend_addr": args.zmq_frontend_addr,
        "model_source": args.model_source,
        "ack_queue": ack_queue,
    }
    # detokenizer 进程：共享模式下同时接收 tokenize 消息
    procs.append(
        mp.Process(
            target=_run_tokenizer,
            kwargs={
                "kwargs": {
                    **common,
                    "addr": args.zmq_detokenizer_addr,
                    "create": args.tokenizer_create_addr,
                    "tokenizer_id": args.num_tokenizer,
                }
            },
            name="minisgl-detokenizer",
        )
    )
    for index in range(args.num_tokenizer):
        procs.append(
            mp.Process(
                target=_run_tokenizer,
                kwargs={
                    "kwargs": {
                        **common,
                        "addr": args.zmq_tokenizer_addr,
                        "create": False,
                        "tokenizer_id": index,
                    }
                },
                name=f"minisgl-tokenizer-{index}",
            )
        )

    for proc in procs:
        proc.start()
    return procs


def _wait_for_ready(procs: list[mp.Process], ack_queue: mp.Queue, timeout: float) -> None:
    logger = init_logger(__name__, "initializer")
    for _ in range(len(procs)):
        try:
            message = ack_queue.get(timeout=timeout)
        except Exception as exc:
            raise RuntimeError(f"workers failed to start within {timeout}s") from exc
        logger.info(message)
        if "failed" in str(message).lower():
            raise RuntimeError(f"worker startup failed: {message}")


def _start_watchdog(procs: list[mp.Process], stop_event: threading.Event) -> None:
    """任一 worker 意外退出时触发 SIGINT，避免 API 进程永久挂起。"""
    logger = init_logger(__name__, "initializer")

    def run() -> None:
        while not stop_event.wait(1.0):
            for proc in procs:
                if proc.is_alive() or proc.exitcode == 0:
                    continue
                logger.error("worker %s exited unexpectedly (code=%s)", proc.name, proc.exitcode)
                os.kill(os.getpid(), signal.SIGINT)
                return

    threading.Thread(target=run, name="minisgl-watchdog", daemon=True).start()


def _stop_processes(procs: list[mp.Process]) -> None:
    logger = init_logger(__name__, "initializer")
    for proc in procs:
        proc.join(timeout=15)
    for proc in procs:
        if proc.is_alive():
            logger.warning("terminating %s", proc.name)
            proc.terminate()
    for proc in procs:
        proc.join(timeout=5)


def launch_server(run_shell: bool = False) -> None:
    from .api_server import run_api_server

    args, run_shell = parse_args(sys.argv[1:], run_shell)
    logger = init_logger(__name__, "initializer")
    set_log_level(args.log_level)
    # spawn 子进程继承环境变量，避免 tokenizer worker 在 silent 模式下仍打 INFO
    os.environ["MINISGL_LOG_LEVEL"] = "WARNING" if args.silent_output else args.log_level

    mp.set_start_method("spawn", force=True)
    ack_queue: mp.Queue = mp.Queue()
    procs: list[mp.Process] = []
    stop_event = threading.Event()

    def start_backend() -> None:
        procs.extend(_start_processes(args, ack_queue))
        _wait_for_ready(procs, ack_queue, args.startup_timeout)
        _start_watchdog(procs, stop_event)

    try:
        run_api_server(args, start_backend, run_shell)
    finally:
        stop_event.set()
        _stop_processes(procs)
        ack_queue.close()
        logger.info("All worker processes stopped")


if __name__ == "__main__":
    launch_server()
