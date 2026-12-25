"""服务端 CLI 参数与 ZMQ 地址（由 PID 派生，避免多实例冲突）。"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field

import torch

_ZMQ_PREFIX = "ipc:///tmp/minisgl"


def _pid_suffix() -> str:
    return f".pid={os.getpid()}"


def _parse_cuda_graph_max_bs(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid --cuda-graph-max-bs: {text!r}") from exc
    if value < 0:
        raise argparse.ArgumentTypeError("--cuda-graph-max-bs must be >= 0")
    return value


def _parse_cuda_graph_bs(text: str) -> tuple[int, ...]:
    parts = [part.strip() for part in text.split(",") if part.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("--cuda-graph-bs must not be empty")
    try:
        values = [int(part) for part in parts]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid --cuda-graph-bs: {text!r}") from exc
    if any(value < 1 for value in values):
        raise argparse.ArgumentTypeError("--cuda-graph-bs values must be >= 1")
    return tuple(sorted(set(values)))


@dataclass(frozen=True)
class ServerArgs:
    model_path: str = ""
    model_source: str = "modelscope"
    dtype: str = "bfloat16"
    device: str = "cuda"

    max_running_req: int = 256
    page_size: int = 1
    memory_ratio: float = 0.9
    max_seq_len_override: int | None = None
    num_page_override: int | None = None
    attention_backend: str = "torch"
    max_extend_tokens: int = 8192
    cache_type: str = "naive"
    sched_policy: str = "prefill_first"
    cuda_graph_max_bs: int | None = 0
    cuda_graph_bs: tuple[int, ...] | None = None
    disable_overlap_scheduling: bool = False

    server_host: str = "127.0.0.1"
    server_port: int = 1919
    num_tokenizer: int = 0
    silent_output: bool = False
    log_level: str = "INFO"
    startup_timeout: float = 600.0
    stats_interval: float = 0.2

    _unique_suffix: str = field(default_factory=_pid_suffix)

    def __post_init__(self) -> None:
        if self.cuda_graph_max_bs is not None and self.cuda_graph_max_bs < 0:
            raise ValueError("cuda_graph_max_bs must be >= 0")
        if self.cuda_graph_bs is not None and any(size < 1 for size in self.cuda_graph_bs):
            raise ValueError("cuda_graph_bs values must be >= 1")

    # ---------------------------------------------------------------- ZMQ 地址
    @property
    def share_tokenizer(self) -> bool:
        """未单独启动 tokenizer 进程时，detokenizer 进程同时承担 tokenize。"""
        return self.num_tokenizer == 0

    @property
    def zmq_backend_addr(self) -> str:
        return f"{_ZMQ_PREFIX}_0{self._unique_suffix}"

    @property
    def zmq_detokenizer_addr(self) -> str:
        return f"{_ZMQ_PREFIX}_1{self._unique_suffix}"

    @property
    def zmq_frontend_addr(self) -> str:
        return f"{_ZMQ_PREFIX}_3{self._unique_suffix}"

    @property
    def zmq_stats_addr(self) -> str:
        return f"{_ZMQ_PREFIX}_5{self._unique_suffix}"

    @property
    def zmq_tokenizer_addr(self) -> str:
        # 共享模式下 frontend 与 scheduler 都直接写 detokenizer 的地址
        if self.share_tokenizer:
            return self.zmq_detokenizer_addr
        return f"{_ZMQ_PREFIX}_4{self._unique_suffix}"

    @property
    def tokenizer_create_addr(self) -> bool:
        """共享模式下由 tokenizer 进程 bind；否则 frontend/scheduler 各自 bind。"""
        return self.share_tokenizer

    @property
    def frontend_create_tokenizer_link(self) -> bool:
        return not self.share_tokenizer

    @property
    def backend_create_detokenizer_link(self) -> bool:
        return not self.share_tokenizer

    # ---------------------------------------------------------------- 训练参数
    def torch_dtype(self) -> torch.dtype:
        # auto 对当前目标模型（bf16）等价于 bfloat16
        mapping = {
            "auto": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        return mapping[self.dtype]


def parse_args(argv: list[str] | None = None, run_shell: bool = False) -> tuple[ServerArgs, bool]:
    from minisgl.attention import validate_attn_backend

    parser = argparse.ArgumentParser(description="mini-sglang OpenAI-compatible server")
    parser.add_argument("--model-path", "--model", dest="model_path", required=True)
    parser.add_argument(
        "--model-source", choices=("modelscope", "huggingface"), default="modelscope"
    )
    parser.add_argument(
        "--dtype", choices=("auto", "bfloat16", "float16", "float32"), default="bfloat16"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-running-requests", type=int, default=256)
    parser.add_argument("--page-size", type=int, default=1)
    parser.add_argument("--memory-ratio", type=float, default=0.9)
    parser.add_argument("--max-seq-len-override", type=int, default=None)
    parser.add_argument("--num-pages", type=int, default=None)
    parser.add_argument(
        "--attention-backend",
        "--attn",
        dest="attention_backend",
        type=validate_attn_backend,
        default="torch",
        help="attn backend: torch / fa / fi / auto，或 'prefill,decode' 混合（如 fa,fi）",
    )
    parser.add_argument(
        "--max-extend-length",
        "--max-prefill-length",
        dest="max_extend_tokens",
        type=int,
        default=8192,
    )
    parser.add_argument("--cache-type", choices=("naive", "radix"), default="naive")
    parser.add_argument(
        "--sched-policy",
        choices=("prefill_first", "decode_first", "interleave"),
        default="prefill_first",
    )
    parser.add_argument(
        "--cuda-graph-max-bs",
        type=_parse_cuda_graph_max_bs,
        default=0,
        help="CUDA Graph 最大捕获 batch size；0 关闭，显式指定时按 [1,2,4]+8 步长分桶",
    )
    parser.add_argument(
        "--cuda-graph-bs",
        type=_parse_cuda_graph_bs,
        default=None,
        help="显式指定 CUDA Graph 捕获 batch size 列表（逗号分隔，优先于 --cuda-graph-max-bs）",
    )
    parser.add_argument(
        "--disable-overlap-scheduling",
        action="store_true",
        help="关闭重叠调度（默认开启；也可用 MINISGL_DISABLE_OVERLAP_SCHEDULING=1）",
    )
    parser.add_argument("--host", dest="server_host", default="127.0.0.1")
    parser.add_argument("--port", dest="server_port", type=int, default=1919)
    parser.add_argument("--num-tokenizer", type=int, default=0)
    parser.add_argument("--silent-output", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--startup-timeout", type=float, default=600.0)
    parser.add_argument(
        "--stats-interval",
        type=float,
        default=0.2,
        help="调度器 stats 广播间隔（秒），<=0 关闭 /stats 与 /metrics",
    )
    parser.add_argument("--shell", action="store_true", help="启动交互式 shell 而不是 HTTP 服务")
    parsed = parser.parse_args(argv)

    args = ServerArgs(
        model_path=parsed.model_path,
        model_source=parsed.model_source,
        dtype=parsed.dtype,
        device=parsed.device,
        max_running_req=parsed.max_running_requests,
        page_size=parsed.page_size,
        memory_ratio=parsed.memory_ratio,
        max_seq_len_override=parsed.max_seq_len_override,
        num_page_override=parsed.num_pages,
        attention_backend=parsed.attention_backend,
        max_extend_tokens=parsed.max_extend_tokens,
        cache_type=parsed.cache_type,
        sched_policy=parsed.sched_policy,
        cuda_graph_max_bs=parsed.cuda_graph_max_bs,
        cuda_graph_bs=parsed.cuda_graph_bs,
        disable_overlap_scheduling=parsed.disable_overlap_scheduling,
        server_host=parsed.server_host,
        server_port=parsed.server_port,
        num_tokenizer=parsed.num_tokenizer,
        silent_output=parsed.silent_output,
        log_level=parsed.log_level,
        startup_timeout=parsed.startup_timeout,
        stats_interval=parsed.stats_interval,
    )
    return args, run_shell or parsed.shell
