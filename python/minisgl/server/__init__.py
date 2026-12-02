"""OpenAI 兼容服务：CLI、进程启动与 FastAPI 前端。"""

from .args import ServerArgs, parse_args
from .launch import launch_server

__all__ = ["ServerArgs", "launch_server", "parse_args"]
