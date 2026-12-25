"""minisgl 服务进程管理（P3）：构造命令、启动、健康检查与优雅退出。"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence

SERVER_ARG_FLAGS: dict[str, str] = {
    "model": "--model",
    "model_source": "--model-source",
    "dtype": "--dtype",
    "device": "--device",
    "max_running_requests": "--max-running-requests",
    "max_running_req": "--max-running-requests",
    "page_size": "--page-size",
    "memory_ratio": "--memory-ratio",
    "max_seq_len": "--max-seq-len-override",
    "max_seq_len_override": "--max-seq-len-override",
    "num_pages": "--num-pages",
    "attention_backend": "--attention-backend",
    "attn": "--attention-backend",
    "max_extend_tokens": "--max-extend-length",
    "max_prefill_length": "--max-prefill-length",
    "cache_type": "--cache-type",
    "sched_policy": "--sched-policy",
    "scheduler_policy": "--sched-policy",
    "cuda_graph_max_bs": "--cuda-graph-max-bs",
    "cuda_graph_bs": "--cuda-graph-bs",
    "disable_overlap_scheduling": "--disable-overlap-scheduling",
    "host": "--host",
    "port": "--port",
    "num_tokenizer": "--num-tokenizer",
    "silent_output": "--silent-output",
    "log_level": "--log-level",
    "startup_timeout": "--startup-timeout",
    "stats_interval": "--stats-interval",
}


def build_server_command(
    config: Mapping[str, Any],
    *,
    python_executable: str | None = None,
) -> list[str]:
    cmd = [python_executable or sys.executable, "-m", "minisgl"]
    for key, value in config.items():
        if value is None:
            continue
        flag = SERVER_ARG_FLAGS.get(key)
        if flag is None:
            raise KeyError(f"unknown server config key: {key!r}")
        if isinstance(value, bool):
            if value:
                cmd.append(flag)
        elif isinstance(value, (list, tuple)):
            if key == "cuda_graph_bs":
                cmd.extend([flag, ",".join(str(item) for item in value)])
            else:
                for item in value:
                    cmd.extend([flag, str(item)])
        else:
            cmd.extend([flag, str(value)])
    return cmd


def base_url_from_config(config: Mapping[str, Any]) -> str:
    host = str(config.get("host", "127.0.0.1"))
    port = int(config.get("port", 1919))
    return f"http://{host}:{port}"


def fetch_engine_info(
    base_url: str,
    *,
    attempts: int = 1,
    timeout_s: float = 1.0,
    delay_s: float = 0.1,
) -> dict[str, Any] | None:
    url = base_url.rstrip("/") + "/api/engine"
    for attempt in range(max(attempts, 1)):
        try:
            with urllib.request.urlopen(url, timeout=timeout_s) as response:
                if response.status == 200:
                    data = json.loads(response.read().decode("utf-8"))
                    if (
                        isinstance(data, dict)
                        and data.get("available", True)
                        and data.get("engine")
                    ):
                        return data
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
        except Exception:
            pass
        if attempt + 1 < attempts:
            time.sleep(delay_s)
    return None


def check_health(base_url: str, *, health_path: str = "/v1", timeout_s: float = 1.0) -> bool:
    url = base_url.rstrip("/") + health_path
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            if resp.status != 200:
                return False
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return False
    if isinstance(data, dict) and "status" in data:
        return bool(data["status"] == "ok")
    return True


class ServerController:
    def __init__(
        self,
        command: Sequence[str],
        *,
        base_url: str,
        log_path: str | Path | None = None,
        startup_timeout: float = 600.0,
        health_path: str = "/v1",
        startup_poll_s: float = 0.2,
    ) -> None:
        self.command = list(command)
        self.base_url = base_url
        self.log_path = Path(log_path) if log_path is not None else None
        self.startup_timeout = startup_timeout
        self.health_path = health_path
        self.startup_poll_s = startup_poll_s
        self.process: subprocess.Popen[bytes] | None = None
        self._log_file: Any = None

    def start(self) -> None:
        if self.process is not None:
            return
        stdout: Any = subprocess.DEVNULL
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_file = open(self.log_path, "wb")
            stdout = self._log_file
        self.process = subprocess.Popen(
            self.command,
            stdout=stdout,
            stderr=subprocess.STDOUT,
            start_new_session=(os.name == "posix"),
        )

    def log_tail(self, max_chars: int = 2000) -> str:
        if self.log_path is None or not self.log_path.exists():
            return ""
        text = self.log_path.read_text(encoding="utf-8", errors="ignore")
        return text[-max_chars:]

    def wait_ready(self) -> None:
        if self.process is None:
            raise RuntimeError("server has not been started")
        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            returncode = self.process.poll()
            if returncode is not None:
                tail = self.log_tail()
                self.stop()
                raise RuntimeError(
                    f"server exited before ready (code={returncode}): {self.base_url}\n{tail}"
                )
            if check_health(self.base_url, health_path=self.health_path):
                return
            time.sleep(self.startup_poll_s)
        self.stop()
        raise TimeoutError(f"server not ready within {self.startup_timeout}s: {self.base_url}")

    def _signal(self, sig: int) -> None:
        proc = self.process
        if proc is None or proc.poll() is not None:
            return
        if os.name == "posix":
            try:
                os.killpg(proc.pid, sig)
                return
            except Exception:
                pass
        try:
            proc.send_signal(sig)
        except Exception:
            pass

    def stop(self, timeout: float = 15.0) -> None:
        proc = self.process
        if proc is not None:
            if proc.poll() is None:
                self._signal(signal.SIGINT)
                try:
                    proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    self._signal(signal.SIGTERM)
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        self._signal(signal.SIGKILL)
                        try:
                            proc.wait(timeout=5.0)
                        except subprocess.TimeoutExpired:
                            pass
            self.process = None
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None

    def __enter__(self) -> ServerController:
        self.start()
        try:
            self.wait_ready()
        except Exception:
            self.stop()
            raise
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()
