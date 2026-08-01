"""Recoverable one-daemon-per-physical-GPU MPS lifecycle."""

from __future__ import annotations

import os
from pathlib import Path
import secrets
import shutil
import subprocess
from typing import Mapping


class OnlineMpsError(RuntimeError):
    """Raised when an isolated online MPS daemon cannot be controlled."""


class IsolatedMpsDaemon:
    def __init__(self, physical_device: int, evidence_directory: Path) -> None:
        token = secrets.token_hex(6)
        self.physical_device = physical_device
        self.root = Path("/tmp") / f"costm_online_mps_{os.getpid()}_{physical_device}_{token}"
        self.pipe = self.root / "pipe"
        self.log = self.root / "log"
        self.evidence_directory = evidence_directory
        self.started = False

    @property
    def daemon_environment(self) -> Mapping[str, str]:
        return {
            "CUDA_VISIBLE_DEVICES": str(self.physical_device),
            "CUDA_MPS_PIPE_DIRECTORY": os.fspath(self.pipe),
            "CUDA_MPS_LOG_DIRECTORY": os.fspath(self.log),
        }

    @property
    def worker_environment(self) -> Mapping[str, str]:
        return {
            "CUDA_VISIBLE_DEVICES": "0",
            "CUDA_MPS_PIPE_DIRECTORY": os.fspath(self.pipe),
            "CUDA_MPS_LOG_DIRECTORY": os.fspath(self.log),
        }

    def _safe_root(self) -> bool:
        return (
            self.root.parent == Path("/tmp")
            and self.root.name.startswith(f"costm_online_mps_{os.getpid()}_")
        )

    def _control(self, input_text: str | None = None) -> subprocess.CompletedProcess[str]:
        environment = dict(os.environ)
        environment.update(self.daemon_environment)
        command = ["nvidia-cuda-mps-control"]
        if input_text is None:
            command.append("-d")
        return subprocess.run(
            command,
            input=input_text,
            capture_output=True,
            check=False,
            env=environment,
            text=True,
            timeout=30.0,
        )

    def start(self) -> None:
        if not self._safe_root():
            raise OnlineMpsError(f"unsafe online MPS root: {self.root}")
        self.pipe.mkdir(parents=True, exist_ok=False)
        self.log.mkdir()
        self.evidence_directory.mkdir(parents=True, exist_ok=False)
        completed = self._control()
        (self.evidence_directory / "start.stdout.txt").write_text(
            completed.stdout, encoding="utf-8"
        )
        (self.evidence_directory / "start.stderr.txt").write_text(
            completed.stderr, encoding="utf-8"
        )
        if completed.returncode != 0:
            self._cleanup_root()
            raise OnlineMpsError(
                f"MPS startup failed for physical CUDA device {self.physical_device}"
            )
        self.started = True

    def stop(self) -> None:
        failure: OnlineMpsError | None = None
        if self.started:
            try:
                completed = self._control("quit\n")
                (self.evidence_directory / "stop.stdout.txt").write_text(
                    completed.stdout, encoding="utf-8"
                )
                (self.evidence_directory / "stop.stderr.txt").write_text(
                    completed.stderr, encoding="utf-8"
                )
                if completed.returncode != 0:
                    failure = OnlineMpsError(
                        f"MPS shutdown failed for physical CUDA device {self.physical_device}"
                    )
            except (OSError, subprocess.SubprocessError) as error:
                failure = OnlineMpsError(f"MPS shutdown failed: {error}")
        self.started = False
        if self.log.is_dir() and self.evidence_directory.is_dir():
            shutil.copytree(
                self.log,
                self.evidence_directory / "daemon_logs",
                dirs_exist_ok=True,
            )
        self._cleanup_root()
        if failure is not None:
            raise failure

    def _cleanup_root(self) -> None:
        if self.root.is_dir() and self._safe_root():
            shutil.rmtree(self.root)


__all__ = ("IsolatedMpsDaemon", "OnlineMpsError")
