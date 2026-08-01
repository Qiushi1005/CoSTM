"""Fail-closed runtime and evidence contracts for CoSTM."""

from __future__ import annotations

from dataclasses import dataclass, replace
import os
from pathlib import Path
from typing import Mapping


PROHIBITED_ORION_ROOTS = tuple(
    Path(value)
    for value in os.environ.get("COSTM_PROHIBITED_RUNTIME_ROOTS", "").split(
        os.pathsep
    )
    if value
)


class RuntimeContractError(RuntimeError):
    """Raised when a runtime path or evidence object violates the contract."""


def _resolved(path: Path) -> Path:
    return path.expanduser().resolve(strict=False)


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def assert_clean_runtime_path(path: Path) -> Path:
    """Reject paths that could silently load historical Orion state."""

    resolved = _resolved(path)
    for prohibited in PROHIBITED_ORION_ROOTS:
        prohibited_resolved = _resolved(prohibited)
        if resolved == prohibited_resolved or _is_relative_to(resolved, prohibited_resolved):
            raise RuntimeContractError(f"prohibited historical Orion path: {resolved}")
    return resolved


@dataclass(frozen=True)
class RuntimeLayout:
    costm_root: Path
    vendor_root: Path
    build_root: Path
    staged_root: Path
    library_root: Path
    patch_path: Path

    @classmethod
    def from_costm_root(cls, costm_root: Path) -> "RuntimeLayout":
        root = _resolved(costm_root)
        build_root = root / "build" / "orion_runtime"
        layout = cls(
            costm_root=root,
            vendor_root=root / "third_party" / "orion",
            build_root=build_root,
            staged_root=build_root / "staged",
            library_root=build_root / "lib",
            patch_path=root / "patches" / "orion-v100-runtime.patch",
        )
        for path in (
            layout.costm_root,
            layout.vendor_root,
            layout.build_root,
            layout.staged_root,
            layout.library_root,
            layout.patch_path,
        ):
            assert_clean_runtime_path(path)
        return layout


@dataclass(frozen=True)
class BuildManifest:
    source_commit: str
    patch_sha256: str
    compiler: str
    libraries: Mapping[str, str]
    outputs: Mapping[str, str]
    header_library_version_mismatch: bool


@dataclass(frozen=True)
class OrionCounters:
    enqueue: int
    dequeue: int
    launch: int

    def validate(self) -> tuple[str, ...]:
        errors: list[str] = []
        for name, value in (
            ("enqueue", self.enqueue),
            ("dequeue", self.dequeue),
            ("launch", self.launch),
        ):
            if value <= 0:
                errors.append(f"orion.{name}_zero")
        if self.dequeue > self.enqueue:
            errors.append("orion.dequeue_exceeds_enqueue")
        if self.launch > self.dequeue:
            errors.append("orion.launch_exceeds_dequeue")
        return tuple(errors)


@dataclass(frozen=True)
class ContextCheckpoint:
    name: str
    pid: int
    tid: int
    context_handle: str
    requested_sm: int
    actual_sm: int


@dataclass(frozen=True)
class LaneAttestation:
    lane_id: str
    requested_sm: int
    actual_sm: int
    checkpoints: tuple[ContextCheckpoint, ...]
    counters: OrionCounters
    process_create_count_after_startup: int
    context_create_count_after_startup: int
    model_create_count_after_startup: int
    loaded_libraries: tuple[Path, ...]

    def with_counters(self, counters: OrionCounters) -> "LaneAttestation":
        return replace(self, counters=counters)

    def with_checkpoints(
        self, checkpoints: tuple[ContextCheckpoint, ...]
    ) -> "LaneAttestation":
        return replace(self, checkpoints=checkpoints)

    def validate(self) -> tuple[str, ...]:
        errors: list[str] = []
        if not self.lane_id:
            errors.append("lane.id_missing")
        if self.requested_sm <= 0:
            errors.append("lane.requested_sm_invalid")
        if self.actual_sm != self.requested_sm:
            errors.append("lane.actual_sm_mismatch")
        if not self.checkpoints:
            errors.append("checkpoint.missing")

        context_handles: set[str] = set()
        pids: set[int] = set()
        for checkpoint in self.checkpoints:
            if checkpoint.requested_sm != self.requested_sm:
                errors.append(f"checkpoint.requested_sm_mismatch:{checkpoint.name}")
            if checkpoint.actual_sm != self.requested_sm:
                errors.append(f"checkpoint.actual_sm_mismatch:{checkpoint.name}")
            if not checkpoint.context_handle or checkpoint.context_handle in {"0", "0x0"}:
                errors.append(f"checkpoint.context_missing:{checkpoint.name}")
            else:
                context_handles.add(checkpoint.context_handle)
            if checkpoint.pid <= 0 or checkpoint.tid <= 0:
                errors.append(f"checkpoint.identity_invalid:{checkpoint.name}")
            pids.add(checkpoint.pid)
        if len(context_handles) > 1:
            errors.append("checkpoint.context_drift")
        if len(pids) > 1:
            errors.append("checkpoint.process_drift")

        errors.extend(self.counters.validate())
        for kind, value in (
            ("process", self.process_create_count_after_startup),
            ("context", self.context_create_count_after_startup),
            ("model", self.model_create_count_after_startup),
        ):
            if value != 0:
                errors.append(f"creation.{kind}_after_startup")

        if not self.loaded_libraries:
            errors.append("library.missing")
        for library in self.loaded_libraries:
            try:
                assert_clean_runtime_path(library)
            except RuntimeContractError:
                errors.append("library.prohibited_path")
        return tuple(dict.fromkeys(errors))
