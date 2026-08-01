"""In-process activation gates for continuous prebuilt Orion lanes."""

from __future__ import annotations

import threading
from typing import Mapping


class PhaseControlError(RuntimeError):
    """Raised when a phase activation is invalid or duplicated."""


_CONDITION = threading.Condition()
_ACTIVATIONS: dict[str, dict[str, object]] = {}


def activate(command: Mapping[str, object]) -> dict[str, object]:
    phase = command.get("phase")
    epoch_ns = command.get("epoch_ns")
    start_ns = command.get("phase_start_ns")
    end_ns = command.get("phase_end_ns")
    if not isinstance(phase, str) or not phase:
        raise PhaseControlError("activation phase must be non-empty")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in (epoch_ns, start_ns, end_ns)):
        raise PhaseControlError("activation timestamps must be integers")
    assert isinstance(epoch_ns, int) and isinstance(start_ns, int) and isinstance(end_ns, int)
    if not epoch_ns <= start_ns < end_ns:
        raise PhaseControlError("activation timestamps are not ordered")
    activation = {
        "phase": phase,
        "epoch_ns": epoch_ns,
        "phase_start_ns": start_ns,
        "phase_end_ns": end_ns,
    }
    with _CONDITION:
        if phase in _ACTIVATIONS:
            raise PhaseControlError(f"phase already activated: {phase}")
        _ACTIVATIONS[phase] = activation
        _CONDITION.notify_all()
    return activation


def wait(phase: str) -> dict[str, object]:
    with _CONDITION:
        while phase not in _ACTIVATIONS:
            _CONDITION.wait()
        return dict(_ACTIVATIONS[phase])


def reset() -> None:
    with _CONDITION:
        _ACTIVATIONS.clear()
        _CONDITION.notify_all()
