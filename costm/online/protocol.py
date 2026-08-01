"""Versioned length-prefixed JSON protocol for online native workers."""

from __future__ import annotations

from dataclasses import dataclass
import json
import socket
import struct
from typing import Mapping


PROTOCOL_VERSION = 2
MAXIMUM_FRAME_BYTES = 4 * 1024 * 1024


class OnlineProtocolError(RuntimeError):
    """Raised when an online worker violates framing or message identity."""


def _read_exact(connection: socket.socket, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = connection.recv(remaining)
        if not chunk:
            raise OnlineProtocolError("online worker socket disconnected")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def send_frame(connection: socket.socket, document: Mapping[str, object]) -> None:
    try:
        payload = json.dumps(
            document,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise OnlineProtocolError(f"online message is not JSON-safe: {error}") from error
    if not payload or len(payload) > MAXIMUM_FRAME_BYTES:
        raise OnlineProtocolError("online frame length is invalid")
    connection.sendall(struct.pack("!I", len(payload)) + payload)


def receive_frame(connection: socket.socket) -> dict[str, object]:
    (size,) = struct.unpack("!I", _read_exact(connection, 4))
    if size <= 0 or size > MAXIMUM_FRAME_BYTES:
        raise OnlineProtocolError("online frame length is invalid")
    try:
        value = json.loads(_read_exact(connection, size))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise OnlineProtocolError(f"online frame is not valid JSON: {error}") from error
    if not isinstance(value, dict):
        raise OnlineProtocolError("online message root must be an object")
    return value


def nanoseconds(value: object, field: str) -> int:
    if not isinstance(value, str) or not value.isdecimal():
        raise OnlineProtocolError(f"{field} must be a decimal nanosecond string")
    selected = int(value)
    if selected < 0 or selected >= 2**64:
        raise OnlineProtocolError(f"{field} is outside uint64")
    return selected


@dataclass
class SequenceTracker:
    expected: int = 1

    def accept(self, value: object, field: str = "sequence") -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value != self.expected:
            raise OnlineProtocolError(
                f"{field} is not monotonic: expected {self.expected}, got {value!r}"
            )
        self.expected += 1
        return value


def validate_event_envelope(
    document: Mapping[str, object],
    *,
    session_id: str,
    worker_id: str,
    sequence: SequenceTracker,
) -> str:
    if document.get("schema_version") != PROTOCOL_VERSION:
        raise OnlineProtocolError("online protocol version differs")
    if document.get("session_id") != session_id or document.get("worker_id") != worker_id:
        raise OnlineProtocolError("online event identity differs")
    sequence.accept(document.get("event_sequence"), "event_sequence")
    event_type = document.get("type")
    if not isinstance(event_type, str) or not event_type:
        raise OnlineProtocolError("online event type is invalid")
    return event_type


__all__ = (
    "MAXIMUM_FRAME_BYTES",
    "PROTOCOL_VERSION",
    "OnlineProtocolError",
    "SequenceTracker",
    "nanoseconds",
    "receive_frame",
    "send_frame",
    "validate_event_envelope",
)
