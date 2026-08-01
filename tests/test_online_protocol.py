from __future__ import annotations

import socket
import struct
from pathlib import Path
import tempfile
import unittest

from costm.online.protocol import (
    MAXIMUM_FRAME_BYTES,
    OnlineProtocolError,
    SequenceTracker,
    nanoseconds,
    receive_frame,
    send_frame,
)
from costm.online.worker import NativeOnlineWorker, NativeWorkerSpec


class OnlineProtocolTests(unittest.TestCase):
    def test_length_prefixed_json_round_trips(self) -> None:
        left, right = socket.socketpair()
        try:
            document = {
                "schema_version": 2,
                "type": "submit_batch",
                "sequence": 1,
                "logical_request_ids": ["r0", "r1"],
            }
            send_frame(left, document)
            self.assertEqual(receive_frame(right), document)
        finally:
            left.close()
            right.close()

    def test_rejects_oversized_frame_before_payload_read(self) -> None:
        left, right = socket.socketpair()
        try:
            left.sendall(struct.pack("!I", MAXIMUM_FRAME_BYTES + 1))
            with self.assertRaisesRegex(OnlineProtocolError, "length"):
                receive_frame(right)
        finally:
            left.close()
            right.close()

    def test_sequence_and_nanosecond_strings_are_exact(self) -> None:
        tracker = SequenceTracker()
        self.assertEqual(tracker.accept(1), 1)
        with self.assertRaisesRegex(OnlineProtocolError, "expected 2"):
            tracker.accept(3)
        self.assertEqual(nanoseconds("987654321012345678", "finish_ns"), 987654321012345678)
        with self.assertRaisesRegex(OnlineProtocolError, "decimal"):
            nanoseconds(987654321012345678, "finish_ns")

    def test_worker_coalesces_state_without_delaying_business_events(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            binary = Path(temporary) / "worker"
            binary.write_bytes(b"stub")
            worker = NativeOnlineWorker(
                binary,
                "session",
                NativeWorkerSpec(
                    worker_id="server0",
                    device=0,
                    mode="adaptive",
                    models=(),
                    max_batches=1,
                    audit_directory=Path(temporary) / "audit",
                ),
                Path(temporary) / "logs",
            )
            worker._enqueue_event({"type": "state", "generated_ns": "1"})
            worker._enqueue_event({"type": "state", "generated_ns": "2"})
            worker._enqueue_event({"type": "batch_completed", "batch_id": "b0"})
            state = worker.poll_event()
            completed = worker.poll_event()
        self.assertEqual(state, {"type": "state", "generated_ns": "2"})
        self.assertEqual(completed, {"type": "batch_completed", "batch_id": "b0"})

    def test_batch_submission_carries_exact_deadline_and_service_quotes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            binary = Path(temporary) / "worker"
            binary.write_bytes(b"stub")
            worker = NativeOnlineWorker(
                binary,
                "session",
                NativeWorkerSpec(
                    worker_id="server0",
                    device=0,
                    mode="adaptive",
                    models=(),
                    max_batches=1,
                    audit_directory=Path(temporary) / "audit",
                ),
                Path(temporary) / "logs",
            )
            left, right = socket.socketpair()
            worker._socket = left
            try:
                worker.submit_batch(
                    batch_id="batch0",
                    native_request_id=7,
                    model_id="resnet50_bs4",
                    logical_request_ids=("request0",),
                    requested_sm=64,
                    absolute_deadline_ns=987654321012345678,
                    predicted_service_us=5100.5,
                    unrestricted_service_us=4560.25,
                )
                document = receive_frame(right)
            finally:
                left.close()
                right.close()
                worker._socket = None
        self.assertEqual(document["schema_version"], 2)
        self.assertEqual(document["absolute_deadline_ns"], "987654321012345678")
        self.assertEqual(document["predicted_service_us"], 5100.5)
        self.assertEqual(document["unrestricted_service_us"], 4560.25)


if __name__ == "__main__":
    unittest.main()
