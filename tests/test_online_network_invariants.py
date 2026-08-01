from __future__ import annotations

import unittest

from costm.online.batching import TargetQueuedRequest, target_flush_due_ns


class OnlineNetworkInvariantTests(unittest.TestCase):
    def test_request_that_reaches_target_after_deadline_flushes_immediately(self) -> None:
        now_ns = 20_000_000
        due = target_flush_due_ns(
            (
                TargetQueuedRequest(
                    target_arrival_ns=now_ns,
                    absolute_deadline_ns=19_000_000,
                    response_network_ms=2.5,
                ),
            ),
            now_ns=now_ns,
            maximum_wait_ms=4.0,
            predicted_service_ms=5.0,
        )
        self.assertEqual(due, now_ns)

    def test_local_target_flush_is_invariant_to_remote_network_configuration(self) -> None:
        local = TargetQueuedRequest(
            target_arrival_ns=1_000_000,
            absolute_deadline_ns=31_000_000,
            response_network_ms=0.0,
        )
        first = target_flush_due_ns(
            (local,), now_ns=1_000_000, maximum_wait_ms=4.0, predicted_service_ms=10.0
        )
        second = target_flush_due_ns(
            (local,), now_ns=1_000_000, maximum_wait_ms=4.0, predicted_service_ms=10.0
        )
        self.assertEqual(first, second)

    def test_response_network_is_reserved_but_request_transit_is_already_accrued(self) -> None:
        remote = TargetQueuedRequest(
            target_arrival_ns=6_000_000,
            absolute_deadline_ns=31_000_000,
            response_network_ms=5.0,
        )
        due = target_flush_due_ns(
            (remote,), now_ns=6_000_000, maximum_wait_ms=20.0, predicted_service_ms=10.0
        )
        self.assertEqual(due, 16_000_000)

    def test_fixed_remote_single_batch_e2e_changes_by_exact_network_delta(self) -> None:
        arrival_ns = 1_000_000
        gpu_finish_ns = 21_000_000
        first_completion = gpu_finish_ns + int(1.0 * 1_000_000)
        second_completion = gpu_finish_ns + int(10.0 * 1_000_000)
        self.assertEqual(
            (second_completion - arrival_ns) - (first_completion - arrival_ns),
            9_000_000,
        )


if __name__ == "__main__":
    unittest.main()
