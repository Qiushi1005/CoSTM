from __future__ import annotations

from pathlib import Path
import sys
import unittest


COSTM_ROOT = Path(__file__).resolve().parents[1]
if str(COSTM_ROOT) not in sys.path:
    sys.path.insert(0, str(COSTM_ROOT))

from costm.experiments.metrics import (  # noqa: E402
    MetricsError,
    jain_fairness,
    reconcile_requests,
    recovery_latency_ms,
    reduce_repeat_values,
    summarize_latencies,
    transition_metrics,
)


class ExperimentMetricTests(unittest.TestCase):
    def test_reconciles_statuses_and_uses_only_completed_latency(self) -> None:
        rows = [
            {"request_id": "r0", "status": "completed", "e2e_ms": 1.0},
            {"request_id": "r1", "status": "completed", "e2e_ms": 3.0},
            {"request_id": "r2", "status": "timed_out", "e2e_ms": ""},
            {"request_id": "r3", "status": "rejected", "e2e_ms": ""},
        ]
        result = reconcile_requests(rows)
        self.assertEqual(result.counts["offered"], 4)
        self.assertEqual(result.counts["completed"], 2)
        self.assertEqual(result.counts["timed_out"], 1)
        self.assertEqual(result.counts["rejected"], 1)
        self.assertEqual(result.completed_latencies_ms, (1.0, 3.0))

    def test_rejects_duplicate_request_and_unknown_status(self) -> None:
        with self.assertRaisesRegex(MetricsError, "duplicate"):
            reconcile_requests(
                [
                    {"request_id": "r0", "status": "completed", "e2e_ms": 1},
                    {"request_id": "r0", "status": "failed", "e2e_ms": ""},
                ]
            )
        with self.assertRaisesRegex(MetricsError, "status"):
            reconcile_requests([{"request_id": "r0", "status": "lost"}])

    def test_latency_summary_and_repeat_reduction(self) -> None:
        summary = summarize_latencies([1, 2, 3, 4, 100])
        self.assertEqual(summary["count"], 5)
        self.assertEqual(summary["p50"], 3.0)
        self.assertGreater(summary["p99"], 90)
        self.assertGreaterEqual(summary["p99_9"], summary["p99"])
        self.assertEqual(summary["maximum"], 100.0)

        repeats = reduce_repeat_values([10, 20, 30])
        self.assertEqual(repeats["median"], 20.0)
        self.assertEqual(repeats["minimum"], 10.0)
        self.assertEqual(repeats["maximum"], 30.0)
        self.assertNotIn("confidence_interval", repeats)

    def test_jain_fairness(self) -> None:
        self.assertEqual(jain_fairness([10, 10, 10]), 1.0)
        self.assertAlmostEqual(jain_fairness([10, 0]), 0.5)
        with self.assertRaisesRegex(MetricsError, "nonnegative"):
            jain_fairness([1, -1])

    def test_transition_first_completion_and_recovery(self) -> None:
        command_ns = 1_000_000_000
        rows = [
            {"status": "completed", "complete_ns": 1_006_000_000},
            {"status": "completed", "complete_ns": 1_003_000_000},
        ]
        bins = [
            (1_000_000_000, 1_500_000_000, 40.0),
            (1_500_000_000, 2_000_000_000, 91.0),
            (2_000_000_000, 2_500_000_000, 92.0),
            (2_500_000_000, 3_000_000_000, 93.0),
            (3_000_000_000, 3_500_000_000, 94.0),
        ]
        self.assertEqual(
            recovery_latency_ms(
                bins,
                command_ns=command_ns,
                stable_throughput=100.0,
                required_seconds=2.0,
            ),
            2500.0,
        )
        result = transition_metrics(
            command_ns=command_ns,
            ack_ns=1_002_000_000,
            request_rows=rows,
            throughput_bins=bins,
            stable_throughput=100.0,
        )
        self.assertEqual(result["command_to_ack_ms"], 2.0)
        self.assertEqual(result["command_to_first_completion_ms"], 3.0)
        self.assertEqual(result["recovery_ms"], 2500.0)


if __name__ == "__main__":
    unittest.main()
