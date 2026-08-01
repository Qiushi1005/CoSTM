from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

from costm.reporting import ReportError, format_native_report, load_native_report


class NativeReportingTests(unittest.TestCase):
    def _result(self, root: Path) -> Path:
        result = root / "run"
        result.mkdir()
        rows = (
            ("r0", "model_a", "10.0", "completed"),
            ("r1", "model_a", "20.0", "completed"),
            ("r2", "model_b", "30.0", "completed"),
            ("r3", "model_b", "", "timed_out"),
        )
        with (result / "request_latency.csv").open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(
                output,
                fieldnames=("request_id", "model", "e2e_ms", "status", "warmup"),
            )
            writer.writeheader()
            for request_id, model, latency, status in rows:
                writer.writerow(
                    {
                        "request_id": request_id,
                        "model": model,
                        "e2e_ms": latency,
                        "status": status,
                        "warmup": "False",
                    }
                )
        summary = {
            "schema_version": 1,
            "run_failed": False,
            "failure": "",
            "aggregate": {
                "offered": 4,
                "completed": 3,
                "completion_rate": 0.75,
                "throughput_rps": 1.5,
                "e2e_ms": {"count": 3, "p50": 20.0, "p95": 29.0, "p99": 29.8},
            },
            "models": [
                {
                    "model_id": "model_a",
                    "metrics": {
                        "offered": 2,
                        "completed": 2,
                        "completion_rate": 1.0,
                        "throughput_rps": 1.0,
                        "e2e_ms": {"count": 2, "p50": 15.0, "p95": 19.5, "p99": 19.9},
                    },
                },
                {
                    "model_id": "model_b",
                    "metrics": {
                        "offered": 2,
                        "completed": 1,
                        "completion_rate": 0.5,
                        "throughput_rps": 0.5,
                        "e2e_ms": {"count": 1, "p50": 30.0, "p95": 30.0, "p99": 30.0},
                    },
                },
                {
                    "model_id": "model_c",
                    "metrics": {
                        "offered": 0,
                        "completed": 0,
                        "completion_rate": 0.0,
                        "throughput_rps": 0.0,
                        "e2e_ms": {"count": 0, "p50": None, "p95": None, "p99": None},
                    },
                },
            ],
        }
        (result / "summary.json").write_text(
            json.dumps(summary) + "\n", encoding="utf-8"
        )
        return result

    def test_load_and_format_native_report(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = self._result(root)
            report = load_native_report(root)
            self.assertEqual(report.result_dir, result)
            self.assertEqual(report.overall.offered, 4)
            self.assertEqual(report.models[0].mean_ms, 15.0)
            self.assertIsNone(report.models[2].mean_ms)
            table = format_native_report(report)
            self.assertIn("model_a", table)
            self.assertIn("model_c", table)
            self.assertIn("Overall", table)
            self.assertIn("1.50 rps", table)
            self.assertIn("75.0%", table)

    def test_rejects_summary_request_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            result = self._result(Path(temporary))
            summary_path = result / "summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summary["models"][0]["metrics"]["e2e_ms"]["p95"] = 18.0
            summary_path.write_text(json.dumps(summary), encoding="utf-8")
            with self.assertRaisesRegex(ReportError, "model_a p95 differs"):
                load_native_report(result)


if __name__ == "__main__":
    unittest.main()
