from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest


COSTM_ROOT = Path(__file__).resolve().parents[1]
if str(COSTM_ROOT) not in sys.path:
    sys.path.insert(0, str(COSTM_ROOT))

from costm.experiments.arrivals import (  # noqa: E402
    DEFAULT_DRAIN_SECONDS,
    ArrivalManifestError,
    ArrivalSpec,
    Arrival,
    build_arrivals,
    manifest_metadata_path,
    read_manifest,
    read_manifest_metadata,
    write_manifest,
    write_explicit_manifest,
)


class ArrivalBuilderTests(unittest.TestCase):
    def test_uniform_manifest_has_exact_count_and_stable_ids(self) -> None:
        spec = ArrivalSpec(client_id=2, rps=30, duration_seconds=2, seed=7)
        rows = build_arrivals(spec)

        self.assertEqual(len(rows), 60)
        self.assertEqual(rows[0].request_id, "client2-request000000")
        self.assertEqual(rows[-1].request_id, "client2-request000059")
        self.assertAlmostEqual(rows[-1].offset_seconds, 59 / 30)
        self.assertEqual(rows, build_arrivals(spec))

    def test_uniform_spacing_is_exact_for_fractional_offered_count(self) -> None:
        spec = ArrivalSpec(client_id=0, rps=2.5, duration_seconds=2.2, seed=1)
        rows = build_arrivals(spec)

        self.assertEqual(len(rows), math.floor(2.5 * 2.2))
        self.assertEqual(
            [row.offset_seconds for row in rows],
            [sequence / 2.5 for sequence in range(5)],
        )

    def test_exponential_replay_is_seeded_monotonic_and_bounded(self) -> None:
        first = build_arrivals(
            ArrivalSpec(
                client_id=1,
                rps=15,
                duration_seconds=3,
                seed=20260715,
                distribution="exponential",
            )
        )
        replay = build_arrivals(
            ArrivalSpec(
                client_id=1,
                rps=15,
                duration_seconds=3,
                seed=20260715,
                distribution="exponential",
            )
        )
        another_seed = build_arrivals(
            ArrivalSpec(
                client_id=1,
                rps=15,
                duration_seconds=3,
                seed=20260716,
                distribution="exponential",
            )
        )

        self.assertEqual(len(first), 45)
        self.assertEqual(first, replay)
        self.assertNotEqual(first, another_seed)
        self.assertTrue(all(0 <= row.offset_seconds < 3 for row in first))
        self.assertTrue(
            all(left.offset_seconds < right.offset_seconds for left, right in zip(first, first[1:]))
        )

    def test_poisson_replay_has_unscaled_variable_count_and_independent_clients(self) -> None:
        spec = ArrivalSpec(
            client_id=1,
            rps=15,
            duration_seconds=3,
            seed=20260725,
            distribution="poisson",
        )
        first = build_arrivals(spec)
        replay = build_arrivals(spec)
        another_client = build_arrivals(
            ArrivalSpec(
                client_id=2,
                rps=15,
                duration_seconds=3,
                seed=20260725,
                distribution="poisson",
            )
        )

        self.assertEqual(first, replay)
        self.assertNotEqual(first, another_client)
        self.assertNotEqual(len(first), math.floor(spec.rps * spec.duration_seconds))
        self.assertTrue(all(0 < row.offset_seconds < 3 for row in first))
        self.assertTrue(
            all(
                left.offset_seconds < right.offset_seconds
                for left, right in zip(first, first[1:])
            )
        )

    def test_invalid_arrival_specs_fail_closed(self) -> None:
        invalid_specs = (
            ArrivalSpec(client_id=-1, rps=1, duration_seconds=1, seed=0),
            ArrivalSpec(client_id=0, rps=0, duration_seconds=1, seed=0),
            ArrivalSpec(client_id=0, rps=float("inf"), duration_seconds=1, seed=0),
            ArrivalSpec(client_id=0, rps=1, duration_seconds=0, seed=0),
            ArrivalSpec(client_id=0, rps=1, duration_seconds=1, seed=-1),
            ArrivalSpec(
                client_id=0,
                rps=1,
                duration_seconds=1,
                seed=0,
                distribution="bursty",
            ),
        )
        for spec in invalid_specs:
            with self.subTest(spec=spec), self.assertRaises(ArrivalManifestError):
                build_arrivals(spec)


class ArrivalManifestIOTests(unittest.TestCase):
    def specs(self) -> tuple[ArrivalSpec, ...]:
        return (
            ArrivalSpec(client_id=0, rps=2, duration_seconds=2, seed=11),
            ArrivalSpec(
                client_id=1,
                rps=3,
                duration_seconds=2,
                seed=12,
                distribution="exponential",
            ),
        )

    def test_csv_and_json_metadata_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "arrivals.csv"
            metadata = write_manifest(path, self.specs())

            rows = read_manifest(path)
            stored_metadata = read_manifest_metadata(path)

        self.assertEqual(len(rows), 10)
        self.assertEqual(metadata, stored_metadata)
        self.assertEqual(metadata["schema_version"], 1)
        self.assertEqual(metadata["request_count"], 10)
        self.assertEqual(metadata["client_count"], 2)
        self.assertEqual(metadata["measurement_seconds"], 2.0)
        self.assertEqual(metadata["drain_seconds"], DEFAULT_DRAIN_SECONDS)
        self.assertEqual(
            metadata["drain_deadline_offset_seconds"],
            2.0 + DEFAULT_DRAIN_SECONDS,
        )
        self.assertEqual(len(metadata["csv_sha256"]), 64)
        self.assertEqual(
            [(row.offset_seconds, row.client_id, row.sequence) for row in rows],
            sorted((row.offset_seconds, row.client_id, row.sequence) for row in rows),
        )

    def test_poisson_metadata_records_realized_offered_counts(self) -> None:
        specs = tuple(
            ArrivalSpec(
                client_id=client_id,
                rps=4.0,
                duration_seconds=3.0,
                seed=71,
                distribution="poisson",
            )
            for client_id in range(2)
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "poisson.csv"
            metadata = write_manifest(path, specs)
            rows = read_manifest(path)
            replayed = read_manifest_metadata(path)

        counts = [sum(row.client_id == client_id for row in rows) for client_id in range(2)]
        self.assertEqual(metadata, replayed)
        self.assertEqual(
            [spec["offered_count"] for spec in metadata["specs"]], counts
        )
        self.assertEqual(metadata["request_count"], sum(counts))

    def test_write_rejects_duplicate_clients_and_mixed_durations(self) -> None:
        duplicate = (
            ArrivalSpec(client_id=0, rps=1, duration_seconds=1, seed=1),
            ArrivalSpec(client_id=0, rps=2, duration_seconds=1, seed=2),
        )
        mixed_duration = (
            ArrivalSpec(client_id=0, rps=1, duration_seconds=1, seed=1),
            ArrivalSpec(client_id=1, rps=1, duration_seconds=2, seed=2),
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "arrivals.csv"
            with self.assertRaises(ArrivalManifestError):
                write_manifest(path, duplicate)
            with self.assertRaises(ArrivalManifestError):
                write_manifest(path, mixed_duration)

    def test_read_rejects_csv_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "arrivals.csv"
            write_manifest(path, self.specs())
            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            rows[0]["request_id"] = "tampered"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

            with self.assertRaisesRegex(ArrivalManifestError, "checksum"):
                read_manifest(path)

    def test_read_rejects_invalid_metadata_and_missing_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "arrivals.csv"
            write_manifest(path, self.specs())
            metadata_path = manifest_metadata_path(path)
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata["drain_seconds"] = 10
            metadata_path.write_text(json.dumps(metadata) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ArrivalManifestError, "drain"):
                read_manifest(path)

            metadata_path.unlink()
            with self.assertRaisesRegex(ArrivalManifestError, "metadata"):
                read_manifest(path)

    def test_read_rejects_semantically_invalid_rows_even_with_updated_hash(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "arrivals.csv"
            metadata = write_manifest(path, self.specs())
            text = path.read_text(encoding="utf-8")
            path.write_text(text.replace("client0-request000000", "client0-request999999"), encoding="utf-8")

            metadata["csv_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            manifest_metadata_path(path).write_text(
                json.dumps(metadata, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ArrivalManifestError, "request ID"):
                read_manifest(path)

    def test_explicit_rotating_hotspot_manifest_round_trip(self) -> None:
        specs = (
            ArrivalSpec(
                client_id=0,
                rps=2,
                duration_seconds=2,
                seed=17,
                distribution="rotating_hotspot",
            ),
            ArrivalSpec(
                client_id=1,
                rps=2,
                duration_seconds=2,
                seed=17,
                distribution="rotating_hotspot",
            ),
        )
        rows = (
            Arrival("client0-request000000", 0, 0, 0.1),
            Arrival("client1-request000000", 1, 0, 0.2),
            Arrival("client1-request000001", 1, 1, 0.3),
            Arrival("client0-request000001", 0, 1, 0.7),
            Arrival("client0-request000002", 0, 2, 1.1),
            Arrival("client1-request000002", 1, 2, 1.2),
            Arrival("client0-request000003", 0, 3, 1.4),
            Arrival("client1-request000003", 1, 3, 1.8),
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "arrivals.csv"
            metadata = write_explicit_manifest(path, specs, rows)
            replay = read_manifest(path)

        self.assertEqual(replay, rows)
        self.assertEqual(metadata["request_count"], 8)
        self.assertTrue(
            all(
                spec["distribution"] == "rotating_hotspot"
                for spec in metadata["specs"]
            )
        )

    def test_explicit_manifest_rejects_non_dynamic_specs_or_bad_sequences(self) -> None:
        conventional = (
            ArrivalSpec(client_id=0, rps=2, duration_seconds=1, seed=1),
        )
        dynamic = (
            ArrivalSpec(
                client_id=0,
                rps=2,
                duration_seconds=1,
                seed=1,
                distribution="rotating_hotspot",
            ),
        )
        malformed = (
            Arrival("client0-request000001", 0, 1, 0.1),
            Arrival("client0-request000000", 0, 0, 0.2),
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "arrivals.csv"
            with self.assertRaisesRegex(ArrivalManifestError, "explicit"):
                write_explicit_manifest(path, conventional, malformed)
            with self.assertRaisesRegex(ArrivalManifestError, "sequence"):
                write_explicit_manifest(path, dynamic, malformed)


if __name__ == "__main__":
    unittest.main()
