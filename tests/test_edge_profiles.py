from __future__ import annotations

import json
import csv
from pathlib import Path
import tempfile
import unittest

from costm.edge import load_edge_contract
from costm.edge.profiles import (
    EdgeProfileError,
    capacity_document,
    isolated_batch_attainment,
    load_capacity_catalog,
    load_interference_catalog,
    load_measured_interference_csv,
    modeled_interference_document,
    probe_slo_capacity,
    write_json,
)
from tests.test_edge_contracts import _document, _write


def _contract(root: Path):
    document = _document(root)
    document["runtime"]["capacity_probe_seconds"] = 1.0
    document["runtime"]["capacity_probe_iterations"] = 6
    for index, model in enumerate(document["models"]):
        contexts = []
        full_ms = 2.0 + index * 0.1
        for sm in (16, 32, 64, 96, 128):
            service_ms = full_ms * (128.0 / sm) ** 0.7
            contexts.append(
                {
                    "actual_sm": sm,
                    "correctness": True,
                    "full_request_samples_us": [
                        service_ms * 990.0,
                        service_ms * 1000.0,
                        service_ms * 1010.0,
                    ],
                }
            )
        Path(model["profile"]).write_text(
            json.dumps(
                {
                    "model_id": model["model_id"],
                    "correctness": True,
                    "contexts": contexts,
                }
            ),
            encoding="utf-8",
        )
    return load_edge_contract(_write(root, document))


class EdgeProfileTests(unittest.TestCase):
    def test_loads_strict_measured_interference_csv(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "measured.csv"
            with path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(
                    output,
                    fieldnames=(
                        "victim_model",
                        "corunner_model",
                        "victim_sm",
                        "corunner_sm",
                        "samples",
                        "mean_slowdown",
                        "p95_slowdown",
                    ),
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "victim_model": "model-0",
                        "corunner_model": "model-1",
                        "victim_sm": 64,
                        "corunner_sm": 64,
                        "samples": 12,
                        "mean_slowdown": 1.2,
                        "p95_slowdown": 1.3,
                    }
                )
            rows = load_measured_interference_csv(path)
        self.assertEqual(rows[0]["samples"], 12)
        self.assertEqual(rows[0]["p95_slowdown"], 1.3)

    def test_capacity_catalog_is_derived_from_profile_samples(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            contract = _contract(root)
            path = write_json(root / "built-capacity.json", capacity_document(contract))
            catalog = load_capacity_catalog(path, contract)
        model = catalog.model("model-0")
        self.assertEqual(model.batch_size, 4)
        self.assertEqual([row.sm for row in model.contexts], [16, 32, 64, 96, 128])
        self.assertAlmostEqual(model.context(128).p50_ms, 2.0)
        self.assertGreater(model.slo_capacity_rps, 0.0)
        self.assertLess(model.slo_capacity_rps, model.context(128).raw_capacity_rps * 1.25)

    def test_poisson_capacity_probe_detects_overload(self) -> None:
        low = isolated_batch_attainment(
            rate_rps=50.0,
            batch_size=4,
            service_ms=5.0,
            deadline_ms=20.0,
            max_batch_wait_ms=4.0,
            duration_seconds=30.0,
            seed=11,
        )
        high = isolated_batch_attainment(
            rate_rps=1200.0,
            batch_size=4,
            service_ms=5.0,
            deadline_ms=20.0,
            max_batch_wait_ms=4.0,
            duration_seconds=30.0,
            seed=11,
        )
        capacity = probe_slo_capacity(
            batch_size=4,
            service_ms=5.0,
            deadline_ms=20.0,
            max_batch_wait_ms=4.0,
            duration_seconds=30.0,
            target_attainment=0.99,
            iterations=12,
            seed=11,
        )
        self.assertGreater(low, high)
        self.assertGreater(capacity, 50.0)
        self.assertLess(capacity, 1000.0)

    def test_directional_and_symmetric_interference_differ(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            contract = _contract(root)
            capacity_path = write_json(root / "capacity-built.json", capacity_document(contract))
            capacity = load_capacity_catalog(capacity_path, contract)
            measured = (
                {
                    "victim_model": "model-0",
                    "corunner_model": "model-1",
                    "victim_sm": 64,
                    "corunner_sm": 64,
                    "samples": 10,
                    "mean_slowdown": 1.10,
                    "p95_slowdown": 1.20,
                },
                {
                    "victim_model": "model-1",
                    "corunner_model": "model-0",
                    "victim_sm": 64,
                    "corunner_sm": 64,
                    "samples": 10,
                    "mean_slowdown": 1.40,
                    "p95_slowdown": 1.60,
                },
            )
            interference_path = write_json(
                root / "interference-built.json",
                modeled_interference_document(contract, capacity, measured),
            )
            catalog = load_interference_catalog(interference_path, contract)
        direct = catalog.estimate("model-0", "model-1", 64, 64)
        reverse = catalog.estimate("model-1", "model-0", 64, 64)
        symmetric = catalog.estimate("model-0", "model-1", 64, 64, "symmetric")
        self.assertEqual(direct.provenance, "measured")
        self.assertEqual(direct.slowdown, 1.2)
        self.assertEqual(direct.mean_slowdown, 1.1)
        self.assertEqual(direct.tail_slowdown, 1.2)
        self.assertEqual(reverse.slowdown, 1.6)
        self.assertAlmostEqual(symmetric.slowdown, 1.4)

    def test_confidence_aware_tail_prices_modeled_provenance_only(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            contract = _contract(root)
            capacity_path = write_json(root / "capacity-built.json", capacity_document(contract))
            capacity = load_capacity_catalog(capacity_path, contract)
            catalog = load_interference_catalog(
                write_json(
                    root / "interference-built.json",
                    modeled_interference_document(contract, capacity),
                ),
                contract,
            )
        directional = catalog.estimate("model-0", "model-1", 64, 64)
        confident = catalog.estimate(
            "model-0", "model-1", 64, 64, "confidence_aware"
        )
        self.assertEqual(confident.mean_slowdown, directional.mean_slowdown)
        self.assertGreater(confident.tail_slowdown, directional.tail_slowdown)
        self.assertLessEqual(confident.tail_slowdown, catalog.cap)

    def test_modeled_grid_is_complete_and_provenance_is_explicit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            contract = _contract(root)
            capacity_path = write_json(root / "capacity-built.json", capacity_document(contract))
            capacity = load_capacity_catalog(capacity_path, contract)
            document = modeled_interference_document(contract, capacity)
            path = write_json(root / "interference-built.json", document)
            catalog = load_interference_catalog(path, contract)
        self.assertEqual(len(catalog.cells), 16 * 15 * 13)
        self.assertEqual({cell.provenance for cell in catalog.cells}, {"modeled"})
        self.assertGreater(
            catalog.estimate("model-0", "model-1", 64, 64).slowdown,
            1.0,
        )

    def test_incomplete_interference_grid_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            contract = _contract(root)
            capacity_path = write_json(root / "capacity-built.json", capacity_document(contract))
            capacity = load_capacity_catalog(capacity_path, contract)
            document = dict(modeled_interference_document(contract, capacity))
            document["cells"] = list(document["cells"])[1:]
            path = write_json(root / "interference-built.json", document)
            with self.assertRaisesRegex(EdgeProfileError, "grid is incomplete"):
                load_interference_catalog(path, contract)


if __name__ == "__main__":
    unittest.main()
