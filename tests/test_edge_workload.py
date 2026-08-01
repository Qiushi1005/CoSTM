from __future__ import annotations

from dataclasses import replace
import hashlib
from pathlib import Path
import tempfile
import unittest

from costm.edge.workload import (
    demand_rates,
    generate_workload,
    load_workload,
    model_subsets,
    write_workload,
)
from tests.test_edge_placement import _evidence


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class EdgeWorkloadTests(unittest.TestCase):
    def test_generates_capacity_normalized_heterogeneous_poisson(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            contract, capacity, interference = _evidence(Path(temporary))
            contract = replace(
                contract,
                workload=replace(contract.workload, duration_seconds=1.0),
            )
            workload = generate_workload(contract, capacity, 0.4)
        normalized_target = sum(
            rate / capacity.model(model_id).slo_capacity_rps
            for (_, model_id), rate in workload.target_rates_rps.items()
        ) / 8.0
        self.assertAlmostEqual(normalized_target, 0.4)
        self.assertTrue(workload.requests)
        for node_index, node in enumerate(contract.nodes):
            subset = set(workload.model_subsets[node.node_id])
            self.assertGreaterEqual(
                len(subset), contract.workload.minimum_models_per_ingress
            )
            self.assertLess(len(subset), 16)
            self.assertTrue(any(contract.model(model_id).core for model_id in subset))
            self.assertTrue(any(not contract.model(model_id).core for model_id in subset))
        node_rates = [
            sum(
                rate
                for (node_id, _), rate in workload.target_rates_rps.items()
                if node_id == node.node_id
            )
            for node in contract.nodes
        ]
        self.assertGreater(max(node_rates), min(node_rates))

    def test_same_seed_produces_identical_persistent_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            contract, capacity, interference = _evidence(root)
            contract = replace(
                contract,
                workload=replace(contract.workload, duration_seconds=0.5),
            )
            first = generate_workload(contract, capacity, 0.4)
            second = generate_workload(contract, capacity, 0.4)
            first_paths = write_workload(root / "first" / "rho.csv", contract, capacity, first)
            second_paths = write_workload(root / "second" / "rho.csv", contract, capacity, second)
            loaded = load_workload(first_paths[0], contract)
            hashes = tuple(_sha256(path) for path in (*first_paths, *second_paths))
        self.assertEqual(first, second)
        self.assertEqual(hashes[0], hashes[2])
        self.assertEqual(hashes[1], hashes[3])
        self.assertEqual(loaded, first.requests)

    def test_demand_matrix_is_deterministic_and_placement_independent(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            contract, capacity, _ = _evidence(Path(temporary))
            first = demand_rates(contract, capacity)
            second = demand_rates(contract, capacity)
            subsets = model_subsets(contract)
        self.assertEqual(first, second)
        self.assertEqual(
            set(first),
            {
                (node_id, model_id)
                for node_id, model_ids in subsets.items()
                for model_id in model_ids
            },
        )


if __name__ == "__main__":
    unittest.main()
