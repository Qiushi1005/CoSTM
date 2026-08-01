from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from costm.edge.placement import (
    load_placement,
    placement_document,
    plan_placement,
)
from costm.edge.profiles import (
    capacity_document,
    load_capacity_catalog,
    load_interference_catalog,
    modeled_interference_document,
    write_json,
)
from costm.edge.workload import demand_rates
from tests.test_edge_profiles import _contract


def _evidence(root: Path):
    contract = _contract(root)
    capacity_path = write_json(root / "capacity-built.json", capacity_document(contract))
    capacity = load_capacity_catalog(capacity_path, contract)
    interference_path = write_json(
        root / "interference-built.json",
        modeled_interference_document(contract, capacity),
    )
    interference = load_interference_catalog(interference_path, contract)
    return contract, capacity, interference


class EdgePlacementTests(unittest.TestCase):
    def test_interference_aware_plan_obeys_replica_and_node_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            contract, capacity, interference = _evidence(Path(temporary))
            plan = plan_placement(contract, capacity, interference)
        self.assertEqual(len(plan.placements), 7 * 3 + 9 * 2)
        for model in contract.models:
            self.assertEqual(
                len(plan.nodes_for_model(model.model_id)),
                3 if model.core else 2,
            )
            self.assertEqual(
                len(set(plan.nodes_for_model(model.model_id))),
                len(plan.nodes_for_model(model.model_id)),
            )
        self.assertTrue(
            all(
                3 <= len(plan.models_for_node(node.node_id)) <= 6
                for node in contract.nodes
            )
        )

    def test_planner_is_deterministic_and_policies_are_replaceable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            contract, capacity, interference = _evidence(Path(temporary))
            first = plan_placement(contract, capacity, interference)
            second = plan_placement(contract, capacity, interference)
            load_only = plan_placement(
                contract, capacity, interference, policy="load_only"
            )
            round_robin = plan_placement(
                contract, capacity, interference, policy="round_robin"
            )
        self.assertEqual(first, second)
        self.assertEqual(load_only.policy, "load_only")
        self.assertEqual(round_robin.policy, "round_robin")
        self.assertEqual(len(load_only.placements), len(first.placements))

    def test_placement_evidence_round_trips(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            contract, capacity, interference = _evidence(root)
            plan = plan_placement(contract, capacity, interference)
            path = write_json(root / "placement.json", placement_document(contract, plan))
            loaded = load_placement(path, contract)
        self.assertEqual(loaded, plan)

    def test_demand_aware_placement_covers_more_ingress_rate_than_round_robin(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            contract, capacity, interference = _evidence(Path(temporary))
            demand = demand_rates(contract, capacity)
            aware = plan_placement(
                contract, capacity, interference, demand_rates=demand
            )
            round_robin = plan_placement(
                contract,
                capacity,
                interference,
                policy="round_robin",
                demand_rates=demand,
            )

        def local_rate(plan):
            return sum(
                rate
                for (node_id, model_id), rate in demand.items()
                if node_id in plan.nodes_for_model(model_id)
            )

        self.assertGreater(local_rate(aware), local_rate(round_robin))

        best_swap_gain = 0.0
        for first in contract.nodes:
            first_models = set(aware.models_for_node(first.node_id))
            for second in contract.nodes:
                if first.node_id >= second.node_id:
                    continue
                second_models = set(aware.models_for_node(second.node_id))
                for first_model in first_models - second_models:
                    for second_model in second_models - first_models:
                        gain = (
                            demand.get((second.node_id, first_model), 0.0)
                            + demand.get((first.node_id, second_model), 0.0)
                            - demand.get((first.node_id, first_model), 0.0)
                            - demand.get((second.node_id, second_model), 0.0)
                        )
                        best_swap_gain = max(best_swap_gain, gain)
        self.assertLessEqual(best_swap_gain, 1e-12)


if __name__ == "__main__":
    unittest.main()
