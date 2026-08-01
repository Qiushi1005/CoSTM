from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from costm.edge.placement import plan_placement
from costm.edge.presets import (
    ABLATION_PRESETS,
    MAIN_PRESETS,
    NATIVE_HIL_SUPPORT,
    NATIVE_ONLINE_SUPPORT,
    UNIQUE_PRESETS,
    EdgePresetError,
    apply_preset,
    get_preset,
)
from costm.edge.resources import (
    EdgeResourcePlanError,
    build_resource_plan,
    inss_mean_interference_bound,
)
from costm.edge.workload import EdgeRequest, demand_rates
from tests.test_edge_placement import _evidence


def _requests(contract):
    return tuple(
        EdgeRequest(
            request_id=f"request-{index}",
            ingress_node=contract.nodes[index % len(contract.nodes)].node_id,
            model_id=model.model_id,
            arrival_ms=float(index),
            deadline_ms=model.deadline_ms,
            absolute_deadline_ms=float(index) + model.deadline_ms,
            load_tier=0.4,
        )
        for index, model in enumerate(contract.models)
    )


class EdgePresetTests(unittest.TestCase):
    def test_registry_has_four_main_curves_and_seven_unique_configs(self) -> None:
        self.assertEqual(len(MAIN_PRESETS), 4)
        self.assertEqual(len(UNIQUE_PRESETS), 7)
        self.assertEqual(len(set(UNIQUE_PRESETS)), 7)
        self.assertEqual(
            {get_preset(name).ablation_cell for name in ABLATION_PRESETS},
            {(0, 0), (1, 0), (0, 1), (1, 1)},
        )
        self.assertEqual(ABLATION_PRESETS[-1], "costm")
        self.assertEqual(set(NATIVE_HIL_SUPPORT), set(UNIQUE_PRESETS))
        self.assertEqual(
            {
                name
                for name, support in NATIVE_HIL_SUPPORT.items()
                if support.supported
            },
            {"costm", "ablation_l1_c0"},
        )
        self.assertEqual(set(NATIVE_ONLINE_SUPPORT), set(UNIQUE_PRESETS))
        self.assertEqual(
            {
                name: support.runtime_mode
                for name, support in NATIVE_ONLINE_SUPPORT.items()
                if support.supported
            },
            {
                "costm": "adaptive",
                "ablation_l1_c0": "adaptive",
                "jellyfish_adapted": "exclusive",
                "jsas_mtmgs_adapted": "spatial-quota",
                "inss_adapted": "coarse-timeshare",
                "ablation_l0_c0": "restricted-only",
                "ablation_l0_c1": "restricted-only",
            },
        )

    def test_apply_preset_updates_policy_and_placement_selectors_together(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            contract, _, _ = _evidence(Path(temporary))
            selected = apply_preset(contract, "jellyfish_adapted")
        self.assertEqual(selected.placement.policy, "load_only")
        self.assertEqual(selected.policies.placement, "load_only")
        self.assertEqual(selected.policies.routing, "network_budget")
        self.assertEqual(selected.policies.resource, "exclusive")
        self.assertEqual(selected.policies.interference, "none")

    def test_jsas_uses_linear_quota_aware_predicted_finish_routing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            contract, _, _ = _evidence(Path(temporary))
            selected = apply_preset(contract, "jsas_mtmgs_adapted")
        self.assertEqual(selected.placement.policy, "load_only")
        self.assertEqual(selected.policies.routing, "predicted_finish")
        self.assertEqual(selected.policies.resource, "static_mps")
        self.assertEqual(selected.policies.interference, "none")

    def test_inss_uses_coarse_symmetric_interference_sharing(self) -> None:
        selected = get_preset("inss_adapted")
        self.assertEqual(selected.placement, "interference_aware")
        self.assertEqual(selected.interference, "symmetric")
        self.assertEqual(selected.resource, "inss_coarse")
        self.assertEqual(selected.quota_mode, "interference_dynamic")

    def test_ablation_axes_are_gpu_sharing_and_interference_awareness(self) -> None:
        selected = [get_preset(name) for name in ABLATION_PRESETS]
        self.assertEqual(
            {row.ablation_cell for row in selected},
            {(0, 0), (0, 1), (1, 0), (1, 1)},
        )
        self.assertEqual(
            {(row.sharing_factor, row.interference_factor) for row in selected},
            {(0, 0), (0, 1), (1, 0), (1, 1)},
        )
        self.assertEqual(get_preset("ablation_l1_c0").interference, "none")
        self.assertEqual(
            get_preset("ablation_l0_c1").interference, "confidence_aware"
        )

    def test_unknown_preset_is_rejected(self) -> None:
        with self.assertRaises(EdgePresetError):
            get_preset("not-a-system")

    def test_equal_static_plan_uses_one_prepared_half_gpu_quota_per_replica(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            contract, capacity, interference = _evidence(Path(temporary))
            placement = plan_placement(contract, capacity, interference)
            plan = build_resource_plan(
                contract,
                capacity,
                interference,
                placement,
                _requests(contract),
                "equal_static",
            )
        self.assertFalse(plan.dynamic)
        self.assertEqual(len(plan.quotas), len(placement.placements))
        for row in plan.quotas:
            self.assertLessEqual(row.base_sm, contract.nodes[0].physical_sm // 2)
            self.assertIn(row.base_sm, contract.model(row.model_id).sm_choices)

    def test_demand_and_interference_plans_are_deterministic_and_legal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            contract, capacity, interference = _evidence(Path(temporary))
            placement = plan_placement(contract, capacity, interference)
            requests = _requests(contract)
            demand = build_resource_plan(
                contract,
                capacity,
                interference,
                placement,
                requests,
                "demand_dynamic",
            )
            repeated = build_resource_plan(
                contract,
                capacity,
                interference,
                placement,
                requests,
                "demand_dynamic",
            )
            aware = build_resource_plan(
                contract,
                capacity,
                interference,
                placement,
                requests,
                "interference_dynamic",
            )
        self.assertEqual(demand, repeated)
        self.assertTrue(demand.dynamic)
        self.assertTrue(aware.dynamic)
        for plan in (demand, aware):
            for row in plan.quotas:
                self.assertIn(row.base_sm, contract.model(row.model_id).sm_choices)

    def test_coarse_baselines_use_declared_rates_not_measured_counts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            contract, capacity, interference = _evidence(Path(temporary))
            placement = plan_placement(contract, capacity, interference)
            requests = _requests(contract) * 200
            jsas = build_resource_plan(
                contract,
                capacity,
                interference,
                placement,
                requests,
                "demand_dynamic",
            )
            inss = build_resource_plan(
                contract,
                capacity,
                interference,
                placement,
                requests,
                "interference_dynamic",
            )
            repeated_inss = build_resource_plan(
                contract,
                capacity,
                interference,
                placement,
                _requests(contract),
                "interference_dynamic",
            )
            repeated_jsas = build_resource_plan(
                contract,
                capacity,
                interference,
                placement,
                _requests(contract),
                "demand_dynamic",
            )
        self.assertEqual(jsas.mode, "demand_dynamic")
        self.assertEqual(inss.mode, "interference_dynamic")
        self.assertEqual(inss, repeated_inss)
        self.assertEqual(jsas, repeated_jsas)
        expected = demand_rates(contract, capacity, 0.4)
        for row in inss.quotas:
            model_rate = sum(
                rate
                for (_, model_id), rate in expected.items()
                if model_id == row.model_id
            ) / len(placement.nodes_for_model(row.model_id))
            self.assertAlmostEqual(row.estimated_rate_rps, model_rate)
        self.assertTrue(
            all(
                row.base_sm in contract.model(row.model_id).sm_choices
                for row in (*jsas.quotas, *inss.quotas)
            )
        )
        self.assertTrue(
            all(
                row.base_sm < contract.node(row.node_id).physical_sm
                for row in jsas.quotas
            )
        )

    def test_inss_provisioning_uses_symmetric_mean_not_tail_slowdown(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            contract, capacity, interference = _evidence(Path(temporary))
            placement = plan_placement(contract, capacity, interference)
            node = contract.nodes[0]
            model_id = placement.models_for_node(node.node_id)[0]
            corunner = next(
                item
                for item in placement.models_for_node(node.node_id)
                if item != model_id
            )
            victim_sm = next(
                sm
                for sm in contract.model(model_id).sm_choices
                if sm < node.physical_sm
            )
            corunner_sm = next(
                sm
                for sm in contract.model(corunner).sm_choices
                if sm + victim_sm <= node.physical_sm
            )
            quotas = {
                (node.node_id, item): (
                    corunner_sm
                    if item == corunner
                    else min(contract.model(item).sm_choices)
                )
                for item in placement.models_for_node(node.node_id)
            }
            selected = inss_mean_interference_bound(
                contract,
                interference,
                placement,
                node.node_id,
                model_id,
                victim_sm,
                quotas,
            )
            estimate = interference.estimate(
                model_id,
                corunner,
                victim_sm,
                corunner_sm,
                "symmetric",
            )

        self.assertGreaterEqual(selected, estimate.mean_slowdown)
        self.assertLess(selected, estimate.tail_slowdown)


    def test_inss_rejects_mixed_workload_tiers(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            contract, capacity, interference = _evidence(Path(temporary))
            placement = plan_placement(contract, capacity, interference)
            requests = list(_requests(contract))
            requests[-1] = replace(requests[-1], load_tier=0.8)
            with self.assertRaisesRegex(
                EdgeResourcePlanError, "one declared workload tier"
            ):
                build_resource_plan(
                    contract,
                    capacity,
                    interference,
                    placement,
                    requests,
                    "interference_dynamic",
                )

    def test_unknown_resource_plan_mode_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            contract, capacity, interference = _evidence(Path(temporary))
            placement = plan_placement(contract, capacity, interference)
            with self.assertRaises(EdgeResourcePlanError):
                build_resource_plan(
                    contract,
                    capacity,
                    interference,
                    placement,
                    (),
                    "invented",
                )


if __name__ == "__main__":
    unittest.main()
