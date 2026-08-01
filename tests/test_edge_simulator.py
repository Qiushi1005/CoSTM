from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from costm.edge.placement import plan_placement
from costm.edge.presets import apply_preset
from costm.edge.resources import build_resource_plan
from costm.edge.simulator import simulate_edge
from costm.edge.workload import EdgeRequest
from tests.test_edge_placement import _evidence


def _request(contract, request_id: str, node_id: str, model_id: str, arrival: float):
    deadline = contract.model(model_id).deadline_ms
    return EdgeRequest(
        request_id=request_id,
        ingress_node=node_id,
        model_id=model_id,
        arrival_ms=arrival,
        deadline_ms=deadline,
        absolute_deadline_ms=arrival + deadline,
        load_tier=0.4,
    )


def _setup(root: Path, **policy_changes):
    contract, capacity, interference = _evidence(root)
    contract = replace(
        contract,
        workload=replace(contract.workload, duration_seconds=0.1),
        policies=replace(contract.policies, **policy_changes),
    )
    placement = plan_placement(contract, capacity, interference)
    return contract, capacity, interference, placement


class EdgeSimulatorTests(unittest.TestCase):
    def test_static_mps_uses_only_provisioned_contexts_and_keeps_real_interference(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            contract, capacity, interference, placement = _setup(Path(temporary))
            contract = apply_preset(contract, "ablation_l0_c0")
            placement = plan_placement(
                contract, capacity, interference, policy="load_only"
            )
            node = next(
                node
                for node in contract.nodes
                if len(placement.models_for_node(node.node_id)) >= 2
            )
            first, second = placement.models_for_node(node.node_id)[:2]
            requests = tuple(
                _request(
                    contract,
                    f"static-{model_id}-{index}",
                    node.node_id,
                    model_id,
                    0.1,
                )
                for model_id in (first, second)
                for index in range(contract.model(model_id).batch_size)
            )
            resource_plan = build_resource_plan(
                contract,
                capacity,
                interference,
                placement,
                requests,
                "equal_static",
            )
            result = simulate_edge(
                contract,
                capacity,
                interference,
                placement,
                requests,
                resource_plan,
            )
        self.assertEqual(
            {int(row["sm"]) for row in result.batch_rows},
            {
                resource_plan.quota(node.node_id, first),
                resource_plan.quota(node.node_id, second),
            },
        )
        self.assertTrue(
            any(int(row["running_batches"]) == 2 for row in result.resource_rows)
        )
        self.assertTrue(
            any(float(row["mean_slowdown"]) > 1.0 for row in result.batch_rows)
        )

    def test_jellyfish_exclusive_worker_runs_one_full_gpu_batch_at_a_time(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            contract, capacity, interference, placement = _setup(Path(temporary))
            contract = apply_preset(contract, "jellyfish_adapted")
            placement = plan_placement(
                contract, capacity, interference, policy="load_only"
            )
            node = next(
                node
                for node in contract.nodes
                if len(placement.models_for_node(node.node_id)) >= 2
            )
            requests = tuple(
                _request(
                    contract,
                    f"exclusive-{model_id}-{index}",
                    node.node_id,
                    model_id,
                    0.1,
                )
                for model_id in placement.models_for_node(node.node_id)[:2]
                for index in range(contract.model(model_id).batch_size)
            )
            result = simulate_edge(
                contract, capacity, interference, placement, requests
            )
        self.assertTrue(
            all(int(row["running_batches"]) <= 1 for row in result.resource_rows)
        )
        self.assertTrue(all(int(row["sm"]) == 128 for row in result.batch_rows))

    def test_dynamic_coarse_plan_changes_only_future_batch_quota(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            contract, capacity, interference, placement = _setup(Path(temporary))
            contract = apply_preset(contract, "jsas_mtmgs_adapted")
            placement = plan_placement(
                contract, capacity, interference, policy="load_only"
            )
            model_id = placement.models_for_node(contract.nodes[0].node_id)[0]
            node_id = contract.nodes[0].node_id
            requests = tuple(
                _request(
                    contract,
                    f"quota-{index}",
                    node_id,
                    model_id,
                    0.1,
                )
                for index in range(contract.model(model_id).batch_size * 12)
            )
            resource_plan = build_resource_plan(
                contract,
                capacity,
                interference,
                placement,
                requests,
                "demand_dynamic",
            )
            result = simulate_edge(
                contract,
                capacity,
                interference,
                placement,
                requests,
                resource_plan,
            )
        changes = [
            row for row in result.resource_rows if row["event"] == "quota_change"
        ]
        self.assertTrue(changes)
        self.assertTrue(
            all(int(row["old_sm"]) != int(row["new_sm"]) for row in changes)
        )

    def test_inss_coarse_does_not_call_costm_joint_pair_planner(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            contract, capacity, interference, placement = _setup(Path(temporary))
            contract = apply_preset(contract, "inss_adapted")
            node = next(
                node
                for node in contract.nodes
                if len(placement.models_for_node(node.node_id)) >= 2
            )
            first, second = placement.models_for_node(node.node_id)[:2]
            requests = tuple(
                _request(
                    contract,
                    f"inss-{model_id}-{index}",
                    node.node_id,
                    model_id,
                    0.1,
                )
                for model_id in (first, second)
                for index in range(contract.model(model_id).batch_size)
            )
            plan = build_resource_plan(
                contract,
                capacity,
                interference,
                placement,
                requests,
                "interference_dynamic",
            )
            with mock.patch(
                "costm.edge.simulator._NodeController._beneficial_initial_pair",
                side_effect=AssertionError("CoSTM pair planner used by InSS"),
            ):
                result = simulate_edge(
                    contract, capacity, interference, placement, requests, plan
                )
        self.assertEqual({row["status"] for row in result.request_rows}, {"completed"})

    def test_spatiotemporal_policy_rejects_a_pair_with_negative_net_value(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            contract, capacity, interference, placement = _setup(Path(temporary))
            node = next(
                node
                for node in contract.nodes
                if len(placement.models_for_node(node.node_id)) >= 2
            )
            first, second = placement.models_for_node(node.node_id)[:2]
            requests = tuple(
                _request(
                    contract,
                    f"pair-{model_id}-{index}",
                    node.node_id,
                    model_id,
                    0.1,
                )
                for model_id in (first, second)
                for index in range(contract.model(model_id).batch_size)
            )
            result = simulate_edge(
                contract, capacity, interference, placement, requests
            )
        self.assertEqual(
            max(int(row["running_batches"]) for row in result.resource_rows), 1
        )
        self.assertTrue(all(int(row["sm"]) == 128 for row in result.batch_rows))

    def test_risk_aware_policy_runs_end_to_end_without_overcommit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            contract, capacity, interference, placement = _setup(
                Path(temporary),
                resource="risk_aware",
                interference="confidence_aware",
                slo="work_aware",
            )
            node = next(
                node
                for node in contract.nodes
                if len(placement.models_for_node(node.node_id)) >= 3
            )
            requests = tuple(
                _request(
                    contract,
                    f"risk-{model_id}-{index}",
                    node.node_id,
                    model_id,
                    0.1 + 0.05 * index,
                )
                for model_id in placement.models_for_node(node.node_id)[:3]
                for index in range(contract.model(model_id).batch_size * 2)
            )
            result = simulate_edge(
                contract, capacity, interference, placement, requests
            )
        self.assertEqual({row["status"] for row in result.request_rows}, {"completed"})
        self.assertTrue(
            all(int(row["active_sm"]) <= node.physical_sm for row in result.resource_rows)
        )
        self.assertTrue(
            all(int(row["running_batches"]) <= 2 for row in result.resource_rows)
        )

    def test_pairwise_interference_evidence_never_drives_three_way_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            contract, capacity, interference, placement = _setup(Path(temporary))
            node = next(
                node
                for node in contract.nodes
                if len(placement.models_for_node(node.node_id)) >= 3
            )
            requests = tuple(
                _request(
                    contract,
                    f"bounded-{model_id}-{index}",
                    node.node_id,
                    model_id,
                    0.1,
                )
                for model_id in placement.models_for_node(node.node_id)[:3]
                for index in range(contract.model(model_id).batch_size)
            )
            result = simulate_edge(
                contract, capacity, interference, placement, requests
            )
        self.assertTrue(
            all(int(row["running_batches"]) <= 2 for row in result.resource_rows)
        )

    def test_partial_batch_waits_then_executes_before_deadline(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            contract, capacity, interference, placement = _setup(Path(temporary))
            model_id = "model-0"
            node_id = placement.nodes_for_model(model_id)[0]
            requests = (
                _request(contract, "request-0", node_id, model_id, 0.1),
                _request(contract, "request-1", node_id, model_id, 0.2),
            )
            result = simulate_edge(contract, capacity, interference, placement, requests)
        self.assertEqual(len(result.request_rows), 2)
        self.assertEqual({row["status"] for row in result.request_rows}, {"completed"})
        self.assertEqual(len(result.batch_rows), 1)
        batch = result.batch_rows[0]
        self.assertEqual(batch["items"], 2)
        self.assertEqual(batch["max_batch"], 4)
        self.assertEqual(batch["dispatch_reason"], "timeout")
        self.assertEqual(batch["fill_ratio"], 0.5)
        for row in result.request_rows:
            self.assertGreater(float(row["batch_wait_ms"]), 0.0)
            self.assertTrue(row["within_slo"])

    def test_ready_batch_does_not_sleep_after_resource_forecast_improves(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            contract, capacity, interference, placement = _setup(
                Path(temporary), resource="temporal_only", routing="local_only"
            )
            node = next(
                node
                for node in contract.nodes
                if len(placement.models_for_node(node.node_id)) >= 2
            )
            blocker, waiting = placement.models_for_node(node.node_id)[:2]
            requests = tuple(
                _request(
                    contract,
                    f"blocker-{index}",
                    node.node_id,
                    blocker,
                    0.1,
                )
                for index in range(contract.model(blocker).batch_size)
            ) + (
                replace(
                    _request(contract, "waiting", node.node_id, waiting, 0.2),
                    deadline_ms=5.0,
                    absolute_deadline_ms=5.2,
                ),
            )
            result = simulate_edge(
                contract, capacity, interference, placement, requests
            )

        waiting_row = next(
            row for row in result.request_rows if row["request_id"] == "waiting"
        )
        self.assertEqual(waiting_row["status"], "completed")
        self.assertLessEqual(float(waiting_row["batch_wait_ms"]), 4.0)
        self.assertEqual(
            next(
                row
                for row in result.batch_rows
                if row["batch_id"] == waiting_row["batch_id"]
            )["dispatch_reason"],
            "deadline",
        )

    def test_missing_local_replica_is_offloaded_with_full_network_cost(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            contract, capacity, interference, placement = _setup(Path(temporary))
            model_id = "model-0"
            replicas = set(placement.nodes_for_model(model_id))
            ingress = next(node.node_id for node in contract.nodes if node.node_id not in replicas)
            result = simulate_edge(
                contract,
                capacity,
                interference,
                placement,
                (_request(contract, "remote-0", ingress, model_id, 0.1),),
            )
        row = result.request_rows[0]
        self.assertTrue(row["offloaded"])
        self.assertIn(row["target_node"], replicas)
        self.assertAlmostEqual(
            float(row["network_request_ms"]) + float(row["network_response_ms"]),
            contract.offload_total_ms,
        )
        self.assertGreaterEqual(float(row["e2e_ms"]), contract.offload_total_ms)
        selected = next(item for item in result.routing_rows if item["selected"])
        self.assertGreaterEqual(float(selected["snapshot_age_ms"]), 0.0)
        self.assertEqual(selected["reason"], "remote_required_no_local_replica")

    def test_busy_local_quote_uses_context_available_after_release(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            contract, capacity, interference, placement = _setup(Path(temporary))
            model_id = "model-0"
            node_id = placement.nodes_for_model(model_id)[0]
            requests = tuple(
                replace(
                    _request(contract, f"busy-{index}", node_id, model_id, 0.1),
                    deadline_ms=2.2,
                    absolute_deadline_ms=2.3,
                )
                for index in range(contract.model(model_id).batch_size)
            ) + (_request(contract, "after-release", node_id, model_id, 0.2),)
            result = simulate_edge(
                contract, capacity, interference, placement, requests
            )
        quote = next(
            row
            for row in result.routing_rows
            if row["request_id"] == "after-release"
            and row["candidate_node"] == node_id
        )
        full_sm = max(contract.model(model_id).sm_choices)
        self.assertAlmostEqual(
            float(quote["service_ms"]),
            capacity.model(model_id).context(full_sm).p95_ms,
        )

    def test_spatial_overlap_applies_directional_slowdown_and_never_overcommits(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            contract, capacity, interference, placement = _setup(
                Path(temporary), resource="spatial_only", interference="none"
            )
            node = next(
                node
                for node in contract.nodes
                if len(placement.models_for_node(node.node_id)) >= 2
            )
            first, second = placement.models_for_node(node.node_id)[:2]
            requests = []
            for model_id in (first, second):
                for index in range(contract.model(model_id).batch_size):
                    requests.append(
                        _request(
                            contract,
                            f"{model_id}-{index}",
                            node.node_id,
                            model_id,
                            0.1,
                        )
                    )
            result = simulate_edge(contract, capacity, interference, placement, requests)
        self.assertTrue(
            any(int(row["running_batches"]) >= 2 for row in result.resource_rows)
        )
        self.assertTrue(
            any(float(row["mean_slowdown"]) > 1.0 for row in result.batch_rows)
        )
        self.assertTrue(
            all(int(row["active_sm"]) <= 128 for row in result.resource_rows)
        )
        self.assertEqual(
            {row["status"] for row in result.request_rows}, {"completed"}
        )

    def test_full_only_ablation_accounts_for_unfilled_batch_as_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            contract, capacity, interference, placement = _setup(
                Path(temporary), batching="full_only"
            )
            model_id = "model-0"
            node_id = placement.nodes_for_model(model_id)[0]
            result = simulate_edge(
                contract,
                capacity,
                interference,
                placement,
                (_request(contract, "partial-0", node_id, model_id, 0.1),),
            )
        self.assertEqual(result.request_rows[0]["status"], "timed_out")
        self.assertFalse(result.request_rows[0]["within_slo"])
        self.assertEqual(result.batch_rows, ())

    def test_all_state_deliveries_follow_their_exports(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            contract, capacity, interference, placement = _setup(Path(temporary))
            model_id = "model-0"
            node_id = placement.nodes_for_model(model_id)[0]
            result = simulate_edge(
                contract,
                capacity,
                interference,
                placement,
                (_request(contract, "state-0", node_id, model_id, 10.1),),
            )
        deliveries = [row for row in result.state_rows if row["event"] == "delivery"]
        self.assertTrue(deliveries)
        self.assertTrue(
            all(float(row["event_ms"]) >= float(row["exported_ms"]) for row in deliveries)
        )
        self.assertEqual(len(result.request_rows), 1)


if __name__ == "__main__":
    unittest.main()
