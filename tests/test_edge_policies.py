from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import unittest

from costm.edge.contracts import (
    ADMISSION_POLICIES,
    BATCHING_POLICIES,
    INTERFERENCE_POLICIES,
    RESOURCE_POLICIES,
    ROUTING_POLICIES,
    SLO_POLICIES,
    STATE_POLICIES,
)
from costm.edge.policies import (
    BatchView,
    DispatchAction,
    RouteCandidate,
    admit,
    batch_reason,
    next_batch_flush_ms,
    select_dispatch,
    select_route,
    should_defer_inss_coarse,
    should_defer_spatial,
    should_defer_risk,
    validate_policy_registries,
)
from costm.edge.state import (
    EdgeStateError,
    ExportedModelState,
    NodeSnapshot,
    PeerStateCache,
)


def _model_state() -> ExportedModelState:
    return ExportedModelState(
        model_id="r50",
        queue_band=1,
        batch_fill_ratio=0.5,
        predicted_batch_wait_ms=1.0,
        predicted_queue_wait_ms=2.0,
        predicted_service_ms=4.0,
        predicted_interference=1.1,
        predicted_externality=0.2,
        temporal_pressure=0.4,
        current_sm=64,
        insertion_cost=0.8,
    )


def _snapshot(sequence: int = 1, exported_ms: float = 0.0) -> NodeSnapshot:
    return NodeSnapshot(
        node_id="server1",
        sequence=sequence,
        exported_ms=exported_ms,
        valid_until_ms=exported_ms + 10.0,
        physical_sm=128,
        free_sm=64,
        residual_memory_mb=20000,
        active_sm=64,
        context_switch_ms=0.07341,
        deployed_models=("r50",),
        models=(_model_state(),),
    )


def _candidate(
    node_id: str,
    *,
    local: bool,
    e2e: float,
    deadline: float = 20.0,
    queue: float = 1.0,
    externality: float = 0.0,
) -> RouteCandidate:
    return RouteCandidate(
        node_id=node_id,
        local=local,
        snapshot_age_ms=0.0 if local else 2.0,
        network_request_ms=0.0 if local else 4.0,
        batch_wait_ms=1.0,
        queue_wait_ms=queue,
        service_ms=4.0,
        context_switch_ms=0.0,
        interference=1.0,
        externality=externality,
        network_response_ms=0.0 if local else 4.0,
        predicted_e2e_ms=e2e,
        deadline_ms=deadline,
    )


class EdgeStatePolicyTests(unittest.TestCase):
    def test_peer_cache_exposes_only_delivered_valid_snapshots(self) -> None:
        cache = PeerStateCache("server0")
        snapshot = _snapshot()
        self.assertTrue(cache.deliver(snapshot, 1.0))
        self.assertFalse(cache.deliver(snapshot, 2.0))
        self.assertEqual(cache.visible(5.0, "partial_stale")[0].age_ms(5.0), 5.0)
        self.assertEqual(cache.visible(11.0, "partial_stale"), ())
        self.assertEqual(len(cache.visible(11.0, "oracle_state")), 1)
        self.assertEqual(cache.visible(5.0, "local_only"), ())
        with self.assertRaises(EdgeStateError):
            PeerStateCache("server1").deliver(snapshot, 1.0)

    def test_exported_state_is_immutable(self) -> None:
        snapshot = _snapshot()
        with self.assertRaises(FrozenInstanceError):
            snapshot.free_sm = 128

    def test_registry_matches_contract_policy_names(self) -> None:
        validate_policy_registries(
            {
                "routing": ROUTING_POLICIES,
                "batching": BATCHING_POLICIES,
                "resource": RESOURCE_POLICIES,
                "slo": SLO_POLICIES,
                "admission": ADMISSION_POLICIES,
                "state": STATE_POLICIES,
                "interference": INTERFERENCE_POLICIES,
            }
        )

    def test_marginal_route_uses_remote_only_to_avoid_miss_or_clear_hysteresis(self) -> None:
        local = _candidate("server0", local=True, e2e=25.0)
        remote = _candidate("server1", local=False, e2e=18.0)
        choice = select_route(
            "marginal_cost",
            (local, remote),
            min_gain_ms=2.0,
            slo_penalty=4.0,
        )
        self.assertEqual(choice.selected, remote)
        self.assertEqual(choice.reason, "remote_avoids_slo_miss")
        close_remote = _candidate("server1", local=False, e2e=14.5, queue=0.0)
        good_local = _candidate("server0", local=True, e2e=15.0, queue=10.0)
        held = select_route(
            "least_queue",
            (good_local, close_remote),
            min_gain_ms=2.0,
            slo_penalty=4.0,
        )
        self.assertEqual(held.selected, good_local)
        self.assertEqual(held.reason, "offload_gain_below_threshold")

    def test_no_local_replica_routes_to_delivered_remote(self) -> None:
        remote = _candidate("server4", local=False, e2e=12.0)
        choice = select_route(
            "marginal_cost", (remote,), min_gain_ms=0.2, slo_penalty=4.0
        )
        self.assertEqual(choice.selected, remote)
        self.assertEqual(choice.reason, "remote_required_no_local_replica")

    def test_predicted_finish_does_not_import_marginal_externality(self) -> None:
        faster = _candidate(
            "server1", local=False, e2e=6.0, externality=100.0
        )
        lower_externality = _candidate("server2", local=False, e2e=7.0)
        predicted = select_route(
            "predicted_finish",
            (faster, lower_externality),
            min_gain_ms=0.0,
            slo_penalty=4.0,
        )
        marginal = select_route(
            "marginal_cost",
            (faster, lower_externality),
            min_gain_ms=0.0,
            slo_penalty=4.0,
        )
        self.assertEqual(predicted.selected, faster)
        self.assertEqual(marginal.selected, lower_externality)

    def test_marginal_route_balances_small_miss_against_large_externality(self) -> None:
        feasible_but_disruptive = _candidate(
            "server0", local=False, e2e=19.9, externality=2.0
        )
        slight_miss = _candidate("server1", local=False, e2e=20.1)
        choice = select_route(
            "marginal_cost",
            (feasible_but_disruptive, slight_miss),
            min_gain_ms=0.0,
            slo_penalty=4.0,
        )
        self.assertEqual(choice.selected, slight_miss)

    def test_network_budget_route_accounts_for_network_before_compute(self) -> None:
        local = _candidate("server0", local=True, e2e=21.0, deadline=20.0)
        remote = _candidate("server1", local=False, e2e=18.0, deadline=20.0)
        choice = select_route(
            "network_budget",
            (local, remote),
            min_gain_ms=0.5,
            slo_penalty=4.0,
        )
        self.assertEqual(choice.selected, remote)
        self.assertEqual(choice.reason, "remote_avoids_slo_miss")

    def test_baseline_resource_policies_are_registered_and_deadline_ordered(self) -> None:
        urgent = DispatchAction(
            "urgent", 64, 4, 0.0, 10.0, 7.0, 1.0, 0.0, 0.0, 0.0, 64
        )
        relaxed = DispatchAction(
            "relaxed", 64, 4, 0.0, 30.0, 4.0, 1.0, 0.0, 0.0, 0.0, 64
        )
        self.assertEqual(
            select_dispatch(
                "static_mps", "deadline_aware", (urgent, relaxed), 0.0
            ),
            urgent,
        )
        self.assertEqual(
            select_dispatch(
                "inss_coarse", "deadline_aware", (urgent, relaxed), 0.0
            ),
            urgent,
        )
        self.assertEqual(
            select_dispatch(
                "exclusive", "deadline_aware", (urgent, relaxed), 0.0
            ),
            urgent,
        )

    def test_deadline_batch_flushes_before_timeout(self) -> None:
        view = BatchView(
            model_id="r50",
            now_ms=6.0,
            queue_items=2,
            batch_size=4,
            oldest_arrival_ms=0.0,
            earliest_deadline_ms=10.0,
            predicted_service_ms=4.0,
            response_ms=1.0,
            max_wait_ms=8.0,
        )
        self.assertEqual(batch_reason("deadline", view), "deadline")
        self.assertEqual(next_batch_flush_ms("deadline", view), 6.0)
        self.assertIsNone(batch_reason("full_only", view))
        full = BatchView(**{**view.__dict__, "queue_items": 4})
        self.assertEqual(batch_reason("full_only", full), "full")

    def test_deadline_batch_reserves_predicted_gpu_queue_time(self) -> None:
        view = BatchView(
            model_id="r50",
            now_ms=3.0,
            queue_items=1,
            batch_size=4,
            oldest_arrival_ms=0.0,
            earliest_deadline_ms=10.0,
            predicted_service_ms=3.0,
            response_ms=0.0,
            max_wait_ms=8.0,
            predicted_queue_wait_ms=4.0,
        )
        self.assertEqual(batch_reason("deadline", view), "deadline")
        self.assertEqual(next_batch_flush_ms("deadline", view), 3.0)
        self.assertIsNone(batch_reason("fixed_timeout", view))

    def test_resource_and_admission_policies_are_independent(self) -> None:
        urgent = DispatchAction(
            "bert", 64, 2, 0.0, 12.0, 8.0, 1.1, 0.3, 0.0, 2.0, 64
        )
        harmless = DispatchAction(
            "r50", 32, 4, 1.0, 40.0, 4.0, 1.0, 0.0, 0.0, 0.0, 96
        )
        self.assertEqual(
            select_dispatch("spatiotemporal", "deadline_aware", (urgent, harmless), 5.0),
            harmless,
        )
        self.assertEqual(
            select_dispatch("spatial_only", "deadline_aware", (urgent, harmless), 5.0),
            harmless,
        )
        choice = select_route(
            "marginal_cost",
            (_candidate("server0", local=True, e2e=25.0),),
            min_gain_ms=0.2,
            slo_penalty=4.0,
        )
        self.assertTrue(admit("accept_all", choice))
        self.assertFalse(admit("slo_guard", choice))

    def test_work_aware_dispatch_recovers_high_work_debt_only_after_aging(self) -> None:
        short = DispatchAction(
            "short",
            64,
            4,
            0.0,
            5.0,
            6.0,
            1.0,
            0.0,
            0.0,
            0.2,
            64,
            service_debt=0.2,
            recent_miss_debt=0.1,
        )
        long = replace(
            short,
            model_id="long",
            service_ms=6.1,
            temporal_debt=2.0,
            service_debt=2.0,
            recent_miss_debt=0.8,
        )
        self.assertEqual(
            select_dispatch(
                "risk_aware",
                "work_aware",
                (short, long),
                0.0,
                hold_limit_ms=0.0,
            ),
            long,
        )

    def test_work_aware_debt_does_not_reorder_feasible_requests(self) -> None:
        feasible = DispatchAction(
            "feasible", 64, 4, 0.0, 8.0, 6.0, 1.0, 0.0, 0.0, 0.0, 64
        )
        indebted = replace(
            feasible,
            model_id="indebted",
            service_debt=8.0,
            recent_miss_debt=4.0,
        )
        self.assertEqual(
            select_dispatch(
                "risk_aware",
                "work_aware",
                (feasible, indebted),
                0.0,
                hold_limit_ms=0.0,
            ),
            feasible,
        )

    def test_default_deadline_policy_ignores_risk_only_fields(self) -> None:
        first = DispatchAction(
            "a", 64, 4, 0.0, 8.0, 6.0, 1.0, 0.0, 0.0, 0.0, 64,
            tail_risk_externality=100.0,
        )
        second = replace(first, model_id="b", tail_risk_externality=0.0)
        self.assertEqual(
            select_dispatch(
                "spatiotemporal", "deadline_aware", (first, second), 0.0
            ),
            first,
        )

    def test_risk_guard_uses_expected_cost_when_both_tail_plans_miss(self) -> None:
        action = DispatchAction(
            "bert",
            64,
            4,
            0.0,
            10.0,
            5.0,
            1.0,
            0.0,
            0.0,
            0.0,
            64,
            tail_service_ms=12.0,
            tail_interference=1.0,
            model_deadline_ms=10.0,
        )
        self.assertFalse(
            should_defer_risk(
                action,
                now_ms=2.0,
                earliest_release_ms=2.0,
                serial_service_ms=6.0,
                serial_tail_service_ms=9.0,
                hold_limit_ms=8.0,
            )
        )

    def test_risk_aware_context_selection_uses_tail_feasibility(self) -> None:
        narrow = DispatchAction(
            "bert",
            48,
            4,
            0.0,
            12.0,
            6.0,
            1.0,
            0.0,
            0.0,
            0.0,
            80,
            tail_service_ms=13.0,
            tail_interference=1.0,
        )
        wide = replace(
            narrow,
            sm=96,
            service_ms=7.0,
            free_sm_after=32,
            tail_service_ms=9.0,
        )
        self.assertEqual(
            select_dispatch("risk_aware", "work_aware", (narrow, wide), 0.0),
            wide,
        )

    def test_dispatch_deadline_feasibility_includes_response_network_time(self) -> None:
        remote = DispatchAction(
            model_id="remote",
            sm=64,
            batch_items=4,
            oldest_arrival_ms=0.0,
            earliest_deadline_ms=2.2,
            service_ms=2.0,
            interference=1.0,
            externality=0.0,
            context_switch_ms=0.0,
            temporal_debt=0.0,
            free_sm_after=64,
            response_ms=3.0,
        )
        local = DispatchAction(
            model_id="local",
            sm=64,
            batch_items=4,
            oldest_arrival_ms=0.0,
            earliest_deadline_ms=10.0,
            service_ms=8.0,
            interference=1.0,
            externality=0.0,
            context_switch_ms=0.0,
            temporal_debt=0.0,
            free_sm_after=64,
        )
        self.assertEqual(remote.predicted_finish_ms, 2.0)
        self.assertEqual(remote.predicted_e2e_finish_ms, 5.0)
        self.assertEqual(remote.predicted_slo_finish_ms, 5.0)
        self.assertEqual(
            select_dispatch(
                "spatiotemporal", "deadline_aware", (remote, local), 0.0
            ),
            local,
        )

    def test_spatial_guard_waits_only_when_weighted_completion_improves(self) -> None:
        action = DispatchAction(
            "bert", 64, 4, 1.0, 40.0, 12.0, 1.2, 4.0, 0.0, 0.0, 64
        )
        self.assertTrue(
            should_defer_spatial(
                action,
                now_ms=5.0,
                earliest_release_ms=4.0,
                serial_service_ms=6.0,
                hold_limit_ms=8.0,
            )
        )
        self.assertTrue(
            should_defer_spatial(
                action,
                now_ms=10.0,
                earliest_release_ms=4.0,
                serial_service_ms=6.0,
                hold_limit_ms=8.0,
            )
        )

        weighted = DispatchAction(
            "r50", 64, 4, 0.0, 40.0, 6.0, 1.0, 2.0, 0.0, 0.0, 64
        )
        self.assertFalse(
            should_defer_spatial(
                weighted,
                now_ms=0.0,
                earliest_release_ms=3.0,
                serial_service_ms=4.0,
                hold_limit_ms=8.0,
            )
        )
        interfered = replace(weighted, interference=1.2)
        self.assertEqual(
            interfered.predicted_slo_finish_ms,
            interfered.predicted_e2e_finish_ms,
        )

    def test_inss_coarse_guard_only_allows_slo_safe_overlap(self) -> None:
        action = DispatchAction(
            "bert", 64, 4, 0.0, 20.0, 8.0, 1.1, 50.0, 0.0, 0.0, 64
        )
        self.assertFalse(should_defer_inss_coarse(action, now_ms=0.0))
        self.assertTrue(
            should_defer_inss_coarse(
                replace(action, earliest_deadline_ms=8.0), now_ms=0.0
            )
        )
        self.assertTrue(
            should_defer_inss_coarse(
                replace(action, incumbent_slo_losses=1), now_ms=0.0
            )
        )

    def test_risk_guard_defers_only_for_a_tail_deadline_flip(self) -> None:
        action = DispatchAction(
            "bert",
            64,
            4,
            0.0,
            12.0,
            8.0,
            1.0,
            0.0,
            0.0,
            1.0,
            64,
            tail_service_ms=11.0,
            tail_interference=1.0,
            tail_risk_externality=0.5,
            model_deadline_ms=12.0,
        )
        self.assertTrue(
            should_defer_risk(
                action,
                now_ms=2.0,
                earliest_release_ms=2.0,
                serial_service_ms=7.0,
                serial_tail_service_ms=7.0,
                hold_limit_ms=8.0,
            )
        )
        harmless = replace(
            action,
            earliest_deadline_ms=20.0,
            tail_risk_externality=0.0,
            oldest_arrival_ms=-10.0,
        )
        self.assertFalse(
            should_defer_risk(
                harmless,
                now_ms=2.0,
                earliest_release_ms=2.0,
                serial_service_ms=9.0,
                serial_tail_service_ms=10.0,
                hold_limit_ms=8.0,
            )
        )
    def test_deadline_dispatch_selects_context_before_model_urgency(self) -> None:
        slow = DispatchAction(
            "bert", 64, 4, 0.0, 40.0, 25.0, 1.0, 0.0, 0.0, 0.0, 64
        )
        fast = replace(slow, sm=128, service_ms=15.0, free_sm_after=0)
        self.assertEqual(
            select_dispatch(
                "spatiotemporal", "deadline_aware", (slow, fast), 0.0
            ),
            fast,
        )

    def test_spatial_guard_protects_more_incumbent_slos_than_it_saves(self) -> None:
        action = DispatchAction(
            model_id="bert",
            sm=64,
            batch_items=4,
            oldest_arrival_ms=0.0,
            earliest_deadline_ms=6.0,
            service_ms=5.0,
            interference=1.0,
            externality=0.0,
            context_switch_ms=0.0,
            temporal_debt=0.0,
            free_sm_after=64,
            incumbent_slo_losses=4,
        )
        self.assertTrue(
            should_defer_spatial(
                action,
                now_ms=0.0,
                earliest_release_ms=4.0,
                serial_service_ms=4.0,
                hold_limit_ms=8.0,
            )
        )
        self.assertFalse(
            should_defer_spatial(
                replace(action, incumbent_slo_losses=3),
                now_ms=0.0,
                earliest_release_ms=4.0,
                serial_service_ms=4.0,
                hold_limit_ms=8.0,
            )
        )


if __name__ == "__main__":
    unittest.main()
