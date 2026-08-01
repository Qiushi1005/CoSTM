"""Small replaceable policy functions used by the edge event engine."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Mapping, Sequence


# Both service and directional slowdown estimates are P95 inputs. A second
# blanket multiplier would double-count tail protection; overlap still has to
# preserve request-weighted completion and predicted SLO attainment.
SPATIAL_SERVICE_HEADROOM = 1.0


class EdgePolicyError(ValueError):
    """Raised when a policy receives no legal deterministic decision."""


@dataclass(frozen=True)
class RouteCandidate:
    node_id: str
    local: bool
    snapshot_age_ms: float
    network_request_ms: float
    batch_wait_ms: float
    queue_wait_ms: float
    service_ms: float
    context_switch_ms: float
    interference: float
    externality: float
    network_response_ms: float
    predicted_e2e_ms: float
    deadline_ms: float
    incumbent_slo_losses: int = 0

    @property
    def within_slo(self) -> bool:
        return self.predicted_e2e_ms <= self.deadline_ms

    def marginal_cost(self, slo_penalty: float) -> float:
        normalized = self.predicted_e2e_ms / self.deadline_ms
        violation = max(0.0, normalized - 1.0)
        # ``externality`` is already normalized by each affected request's
        # deadline.  Keeping all terms dimensionless prevents a few
        # milliseconds of incumbent delay from overwhelming the E2E term.
        return (
            normalized
            + slo_penalty * violation
            + slo_penalty * self.incumbent_slo_losses
            + self.externality
        )


@dataclass(frozen=True)
class RouteChoice:
    selected: RouteCandidate | None
    reason: str
    candidates: tuple[RouteCandidate, ...]


@dataclass(frozen=True)
class BatchView:
    model_id: str
    now_ms: float
    queue_items: int
    batch_size: int
    oldest_arrival_ms: float
    earliest_deadline_ms: float
    predicted_service_ms: float
    response_ms: float
    max_wait_ms: float
    predicted_queue_wait_ms: float = 0.0


@dataclass(frozen=True)
class DispatchAction:
    model_id: str
    sm: int
    batch_items: int
    oldest_arrival_ms: float
    earliest_deadline_ms: float
    service_ms: float
    interference: float
    externality: float
    context_switch_ms: float
    temporal_debt: float
    free_sm_after: int
    response_ms: float = 0.0
    incumbent_slo_losses: int = 0
    tail_service_ms: float = 0.0
    tail_interference: float = 0.0
    tail_externality: float = 0.0
    tail_risk_externality: float = 0.0
    service_debt: float = 0.0
    recent_miss_debt: float = 0.0
    backlog_items: int = 0
    model_deadline_ms: float = 0.0
    interference_provenance: str = "disabled"

    @property
    def predicted_finish_ms(self) -> float:
        return self.service_ms * self.interference + self.context_switch_ms

    @property
    def predicted_e2e_finish_ms(self) -> float:
        return self.predicted_finish_ms + self.response_ms

    @property
    def predicted_slo_finish_ms(self) -> float:
        service = self.predicted_finish_ms
        if self.interference > 1.0 + 1e-9:
            service *= SPATIAL_SERVICE_HEADROOM
        return service + self.response_ms

    @property
    def predicted_tail_finish_ms(self) -> float:
        service = self.tail_service_ms if self.tail_service_ms > 0.0 else self.service_ms
        interference = (
            self.tail_interference if self.tail_interference > 0.0 else self.interference
        )
        return service * interference + self.context_switch_ms

    @property
    def predicted_tail_e2e_finish_ms(self) -> float:
        return self.predicted_tail_finish_ms + self.response_ms

    def tail_risk(self, now_ms: float) -> float:
        deadline = (
            self.model_deadline_ms
            if self.model_deadline_ms > 0.0
            else max(self.earliest_deadline_ms - self.oldest_arrival_ms, 1e-9)
        )
        remaining = self.earliest_deadline_ms - now_ms
        return max(0.0, self.predicted_tail_e2e_finish_ms - remaining) / deadline


def _local(candidates: Sequence[RouteCandidate]) -> RouteCandidate | None:
    rows = [row for row in candidates if row.local]
    if len(rows) > 1:
        raise EdgePolicyError("routing has more than one local candidate")
    return rows[0] if rows else None


def _select_route_local(
    candidates: Sequence[RouteCandidate], _: float, __: float
) -> RouteChoice:
    selected = _local(candidates)
    return RouteChoice(selected, "local_only" if selected else "no_local_replica", tuple(candidates))


def _select_route_queue(
    candidates: Sequence[RouteCandidate], min_gain_ms: float, _: float
) -> RouteChoice:
    if not candidates:
        return RouteChoice(None, "no_replica", ())
    selected = min(
        candidates,
        key=lambda row: (
            row.network_request_ms + row.batch_wait_ms + row.queue_wait_ms,
            row.predicted_e2e_ms,
            not row.local,
            row.node_id,
        ),
    )
    return _offload_hysteresis(candidates, selected, min_gain_ms, "least_queue")


def _select_route_marginal(
    candidates: Sequence[RouteCandidate], min_gain_ms: float, slo_penalty: float
) -> RouteChoice:
    if not candidates:
        return RouteChoice(None, "no_replica", ())
    selected = min(
        candidates,
        key=lambda row: (
            row.marginal_cost(slo_penalty),
            row.predicted_e2e_ms,
            not row.within_slo,
            row.interference,
            not row.local,
            row.node_id,
        ),
    )
    return _offload_hysteresis(candidates, selected, min_gain_ms, "marginal_cost")


def _select_route_predicted_finish(
    candidates: Sequence[RouteCandidate], min_gain_ms: float, _: float
) -> RouteChoice:
    if not candidates:
        return RouteChoice(None, "no_replica", ())
    selected = min(
        candidates,
        key=lambda row: (
            not row.within_slo,
            row.predicted_e2e_ms,
            row.interference,
            not row.local,
            row.node_id,
        ),
    )
    return _offload_hysteresis(candidates, selected, min_gain_ms, "predicted_finish")


def _select_route_network_budget(
    candidates: Sequence[RouteCandidate], min_gain_ms: float, _: float
) -> RouteChoice:
    if not candidates:
        return RouteChoice(None, "no_replica", ())

    def score(row: RouteCandidate) -> tuple[object, ...]:
        network = row.network_request_ms + row.network_response_ms
        compute_budget = max(row.deadline_ms - network, 1e-9)
        predicted_compute = max(0.0, row.predicted_e2e_ms - network)
        return (
            predicted_compute > compute_budget,
            predicted_compute / compute_budget,
            row.predicted_e2e_ms,
            network,
            not row.local,
            row.node_id,
        )

    selected = min(candidates, key=score)
    return _offload_hysteresis(candidates, selected, min_gain_ms, "network_budget")


def _offload_hysteresis(
    candidates: Sequence[RouteCandidate],
    selected: RouteCandidate,
    min_gain_ms: float,
    policy: str,
) -> RouteChoice:
    local = _local(candidates)
    if selected.local:
        reason = "local_meets_slo" if selected.within_slo else "local_best"
        return RouteChoice(selected, reason, tuple(candidates))
    if local is not None:
        avoids_miss = not local.within_slo and selected.within_slo
        gain = local.predicted_e2e_ms - selected.predicted_e2e_ms
        if not avoids_miss and gain < min_gain_ms:
            return RouteChoice(local, "offload_gain_below_threshold", tuple(candidates))
        reason = "remote_avoids_slo_miss" if avoids_miss else f"remote_{policy}"
    else:
        reason = "remote_required_no_local_replica"
    return RouteChoice(selected, reason, tuple(candidates))


ROUTING_REGISTRY: Mapping[
    str, Callable[[Sequence[RouteCandidate], float, float], RouteChoice]
] = {
    "local_only": _select_route_local,
    "least_queue": _select_route_queue,
    "marginal_cost": _select_route_marginal,
    "predicted_finish": _select_route_predicted_finish,
    "network_budget": _select_route_network_budget,
}


def select_route(
    policy: str,
    candidates: Sequence[RouteCandidate],
    *,
    min_gain_ms: float,
    slo_penalty: float,
) -> RouteChoice:
    try:
        function = ROUTING_REGISTRY[policy]
    except KeyError as error:
        raise EdgePolicyError(f"unknown routing policy: {policy}") from error
    return function(tuple(candidates), min_gain_ms, slo_penalty)


def batch_reason(policy: str, view: BatchView) -> str | None:
    if view.queue_items <= 0:
        return None
    if view.queue_items >= view.batch_size:
        return "full"
    if policy == "full_only":
        return None
    if policy not in {"deadline", "fixed_timeout"}:
        raise EdgePolicyError(f"unknown batching policy: {policy}")
    if view.now_ms >= view.oldest_arrival_ms + view.max_wait_ms:
        return "timeout"
    if policy == "deadline" and view.now_ms >= (
        view.earliest_deadline_ms
        - view.predicted_queue_wait_ms
        - view.predicted_service_ms
        - view.response_ms
    ):
        return "deadline"
    return None


def next_batch_flush_ms(policy: str, view: BatchView) -> float | None:
    if view.queue_items <= 0 or view.queue_items >= view.batch_size:
        return view.now_ms if view.queue_items else None
    if policy == "full_only":
        return None
    timeout = view.oldest_arrival_ms + view.max_wait_ms
    if policy == "fixed_timeout":
        return max(view.now_ms, timeout)
    if policy == "deadline":
        deadline = (
            view.earliest_deadline_ms
            - view.predicted_queue_wait_ms
            - view.predicted_service_ms
            - view.response_ms
        )
        return max(view.now_ms, min(timeout, deadline))
    raise EdgePolicyError(f"unknown batching policy: {policy}")


def _dispatch_score(
    action: DispatchAction,
    now_ms: float,
    slo_policy: str,
    hold_limit_ms: float,
    *,
    risk_aware: bool = False,
) -> tuple[float, ...]:
    finish = action.predicted_slo_finish_ms
    aged = now_ms - action.oldest_arrival_ms >= hold_limit_ms
    if slo_policy == "deadline_aware" and not risk_aware:
        remaining = action.earliest_deadline_ms - now_ms
        feasible = finish <= remaining
        normalized_laxity = (remaining - finish) / max(finish, 1e-9)
        urgency = normalized_laxity if feasible else -action.temporal_debt
    elif slo_policy in {"deadline_aware", "work_aware"}:
        remaining = action.earliest_deadline_ms - now_ms
        selected_finish = finish
        deadline = (
            action.model_deadline_ms
            if action.model_deadline_ms > 0.0
            else max(action.earliest_deadline_ms - action.oldest_arrival_ms, 1e-9)
        )
        feasible = selected_finish <= remaining
        normalized_laxity = (remaining - selected_finish) / deadline
        if feasible:
            urgency = normalized_laxity
        elif slo_policy == "work_aware":
            recovery_credit = 0.0
            if aged:
                recovery_credit = 0.05 * min(
                    action.service_debt, 2.0
                ) + 0.05 * min(action.recent_miss_debt, 1.0)
            expected_risk = max(0.0, selected_finish - remaining) / deadline
            urgency = -expected_risk - recovery_credit
        else:
            urgency = -action.temporal_debt
    elif slo_policy == "fifo":
        feasible = True
        urgency = action.oldest_arrival_ms
    else:
        raise EdgePolicyError(f"unknown SLO policy: {slo_policy}")
    recover_starved = slo_policy == "work_aware" and aged and not feasible
    return (
        float(not aged),
        float(not feasible),
        float(action.incumbent_slo_losses),
        urgency,
        action.tail_risk_externality
        if risk_aware or slo_policy == "work_aware"
        else 0.0,
        -action.service_debt if recover_starved else 0.0,
        -action.recent_miss_debt if recover_starved else 0.0,
        action.predicted_e2e_finish_ms + action.externality,
        action.interference,
        -action.temporal_debt,
        -action.batch_items,
        action.model_id,
        action.sm,
    )


def select_dispatch(
    resource_policy: str,
    slo_policy: str,
    actions: Sequence[DispatchAction],
    now_ms: float,
    *,
    hold_limit_ms: float = math.inf,
) -> DispatchAction | None:
    if not actions:
        return None
    if resource_policy in {"spatiotemporal", "risk_aware", "inss_coarse"}:
        # Context alternatives for one ready batch are resource choices, not
        # independent jobs.  Select the best context per model before comparing
        # deadline urgency; otherwise a slower context appears artificially
        # urgent because it has less predicted laxity.
        by_model: dict[str, list[DispatchAction]] = {}
        for action in actions:
            by_model.setdefault(action.model_id, []).append(action)
        risk_aware = resource_policy == "risk_aware"
        if risk_aware:
            selected_actions = tuple(
                min(
                    candidates,
                    key=lambda row: (
                        now_ms + row.predicted_slo_finish_ms
                        > row.earliest_deadline_ms,
                        now_ms + row.predicted_tail_e2e_finish_ms
                        > row.earliest_deadline_ms,
                        row.incumbent_slo_losses,
                        row.batch_items * row.predicted_e2e_finish_ms
                        + row.externality,
                        row.tail_risk(now_ms) + row.tail_risk_externality,
                        row.interference,
                        -row.sm,
                    ),
                )
                for candidates in by_model.values()
            )
        else:
            selected_actions = tuple(
                min(
                    candidates,
                    key=lambda row: (
                        now_ms + row.predicted_slo_finish_ms
                        > row.earliest_deadline_ms,
                        row.incumbent_slo_losses,
                        row.batch_items * row.predicted_slo_finish_ms
                        + row.externality,
                        row.interference,
                        -row.sm,
                    ),
                )
                for candidates in by_model.values()
            )
        return min(
            selected_actions,
            key=lambda row: _dispatch_score(
                row,
                now_ms,
                slo_policy,
                hold_limit_ms,
                risk_aware=risk_aware,
            ),
        )
    if resource_policy == "static_mps":
        return min(
            actions,
            key=lambda row: _dispatch_score(
                row, now_ms, slo_policy, hold_limit_ms
            ),
        )
    if resource_policy == "spatial_only":
        return min(
            actions,
            key=lambda row: (
                row.externality,
                row.interference,
                row.predicted_finish_ms,
                row.oldest_arrival_ms,
                row.model_id,
                row.sm,
            ),
        )
    if resource_policy in {"temporal_only", "exclusive"}:
        full_sm = max(row.sm for row in actions)
        full_actions = [row for row in actions if row.sm == full_sm]
        return min(
            full_actions,
            key=lambda row: _dispatch_score(row, now_ms, slo_policy, hold_limit_ms),
        )
    raise EdgePolicyError(f"unknown resource policy: {resource_policy}")


def should_defer_spatial(
    action: DispatchAction,
    *,
    now_ms: float,
    earliest_release_ms: float,
    serial_service_ms: float,
    hold_limit_ms: float,
) -> bool:
    """Prefer waiting unless request-weighted overlap saves completion or DDL cost."""

    if earliest_release_ms <= 0.0:
        return False
    concurrent = action.predicted_slo_finish_ms
    serial = earliest_release_ms + serial_service_ms + action.response_ms
    concurrent_meets = now_ms + concurrent <= action.earliest_deadline_ms
    serial_meets = now_ms + serial <= action.earliest_deadline_ms
    if concurrent_meets and not serial_meets:
        return action.incumbent_slo_losses >= action.batch_items
    if serial_meets and not concurrent_meets:
        return True
    serial_cost = action.batch_items * serial
    concurrent_cost = action.batch_items * concurrent + action.externality
    if action.incumbent_slo_losses:
        return True
    return concurrent_cost > serial_cost


def should_defer_inss_coarse(
    action: DispatchAction,
    *,
    now_ms: float,
) -> bool:
    """Admit coarse overlap only when both predicted SLOs remain feasible."""

    newcomer_misses = (
        now_ms + action.predicted_slo_finish_ms > action.earliest_deadline_ms
    )
    return newcomer_misses or action.incumbent_slo_losses > 0


def should_defer_risk(
    action: DispatchAction,
    *,
    now_ms: float,
    earliest_release_ms: float,
    serial_service_ms: float,
    serial_tail_service_ms: float,
    hold_limit_ms: float,
) -> bool:
    if earliest_release_ms <= 0.0:
        return False
    remaining = action.earliest_deadline_ms - now_ms
    serial_expected = earliest_release_ms + serial_service_ms + action.response_ms
    serial_tail = earliest_release_ms + serial_tail_service_ms + action.response_ms
    concurrent_expected = action.predicted_e2e_finish_ms
    concurrent_tail = action.predicted_tail_e2e_finish_ms
    serial_expected_meets = serial_expected <= remaining
    concurrent_expected_meets = concurrent_expected <= remaining
    serial_meets = serial_tail <= remaining
    concurrent_meets = concurrent_tail <= remaining
    aged = now_ms - action.oldest_arrival_ms >= hold_limit_ms
    if concurrent_expected_meets and not serial_expected_meets:
        return action.incumbent_slo_losses >= action.batch_items
    if serial_expected_meets and not concurrent_expected_meets:
        return True
    if action.incumbent_slo_losses:
        return True
    if concurrent_meets and not serial_meets:
        return False
    if serial_meets and not concurrent_meets:
        return True
    if aged:
        return False
    concurrent_cost = (
        action.batch_items * concurrent_expected
        + action.externality
    )
    serial_cost = action.batch_items * serial_expected
    return concurrent_cost > serial_cost


def admit(policy: str, choice: RouteChoice) -> bool:
    if choice.selected is None:
        return False
    if policy == "accept_all":
        return True
    if policy == "slo_guard":
        return choice.selected.within_slo
    raise EdgePolicyError(f"unknown admission policy: {policy}")


POLICY_REGISTRIES = {
    "routing": frozenset(ROUTING_REGISTRY),
    "batching": frozenset(("deadline", "fixed_timeout", "full_only")),
    "resource": frozenset(
        (
            "spatiotemporal",
            "risk_aware",
            "spatial_only",
            "temporal_only",
            "static_mps",
            "inss_coarse",
            "exclusive",
        )
    ),
    "slo": frozenset(("deadline_aware", "work_aware", "fifo")),
    "admission": frozenset(("accept_all", "slo_guard")),
    "state": frozenset(("partial_stale", "oracle_state", "local_only")),
    "interference": frozenset(
        ("directional", "confidence_aware", "symmetric", "none")
    ),
}


def validate_policy_registries(expected: Mapping[str, Sequence[str]]) -> None:
    for family, names in expected.items():
        if family not in POLICY_REGISTRIES or frozenset(names) != POLICY_REGISTRIES[family]:
            raise EdgePolicyError(f"policy registry differs for {family}")


__all__ = (
    "BatchView",
    "DispatchAction",
    "EdgePolicyError",
    "POLICY_REGISTRIES",
    "RouteCandidate",
    "RouteChoice",
    "admit",
    "batch_reason",
    "next_batch_flush_ms",
    "select_dispatch",
    "select_route",
    "should_defer_inss_coarse",
    "should_defer_spatial",
    "should_defer_risk",
    "validate_policy_registries",
)
