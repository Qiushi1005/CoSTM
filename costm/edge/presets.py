"""Auditable algorithm presets for the cooperative edge comparison."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Mapping

from .contracts import EdgeContract


class EdgePresetError(ValueError):
    """Raised when an experiment preset is unknown or internally inconsistent."""


@dataclass(frozen=True)
class NativeHilSupport:
    """Whether a preset has a semantics-preserving native replay mapping."""

    status: str
    runtime_mapping: str
    reason: str

    @property
    def supported(self) -> bool:
        return self.status == "supported"


@dataclass(frozen=True)
class NativeOnlineSupport:
    """Native worker semantics used by causal online execution."""

    status: str
    runtime_mode: str
    reason: str

    @property
    def supported(self) -> bool:
        return self.status == "supported"


@dataclass(frozen=True)
class EdgeAlgorithmPreset:
    name: str
    label: str
    placement: str
    state: str
    interference: str
    routing: str
    batching: str
    resource: str
    slo: str
    admission: str
    quota_mode: str
    local_factor: int | None = None
    cooperative_factor: int | None = None
    adapted_from: str | None = None

    @property
    def ablation_cell(self) -> tuple[int, int] | None:
        if self.local_factor is None or self.cooperative_factor is None:
            return None
        return self.local_factor, self.cooperative_factor

    @property
    def sharing_factor(self) -> int | None:
        return self.local_factor

    @property
    def interference_factor(self) -> int | None:
        return self.cooperative_factor

    def document(self) -> Mapping[str, object]:
        document = asdict(self)
        document["sharing_factor"] = self.sharing_factor
        document["interference_factor"] = self.interference_factor
        return document


def _preset(
    name: str,
    label: str,
    *,
    placement: str,
    interference: str,
    routing: str,
    resource: str,
    quota_mode: str,
    local_factor: int | None = None,
    cooperative_factor: int | None = None,
    adapted_from: str | None = None,
) -> EdgeAlgorithmPreset:
    return EdgeAlgorithmPreset(
        name=name,
        label=label,
        placement=placement,
        state="partial_stale",
        interference=interference,
        routing=routing,
        batching="deadline",
        resource=resource,
        slo="deadline_aware",
        admission="accept_all",
        quota_mode=quota_mode,
        local_factor=local_factor,
        cooperative_factor=cooperative_factor,
        adapted_from=adapted_from,
    )


PRESET_REGISTRY: Mapping[str, EdgeAlgorithmPreset] = {
    "costm": _preset(
        "costm",
        "CoSTM",
        placement="interference_aware",
        interference="confidence_aware",
        routing="marginal_cost",
        resource="risk_aware",
        quota_mode="adaptive",
        local_factor=1,
        cooperative_factor=1,
    ),
    "inss_adapted": _preset(
        "inss_adapted",
        "InSS-style, reimplemented",
        placement="interference_aware",
        interference="symmetric",
        routing="predicted_finish",
        resource="inss_coarse",
        quota_mode="interference_dynamic",
        adapted_from="InSS",
    ),
    "jellyfish_adapted": _preset(
        "jellyfish_adapted",
        "Jellyfish-adapted (fixed accuracy)",
        placement="load_only",
        interference="none",
        routing="network_budget",
        resource="exclusive",
        quota_mode="exclusive",
        adapted_from="Jellyfish",
    ),
    "jsas_mtmgs_adapted": _preset(
        "jsas_mtmgs_adapted",
        "JSAS-MTMGS-adapted",
        placement="load_only",
        interference="none",
        routing="predicted_finish",
        resource="static_mps",
        quota_mode="demand_dynamic",
        adapted_from="JSAS-MTMGS",
    ),
    "ablation_l0_c0": _preset(
        "ablation_l0_c0",
        "CoSTM G0I0",
        placement="load_only",
        interference="none",
        routing="predicted_finish",
        resource="static_mps",
        quota_mode="equal_static",
        local_factor=0,
        cooperative_factor=0,
    ),
    "ablation_l1_c0": _preset(
        "ablation_l1_c0",
        "CoSTM G1I0",
        placement="load_only",
        interference="none",
        routing="predicted_finish",
        resource="risk_aware",
        quota_mode="adaptive",
        local_factor=1,
        cooperative_factor=0,
    ),
    "ablation_l0_c1": _preset(
        "ablation_l0_c1",
        "CoSTM G0I1",
        placement="interference_aware",
        interference="confidence_aware",
        routing="marginal_cost",
        resource="static_mps",
        quota_mode="equal_static",
        local_factor=0,
        cooperative_factor=1,
    ),
}


MAIN_PRESETS = (
    "costm",
    "inss_adapted",
    "jellyfish_adapted",
    "jsas_mtmgs_adapted",
)
ABLATION_PRESETS = (
    "ablation_l0_c0",
    "ablation_l1_c0",
    "ablation_l0_c1",
    "costm",
)
UNIQUE_PRESETS = (
    "inss_adapted",
    "jellyfish_adapted",
    "jsas_mtmgs_adapted",
    "ablation_l0_c0",
    "ablation_l1_c0",
    "ablation_l0_c1",
    "costm",
)


# Native replay and online support are intentionally separate.  HIL support is
# retained for historical frozen-replay tooling; the online worker implements
# the physical adapters used by the distributed experiment.
NATIVE_HIL_SUPPORT: Mapping[str, NativeHilSupport] = {
    "costm": NativeHilSupport(
        "supported",
        "adaptive-ddl-aware",
        "exact mapping to the CoSTM local runtime",
    ),
    "ablation_l1_c0": NativeHilSupport(
        "supported",
        "adaptive-ddl-aware",
        "same local runtime as CoSTM; only cooperative decisions are disabled",
    ),
    "inss_adapted": NativeHilSupport(
        "diagnostic-only",
        "unmapped",
        "native runtime lacks InSS periodic quota and coarse temporal scheduling",
    ),
    "jellyfish_adapted": NativeHilSupport(
        "diagnostic-only",
        "unmapped",
        "native runtime lacks a global exclusive full-GPU batch path",
    ),
    "jsas_mtmgs_adapted": NativeHilSupport(
        "diagnostic-only",
        "unmapped",
        "native runtime lacks fixed restricted-only per-model MPS quotas",
    ),
    "ablation_l0_c0": NativeHilSupport(
        "diagnostic-only",
        "unmapped",
        "native runtime lacks the static restricted-only MPS local scheduler",
    ),
    "ablation_l0_c1": NativeHilSupport(
        "diagnostic-only",
        "unmapped",
        "native runtime lacks the static restricted-only MPS local scheduler",
    ),
}


NATIVE_ONLINE_SUPPORT: Mapping[str, NativeOnlineSupport] = {
    "costm": NativeOnlineSupport(
        "supported", "adaptive", "CoSTM adaptive restricted-to-unrestricted path"
    ),
    "ablation_l1_c0": NativeOnlineSupport(
        "supported",
        "adaptive",
        "same local adaptive path with cooperative routing disabled",
    ),
    "jellyfish_adapted": NativeOnlineSupport(
        "supported", "exclusive", "exclusive full-GPU native request path"
    ),
    "jsas_mtmgs_adapted": NativeOnlineSupport(
        "supported", "spatial-quota", "fixed restricted-context quota path"
    ),
    "ablation_l0_c0": NativeOnlineSupport(
        "supported", "restricted-only", "static restricted-context local path"
    ),
    "ablation_l0_c1": NativeOnlineSupport(
        "supported", "restricted-only", "static restricted-context local path"
    ),
    "inss_adapted": NativeOnlineSupport(
        "supported",
        "coarse-timeshare",
        "coarse unrestricted/restricted epochs with symmetric model-level interference",
    ),
}


def get_preset(name: str) -> EdgeAlgorithmPreset:
    try:
        return PRESET_REGISTRY[name]
    except KeyError as error:
        raise EdgePresetError(f"unknown edge algorithm preset: {name}") from error


def apply_preset(contract: EdgeContract, preset: str | EdgeAlgorithmPreset) -> EdgeContract:
    selected = get_preset(preset) if isinstance(preset, str) else preset
    policies = replace(
        contract.policies,
        placement=selected.placement,
        state=selected.state,
        interference=selected.interference,
        routing=selected.routing,
        batching=selected.batching,
        resource=selected.resource,
        slo=selected.slo,
        admission=selected.admission,
    )
    return replace(
        contract,
        placement=replace(contract.placement, policy=selected.placement),
        state=replace(contract.state, policy=selected.state),
        policies=policies,
    )


__all__ = (
    "ABLATION_PRESETS",
    "EdgeAlgorithmPreset",
    "EdgePresetError",
    "MAIN_PRESETS",
    "NATIVE_HIL_SUPPORT",
    "NATIVE_ONLINE_SUPPORT",
    "NativeHilSupport",
    "NativeOnlineSupport",
    "PRESET_REGISTRY",
    "UNIQUE_PRESETS",
    "apply_preset",
    "get_preset",
)
