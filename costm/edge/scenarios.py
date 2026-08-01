"""Frozen scenario identity for the eight-GPU edge experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Mapping


LOAD_TIERS = (0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0)
DEFAULT_RHO = 0.6
DEFAULT_NETWORK_TOTAL_MS = 5.0
DEFAULT_INGRESS_CV = 0.5
NETWORK_TOTAL_MS = (1.0, 3.0, 5.0, 7.0, 10.0)
INGRESS_CV_LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)
DDL_RULE_ID = "max_10ms_2x_isolated_full_gpu_p99"
PILOT_DURATION_SECONDS = 15.0
PRELIMINARY_DURATION_SECONDS = 60.0
PILOT_SEED = 8916
PRELIMINARY_SEED = 18916
RUN_STAGES = frozenset(("pilot", "preliminary", "publication"))


class EdgeScenarioError(ValueError):
    """Raised when an experiment cell cannot be identified unambiguously."""


@dataclass(frozen=True)
class ExperimentCell:
    algorithm: str
    rho: float
    network_total_ms: float
    ingress_cv: float
    run_stage: str
    seed: int
    repeat: int
    trace_sha256: str
    placement_sha256: str
    profile_sha256: str
    binary_sha256: str
    source_commit: str = "unknown"
    ddl_rule_id: str = DDL_RULE_ID

    def __post_init__(self) -> None:
        if (
            not self.algorithm
            or self.run_stage not in RUN_STAGES
            or not self.source_commit
            or self.ddl_rule_id != DDL_RULE_ID
            or not math.isfinite(self.rho)
            or self.rho <= 0.0
            or not math.isfinite(self.network_total_ms)
            or self.network_total_ms <= 0.0
            or not math.isfinite(self.ingress_cv)
            or self.ingress_cv < 0.0
            or self.seed < 0
            or self.repeat < 0
        ):
            raise EdgeScenarioError("invalid experiment cell coordinates")
        for name in (
            "trace_sha256",
            "placement_sha256",
            "profile_sha256",
            "binary_sha256",
        ):
            value = getattr(self, name)
            if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
                raise EdgeScenarioError(f"{name} must be a lowercase SHA-256")

    @property
    def cell_id(self) -> str:
        encoded = json.dumps(
            asdict(self), allow_nan=False, separators=(",", ":"), sort_keys=True
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def document(self) -> Mapping[str, object]:
        return {"cell_id": self.cell_id, **asdict(self)}


def frozen_scenario_document() -> Mapping[str, object]:
    return {
        "load_tiers": list(LOAD_TIERS),
        "default_rho": DEFAULT_RHO,
        "default_network_total_ms": DEFAULT_NETWORK_TOTAL_MS,
        "default_ingress_cv": DEFAULT_INGRESS_CV,
        "ddl_rule_id": DDL_RULE_ID,
        "pilot_seed": PILOT_SEED,
        "preliminary_seed": PRELIMINARY_SEED,
    }


__all__ = (
    "DDL_RULE_ID",
    "DEFAULT_INGRESS_CV",
    "DEFAULT_NETWORK_TOTAL_MS",
    "DEFAULT_RHO",
    "EdgeScenarioError",
    "ExperimentCell",
    "INGRESS_CV_LEVELS",
    "LOAD_TIERS",
    "NETWORK_TOTAL_MS",
    "PILOT_DURATION_SECONDS",
    "PILOT_SEED",
    "PRELIMINARY_DURATION_SECONDS",
    "PRELIMINARY_SEED",
    "RUN_STAGES",
    "frozen_scenario_document",
)
