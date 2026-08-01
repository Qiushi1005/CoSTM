from __future__ import annotations

import unittest

from costm.edge.scenarios import (
    DEFAULT_INGRESS_CV,
    DEFAULT_NETWORK_TOTAL_MS,
    DEFAULT_RHO,
    DDL_RULE_ID,
    ExperimentCell,
    LOAD_TIERS,
    PILOT_SEED,
    PRELIMINARY_SEED,
)


class EdgeScenarioTests(unittest.TestCase):
    def test_frozen_defaults_are_unambiguous(self) -> None:
        self.assertEqual(LOAD_TIERS, (0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0))
        self.assertEqual(DEFAULT_RHO, 0.6)
        self.assertEqual(DEFAULT_NETWORK_TOTAL_MS, 5.0)
        self.assertEqual(DEFAULT_INGRESS_CV, 0.5)
        self.assertNotEqual(PILOT_SEED, PRELIMINARY_SEED)

    def test_cell_id_binds_every_evidence_coordinate(self) -> None:
        sha = "a" * 64
        first = ExperimentCell(
            algorithm="costm",
            rho=0.6,
            network_total_ms=5.0,
            ingress_cv=0.5,
            run_stage="pilot",
            seed=PILOT_SEED,
            repeat=0,
            trace_sha256=sha,
            placement_sha256=sha,
            profile_sha256=sha,
            binary_sha256=sha,
            source_commit="deadbeef",
            ddl_rule_id=DDL_RULE_ID,
        )
        second = ExperimentCell(
            **{**first.__dict__, "network_total_ms": 7.0}
        )
        self.assertEqual(len(first.cell_id), 64)
        self.assertNotEqual(first.cell_id, second.cell_id)


if __name__ == "__main__":
    unittest.main()
