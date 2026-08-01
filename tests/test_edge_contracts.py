from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from costm.edge import EdgeContractError, load_edge_contract


def _document(root: Path) -> dict[str, object]:
    capacity = root / "capacity.json"
    interference = root / "interference.json"
    capacity.write_text("{}\n", encoding="utf-8")
    interference.write_text("{}\n", encoding="utf-8")
    models: list[dict[str, object]] = []
    for index in range(16):
        artifact = root / f"artifact-{index}"
        artifact.mkdir()
        profile = root / f"profile-{index}.json"
        profile.write_text("{}\n", encoding="utf-8")
        models.append(
            {
                "model_id": f"model-{index}",
                "batch_size": 4 if index < 13 else 1,
                "core": index < 7,
                "deadline_ms": 30.0 + index,
                "memory_mb": 512,
                "sm_choices": [16, 32, 64, 96, 128],
                "artifact": str(artifact),
                "profile": str(profile),
            }
        )
    return {
        "schema_version": 4,
        "experiment_id": "edge-contract-test",
        "seed": 73,
        "nodes": [
            {
                "node_id": f"server{index}",
                "device_id": f"server{index}-gpu0",
                "cuda_device": index,
                "physical_sm": 128,
                "memory_mb": 24564,
                "architecture": "sm_89",
            }
            for index in range(8)
        ],
        "models": models,
        "catalogs": {
            "capacity": str(capacity),
            "interference": str(interference),
        },
        "placement": {
            "policy": "interference_aware",
            "minimum_models": 3,
            "maximum_models": 6,
            "core_replicas": 3,
            "extended_replicas": 2,
            "load_weight": 1.0,
            "interference_weight": 0.8,
            "memory_weight": 0.2,
            "distance_weight": 0.1,
        },
        "state": {
            "policy": "partial_stale",
            "epoch_ms": 5.0,
            "dissemination_ms": 1.0,
            "validity_ms": 15.0,
        },
        "network": {
            "kind": "ddl_ratio",
            "total_ms": None,
            "ddl_ratio": 2.0 / 3.0,
            "request_fraction": 0.5,
            "jitter_ms": 0.0,
        },
        "workload": {
            "duration_seconds": 60.0,
            "load_tiers": [0.4, 0.6, 0.8, 1.0, 1.2],
            "core_weight": 2.0,
            "extended_weight": 1.0,
            "node_multipliers": [0.7, 0.85, 1.0, 1.15, 1.3, 0.9, 1.2, 0.8],
            "minimum_models_per_ingress": 8,
            "maximum_models_per_ingress": 12,
            "seed": 8916,
        },
        "policies": {
            "placement": "interference_aware",
            "state": "partial_stale",
            "interference": "directional",
            "routing": "marginal_cost",
            "batching": "deadline",
            "resource": "spatiotemporal",
            "slo": "deadline_aware",
            "admission": "accept_all",
        },
        "runtime": {
            "sm_choices": [4, 8, 12, 16, 24, 32, 48, 54, 64, 72, 80, 96, 128],
            "max_batch_wait_ms": 4.0,
            "hold_limit_ms": 8.0,
            "context_switch_ms": 0.07341,
            "min_offload_gain_ms": 0.2,
            "slo_penalty": 4.0,
            "interference_cap": 3.0,
            "capacity_target": 0.99,
            "capacity_probe_seconds": 60.0,
            "capacity_probe_iterations": 14,
        },
    }


def _write(root: Path, document: dict[str, object]) -> Path:
    path = root / "edge.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


class EdgeContractTests(unittest.TestCase):
    def test_loads_eight_node_sixteen_model_contract(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            contract = load_edge_contract(_write(root, _document(root)))
        self.assertEqual(len(contract.nodes), 8)
        self.assertEqual(len(contract.models), 16)
        self.assertEqual(sum(model.core for model in contract.models), 7)
        self.assertAlmostEqual(contract.offload_total_ms, 20.0)
        self.assertEqual(contract.runtime.sm_choices[-1], 128)
        self.assertEqual(len(contract.models[0].sm_choices), 5)

    def test_rejects_non_eight_node_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            document = _document(root)
            document["nodes"] = list(document["nodes"])[:-1]
            with self.assertRaisesRegex(EdgeContractError, "exactly eight"):
                load_edge_contract(_write(root, document))

    def test_rejects_unknown_policy(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            document = _document(root)
            document["policies"]["routing"] = "global_oracle"
            with self.assertRaisesRegex(EdgeContractError, "policies.routing"):
                load_edge_contract(_write(root, document))

    def test_accepts_modular_risk_aware_policies(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            document = _document(root)
            document["policies"].update(
                interference="confidence_aware",
                resource="risk_aware",
                slo="work_aware",
            )
            contract = load_edge_contract(_write(root, document))
        self.assertEqual(contract.policies.interference, "confidence_aware")
        self.assertEqual(contract.policies.resource, "risk_aware")
        self.assertEqual(contract.policies.slo, "work_aware")

    def test_rejects_extra_contract_field(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            document = _document(root)
            document["future_arrivals"] = True
            with self.assertRaisesRegex(EdgeContractError, "fields differ"):
                load_edge_contract(_write(root, document))

    def test_rejects_ingress_subset_not_larger_than_deployment(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            document = _document(root)
            document["workload"]["minimum_models_per_ingress"] = 6
            with self.assertRaisesRegex(EdgeContractError, "ingress model bounds"):
                load_edge_contract(_write(root, document))


if __name__ == "__main__":
    unittest.main()
