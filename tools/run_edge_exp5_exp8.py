#!/usr/bin/env python3
"""Run only the missing native/simulation cells for edge EXP5-EXP8."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import replace
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
from typing import Mapping, Sequence


COSTM_ROOT = Path(__file__).resolve().parents[1]
if os.fspath(COSTM_ROOT) not in sys.path:
    sys.path.insert(0, os.fspath(COSTM_ROOT))

from costm.edge import (  # noqa: E402
    EdgeRequest,
    EdgeWorkload,
    PlacementError,
    apply_preset,
    build_resource_plan,
    demand_rates,
    generate_workload,
    get_preset,
    load_capacity_catalog,
    load_edge_contract,
    load_interference_catalog,
    load_placement,
    load_workload,
    model_subsets,
    placement_document,
    plan_placement,
    simulate_edge,
    write_edge_evidence,
    write_workload,
)
from costm.online import OnlineRunOptions, run_online_native  # noqa: E402
from costm.edge.scenarios import (  # noqa: E402
    DEFAULT_NETWORK_TOTAL_MS,
    DEFAULT_RHO,
    ExperimentCell,
    INGRESS_CV_LEVELS,
    LOAD_TIERS as FROZEN_LOAD_TIERS,
    NETWORK_TOTAL_MS as FROZEN_NETWORK_TOTAL_MS,
    PILOT_DURATION_SECONDS,
    PILOT_SEED,
    PRELIMINARY_DURATION_SECONDS,
    PRELIMINARY_SEED,
)
from costm.edge.workload import coefficient_of_variation  # noqa: E402


NETWORK_FACTORS = (0.5, 0.75, 1.0, 1.25, 1.5)
ABSOLUTE_NETWORK_MS = FROZEN_NETWORK_TOTAL_MS
NETWORK_RHO = DEFAULT_RHO
LOAD_TIERS = FROZEN_LOAD_TIERS
NETWORK_ALGORITHMS = (
    "costm",
    "jellyfish",
    "jsas",
    "inss",
)
NETWORK_PRESETS = {
    "costm": "costm",
    "jellyfish": "jellyfish_adapted",
    "jsas": "jsas_mtmgs_adapted",
    "inss": "inss_adapted",
}
ABLATION_RHO = 0.4
ABLATION_CELLS = {
    "g0i0": ("ablation_l0_c0", "placement_load_only.json"),
    "g1i0": ("ablation_l1_c0", "placement_load_only.json"),
    "g0i1": ("ablation_l0_c1", "placement.json"),
}
NATIVE_ALGORITHMS = frozenset(NETWORK_ALGORITHMS)
CANONICAL_ALGORITHMS = NETWORK_ALGORITHMS
EXPECTED_GPUS = tuple(range(8))
DMON_MINIMUM_SAMPLES_PER_GPU = 10


class ExpRunnerError(RuntimeError):
    """Raised when an EXP5-EXP8 input or immutable cell differs."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path: Path) -> Mapping[str, object]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ExpRunnerError(f"invalid JSON {path}: {error}") from error
    if not isinstance(document, Mapping):
        raise ExpRunnerError(f"JSON root must be an object: {path}")
    return document


def _write_json(path: Path, document: object) -> Path:
    encoded = json.dumps(document, allow_nan=False, indent=2, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") != encoded:
            raise ExpRunnerError(f"existing immutable JSON differs: {path}")
        return path.resolve(strict=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(encoded, encoding="utf-8")
    temporary.replace(path)
    return path.resolve(strict=True)


def _replace_json(path: Path, document: object) -> Path:
    encoded = json.dumps(document, allow_nan=False, indent=2, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(encoded, encoding="utf-8")
    temporary.replace(path)
    return path.resolve(strict=True)


def annotate_native_cell(
    summary_path: Path,
    *,
    source_commit: str,
    run_stage: str,
    repeat: int,
) -> Path:
    """Bind one direct native result to its complete experiment identity."""

    directory = summary_path.parent.resolve(strict=True)
    manifest_path = (directory / "manifest.json").resolve(strict=True)
    manifest = dict(_json(manifest_path))
    if manifest.get("kind") != "costm_native_online_run":
        raise ExpRunnerError(f"cell is not direct native evidence: {directory}")
    inputs = manifest.get("inputs")
    if not isinstance(inputs, Mapping):
        raise ExpRunnerError("native manifest lacks inputs")
    required = ("contract", "capacity", "placement", "workload", "worker_binary")
    if any(not isinstance(inputs.get(name), Mapping) for name in required):
        raise ExpRunnerError("native manifest input identity is incomplete")
    contract_path = Path(str(inputs["contract"]["path"])).resolve(strict=True)
    workload_path = Path(str(inputs["workload"]["path"])).resolve(strict=True)
    contract = load_edge_contract(contract_path)
    requests = load_workload(workload_path, contract)
    loads = {row.load_tier for row in requests}
    if len(loads) != 1:
        raise ExpRunnerError("native cell mixes workload tiers")
    counts = Counter(row.ingress_node for row in requests)
    ingress_cv = coefficient_of_variation(
        tuple(float(counts[node.node_id]) for node in contract.nodes)
    )
    if run_stage == "pilot":
        expected_duration = PILOT_DURATION_SECONDS
        seed = PILOT_SEED
    elif run_stage == "preliminary":
        expected_duration = PRELIMINARY_DURATION_SECONDS
        seed = PRELIMINARY_SEED
    else:
        expected_duration = contract.workload.duration_seconds
        seed = contract.workload.seed
    if not math.isclose(
        contract.workload.duration_seconds, expected_duration, abs_tol=1e-9
    ):
        raise ExpRunnerError(
            f"{run_stage} cell duration is {contract.workload.duration_seconds}, "
            f"expected {expected_duration}"
        )
    cell = ExperimentCell(
        algorithm=str(manifest["preset"]["name"]),
        rho=loads.pop(),
        network_total_ms=contract.offload_total_ms,
        ingress_cv=ingress_cv,
        run_stage=run_stage,
        seed=seed,
        repeat=repeat,
        trace_sha256=str(inputs["workload"]["sha256"]),
        placement_sha256=str(inputs["placement"]["sha256"]),
        profile_sha256=str(inputs["capacity"]["sha256"]),
        binary_sha256=str(inputs["worker_binary"]["sha256"]),
        source_commit=source_commit,
        ddl_rule_id=contract.scenario.ddl_rule_id,
    )
    evidence = {
        "evidence_type": "direct native GPU measurement",
        "run_stage": run_stage,
        "source_commit": source_commit,
        "repeat": repeat,
        "cell": cell.document(),
        "ddl_rule_id": contract.scenario.ddl_rule_id,
        "network_total_ms": contract.offload_total_ms,
        "ingress_cv": ingress_cv,
        "logical_nodes": len(contract.nodes),
        "physical_gpus": len(contract.nodes),
    }
    existing = manifest.get("experiment_evidence")
    if existing is not None and existing != evidence:
        raise ExpRunnerError(f"existing experiment identity differs: {directory}")
    manifest["experiment_evidence"] = evidence
    return _replace_json(manifest_path, manifest)


def _percentile(values: Sequence[float], quantile: float) -> float:
    if not values:
        raise ExpRunnerError("cannot reduce empty utilization samples")
    selected = sorted(values)
    position = (len(selected) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return selected[lower]
    weight = position - lower
    return selected[lower] * (1.0 - weight) + selected[upper] * weight


def parse_dmon_samples(
    path: Path,
    *,
    formal_wall_start_ns: int,
    formal_wall_end_ns: int,
    expected_gpus: Sequence[int] = EXPECTED_GPUS,
) -> tuple[dict[str, object], ...]:
    """Parse `nvidia-smi dmon` rows whose sample timestamp is formal."""

    if formal_wall_start_ns <= 0 or formal_wall_end_ns <= formal_wall_start_ns:
        raise ExpRunnerError("invalid formal wall-clock window")
    allowed = set(expected_gpus)
    rows: list[dict[str, object]] = []
    try:
        with path.open(newline="", encoding="utf-8") as source:
            reader = csv.reader(source)
            for raw in reader:
                values = [value.strip() for value in raw]
                if not values or values[0].startswith("#"):
                    continue
                if len(values) < 4:
                    raise ExpRunnerError(f"malformed dmon row: {raw}")
                timestamp = datetime.strptime(
                    f"{values[0]} {values[1]}", "%Y%m%d %H:%M:%S"
                ).astimezone()
                timestamp_ns = int(timestamp.timestamp() * 1_000_000_000)
                if not formal_wall_start_ns <= timestamp_ns < formal_wall_end_ns:
                    continue
                gpu = int(values[2])
                if gpu not in allowed:
                    raise ExpRunnerError(f"unexpected dmon GPU index: {gpu}")
                sm = float(values[3])
                if not math.isfinite(sm) or not 0.0 <= sm <= 100.0:
                    raise ExpRunnerError(f"invalid dmon SM activity: {values[3]}")
                rows.append(
                    {
                        "timestamp_ns": timestamp_ns,
                        "timestamp_local": timestamp.isoformat(),
                        "gpu": gpu,
                        "sm_activity_pct": sm,
                    }
                )
    except (OSError, csv.Error, ValueError) as error:
        if isinstance(error, ExpRunnerError):
            raise
        raise ExpRunnerError(f"cannot parse dmon evidence {path}: {error}") from error
    return tuple(rows)


def summarize_sm_activity(
    rows: Sequence[Mapping[str, object]],
    *,
    expected_gpus: Sequence[int] = EXPECTED_GPUS,
    minimum_samples_per_gpu: int = DMON_MINIMUM_SAMPLES_PER_GPU,
) -> dict[str, object]:
    if minimum_samples_per_gpu <= 0:
        raise ExpRunnerError("minimum dmon sample count must be positive")
    per_gpu: dict[str, dict[str, object]] = {}
    all_values: list[float] = []
    for gpu in expected_gpus:
        values = [
            float(row["sm_activity_pct"])
            for row in rows
            if int(row["gpu"]) == gpu
        ]
        if len(values) < minimum_samples_per_gpu:
            raise ExpRunnerError(
                f"GPU {gpu} has {len(values)} formal dmon samples; "
                f"need {minimum_samples_per_gpu}"
            )
        all_values.extend(values)
        per_gpu[str(gpu)] = {
            "samples": len(values),
            "mean_pct": statistics.fmean(values),
            "p25_pct": _percentile(values, 0.25),
            "p75_pct": _percentile(values, 0.75),
        }
    means = [float(per_gpu[str(gpu)]["mean_pct"]) for gpu in expected_gpus]
    return {
        "schema_version": 1,
        "kind": "costm_hardware_sm_activity",
        "metric": "nvidia_smi_dmon_sm",
        "valid_samples": len(all_values),
        "mean_sm_activity_pct": statistics.fmean(means),
        "p25_sm_activity_pct": _percentile(all_values, 0.25),
        "p75_sm_activity_pct": _percentile(all_values, 0.75),
        "per_gpu": per_gpu,
    }


def _write_dmon_samples(path: Path, rows: Sequence[Mapping[str, object]]) -> Path:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=(
                "timestamp_ns",
                "timestamp_local",
                "gpu",
                "sm_activity_pct",
            ),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
    return path.resolve(strict=True)


def _factor_name(factor: float) -> str:
    return f"factor_{factor:.3f}".replace(".", "p")


def _network_ms_name(total_ms: float) -> str:
    if total_ms not in ABSOLUTE_NETWORK_MS:
        raise ExpRunnerError(f"unsupported absolute network latency: {total_ms}")
    return f"total_{int(total_ms)}ms"


def _tier_name(rho: float) -> str:
    return f"rho_{rho:.3f}".replace(".", "p")


def build_network_contract(
    base_path: Path,
    output_path: Path,
    factor: float,
) -> Path:
    """Create one network-only contract variant without mutating the suite."""

    if factor not in NETWORK_FACTORS:
        raise ExpRunnerError(f"unsupported network factor: {factor}")
    document = dict(_json(base_path))
    raw_network = document.get("network")
    if not isinstance(raw_network, Mapping) or raw_network.get("kind") != "ddl_ratio":
        raise ExpRunnerError("network sweep requires a ddl_ratio contract")
    ratio = raw_network.get("ddl_ratio")
    jitter = raw_network.get("jitter_ms")
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
        raise ExpRunnerError("network.ddl_ratio must be numeric")
    if isinstance(jitter, bool) or not isinstance(jitter, (int, float)):
        raise ExpRunnerError("network.jitter_ms must be numeric")
    document["network"] = {
        **raw_network,
        "ddl_ratio": float(ratio) * factor,
        "jitter_ms": float(jitter) * factor,
    }
    return _write_json(output_path, document)


def build_absolute_network_contract(
    base_path: Path,
    output_path: Path,
    total_ms: float,
) -> Path:
    """Create one exact request-plus-response network-delay contract."""

    _network_ms_name(total_ms)
    document = dict(_json(base_path))
    raw_network = document.get("network")
    if not isinstance(raw_network, Mapping):
        raise ExpRunnerError("absolute network sweep requires network settings")
    document["network"] = {
        **raw_network,
        "kind": "constant",
        "total_ms": float(total_ms),
        "ddl_ratio": None,
        "jitter_ms": 0.0,
    }
    return _write_json(output_path, document)


def build_ingress_cv_contract(
    base_path: Path,
    output_path: Path,
    ingress_cv: float,
) -> Path:
    """Create a contract whose declared per-node rates have the target CV."""

    if ingress_cv not in INGRESS_CV_LEVELS:
        raise ExpRunnerError(f"unsupported ingress CV: {ingress_cv}")
    base = load_edge_contract(base_path)
    capacity = load_capacity_catalog(base.catalogs.capacity, base)
    multipliers = _positive_cv_node_multipliers(base, capacity, ingress_cv)
    document = dict(_json(base_path))
    workload = document.get("workload")
    if not isinstance(workload, Mapping):
        raise ExpRunnerError("ingress-CV sweep requires workload settings")
    document["workload"] = {**workload, "node_multipliers": list(multipliers)}
    return _write_json(output_path, document)


def _positive_cv_profile(count: int, target_cv: float) -> tuple[float, ...]:
    if count < 2 or not math.isfinite(target_cv) or target_cv < 0.0:
        raise ExpRunnerError("invalid positive-CV profile inputs")
    if math.isclose(target_cv, 0.0, abs_tol=1e-15):
        return (1.0,) * count
    centered = tuple(index - (count - 1) / 2.0 for index in range(count))

    def profile(scale: float) -> tuple[float, ...]:
        values = tuple(math.exp(scale * value) for value in centered)
        mean = statistics.fmean(values)
        return tuple(value / mean for value in values)

    lower = 0.0
    upper = 1.0
    while coefficient_of_variation(profile(upper)) < target_cv:
        upper *= 2.0
        if upper > 64.0:
            raise ExpRunnerError("target ingress CV is not representable")
    for _ in range(80):
        middle = (lower + upper) / 2.0
        if coefficient_of_variation(profile(middle)) < target_cv:
            lower = middle
        else:
            upper = middle
    return profile((lower + upper) / 2.0)


def _positive_cv_node_multipliers(
    contract,
    capacity,
    target_cv: float,
) -> tuple[float, ...]:
    rates = demand_rates(contract, capacity, 1.0)
    node_ids = tuple(node.node_id for node in contract.nodes)
    current_totals = tuple(
        sum(rate for (candidate, _), rate in rates.items() if candidate == node_id)
        for node_id in node_ids
    )
    bases = tuple(
        total / multiplier
        for total, multiplier in zip(current_totals, contract.workload.node_multipliers)
    )
    targets = _positive_cv_profile(len(node_ids), target_cv)
    raw = tuple(target / base for target, base in zip(targets, bases))
    normalization = statistics.fmean(raw)
    return tuple(float(format(value / normalization, ".12f")) for value in raw)


def _workload_path(suite: Path, rho: float) -> Path:
    return (suite / f"{_tier_name(rho)}.csv").resolve(strict=True)


def _ensure_workload(suite: Path, rho: float) -> Path:
    path = suite / f"{_tier_name(rho)}.csv"
    metadata = path.with_suffix(path.suffix + ".json")
    if path.exists() and metadata.exists():
        return path.resolve(strict=True)
    if path.exists() != metadata.exists():
        raise ExpRunnerError(f"partial frozen workload: {path}")
    contract = load_edge_contract((suite / "edge_contract.json").resolve(strict=True))
    capacity = load_capacity_catalog(contract.catalogs.capacity, contract)
    requests = generate_workload(contract, capacity, rho)
    write_workload(path, contract, capacity, requests)
    return path.resolve(strict=True)


def _largest_remainder_counts(
    total: int,
    weighted_nodes: Sequence[tuple[str, float]],
) -> Mapping[str, int]:
    if total < 0 or not weighted_nodes:
        raise ExpRunnerError("invalid ingress redistribution inputs")
    weight_sum = sum(weight for _, weight in weighted_nodes)
    if weight_sum <= 0.0 or any(weight <= 0.0 for _, weight in weighted_nodes):
        raise ExpRunnerError("ingress redistribution weights must be positive")
    raw = tuple((node, total * weight / weight_sum) for node, weight in weighted_nodes)
    counts = {node: math.floor(value) for node, value in raw}
    remaining = total - sum(counts.values())
    order = sorted(raw, key=lambda item: (-(item[1] - math.floor(item[1])), item[0]))
    for node, _ in order[:remaining]:
        counts[node] += 1
    return counts


def remap_ingress_preserving_requests(
    requests: Sequence[EdgeRequest],
    target_rates: Mapping[tuple[str, str], float],
    *,
    seed: int,
) -> tuple[EdgeRequest, ...]:
    """Change only ingress assignment while preserving the frozen request trace."""

    by_model: dict[str, list[EdgeRequest]] = {}
    for request in requests:
        by_model.setdefault(request.model_id, []).append(request)
    model_node_counts: dict[str, dict[str, int]] = {}
    for model_id, selected in sorted(by_model.items()):
        weighted_nodes = tuple(
            sorted(
                (node_id, float(rate))
                for (node_id, candidate), rate in target_rates.items()
                if candidate == model_id and float(rate) > 0.0
            )
        )
        if not weighted_nodes:
            raise ExpRunnerError(f"no ingress target for model {model_id}")
        model_node_counts[model_id] = dict(
            _largest_remainder_counts(len(selected), weighted_nodes)
        )

    node_weights: dict[str, float] = {}
    for (node_id, _), rate in target_rates.items():
        node_weights[node_id] = node_weights.get(node_id, 0.0) + float(rate)
    target_node_counts = _largest_remainder_counts(
        len(requests), tuple(sorted(node_weights.items()))
    )
    current_node_counts = {
        node_id: sum(counts.get(node_id, 0) for counts in model_node_counts.values())
        for node_id in target_node_counts
    }
    while current_node_counts != target_node_counts:
        donors = sorted(
            (
                current_node_counts[node_id] - target_node_counts[node_id],
                node_id,
            )
            for node_id in target_node_counts
            if current_node_counts[node_id] > target_node_counts[node_id]
        )
        receivers = sorted(
            (
                target_node_counts[node_id] - current_node_counts[node_id],
                node_id,
            )
            for node_id in target_node_counts
            if current_node_counts[node_id] < target_node_counts[node_id]
        )
        moved = False
        for donor_excess, donor in reversed(donors):
            for receiver_need, receiver in reversed(receivers):
                candidates = sorted(
                    (
                        float(target_rates[(receiver, model_id)]),
                        model_id,
                    )
                    for model_id, counts in model_node_counts.items()
                    if counts.get(donor, 0) > 0
                    and float(target_rates.get((receiver, model_id), 0.0)) > 0.0
                )
                if not candidates:
                    continue
                _, model_id = candidates[-1]
                amount = min(
                    donor_excess,
                    receiver_need,
                    model_node_counts[model_id][donor],
                )
                model_node_counts[model_id][donor] -= amount
                model_node_counts[model_id][receiver] = (
                    model_node_counts[model_id].get(receiver, 0) + amount
                )
                current_node_counts[donor] -= amount
                current_node_counts[receiver] += amount
                moved = True
                break
            if moved:
                break
        if not moved:
            raise ExpRunnerError("ingress redistribution cannot satisfy node totals")

    remapped: list[EdgeRequest] = []
    for model_id, selected in sorted(by_model.items()):
        ranked = sorted(
            selected,
            key=lambda request: hashlib.sha256(
                f"costm-ingress-remap:{seed}:{request.request_id}".encode("utf-8")
            ).digest(),
        )
        offset = 0
        for node_id, count in sorted(model_node_counts[model_id].items()):
            stop = offset + count
            remapped.extend(
                replace(request, ingress_node=node_id)
                for request in ranked[offset:stop]
            )
            offset = stop
        if offset != len(ranked):
            raise ExpRunnerError(f"incomplete ingress redistribution for {model_id}")
    return tuple(
        sorted(
            remapped,
            key=lambda row: (
                row.arrival_ms,
                row.ingress_node,
                row.model_id,
                row.request_id,
            ),
        )
    )


def _ensure_ingress_variant_workload(
    *,
    base_contract_path: Path,
    base_workload_path: Path,
    contract_path: Path,
    path: Path,
    rho: float,
) -> Path:
    metadata = path.with_suffix(path.suffix + ".json")
    if path.exists() and metadata.exists():
        document = _json(metadata)
        if (
            document.get("variant_method")
            != "preserve_request_trace_reassign_ingress_v2"
            or document.get("base_workload_sha256") != _sha256(base_workload_path)
        ):
            raise ExpRunnerError(f"stale ingress workload variant: {path}")
        return path.resolve(strict=True)
    if path.exists() != metadata.exists():
        raise ExpRunnerError(f"partial frozen workload: {path}")

    base_contract = load_edge_contract(base_contract_path)
    target_contract = load_edge_contract(contract_path)
    capacity = load_capacity_catalog(target_contract.catalogs.capacity, target_contract)
    frozen = load_workload(base_workload_path, base_contract)
    rates = demand_rates(target_contract, capacity, rho)
    remapped = remap_ingress_preserving_requests(
        frozen,
        rates,
        seed=target_contract.workload.seed,
    )
    counts = Counter(request.model_id for request in remapped)
    realized_rho = sum(
        (count / target_contract.workload.duration_seconds)
        / capacity.model(model_id).slo_capacity_rps
        for model_id, count in counts.items()
    ) / len(target_contract.nodes)
    workload = EdgeWorkload(
        target_rho=rho,
        realized_rho=realized_rho,
        duration_seconds=target_contract.workload.duration_seconds,
        requests=remapped,
        model_subsets={
            node_id: tuple(models)
            for node_id, models in model_subsets(target_contract).items()
        },
        target_rates_rps=rates,
    )
    write_workload(path, target_contract, capacity, workload)
    document = dict(_json(metadata))
    document.update(
        {
            "variant_method": "preserve_request_trace_reassign_ingress_v2",
            "base_workload_path": os.fspath(base_workload_path.resolve(strict=True)),
            "base_workload_sha256": _sha256(base_workload_path),
            "preserved_request_count": len(frozen),
            "preserved_non_ingress_fields": [
                "request_id",
                "model_id",
                "arrival_ms",
                "deadline_ms",
                "absolute_deadline_ms",
                "load_tier",
            ],
        }
    )
    _replace_json(metadata, document)
    return path.resolve(strict=True)


def _preserve_failed(directory: Path) -> Path | None:
    if not directory.exists() or not any(directory.iterdir()):
        return None
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    target = directory.parents[1] / "failures" / f"{directory.name}_{stamp}"
    target.parent.mkdir(parents=True, exist_ok=True)
    suffix = 1
    while target.exists():
        target = target.with_name(f"{target.name}_{suffix}")
        suffix += 1
    shutil.move(os.fspath(directory), os.fspath(target))
    return target


def _complete(
    directory: Path,
    *,
    preset: str,
    contract_sha: str,
    workload_sha: str,
    simulation: bool,
    require_sm_activity: bool = False,
) -> bool:
    summary_path = directory / "summary.json"
    manifest_path = directory / "manifest.json"
    if not summary_path.is_file() or not manifest_path.is_file():
        return False
    manifest = _json(manifest_path)
    inputs = manifest.get("inputs")
    metadata = manifest.get("run_metadata")
    preset_document = (
        metadata.get("preset")
        if simulation and isinstance(metadata, Mapping)
        else manifest.get("preset")
    )
    inputs_match = bool(
        isinstance(inputs, Mapping)
        and isinstance(inputs.get("contract"), Mapping)
        and inputs["contract"].get("sha256") == contract_sha
        and isinstance(inputs.get("workload"), Mapping)
        and inputs["workload"].get("sha256") == workload_sha
        and isinstance(preset_document, Mapping)
        and preset_document.get("name") == preset
    )
    if not inputs_match:
        return False
    if require_sm_activity:
        monitor = manifest.get("hardware_monitor")
        return bool(
            isinstance(monitor, Mapping)
            and monitor.get("metric") == "nvidia_smi_dmon_sm"
            and (directory / "sm_activity_samples.csv").is_file()
            and (directory / "sm_activity_summary.json").is_file()
        )
    return True


def _prepare_result(
    directory: Path,
    *,
    resume: bool,
    preset: str,
    contract_sha: str,
    workload_sha: str,
    simulation: bool,
    require_sm_activity: bool = False,
) -> bool:
    if not directory.exists():
        return False
    if resume and _complete(
        directory,
        preset=preset,
        contract_sha=contract_sha,
        workload_sha=workload_sha,
        simulation=simulation,
        require_sm_activity=require_sm_activity,
    ):
        return True
    if not resume:
        raise ExpRunnerError(f"result already exists: {directory}")
    preserved = _preserve_failed(directory)
    if preserved is None:
        directory.rmdir()
    return False


def _inss_placement(
    suite: Path,
    result_root: Path,
    rho: float,
) -> Path:
    del result_root, rho
    return (suite / "placement_load_only.json").resolve(strict=True)


def _algorithm_placement(suite: Path, algorithm: str) -> Path:
    if algorithm == "costm":
        return (suite / "placement.json").resolve(strict=True)
    if algorithm == "inss":
        candidate = suite / "placement_inss_symmetric.json"
        if candidate.is_file():
            return candidate.resolve(strict=True)
    return (suite / "placement_load_only.json").resolve(strict=True)


def _imbalance_placement(
    *,
    contract_path: Path,
    result_root: Path,
    name: str,
    algorithm: str,
) -> Path:
    contract = load_edge_contract(contract_path)
    capacity = load_capacity_catalog(contract.catalogs.capacity, contract)
    interference = load_interference_catalog(contract.catalogs.interference, contract)
    rates = demand_rates(contract, capacity, NETWORK_RHO)
    if algorithm == "costm":
        policy = "interference_aware"
        interference_policy = "directional"
    elif algorithm == "inss":
        policy = "interference_aware"
        interference_policy = "symmetric"
    else:
        policy = "load_only"
        interference_policy = "none"
    strategy = "node_specific_demand"
    fallback_reason = None
    try:
        placement = plan_placement(
            contract,
            capacity,
            interference,
            policy=policy,
            demand_rates=rates,
            interference_policy=interference_policy,
        )
    except PlacementError as error:
        strategy = "global_demand_feasibility_fallback"
        fallback_reason = str(error)
        weights = {
            model.model_id: sum(
                rate
                for (_, model_id), rate in rates.items()
                if model_id == model.model_id
            )
            for model in contract.models
        }
        placement = plan_placement(
            contract,
            capacity,
            interference,
            policy=policy,
            model_weights=weights,
            interference_policy=interference_policy,
        )
    directory = result_root / "placements" / "imbalance_identity_v2" / name
    path = _write_json(
        directory / f"{algorithm}.json",
        placement_document(contract, placement),
    )
    _write_json(
        directory / f"{algorithm}.meta.json",
        {
            "schema_version": 1,
            "kind": "costm_ingress_imbalance_placement_strategy",
            "algorithm": algorithm,
            "strategy": strategy,
            "fallback_reason": fallback_reason,
            "contract_sha256": _sha256(contract_path),
            "placement_sha256": _sha256(path),
        },
    )
    return path


def _run_simulation(
    *,
    contract_path: Path,
    placement_path: Path,
    workload_path: Path,
    result_directory: Path,
    preset_name: str,
    network_factor: float,
    target_rho: float,
    network_total_ms: float | None = None,
) -> None:
    base = load_edge_contract(contract_path)
    contract = apply_preset(base, preset_name)
    capacity = load_capacity_catalog(contract.catalogs.capacity, contract)
    interference = load_interference_catalog(contract.catalogs.interference, contract)
    placement = load_placement(placement_path, contract)
    requests = load_workload(workload_path, contract)
    preset = get_preset(preset_name)
    resource_plan = build_resource_plan(
        contract,
        capacity,
        interference,
        placement,
        requests,
        preset.quota_mode,
    )
    started = time.perf_counter()
    result = simulate_edge(
        contract,
        capacity,
        interference,
        placement,
        requests,
        resource_plan,
    )
    write_edge_evidence(
        contract,
        result,
        result_directory,
        duration_seconds=contract.workload.duration_seconds,
        wall_time_seconds=time.perf_counter() - started,
        inputs={
            "contract": contract_path,
            "capacity": capacity.path,
            "interference": interference.path,
            "placement": placement_path,
            "workload": workload_path,
        },
        run_metadata={
            "preset": preset.document(),
            "resource_plan": resource_plan.document(),
            "network_factor": network_factor,
            "network_total_ms": network_total_ms,
            "target_rho": target_rho,
            "execution_truth_interference": "directional",
            "scheduler_interference_view": preset.interference,
        },
    )


def _run_native(
    *,
    contract_path: Path,
    placement_path: Path,
    workload_path: Path,
    result_directory: Path,
    preset_name: str,
    worker_binary: Path,
    warmup: int,
    sample_sm_activity: bool = False,
) -> None:
    contract = load_edge_contract(contract_path)
    capacity = load_capacity_catalog(contract.catalogs.capacity, contract)
    interference = load_interference_catalog(contract.catalogs.interference, contract)
    placement = load_placement(placement_path, contract)
    requests = load_workload(workload_path, contract)
    result_directory.parent.mkdir(parents=True, exist_ok=True)
    dmon_process: subprocess.Popen[str] | None = None
    dmon_temporary = result_directory.parent / (
        f".{result_directory.name}.{os.getpid()}.dmon.csv"
    )
    if dmon_temporary.exists():
        raise ExpRunnerError(f"stale dmon temporary file: {dmon_temporary}")
    if sample_sm_activity:
        dmon_process = subprocess.Popen(
            (
                "nvidia-smi",
                "dmon",
                "-s",
                "u",
                "-d",
                "1",
                "-o",
                "DT",
                "--format",
                "csv,nounit",
                "-f",
                os.fspath(dmon_temporary),
            ),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
    succeeded = False
    try:
        run_online_native(
            contract,
            capacity,
            interference,
            placement,
            requests,
            worker_binary,
            result_directory,
            OnlineRunOptions(
                preset=preset_name,
                warmup_requests=warmup,
                placement_path=placement_path,
                workload_path=workload_path,
            ),
        )
        succeeded = True
    finally:
        if dmon_process is not None:
            dmon_process.terminate()
            try:
                dmon_process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                dmon_process.kill()
                dmon_process.wait(timeout=5.0)
    if not succeeded or not sample_sm_activity:
        return
    if not dmon_temporary.is_file():
        error = "" if dmon_process is None else (dmon_process.stderr.read() or "")
        raise ExpRunnerError(f"dmon did not create evidence: {error.strip()}")
    raw_path = result_directory / "sm_activity_dmon_raw.csv"
    dmon_temporary.replace(raw_path)
    manifest_path = result_directory / "manifest.json"
    manifest = dict(_json(manifest_path))
    formal = manifest.get("formal_window")
    if not isinstance(formal, Mapping):
        raise ExpRunnerError("native manifest lacks formal timing window")
    samples = parse_dmon_samples(
        raw_path,
        formal_wall_start_ns=int(formal["wall_start_ns"]),
        formal_wall_end_ns=int(formal["wall_end_ns"]),
    )
    summary = summarize_sm_activity(samples)
    samples_path = _write_dmon_samples(
        result_directory / "sm_activity_samples.csv", samples
    )
    summary_path = _write_json(
        result_directory / "sm_activity_summary.json", summary
    )
    manifest["hardware_monitor"] = {
        "metric": "nvidia_smi_dmon_sm",
        "raw": {"path": raw_path.name, "sha256": _sha256(raw_path)},
        "samples": {"path": samples_path.name, "sha256": _sha256(samples_path)},
        "summary": {"path": summary_path.name, "sha256": _sha256(summary_path)},
        "formal_window": dict(formal),
    }
    _replace_json(manifest_path, manifest)


def run_network_cell(
    *,
    suite: Path,
    result_root: Path,
    algorithm: str,
    factor: float,
    worker_binary: Path | None,
    warmup: int,
    resume: bool,
) -> Path:
    if algorithm not in NETWORK_ALGORITHMS:
        raise ExpRunnerError(f"unknown network algorithm: {algorithm}")
    if factor == 1.0 and algorithm in NATIVE_ALGORITHMS:
        return run_canonical_cell(
            suite=suite,
            result_root=result_root,
            algorithm=algorithm,
            worker_binary=worker_binary,
            warmup=warmup,
            resume=resume,
        )
    base_contract_path = (suite / "edge_contract.json").resolve(strict=True)
    contract_path = build_network_contract(
        base_contract_path,
        result_root / "contracts" / f"network_{_factor_name(factor)}.json",
        factor,
    )
    workload_path = _ensure_workload(suite, NETWORK_RHO)
    placement_path = _algorithm_placement(suite, algorithm)
    preset = NETWORK_PRESETS[algorithm]
    simulation = False
    result_directory = (
        result_root / "network" / _factor_name(factor) / algorithm
    )
    if _prepare_result(
        result_directory,
        resume=resume,
        preset=preset,
        contract_sha=_sha256(contract_path),
        workload_sha=_sha256(workload_path),
        simulation=simulation,
    ):
        return result_directory / "summary.json"
    if worker_binary is None:
        raise ExpRunnerError("native network cells require --worker-binary")
    _run_native(
        contract_path=contract_path,
        placement_path=placement_path,
        workload_path=workload_path,
        result_directory=result_directory,
        preset_name=preset,
        worker_binary=worker_binary,
        warmup=warmup,
    )
    return result_directory / "summary.json"


def run_absolute_network_cell(
    *,
    suite: Path,
    result_root: Path,
    algorithm: str,
    total_ms: float,
    worker_binary: Path | None,
    warmup: int,
    resume: bool,
) -> Path:
    if algorithm not in NETWORK_ALGORITHMS:
        raise ExpRunnerError(f"unknown network algorithm: {algorithm}")
    if total_ms == DEFAULT_NETWORK_TOTAL_MS:
        return run_canonical_cell(
            suite=suite,
            result_root=result_root,
            algorithm=algorithm,
            worker_binary=worker_binary,
            warmup=warmup,
            resume=resume,
        )
    name = _network_ms_name(total_ms)
    contract_path = build_absolute_network_contract(
        (suite / "edge_contract.json").resolve(strict=True),
        result_root / "contracts" / f"network_{name}.json",
        total_ms,
    )
    workload_path = _ensure_workload(suite, NETWORK_RHO)
    placement_path = _algorithm_placement(suite, algorithm)
    preset = NETWORK_PRESETS[algorithm]
    simulation = False
    result_directory = result_root / "network_absolute" / name / algorithm
    if _prepare_result(
        result_directory,
        resume=resume,
        preset=preset,
        contract_sha=_sha256(contract_path),
        workload_sha=_sha256(workload_path),
        simulation=simulation,
    ):
        return result_directory / "summary.json"
    if worker_binary is None:
        raise ExpRunnerError("native absolute-network cells require --worker-binary")
    _run_native(
        contract_path=contract_path,
        placement_path=placement_path,
        workload_path=workload_path,
        result_directory=result_directory,
        preset_name=preset,
        worker_binary=worker_binary,
        warmup=warmup,
    )
    return result_directory / "summary.json"


def run_imbalance_cell(
    *,
    suite: Path,
    result_root: Path,
    algorithm: str,
    ingress_cv: float,
    worker_binary: Path | None,
    warmup: int,
    resume: bool,
) -> Path:
    if algorithm not in NETWORK_ALGORITHMS:
        raise ExpRunnerError(f"unknown imbalance algorithm: {algorithm}")
    if worker_binary is None:
        raise ExpRunnerError("native imbalance cells require --worker-binary")
    name = f"cv_{ingress_cv:.2f}".replace(".", "p")
    contract_path = build_ingress_cv_contract(
        (suite / "edge_contract.json").resolve(strict=True),
        result_root / "contracts" / f"ingress_{name}.json",
        ingress_cv,
    )
    workload_path = _ensure_ingress_variant_workload(
        base_contract_path=(suite / "edge_contract.json").resolve(strict=True),
        base_workload_path=_ensure_workload(suite, NETWORK_RHO),
        contract_path=contract_path,
        path=(
            result_root
            / "workloads"
            / "imbalance_identity_v2"
            / name
            / f"{_tier_name(NETWORK_RHO)}.csv"
        ),
        rho=NETWORK_RHO,
    )
    placement_path = _imbalance_placement(
        contract_path=contract_path,
        result_root=result_root,
        name=name,
        algorithm=algorithm,
    )
    preset = NETWORK_PRESETS[algorithm]
    result_directory = result_root / "imbalance" / name / algorithm
    if _prepare_result(
        result_directory,
        resume=resume,
        preset=preset,
        contract_sha=_sha256(contract_path),
        workload_sha=_sha256(workload_path),
        simulation=False,
    ):
        return result_directory / "summary.json"
    _run_native(
        contract_path=contract_path,
        placement_path=placement_path,
        workload_path=workload_path,
        result_directory=result_directory,
        preset_name=preset,
        worker_binary=worker_binary,
        warmup=warmup,
    )
    return result_directory / "summary.json"


def run_canonical_cell(
    *,
    suite: Path,
    result_root: Path,
    algorithm: str,
    worker_binary: Path | None,
    warmup: int,
    resume: bool,
) -> Path:
    if algorithm not in CANONICAL_ALGORITHMS:
        raise ExpRunnerError(f"unknown canonical algorithm: {algorithm}")
    if worker_binary is None:
        raise ExpRunnerError("canonical cells require --worker-binary")
    contract_path = (suite / "edge_contract.json").resolve(strict=True)
    workload_path = _ensure_workload(suite, NETWORK_RHO)
    placement_path = _algorithm_placement(suite, algorithm)
    preset = NETWORK_PRESETS[algorithm]
    result_directory = (
        result_root / "canonical" / _tier_name(NETWORK_RHO) / algorithm
    )
    if _prepare_result(
        result_directory,
        resume=resume,
        preset=preset,
        contract_sha=_sha256(contract_path),
        workload_sha=_sha256(workload_path),
        simulation=False,
        require_sm_activity=True,
    ):
        return result_directory / "summary.json"
    _run_native(
        contract_path=contract_path,
        placement_path=placement_path,
        workload_path=workload_path,
        result_directory=result_directory,
        preset_name=preset,
        worker_binary=worker_binary,
        warmup=warmup,
        sample_sm_activity=True,
    )
    return result_directory / "summary.json"


def run_load_cell(
    *,
    suite: Path,
    result_root: Path,
    algorithm: str,
    rho: float,
    worker_binary: Path | None,
    warmup: int,
    resume: bool,
) -> Path:
    if rho not in LOAD_TIERS:
        raise ExpRunnerError(f"unknown load tier: {rho}")
    if algorithm not in NETWORK_ALGORITHMS:
        raise ExpRunnerError(f"unknown load algorithm: {algorithm}")
    if rho == NETWORK_RHO:
        return run_canonical_cell(
            suite=suite,
            result_root=result_root,
            algorithm=algorithm,
            worker_binary=worker_binary,
            warmup=warmup,
            resume=resume,
        )
    if worker_binary is None:
        raise ExpRunnerError("native load cells require --worker-binary")
    contract_path = (suite / "edge_contract.json").resolve(strict=True)
    workload_path = _ensure_workload(suite, rho)
    placement_path = _algorithm_placement(suite, algorithm)
    result_directory = result_root / "load" / _tier_name(rho) / algorithm
    preset = NETWORK_PRESETS[algorithm]
    if _prepare_result(
        result_directory,
        resume=resume,
        preset=preset,
        contract_sha=_sha256(contract_path),
        workload_sha=_sha256(workload_path),
        simulation=False,
    ):
        return result_directory / "summary.json"
    _run_native(
        contract_path=contract_path,
        placement_path=placement_path,
        workload_path=workload_path,
        result_directory=result_directory,
        preset_name=preset,
        worker_binary=worker_binary,
        warmup=warmup,
    )
    return result_directory / "summary.json"


def run_inss_load_cell(
    *,
    suite: Path,
    result_root: Path,
    rho: float,
    worker_binary: Path | None = None,
    warmup: int = 1,
    resume: bool,
) -> Path:
    """Backward-compatible entry point; evidence is now direct native."""

    return run_load_cell(
        suite=suite,
        result_root=result_root,
        algorithm="inss",
        rho=rho,
        worker_binary=worker_binary,
        warmup=warmup,
        resume=resume,
    )


def run_ablation_cell(
    *,
    suite: Path,
    result_root: Path,
    cell: str,
    rho: float = ABLATION_RHO,
    worker_binary: Path | None,
    warmup: int,
    resume: bool,
) -> Path:
    try:
        preset, placement_name = ABLATION_CELLS[cell]
    except KeyError as error:
        raise ExpRunnerError(f"unknown ablation cell: {cell}") from error
    if worker_binary is None:
        raise ExpRunnerError("native ablation cells require --worker-binary")
    contract_path = (suite / "edge_contract.json").resolve(strict=True)
    if rho not in LOAD_TIERS:
        raise ExpRunnerError(f"unknown ablation load tier: {rho}")
    workload_path = _ensure_workload(suite, rho)
    placement_path = (suite / placement_name).resolve(strict=True)
    result_directory = result_root / "ablation" / _tier_name(rho) / cell
    if _prepare_result(
        result_directory,
        resume=resume,
        preset=preset,
        contract_sha=_sha256(contract_path),
        workload_sha=_sha256(workload_path),
        simulation=False,
    ):
        return result_directory / "summary.json"
    _run_native(
        contract_path=contract_path,
        placement_path=placement_path,
        workload_path=workload_path,
        result_directory=result_directory,
        preset_name=preset,
        worker_binary=worker_binary,
        warmup=warmup,
    )
    return result_directory / "summary.json"


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-root", required=True, type=Path)
    parser.add_argument("--result-root", required=True, type=Path)
    parser.add_argument("--worker-binary", type=Path)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument(
        "--run-stage", choices=("pilot", "preliminary", "publication"), default="pilot"
    )
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument(
        "--experiment",
        choices=(
            "canonical",
            "load",
            "inss-load",
            "network",
            "network-absolute",
            "imbalance",
            "ablation",
            "all",
        ),
        default="all",
    )
    parser.add_argument("--algorithm", choices=NETWORK_ALGORITHMS)
    parser.add_argument("--network-factor", type=float, choices=NETWORK_FACTORS)
    parser.add_argument(
        "--network-total-ms", type=float, choices=ABSOLUTE_NETWORK_MS
    )
    parser.add_argument("--ingress-cv", type=float, choices=INGRESS_CV_LEVELS)
    parser.add_argument("--load-tier", type=float, choices=LOAD_TIERS)
    parser.add_argument("--ablation-cell", choices=tuple(ABLATION_CELLS))
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    try:
        suite = args.suite_root.expanduser().resolve(strict=True)
        result_root = args.result_root.expanduser().resolve(strict=False)
        result_root.mkdir(parents=True, exist_ok=True)
        binary = (
            None
            if args.worker_binary is None
            else args.worker_binary.expanduser().resolve(strict=True)
        )
        network_matrix = tuple(
            (factor, algorithm)
            for factor in (
                (args.network_factor,) if args.network_factor is not None else NETWORK_FACTORS
            )
            for algorithm in (
                (args.algorithm,) if args.algorithm is not None else NETWORK_ALGORITHMS
            )
        )
        absolute_network_matrix = tuple(
            (total_ms, algorithm)
            for total_ms in (
                (args.network_total_ms,)
                if args.network_total_ms is not None
                else ABSOLUTE_NETWORK_MS
            )
            for algorithm in (
                (args.algorithm,) if args.algorithm is not None else NETWORK_ALGORITHMS
            )
        )
        ablation_matrix = (
            (args.ablation_cell,)
            if args.ablation_cell is not None
            else tuple(ABLATION_CELLS)
        )
        if args.experiment in {
            "network",
            "network-absolute",
            "imbalance",
            "canonical",
            "load",
            "inss-load",
        } and args.ablation_cell is not None:
            raise ExpRunnerError("--ablation-cell requires ablation/all experiment")
        if args.experiment == "ablation" and (
            args.algorithm is not None
            or args.network_factor is not None
            or args.network_total_ms is not None
            or args.ingress_cv is not None
        ):
            raise ExpRunnerError("network selectors require network/all experiment")
        if args.experiment == "canonical" and args.algorithm not in {
            None,
            *CANONICAL_ALGORITHMS,
        }:
            raise ExpRunnerError("canonical experiment supports only native algorithms")
        if args.experiment == "inss-load" and args.algorithm not in {None, "inss"}:
            raise ExpRunnerError("inss-load supports only the InSS algorithm")
        if args.load_tier is not None and args.experiment not in {"load", "inss-load", "ablation", "all"}:
            raise ExpRunnerError("--load-tier requires load/inss-load/ablation/all experiment")
        if args.network_total_ms is not None and args.experiment != "network-absolute":
            raise ExpRunnerError(
                "--network-total-ms requires network-absolute experiment"
            )
        if args.network_factor is not None and args.experiment not in {"network", "all"}:
            raise ExpRunnerError("--network-factor requires network/all experiment")
        if args.ingress_cv is not None and args.experiment not in {"imbalance", "all"}:
            raise ExpRunnerError("--ingress-cv requires imbalance/all experiment")
        if args.repeat < 0:
            raise ExpRunnerError("--repeat must be non-negative")
        _write_json(
            result_root / "experiment_protocol.json",
            {
                "schema_version": 2,
                "kind": "costm_edge_exp5_exp8_canonical_rerun",
                "source_commit": args.source_commit,
                "canonical": {
                    "rho": NETWORK_RHO,
                    "algorithms": list(CANONICAL_ALGORITHMS),
                    "hardware_monitor": "nvidia_smi_dmon_sm",
                },
                "load": {
                    "tiers": list(LOAD_TIERS),
                    "algorithms": list(CANONICAL_ALGORITHMS),
                    "evidence": "direct_native_gpu",
                },
                "network": {
                    "rho": NETWORK_RHO,
                    "factors": list(NETWORK_FACTORS),
                    "algorithms": list(NETWORK_ALGORITHMS),
                },
                "network_absolute": {
                    "rho": NETWORK_RHO,
                    "total_ms": list(ABSOLUTE_NETWORK_MS),
                    "jitter_ms": 0.0,
                    "algorithms": list(NETWORK_ALGORITHMS),
                },
                "imbalance": {
                    "rho": NETWORK_RHO,
                    "ingress_cv": list(INGRESS_CV_LEVELS),
                    "algorithms": list(NETWORK_ALGORITHMS),
                },
                "ablation": {
                    "rho": ABLATION_RHO,
                    "cells": dict(ABLATION_CELLS),
                },
                "worker_binary": None
                if binary is None
                else {"path": os.fspath(binary), "sha256": _sha256(binary)},
            },
        )
        tasks: list[tuple[str, object, object]] = []
        if args.experiment in {"canonical", "all"}:
            canonical_algorithms = (
                (args.algorithm,)
                if args.algorithm in CANONICAL_ALGORITHMS
                else CANONICAL_ALGORITHMS
            )
            tasks.extend(
                ("canonical", algorithm, "")
                for algorithm in canonical_algorithms
            )
        if args.experiment in {"load", "inss-load", "all"}:
            load_tiers = (
                (args.load_tier,)
                if args.load_tier is not None
                else LOAD_TIERS
            )
            load_algorithms = (
                ("inss",)
                if args.experiment == "inss-load"
                else (args.algorithm,)
                if args.algorithm is not None
                else CANONICAL_ALGORITHMS
            )
            tasks.extend(
                ("load", rho, algorithm)
                for rho in load_tiers
                for algorithm in load_algorithms
            )
        if args.experiment in {"network", "all"}:
            tasks.extend(("network", factor, algorithm) for factor, algorithm in network_matrix)
        if args.experiment == "network-absolute":
            tasks.extend(
                ("network-absolute", total_ms, algorithm)
                for total_ms, algorithm in absolute_network_matrix
            )
        if args.experiment in {"imbalance", "all"}:
            imbalance_values = (
                (args.ingress_cv,)
                if args.ingress_cv is not None
                else INGRESS_CV_LEVELS
            )
            imbalance_algorithms = (
                (args.algorithm,)
                if args.algorithm is not None
                else NETWORK_ALGORITHMS
            )
            tasks.extend(
                ("imbalance", ingress_cv, algorithm)
                for ingress_cv in imbalance_values
                for algorithm in imbalance_algorithms
            )
        if args.experiment in {"ablation", "all"}:
            ablation_loads = (
                (args.load_tier,) if args.load_tier is not None else (ABLATION_RHO,)
            )
            tasks.extend(
                ("ablation", rho, cell)
                for rho in ablation_loads
                for cell in ablation_matrix
            )
        for index, (kind, first, second) in enumerate(tasks, start=1):
            identity = f"{kind} {first} {second}".strip()
            print(f"[{index}/{len(tasks)}] START {identity}", flush=True)
            if kind == "canonical":
                summary = run_canonical_cell(
                    suite=suite,
                    result_root=result_root,
                    algorithm=str(first),
                    worker_binary=binary,
                    warmup=args.warmup,
                    resume=args.resume,
                )
            elif kind == "load":
                summary = run_load_cell(
                    suite=suite,
                    result_root=result_root,
                    algorithm=str(second),
                    rho=float(first),
                    worker_binary=binary,
                    warmup=args.warmup,
                    resume=args.resume,
                )
            elif kind == "network":
                summary = run_network_cell(
                    suite=suite,
                    result_root=result_root,
                    factor=float(first),
                    algorithm=str(second),
                    worker_binary=binary,
                    warmup=args.warmup,
                    resume=args.resume,
                )
            elif kind == "network-absolute":
                summary = run_absolute_network_cell(
                    suite=suite,
                    result_root=result_root,
                    total_ms=float(first),
                    algorithm=str(second),
                    worker_binary=binary,
                    warmup=args.warmup,
                    resume=args.resume,
                )
            elif kind == "imbalance":
                summary = run_imbalance_cell(
                    suite=suite,
                    result_root=result_root,
                    ingress_cv=float(first),
                    algorithm=str(second),
                    worker_binary=binary,
                    warmup=args.warmup,
                    resume=args.resume,
                )
            else:
                summary = run_ablation_cell(
                    suite=suite,
                    result_root=result_root,
                    cell=str(second),
                    rho=float(first),
                    worker_binary=binary,
                    warmup=args.warmup,
                    resume=args.resume,
                )
            print(f"[{index}/{len(tasks)}] DONE  {identity} {summary}", flush=True)
            manifest = annotate_native_cell(
                summary,
                source_commit=args.source_commit,
                run_stage=args.run_stage,
                repeat=args.repeat,
            )
            print(f"[{index}/{len(tasks)}] CELL  {identity} {manifest}", flush=True)
        return 0
    except (OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
