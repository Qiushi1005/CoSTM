#!/usr/bin/env python3
"""Build a strict five-mechanism N=3/N=5/N=7 latency comparison."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
from typing import Iterable, Mapping, Sequence


COSTM_ROOT = Path(__file__).resolve().parents[1]
if os.fspath(COSTM_ROOT) not in sys.path:
    sys.path.insert(0, os.fspath(COSTM_ROOT))

from costm.experiments.arrivals import read_manifest  # noqa: E402
from costm.experiments.metrics import summarize_latencies  # noqa: E402
from costm.naming import canonical_keys  # noqa: E402


MECHANISMS = (
    "CoSTM",
    "BLESS",
    "iGniter",
    "Orion",
    "MPS-limited",
)
READERS = ("request_csv", "orion_jsonl")
LATENCIES = ("service_ms", "e2e_ms")
STATISTICS = ("mean", "p50", "p95", "p99")


class FiveBaselineReportError(ValueError):
    """Raised when comparison evidence violates the frozen contract."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_object(path: Path, field: str) -> tuple[Path, dict[str, object]]:
    try:
        selected = path.expanduser().resolve(strict=True)
        document = json.loads(selected.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise FiveBaselineReportError(f"cannot read {field} {path}: {error}") from error
    if not isinstance(document, dict):
        raise FiveBaselineReportError(f"{field} must be a JSON object")
    return selected, document


def _positive(value: object, field: str) -> float:
    if isinstance(value, bool):
        raise FiveBaselineReportError(f"{field} must be a positive finite number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise FiveBaselineReportError(
            f"{field} must be a positive finite number"
        ) from error
    if not math.isfinite(number) or number <= 0:
        raise FiveBaselineReportError(f"{field} must be a positive finite number")
    return number


def _warmup(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes"}


def _csv_rows(path: Path) -> tuple[list[dict[str, object]], list[Path]]:
    request_path = path / "request_latency.csv"
    if not request_path.is_file():
        raise FiveBaselineReportError(f"request CSV is missing: {request_path}")
    try:
        with request_path.open("r", encoding="utf-8", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)], [request_path]
    except (OSError, csv.Error) as error:
        raise FiveBaselineReportError(f"cannot parse {request_path}: {error}") from error


def _orion_rows(
    path: Path, model_count: int
) -> tuple[list[dict[str, object]], list[Path]]:
    rows: list[dict[str, object]] = []
    files: list[Path] = []
    for client_id in range(model_count):
        request_path = path / f"requests_client_{client_id}.jsonl"
        if not request_path.is_file():
            raise FiveBaselineReportError(f"Orion request JSONL is missing: {request_path}")
        files.append(request_path)
        try:
            with request_path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, start=1):
                    raw = json.loads(line)
                    if not isinstance(raw, dict):
                        raise FiveBaselineReportError(
                            f"{request_path}:{line_number} must be an object"
                        )
                    raw.setdefault("client", client_id)
                    rows.append(raw)
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise FiveBaselineReportError(
                f"cannot parse Orion request file {request_path}: {error}"
            ) from error
    return rows, files


def _normalize_run(
    run_root: Path,
    *,
    reader: str,
    models: Sequence[Mapping[str, object]],
    expected_ids: Mapping[str, int],
) -> tuple[dict[str, object], list[dict[str, str]]]:
    try:
        selected = run_root.expanduser().resolve(strict=True)
    except OSError as error:
        raise FiveBaselineReportError(f"run root does not exist: {run_root}") from error
    if reader == "request_csv":
        raw_rows, files = _csv_rows(selected)
    elif reader == "orion_jsonl":
        raw_rows, files = _orion_rows(selected, len(models))
    else:
        raise FiveBaselineReportError(f"unsupported evidence reader: {reader}")

    normalized: list[dict[str, object]] = []
    seen: set[str] = set()
    by_architecture: dict[str, list[dict[str, object]]] = {
        str(model["architecture"]): [] for model in models
    }
    for raw in raw_rows:
        if _warmup(raw.get("warmup")):
            continue
        # Clean-Orion prefixes formal phase-A IDs with its namespace marker;
        # canonicalize that transport-only marker before matching arrivals.
        request_id = str(raw.get("request_id", "")).removeprefix("phase_a:")
        if not request_id or request_id in seen:
            raise FiveBaselineReportError(
                f"run {selected} contains a missing or duplicate request identity"
            )
        seen.add(request_id)
        client_value = raw.get("client", raw.get("client_id"))
        try:
            client_id = int(str(client_value))
        except ValueError as error:
            raise FiveBaselineReportError(
                f"run {selected} has invalid client for {request_id}"
            ) from error
        if client_id < 0 or client_id >= len(models):
            raise FiveBaselineReportError(
                f"run {selected} has out-of-range client for {request_id}"
            )
        if expected_ids.get(request_id) != client_id:
            raise FiveBaselineReportError(
                f"run {selected} request identities differ from the arrival manifest"
            )
        model = models[client_id]
        observed_model = raw.get("model")
        if observed_model not in (None, "") and str(observed_model) not in {
            str(model["architecture"]),
            str(model["model_id"]),
        }:
            raise FiveBaselineReportError(
                f"run {selected} model identity differs for {request_id}"
            )
        observed_batch = raw.get("batch_size", raw.get("batch"))
        if observed_batch not in (None, "") and int(str(observed_batch)) != 4:
            raise FiveBaselineReportError(
                f"run {selected} batch differs for {request_id}"
            )
        if raw.get("status") != "completed":
            raise FiveBaselineReportError(
                f"run {selected} contains a non-completed request: {request_id}"
            )
        row = {
            "request_id": request_id,
            "client_id": client_id,
            "architecture": str(model["architecture"]),
            "service_ms": _positive(raw.get("service_ms"), f"{request_id} service_ms"),
            "e2e_ms": _positive(raw.get("e2e_ms"), f"{request_id} e2e_ms"),
        }
        normalized.append(row)
        by_architecture[row["architecture"]].append(row)  # type: ignore[index]
    if seen != set(expected_ids):
        raise FiveBaselineReportError(
            f"run {selected} request identities differ from the arrival manifest"
        )

    def summarize(rows: Iterable[Mapping[str, object]]) -> dict[str, object]:
        selected_rows = tuple(rows)
        return {
            latency: {
                statistic: float(
                    summarize_latencies(
                        float(row[latency]) for row in selected_rows
                    )[statistic]
                )
                for statistic in STATISTICS
            }
            for latency in LATENCIES
        }

    return (
        {
            "path": os.fspath(selected),
            "completed": len(normalized),
            "overall": summarize(normalized),
            "models": {
                architecture: summarize(rows)
                for architecture, rows in by_architecture.items()
            },
        },
        [{"path": os.fspath(path), "sha256": _sha256(path)} for path in files],
    )


def _reduce_runs(runs: Sequence[Mapping[str, object]]) -> dict[str, object]:
    if len(runs) != 3:
        raise FiveBaselineReportError("every formal mechanism requires three runs")
    model_names = tuple(runs[0]["models"])  # type: ignore[arg-type]
    if any(tuple(run["models"]) != model_names for run in runs):  # type: ignore[arg-type]
        raise FiveBaselineReportError("repeat model scopes differ")

    def reduce_scope(scope: str, model: str | None = None) -> dict[str, object]:
        def raw(run: Mapping[str, object]) -> Mapping[str, object]:
            if model is None:
                return run[scope]  # type: ignore[return-value]
            return run[scope][model]  # type: ignore[index,return-value]

        return {
            latency: {
                statistic: statistics.median(
                    float(raw(run)[latency][statistic])  # type: ignore[index]
                    for run in runs
                )
                for statistic in STATISTICS
            }
            for latency in LATENCIES
        }

    return {
        "completion_rate": 1.0,
        "repeat_count": 3,
        "overall": reduce_scope("overall"),
        "models": {
            model: reduce_scope("models", model=model) for model in model_names
        },
        "repeat_metrics": list(runs),
    }


def _winner_counts(mechanisms: Mapping[str, Mapping[str, object]]) -> dict[str, object]:
    counts = {
        "overall": {label: 0 for label in MECHANISMS},
        "models": {label: 0 for label in MECHANISMS},
        "ties": {"overall": 0, "models": 0},
    }

    def award(scope: str, values: Mapping[str, float]) -> None:
        best = min(values.values())
        winners = [label for label, value in values.items() if value == best]
        if len(winners) == 1:
            counts[scope][winners[0]] += 1  # type: ignore[index]
        else:
            counts["ties"][scope] += 1  # type: ignore[index]

    for latency in LATENCIES:
        for statistic in STATISTICS:
            award(
                "overall",
                {
                    label: float(mechanisms[label]["overall"][latency][statistic])  # type: ignore[index]
                    for label in MECHANISMS
                },
            )
    model_names = tuple(mechanisms[MECHANISMS[0]]["models"])  # type: ignore[arg-type]
    for model in model_names:
        for latency in LATENCIES:
            for statistic in STATISTICS:
                award(
                    "models",
                    {
                        label: float(
                            mechanisms[label]["models"][model][latency][statistic]  # type: ignore[index]
                        )
                        for label in MECHANISMS
                    },
                )
    return counts


def _ratios(mechanisms: Mapping[str, Mapping[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for label in MECHANISMS:
        result[label] = {}
        for reference in ("CoSTM", "Orion"):
            result[label][f"vs_{reference.lower()}"] = {  # type: ignore[index]
                latency: {
                    statistic: float(
                        mechanisms[label]["overall"][latency][statistic]  # type: ignore[index]
                    )
                    / float(
                        mechanisms[reference]["overall"][latency][statistic]  # type: ignore[index]
                    )
                    for statistic in STATISTICS
                }
                for latency in LATENCIES
            }
    return result


def build_report(manifest_path: Path) -> dict[str, object]:
    selected_manifest, manifest = _read_object(manifest_path, "report manifest")
    if manifest.get("schema_version") != 1 or not isinstance(manifest.get("sets"), Mapping):
        raise FiveBaselineReportError("report manifest must be a schema_version=1 set map")
    output_sets: dict[str, object] = {}
    all_costm_first = True
    all_bless_second = True
    for set_name, raw_set in manifest["sets"].items():  # type: ignore[union-attr]
        if set_name not in {"n3", "n5", "n7"} or not isinstance(raw_set, Mapping):
            raise FiveBaselineReportError(f"unsupported set: {set_name}")
        arrival_value = raw_set.get("arrival_manifest")
        raw_models = raw_set.get("models")
        raw_mechanisms = raw_set.get("mechanisms")
        if not isinstance(arrival_value, str):
            raise FiveBaselineReportError(f"{set_name} arrival manifest is missing")
        if not isinstance(raw_models, list) or not raw_models or not all(
            isinstance(model, Mapping) for model in raw_models
        ):
            raise FiveBaselineReportError(f"{set_name} models are invalid")
        if not isinstance(raw_mechanisms, Mapping):
            raise FiveBaselineReportError(f"{set_name} mechanisms must be an object")
        try:
            raw_mechanisms = canonical_keys(raw_mechanisms)
        except ValueError as error:
            raise FiveBaselineReportError(
                f"{set_name} mechanisms contain ambiguous aliases"
            ) from error
        if set(raw_mechanisms) != set(MECHANISMS):
            raise FiveBaselineReportError(
                f"{set_name} mechanisms must be exactly {list(MECHANISMS)}"
            )
        models: list[dict[str, object]] = []
        for index, model in enumerate(raw_models):
            architecture = model.get("architecture")
            model_id = model.get("model_id")
            if (
                model.get("client_id") != index
                or not isinstance(architecture, str)
                or not architecture
                or not isinstance(model_id, str)
                or not model_id
                or model.get("batch") != 4
            ):
                raise FiveBaselineReportError(f"{set_name} model {index} is invalid")
            models.append(dict(model))
        try:
            arrival_path = Path(arrival_value).expanduser().resolve(strict=True)
            arrivals = read_manifest(arrival_path)
        except (OSError, ValueError) as error:
            raise FiveBaselineReportError(
                f"cannot read {set_name} arrival manifest: {error}"
            ) from error
        expected_ids = {arrival.request_id: arrival.client_id for arrival in arrivals}
        if set(expected_ids.values()) != set(range(len(models))):
            raise FiveBaselineReportError(f"{set_name} arrivals differ from model clients")

        mechanisms: dict[str, object] = {}
        evidence: dict[str, object] = {}
        for label in MECHANISMS:
            config = raw_mechanisms[label]
            if not isinstance(config, Mapping):
                raise FiveBaselineReportError(f"{set_name} {label} config is invalid")
            reader = config.get("reader")
            raw_runs = config.get("runs")
            if reader not in READERS or not isinstance(raw_runs, list) or len(raw_runs) != 3:
                raise FiveBaselineReportError(
                    f"{set_name} {label} requires one reader and three runs"
                )
            repeat_metrics = []
            files: list[dict[str, str]] = []
            for run in raw_runs:
                if not isinstance(run, str):
                    raise FiveBaselineReportError(f"{set_name} {label} run path is invalid")
                reduced, run_files = _normalize_run(
                    Path(run),
                    reader=str(reader),
                    models=models,
                    expected_ids=expected_ids,
                )
                repeat_metrics.append(reduced)
                files.extend(run_files)
            mechanisms[label] = _reduce_runs(repeat_metrics)
            evidence[label] = {
                "reader": reader,
                "files": files,
            }

        typed_mechanisms = mechanisms  # keep the nested report construction readable
        ranking = sorted(
            MECHANISMS,
            key=lambda label: float(
                typed_mechanisms[label]["overall"]["service_ms"]["mean"]  # type: ignore[index]
            ),
        )
        checks = {
            "costm_first": ranking[0] == "CoSTM",
            "bless_second": ranking[1] == "BLESS",
        }
        all_costm_first = all_costm_first and checks["costm_first"]
        all_bless_second = all_bless_second and checks["bless_second"]
        output_sets[set_name] = {
            "arrival_manifest": os.fspath(arrival_path),
            "arrival_manifest_sha256": _sha256(arrival_path),
            "offered_per_repeat": len(expected_ids),
            "models": models,
            "mechanisms": mechanisms,
            "evidence": evidence,
            "overall_service_mean_ranking": ranking,
            "hypothesis_checks": checks,
            "winner_counts": _winner_counts(typed_mechanisms),
            "overall_ratios": _ratios(typed_mechanisms),
        }
    return {
        "schema_version": 1,
        "status": "passed",
        "manifest": {
            "path": os.fspath(selected_manifest),
            "sha256": _sha256(selected_manifest),
        },
        "reducer": "within-repeat arithmetic mean and linear p50/p95/p99, then median across three repeats",
        "sets": output_sets,
        "hypothesis_checks": {
            "costm_first_in_every_set": all_costm_first,
            "bless_second_in_every_set": all_bless_second,
            "ranking_is_acceptance_gate": False,
        },
    }


def markdown_report(report: Mapping[str, object]) -> str:
    lines = [
        "# Five-Mechanism N-way Comparison",
        "",
        "All values are milliseconds. Each cell is the median of three within-repeat statistics.",
        "",
    ]
    sets = report["sets"]
    assert isinstance(sets, Mapping)
    for set_name in ("n3", "n5", "n7"):
        if set_name not in sets:
            continue
        result = sets[set_name]
        assert isinstance(result, Mapping)
        lines.extend(
            [
                f"## {set_name.upper()}",
                "",
                "| Mechanism | Mean | p50 | p95 | p99 |",
                "|:---|---:|---:|---:|---:|",
            ]
        )
        mechanisms = result["mechanisms"]
        for label in MECHANISMS:
            service = mechanisms[label]["overall"]["service_ms"]  # type: ignore[index]
            lines.append(
                f"| {label} | {service['mean']:.3f} | {service['p50']:.3f} | "
                f"{service['p95']:.3f} | {service['p99']:.3f} |"
            )
        lines.extend(
            [
                "",
                "Overall service-mean ranking: "
                + " < ".join(result["overall_service_mean_ranking"]),  # type: ignore[arg-type]
                "",
            ]
        )
        models = result["models"]
        for model in models:  # type: ignore[assignment]
            architecture = model["architecture"]
            lines.extend(
                [
                    f"### {architecture}",
                    "",
                    "| Mechanism | Mean | p50 | p95 | p99 |",
                    "|:---|---:|---:|---:|---:|",
                ]
            )
            for label in MECHANISMS:
                service = mechanisms[label]["models"][architecture]["service_ms"]  # type: ignore[index]
                lines.append(
                    f"| {label} | {service['mean']:.3f} | {service['p50']:.3f} | "
                    f"{service['p95']:.3f} | {service['p99']:.3f} |"
                )
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        report = build_report(args.manifest)
        output_json = args.output_json.expanduser().resolve(strict=False)
        output_markdown = args.output_markdown.expanduser().resolve(strict=False)
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_markdown.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        output_markdown.write_text(markdown_report(report), encoding="utf-8")
    except (FiveBaselineReportError, OSError) as error:
        print(f"error: {error}")
        return 2
    print(json.dumps(report["hypothesis_checks"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
