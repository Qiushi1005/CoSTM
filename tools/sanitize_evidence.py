#!/usr/bin/env python3
"""Replace machine-local evidence paths with stable anonymous identifiers."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence


def anonymous_path(value: str) -> str:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:20]
    return f"evidence://{digest}"


def sanitize_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: sanitize_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [sanitize_value(item) for item in value]
    if isinstance(value, str) and value.startswith("/"):
        return anonymous_path(value)
    return value


def sanitize_json(path: Path) -> None:
    document = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(
        json.dumps(sanitize_value(document), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def sanitize_csv(path: Path) -> None:
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        fields = tuple(reader.fieldnames or ())
        rows = list(reader)
    if not fields:
        raise ValueError(f"CSV has no header: {path}")
    for row in rows:
        for key, value in row.items():
            if isinstance(value, str) and value.startswith("/"):
                row[key] = anonymous_path(value)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args(argv)
    for path in args.paths:
        selected = path.expanduser().resolve(strict=True)
        if selected.suffix == ".json":
            sanitize_json(selected)
        elif selected.suffix == ".csv":
            sanitize_csv(selected)
        else:
            raise ValueError(f"unsupported evidence file: {selected}")
        print(selected)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
