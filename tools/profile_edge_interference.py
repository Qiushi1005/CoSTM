#!/usr/bin/env python3
"""Import paired native slowdown evidence and complete the legal edge SM grid."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from typing import Sequence


COSTM_ROOT = Path(__file__).resolve().parents[1]
if os.fspath(COSTM_ROOT) not in sys.path:
    sys.path.insert(0, os.fspath(COSTM_ROOT))

from costm.edge import (  # noqa: E402
    load_capacity_catalog,
    load_edge_contract,
    load_measured_interference_csv,
    modeled_interference_document,
)
from costm.edge.profiles import EdgeProfileError, write_json  # noqa: E402


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--capacity", type=Path)
    parser.add_argument("--measured-csv", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--replace", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    try:
        contract = load_edge_contract(args.contract)
        capacity_path = contract.catalogs.capacity if args.capacity is None else args.capacity
        capacity = load_capacity_catalog(capacity_path, contract)
        output = contract.catalogs.interference if args.output is None else args.output
        selected = write_json(
            output,
            modeled_interference_document(
                contract,
                capacity,
                ()
                if args.measured_csv is None
                else load_measured_interference_csv(args.measured_csv),
            ),
            replace=args.replace,
        )
        print(os.fspath(selected))
        return 0
    except (EdgeProfileError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
