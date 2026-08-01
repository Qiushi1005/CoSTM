#!/usr/bin/env python3
"""Build measured RTX service curves and isolated SLO capacity for edge models."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from typing import Sequence


COSTM_ROOT = Path(__file__).resolve().parents[1]
if os.fspath(COSTM_ROOT) not in sys.path:
    sys.path.insert(0, os.fspath(COSTM_ROOT))

from costm.edge import capacity_document, load_edge_contract  # noqa: E402
from costm.edge.profiles import EdgeProfileError, write_json  # noqa: E402


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--replace", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    try:
        contract = load_edge_contract(args.contract)
        output = contract.catalogs.capacity if args.output is None else args.output
        selected = write_json(
            output,
            capacity_document(contract),
            replace=args.replace,
        )
        print(os.fspath(selected))
        return 0
    except (EdgeProfileError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
