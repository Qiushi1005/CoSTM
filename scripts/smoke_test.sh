#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON:-python3}"
run_figures=0
if [[ "${1:-}" == "--with-figures" ]]; then
  run_figures=1
elif [[ $# -ne 0 ]]; then
  echo "usage: $0 [--with-figures]" >&2
  exit 2
fi

scratch="$(mktemp -d "${TMPDIR:-/tmp}/costm-smoke.XXXXXX")"
cleanup() {
  find "${scratch}" -mindepth 1 -delete
  rmdir "${scratch}"
}
trap cleanup EXIT
export PYTHONDONTWRITEBYTECODE=1

cd "${repo_root}"
"${python_bin}" tools/check_release.py
"${python_bin}" tools/audit_anonymity.py
"${python_bin}" -m unittest discover -s tests -p 'test_*.py'
"${python_bin}" tools/generate_single_node_arrivals.py \
  --n 3 --rps 1 --duration-seconds 1 --seed 7 \
  --output "${scratch}/arrival.csv"
"${python_bin}" tools/run_single_node.py \
  --n 3 --mechanism costm --binary "${scratch}/costm-native" \
  --arrival "${scratch}/arrival.csv" \
  --artifact-root "${scratch}/artifacts" \
  --profile-root "${scratch}/profiles" \
  --result-dir "${scratch}/result" --dry-run >/dev/null

if [[ ${run_figures} -eq 1 ]]; then
  "${repo_root}/scripts/reproduce_figures.sh" "${scratch}/figures"
fi

echo "smoke test passed"
