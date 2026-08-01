#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
output_root="${1:-${repo_root}/results/figures}"
data_file="${repo_root}/figures/exp1_exp8_metrics.json"
python_bin="${PYTHON:-python3}"
mpl_cache="$(mktemp -d "${TMPDIR:-/tmp}/costm-mpl.XXXXXX")"

cleanup() {
  find "${mpl_cache}" -mindepth 1 -delete
  rmdir "${mpl_cache}"
}
trap cleanup EXIT
export MPLCONFIGDIR="${mpl_cache}"
export PYTHONDONTWRITEBYTECODE=1

mkdir -p "${output_root}/exp3_exp4" "${output_root}/exp5_exp8"

"${python_bin}" "${repo_root}/figures/exp1_five_baseline/plot_five_baseline.py" \
  --data "${data_file}" \
  --output-prefix "${output_root}/exp1_five_baseline"

"${python_bin}" "${repo_root}/figures/exp2_sm_hp/plot_sm_hp_sweep.py" \
  --data "${data_file}" \
  --output-prefix "${output_root}/exp2_reconfiguration_ddl_attainment"

"${python_bin}" "${repo_root}/figures/exp3_exp4/plot_exp3_exp4.py" \
  --data "${data_file}" \
  --output-root "${output_root}/exp3_exp4"

"${python_bin}" "${repo_root}/figures/exp5_exp8/plot_edge_exp5_exp8.py" \
  --data "${data_file}" \
  --output-root "${output_root}/exp5_exp8"

echo "figures written to ${output_root}"
