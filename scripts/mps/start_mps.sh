#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
source "${SCRIPT_DIR}/../costm_env_compat.sh"
MPS_ROOT="${COSTM_MPS_ROOT:-/tmp/costm_mps}"
PIPE_DIR="${CUDA_MPS_PIPE_DIRECTORY:-${MPS_ROOT}/pipe}"
LOG_DIR="${CUDA_MPS_LOG_DIRECTORY:-${MPS_ROOT}/log}"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'EOF'
Usage: start_mps.sh

Starts the NVIDIA MPS control daemon using /tmp/costm_mps by default.
Override CUDA_MPS_PIPE_DIRECTORY, CUDA_MPS_LOG_DIRECTORY, or COSTM_MPS_ROOT.
EOF
  exit 0
fi

command -v nvidia-cuda-mps-control >/dev/null 2>&1 || {
  echo "nvidia-cuda-mps-control is not available" >&2
  exit 1
}

mkdir -p "${PIPE_DIR}" "${LOG_DIR}"
export CUDA_MPS_PIPE_DIRECTORY="${PIPE_DIR}"
export CUDA_MPS_LOG_DIRECTORY="${LOG_DIR}"

nvidia-cuda-mps-control -d

printf 'CUDA_MPS_PIPE_DIRECTORY=%s\n' "${CUDA_MPS_PIPE_DIRECTORY}"
printf 'CUDA_MPS_LOG_DIRECTORY=%s\n' "${CUDA_MPS_LOG_DIRECTORY}"
pgrep -fa nvidia-cuda-mps-control || true
