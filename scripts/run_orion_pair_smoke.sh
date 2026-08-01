#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
COSTM_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd -P)"
PYTHON_BIN="${COSTM_PYTHON_BIN:-python3}"
DEFAULT_CONFIG="${COSTM_ORION_CONFIG:-${COSTM_ROOT}/results/orion/config.json}"
DATA_ROOT="${COSTM_ROOT}/results/orion"

CONFIG_PATH="${DEFAULT_CONFIG}"
RUN_ID=""
TIMEOUT_SECONDS=300
RUN_PID=""
RUN_PGID=""
SAMPLER_PID=""
LAUNCH_EXIT_CODE="null"
TIMED_OUT=false
RESULT_DIR=""
EXPLICIT_RESULT_DIR=""
SKIP_BUILD=false
EXPECTED_SM=80
OWNED_PROCESSES=""

usage() {
  cat <<EOF
Usage: $(basename "$0") [--config PATH] [--run-id ID] [--result-dir PATH]
       [--timeout-seconds SECONDS] [--python PATH] [--expected-sm COUNT]
       [--skip-build]

Runs the clean full-GPU Orion ResNet50/MobileNetV2 pair smoke. The GPU must be
idle and NVIDIA MPS must not be running. Evidence is written below:
  ${DATA_ROOT}/<run-id>/clean_orion_pair
EOF
}

while (($#)); do
  case "$1" in
    --config)
      [[ $# -ge 2 ]] || { echo "--config requires a path" >&2; exit 2; }
      CONFIG_PATH="$2"
      shift 2
      ;;
    --run-id)
      [[ $# -ge 2 ]] || { echo "--run-id requires an identifier" >&2; exit 2; }
      RUN_ID="$2"
      shift 2
      ;;
    --timeout-seconds)
      [[ $# -ge 2 ]] || { echo "--timeout-seconds requires an integer" >&2; exit 2; }
      TIMEOUT_SECONDS="$2"
      shift 2
      ;;
    --result-dir)
      [[ $# -ge 2 ]] || { echo "--result-dir requires a path" >&2; exit 2; }
      EXPLICIT_RESULT_DIR="$2"
      shift 2
      ;;
    --python)
      [[ $# -ge 2 ]] || { echo "--python requires a path" >&2; exit 2; }
      PYTHON_BIN="$2"
      shift 2
      ;;
    --expected-sm)
      [[ $# -ge 2 ]] || { echo "--expected-sm requires an integer" >&2; exit 2; }
      EXPECTED_SM="$2"
      shift 2
      ;;
    --skip-build)
      SKIP_BUILD=true
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

[[ "${TIMEOUT_SECONDS}" =~ ^[1-9][0-9]*$ ]] || {
  echo "--timeout-seconds must be a positive integer" >&2
  exit 2
}
[[ "${EXPECTED_SM}" =~ ^[1-9][0-9]*$ ]] || {
  echo "--expected-sm must be a positive integer" >&2
  exit 2
}

if [[ -z "${RUN_ID}" ]]; then
  RUN_ID="$(date -u +%Y%m%dT%H%M%S.%NZ)-$$-${RANDOM}"
fi
[[ "${RUN_ID}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || {
  echo "run id contains unsupported characters: ${RUN_ID}" >&2
  exit 2
}
[[ "${RUN_ID}" != "." && "${RUN_ID}" != ".." ]] || {
  echo "run id cannot be ${RUN_ID}" >&2
  exit 2
}

for executable in "${PYTHON_BIN}" nvidia-smi setsid timeout ps awk; do
  command -v "${executable}" >/dev/null 2>&1 || {
    echo "required executable is unavailable: ${executable}" >&2
    exit 2
  }
done
[[ -f "${CONFIG_PATH}" ]] || {
  echo "Orion pair config does not exist: ${CONFIG_PATH}" >&2
  exit 2
}
CONFIG_PATH="$(realpath "${CONFIG_PATH}")"

mkdir -p "${DATA_ROOT}"
if [[ -n "${EXPLICIT_RESULT_DIR}" ]]; then
  RESULT_DIR="$(realpath -m "${EXPLICIT_RESULT_DIR}")"
  RUN_ROOT="$(dirname "${RESULT_DIR}")"
  mkdir -p "${RUN_ROOT}"
  mkdir "${RESULT_DIR}"
else
  RUN_ROOT="${DATA_ROOT}/${RUN_ID}"
  RESULT_DIR="${RUN_ROOT}/clean_orion_pair"
  mkdir "${RUN_ROOT}"
  mkdir "${RESULT_DIR}"
fi
mkdir "${RESULT_DIR}/process_maps"
OWNED_PROCESSES="${RESULT_DIR}/owned_processes.tsv"
: >"${OWNED_PROCESSES}"
printf '%s\n' "${RUN_ID}" >"${RESULT_DIR}/run_id.txt"

# Full-GPU baseline: never inherit an MPS quota or historical Orion preload.
unset CUDA_MPS_ACTIVE_THREAD_PERCENTAGE
unset CUDA_MPS_PIPE_DIRECTORY
unset CUDA_MPS_LOG_DIRECTORY
unset CUDA_MPS_PINNED_DEVICE_MEM_LIMIT
unset LD_PRELOAD
unset LD_LIBRARY_PATH
unset ORION_HOME
export PYTHONPATH="${COSTM_ROOT}"
export COSTM_RESULT_DIR="${RESULT_DIR}"

query_compute_apps() {
  nvidia-smi \
    --query-compute-apps=pid,process_name,gpu_uuid \
    --format=csv,noheader,nounits
}

list_mps_processes() {
  ps -e -o pid=,args= | awk '
    $2 ~ /(^|\/)nvidia-cuda-mps-(control|server)$/ { print }
  '
}

session_pids() {
  local session_id="$1"
  ps -e -o pid=,sid= | awk -v sid="${session_id}" '$2 == sid { print $1 }'
}

record_owned_process() {
  local pid="$1"
  local start_time command_line
  [[ -r "/proc/${pid}/stat" ]] || return 0
  start_time="$(awk '{ print $22 }' "/proc/${pid}/stat" 2>/dev/null)" || return 0
  grep -Fq "${pid}"$'\t'"${start_time}"$'\t' "${OWNED_PROCESSES}" 2>/dev/null && return 0
  command_line="$(tr '\0' ' ' <"/proc/${pid}/cmdline" 2>/dev/null)"
  printf '%s\t%s\t%s\n' "${pid}" "${start_time}" "${command_line}" >>"${OWNED_PROCESSES}"
}

capture_process_evidence() {
  local sequence="$1"
  local sample_id pid
  sample_id="$(printf '%06d' "${sequence}")"
  ps -e -o pid=,ppid=,pgid=,sid=,stat=,comm=,args= \
    >"${RESULT_DIR}/process_maps/${sample_id}.processes.txt" 2>&1 || true
  while read -r pid; do
    [[ -n "${pid}" ]] || continue
    record_owned_process "${pid}"
    if [[ -r "/proc/${pid}/maps" ]]; then
      cp "/proc/${pid}/maps" \
        "${RESULT_DIR}/process_maps/${sample_id}.pid-${pid}.maps" 2>/dev/null || true
    fi
  done < <(session_pids "${RUN_PGID}")
}

sample_while_running() {
  local sequence=0
  set +e
  while kill -0 "${RUN_PID}" 2>/dev/null; do
    sequence=$((sequence + 1))
    capture_process_evidence "${sequence}"
    if ((sequence == 1)); then
      nvidia-smi >"${RESULT_DIR}/nvidia-smi.during.txt" 2>&1
      query_compute_apps >"${RESULT_DIR}/compute_apps.during.csv" 2>&1
      list_mps_processes >"${RESULT_DIR}/mps_processes.during.txt" 2>&1
    fi
    sleep 0.5
  done
}

terminate_run_group() {
  local attempt
  [[ -n "${RUN_PGID}" ]] || return 0
  if session_pids "${RUN_PGID}" | grep -q .; then
    kill -TERM -- "-${RUN_PGID}" 2>/dev/null || true
    for attempt in {1..50}; do
      session_pids "${RUN_PGID}" | grep -q . || return 0
      sleep 0.1
    done
    kill -KILL -- "-${RUN_PGID}" 2>/dev/null || true
  fi
}

write_exit_evidence() {
  local wrapper_exit_code="$1"
  local cleanup_ok="$2"
  printf '%s\n' "${wrapper_exit_code}" >"${RESULT_DIR}/exit_code.txt"
  printf '%s\n' "${LAUNCH_EXIT_CODE}" >"${RESULT_DIR}/launcher_exit_code.txt"
  cat >"${RESULT_DIR}/exit.json" <<EOF
{
  "cleanup_ok": ${cleanup_ok},
  "launcher_exit_code": ${LAUNCH_EXIT_CODE},
  "timed_out": ${TIMED_OUT},
  "wrapper_exit_code": ${wrapper_exit_code}
}
EOF
}

cleanup() {
  local original_status=$?
  local final_status cleanup_ok residual_pid expected_start actual_start
  trap - EXIT INT TERM
  set +e

  if [[ -n "${SAMPLER_PID}" ]]; then
    kill "${SAMPLER_PID}" 2>/dev/null || true
    wait "${SAMPLER_PID}" 2>/dev/null || true
  fi
  terminate_run_group

  nvidia-smi >"${RESULT_DIR}/nvidia-smi.after.txt" 2>&1
  query_compute_apps >"${RESULT_DIR}/compute_apps.after.csv" 2>&1
  list_mps_processes >"${RESULT_DIR}/mps_processes.after.txt" 2>&1
  : >"${RESULT_DIR}/residual_processes.tsv"

  cleanup_ok=true
  if [[ -n "${RUN_PGID}" ]] && session_pids "${RUN_PGID}" | grep -q .; then
    session_pids "${RUN_PGID}" >>"${RESULT_DIR}/residual_processes.tsv"
    cleanup_ok=false
  fi
  while IFS=$'\t' read -r residual_pid expected_start _; do
    [[ -n "${residual_pid}" && -r "/proc/${residual_pid}/stat" ]] || continue
    actual_start="$(awk '{ print $22 }' "/proc/${residual_pid}/stat" 2>/dev/null)"
    if [[ "${actual_start}" == "${expected_start}" ]]; then
      printf '%s\t%s\n' "${residual_pid}" "${actual_start}" \
        >>"${RESULT_DIR}/residual_processes.tsv"
      cleanup_ok=false
    fi
  done <"${OWNED_PROCESSES}"
  if grep -q '[^[:space:]]' "${RESULT_DIR}/compute_apps.after.csv"; then
    cleanup_ok=false
  fi
  if grep -q '[^[:space:]]' "${RESULT_DIR}/mps_processes.after.txt"; then
    cleanup_ok=false
  fi

  final_status="${original_status}"
  if [[ "${cleanup_ok}" != true ]]; then
    final_status=1
  fi
  write_exit_evidence "${final_status}" "${cleanup_ok}"
  printf 'CoSTM Orion smoke evidence: %s\n' "${RESULT_DIR}"
  exit "${final_status}"
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

nvidia-smi >"${RESULT_DIR}/nvidia-smi.before.txt" 2>&1
query_compute_apps >"${RESULT_DIR}/compute_apps.before.csv" 2>&1
list_mps_processes >"${RESULT_DIR}/mps_processes.before.txt" 2>&1
if grep -q '[^[:space:]]' "${RESULT_DIR}/compute_apps.before.csv"; then
  echo "GPU is not idle; refusing to start Orion" >&2
  exit 3
fi
if grep -q '[^[:space:]]' "${RESULT_DIR}/mps_processes.before.txt"; then
  echo "NVIDIA MPS is active; refusing full-GPU Orion baseline" >&2
  exit 3
fi

"${PYTHON_BIN}" - "${RESULT_DIR}/environment.json" "${CONFIG_PATH}" \
  "${TIMEOUT_SECONDS}" <<'PY'
import json
import os
import sys

output, config, timeout_seconds = sys.argv[1:]
document = {
    "config": config,
    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "ld_library_path": os.environ.get("LD_LIBRARY_PATH"),
    "ld_preload": os.environ.get("LD_PRELOAD"),
    "mps_active_thread_percentage": os.environ.get(
        "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"
    ),
    "mps_log_directory": os.environ.get("CUDA_MPS_LOG_DIRECTORY"),
    "mps_pipe_directory": os.environ.get("CUDA_MPS_PIPE_DIRECTORY"),
    "python": sys.executable,
    "pythonpath": os.environ.get("PYTHONPATH"),
    "result_dir": os.environ["COSTM_RESULT_DIR"],
    "costm_root": os.environ["PYTHONPATH"],
    "timeout_seconds": int(timeout_seconds),
}
with open(output, "w", encoding="utf-8") as handle:
    json.dump(document, handle, indent=2, sort_keys=True)
    handle.write("\n")
PY

BUILD_COMMAND=("${PYTHON_BIN}" "${COSTM_ROOT}/tools/build_orion_runtime.py" --clean)
printf '%q ' "${BUILD_COMMAND[@]}" >"${RESULT_DIR}/build_command.txt"
printf '\n' >>"${RESULT_DIR}/build_command.txt"
if [[ "${SKIP_BUILD}" == true ]]; then
  printf 'reused current validated build\n' >"${RESULT_DIR}/build.stdout.txt"
  : >"${RESULT_DIR}/build.stderr.txt"
else
  "${BUILD_COMMAND[@]}" \
    >"${RESULT_DIR}/build.stdout.txt" \
    2>"${RESULT_DIR}/build.stderr.txt"
fi
cp "${COSTM_ROOT}/build/orion_runtime/build_manifest.json" \
  "${RESULT_DIR}/build_manifest.json"
export COSTM_CONTEXT_AUDIT_LIB="${COSTM_ROOT}/build/orion_runtime/lib/context_audit.so"

LAUNCH_COMMAND=(
  "${PYTHON_BIN}"
  -m costm.runtime.orion_launcher
  --config "${CONFIG_PATH}"
  --result-dir "${RESULT_DIR}"
  --python "${PYTHON_BIN}"
  --expected-sm "${EXPECTED_SM}"
  run
)
{
  printf 'cd %q\n' "${COSTM_ROOT}"
  printf 'PYTHONPATH=%q COSTM_RESULT_DIR=%q ' "${PYTHONPATH}" "${RESULT_DIR}"
  printf '%q ' "${LAUNCH_COMMAND[@]}"
  printf '\n'
} >"${RESULT_DIR}/command.txt"

(
  cd "${COSTM_ROOT}"
  exec setsid timeout --signal=TERM --kill-after=10s \
    "${TIMEOUT_SECONDS}s" "${LAUNCH_COMMAND[@]}"
) >"${RESULT_DIR}/stdout.txt" 2>"${RESULT_DIR}/stderr.txt" &
RUN_PID=$!
RUN_PGID="${RUN_PID}"

sample_while_running &
SAMPLER_PID=$!

set +e
wait "${RUN_PID}"
LAUNCH_EXIT_CODE=$?
set -e
wait "${SAMPLER_PID}" 2>/dev/null || true
SAMPLER_PID=""

if [[ "${LAUNCH_EXIT_CODE}" -eq 124 || "${LAUNCH_EXIT_CODE}" -eq 137 ]]; then
  TIMED_OUT=true
fi
if [[ "${LAUNCH_EXIT_CODE}" -ne 0 ]]; then
  exit "${LAUNCH_EXIT_CODE}"
fi
