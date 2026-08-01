#!/usr/bin/env bash
set -euo pipefail

costm_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
native_root="${costm_root}/native/costm"
output="${1:-/tmp/costm-native-online-worker}"
mkdir -p "$(dirname "${output}")"

if [[ -e "${output}" ]]; then
  printf 'refusing to overwrite binary: %s\n' "${output}" >&2
  exit 2
fi

source_files=(
  "${native_root}/artifact_loader.cpp"
  "${native_root}/cuda_status.cpp"
  "${native_root}/vmm_arena.cpp"
  "${native_root}/context_pool.cpp"
  "${native_root}/native_executor.cpp"
  "${native_root}/online_json.cpp"
  "${native_root}/profile_loader.cpp"
  "${native_root}/online_worker_main.cpp"
)

cuda_include=""
cuda_candidates=(
  "/usr/local/cuda/include"
  "/usr/local/cuda/targets/x86_64-linux/include"
  /usr/local/cuda-*/targets/x86_64-linux/include
  "/usr/include"
)
if [[ -n "${CUDA_HOME:-}" ]]; then
  cuda_candidates=("${CUDA_HOME}/include" "${cuda_candidates[@]}")
fi
for candidate in "${cuda_candidates[@]}"; do
  if [[ -f "${candidate}/cuda.h" ]]; then
    cuda_include="${candidate}"
    break
  fi
done
if [[ -z "${cuda_include}" ]]; then
  printf 'cannot locate cuda.h; set CUDA_HOME to the CUDA toolkit root\n' >&2
  exit 2
fi

g++ -std=c++17 -O2 -pthread -Wall -Wextra -Werror \
  -I"${native_root}" -I"${cuda_include}" "${source_files[@]}" \
  -Wl,-l:libcuda.so.1 -o "${output}"

printf '%s\n' "${output}"
