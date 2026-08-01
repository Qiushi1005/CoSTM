#!/usr/bin/env bash
set -euo pipefail

costm_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
native_root="${costm_root}/native/costm"
output="${1:-${costm_root}/build/ada4090/costm-edge-pair-profiler}"
cuda_include="${CUDA_HOME:-/usr/local/cuda}/include"

if [[ ! -f "${cuda_include}/cuda.h" ]]; then
  for candidate in /usr/include /usr/local/cuda-*/include; do
    if [[ -f "${candidate}/cuda.h" ]]; then
      cuda_include="${candidate}"
      break
    fi
  done
fi
if [[ ! -f "${cuda_include}/cuda.h" ]]; then
  printf 'CUDA driver headers not found; set CUDA_HOME\n' >&2
  exit 2
fi

mkdir -p "$(dirname "${output}")"
g++ -std=c++17 -O2 -Wall -Wextra -Werror -pthread \
  -I"${cuda_include}" \
  -I"${native_root}" \
  "${native_root}/artifact_loader.cpp" \
  "${native_root}/cuda_status.cpp" \
  "${native_root}/vmm_arena.cpp" \
  "${native_root}/context_pool.cpp" \
  "${native_root}/native_executor.cpp" \
  "${native_root}/kernel_profiler.cpp" \
  "${native_root}/pair_profiler_main.cpp" \
  -Wl,-l:libcuda.so.1 -o "${output}"

printf '%s\n' "${output}"
