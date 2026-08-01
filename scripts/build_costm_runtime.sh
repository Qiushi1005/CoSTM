#!/usr/bin/env bash
set -euo pipefail

costm_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
native_root="${costm_root}/native/costm"
output="${1:-/tmp/costm-native}"
provenance="${output}.provenance.json"
repo_root="$(git -C "${costm_root}" rev-parse --show-toplevel)"
output_dir="$(dirname "${output}")"
mkdir -p "${output_dir}"

if [[ -e "${output}" || -e "${provenance}" ]]; then
  printf 'refusing to overwrite binary or provenance: %s\n' "${output}" >&2
  exit 2
fi

if [[ -n "$(git -C "${repo_root}" status --porcelain=v1)" ]]; then
  printf 'refusing to build provenance from a dirty git worktree\n' >&2
  exit 2
fi

output_name="$(basename "${output}")"
temporary="$(mktemp "${output_dir}/.${output_name}.build.XXXXXX")"
rm -f "${temporary}"
dependencies="${temporary}.d"
staged_provenance="${temporary}.provenance.json"
published=false
cleanup() {
  if [[ "${published}" != true ]]; then
    if [[ -e "${provenance}" && "${provenance}" -ef "${staged_provenance}" ]]; then
      rm -f "${provenance}"
    fi
    if [[ -e "${output}" && "${output}" -ef "${temporary}" ]]; then
      rm -f "${output}"
    fi
  fi
  rm -f "${temporary}" "${dependencies}" "${staged_provenance}"
}
trap cleanup EXIT

source_files=(
  "${native_root}/artifact_loader.cpp"
  "${native_root}/benchmark_manager.cpp"
  "${native_root}/profile_loader.cpp"
  "${native_root}/execution_config.cpp"
  "${native_root}/squad_scheduler.cpp"
  "${native_root}/sm_lease_table.cpp"
  "${native_root}/memory_contract.cpp"
  "${native_root}/cuda_status.cpp"
  "${native_root}/vmm_arena.cpp"
  "${native_root}/context_pool.cpp"
  "${native_root}/native_executor.cpp"
  "${native_root}/benchmark_main.cpp"
)
compiler_argv=(
  g++ -std=c++17 -O2 -pthread -Wall -Wextra -Werror
  -I"${native_root}"
  "${source_files[@]}"
  -Wl,-l:libcuda.so.1 -o "${temporary}"
)
"${compiler_argv[@]}"
g++ -std=c++17 -I"${native_root}" -MM "${source_files[@]}" >"${dependencies}"

provenance_argv=(
  python3 "${costm_root}/tools/write_native_build_provenance.py"
  --binary "${temporary}"
  --published-binary "${output}"
  --output "${staged_provenance}"
  --source-root "${costm_root}"
  --repo-root "${repo_root}"
  --build-target costm_runtime
  --dependency-file "${dependencies}"
)
"${provenance_argv[@]}" -- "${compiler_argv[@]}"
if [[ -n "$(git -C "${repo_root}" status --porcelain=v1)" ]]; then
  printf 'refusing to publish provenance from a dirty git worktree\n' >&2
  exit 2
fi

ln "${staged_provenance}" "${provenance}"
ln "${temporary}" "${output}"
published=true

printf '%s\n' "${output}"
