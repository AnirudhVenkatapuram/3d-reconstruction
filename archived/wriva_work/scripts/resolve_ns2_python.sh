#!/usr/bin/env bash
# Resolve a Python >=3.8 for overnight helpers (system python3 on Rivanna is 3.6).
# Prefer ns2, then dreamsim, then python3.
#
# Usage: source this file, then use "${NS2_PYTHON}"
resolve_ns2_python() {
  local candidates=(
    "${NS2_PYTHON:-}"
    "/scratch/${USER}/conda/envs/ns2/bin/python"
    "${HOME}/.conda/envs/ns2/bin/python"
    "/scratch/${USER}/conda/envs/dreamsim/bin/python"
    "${HOME}/.conda/envs/dreamsim/bin/python"
  )
  local c
  for c in "${candidates[@]}"; do
    if [[ -n "${c}" && -x "${c}" ]]; then
      NS2_PYTHON="${c}"
      export NS2_PYTHON
      return 0
    fi
  done
  if command -v python3 >/dev/null 2>&1; then
    NS2_PYTHON="$(command -v python3)"
    export NS2_PYTHON
    return 0
  fi
  echo "No usable python found for overnight helpers" >&2
  return 1
}
