#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PLATFORM_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
REPEAT_COUNT="${NAVSIM_REPEAT_COUNT:-3}"
SEED="${NAVSIM_SEED:-2026}"
BASE_EXPERIMENT_NAME="${EXPERIMENT_NAME:-m1_diffusiondrive_navmini_stability}"

if [[ -z "${E2E_OUTPUT_ROOT:-}" ]]; then
  echo "Missing required environment variable: E2E_OUTPUT_ROOT" >&2
  exit 2
fi

SUMMARY_PATH="${NAVSIM_STABILITY_SUMMARY:-${E2E_OUTPUT_ROOT}/${BASE_EXPERIMENT_NAME}/summary.json}"

if (( REPEAT_COUNT < 1 )); then
  echo "NAVSIM_REPEAT_COUNT must be at least 1" >&2
  exit 2
fi

summary_arguments=()
for repeat_index in $(seq 1 "${REPEAT_COUNT}"); do
  run_name="${BASE_EXPERIMENT_NAME}_seed${SEED}_repeat${repeat_index}"
  export EXPERIMENT_NAME="${run_name}"
  export NAVSIM_SEED="${SEED}"
  export E2E_RUNTIME_METADATA="${E2E_OUTPUT_ROOT}/${run_name}/runtime.json"

  bash "${SCRIPT_DIR}/run_diffusiondrive_smoke.sh" eval

  csv_path="$(
    find "${E2E_OUTPUT_ROOT}/${run_name}" -type f -name '*.csv' -print \
      | sort \
      | tail -n 1
  )"
  if [[ -z "${csv_path}" ]]; then
    echo "No PDM CSV found for ${run_name}" >&2
    exit 2
  fi
  summary_arguments+=(
    --run
    "repeat-${repeat_index}|${csv_path}|${E2E_RUNTIME_METADATA}"
  )
done

conda run -n "${CONDA_ENV_NAME:-diffusiondrive}" python \
  "${SCRIPT_DIR}/summarize_pdm_runs.py" \
  "${summary_arguments[@]}" \
  --output "${SUMMARY_PATH}" \
  --tolerance "${NAVSIM_REPRO_TOLERANCE:-0.0}"
