#!/usr/bin/env bash

set -euo pipefail

MODE="${1:-all}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PLATFORM_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-diffusiondrive}"
GPU_ID="${GPU_ID:-0}"
NAVSIM_MAX_SCENES="${NAVSIM_MAX_SCENES:-1}"
NAVSIM_SEED="${NAVSIM_SEED:-2026}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-m1_diffusiondrive_navmini_smoke}"
NAVSIM_METRIC_CACHE_ROOT="${NAVSIM_METRIC_CACHE_ROOT:-${E2E_OUTPUT_ROOT:-}/metric_cache}"
E2E_RUNTIME_METADATA="${E2E_RUNTIME_METADATA:-${E2E_OUTPUT_ROOT:-}/${EXPERIMENT_NAME}/runtime.json}"

required_variables=(
  DIFFUSIONDRIVE_ROOT
  NAVSIM_DATA_ROOT
  NUPLAN_MAP_ROOT
  E2E_OUTPUT_ROOT
  DIFFUSIONDRIVE_CHECKPOINT
  DIFFUSIONDRIVE_ANCHORS
  DIFFUSIONDRIVE_BACKBONE
)

for variable_name in "${required_variables[@]}"; do
  if [[ -z "${!variable_name:-}" ]]; then
    echo "Missing required environment variable: ${variable_name}" >&2
    exit 2
  fi
done

if [[ ! -d "${DIFFUSIONDRIVE_ROOT}/navsim" ]]; then
  echo "DiffusionDrive checkout is invalid: ${DIFFUSIONDRIVE_ROOT}" >&2
  exit 2
fi

export OPENSCENE_DATA_ROOT="${NAVSIM_DATA_ROOT}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAP_ROOT}"
export NAVSIM_EXP_ROOT="${E2E_OUTPUT_ROOT}"
export PYTHONPATH="${DIFFUSIONDRIVE_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

mkdir -p "${NAVSIM_METRIC_CACHE_ROOT}" "${E2E_OUTPUT_ROOT}"
cd "${DIFFUSIONDRIVE_ROOT}"

python_command=(conda run -n "${CONDA_ENV_NAME}" python)

cache_metrics() {
  "${python_command[@]}" navsim/planning/script/run_metric_caching.py \
    train_test_split=navmini \
    worker=sequential \
    train_test_split.scene_filter.max_scenes="${NAVSIM_MAX_SCENES}" \
    cache.cache_path="${NAVSIM_METRIC_CACHE_ROOT}"
}

run_evaluation() {
  PYTHONHASHSEED="${NAVSIM_SEED}" \
  CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}" \
  CUDA_VISIBLE_DEVICES="${GPU_ID}" \
  "${python_command[@]}" "${PLATFORM_ROOT}/tools/navsim/run_seeded_pdm_score.py" \
    --upstream-root "${DIFFUSIONDRIVE_ROOT}" \
    --seed "${NAVSIM_SEED}" \
    --runtime-metadata "${E2E_RUNTIME_METADATA}" \
    -- \
    train_test_split=navmini \
    worker=sequential \
    train_test_split.scene_filter.max_scenes="${NAVSIM_MAX_SCENES}" \
    agent=diffusiondrive_agent \
    agent.checkpoint_path="${DIFFUSIONDRIVE_CHECKPOINT}" \
    +agent.config.plan_anchor_path="${DIFFUSIONDRIVE_ANCHORS}" \
    +agent.config.bkb_path="${DIFFUSIONDRIVE_BACKBONE}" \
    metric_cache_path="${NAVSIM_METRIC_CACHE_ROOT}" \
    experiment_name="${EXPERIMENT_NAME}"
}

case "${MODE}" in
  cache)
    cache_metrics
    ;;
  eval)
    run_evaluation
    ;;
  all)
    cache_metrics
    run_evaluation
    ;;
  *)
    echo "Usage: $0 [cache|eval|all]" >&2
    exit 2
    ;;
esac
