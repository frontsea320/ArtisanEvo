#!/usr/bin/env bash
set -euo pipefail

SESSION_NAME="${1:-artisan_screen_test}"
PART_ID="${2:-00}"
DATA_PREFIX="${3:-complexdata_part_}"
RUNS="${4:-1}"
CONDA_ENV="${5:-artevo}"
CONDA_BASE="${CONDA_BASE:-}"
CONDA_SH="${CONDA_SH:-}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATASET_DIR="${ROOT_DIR}/../dataset"

detect_conda_sh() {
  local candidates=()

  if [[ -n "${CONDA_SH}" ]]; then
    candidates+=("${CONDA_SH}")
  fi
  if [[ -n "${CONDA_BASE}" ]]; then
    candidates+=("${CONDA_BASE}/etc/profile.d/conda.sh")
  fi
  if [[ -n "${CONDA_EXE:-}" ]]; then
    local exe_base
    exe_base="$(cd "$(dirname "${CONDA_EXE}")/.." && pwd)"
    candidates+=("${exe_base}/etc/profile.d/conda.sh")
  fi

  candidates+=(
    "${HOME}/miniconda3/etc/profile.d/conda.sh"
    "${HOME}/anaconda3/etc/profile.d/conda.sh"
    "/opt/conda/etc/profile.d/conda.sh"
    "/usr/local/miniconda3/etc/profile.d/conda.sh"
    "/root/miniconda3/etc/profile.d/conda.sh"
  )

  if command -v conda >/dev/null 2>&1; then
    local base
    base="$(conda info --base 2>/dev/null || true)"
    if [[ -n "${base}" ]]; then
      candidates+=("${base}/etc/profile.d/conda.sh")
    fi
  fi

  for c in "${candidates[@]}"; do
    if [[ -n "${c}" && -f "${c}" ]]; then
      echo "${c}"
      return 0
    fi
  done
  return 1
}

if [[ -z "${CONDA_SH}" || ! -f "${CONDA_SH}" ]]; then
  if CONDA_SH_DETECTED="$(detect_conda_sh)"; then
    CONDA_SH="${CONDA_SH_DETECTED}"
  fi
fi

# Construct command string
cmd="cd \"${ROOT_DIR}\"; "

# Conda activation
cmd+="if [[ -f \"${CONDA_SH}\" ]]; then source \"${CONDA_SH}\"; conda activate \"${CONDA_ENV}\"; else echo \"conda.sh not found.\"; fi; "

# ---------------------------------------------------------
# Test Variable: ORION_GMEM_CONTROL=v1
# We want to see if this causes a crash in 'screen' as well.
# ---------------------------------------------------------
cmd+="export ORION_GMEM_CONTROL=v1; "

# Run specific dataset
dataset_file="test_rein.json"
cmd+="echo \"Processing ${dataset_file}...\"; "
cmd+="python3 run.py --runs ${RUNS} --dataset ${dataset_file}; "
cmd+="echo 'Process finished. Press Enter to exit.'; read"

echo "Starting detached screen session '${SESSION_NAME}' running part ${PART_ID}..."
echo "Command being run: $cmd"

# Launch screen in detached mode
# -d -m: Start in detached mode
# -S: Name the session
# bash -c: Run the command string
screen -dmS "${SESSION_NAME}" bash -c "${cmd}"

echo "---------------------------------------------------"
echo "Screen session '${SESSION_NAME}' started."
echo "To view output, run: screen -r ${SESSION_NAME}"
echo "---------------------------------------------------"
