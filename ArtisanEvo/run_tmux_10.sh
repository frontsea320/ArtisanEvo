#!/usr/bin/env bash
set -euo pipefail

SESSION_NAME="${1:-artisan_evo}"
DATA_PREFIX="${2:-complexdata_part_}"
RUNS="${3:-1}"
CONDA_ENV="${4:-artevo}"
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

# Loop to create windows and run commands for each part
for n in {0..9}; do
    i=$(printf "%02d" "${n}")
    WINDOW_NAME="part_${i}"
    
    # Construct command for this specific part
    cmd="cd \"${ROOT_DIR}\"; "
    
    # Conda activation
    cmd+="if [[ -f \"${CONDA_SH}\" ]]; then source \"${CONDA_SH}\"; conda activate \"${CONDA_ENV}\"; else echo \"conda.sh not found.\"; fi; "
    
    # Environment variables
    cmd+="export ORION_GMEM_CONTROL=v1; "
    cmd+="export CUDA_VISIBLE_DEVICES=0; "
    
    # Run specific dataset
    dataset_file="${DATA_PREFIX}${i}.json"
    cmd+="echo \"Processing ${dataset_file}...\"; "
    cmd+="python3 run.py --runs ${RUNS} --dataset ${dataset_file}; "
    
    # Keep window open if needed (optional)
    # cmd+="read -p \"Part ${i} finished.\""

    if [ "$n" -eq 0 ]; then
        # Create session with the first window
        tmux new-session -d -s "${SESSION_NAME}" -n "${WINDOW_NAME}"
    else
        # Create new window for subsequent parts
        tmux new-window -t "${SESSION_NAME}" -n "${WINDOW_NAME}"
    fi

    # Send command
    tmux send-keys -t "${SESSION_NAME}:${WINDOW_NAME}" "${cmd}" C-m
done

tmux select-window -t "${SESSION_NAME}:part_00"
tmux attach -t "${SESSION_NAME}"
