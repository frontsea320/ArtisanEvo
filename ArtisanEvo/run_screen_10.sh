#!/usr/bin/env bash
set -euo pipefail

# Configuration
SESSION_PREFIX="${1:-artisan_part}"
DATA_PREFIX="${2:-complexdata_part_}"
RUNS="${3:-1}"
CONDA_ENV="${4:-artevo}"
CONDA_BASE="${CONDA_BASE:-}"
CONDA_SH="${CONDA_SH:-}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATASET_DIR="${ROOT_DIR}/../dataset"

# ------------------------------------------------------------------------------
# Conda Autodiscovery
# ------------------------------------------------------------------------------
detect_conda_sh() {
  local candidates=()

  if [[ -n "${CONDA_SH}" ]]; then candidates+=("${CONDA_SH}"); fi
  if [[ -n "${CONDA_BASE}" ]]; then candidates+=("${CONDA_BASE}/etc/profile.d/conda.sh"); fi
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
    if [[ -n "${base}" ]]; then candidates+=("${base}/etc/profile.d/conda.sh"); fi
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

# ------------------------------------------------------------------------------
# Main Loop: Launch 10 Screen Sessions
# ------------------------------------------------------------------------------
echo "=================================================================="
echo "Launching 10 Screen Sessions (Parts 00-09)"
echo "Mode: GPU 0 | Env: ${CONDA_ENV} | Orion: v1"
echo "=================================================================="

for n in {0..9}; do
    i=$(printf "%02d" "${n}")
    SESSION_NAME="${SESSION_PREFIX}_${i}"
    
    # Construct the command to run inside the screen
    # 1. CD to dir
    cmd="cd \"${ROOT_DIR}\"; "
    
    # 2. Activate Conda
    cmd+="if [[ -f \"${CONDA_SH}\" ]]; then source \"${CONDA_SH}\"; conda activate \"${CONDA_ENV}\"; else echo \"conda.sh not found\"; fi; "
    
    # 3. Export Environment Variables
    # cmd+="export ORION_GMEM_CONTROL=v1; "
    cmd+="export CUDA_VISIBLE_DEVICES=0; "
    
    # 4. Run Python Script
    dataset_file="${DATA_PREFIX}${i}.json"
    cmd+="echo \"[Screen ${SESSION_NAME}] Processing ${dataset_file}...\"; "
    cmd+="python3 run.py --runs ${RUNS} --dataset ${dataset_file}; "
    
    # 5. Prevent window closing on error/completion so user can inspect
    cmd+="echo '==========================================='; "
    cmd+="echo 'Process finished. Press Enter to exit.'; "
    cmd+="read"

    # Launch detached screen
    # -d -m: Start detached
    # -S: Session name
    screen -dmS "${SESSION_NAME}" bash -c "${cmd}"
    
    echo "Started session: ${SESSION_NAME}"
done

echo "=================================================================="
echo "All sessions launched."
echo "View running sessions with: screen -ls"
echo "Attach to a session with:   screen -r ${SESSION_PREFIX}_00"
echo "=================================================================="
