# environment for every job
export OWL_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
VENV_PATH="${VENV_PATH:-$(dirname "$OWL_ROOT")/.venv}"
cd "$OWL_ROOT"
source "$VENV_PATH/bin/activate"

if [[ "$(command -v python)" != "$VENV_PATH"/bin/* ]]; then
  echo "venv not active on $(hostname): python is $(command -v python), expected $VENV_PATH/bin/python" >&2
  exit 1
fi
echo "host $(hostname)  python $(command -v python)  job ${SLURM_JOB_ID:-none}"
export HF_HOME="${HF_HOME:-$(dirname "$OWL_ROOT")/.hf_cache}"
