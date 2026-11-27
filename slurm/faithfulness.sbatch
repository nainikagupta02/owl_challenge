#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=gpu
#SBATCH --job-name=owl-faith
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=slurm/logs/%x_%j.out
# runs the organisers' faithfulness notebook on our algorithm
source slurm/env.sh
OWL="$(dirname "$OWL_ROOT")"
MODEL="${MODEL:-$OWL/outputs/gc_model_v2}"
OUT="${OUT:-$OWL/outputs/faithfulness_$(basename "$MODEL")}"
SEEDS="${SEEDS:-1}"
CASES="${CASES:-case_radboud_0466 case_radboud_0068 case_radboud_0524 case_radboud_0657}"
python -c "import cv2" 2>/dev/null || python -m pip install --quiet opencv-python-headless \
  || uv pip install --python "$(command -v python)" opencv-python-headless
python faithfulness/prepare.py --notebook faithfulness/faithfulness_blackbox.ipynb --model-dir "$MODEL" \
  --out "$OUT" --cases $CASES --n-seeds "$SEEDS"
python "$OUT/run_faithfulness.py"
