#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=gpu
#SBATCH --job-name=owl-gc-check
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=slurm/logs/%x_%j.out
# runs the container's inference code on real slides
source slurm/env.sh
OWL="$(dirname "$OWL_ROOT")"
MODEL="${MODEL:-$OWL/outputs/gc_model_v2}"
CASES="${CASES:-case_radboud_0466 case_radboud_0651}"
python scripts/run_inference_local.py --model-dir "$MODEL" --cases $CASES
