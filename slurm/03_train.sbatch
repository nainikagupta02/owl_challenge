#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=gpu
#SBATCH --job-name=owl-train
#SBATCH --array=0-4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=slurm/logs/%x_%A_%a.out
# cross-validation training job
source slurm/env.sh
python scripts/03_train_cv.py --run "$1" --encoder "${2:-virchow2}" \
  --model "${3:-additive_cox}" --fold "$SLURM_ARRAY_TASK_ID" ${4:+--tiling "$4"} "${@:5}"
