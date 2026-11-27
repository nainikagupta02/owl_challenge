#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=gpu
#SBATCH --job-name=owl-extract
#SBATCH --array=0-15
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=slurm/logs/%x_%A_%a.out
# feature extraction job (array over slides)
source slurm/env.sh
python scripts/02_extract_features.py --encoder "${1:-virchow2}" \
  --shard "$SLURM_ARRAY_TASK_ID" --n-shards 16 --num-workers 10 ${2:+--tiling "$2"}
