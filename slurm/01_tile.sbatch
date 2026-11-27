#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=cpu
#SBATCH --job-name=owl-tile
#SBATCH --array=0-31
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm/logs/%x_%A_%a.out
# tiling job (array over slides)
source slurm/env.sh
python scripts/01_tile.py --shard "$SLURM_ARRAY_TASK_ID" --n-shards 32 ${1:+--tiling "$1"}
