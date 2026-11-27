#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=cpu
#SBATCH --job-name=owl-random-tiles
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm/logs/%x_%j.out
# saves random tiles per cluster
source slurm/env.sh
python scripts/11_concept_random.py --run "${RUN:-v2_tcga_seeds3}" --tiles-only
