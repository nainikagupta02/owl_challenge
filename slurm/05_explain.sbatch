#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=gpu
#SBATCH --job-name=owl-explain
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=slurm/logs/%x_%j.out
# attribution and faithfulness job
source slurm/env.sh
python scripts/05_explain.py --run "$1" --encoder "${2:-virchow2}" ${3:+--method "$3"}
