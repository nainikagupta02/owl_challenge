#!/bin/bash
# trains the submitted model (owl + tcga-prad, 5 folds x 3 seeds)
set -euo pipefail
cd "$(dirname "$0")/.."
OWL="$(dirname "$PWD")"
PY="$OWL/.venv/bin/python"
test -f "$OWL/paths.tcga.yaml" || { echo "missing $OWL/paths.tcga.yaml"; exit 1; }

train=$(sbatch --parsable --mem=120G --time=10:00:00 --job-name=owl-v2_tcga \
  slurm/03_train.sbatch v2_tcga_seeds3 virchow2 additive_cox 1.0 --in-memory --set n_seeds=3 \
  --extra "$OWL/paths.tcga.yaml")
compare=$(sbatch --parsable --dependency=afterok:$train -p cpu -A your_account \
  --output=slurm/logs/%x_%j.out --cpus-per-task=4 --mem=16G --time=1:00:00 --job-name=owl-eval-tcga \
  --wrap="source slurm/env.sh && $PY scripts/04_evaluate.py --runs v2_seeds3 v2_tcga_seeds3")

echo "train v2_tcga_seeds3   $train  -> slurm/logs/owl-v2_tcga_${train}_*.out (fold logs in runs/v2_tcga_seeds3/)"
echo "CV comparison          $compare  -> slurm/logs/owl-eval-tcga_$compare.out"
