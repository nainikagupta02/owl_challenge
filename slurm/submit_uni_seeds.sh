#!/bin/bash
# uni with 3 seeds and its comparison with virchow2 (table 1)
set -euo pipefail
cd "$(dirname "$0")/.."
OWL="$(dirname "$PWD")"
PY="$OWL/.venv/bin/python"
MODEL="$OWL/outputs/gc_model_uni_seeds3"

train=$(sbatch --parsable --mem=160G --job-name=owl-uni_seeds3 \
  slurm/03_train.sbatch uni_seeds3 uni additive_cox "" --in-memory --set n_seeds=3)
cpu=(-p cpu -A your_account --output=slurm/logs/%x_%j.out)
compare=$(sbatch --parsable --dependency=afterok:$train "${cpu[@]}" --cpus-per-task=4 --mem=16G --time=2:00:00 \
  --job-name=owl-eval-uni-v2 \
  --wrap="source slurm/env.sh && $PY scripts/04_evaluate.py --runs v2_seeds3 uni_seeds3 --cap uni_seeds3=297000")
package=$(sbatch --parsable --dependency=afterok:$train "${cpu[@]}" --cpus-per-task=2 --mem=8G --time=1:00:00 \
  --job-name=owl-package-uni \
  --wrap="source slurm/env.sh && $PY scripts/06_package_model.py --run uni_seeds3 --out $MODEL")
faith=$(sbatch --parsable --dependency=afterok:$package --export=ALL,MODEL=$MODEL slurm/faithfulness.sbatch)

echo "train uni_seeds3        $train"
echo "CV comparison           $compare  -> slurm/logs/owl-eval-uni-v2_$compare.out"
echo "package model           $package"
echo "faithfulness notebook   $faith  -> $OWL/outputs/faithfulness_gc_model_uni_seeds3/results_tiff/"
