#!/bin/bash
# virchow2 vs uni comparison (table 1)
set -euo pipefail
cd "$(dirname "$0")/.."
OWL="$(dirname "$PWD")"
PY="$OWL/.venv/bin/python"

fetch=$(sbatch --parsable -p cpu -A your_account --cpus-per-task=4 --mem=32G \
  --time=1:00:00 --job-name=owl-fetch-uni --output=slurm/logs/%x_%j.out \
  --wrap="source slurm/env.sh && $PY scripts/00_fetch_encoder.py --encoder uni")
tile=$(sbatch --parsable -p cpu slurm/01_tile.sbatch 1.0)
ext_uni=$(sbatch --parsable --dependency=afterok:$fetch slurm/02_extract.sbatch uni)
ext_v2=$(sbatch --parsable --dependency=afterok:$tile slurm/02_extract.sbatch virchow2 1.0)
echo "fetch UNI        $fetch"
echo "tile 1.0         $tile"
echo "extract UNI 0.5  $ext_uni   (after $fetch)"
echo "extract V2 1.0   $ext_v2   (after $tile)"

if [[ "${1:-}" == "--train" ]]; then
  tr_uni=$(sbatch --parsable --dependency=afterok:$ext_uni slurm/03_train.sbatch uni_0.5 uni additive_cox)
  tr_v2=$(sbatch --parsable --dependency=afterok:$ext_v2 slurm/03_train.sbatch virchow2_1.0 virchow2 additive_cox 1.0)
  ev=$(sbatch --parsable --dependency=afterok:$tr_uni:$tr_v2 -p cpu -A your_account --cpus-per-task=4 \
    --mem=16G --time=2:00:00 --job-name=owl-eval --output=slurm/logs/%x_%j.out \
    --wrap="source slurm/env.sh && $PY scripts/04_evaluate.py --runs virchow2_1.0 uni_0.5")
  echo "train uni_0.5    $tr_uni   (after $ext_uni)"
  echo "train v2_1.0     $tr_v2   (after $ext_v2)"
  echo "evaluate         $ev   (after both trainings)"
fi
echo "watch: squeue -u \$USER"
