#!/bin/bash
# tiles and features for tcga-prad
set -euo pipefail
cd "$(dirname "$0")/.."
OWL="$(dirname "$PWD")"
export OWL_PATHS="$OWL/paths.tcga.yaml"
test -f "$OWL_PATHS" || { echo "missing $OWL_PATHS"; exit 1; }

rm -f "$OWL/outputs_tcga/tiles_1.0/"*.npz
tile=$(sbatch --parsable slurm/01_tile.sbatch 1.0)
extract=$(sbatch --parsable --dependency=afterok:$tile slurm/02_extract.sbatch virchow2 1.0)

echo "tile     $tile  (32 shards) -> slurm/logs/owl-tile_${tile}_*.out"
echo "extract  $extract  (16 shards, starts when every tiling shard succeeded)"
