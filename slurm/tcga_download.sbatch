#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=cpu
#SBATCH --job-name=owl-tcga-dl
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=2-00:00:00
#SBATCH --output=slurm/logs/%x_%j.out
# downloads tcga-prad diagnostic slides from the gdc
source slurm/env.sh
DEST="${DEST:-$OWL/data/tcga_prad}"
PARALLEL="${PARALLEL:-4}"
mkdir -p "$DEST/images"
[ -f "$DEST/manifest.tsv" ] || python scripts/tcga_manifest.py --out "$DEST/manifest.tsv"

fetch() {
  local id=$1 name=$2 md5=$3 out="$DEST/images/$2"
  if [ -f "$out" ] && [ "$(md5sum "$out" | cut -d' ' -f1)" = "$md5" ]; then return 0; fi
  for attempt in 1 2 3 4 5; do
    curl -sS -L --fail -C - --retry 5 --retry-delay 20 -o "$out" "https://api.gdc.cancer.gov/data/$id" \
      && [ "$(md5sum "$out" | cut -d' ' -f1)" = "$md5" ] && { echo "ok $name"; return 0; }
    echo "retry $attempt $name"; sleep 30
    [ "$attempt" -ge 3 ] && rm -f "$out"
  done
  echo "$name" >> "$DEST/failed.txt"; echo "FAILED $name"
}
export -f fetch; export DEST
rm -f "$DEST/failed.txt"
tail -n +2 "$DEST/manifest.tsv" | cut -f1-3 | xargs -P "$PARALLEL" -n 3 bash -c 'fetch "$0" "$1" "$2"'

n=$(ls "$DEST/images" | wc -l); want=$(($(wc -l < "$DEST/manifest.tsv") - 1))
echo "done: $n of $want slides in $DEST/images ($(du -sh "$DEST/images" | cut -f1))"
[ -f "$DEST/failed.txt" ] && { echo "failed: $(wc -l < "$DEST/failed.txt") (rerun the job to retry)"; exit 1; }
exit 0
