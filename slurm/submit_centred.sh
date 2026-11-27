#!/bin/bash
# centred vs raw contributions (table 2)
set -euo pipefail
cd "$(dirname "$0")/.."
OWL="$(dirname "$PWD")"
PY="$OWL/.venv/bin/python"
SRC="$OWL/outputs/gc_model_v3"
MODEL="$OWL/outputs/gc_model_v3c"

mkdir -p "$MODEL"
for f in "$SRC"/*; do [ "$(basename "$f")" = bundle.json ] || ln -sf "$f" "$MODEL/"; done
$PY - "$SRC/bundle.json" "$MODEL/bundle.json" <<'EOF'
import json, sys
b = json.load(open(sys.argv[1]))
b["explain"]["method"] = "contribution_centred"
json.dump(b, open(sys.argv[2], "w"), indent=2)
EOF

explain=$(sbatch --parsable --job-name=owl-explain-centred slurm/05_explain.sbatch v2_tcga_seeds3 virchow2 contribution_centred)
faith=$(sbatch --parsable --export=ALL,MODEL=$MODEL slurm/faithfulness.sbatch)
check=$(sbatch --parsable --export=ALL,MODEL=$MODEL slurm/gc_check.sbatch)

echo "05 explain (all slides)   $explain  -> tail -n 3 slurm/logs/owl-explain-centred_$explain.out"
echo "organisers' notebook      $faith  -> $OWL/outputs/faithfulness_gc_model_v3c/results_tiff/results/gc_model_v3c_patch/slide_gaps.csv"
echo "check 0466 + 0651         $check  -> reports in outputs/inference_local/<case>/pathology-report.pdf"
