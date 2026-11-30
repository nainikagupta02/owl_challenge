# OWL: interpretable time-to-BCR prediction

Code for the [OWL challenge](https://owl.grand-challenge.org/) (team CaHoots). From one prostatectomy H&E
whole-slide image, the algorithm predicts time to biochemical recurrence and explains each prediction with
an attribution heatmap and a 5-page report.

## Method in brief

- Tiles of 224 px at 1.0 um/px from the supplied tissue mask, encoded with frozen Virchow2
- Additive multiple-instance model with a Cox loss: each tile's contribution to the risk is exact
  Contributions are centred on a typical training patient, so red raises and blue lowers the risk
- Trained on the OWL cohort plus TCGA-PRAD (stratified Cox), 5 folds x 3 seeds, all 15 networks at test time
- Outputs: restricted mean survival time (ranking score), risk class from its training tertiles,
  8-bit heatmap TIFF, PDF report
- Report explains predictions with tissue groups that passed stability rules fixed in advance
- Cross-validated C-index 0.702 (95% CI 0.637-0.766) on 508 OWL patients (artefact-filter cluster centres
  fitted on the same cohort without labels)

## Layout

```
configs/      paths, tiling, encoders, models, tissue groups
src/owl/      package used by training and the container (data, features, models, train, eval, explain)
scripts/      numbered pipeline steps and analyses
slurm/        SLURM job scripts (set your account and partitions; $OWL is the project folder)
submission/   Grand Challenge container
faithfulness/ adapter to run the organisers' faithfulness notebook
tests/        unit and interface tests
```

## Setup

```bash
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -e ".[dev,readers]"
uv pip install "torch==2.13.0" torchvision --index-url https://download.pytorch.org/whl/cu126
cp configs/paths.example.yaml configs/paths.yaml          # set data and output paths
huggingface-cli login                                     # Virchow2 is gated
python scripts/00_fetch_encoder.py --encoder virchow2
```

Data are not included. OWL data: from the challenge's data page.
TCGA-PRAD: `scripts/tcga_manifest.py`, `slurm/tcga_download.sbatch`, `scripts/tcga_labels.py`.
GrandQC masks (Zenodo 14041578, CC BY-NC-SA): `scripts/tcga_grandqc_masks.py`.

## Pipeline

| Step | Command |
|---|---|
| Tile | `sbatch slurm/01_tile.sbatch 1.0` |
| Features | `sbatch slurm/02_extract.sbatch virchow2 1.0` |
| Train (with TCGA-PRAD) | `bash slurm/submit_tcga_train.sh` |
| Evaluate | `python scripts/04_evaluate.py --runs v2_tcga_seeds3` |
| Contributions, faithfulness | `sbatch slurm/05_explain.sbatch v2_tcga_seeds3 virchow2 contribution_centred` |
| Clusters | `python scripts/07_concepts.py --run v2_tcga_seeds3` |
| Analyses | `scripts/12_artefact_check.py` to `scripts/18_families.py` |
| Cluster map (Figure 3) | `python scripts/19_cluster_map.py --run v2_tcga_seeds3` |
| Package model | `python scripts/06_package_model.py --run v2_tcga_seeds3 --out <dir> --names configs/concepts/names_v2_tcga_seeds3.json --families configs/concepts/units_v2_tcga_seeds3.json` |

## Container

```bash
./submission/do_test_run.sh    # build and run the sample case offline
./submission/do_save.sh        # image tarball; upload the model directory as a separate tarball
```

The container runs offline on a T4 (largest OWL slide: 34 min, limit 59 min). Model weights are not in this repository.

## Tests

```bash
pytest
```

## License

Apache-2.0 for the code in this repository. Virchow2, TCGA-PRAD, GrandQC masks and the OWL data have their
own terms and are not redistributed here.
