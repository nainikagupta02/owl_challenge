# trains k-fold mil models on cached features
import argparse

import torch
import yaml

from owl.config import features_dir, load_config, load_paths, save_run_setup
from owl.data.labels import load_extra_cohort, load_labels
from owl.data.splits import load_folds, make_folds, save_folds
from owl.train.cv import run_cv

p = argparse.ArgumentParser()
p.add_argument("--encoder", default="virchow2")
p.add_argument("--model", default="abmil_cox")
p.add_argument("--run", required=True)
p.add_argument("--fold", type=int, default=None)
p.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE",
               help="override model-config values, nested keys with dots, e.g. optimizer.weight_decay=1e-2 "
                    "early_stopping.metric=c_index dropout=0.5 (saved with each fold's checkpoint)")
p.add_argument("--in-memory", action="store_true",
               help="load all slides' features into RAM once instead of re-reading every file each epoch "
                    "(same results, much faster; needs about tiles x dim x 2 bytes: ~82 GB for UNI at 0.5, "
                    "~51 GB for Virchow2 at 1.0)")
p.add_argument("--extra", default=None, metavar="PATHS_YAML",
               help="paths file of another cohort (e.g. $OWL/paths.tcga.yaml) whose patients join every fold's "
                    "training set; tune, val and calibration stay on this cohort. Same encoder and tiling.")
p.add_argument("--tiling", default=None, help="tiling variant, e.g. 1.0 for configs/tiling_1.0.yaml (default: tiling.yaml, 0.5 um/px)")
args = p.parse_args()

paths, cfg = load_paths(), load_config(f"model/{args.model}")
if args.in_memory:
    cfg["features_in_memory"] = True
for kv in args.set:
    key, value = kv.split("=", 1)
    *parents, leaf = key.split(".")
    node = cfg
    for k in parents:
        node = node[k]
    if leaf not in node:
        raise SystemExit(f"--set: unknown setting {key!r}")
    node[leaf] = yaml.safe_load(value)
    print(f"override {key} = {node[leaf]!r}")
labels = load_labels(paths["labels_csv"])

folds_path = paths["work_dir"] / f"folds_{cfg['n_folds']}_tune{cfg['tune_frac']}_seed{cfg['seed']}.json"
if not folds_path.exists():
    save_folds(make_folds(labels, cfg["n_folds"], cfg["tune_frac"], cfg["seed"]), folds_path)
folds = load_folds(folds_path)

extra = None
if args.extra:
    extra_paths = load_paths(args.extra)
    extra = load_extra_cohort(extra_paths, features_dir(extra_paths, args.encoder, args.tiling))
    cfg["extra_cohort"] = str(args.extra)
    print(f"extra cohort {args.extra}: {len(extra['labels'])} patients "
          f"({int(extra['labels']['event'].sum())} events, "
          f"{sum(len(v) for v in extra['sources'].values())} slides); "
          f"{len(extra['missing'])} labelled patients without features left out")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
run_dir = paths["work_dir"] / "runs" / args.run
save_run_setup(run_dir, args.encoder, args.tiling)
run_cv(cfg, labels, folds,
       feature_dir=features_dir(paths, args.encoder, args.tiling),
       out_dir=run_dir,
       device=device,
       folds_to_run=None if args.fold is None else [args.fold],
       extra=extra)
