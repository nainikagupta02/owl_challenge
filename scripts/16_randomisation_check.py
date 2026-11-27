# model-randomisation check of the attribution maps
import argparse

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from owl.config import features_dir, load_paths, run_setup
from owl.data.splits import load_folds
from owl.eval.calibration import load_calibration
from owl.explain.attribution import attribute
from owl.features.extract import load_h5
from owl.models.mil import SeedEnsemble, build_model

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--n-slides", type=int, default=100)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

paths = load_paths()
run_dir = paths["work_dir"] / "runs" / args.run
feat_dir = features_dir(paths, *run_setup(run_dir, None))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
rng = np.random.default_rng(args.seed)
torch.manual_seed(args.seed)


def reinit(module):
    for layer in module.modules():
        if hasattr(layer, "reset_parameters"):
            layer.reset_parameters()


folds = load_folds(run_dir / "folds.json")
per_fold = max(1, args.n_slides // len(folds))
rows = []
for k, fold in enumerate(folds):
    ckpt = torch.load(run_dir / f"fold{k}.pt", map_location="cpu", weights_only=False)
    full = build_model(ckpt["cfg"], ckpt["in_dim"])
    full.load_state_dict(ckpt["state_dict"])
    member = full.members[0] if isinstance(full, SeedEnsemble) else full
    centre = float(np.median(load_calibration(run_dir / f"fold{k}_calibration.json")["train_risks"]))
    variants = {"trained": member}
    for name, parts in (("random_head", ("risk",)), ("random_head_attention", ("risk", "attention")),
                        ("random_all", ("risk", "attention", "embed"))):
        m = build_model(dict(ckpt["cfg"], n_seeds=1), ckpt["in_dim"])
        m.load_state_dict(member.state_dict())
        for part in parts:
            reinit(getattr(m, part))
        variants[name] = m
    for m in variants.values():
        m.eval().to(device)
    for cid in rng.choice(fold["val"], min(per_fold, len(fold["val"])), replace=False):
        x = torch.from_numpy(load_h5(feat_dir / f"{cid}.h5")["features"]).float().to(device)
        if len(x) < 50:
            continue
        maps = {n: attribute(m, x, "contribution_centred", centre=centre) for n, m in variants.items()}
        n_top = max(1, int(0.05 * len(x)))
        top_t = set(np.argsort(-maps["trained"])[:n_top])
        row = {"case_id": cid, "fold": k}
        for n in variants:
            if n == "trained":
                continue
            top = set(np.argsort(-maps[n])[:n_top])
            row[f"{n}_spearman"] = spearmanr(maps["trained"], maps[n]).correlation
            row[f"{n}_top5_jaccard"] = len(top_t & top) / len(top_t | top)
        rows.append(row)
    print(f"fold {k} done", flush=True)

df = pd.DataFrame(rows)
df.to_csv(run_dir / "randomisation_check.csv", index=False)
print(f"\nrandomisation check, {len(df)} out-of-fold slides (median over slides; trained vs randomised map):")
for n in ("random_head", "random_head_attention", "random_all"):
    print(f"  {n:22s} Spearman {df[f'{n}_spearman'].median():+.2f}   top-5% overlap {df[f'{n}_top5_jaccard'].median():.2f}")
print(f"  (random top-5% overlap would be about {0.05 / (2 - 0.05):.2f})")
print(f"wrote {run_dir / 'randomisation_check.csv'}")
