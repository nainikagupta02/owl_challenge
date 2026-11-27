# rumc-only model on tcga-prad and map agreement between fold models
import argparse
import itertools

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from owl.config import features_dir, load_paths, run_setup
from owl.data.labels import load_extra_cohort
from owl.eval.calibration import load_calibration
from owl.eval.stats import bootstrap_cindex
from owl.explain.attribution import attribute
from owl.features.extract import load_h5
from owl.models.mil import build_model

p = argparse.ArgumentParser()
p.add_argument("--run", required=True, help="a run trained without TCGA-PRAD, e.g. v2_seeds3")
p.add_argument("--extra", required=True, help="paths file of TCGA-PRAD, e.g. $OWL/paths.tcga.yaml")
p.add_argument("--n-map-slides", type=int, default=100)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

paths = load_paths()
run_dir = paths["work_dir"] / "runs" / args.run
encoder, tiling = run_setup(run_dir, None)
if (run_dir / "extra_train.json").exists():
    raise SystemExit(f"{args.run} was trained with an extra cohort; use a run trained on RUMC only")
tcga_paths = load_paths(args.extra)
extra = load_extra_cohort(tcga_paths, features_dir(tcga_paths, encoder, tiling))
lab = extra["labels"]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

models, centres = [], []
for k in sorted(int(f.stem[4:]) for f in run_dir.glob("fold?.pt")):
    ckpt = torch.load(run_dir / f"fold{k}.pt", map_location="cpu", weights_only=False)
    m = build_model(ckpt["cfg"], ckpt["in_dim"])
    m.load_state_dict(ckpt["state_dict"])
    models.append(m.eval().to(device))
    centres.append(float(np.median(load_calibration(run_dir / f"fold{k}_calibration.json")["train_risks"])))
print(f"{len(models)} fold models; {len(lab)} TCGA-PRAD patients ({int(lab.event.sum())} events)", flush=True)


def bag(pid):
    return torch.cat([torch.from_numpy(load_h5(f)["features"]) for f in extra["sources"][pid]]).float().to(device)


risks = np.zeros((len(lab), len(models)))
with torch.no_grad():
    for i, pid in enumerate(lab.index):
        x = bag(pid)
        risks[i] = [m(x)[0].item() for m in models]
out = lab.assign(risk_mean=risks.mean(1),
                 risk_rank=pd.DataFrame(risks).rank(pct=True).mean(1).to_numpy())
out.to_csv(run_dir / "external_tcga.csv")
for col in ("risk_mean", "risk_rank"):
    b = bootstrap_cindex(out.follow_up_years, out.event, out[col])
    print(f"TCGA-PRAD C-index ({col}): {b['c_index']:.3f} [{b['ci_low']:.3f}, {b['ci_high']:.3f}], "
          f"n = {b['n']}, events = {b['n_events']}", flush=True)

rng = np.random.default_rng(args.seed)
slides = [f for pid in lab.index for f in extra["sources"][pid]]
rows = []
for f in rng.choice(slides, min(args.n_map_slides, len(slides)), replace=False):
    x = torch.from_numpy(load_h5(f)["features"]).float().to(device)
    if len(x) < 50:
        continue
    maps = [attribute(m, x, "contribution_centred", centre=c) for m, c in zip(models, centres)]
    n_top = max(1, int(0.05 * len(x)))
    tops = [set(np.argsort(-mp)[:n_top]) for mp in maps]
    rho = [spearmanr(maps[a], maps[b]).correlation for a, b in itertools.combinations(range(len(maps)), 2)]
    jac = [len(tops[a] & tops[b]) / len(tops[a] | tops[b]) for a, b in itertools.combinations(range(len(maps)), 2)]
    rows.append({"slide": f.stem, "n_tiles": len(x), "median_spearman": float(np.median(rho)),
                 "median_top5_jaccard": float(np.median(jac))})
agr = pd.DataFrame(rows)
agr.to_csv(run_dir / "map_agreement.csv", index=False)
print(f"\nmap agreement between fold models, {len(agr)} unseen TCGA slides (median over slides):")
print(f"  Spearman correlation of tile contributions: {agr.median_spearman.median():.2f} "
      f"(IQR {agr.median_spearman.quantile(0.25):.2f}-{agr.median_spearman.quantile(0.75):.2f})")
print(f"  overlap of the top 5% tiles (Jaccard): {agr.median_top5_jaccard.median():.2f} "
      f"(random would be about {0.05 / (2 - 0.05):.2f})")
print(f"wrote {run_dir / 'external_tcga.csv'} and map_agreement.csv")
