# per-tile attributions and deletion faithfulness for every out-of-fold slide
import argparse
import json

import numpy as np
import torch

from owl.config import features_dir, load_config, load_paths, run_setup
from owl.data.splits import load_folds
from owl.eval.calibration import load_calibration, predict_years
from owl.explain.attribution import attribute
from owl.explain.faithfulness import STEPS, gaps, ranking, removal_curves
from owl.features.extract import load_h5
from owl.models.mil import build_model

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--encoder", default=None, help="default: the run's (setup.json)")
p.add_argument("--method", default=None, help="overrides configs/explain.yaml")
p.add_argument("--n-boot", type=int, default=2000)
args = p.parse_args()

paths, ecfg = load_paths(), load_config("explain")
method = args.method or ecfg["method"]
run_dir = paths["work_dir"] / "runs" / args.run
feat_dir = features_dir(paths, *run_setup(run_dir, args.encoder))
out_dir = run_dir / "explain" / method
out_dir.mkdir(parents=True, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

per_slide = {}
for k, fold in enumerate(load_folds(run_dir / "folds.json")):
    ckpt = torch.load(run_dir / f"fold{k}.pt", map_location="cpu", weights_only=False)
    model = build_model(ckpt["cfg"], ckpt["in_dim"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval().to(device)
    cal = load_calibration(run_dir / f"fold{k}_calibration.json")
    years = lambda risks: [float(predict_years(r, cal)) if np.isfinite(r) else float("nan") for r in risks]
    for cid in fold["val"]:
        x = torch.from_numpy(load_h5(feat_dir / f"{cid}.h5")["features"]).float().to(device)
        scores = attribute(model, x, method, centre=float(np.median(cal["train_risks"])))
        np.save(out_dir / f"{cid}_scores.npy", scores)
        c = removal_curves(model, x, {"signed": ranking(scores), "magnitude": ranking(np.abs(scores))})
        per_slide[cid] = {"fold": k, "n_tiles": len(x), "full": years([c["full"]])[0],
                          "ranked": {n: years(r) for n, r in c["ranked"].items()},
                          "random": [years(r) for r in c["random"]]}
    print(f"fold {k}: {len(fold['val'])} slides", flush=True)

z_sd = float(np.std([s["full"] for s in per_slide.values()], ddof=1))
for s in per_slide.values():
    s["gap"] = gaps(s, z_sd)

rng = np.random.default_rng(0)
summary = {"method": method, "steps": list(STEPS), "z_sd_years": z_sd, "n_slides": len(per_slide)}
for name in ("signed", "magnitude"):
    g = np.array([s["gap"][name] for s in per_slide.values()])
    boot = [g[rng.integers(0, len(g), len(g))].mean() for _ in range(args.n_boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    summary[name] = {"mean_gap": float(g.mean()), "ci_low": float(lo), "ci_high": float(hi),
                     "share_positive": float((g > 0).mean())}
    print(f"{method} ranked {name:9s}: mean gap {g.mean():+.4f} [{lo:+.4f}, {hi:+.4f}], "
          f"positive in {(g > 0).mean():.0%} of slides")

with open(out_dir / "faithfulness.json", "w") as f:
    json.dump({"summary": summary, "slides": per_slide}, f, indent=1)
print(f"wrote {out_dir / 'faithfulness.json'}")
