# how consistently each cluster raises or lowers the risk
import argparse
import json

import numpy as np
import pandas as pd

from owl.config import features_dir, load_paths, run_setup
from owl.data.labels import load_labels
from owl.eval.stats import bootstrap_cindex, pooled_oof
from owl.explain.concepts import assign
from owl.features.extract import load_h5

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--method", default="contribution_centred")
p.add_argument("--min-tiles", type=int, default=20, help="tiles of a pattern needed to count a slide")
p.add_argument("--cv-suffix", default="", help="out-of-fold predictions for the C-index, e.g. _noart (artefact "
               "tiles left out, as the container does; written by 12_artefact_check.py)")
args = p.parse_args()

paths = load_paths()
run_dir = paths["work_dir"] / "runs" / args.run
feat_dir = features_dir(paths, *run_setup(run_dir, None))
score_dir = run_dir / "explain" / args.method
cdir = run_dir / "concepts"
centroids = np.load(cdir / "centroids.npy")
K = len(centroids)

oof = pd.concat(pd.read_csv(f, dtype={"case_id": str}) for f in run_dir.glob("fold?_oof.csv"))
case_ids = [c for c in oof["case_id"] if (score_dir / f"{c}_scores.npy").exists()]
if not case_ids:
    raise SystemExit(f"no per-tile scores in {score_dir}; run 05_explain.py --method {args.method} first")
print(f"{len(case_ids)} slides with out-of-fold {args.method} scores", flush=True)

sums, counts = np.zeros((len(case_ids), K)), np.zeros((len(case_ids), K), dtype=int)
for j, cid in enumerate(case_ids):
    k_ids, _ = assign(load_h5(feat_dir / f"{cid}.h5")["features"], centroids)
    phi = np.load(score_dir / f"{cid}_scores.npy")
    sums[j] = np.bincount(k_ids, phi, K)
    counts[j] = np.bincount(k_ids, minlength=K)

rows = []
for k in range(K):
    present = counts[:, k] >= args.min_tiles
    s = sums[present, k]
    rows.append({"cluster": k, "n_slides": int(present.sum()),
                 "share_raises": float((s > 0).mean()) if len(s) else float("nan"),
                 "median_contribution": float(np.median(s)) if len(s) else float("nan")})
df = pd.DataFrame(rows)
df.to_csv(cdir / "pattern_consistency.csv", index=False)

labels = load_labels(paths["labels_csv"])
o = pooled_oof(run_dir, labels, suffix=args.cv_suffix)
cv = bootstrap_cindex(o["follow_up_years"], o["event"], o["score"])
out = {"method": args.method, "min_tiles": args.min_tiles,
       "clusters": {str(r.cluster): {"n_slides": int(r.n_slides), "share_raises": r.share_raises,
                                     "median_contribution": r.median_contribution} for r in df.itertuples()},
       "cv": {"oof": f"fold*_oof{args.cv_suffix}.csv", "c_index": float(cv["c_index"]), "ci_low": float(cv["ci_low"]), "ci_high": float(cv["ci_high"]),
              "n": int(cv["n"]), "n_events": int(cv["n_events"])}}
(cdir / "pattern_consistency.json").write_text(json.dumps(out, indent=2))

show = df.assign(direction=np.where(df.share_raises >= 0.5, "raises", "lowers"),
                 consistency=lambda d: np.maximum(d.share_raises, 1 - d.share_raises))
print(show.sort_values("share_raises", ascending=False).to_string(
    index=False, formatters={"share_raises": "{:.0%}".format, "consistency": "{:.0%}".format,
                             "median_contribution": "{:+.4f}".format}))
print(f"\ncross-validated C-index {cv['c_index']:.3f} [{cv['ci_low']:.3f}, {cv['ci_high']:.3f}], "
      f"{cv['n']} patients, {cv['n_events']} events")
print(f"wrote {cdir / 'pattern_consistency.json'}")
