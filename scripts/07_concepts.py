# clusters tile features into tissue patterns
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from owl.config import case_files, features_dir, load_config, load_paths, run_setup
from owl.data.wsi import WSI
from owl.explain.concepts import (assign, cohort_stats, default_names, fit_centroids,
                                  slide_breakdown)
from owl.features.extract import load_h5

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--encoder", default=None, help="default: the run's (setup.json)")
p.add_argument("--method", default=None, help="attribution method; default from explain.yaml")
p.add_argument("--n-clusters", type=int, default=32)
p.add_argument("--n-examples", type=int, default=16)
args = p.parse_args()

paths = load_paths()
method = args.method or load_config("explain")["method"]
run_dir = paths["work_dir"] / "runs" / args.run
feat_dir = features_dir(paths, *run_setup(run_dir, args.encoder))
score_dir = run_dir / "explain" / method
out = run_dir / "concepts"
(out / "grids").mkdir(parents=True, exist_ok=True)

oof = pd.concat(pd.read_csv(f, dtype={"case_id": str}) for f in run_dir.glob("fold*_oof.csv"))
oof = oof.set_index("case_id")
case_ids = [c for c in oof.index if (score_dir / f"{c}_scores.npy").exists()]
print(f"{len(case_ids)} slides with OOF attributions")

centroids = fit_centroids((load_h5(feat_dir / f"{c}.h5")["features"] for c in case_ids),
                          n_clusters=args.n_clusters, per_slide=1000)
np.save(out / "centroids.npy", centroids)

K = args.n_clusters
shares, contribs, n_tiles, examples = [], [], [], {k: [] for k in range(K)}
for cid in case_ids:
    h5 = load_h5(feat_dir / f"{cid}.h5")
    scores = np.load(score_dir / f"{cid}_scores.npy")
    k_ids, dist = assign(h5["features"], centroids)
    s, c = slide_breakdown(k_ids, scores, K)
    shares.append(s), contribs.append(c), n_tiles.append(len(k_ids))
    for k in np.unique(k_ids):
        idx = np.where(k_ids == k)[0]
        for i in idx[np.argsort(dist[idx])[:2]]:
            examples[k].append((float(dist[i]), cid, h5["coords"][i].tolist(), dict(h5["attrs"])))
        examples[k] = sorted(examples[k], key=lambda e: e[0])[: 4 * args.n_examples]

shares, contribs, n_tiles = np.array(shares), np.array(contribs), np.array(n_tiles)
cols = [f"c{k}" for k in range(K)]
pd.DataFrame(shares, index=case_ids, columns=cols).assign(n_tiles=n_tiles) \
    .rename_axis("case_id").to_csv(out / "slide_shares.csv")
pd.DataFrame(contribs, index=case_ids, columns=cols).rename_axis("case_id").to_csv(out / "slide_contribs.csv")

rank = pd.concat(pd.read_csv(f, dtype={"case_id": str}).set_index("case_id")["risk"].rank(pct=True)
                 for f in run_dir.glob("fold*_oof.csv"))
high = rank.loc[case_ids].values > 0.5
stats = cohort_stats(shares, contribs, n_tiles, high)
with open(out / "stats.json", "w") as f:
    json.dump(stats, f, indent=2)
if not (out / "names.json").exists():
    with open(out / "names.json", "w") as f:
        json.dump(default_names(K), f, indent=2)

for k in range(K):
    ex = examples[k][: args.n_examples]
    fig, axes = plt.subplots(4, 4, figsize=(8, 8))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (_, cid, xy, attrs) in zip(axes.ravel(), ex):
        ax.imshow(WSI(case_files(paths, cid)[0]).read_tile(tuple(xy), attrs["target_mpp"], attrs["tile_size"]))
        ax.set_title(cid, fontsize=6)
    st = stats[k]
    fig.suptitle(f"C{k}: {st['n_tiles']} tiles, contribution/tile {st['mean_contribution_per_tile']:+.4f}, "
                 f"share high/low risk {st['mean_share_high_risk']:.3f}/{st['mean_share_low_risk']:.3f}", fontsize=8)
    fig.savefig(out / "grids" / f"cluster_{k}.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 5))
x = [s["mean_share_high_risk"] - s["mean_share_low_risk"] for s in stats]
y = [s["mean_contribution_per_tile"] for s in stats]
ax.scatter(x, y)
for k, (xi, yi) in enumerate(zip(x, y)):
    ax.annotate(f"C{k}", (xi, yi), fontsize=7)
ax.axhline(0, color="gray", lw=0.5), ax.axvline(0, color="gray", lw=0.5)
ax.set(xlabel="share in high-risk minus low-risk patients", ylabel="mean risk contribution per tile")
fig.savefig(out / "overview.png", dpi=150, bbox_inches="tight")
print(f"wrote {out}; edit names.json after reviewing grids/")
