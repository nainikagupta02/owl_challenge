# 2d map of the cluster centres (metric mds), coloured by report group
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.spatial.distance import pdist, squareform
from sklearn.manifold import MDS

from owl.config import features_dir, load_paths, run_setup
from owl.features.extract import load_h5

p = argparse.ArgumentParser()
p.add_argument("--run", help="cv run; reads <work_dir>/runs/<run>/concepts")
p.add_argument("--concepts-dir", type=Path, help="folder with centroids.npy and stats.json (instead of --run)")
p.add_argument("--units", type=Path, default=Path("configs/concepts/units_v2_tcga_seeds3.json"))
p.add_argument("--out", type=Path, default=Path("cluster_map.pdf"))
p.add_argument("--size", choices=["column", "slide"], default="column")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--tiles", type=int, default=0, help="random tiles per cluster to show as a cloud (needs --run)")
p.add_argument("--n-slides", type=int, default=100, help="slides to sample the tiles from")
args = p.parse_args()

cdir = args.concepts_dir or load_paths()["work_dir"] / "runs" / args.run / "concepts"
centroids = np.load(cdir / "centroids.npy").astype(np.float64)
n_tiles = {r["cluster"]: r["n_tiles"] for r in json.loads((cdir / "stats.json").read_text())}
units = json.loads(args.units.read_text())["families"]
share = {k: n / sum(n_tiles.values()) for k, n in n_tiles.items()}

K = len(centroids)
tile_f, tile_k = np.zeros((0, centroids.shape[1])), np.zeros(0, int)
if args.tiles:
    run_dir = load_paths()["work_dir"] / "runs" / args.run
    feat_dir = features_dir(load_paths(), *run_setup(run_dir, None))
    rng = np.random.default_rng(args.seed)
    cases = sorted({c for f in run_dir.glob("fold*_oof.csv") for c in pd.read_csv(f, dtype={"case_id": str}).case_id})
    cases = rng.choice(cases, min(args.n_slides, len(cases)), replace=False)
    keep = {k: [] for k in range(K)}
    c32 = centroids.astype(np.float32)
    c2 = (c32 ** 2).sum(1)
    for cid in cases:
        f = np.asarray(load_h5(feat_dir / f"{cid}.h5")["features"], dtype=np.float32)
        k1 = np.argmin(-2 * f @ c32.T + c2, axis=1)
        keys = rng.random(len(f))
        for k in np.unique(k1):
            idx = np.where(k1 == k)[0]
            keep[k] = sorted(keep[k] + [(keys[i], f[i].astype(np.float64)) for i in idx[np.argsort(keys[idx])[: args.tiles]]],
                             key=lambda e: e[0])[: args.tiles]
        del f
    tile_f = np.array([v for k in range(K) for _, v in keep[k]])
    tile_k = np.array([k for k in range(K) for _ in keep[k]])
    print(f"{len(tile_k)} tiles from {len(cases)} slides", flush=True)

allf = np.vstack([centroids, tile_f])
dist = squareform(pdist(allf))
pos = MDS(n_components=2, dissimilarity="precomputed", random_state=args.seed, n_init=4 if args.tiles else 8,
          normalized_stress="auto").fit_transform(dist)
xy, txy = pos[:K], pos[K:]
dc = dist[:K, :K]
iu = np.triu_indices(K, 1)
r = np.corrcoef(dc[iu], squareform(pdist(xy))[iu])[0, 1]

column = args.size == "column"
plt.rcParams.update({"font.family": "Arial", "font.size": 6.5 if column else 11})
fig, ax = plt.subplots(figsize=(3.3, 3.1) if column else (11, 7.2))
base, scale = (14, 260) if column else (180, 2500)
label_fs, dx, dy = (5.5, 3.5, 2.5) if column else (10, 9, 7)
left = {30, 31}
markers = ["o", "s", "^", "D", "v", "P", "X"]
handles = []
group_colour = {k: ("#9e9e9e" if v.get("kind") == "artefact" else v["colour"]) for v in units.values() for k in v["clusters"]}
if len(tile_k):
    ax.scatter(txy[:, 0], txy[:, 1], s=2 if column else 10, c=[group_colour[k] for k in tile_k], alpha=0.35,
               linewidths=0, zorder=1)
for (name, v), m in zip(units.items(), markers):
    ks = v["clusters"]
    colour = "#9e9e9e" if v.get("kind") == "artefact" else v["colour"]
    ax.scatter(xy[ks, 0], xy[ks, 1], s=[base + scale * share[k] for k in ks], c=colour, marker=m,
               edgecolors="#333333", linewidths=0.4 if column else 0.8, zorder=3)
    for k in ks:
        ax.annotate(f"C{k}", xy[k], xytext=(-dx if k in left else dx, dy), textcoords="offset points",
                    fontsize=label_fs, ha="right" if k in left else "left", zorder=4)
    handles.append(Line2D([], [], marker=m, ls="", markersize=5 if column else 11, markerfacecolor=colour,
                          markeredgecolor="#333333", markeredgewidth=0.4, label=name))
ax.set_xticks([])
ax.set_yticks([])
for sp in ax.spines.values():
    sp.set_visible(False)
ax.margins(0.06)
if column:
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, frameon=False,
              fontsize=5.4, handletextpad=0.3, columnspacing=0.8, labelspacing=0.5)
else:
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=11,
              labelspacing=1.2)
fig.tight_layout(pad=0.1)
fig.savefig(args.out, bbox_inches="tight", pad_inches=0.01, dpi=250)
print(f"wrote {args.out} (map distances vs original: r = {r:.2f})")
