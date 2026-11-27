# random tiles per cluster, to check names beyond the typical tiles
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from PIL import Image

from owl.config import case_files, features_dir, load_paths, run_setup
from owl.data.wsi import WSI
from owl.features.extract import load_h5

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--method", default="contribution", help="attribution folder 07 used (its slide list is reused)")
p.add_argument("--n-random", type=int, default=32)
p.add_argument("--borderline", type=float, default=0.05)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--tiles-only", action="store_true",
               help="only save the random tiles one file each (cluster_<k>_random/randNN_<case>.jpg); no plots")
args = p.parse_args()

paths = load_paths()
run_dir = paths["work_dir"] / "runs" / args.run
feat_dir = features_dir(paths, *run_setup(run_dir, None))
score_dir = run_dir / "explain" / args.method
cdir = run_dir / "concepts"
out = cdir / "zoom"
out.mkdir(exist_ok=True)
centroids = np.load(cdir / "centroids.npy").astype(np.float32)
K = len(centroids)
c2 = (centroids ** 2).sum(1)
rng = np.random.default_rng(args.seed)

oof = pd.concat(pd.read_csv(f, dtype={"case_id": str}) for f in run_dir.glob("fold*_oof.csv")).set_index("case_id")
case_ids = [c for c in oof.index if (score_dir / f"{c}_scores.npy").exists()]
print(f"{len(case_ids)} slides", flush=True)

sample = {k: [] for k in range(K)}
n_tiles, n_border, purity_all, neighbour = np.zeros(K, int), np.zeros(K, int), {k: [] for k in range(K)}, np.zeros((K, K), int)
coords_by_slide, kid_by_slide, share, t0 = {}, {}, np.zeros((len(case_ids), K)), 924
for j, cid in enumerate(case_ids):
    h5 = load_h5(feat_dir / f"{cid}.h5")
    f = np.asarray(h5["features"], dtype=np.float32)
    t0 = int(h5["attrs"]["tile_size_level0"])
    d = np.maximum((f ** 2).sum(1, keepdims=True) - 2 * f @ centroids.T + c2, 0)
    order = np.argsort(d, axis=1)[:, :2]
    k1, k2 = order[:, 0], order[:, 1]
    d1, d2 = np.sqrt(d[np.arange(len(f)), k1]), np.sqrt(d[np.arange(len(f)), k2])
    pur = 1 - d1 / np.maximum(d2, 1e-9)
    coords_by_slide[cid], kid_by_slide[cid] = h5["coords"], k1
    share[j] = np.bincount(k1, minlength=K) / len(k1)
    keys = rng.random(len(f))
    for k in np.unique(k1):
        idx = np.where(k1 == k)[0]
        n_tiles[k] += len(idx)
        b = idx[pur[idx] < args.borderline]
        n_border[k] += len(b)
        np.add.at(neighbour[k], k2[b], 1)
        purity_all[k].append(pur[idx])
        best = idx[np.argsort(keys[idx])[: args.n_random]]
        sample[k] += [(keys[i], cid, h5["coords"][i].tolist(), float(pur[i])) for i in best]
        sample[k] = sorted(sample[k], key=lambda e: e[0])[: args.n_random]

rows = []
for k in range(K):
    pk = np.concatenate(purity_all[k]) if purity_all[k] else np.array([np.nan])
    rows.append({"cluster": k, "n_tiles": int(n_tiles[k]), "share_borderline": n_border[k] / max(n_tiles[k], 1),
                 "median_purity": float(np.median(pk)),
                 "borderline_mostly_towards": f"C{int(neighbour[k].argmax())}" if n_border[k] else ""})
pur_df = pd.DataFrame(rows)
pur_df.to_csv(out / "purity.csv", index=False)
print(pur_df.sort_values("share_borderline", ascending=False).to_string(index=False), flush=True)

slides = {}


def wsi(cid):
    if cid not in slides:
        slides[cid] = WSI(case_files(paths, cid)[0])
    return slides[cid]


for k in range(K):
    ex = sample[k]
    if args.tiles_only:
        d = out / f"cluster_{k}_random"
        d.mkdir(exist_ok=True)
        for r, (_, cid, xy, pu) in enumerate(ex):
            Image.fromarray(wsi(cid).read_tile(tuple(xy), 0.5, 448)).convert("RGB").save(
                d / f"rand{r:02d}_{cid}.jpg", quality=92)
        print(f"C{k}: {len(ex)} random tiles saved", flush=True)
        continue
    ncol = 8
    nrow = int(np.ceil(len(ex) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.6 * ncol, 2.9 * nrow))
    for ax in np.atleast_1d(axes).flat:
        ax.axis("off")
    for ax, (_, cid, xy, pu) in zip(np.atleast_1d(axes).flat, ex):
        img = wsi(cid).read_tile(tuple(xy), 0.5, 448)
        ax.imshow(img)
        ax.set_title(f"{cid.replace('case_radboud_', '')}  purity {pu:.2f}" + ("  *" if pu < args.borderline else ""),
                     fontsize=8)
    r = pur_df.loc[k]
    fig.suptitle(f"C{k}: {len(ex)} random tiles of {r.n_tiles:,} (0.5 um/px, 224 um across). "
                 f"Borderline (*): {100 * r.share_borderline:.0f}% of the cluster"
                 + (f", mostly towards {r.borderline_mostly_towards}" if r.borderline_mostly_towards else ""),
                 fontsize=12)
    fig.savefig(out / f"cluster_{k}_random.png", dpi=90, bbox_inches="tight")
    plt.close(fig)

    present = np.where(share[:, k] > 0)[0]
    present = present[np.argsort(-share[present, k])]
    picks = list(dict.fromkeys(present[min(int(q * (len(present) - 1)), len(present) - 1)]
                               for q in (0, 0.1, 0.25, 0.5, 0.75, 0.9))) if len(present) else []
    fig, axes = plt.subplots(2, 3, figsize=(21, 13))
    for ax in axes.flat:
        ax.axis("off")
    for ax, j in zip(axes.flat, picks):
        cid = case_ids[j]
        thumb, scale = wsi(cid).thumbnail(1024)
        ax.imshow(thumb)
        for x, y in coords_by_slide[cid][kid_by_slide[cid] == k]:
            ax.add_patch(Rectangle((x / scale, y / scale), t0 / scale, t0 / scale, fill=False, lw=0.5, ec="lime"))
        ax.set_title(f"{cid}: C{k} is {100 * share[j, k]:.1f}% of the tissue", fontsize=10)
    fig.suptitle(f"C{k}: six slides from where the cluster is most common (top left) to where it is rare "
                 f"(bottom right); its tiles outlined", fontsize=12)
    fig.savefig(out / f"cluster_{k}_context6.png", dpi=90, bbox_inches="tight")
    plt.close(fig)
    print(f"C{k}: {len(ex)} random tiles, {len(picks)} context slides", flush=True)
print(f"wrote {out}")
