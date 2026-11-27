# full-resolution typical tiles per cluster, for naming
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
from owl.explain.concepts import assign
from owl.features.extract import load_h5

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--method", default="contribution",
               help="the attribution folder 07_concepts.py was run with (its slide list is reused)")
p.add_argument("--n-examples", type=int, default=64)
p.add_argument("--clusters", type=int, nargs="*", default=None, help="default: all")
args = p.parse_args()

paths = load_paths()
run_dir = paths["work_dir"] / "runs" / args.run
feat_dir = features_dir(paths, *run_setup(run_dir, None))
score_dir = run_dir / "explain" / args.method
cdir = run_dir / "concepts"
out = cdir / "zoom"
out.mkdir(exist_ok=True)
centroids = np.load(cdir / "centroids.npy")
K = len(centroids)
clusters = args.clusters if args.clusters is not None else list(range(K))

oof = pd.concat(pd.read_csv(f, dtype={"case_id": str}) for f in run_dir.glob("fold*_oof.csv")).set_index("case_id")
case_ids = [c for c in oof.index if (score_dir / f"{c}_scores.npy").exists()]
print(f"{len(case_ids)} slides", flush=True)

examples = {k: [] for k in range(K)}
coords_by_slide, kid_by_slide, share = {}, {}, np.zeros((len(case_ids), K))
for j, cid in enumerate(case_ids):
    h5 = load_h5(feat_dir / f"{cid}.h5")
    k_ids, dist = assign(h5["features"], centroids)
    coords_by_slide[cid], kid_by_slide[cid] = h5["coords"], k_ids
    share[j] = np.bincount(k_ids, minlength=K) / len(k_ids)
    for k in np.unique(k_ids):
        idx = np.where(k_ids == k)[0]
        for i in idx[np.argsort(dist[idx])[:2]]:
            examples[k].append((float(dist[i]), cid, h5["coords"][i].tolist(), int(h5["attrs"]["tile_size_level0"])))
        examples[k] = sorted(examples[k], key=lambda e: e[0])[: 4 * max(args.n_examples, 16)]

rows = [{"cluster": k, "rank": r, "case_id": cid, "x": xy[0], "y": xy[1], "dist": d}
        for k in clusters for r, (d, cid, xy, _) in enumerate(examples[k][: args.n_examples])]
pd.DataFrame(rows).to_csv(out / "examples.csv", index=False)

slides = {}


def wsi(cid):
    if cid not in slides:
        slides[cid] = WSI(case_files(paths, cid)[0])
    return slides[cid]


for k in clusters:
    ex = examples[k][: args.n_examples]
    (out / f"cluster_{k}").mkdir(exist_ok=True)
    hr = []
    for r, (_, cid, xy, t0) in enumerate(ex):
        w = wsi(cid)
        full = w.read_tile(tuple(xy), w.mpp, t0)
        Image.fromarray(full).save(out / f"cluster_{k}" / f"rank{r:02d}_{cid}.jpg", quality=92)
        if r < 16:
            hr.append((cid, np.asarray(Image.fromarray(full).resize((448, 448), Image.LANCZOS))))
    fig, axes = plt.subplots(4, 4, figsize=(16, 17))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (cid, img) in zip(axes.flat, hr):
        ax.imshow(img)
        ax.set_title(cid, fontsize=9)
    fig.suptitle(f"C{k}: the 16 example tiles at 0.5 um/px (224 um across)", fontsize=14)
    fig.savefig(out / f"cluster_{k}_hr.png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    top = np.argsort(-share[:, k])[:2]
    fig, axes = plt.subplots(1, 2, figsize=(18, 9))
    for ax, j in zip(axes, top):
        cid = case_ids[j]
        thumb, scale = wsi(cid).thumbnail(1536)
        ax.imshow(thumb)
        t0 = examples[k][0][3] if examples[k] else 924
        for x, y in coords_by_slide[cid][kid_by_slide[cid] == k]:
            ax.add_patch(Rectangle((x / scale, y / scale), t0 / scale, t0 / scale, fill=False, lw=0.6, ec="lime"))
        ax.set_title(f"{cid}: C{k} is {100 * share[j, k]:.0f}% of the tissue (outlined)", fontsize=10)
        ax.axis("off")
    fig.savefig(out / f"cluster_{k}_context.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"C{k}: {len(ex)} tiles", flush=True)
print(f"wrote {out}")
