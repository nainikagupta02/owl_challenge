# effect of glass and out-of-focus tiles on the predictions
import argparse

import numpy as np
import pandas as pd
import torch

from owl.config import features_dir, load_paths, run_setup
from owl.data.labels import load_labels
from owl.data.splits import load_folds
from owl.eval.calibration import load_calibration
from owl.eval.stats import bootstrap_cindex, paired_bootstrap, pooled_oof
from owl.explain.attribution import attribute
from owl.explain.concepts import assign
from owl.features.extract import load_h5
from owl.models.mil import build_model

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--artefacts", type=int, nargs="+", default=[13, 24], help="clusters of non-tissue / blur")
p.add_argument("--ink", type=int, nargs="*", default=[25], help="inked tissue-edge clusters")
args = p.parse_args()

paths = load_paths()
labels = load_labels(paths["labels_csv"])
run_dir = paths["work_dir"] / "runs" / args.run
feat_dir = features_dir(paths, *run_setup(run_dir, None))
centroids = np.load(run_dir / "concepts" / "centroids.npy")
art, ink = set(args.artefacts), set(args.ink)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

rows = []
for k, fold in enumerate(load_folds(run_dir / "folds.json")):
    ckpt = torch.load(run_dir / f"fold{k}.pt", map_location="cpu", weights_only=False)
    model = build_model(ckpt["cfg"], ckpt["in_dim"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval().to(device)
    centre = float(np.median(load_calibration(run_dir / f"fold{k}_calibration.json")["train_risks"]))
    out = {"noart": [], "noartink": []}
    for cid in fold["val"]:
        f = load_h5(feat_dir / f"{cid}.h5")["features"]
        x = torch.from_numpy(f).float().to(device)
        k_ids, _ = assign(f, centroids)
        phi = attribute(model, x, "contribution_centred", centre=centre)
        is_art, is_ink = np.isin(k_ids, list(art)), np.isin(k_ids, list(ink))
        up = phi > 0
        pos = phi[up].sum() or 1.0
        per_cluster = np.bincount(k_ids, phi, len(centroids))
        top_up = int(per_cluster.argmax())
        with torch.no_grad():
            full = model(x)[0].item()
            keep = torch.from_numpy(np.flatnonzero(~is_art)).to(device)
            r_noart = model(x[keep])[0].item() if len(keep) else full
            keep2 = torch.from_numpy(np.flatnonzero(~(is_art | is_ink))).to(device)
            r_noartink = model(x[keep2])[0].item() if len(keep2) else full
        out["noart"].append((cid, r_noart))
        out["noartink"].append((cid, r_noartink))
        rows.append({"case_id": cid, "fold": k, "n_tiles": len(f), "share_art_tiles": is_art.mean(),
                     "share_ink_tiles": is_ink.mean(),
                     "art_share_of_risk_up": phi[up & is_art].sum() / pos,
                     "ink_share_of_risk_up": phi[up & is_ink].sum() / pos,
                     "top_up_cluster": top_up, "top_up_is_art": top_up in art, "top_up_is_ink": top_up in ink,
                     "risk_full": full, "risk_noart": r_noart, "risk_noartink": r_noartink})
    for name, vals in out.items():
        pd.DataFrame(vals, columns=["case_id", "risk"]).to_csv(run_dir / f"fold{k}_oof_{name}.csv", index=False)
    print(f"fold {k}: {len(fold['val'])} slides", flush=True)

df = pd.DataFrame(rows)
df.to_csv(run_dir / "artefact_check.csv", index=False)

print("\n1. How much artefact tiles drive the predictions (508 out-of-fold slides)")
for col, lab in (("share_art_tiles", "artefact tiles, share of all tiles"),
                 ("art_share_of_risk_up", "artefact tiles, share of the risk-raising contribution"),
                 ("share_ink_tiles", "inked-edge tiles, share of all tiles"),
                 ("ink_share_of_risk_up", "inked-edge tiles, share of the risk-raising contribution")):
    v = df[col]
    print(f"  {lab}: median {100 * v.median():.1f}%, 90th percentile {100 * v.quantile(0.9):.1f}%, "
          f"max {100 * v.max():.1f}%")
print(f"  artefact cluster is the slide's largest risk-raising pattern: {int(df.top_up_is_art.sum())} of {len(df)} "
      f"slides; inked edge: {int(df.top_up_is_ink.sum())}")
print("  slides where artefacts give over 25% of the risk-raising contribution:",
      int((df.art_share_of_risk_up > 0.25).sum()))
print("  correlation of artefact tile share with recurrence (event):",
      f"{np.corrcoef(df.set_index('case_id').join(labels)['share_art_tiles'], df.set_index('case_id').join(labels)['event'])[0, 1]:+.3f}")

print("\n2. C-index without artefact tiles (pooled out-of-fold, ranks within fold)")
full = pooled_oof(run_dir, labels)
res = {"full": full}
for name in ("noart", "noartink"):
    res[name] = pooled_oof(run_dir, labels, suffix=f"_{name}")
for name, o in res.items():
    b = bootstrap_cindex(o["follow_up_years"], o["event"], o["score"])
    print(f"  {name:9s} C = {b['c_index']:.3f} [{b['ci_low']:.3f}, {b['ci_high']:.3f}]")
for name in ("noart", "noartink"):
    o = res[name].reindex(full.index)
    d = paired_bootstrap(full["follow_up_years"], full["event"], o["score"], full["score"])
    print(f"  {name} - full: {d['delta']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}], p = {d['p']:.3f}")
print(f"\nwrote {run_dir / 'artefact_check.csv'}")
