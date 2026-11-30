# tissue families with stability rules fixed in advance
import argparse
import json

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.metrics import adjusted_rand_score

from owl.config import features_dir, load_paths, run_setup
from owl.explain.concepts import fit_centroids
from owl.features.extract import load_h5

ARI_MIN, NAMEABLE_MIN, CLEAR_DIR, STABLE_MIN, Q_MAX, BORDER = 0.70, 0.80, 0.60, 0.75, 0.05, 0.05
F_RANGE = range(4, 13)
PALETTE = ["#8b1a1a", "#e07b20", "#2e8b3c", "#9fd38a", "#e8a1b8", "#7b4fa0", "#e6c64c", "#4a90c2",
           "#a0522d", "#2f4f4f", "#c71585", "#808000"]

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--artefacts", type=int, nargs="+", default=[13, 24])
p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
p.add_argument("--per-slide", type=int, default=200, help="tiles per slide in the evaluation sample")
p.add_argument("--pairs", type=int, default=20000, help="tile pairs per family for co-assignment")
p.add_argument("--draft", default=None, help="hand-drawn families file to compare with (optional)")
args = p.parse_args()

paths = load_paths()
run_dir = paths["work_dir"] / "runs" / args.run
feat_dir = features_dir(paths, *run_setup(run_dir, None))
cdir = run_dir / "concepts"
C0 = np.load(cdir / "centroids.npy").astype(np.float32)
K = len(C0)
art0 = set(args.artefacts)
keep0 = np.array([k for k in range(K) if k not in art0])
rng = np.random.default_rng(0)
oof = pd.concat(pd.read_csv(f, dtype={"case_id": str}) for f in run_dir.glob("fold?_oof.csv"))
case_ids = oof["case_id"].tolist()
log = []


def say(s=""):
    print(s, flush=True)
    log.append(s)


def nearest(X, C):
    d = (X ** 2).sum(1, keepdims=True) - 2 * X @ C.T + (C ** 2).sum(1)
    return np.maximum(d, 0)


def families_of(C, keep, F):
    lab = np.full(len(C), -1)
    lab[keep] = fcluster(linkage(C[keep], method="ward"), t=F, criterion="maxclust")
    return lab


parts = []
for c in case_ids:
    f = np.asarray(load_h5(feat_dir / f"{c}.h5")["features"], dtype=np.float32)
    parts.append(f[rng.choice(len(f), min(args.per_slide, len(f)), replace=False)])
S = np.concatenate(parts)
d0 = nearest(S, C0)
k0 = d0.argmin(1)
ok0 = ~np.isin(k0, list(art0))
say(f"{len(case_ids)} slides, {len(S):,} sampled tiles ({ok0.mean():.1%} not artefact)")
fam0 = {F: families_of(C0, keep0, F) for F in F_RANGE}

refits = []
for seed in args.seeds:
    Cs = fit_centroids((load_h5(feat_dir / f"{c}.h5")["features"] for c in case_ids), n_clusters=K,
                       per_slide=1000, seed=seed)
    art_s = {int(nearest(C0[[a]], Cs).argmin()) for a in art0}
    keep_s = np.array([k for k in range(K) if k not in art_s])
    ks = nearest(S, Cs).argmin(1)
    refits.append({"seed": seed, "C": Cs, "k": ks, "ok": ~np.isin(ks, list(art_s)),
                   "fam": {F: families_of(Cs, keep_s, F) for F in F_RANGE}})
    say(f"refit seed {seed}: cluster-level ARI {adjusted_rand_score(k0, ks):.3f}")

ari_by_F = {}
for F in F_RANGE:
    vals = []
    for r in refits:
        m = ok0 & r["ok"]
        vals.append(adjusted_rand_score(fam0[F][k0[m]], r["fam"][F][r["k"][m]]))
    ari_by_F[F] = (float(np.median(vals)), [round(v, 3) for v in vals])
say("\nR1 family partition stability (median ARI over refits):")
for F, (med, vals) in ari_by_F.items():
    say(f"  F = {F:2d}: {med:.3f}  {vals}")
passing = [F for F, (med, _) in ari_by_F.items() if med >= ARI_MIN]
F_star = max(passing) if passing else max(ari_by_F, key=lambda F: ari_by_F[F][0])
say(f"chosen F = {F_star}" + ("" if passing else f"  (NO F reached ARI {ARI_MIN}; using the most stable)"))
fam = fam0[F_star]


def coassign(labels0, labels_s_list, groups, n_pairs):
    out = {}
    for g in groups:
        idx = np.flatnonzero(labels0 == g)
        if len(idx) < 2:
            out[g] = float("nan")
            continue
        a, b = rng.choice(idx, n_pairs), rng.choice(idx, n_pairs)
        vals = []
        for ls, valid in labels_s_list:
            v = valid[a] & valid[b]
            if v.any():
                vals.append(float(np.mean(ls[a][v] == ls[b][v])))
        out[g] = float(np.mean(vals))
    return out


fam_tiles0 = np.where(ok0, fam[k0], -1)
fam_tiles_s = [(np.where(r["ok"], r["fam"][F_star][r["k"]], -2), r["ok"]) for r in refits]
fam_stab = coassign(fam_tiles0, fam_tiles_s, sorted(set(fam[keep0])), args.pairs)
clu_stab = coassign(k0, [(r["k"], r["ok"]) for r in refits], range(K), args.pairs)

cons = json.loads((cdir / "pattern_consistency.json").read_text())["clusters"] \
    if (cdir / "pattern_consistency.json").exists() else {}
outc = pd.read_csv(cdir / "pattern_outcomes.csv").set_index("cluster") \
    if (cdir / "pattern_outcomes.csv").exists() else pd.DataFrame()


def direction(k):
    sr = (cons.get(str(k)) or {}).get("share_raises")
    if sr is None or (isinstance(sr, float) and np.isnan(sr)):
        return None
    return "raises" if sr >= CLEAR_DIR else "lowers" if sr <= 1 - CLEAR_DIR else None


breakout = [k for k in keep0 if clu_stab[k] >= STABLE_MIN and k in outc.index and outc.loc[k, "q"] < Q_MAX]

def family_border(d, fam_lab, k):
    own = fam_lab[k]
    d_own = np.sqrt(d[np.arange(len(k)), k])
    other = np.where(fam_lab[None, :] != own[:, None], d, np.inf)
    other[:, fam_lab < 0] = np.inf
    return 1 - d_own / np.sqrt(other.min(1))


pur0 = family_border(d0, fam, k0)
b0 = ok0 & (pur0 < BORDER)
stay = []
for r in refits:
    ds = nearest(S, r["C"])
    ps = family_border(ds, r["fam"][F_star], r["k"])
    m = b0 & r["ok"]
    stay.append(float(np.mean(ps[m] < BORDER)))
cl_border0 = ok0 & ((1 - np.sqrt(np.sort(d0, 1)[:, 0]) / np.sqrt(np.sort(d0, 1)[:, 1])) < BORDER)

fams = {}
say(f"\nfamilies (F = {F_star}):")
for i, g in enumerate(sorted(set(fam[keep0]))):
    members = [int(k) for k in keep0 if fam[k] == g]
    dirs = {direction(k) for k in members} - {None}
    sign = dirs.pop() if len(dirs) == 1 else ("mixed" if dirs else "none")
    key = f"family {chr(65 + i)} ({', '.join(f'C{k}' for k in members)})"
    fams[key] = {"kind": "", "colour": PALETTE[i % len(PALETTE)], "clusters": members,
                 "stability": round(fam_stab[g], 3), "nameable": bool(fam_stab[g] >= NAMEABLE_MIN),
                 "sign": sign, "sum_in_report": sign in ("raises", "lowers"),
                 "share_of_tiles": round(float(np.mean(fam_tiles0 == g)), 4)}
    detail = ", ".join(f"C{k}[{(cons.get(str(k)) or {}).get('share_raises', float('nan')):.0%} up, "
                       f"stab {clu_stab[k]:.2f}]" for k in members)
    say(f"  {key}: stability {fam_stab[g]:.2f} ({'nameable' if fam_stab[g] >= NAMEABLE_MIN else 'NOT nameable'}), "
        f"sign {sign}, {fams[key]['share_of_tiles']:.1%} of tiles\n      {detail}")
fams["artefacts (not scored)"] = {"kind": "artefact", "colour": "#d0d0d0", "clusters": sorted(art0),
                                  "sum_in_report": False}
out = {"_note": "Data-defined families (scripts/18_families.py); names to be assigned by an expert. "
                "kind (gland / stroma / other) to be filled in with the names.",
       "rules": {"ari_min": ARI_MIN, "nameable_min": NAMEABLE_MIN, "clear_direction": CLEAR_DIR,
                 "stable_min": STABLE_MIN, "q_max": Q_MAX, "borderline": BORDER},
       "F": F_star, "ari_by_F": {str(F): v[0] for F, v in ari_by_F.items()},
       "breakout": [int(k) for k in breakout],
       "cluster_stability": {str(k): round(clu_stab[k], 3) for k in range(K)},
       "families": fams}
(cdir / "families_data.json").write_text(json.dumps(out, indent=2))

say(f"\nR4 broken out (stable >= {STABLE_MIN} and q < {Q_MAX}): {['C%d' % k for k in breakout]}")
say("cluster stability (co-assignment): " + ", ".join(f"C{k} {clu_stab[k]:.2f}" for k in
                                                        sorted(range(K), key=lambda k: -clu_stab[k])))
say(f"\nborderline tiles: cluster level {cl_border0.mean():.1%} of tiles; family level {b0.mean():.1%}; "
    f"family-level borderline stays borderline in refits: {np.mean(stay):.0%}")
from pathlib import Path
draft = Path(args.draft) if args.draft else None
if draft and draft.exists():
    dl = np.full(K, -1)
    for j, v in enumerate(json.loads(draft.read_text())["families"].values()):
        dl[v["clusters"]] = j
    say(f"agreement with the hand-drawn draft families (ARI over the 30 clusters): "
        f"{adjusted_rand_score(dl[keep0], fam[keep0]):.2f}")
(cdir / "families_report.txt").write_text("\n".join(log))
say(f"wrote {cdir / 'families_data.json'} and families_report.txt")
