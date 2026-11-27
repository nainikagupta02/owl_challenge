# cluster stability, metric robustness and per-tile typicality
import argparse
import json

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import silhouette_samples
from sklearn.neighbors import NearestNeighbors

from owl.config import features_dir, load_paths, run_setup
from owl.data.labels import load_labels
from owl.eval.cox import fit_cox
from owl.eval.stats import bh_qvalues, pooled_oof
from owl.explain.concepts import assign_with_purity, fit_centroids
from owl.features.extract import load_h5

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--families", default=None)
p.add_argument("--borderline", type=float, default=0.05)
p.add_argument("--core", type=float, default=0.15)
p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
p.add_argument("--per-slide", type=int, default=300, help="tiles per slide kept in memory for checks 3-4")
p.add_argument("--n-shape", type=int, default=20000, help="tiles sampled for silhouette / neighbours")
args = p.parse_args()

paths = load_paths()
run_dir = paths["work_dir"] / "runs" / args.run
feat_dir = features_dir(paths, *run_setup(run_dir, None))
cdir = run_dir / "concepts"
C = np.load(cdir / "centroids.npy").astype(np.float32)
K = len(C)
Cn = C / np.linalg.norm(C, axis=1, keepdims=True)
rng = np.random.default_rng(0)
oof = pd.concat(pd.read_csv(f, dtype={"case_id": str}) for f in run_dir.glob("fold?_oof.csv"))
case_ids = oof["case_id"].tolist()
print(f"{len(case_ids)} slides", flush=True)

pur_by_k = [[] for _ in range(K)]
same_cos = n_all = 0
shares_all, shares_ct, sample_f, sample_k, sample_k2, sample_pur = [], [], [], [], [], []
for cid in case_ids:
    f = np.asarray(load_h5(feat_dir / f"{cid}.h5")["features"], dtype=np.float32)
    k1, k2, pur = assign_with_purity(f, C)
    for k in range(K):
        pur_by_k[k].append(pur[k1 == k])
    fn = f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-9)
    same_cos += int((np.argmax(fn @ Cn.T, axis=1) == k1).sum())
    n_all += len(f)
    shares_all.append(np.bincount(k1, minlength=K) / len(k1))
    ct = pur >= args.borderline
    shares_ct.append(np.bincount(k1[ct], minlength=K) / max(ct.sum(), 1))
    idx = rng.choice(len(f), min(args.per_slide, len(f)), replace=False)
    sample_f.append(f[idx]), sample_k.append(k1[idx]), sample_k2.append(k2[idx]), sample_pur.append(pur[idx])
pur_by_k = [np.concatenate(v) if v else np.array([]) for v in pur_by_k]
S, Sk, Sk2, Sp = map(np.concatenate, (sample_f, sample_k, sample_k2, sample_pur))
print(f"1-2 done: {n_all:,} tiles; cosine keeps the pattern of {100 * same_cos / n_all:.1f}%", flush=True)

rows = []
for k in range(K):
    v = pur_by_k[k]
    rows.append({"cluster": k, "n_tiles": len(v), "core": float((v >= args.core).mean()),
                 "typical": float(((v >= args.borderline) & (v < args.core)).mean()),
                 "borderline": float((v < args.borderline).mean()), "median_purity": float(np.median(v))})
diag = pd.DataFrame(rows).set_index("cluster")
typ = {"thresholds": {"borderline": args.borderline, "core": args.core},
       "percentiles": {str(k): np.percentile(pur_by_k[k], np.arange(101)).round(4).tolist()
                       for k in range(K) if len(pur_by_k[k])}}
(cdir / "typicality.json").write_text(json.dumps(typ))

keep_rate, border_keep = {}, []
for seed in args.seeds:
    Cs = fit_centroids((load_h5(feat_dir / f"{c}.h5")["features"] for c in case_ids), n_clusters=K,
                       per_slide=1000, seed=seed)
    cost = ((C[:, None, :] - Cs[None, :, :]) ** 2).sum(-1)
    r, c = linear_sum_assignment(cost)
    mapping = np.empty(K, dtype=int)
    mapping[c] = r
    ks, _, ps = assign_with_purity(S, Cs)
    ks = mapping[ks]
    for k in range(K):
        keep_rate.setdefault(k, []).append(float((ks[Sk == k] == k).mean()) if (Sk == k).any() else np.nan)
    b = Sp < args.borderline
    border_keep.append(float((ps[b] < args.borderline).mean()))
    print(f"seed {seed}: {100 * float((ks == Sk).mean()):.1f}% of sampled tiles keep their pattern", flush=True)
diag["seed_stability"] = [float(np.nanmean(keep_rate[k])) for k in range(K)]

sub = rng.choice(len(S), min(args.n_shape, len(S)), replace=False)
sil = silhouette_samples(S[sub], Sk[sub])
nn = NearestNeighbors(n_neighbors=16).fit(S[sub])
_, nb = nn.kneighbors(S[sub])
local = (Sk[sub][nb[:, 1:]] == Sk[sub][:, None]).mean(1)
diag["silhouette"] = [float(sil[Sk[sub] == k].mean()) if (Sk[sub] == k).any() else np.nan for k in range(K)]
diag["neighbour_agreement"] = [float(local[Sk[sub] == k].mean()) if (Sk[sub] == k).any() else np.nan for k in range(K)]

mixed_share = None
if args.families:
    fam = json.load(open(args.families))["families"]
    kind = {c: v["kind"] for v in fam.values() for c in v["clusters"]}
    b = Sp < args.borderline
    k1b, k2b = Sk[b], Sk2[b]
    pair = [(kind.get(int(a)), kind.get(int(c))) for a, c in zip(k1b, k2b)]
    mixed = np.array([{x, y} == {"gland", "stroma"} for x, y in pair])
    mixed_share = float(mixed.mean())
    diag["borderline_mixed_share"] = [float(mixed[k1b == k].mean()) if (k1b == k).any() else np.nan for k in range(K)]

diag.to_csv(cdir / "cluster_diagnostics.csv")

labels = load_labels(paths["labels_csv"])
o = pooled_oof(run_dir, labels)
cols = [f"c{k}" for k in range(K)]
res = []
for name, sh in (("all", shares_all), ("core_typical", shares_ct)):
    df = pd.DataFrame(sh, index=case_ids, columns=cols).join(labels[["follow_up_years", "event"]], how="inner")
    for k, col in enumerate(cols):
        x = df[col].to_numpy()
        if x.std() == 0:
            continue
        r = fit_cox(((x - x.mean()) / x.std())[:, None], df.follow_up_years, df.event)
        res.append({"tiles": name, "cluster": k, "hr_per_sd": r["hr"][0], "p": r["p"][0]})
res = pd.DataFrame(res)
for name in ("all", "core_typical"):
    m = res.tiles == name
    res.loc[m, "q"] = bh_qvalues(res.loc[m, "p"].to_numpy())
wide = res.pivot(index="cluster", columns="tiles", values=["hr_per_sd", "q"])
wide.columns = [f"{a}_{b}" for a, b in wide.columns]
wide.to_csv(cdir / "pattern_outcomes_core.csv")

pd.set_option("display.width", 220)
print("\nper pattern:")
print(diag.round(3).to_string())
print(f"\nsummary: cosine keeps {100 * same_cos / n_all:.1f}% of assignments; seed stability median "
      f"{100 * diag.seed_stability.median():.0f}% (range {100 * diag.seed_stability.min():.0f}-"
      f"{100 * diag.seed_stability.max():.0f}%); borderline tiles stay borderline {100 * np.mean(border_keep):.0f}%")
if mixed_share is not None:
    print(f"borderline tiles between a gland and a stroma family (mixed tissue): {100 * mixed_share:.0f}%")
lo, hi = np.log(wide["hr_per_sd_all"]), np.log(wide["hr_per_sd_core_typical"])
print(f"associations, all tiles vs core + typical only: correlation of log HR {np.corrcoef(lo, hi)[0, 1]:.2f}; "
      f"significant (q < 0.05) {int((wide['q_all'] < 0.05).sum())} vs {int((wide['q_core_typical'] < 0.05).sum())}")
print(f"wrote {cdir / 'cluster_diagnostics.csv'}, typicality.json, pattern_outcomes_core.csv")
