# c-index of cv runs with bootstrap intervals and paired comparisons
import argparse
from itertools import combinations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import torch

from owl.config import features_dir, load_paths, run_setup
from owl.eval.capped import write_capped_oof
from owl.data.labels import load_labels
from owl.eval.metrics import kaplan_meier
from owl.eval.metrics import concordance_index
from owl.eval.stats import bh_qvalues, bootstrap_cindex, combine_oof, paired_bootstrap, pooled_oof
from owl.train.cv import summarize_cv

p = argparse.ArgumentParser()
p.add_argument("--runs", nargs="+", required=True)
p.add_argument("--n-boot", type=int, default=4000)
p.add_argument("--cap", nargs="+", default=[], metavar="RUN=MAX_TILES",
               help="score RUN as on Grand Challenge with the time guard: slides above MAX_TILES "
                    "on that many tiles of the guard's spread order (max per case = T4 tiles/s x 42 min x 60)")
p.add_argument("--combine", nargs="+", default=[], metavar="RUN+RUN",
               help="also score runs combined: mean of each patient's within-fold rank (runs must be in --runs)")
args = p.parse_args()

paths = load_paths()
labels = load_labels(paths["labels_csv"])
run_dirs = {run: paths["work_dir"] / "runs" / run for run in args.runs}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
suffix = {run: "" for run in args.runs}
for spec in args.cap:
    run, n = spec.split("=")
    if run not in run_dirs:
        raise SystemExit(f"--cap: {run} is not in --runs")
    suffix[run] = write_capped_oof(run_dirs[run], features_dir(paths, *run_setup(run_dirs[run])), int(n), device)
oof = {run: pooled_oof(d, labels, suffix[run]) for run, d in run_dirs.items()}
names = list(args.runs)
for spec in args.combine:
    parts = spec.split("+")
    if any(r not in oof for r in parts):
        raise SystemExit(f"--combine: every run in {spec} must be in --runs")
    oof[spec] = combine_oof([oof[r] for r in parts])
    names.append(spec)


def fold_summary(run):
    if run in run_dirs:
        s = summarize_cv(labels, run_dirs[run], suffix[run])
        return s["per_fold_c"], s["mean_c"], s["std_c"]
    per = [concordance_index(f["follow_up_years"], f["event"], f["score"]) for _, f in oof[run].groupby("fold")]
    return per, float(np.mean(per)), float(np.std(per))

rows = []
fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 4), squeeze=False)
for ax, run in zip(axes[0], names):
    per_fold, mean_c, std_c = fold_summary(run)
    o = oof[run]
    b = bootstrap_cindex(o["follow_up_years"], o["event"], o["score"], n_boot=args.n_boot)
    rows.append({"run": run + (f" ({suffix[run][1:]})" if suffix.get(run) else ""), "fold_mean_c": mean_c, "fold_sd_c": std_c,
                 "pooled_c": b["c_index"], "ci_low": b["ci_low"], "ci_high": b["ci_high"],
                 "n": b["n"], "n_events": b["n_events"],
                 "per_fold": " ".join(f"{c:.3f}" for c in per_fold)})

    o = o.assign(group=pd.qcut(o["score"], 3, labels=["low", "medium", "high"]))
    for g, color in (("low", "tab:blue"), ("medium", "tab:gray"), ("high", "tab:red")):
        sel = o[o["group"] == g]
        t, surv = kaplan_meier(sel["follow_up_years"], sel["event"])
        ax.step(t, surv, where="post", color=color, label=f"{g} (n={len(sel)})")
    ax.set(title=f"{run}: C = {b['c_index']:.3f} [{b['ci_low']:.3f}, {b['ci_high']:.3f}]",
           xlabel="years", ylabel="BCR-free", ylim=(0, 1.02))
    ax.legend()

summary = pd.DataFrame(rows)
print(summary.round(3).to_string(index=False))

out = paths["work_dir"] / "runs" / ("compare_" + "_".join(names).replace("+", "-"))
out.mkdir(parents=True, exist_ok=True)
summary.to_csv(out / "summary.csv", index=False)
fig.tight_layout()
fig.savefig(out / "km_by_tertile.png", dpi=150)

if len(names) > 1:
    pairs = []
    for a, b in combinations(names, 2):
        both = oof[a][["score", "follow_up_years", "event"]].join(
            oof[b][["score"]].rename(columns={"score": "score_b"}), how="inner")
        if len(both) != len(oof[a]) or len(both) != len(oof[b]):
            print(f"warning: {a} and {b} scored different patients; comparing the {len(both)} in common")
        r = paired_bootstrap(both["follow_up_years"], both["event"], both["score"], both["score_b"], n_boot=args.n_boot)
        pairs.append({"run_a": a, "run_b": b, **r})
    pairwise = pd.DataFrame(pairs)
    pairwise["q"] = bh_qvalues(pairwise["p"])
    print("\npaired comparisons (delta = C(a) - C(b)):")
    print(pairwise.round(4).to_string(index=False))
    pairwise.to_csv(out / "pairwise.csv", index=False)
print(f"\nwrote {out}")
