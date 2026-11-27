# cluster associations with recurrence, with and without the model's risk
import argparse
import json

import numpy as np
import pandas as pd

from owl.config import load_paths
from owl.data.labels import load_labels
from owl.eval.cox import fit_cox
from owl.eval.stats import bh_qvalues, pooled_oof

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--names", default=None, help="cluster names file, for readable output")
args = p.parse_args()

paths = load_paths()
run_dir = paths["work_dir"] / "runs" / args.run
labels = load_labels(paths["labels_csv"])
shares = pd.read_csv(run_dir / "concepts" / "slide_shares.csv", dtype={"case_id": str}).set_index("case_id")
oof = pooled_oof(run_dir, labels)
df = shares.join(oof[["score"]], how="inner").join(labels[["follow_up_years", "event"]], how="inner")
names = json.load(open(args.names)) if args.names else {}
cols = [c for c in shares.columns if c.startswith("c") and c[1:].isdigit()]
print(f"{len(df)} patients, {int(df.event.sum())} events, {len(cols)} patterns", flush=True)

rows = []
z_risk = (df["score"] - df["score"].mean()) / df["score"].std()
for c in cols:
    x = df[c].to_numpy()
    if x.std() == 0:
        continue
    z = (x - x.mean()) / x.std()
    u = fit_cox(z[:, None], df.follow_up_years, df.event)
    a = fit_cox(np.c_[z, z_risk], df.follow_up_years, df.event)
    k = c[1:]
    rows.append({"cluster": int(k), "name": names.get(k, {}).get("name", ""),
                 "median_share": float(np.median(x)),
                 "hr_per_sd": u["hr"][0], "hr_low": u["hr_low"][0], "hr_high": u["hr_high"][0], "p": u["p"][0],
                 "adj_hr_per_sd": a["hr"][0], "adj_hr_low": a["hr_low"][0], "adj_hr_high": a["hr_high"][0],
                 "adj_p": a["p"][0]})
res = pd.DataFrame(rows)
res["q"] = bh_qvalues(res["p"].to_numpy())
res["adj_q"] = bh_qvalues(res["adj_p"].to_numpy())
res = res.sort_values("hr_per_sd", ascending=False)
res.to_csv(run_dir / "concepts" / "pattern_outcomes.csv", index=False)

pd.set_option("display.width", 200)
print(res[["cluster", "name", "hr_per_sd", "hr_low", "hr_high", "q", "adj_hr_per_sd", "adj_q"]].to_string(
    index=False, formatters={c: "{:.2f}".format for c in ("hr_per_sd", "hr_low", "hr_high", "adj_hr_per_sd")}
    | {"q": "{:.3f}".format, "adj_q": "{:.3f}".format, "name": lambda s: s[:45]}))
print(f"\nsignificant after BH (q < 0.05): univariate {int((res.q < 0.05).sum())}, "
      f"adjusted for model risk {int((res.adj_q < 0.05).sum())}")
print(f"wrote {run_dir / 'concepts' / 'pattern_outcomes.csv'}")
