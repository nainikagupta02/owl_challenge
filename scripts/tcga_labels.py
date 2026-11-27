# biochemical recurrence labels for tcga-prad from gdc records
import argparse
import json
import urllib.request
from pathlib import Path

import pandas as pd

API = "https://api.gdc.cancer.gov/cases"
NONE = (None, "", "not reported", "Not Reported", "Unknown", "unknown")

p = argparse.ArgumentParser()
p.add_argument("--manifest", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--project", default="TCGA-PRAD")
args = p.parse_args()

query = {"filters": {"op": "=", "content": {"field": "project.project_id", "value": args.project}},
         "expand": "follow_ups,diagnoses", "fields": "submitter_id", "size": "2000", "format": "JSON"}
req = urllib.request.Request(API, data=json.dumps(query).encode(), headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=180) as r:
    cases = json.load(r)["data"]["hits"]

slides = pd.read_csv(args.manifest, sep="\t")
n_slides = slides.groupby("case").size()

rows, excluded = [], []
for c in cases:
    pid = c["submitter_id"]
    if pid not in n_slides.index:
        continue
    fups = c.get("follow_ups") or []
    bcr_days = [f["days_to_recurrence"] for f in fups
                if f.get("progression_or_recurrence_type") == "Biochemical" and f.get("days_to_recurrence") not in NONE]
    other = [f for f in fups if f.get("progression_or_recurrence") == "Yes"
             and f.get("progression_or_recurrence_type") not in ("Biochemical",) + NONE]
    bcr_no_date = [f for f in fups if f.get("progression_or_recurrence_type") == "Biochemical"
                   and f.get("days_to_recurrence") in NONE]
    last = [f["days_to_follow_up"] for f in fups if f.get("days_to_follow_up") not in NONE]
    last += [d["days_to_last_follow_up"] for d in (c.get("diagnoses") or []) if d.get("days_to_last_follow_up") not in NONE]

    if bcr_days:
        event, days = 1, min(bcr_days)
    elif bcr_no_date:
        excluded.append((pid, "biochemical recurrence without a date")); continue
    elif other:
        excluded.append((pid, "distant / local recurrence without a BCR record")); continue
    elif last:
        event, days = 0, max(last)
    else:
        excluded.append((pid, "no follow-up time")); continue
    if days <= 0:
        excluded.append((pid, f"time {days} days")); continue
    rows.append({"case_id": pid, "event": event, "follow_up_years": days / 365.25, "n_slides": int(n_slides[pid])})

labels = pd.DataFrame(rows).sort_values("case_id")
args.out.parent.mkdir(parents=True, exist_ok=True)
labels.to_csv(args.out, index=False)
pd.DataFrame(excluded, columns=["case_id", "reason"]).to_csv(args.out.with_name(args.out.stem + "_excluded.csv"), index=False)
missing = sorted(set(n_slides.index) - {c["submitter_id"] for c in cases})
print(f"{len(labels)} patients kept ({labels['event'].sum()} events, {labels['event'].mean():.0%}), "
      f"{len(excluded)} excluded, {len(missing)} with slides but no clinical record")
print(f"follow-up years: median {labels['follow_up_years'].median():.1f}, max {labels['follow_up_years'].max():.1f}; "
      f"time to BCR (events): median {labels.loc[labels.event == 1, 'follow_up_years'].median():.1f}")
for reason, n in pd.Series([r for _, r in excluded]).value_counts().items():
    print(f"  excluded: {n} x {reason}")
print(f"-> {args.out}")
