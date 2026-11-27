# manifest of tcga-prad diagnostic slides from the gdc api
import argparse
import json
import urllib.request
from pathlib import Path

API = "https://api.gdc.cancer.gov/files"

p = argparse.ArgumentParser()
p.add_argument("--out", type=Path, required=True)
p.add_argument("--project", default="TCGA-PRAD")
args = p.parse_args()

query = {
    "filters": {"op": "and", "content": [
        {"op": "=", "content": {"field": "cases.project.project_id", "value": args.project}},
        {"op": "=", "content": {"field": "data_format", "value": "SVS"}},
        {"op": "=", "content": {"field": "experimental_strategy", "value": "Diagnostic Slide"}},
        {"op": "=", "content": {"field": "access", "value": "open"}},
    ]},
    "fields": "file_id,file_name,md5sum,file_size,cases.submitter_id,cases.samples.submitter_id",
    "format": "JSON",
    "size": "5000",
}
req = urllib.request.Request(API, data=json.dumps(query).encode(), headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=120) as r:
    hits = json.load(r)["data"]["hits"]

args.out.parent.mkdir(parents=True, exist_ok=True)
with open(args.out, "w") as f:
    f.write("id\tfilename\tmd5\tsize\tcase\tsample\n")
    for h in sorted(hits, key=lambda h: h["file_name"]):
        case = h["cases"][0]
        sample = case.get("samples", [{}])[0].get("submitter_id", "")
        f.write(f"{h['file_id']}\t{h['file_name']}\t{h['md5sum']}\t{h['file_size']}\t{case['submitter_id']}\t{sample}\n")
total = sum(h["file_size"] for h in hits)
patients = {h["cases"][0]["submitter_id"] for h in hits}
print(f"{len(hits)} slides, {len(patients)} patients, {total / 1e9:.1f} GB -> {args.out}")
