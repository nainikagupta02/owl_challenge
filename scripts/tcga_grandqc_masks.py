# tcga-prad tissue masks from the published grandqc masks
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import tiffslide
from PIL import Image

from owl.explain.heatmap import write_pyramid_tiff

Image.MAX_IMAGE_PIXELS = None
MPP = 1.5
BLUR, ARTEFACTS = 6, (2, 3, 4, 5)

p = argparse.ArgumentParser()
p.add_argument("--grandqc", type=Path, required=True, help="folder with the *.svs_mask.png files")
p.add_argument("--slides", type=Path, required=True, help="folder with the .svs slides")
p.add_argument("--slide-list", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--tol", type=int, default=4, help="size tolerance in mask pixels, plus --rel-tol of the size")
p.add_argument("--rel-tol", type=float, default=5e-4,
               help="relative size tolerance: GrandQC's masks are ~0.02%% larger than slide x mpp / 1.5 "
                    "(scale 5.951 for 0.252 um/px), 4-5 px on slides over ~25k mask px")
p.add_argument("--redo", action="store_true")
p.add_argument("--keep", default="1,6", help="GrandQC classes kept as tissue (1 tissue, 6 out of focus)")
args = p.parse_args()
KEEP = [int(c) for c in args.keep.split(",")]
args.out.mkdir(parents=True, exist_ok=True)


def patient(name):
    return "-".join(name.split("-")[:3])


masks = {}
for f in sorted(args.grandqc.glob("*.svs_mask.png")):
    with Image.open(f) as im:
        masks.setdefault(patient(f.name.replace(".svs_mask.png", "")), []).append((f, im.size))

slides = [s.strip() for s in args.slide_list.read_text().splitlines() if s.strip()]
expected = {}
for s in slides:
    path = args.slides / f"{s}.svs"
    if not path.exists():
        expected[s] = None
        continue
    sl = tiffslide.TiffSlide(path)
    mpp = float(sl.properties.get("tiffslide.mpp-x") or 0)
    w, h = sl.dimensions
    expected[s] = (w * mpp / MPP, h * mpp / MPP) if mpp else None
    sl.close()


def fits(size, exp):
    return exp is not None and all(abs(m - e) <= args.tol + args.rel_tol * e for m, e in zip(size, exp))


rows = []
for s in slides:
    cands = [(f, size) for f, size in masks.get(patient(s), []) if fits(size, expected[s])]
    rivals = [o for o in slides if o != s and patient(o) == patient(s)]
    cands = [(f, size) for f, size in cands if not any(fits(size, expected[o]) for o in rivals)]
    row = {"slide": s, "mask": "", "status": "", "tissue_share": np.nan, "blur_share": np.nan,
           "artefact_share": np.nan}
    if expected[s] is None:
        row["status"] = "slide missing or no resolution"
    elif not masks.get(patient(s)):
        row["status"] = "no GrandQC mask for patient"
    elif len(cands) != 1:
        row["status"] = "no size match" if not cands else "ambiguous"
    else:
        f = cands[0][0]
        out = args.out / f"{s}_tissue.tif"
        a = np.asarray(Image.open(f))
        processed = (a > 0) & (a != 7)
        row.update(mask=f.name, status="matched",
                   tissue_share=float(np.isin(a, KEEP).sum() / max(processed.sum(), 1)),
                   blur_share=float((a == BLUR).sum() / max(processed.sum(), 1)),
                   artefact_share=float(np.isin(a, ARTEFACTS).sum() / max(processed.sum(), 1)))
        if args.redo or not out.exists():
            write_pyramid_tiff(out, np.isin(a, KEEP).astype(np.uint8), MPP)
    rows.append(row)
    print(f"{s[:23]}  {row['status']}  {row['mask']}", flush=True)

df = pd.DataFrame(rows)
df.to_csv(args.out / "grandqc_matches.csv", index=False)
print("\n" + df["status"].value_counts().to_string())
m = df[df.status == "matched"]
if len(m):
    print(f"matched slides: kept {m.tissue_share.median():.0%} of the processed area (median); out of focus "
          f"{m.blur_share.median():.1%} (median), over half the tissue on {(m.blur_share > 0.5).sum()} slides; other "
          f"artefacts {m.artefact_share.median():.1%} (median), max {m.artefact_share.max():.0%} "
          f"({m.loc[m.artefact_share.idxmax(), 'slide'][:23]})")
