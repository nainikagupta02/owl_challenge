# prepares the organisers' faithfulness notebook to run on a cluster
import argparse
import json
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from owl import constants as C
from owl.config import case_files, features_dir, load_paths, slide_ids
from owl.eval.calibration import predict_years
from owl.features.extract import load_h5
from owl.inference import Predictor

HERE = Path(__file__).resolve().parent

p = argparse.ArgumentParser()
p.add_argument("--notebook", type=Path, required=True)
p.add_argument("--model-dir", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--cases", nargs="+", required=True)
p.add_argument("--n-seeds", type=int, default=1, help="random baselines (organisers' default 1, up to 3)")
p.add_argument("--num-workers", type=int, default=8)
args = p.parse_args()

paths = load_paths()
attn = args.out / "attention_outputs"
(attn / "attention").mkdir(parents=True, exist_ok=True)
predictor = Predictor(args.model_dir, num_workers=args.num_workers)

rows = []
for cid in args.cases:
    wsi, mask = case_files(paths, cid)
    with tempfile.TemporaryDirectory() as tmp:
        r = predictor.predict_case(wsi, mask, Path(tmp))
        dest = attn / "attention" / cid
        dest.mkdir(exist_ok=True)
        shutil.copy(next((Path(tmp) / C.HEATMAP_DIR).glob("*.tif")), dest / f"{cid}_patch_attention.tif")
    rows.append({"slide_id": cid, "overall_survival_years": r["years"]})
    print(f"{cid}: {r['years']:.4f} years ({r['n_tiles_encoded']:,} tiles)", flush=True)

bundle = json.loads((args.model_dir / "bundle.json").read_text())
tiling = "1.0" if bundle["tiling"]["target_mpp"] == 1.0 else None
fdir = features_dir(paths, bundle["encoder"]["name"], tiling)
with torch.no_grad():
    for cid in slide_ids(paths):
        if cid in args.cases or not (fdir / f"{cid}.h5").exists():
            continue
        x = torch.from_numpy(load_h5(fdir / f"{cid}.h5")["features"]).float().to(predictor.device)
        years = [predict_years(m(x)[0].item(), cal) for m, cal in zip(predictor.models, predictor.calibrations)]
        rows.append({"slide_id": cid, "overall_survival_years": float(np.mean(years))})
pd.DataFrame(rows).to_csv(attn / "predictions.csv", index=False)
print(f"predictions.csv: {len(rows)} slides ({len(args.cases)} with maps)")

nb = json.loads(args.notebook.read_text())
code = "\n\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")


def sub_once(pattern, repl, text, flags=re.M):
    new, n = re.subn(pattern, lambda m: repl, text, count=1, flags=flags)
    if n != 1:
        raise SystemExit(f"notebook changed? pattern not found: {pattern[:70]}")
    return new


wsi_dir = case_files(paths, args.cases[0])[0].parent
mask_dir = case_files(paths, args.cases[0])[1].parent
settings = {
    "PROJECT_DIR": f'Path("{args.out}")',
    "CASES_DIR": f'Path("{wsi_dir}")',
    "MASK_DIR": f'Path("{mask_dir}")',
    "ATTENTION_OUTPUT_DIR": f'Path("{attn}")',
    "OUTPUT_DIR": f'Path("{args.out / "results_tiff"}")',
    "PERTURBED_MASK_DIR": f'Path("{args.out / "perturbed_masks"}")',
    "INFERENCE_PY": f'Path("{HERE / "inference.py"}")',
    "MODEL_ARGS": repr(["--model-dir", str(args.model_dir), "--wsi-dir", str(args.out / "model_input/slides"),
                        "--mask-dir", str(args.out / "model_input/tissue_masks"),
                        "--output-json", str(args.out / "model_output" / C.YEARS_JSON),
                        "--num-workers", str(args.num_workers)]),
    "MODEL_WSI_DIR": f'Path("{args.out / "model_input/slides"}")',
    "MODEL_MASK_DIR": f'Path("{args.out / "model_input/tissue_masks"}")',
    "MODEL_OUTPUT_JSON": f'Path("{args.out / "model_output" / C.YEARS_JSON}")',
    "MODEL_SCRATCH_DIR": "None",
    "MODEL_NAME": f'"{args.model_dir.name}"',
    "MAX_CASES": "None",
    "N_RANDOM_SEEDS": str(args.n_seeds),
}
for name, value in settings.items():
    code = sub_once(rf"^{name} = .*$", f"{name} = {value}  # set by faithfulness/prepare.py", code)

code = sub_once(r"try:\n    import multiresolutionimageinterface as mir.*?from e\n",
                "mir = None  # ASAP not used: masks are written with tifffile (write_mask below)\n", code, re.S)
code = sub_once(r"^from IPython\.display import Image as DisplayImage, display$",
                "DisplayImage = display = lambda *a, **k: None  # no notebook display when run as a script", code)
code = sub_once(r"^def write_mask\(path, mask, spacing, n_levels, tile_size=512\):.*?(?=^def mask_file_problem)", '''def write_mask(path, mask, spacing, n_levels, tile_size=512, shapes=None):
    """[faithfulness/prepare.py] tifffile instead of ASAP, in the masks' layout: one page per level, each
    level the full mask subsampled by 2**k and cut to the original's level size, 512 px tiles, LZW,
    resolution in px/cm. Written under a temporary name, as the original does."""
    import tifffile

    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.stem}.partial.tif")
    h, w = mask.shape
    sizes = shapes or [(-(-w // 2 ** k), -(-h // 2 ** k)) for k in range(n_levels)]
    with tifffile.TiffWriter(partial, bigtiff=mask.size > 2 ** 31) as tif:
        for k, (lw, lh) in enumerate(sizes[:n_levels]):
            level = np.ascontiguousarray(mask[:: 2 ** k, :: 2 ** k][:lh, :lw])
            r = 1e4 / (spacing * 2 ** k)
            tif.write(level, tile=(tile_size, tile_size), compression="lzw", photometric="minisblack",
                      resolution=(r, r), resolutionunit="CENTIMETER", **({"subfiletype": 1} if k else {}))
    os.replace(partial, path)


''', code, re.S | re.M)
code = sub_once(r"write_mask\(path, expected, spacing, len\(original_shapes\)\)",
                "write_mask(path, expected, spacing, len(original_shapes), shapes=original_shapes)", code)

script = args.out / "run_faithfulness.py"
script.write_text(f"# Generated by faithfulness/prepare.py from {args.notebook.name}; see that file for the changes.\n"
                  f"import sys\nsys.path.insert(0, {str(HERE)!r})  # faithfulness/wholeslidedata.py\n\n{code}\n")
print(f"wrote {script}")
