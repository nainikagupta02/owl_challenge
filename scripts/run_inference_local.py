# runs the container's inference code on local slides
import argparse
import json
import tempfile
import time
from pathlib import Path

import torch

from owl import constants as C
from owl.config import case_files, load_paths
from owl.inference import Predictor, run

p = argparse.ArgumentParser()
p.add_argument("--model-dir", type=Path, required=True, help="folder built by 06_package_model.py")
p.add_argument("--cases", nargs="+", required=True)
p.add_argument("--num-workers", type=int, default=0, help="tile-reading processes (container default 0)")
p.add_argument("--budget-min", type=float, default=45.0,
               help="time guard per case (container default 45); set low, e.g. 5, to see it cap a slide")
args = p.parse_args()

paths = load_paths()
t0 = time.perf_counter()
predictor = Predictor(args.model_dir, num_workers=args.num_workers, budget_min=args.budget_min)
print(f"model loaded in {time.perf_counter() - t0:.1f}s on {predictor.device}")

for cid in args.cases:
    wsi, mask = case_files(paths, cid)
    out_dir = paths["work_dir"] / "inference_local" / cid
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        inp = Path(tmp)
        sockets = []
        for slug, rel, src in ((C.WSI_SLUG, "images/prostatectomy-wsi", wsi),
                               (C.MASK_SLUG, "images/prostatectomy-tissue-mask", mask)):
            (inp / rel).mkdir(parents=True)
            (inp / rel / src.name).symlink_to(src)
            sockets.append({"socket": {"slug": slug, "relative_path": rel}})
        (inp / "inputs.json").write_text(json.dumps(sockets))

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        result = run(predictor, inp, out_dir)
        took = time.perf_counter() - t
    peak = f", peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB" if torch.cuda.is_available() else ""
    tiles = f"{result['n_tiles_encoded']:,} of {result['n_tiles_total']:,} tiles"
    print(f"{cid}: {result['years']:.2f} years, risk class {result['risk_class']}, {tiles}, "
          f"{took / 60:.1f} min{peak} -> {out_dir}")
