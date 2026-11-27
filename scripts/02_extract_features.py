# tile features per slide with a frozen encoder
import argparse
import resource
import time
import traceback

import numpy as np
import torch

from owl.config import case_files, features_dir, load_config, load_paths, load_tiling, slide_ids, tiles_dir
from owl.data.wsi import WSI
from owl.features.encoders import load_encoder
from owl.features.extract import extract_slide, save_h5
from owl.runlog import ShardLog, peak_ram_gb

p = argparse.ArgumentParser()
p.add_argument("--encoder", default="virchow2")
p.add_argument("--shard", type=int, default=0)
p.add_argument("--n-shards", type=int, default=1)
p.add_argument("--num-workers", type=int, default=8)
p.add_argument("--cases", nargs="+", help="only these case ids (default: all in the labels file)")
p.add_argument("--tiling", default=None, help="tiling variant, e.g. 1.0 for configs/tiling_1.0.yaml (default: tiling.yaml, 0.5 um/px)")
args = p.parse_args()

paths, tiling = load_paths(), load_tiling(args.tiling)
enc_cfg = load_config(f"encoder/{args.encoder}")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
weights = paths["weights_dir"] / f"{enc_cfg['name']}.pt"
encoder = load_encoder(enc_cfg, weights if weights.exists() else None, device)
out_dir = features_dir(paths, enc_cfg["name"], args.tiling)
failed = []

case_ids = args.cases or slide_ids(paths)
todo = [cid for cid in case_ids[args.shard :: args.n_shards] if not (out_dir / f"{cid}.h5").exists()]
log = ShardLog(out_dir, "extract", args.shard, len(todo))
for cid in todo:
    out = out_dir / f"{cid}.h5"
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    n_tiles = None
    try:
        wsi_path, mask = case_files(paths, cid)
        wsi = WSI(wsi_path, tiling["fallback_mpp"], tiling["reader"])
        grid = None
        tile_file = tiles_dir(paths, args.tiling) / f"{cid}.npz"
        if tile_file.exists():
            t = np.load(tile_file)
            grid = (t["coords"], t["section_ids"], int(t["tile_size_level0"]))
        n_tiles = len(grid[0]) if grid is not None else None
        res = extract_slide(wsi, mask, encoder, enc_cfg, tiling, device, args.num_workers, grid)
        save_h5(res, out)
        n_tiles, status = len(res["coords"]), "ok"
    except Exception as e:
        status = ("out of GPU memory" if isinstance(e, torch.cuda.OutOfMemoryError)
                  else "out of RAM" if isinstance(e, MemoryError) or "killed by signal" in str(e) else "failed")
        failed.append(cid)
        print(f"FAILED {cid}\n{traceback.format_exc()}", flush=True)
        torch.cuda.empty_cache()
    ram = max(peak_ram_gb(), peak_ram_gb(resource.RUSAGE_CHILDREN))
    gpu = torch.cuda.max_memory_reserved() / 2**30 if device.type == "cuda" else None
    log.add(cid, status, time.perf_counter() - t0, n_tiles, ram, gpu)

if failed:
    print(f"{len(failed)} failed: {' '.join(failed)}")
    raise SystemExit(1)
