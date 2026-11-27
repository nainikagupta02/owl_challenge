# tile grids per slide from the tissue mask
import argparse
import multiprocessing as mp
import time
import traceback

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from owl.config import case_files, load_paths, load_tiling, slide_ids, tiles_dir
from owl.data.tiling import tile_grid_details
from owl.data.tissue import read_mask
from owl.data.wsi import WSI
from owl.runlog import ShardLog, peak_ram_gb

p = argparse.ArgumentParser()
p.add_argument("--shard", type=int, default=0)
p.add_argument("--n-shards", type=int, default=1)
p.add_argument("--cases", nargs="+", help="only these case ids (default: all in the labels file)")
p.add_argument("--qc", action="store_true", help="also save QC pictures per slide")
p.add_argument("--qc-tiles", type=int, default=16, help="number of sample tiles in <case>_tiles.png")
p.add_argument("--redo", action="store_true", help="recompute and overwrite existing tile files")
p.add_argument("--tiling", default=None, help="tiling variant, e.g. 1.0 for configs/tiling_1.0.yaml (default: tiling.yaml, 0.5 um/px)")
p.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE",
               help="override configs/tiling.yaml values for this run; tile files are not written")


SECTION_COLOURS = [0, 1, 2, 4, 5, 8, 9, 7]


def save_qc(cid, wsi, mask_path, d, cfg, out_dir, n_tiles):
    coords, sections, tile_l0, dropped = d["coords"], d["section_ids"], d["tile_l0"], d["dropped"]
    thumb, scale = wsi.thumbnail(1536)
    th, tw = thumb.shape[:2]
    w, h = wsi.dimensions
    gw, gh = w // tile_l0, h // tile_l0

    grid = np.zeros((gh, gw), dtype=np.int64)
    grid[coords[:, 1] // tile_l0, coords[:, 0] // tile_l0] = sections
    xs = (np.arange(gw) + 0.5) * tile_l0 / scale
    ys = (np.arange(gh) + 0.5) * tile_l0 / scale

    fig, axes = plt.subplots(1, 2, figsize=(16, 8 * th / tw), layout="constrained")
    axes[0].imshow(thumb)
    axes[0].set_title("original")
    axes[1].imshow(thumb)
    if mask_path is not None:
        mask = read_mask(mask_path, (th, tw))
        axes[1].contour(mask, levels=[0.5], colors="black", linewidths=0.5)
    for k in np.unique(sections):
        axes[1].contour(xs, ys, (grid == k).astype(float), levels=[0.5],
                        colors=[plt.cm.tab10(SECTION_COLOURS[(k - 1) % len(SECTION_COLOURS)])], linewidths=1.2)
    if len(dropped):
        gone = np.zeros((gh, gw))
        gone[dropped[:, 1] // tile_l0, dropped[:, 0] // tile_l0] = 1
        axes[1].contour(xs, ys, gone, levels=[0.5], colors="red", linewidths=1.2)
    axes[1].set_title("kept tiles: colour per section | dropped as grey: red | mask: black")
    for ax in axes:
        ax.set_xlim(0, tw), ax.set_ylim(th, 0), ax.axis("off")
    sat = ", ".join(f"s{k} {v:.2f}" + ("*" if v < cfg.get("min_section_saturation", 0) else "")
                    for k, v in d["section_sat"].items())
    fig.suptitle(f"{cid}: {len(coords)} tiles kept, {len(dropped)} dropped as grey, "
                 f"{len(coords) * (tile_l0 * wsi.mpp / 1000) ** 2:.0f} mm2\n"
                 f"median saturation per section (* = dropped, threshold "
                 f"{cfg.get('min_section_saturation', 0)}): {sat or 'filter off'}")
    fig.savefig(out_dir / f"{cid}_qc.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    if len(coords) == 0:
        return
    pick = np.random.default_rng(0).choice(len(coords), min(n_tiles, len(coords)), replace=False)
    cols = int(np.ceil(np.sqrt(len(pick))))
    rows = int(np.ceil(len(pick) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.2 * cols, 2.4 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), pick):
        ax.imshow(wsi.read_tile(tuple(coords[i]), cfg["target_mpp"], cfg["tile_size"]))
        ax.set_title(f"s{sections[i]} ({coords[i, 0]}, {coords[i, 1]})", fontsize=7)
    fig.suptitle(f"{cid}: {len(pick)} random tiles, {cfg['tile_size']} px at {cfg['target_mpp']} um/px")
    fig.savefig(out_dir / f"{cid}_tiles.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

def tile_slide(cid, paths, cfg, args, out_dir, conn):
    tile_file = out_dir / f"{cid}.npz"
    try:
        wsi_path, mask = case_files(paths, cid)
        wsi = WSI(wsi_path, cfg["fallback_mpp"], cfg["reader"])
        d = tile_grid_details(wsi, mask, cfg)
        if not args.set and (args.redo or not tile_file.exists()):
            tmp = out_dir / f"{cid}.tmp.npz"
            np.savez(tmp, coords=d["coords"], section_ids=d["section_ids"], tile_size_level0=d["tile_l0"])
            tmp.replace(tile_file)
        elif tile_file.exists() and len(np.load(tile_file)["coords"]) != len(d["coords"]):
            print(f"WARNING {cid}: saved tile file differs from current settings; rerun with --redo")
        if len(d["dropped"]):
            print(f"{cid}: {len(d['dropped'])} tiles dropped as grey", flush=True)
        if args.qc:
            save_qc(cid, wsi, mask, d, cfg, out_dir, args.qc_tiles)
        conn.send(("ok", len(d["coords"]), peak_ram_gb()))
    except Exception:
        print(f"FAILED {cid}\n{traceback.format_exc()}", flush=True)
        conn.send(("failed", None, peak_ram_gb()))


def main():
    args = p.parse_args()
    paths, cfg = load_paths(), load_tiling(args.tiling)
    for kv in args.set:
        key, value = kv.split("=", 1)
        if key not in cfg:
            raise SystemExit(f"--set: unknown setting {key!r}; known: {', '.join(cfg)}")
        cfg[key] = type(cfg[key])(value)
        print(f"override {key} = {cfg[key]}")
    out_dir = tiles_dir(paths, args.tiling)
    out_dir.mkdir(parents=True, exist_ok=True)

    case_ids = args.cases or slide_ids(paths)
    todo = [cid for cid in case_ids[args.shard :: args.n_shards]
            if args.qc or args.redo or args.set or not (out_dir / f"{cid}.npz").exists()]
    log = ShardLog(out_dir, "tile", args.shard, len(todo))
    ctx = mp.get_context("spawn")
    failed = []
    for cid in todo:
        t = time.perf_counter()
        recv, send = ctx.Pipe(duplex=False)
        proc = ctx.Process(target=tile_slide, args=(cid, paths, cfg, args, out_dir, send))
        proc.start()
        send.close()
        proc.join()
        try:
            status, n_tiles, ram = recv.recv()
        except EOFError:
            status = (f"killed (exit code {proc.exitcode}, likely out of memory)" if proc.exitcode in (-9, -11)
                      else f"crashed (exit code {proc.exitcode})")
            n_tiles, ram = None, None
        log.add(cid, status, time.perf_counter() - t, n_tiles, ram)
        if status != "ok":
            failed.append(cid)
    if failed:
        print(f"{len(failed)} failed: {' '.join(failed)}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
