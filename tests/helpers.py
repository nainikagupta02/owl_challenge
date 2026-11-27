# shared test fixtures
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

from owl.config import load_config
from owl.eval.calibration import fit_calibration
from owl.models.mil import build_model

DEBUG_ENCODER = {"name": "debug", "hub_id": None, "license": "n/a", "dim": 32, "input_size": 64,
                 "mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25], "batch_size": 16}


def write_debug_bundle(out_dir, n_folds=2):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config("model/abmil_cox")
    rng = np.random.default_rng(0)
    for k in range(n_folds):
        torch.manual_seed(k)
        model = build_model(cfg, DEBUG_ENCODER["dim"])
        torch.save({"state_dict": model.state_dict(), "cfg": cfg, "in_dim": DEBUG_ENCODER["dim"]},
                   out_dir / f"fold{k}.pt")
        cal = fit_calibration(rng.normal(size=50), rng.uniform(0.1, 10, 50), rng.integers(0, 2, 50))
        with open(out_dir / f"fold{k}_calibration.json", "w") as f:
            json.dump(cal, f)
    np.save(out_dir / "centroids.npy", rng.normal(size=(6, DEBUG_ENCODER["dim"])).astype(np.float32))
    names = {str(k): {"name": "unnamed", "known": False, "source": ""} for k in range(6)}
    names["0"] = {"name": "cribriform-like", "known": True, "source": "test"}
    with open(out_dir / "names.json", "w") as f:
        json.dump(names, f)
    tiling = dict(load_config("tiling"), tile_size=64, target_mpp=1.0, fallback_mpp=1.0)
    with open(out_dir / "bundle.json", "w") as f:
        json.dump({"encoder": DEBUG_ENCODER, "tiling": tiling, "explain": load_config("explain"),
                   "folds": list(range(n_folds))}, f, indent=2)


def write_synthetic_case(input_dir, size=1024):
    input_dir = Path(input_dir)
    yy, xx = np.mgrid[:size, :size]
    blob = (yy - size / 2) ** 2 + (xx - size / 2) ** 2 < (size / 3) ** 2
    rgb = np.full((size, size, 3), 245, dtype=np.uint8)
    rng = np.random.default_rng(0)
    rgb[blob] = np.clip(np.array([200, 120, 180]) + rng.normal(0, 20, (blob.sum(), 3)), 0, 255)
    for slug, rel, arr, is_vec in (
        ("prostatectomy-tissue-whole-slide-image", "images/prostatectomy-wsi", rgb, True),
        ("prostatectomy-tissue-mask", "images/prostatectomy-tissue-mask", blob.astype(np.uint8), False),
    ):
        folder = input_dir / rel
        folder.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(sitk.GetImageFromArray(arr, isVector=is_vec), str(folder / "case.mha"))
    sockets = [{"socket": {"slug": s, "relative_path": r}} for s, r in (
        ("prostatectomy-tissue-whole-slide-image", "images/prostatectomy-wsi"),
        ("prostatectomy-tissue-mask", "images/prostatectomy-tissue-mask"))]
    with open(input_dir / "inputs.json", "w") as f:
        json.dump(sockets, f)


def write_synthetic_tif_case(input_dir, size=2048, mpp=0.2425):
    import tifffile

    input_dir = Path(input_dir)
    yy, xx = np.mgrid[:size, :size]
    blob = (yy - size / 2) ** 2 + (xx - size / 2) ** 2 < (size / 3) ** 2
    rgb = np.full((size, size, 3), 245, dtype=np.uint8)
    rng = np.random.default_rng(0)
    rgb[blob] = np.clip(np.array([210, 130, 175]) + rng.normal(0, 15, (blob.sum(), 3)), 0, 255)
    mask = blob[::16, ::16].astype(np.uint8)

    def write(tif, data, r, **kw):
        try:
            tif.write(data, resolution=(r, r), resolutionunit="CENTIMETER", **kw)
        except TypeError:
            tif.write(data, resolution=(r, r, "CENTIMETER"), **kw)

    def pyramid(path, levels, px_per_cm, steps, **opts):
        with tifffile.TiffWriter(path, bigtiff=True) as tif:
            write(tif, levels[0], px_per_cm, subifds=len(levels) - 1, tile=(256, 256), **opts)
            for k, level in enumerate(levels[1:], start=1):
                write(tif, level, px_per_cm / steps ** k, subfiletype=1,
                      tile=(256, 256) if min(level.shape[:2]) >= 256 else None, **opts)

    for rel, name in (("images/prostatectomy-wsi", "case_x.tif"), ("images/prostatectomy-tissue-mask", "case_x_tissue.tif")):
        (input_dir / rel).mkdir(parents=True, exist_ok=True)
    pyramid(input_dir / "images/prostatectomy-wsi/case_x.tif", [rgb, rgb[::4, ::4], rgb[::16, ::16]],
            1e4 / mpp, 4, photometric="rgb", compression="jpeg")
    pyramid(input_dir / "images/prostatectomy-tissue-mask/case_x_tissue.tif", [mask, mask[::2, ::2], mask[::4, ::4]],
            1e4 / (mpp * 16), 2, photometric="minisblack", compression="zlib")
    sockets = [{"socket": {"slug": s, "relative_path": r}} for s, r in (
        ("prostatectomy-tissue-whole-slide-image", "images/prostatectomy-wsi"),
        ("prostatectomy-tissue-mask", "images/prostatectomy-tissue-mask"))]
    with open(input_dir / "inputs.json", "w") as f:
        json.dump(sockets, f)
