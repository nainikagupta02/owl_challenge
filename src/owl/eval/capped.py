# out-of-fold risks with the time guard applied
import h5py
import pandas as pd
import torch

from owl.features.budget import spread_order
from owl.features.extract import load_h5
from owl.models.mil import build_model


def write_capped_oof(run_dir, feature_dir, max_tiles, device="cpu", log=print):
    suffix = f"_cap{max_tiles}"
    n_capped = 0
    for oof_path in sorted(run_dir.glob("fold*_oof.csv")):
        k = oof_path.name.split("_")[0][4:]
        ckpt = torch.load(run_dir / f"fold{k}.pt", map_location="cpu", weights_only=False)
        model = build_model(ckpt["cfg"], ckpt["in_dim"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval().to(device)
        oof = pd.read_csv(oof_path, dtype={"case_id": str})
        for i, cid in enumerate(oof["case_id"]):
            with h5py.File(feature_dir / f"{cid}.h5", "r") as f:
                n_tiles = f["features"].shape[0]
            if n_tiles <= max_tiles:
                continue
            h5 = load_h5(feature_dir / f"{cid}.h5")
            keep = spread_order(h5["coords"], int(h5["attrs"]["tile_size_level0"]))[:max_tiles]
            x = torch.from_numpy(h5["features"][keep]).float().to(device)
            with torch.no_grad():
                oof.loc[i, "risk"] = model(x)[0].item()
            n_capped += 1
            log(f"fold {k}: {cid} scored on {max_tiles:,} of {len(h5['features']):,} tiles")
        oof.to_csv(run_dir / f"fold{k}_oof{suffix}.csv", index=False)
    log(f"{run_dir.name}: {n_capped} slides capped at {max_tiles:,} tiles")
    return suffix
