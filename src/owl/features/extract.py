# tiles to features, one file per slide
import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from owl.data.tiling import tile_grid
from owl.features.encoders import gpu_preprocess

CHUNK = 8


class _ChunkDataset(Dataset):

    def __init__(self, wsi, coords, tile_l0, tiling_cfg, num_workers):
        self.coords, self.tile_l0 = coords, tile_l0
        self.path, self.mpp, self.reader = wsi.path, wsi.mpp, wsi.reader
        self._wsi = wsi if num_workers == 0 else None
        self.level = wsi.best_level_for_mpp(tiling_cfg["target_mpp"])
        self.ds = wsi.level_downsamples[self.level]
        self.tile_px = int(round(tile_l0 / self.ds))
        chunk_id = coords // (tile_l0 * CHUNK)
        _, inverse = np.unique(chunk_id, axis=0, return_inverse=True)
        order = np.argsort(inverse.ravel(), kind="stable")
        self.groups = np.split(order, np.flatnonzero(np.diff(inverse.ravel()[order])) + 1)

    def __len__(self):
        return len(self.groups)

    @property
    def wsi(self):
        if self._wsi is None:
            from owl.data.wsi import WSI

            self._wsi = WSI(self.path, fallback_mpp=self.mpp, reader=self.reader)
        return self._wsi

    def __getitem__(self, g):
        idx = self.groups[g]
        c = self.coords[idx]
        x0, y0 = c.min(0)
        x1, y1 = c.max(0) + self.tile_l0
        size = (int(round((x1 - x0) / self.ds)) + 1, int(round((y1 - y0) / self.ds)) + 1)
        region = self.wsi.read_region((int(x0), int(y0)), self.level, size)
        t = self.tile_px
        offsets = np.round((c - (x0, y0)) / self.ds).astype(int)
        tiles = np.stack([region[oy : oy + t, ox : ox + t] for ox, oy in offsets])
        return torch.from_numpy(tiles), torch.from_numpy(idx)


@torch.inference_mode()
def extract_slide(wsi, mask_path, encoder, encoder_cfg, tiling_cfg, device, num_workers=4, grid=None):
    coords, section_ids, tile_l0 = grid if grid is not None else tile_grid(wsi, mask_path, tiling_cfg)
    features = np.zeros((len(coords), encoder_cfg["dim"]), dtype=np.float16)
    if len(coords):
        loader = DataLoader(
            _ChunkDataset(wsi, coords, tile_l0, tiling_cfg, num_workers),
            batch_size=None,
            num_workers=num_workers,
            pin_memory=device.type == "cuda",
            prefetch_factor=4 if num_workers else None,
        )
        buf, buf_idx, n = [], [], 0

        def flush():
            x = gpu_preprocess(torch.cat(buf).to(device, non_blocking=True), encoder_cfg)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                features[torch.cat(buf_idx).numpy()] = encoder(x).float().cpu().numpy()
            buf.clear(), buf_idx.clear()

        for tiles, idx in loader:
            buf.append(tiles), buf_idx.append(idx)
            n += len(idx)
            if n >= encoder_cfg["batch_size"]:
                flush()
                n = 0
        if buf:
            flush()
    return {
        "features": features,
        "coords": coords,
        "section_ids": section_ids,
        "attrs": {
            "tile_size_level0": tile_l0,
            "target_mpp": tiling_cfg["target_mpp"],
            "tile_size": tiling_cfg["tile_size"],
            "encoder": encoder_cfg["name"],
            "wsi_mpp": wsi.mpp,
            "wsi_dimensions": list(wsi.dimensions),
        },
    }


def save_h5(result, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".h5.tmp")
    with h5py.File(tmp, "w") as f:
        for key in ("features", "coords", "section_ids"):
            f.create_dataset(key, data=result[key])
        for k, v in result["attrs"].items():
            f.attrs[k] = v
    tmp.replace(path)


def load_h5(path):
    with h5py.File(path, "r") as f:
        return {
            "features": f["features"][:],
            "coords": f["coords"][:],
            "section_ids": f["section_ids"][:],
            "attrs": dict(f.attrs),
        }
