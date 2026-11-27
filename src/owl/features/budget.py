# time guard that keeps a case within the time limit
import time

import numpy as np

from owl.data.tiling import tile_grid
from owl.features.extract import extract_slide

BAYER4 = np.array([[0, 8, 2, 10],
                   [12, 4, 14, 6],
                   [3, 11, 1, 9],
                   [15, 7, 13, 5]])


def spread_order(coords, tile_l0, seed=0):
    r, c = coords[:, 1] // tile_l0, coords[:, 0] // tile_l0
    phase = BAYER4[r % 4, c % 4]
    tiebreak = np.random.default_rng(seed).random(len(coords))
    return np.lexsort((tiebreak, phase))


def extract_within_deadline(wsi, mask_path, encoder, encoder_cfg, tiling_cfg, device, num_workers,
                            deadline, pilot=4096, log=print):
    coords, sections, tile_l0 = tile_grid(wsi, mask_path, tiling_cfg)
    order = spread_order(coords, tile_l0)

    def encode(idx):
        return extract_slide(wsi, None, encoder, encoder_cfg, tiling_cfg, device, num_workers,
                             grid=(coords[idx], sections[idx], tile_l0))

    t = time.monotonic()
    first = order[:pilot]
    parts = [encode(first)]
    rest = order[pilot:]
    if len(rest):
        rate = len(first) / max(time.monotonic() - t, 1e-6)
        n_more = int(min(len(rest), max(0.0, rate * (deadline - time.monotonic()))))
        if n_more < len(rest):
            log(f"time guard: {rate:.0f} tiles/s, encoding {len(first) + n_more:,} of {len(coords):,} "
                f"tiles (evenly spread sample)")
        if n_more:
            parts.append(encode(rest[:n_more]))

    res = parts[0]
    for key in ("features", "coords", "section_ids"):
        res[key] = np.concatenate([p[key] for p in parts])
    res["all_coords"] = coords
    res["attrs"].update(n_tiles_total=len(coords), n_tiles_encoded=len(res["coords"]))
    return res
