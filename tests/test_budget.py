# tests for the time guard
import time

import numpy as np
import pytest

from owl.explain.heatmap import fill_skipped, tile_map
from owl.features import budget


def _grid_coords(rows, cols, t0=10):
    r, c = np.mgrid[:rows, :cols]
    return np.stack([c.ravel() * t0, r.ravel() * t0], axis=1).astype(np.int64)


def test_spread_order_prefix_covers_all_blocks():
    coords = _grid_coords(64, 64)
    order = budget.spread_order(coords, 10)
    assert sorted(order) == list(range(len(coords)))
    first = coords[order[: len(coords) // 16]] // 10
    blocks = {(int(y) // 4, int(x) // 4) for x, y in first}
    assert len(blocks) == (64 // 4) ** 2


def _fake_pipeline(monkeypatch, n_tiles, seconds_per_tile=0.0):
    coords = _grid_coords(1, n_tiles)
    monkeypatch.setattr(budget, "tile_grid", lambda wsi, mask, cfg: (coords, np.ones(n_tiles, np.int64), 10))

    def fake_extract(wsi, mask, enc, enc_cfg, tiling_cfg, device, num_workers, grid):
        c, s, _ = grid
        time.sleep(seconds_per_tile * len(c))
        return {"features": c[:, :1].astype(np.float32), "coords": c, "section_ids": s, "attrs": {}}

    monkeypatch.setattr(budget, "extract_slide", fake_extract)
    return coords


def test_all_tiles_when_time_allows(monkeypatch):
    coords = _fake_pipeline(monkeypatch, 500)
    res = budget.extract_within_deadline(None, None, None, None, None, None, 0,
                                         deadline=time.monotonic() + 60, pilot=100)
    assert res["attrs"]["n_tiles_encoded"] == res["attrs"]["n_tiles_total"] == 500
    assert sorted(map(tuple, res["coords"])) == sorted(map(tuple, coords))
    assert (res["features"][:, 0] == res["coords"][:, 0]).all()


def test_cap_when_deadline_passed(monkeypatch):
    _fake_pipeline(monkeypatch, 500)
    res = budget.extract_within_deadline(None, None, None, None, None, None, 0,
                                         deadline=time.monotonic() - 1, pilot=100, log=lambda m: None)
    assert res["attrs"]["n_tiles_encoded"] == 100
    assert len(res["all_coords"]) == 500


def test_cap_scales_with_time_left(monkeypatch):
    _fake_pipeline(monkeypatch, 5000, seconds_per_tile=1e-4)
    res = budget.extract_within_deadline(None, None, None, None, None, None, 0,
                                         deadline=time.monotonic() + 0.25, pilot=500, log=lambda m: None)
    assert 500 < res["attrs"]["n_tiles_encoded"] < 5000


def test_fill_skipped_uses_nearest_and_keeps_background():
    all_coords = _grid_coords(3, 3)
    encoded = all_coords[[0, 8]]
    grid = tile_map(np.array([1.0, -1.0]), encoded, 10, (40, 40))
    out = fill_skipped(grid, all_coords, 10)
    assert out[0, 1] == 1.0 and out[2, 1] == -1.0
    assert np.isfinite(out[:3, :3]).all()
    assert np.isnan(out[3]).all() and np.isnan(out[:, 3]).all()


def test_capped_oof_rescores_only_large_slides(tmp_path):
    import pandas as pd
    import torch

    from owl.config import load_config
    from owl.eval.capped import write_capped_oof
    from owl.features.extract import save_h5
    from owl.models.mil import build_model

    rng = np.random.default_rng(0)
    cfg = load_config("model/additive_cox")
    model = build_model(cfg, 8).eval()
    run, feats = tmp_path / "run", tmp_path / "features"
    run.mkdir()
    sizes = {"small": 50, "big": 400}
    for cid, n in sizes.items():
        save_h5({"features": rng.normal(size=(n, 8)).astype(np.float16), "coords": _grid_coords(20, 20)[:n],
                 "section_ids": np.ones(n, np.int64), "attrs": {"tile_size_level0": 10}}, feats / f"{cid}.h5")
    torch.save({"state_dict": model.state_dict(), "cfg": cfg, "in_dim": 8}, run / "fold0.pt")
    pd.DataFrame({"case_id": list(sizes), "risk": [0.123, 0.456]}).to_csv(run / "fold0_oof.csv", index=False)

    suffix = write_capped_oof(run, feats, max_tiles=100, log=lambda m: None)
    capped = pd.read_csv(run / f"fold0_oof{suffix}.csv").set_index("case_id")["risk"]
    assert capped["small"] == 0.123
    from owl.features.extract import load_h5

    x = torch.from_numpy(load_h5(feats / "big.h5")["features"])
    keep = budget.spread_order(_grid_coords(20, 20)[:400], 10)[:100]
    with torch.no_grad():
        expected = model(x[keep].float())[0].item()
    assert capped["big"] == pytest.approx(expected, rel=1e-5)
