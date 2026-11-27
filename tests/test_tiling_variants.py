# tests for tiling variants
import pytest

from owl.config import (features_dir, load_tiling, run_setup, save_run_setup, tiles_dir)


def test_variant_differs_only_in_magnification():
    base, coarse = load_tiling(), load_tiling("1.0")
    assert base["target_mpp"] == 0.5 and coarse["target_mpp"] == 1.0
    assert {k: v for k, v in base.items() if k != "target_mpp"} == \
           {k: v for k, v in coarse.items() if k != "target_mpp"}


def test_output_folders_are_separate(tmp_path):
    paths = {"work_dir": tmp_path}
    assert tiles_dir(paths) == tmp_path / "tiles"
    assert tiles_dir(paths, "1.0") == tmp_path / "tiles_1.0"
    assert features_dir(paths, "virchow2") == tmp_path / "features" / "virchow2"
    assert features_dir(paths, "virchow2", "1.0") == tmp_path / "features" / "virchow2_1.0"


def test_run_setup_fills_in_and_rejects_mismatch(tmp_path):
    run = tmp_path / "runs" / "r"
    save_run_setup(run, "virchow2", "1.0")
    assert run_setup(run) == ("virchow2", "1.0")
    assert run_setup(run, "virchow2", "1.0") == ("virchow2", "1.0")
    with pytest.raises(SystemExit):
        run_setup(run, tiling="0.5")
    assert run_setup(tmp_path / "runs" / "old") == ("virchow2", None)


def test_mask_fallback_for_slides_without_a_mask(tmp_path):
    from owl.config import case_files

    (tmp_path / "a.svs").touch(), (tmp_path / "b.svs").touch(), (tmp_path / "a_tissue.tif").touch()
    paths = {"wsi_dir": tmp_path, "mask_dir": tmp_path, "mask_fallback": True}
    assert case_files(paths, "a")[1] == tmp_path / "a_tissue.tif"
    assert case_files(paths, "b") == (tmp_path / "b.svs", None)
    paths["mask_fallback"] = None
    assert case_files(paths, "b")[1] == tmp_path / "b_tissue.tif"
