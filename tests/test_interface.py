# end-to-end test of the grand challenge interface
import json
from pathlib import Path

import pytest
import SimpleITK as sitk

from helpers import write_debug_bundle, write_synthetic_case, write_synthetic_tif_case
from owl import constants as C
from owl.inference import Predictor, run

SAMPLE = Path(__file__).resolve().parents[1] / "submission" / "test" / "input" / "interf0"


@pytest.fixture(scope="module")
def predictor(tmp_path_factory):
    model_dir = tmp_path_factory.mktemp("model")
    write_debug_bundle(model_dir)
    return Predictor(model_dir)


def _check_outputs(out):
    years = json.loads((out / C.YEARS_JSON).read_text())
    assert isinstance(years, float) and years > 0
    assert json.loads((out / C.RISK_CLASS_JSON).read_text()) in C.RISK_CLASSES
    assert (out / C.REPORT_PDF).read_bytes()[:4] == b"%PDF"
    _read_heatmap(out)


def _read_heatmap(out):
    import tifffile

    (path,) = list((out / C.HEATMAP_DIR).glob("*.tif"))
    with tifffile.TiffFile(path) as tif:
        levels = tif.series[0].levels
        assert len(levels) >= 1 and levels[0].dtype.name == "uint8"
        return levels[0].asarray()


def test_official_placeholder_sample(predictor, tmp_path):
    run(predictor, SAMPLE, tmp_path)
    _check_outputs(tmp_path)


def test_synthetic_slide(predictor, tmp_path):
    write_synthetic_case(tmp_path / "input")
    run(predictor, tmp_path / "input", tmp_path / "output")
    _check_outputs(tmp_path / "output")
    heatmap = _read_heatmap(tmp_path / "output")
    assert heatmap.dtype.name == "uint8"
    assert (heatmap > 0).any(), "expected tissue pixels in the heatmap"


def test_tif_inputs_like_grand_challenge(predictor, tmp_path):
    pytest.importorskip("tiffslide")
    write_synthetic_tif_case(tmp_path / "input")
    result = run(predictor, tmp_path / "input", tmp_path / "output")
    _check_outputs(tmp_path / "output")
    heatmap = _read_heatmap(tmp_path / "output")
    assert (heatmap > 0).sum() > 10, "expected tissue tiles from the TIFF slide"
    import tifffile

    (mask,) = list((tmp_path / "input" / "images" / "prostatectomy-tissue-mask").glob("*.tif"))
    assert heatmap.shape == tifffile.TiffFile(mask).series[0].levels[0].shape[:2], "map must be at the mask's spacing"
    assert result["risk_class"] in C.RISK_CLASSES
