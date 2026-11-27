# tests for attributions, heatmaps and the report
import numpy as np
import pytest
import torch

from owl.explain.faithfulness import SEEDS, STEPS, curve_auc, gaps, ranking, removal_curves
from owl.explain.heatmap import encode_uint8, tile_map
from owl.explain.report import summary_text


def _plain(rows):
    return " ".join(l + ": " + x for l, x in rows).replace("**", "")
from owl.models.mil import build_model

CFG = {"hidden_dim": 32, "dropout": 0.0}


@pytest.mark.parametrize("arch", ["abmil", "additive"])
def test_tile_scores_decompose_risk(arch):
    torch.manual_seed(0)
    model = build_model(dict(CFG, arch=arch), 16).eval()
    x = torch.randn(50, 16)
    risk, _ = model(x)
    contrib, _ = model.tile_scores(x)
    bias = model.head.bias.item() if arch == "abmil" else 0.0
    assert torch.isclose(contrib.sum() + bias, risk, atol=1e-5)


def test_faithfulness_beats_random_with_own_scores():
    torch.manual_seed(0)
    model = build_model(dict(CFG, arch="additive"), 16).eval()
    x = torch.randn(200, 16)
    scores = model.tile_scores(x)[0].detach().numpy()
    c = removal_curves(model, x, {"magnitude": ranking(np.abs(scores))})
    assert len(c["random"]) == len(SEEDS) and len(c["ranked"]["magnitude"]) == len(STEPS)
    assert gaps(c, z_sd=1.0)["magnitude"] > 0


def test_curve_auc_matches_notebook_formula():
    assert curve_auc([50, 100], [1.0, 1.0]) == pytest.approx(0.75)
    order = ranking(np.array([0.1, 0.9, 0.9, 0.5]))
    assert list(order[:2]) in ([1, 2], [2, 1]) and list(order[2:]) == [3, 0]


def test_uint8_encoding():
    coords = np.array([[0, 0], [10, 0], [0, 10]])
    grid = tile_map(np.array([-2.0, 0.0, 2.0]), coords, 10, (30, 20))
    enc = encode_uint8(grid)
    assert enc[0, 0] == 1 and enc[0, 1] == 128 and enc[1, 0] == 255
    assert enc[0, 2] == 0


def test_summary_text_uses_only_given_numbers():
    rows = [("crowded glands", 0.6, True), ("stroma A", 0.2, True), ("stroma B", -0.4, True)]
    text = _plain(summary_text(3.25, "high", 81.4, 1200, rows, rfs={5: 0.61, 10: 0.42}, tau=27.8))
    assert "risk of biochemical recurrence is high" in text
    assert "61% chance of no recurrence at 5 years" in text and "42% chance of no recurrence at 10 years" in text
    assert "higher risk than 81% of patients" in text and "1,200 tissue tiles" in text
    assert "3.2" not in text
    assert "crowded glands (75%)" in text and "stroma A (25%)" in text and "stroma B (100%)" in text
    assert text.index("What raised") < text.index("What lowered")


def test_seed_ensemble_contributions_stay_exact():
    from owl.explain.attribution import leave_one_out
    from owl.models.mil import SeedEnsemble, build_model

    torch.manual_seed(0)
    cfg = {"arch": "additive", "hidden_dim": 16, "dropout": 0.0, "loss": "cox", "n_seeds": 3}
    ens = build_model(cfg, 8).eval()
    assert isinstance(ens, SeedEnsemble) and len(ens.members) == 3
    x = torch.randn(30, 8)
    with torch.no_grad():
        risk, _ = ens(x)
        contrib, _ = ens.tile_scores(x)
        member_risks = torch.stack([m(x)[0] for m in ens.members])
    assert torch.allclose(risk, member_risks.mean(), atol=1e-6)
    assert torch.allclose(contrib.sum(), risk, atol=1e-5)
    loo = leave_one_out(ens, x)
    assert loo.shape == (30,)
    assert torch.allclose(loo, torch.stack([leave_one_out(m, x) for m in ens.members]).mean(0))


def test_heatmap_tiff_at_mask_spacing(tmp_path):
    import tifffile

    from owl.explain.heatmap import mask_grid_map, write_pyramid_tiff

    grid = np.array([[0, 200], [50, 128]], dtype=np.uint8)
    mask = np.ones((25, 25), np.uint8)
    mask[0, 0] = 0
    out = mask_grid_map(grid, 100, (400, 400), mask.shape, mask)
    assert out.shape == (25, 25) and out.dtype == np.uint8
    assert out[0, 0] == 0
    assert out[1, 8] == 200 and out[8, 1] == 50 and out[8, 8] == 128
    assert out[1, 20] == 200 and out[20, 20] == 128
    big = np.random.default_rng(0).integers(0, 256, (1100, 900), dtype=np.uint8)
    write_pyramid_tiff(tmp_path / "output.tif", big, mpp=3.88)
    with tifffile.TiffFile(tmp_path / "output.tif") as tif:
        levels = tif.series[0].levels
        assert [lv.shape for lv in levels] == [(1100, 900), (550, 450), (275, 225)][:len(levels)] and len(levels) >= 2
        assert (levels[0].asarray() == big).all()
        x_res = tif.pages[0].tags["XResolution"].value
        assert abs(x_res[0] / x_res[1] - 1e4 / 3.88) < 1


def test_summary_text_low_risk_reads_plainly():
    rows = [("pattern C29", 0.02, False), ("smooth-muscle stroma", -0.2, True), ("lymphocytes", -0.1, True)]
    text = _plain(summary_text(23.2, "low", 13, 30188, rows, rfs={5: 0.95, 10: 0.87}, tau=27.8))
    assert "lower risk than 87% of patients" in text and "30,188" in text
    assert "What lowered the risk: smooth-muscle stroma (67%), lymphocytes (33%)" in text
    assert "What raised the risk, to a much smaller extent: pattern C29 (100%)" in text
    assert text.index("What lowered") < text.index("What raised")
    assert "candidate-new" not in text and "C13" not in text


def test_centred_contribution_sums_to_risk_minus_reference():
    from owl.explain.attribution import attribute
    from owl.models.mil import build_model

    torch.manual_seed(0)
    for n_seeds in (1, 3):
        cfg = {"arch": "additive", "hidden_dim": 16, "dropout": 0.0, "loss": "cox", "n_seeds": n_seeds}
        model = build_model(cfg, 8).eval()
        x = torch.randn(40, 8)
        with torch.no_grad():
            risk = model(x)[0].item()
        c = 0.37
        centred = attribute(model, x, "contribution_centred", centre=c)
        assert np.isclose(centred.sum(), risk - c, atol=1e-5)
        assert np.allclose(attribute(model, x, "contribution_centred", centre=0.0), attribute(model, x, "contribution"))
        assert np.allclose(attribute(model, x, "leave_one_out", centre=c), attribute(model, x, "leave_one_out"))


def test_summary_text_leaves_out_negligible_patterns():
    rows = [("A", 0.94, True), ("B", 0.06, True), ("C", 0.001, True), ("D", -0.5, True)]
    text = _plain(summary_text(22.2, "low", 29, 5037, rows))
    assert "A (94%)" in text and "B (6%)" in text and "C (" not in text


def test_top_tiles_vary_patterns_and_skip_artefacts():
    from owl.explain.concepts import top_tiles

    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, -0.9, -0.8, -0.7, -0.6, 0.0])
    clusters = np.array([13, 1, 1, 1, 2, 4, 4, 4, 5, 6])
    up, down = top_tiles(scores, 3, clusters=clusters, per_cluster=2, exclude={13})
    assert up.tolist() == [1, 2, 4]
    assert down.tolist() == [5, 6, 8]
    up_plain, down_plain = top_tiles(scores, 3)
    assert up_plain.tolist() == [0, 1, 2] and down_plain.tolist() == [5, 6, 7]

def test_summary_text_extras():
    rows = [("stroma", -0.3, True), ("glands", 0.1, True)]
    extras = {"rfs5_without_up": 0.97, "rfs5_without_down": 0.89, "fold_classes": ["low"] * 4 + ["medium"],
              "fold_rfs5": [0.92, 0.95, 0.96, 0.97, 0.93], "quality": [("out-of-focus tissue", 0.02)]}
    text = _plain(summary_text(23.0, "low", 13, 30000, rows, rfs={5: 0.95, 10: 0.87}, tau=27.8, extras=extras))
    assert "Now 95%" in text and "would be 97%" in text and "it would be 89%" in text
    assert "5 models were trained" in text and "4 of them placed this patient in the low risk group" in text
    assert "95% chance of no recurrence at 5 years (5 models: 92\u201397%)" in text and "out-of-focus tissue (2.0% of tiles)" in text


def test_risk_class_follows_predicted_years():
    from owl.eval.calibration import class_from_years, fit_calibration, predict_years, year_cutoffs

    rng = np.random.default_rng(3)
    risk = rng.normal(size=300)
    cal = fit_calibration(risk, rng.uniform(0.5, 15, 300), (rng.random(300) < 0.2).astype(int))
    cut = year_cutoffs(cal)
    yrs = predict_years(np.array([-2.0, 0.0, 2.0]), cal)
    assert [class_from_years(y, cut) for y in yrs] == ["low", "medium", "high"]
    train_cls = [class_from_years(y, cut) for y in predict_years(risk, cal)]
    assert abs(train_cls.count("high") - 100) <= 2


def test_purity_assignment():
    from owl.explain.concepts import assign_with_purity

    c = np.array([[0.0, 0.0], [10.0, 0.0]])
    k1, k2, pur = assign_with_purity(np.array([[0.5, 0.0], [5.1, 0.0], [9.0, 0.0]]), c)
    assert k1.tolist() == [0, 1, 1] and k2.tolist() == [1, 0, 0]
    assert pur[0] > 0.8 and pur[1] < 0.05 and pur[2] > 0.8


def test_top_tiles_skip_negligible_contributions():
    from owl.explain.concepts import top_tiles

    scores = np.array([0.020, 0.010, 0.001, -0.0005, -0.004])
    up, down = top_tiles(scores, 3, min_frac=0.1, floor_abs=0.0005)
    assert up.tolist() == [0, 1] and down.tolist() == [4]
    up, down = top_tiles(np.array([0.02, -0.0003, -0.0002]), 3, min_frac=0.1, floor_abs=0.0005)
    assert down.tolist() == []


def test_what_if_reading_follows_the_case():
    rows = [("stroma", -0.3, True), ("glands", 0.1, True)]
    focal = _plain(summary_text(15.4, "high", 76, 18000, rows, rfs={5: 0.85, 10: 0.61},
                                extras={"rfs5_without_up": 0.93, "rfs5_without_down": 0.83}))
    assert "risk-raising effect is concentrated in a few regions" in focal
    assert "risk-lowering effect is spread over much of the tissue" in focal


def test_what_if_both_spread_reads_once():
    rows = [("stroma", -0.3, True), ("glands", 0.1, True)]
    text = _plain(summary_text(22.0, "low", 29, 5000, rows, rfs={5: 0.94, 10: 0.83},
                               extras={"rfs5_without_up": 0.95, "rfs5_without_down": 0.93, "n_artefact": 1}))
    assert "both the risk-raising and the risk-lowering effects are spread over much of the tissue" in text
    assert "1 tile of empty glass or out-of-focus tissue was left out" in text
