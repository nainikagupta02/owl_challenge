# tests for training
import numpy as np
import pandas as pd
import pytest
import torch

from owl.data.splits import make_folds
from owl.explain.attribution import leave_one_out
from owl.features.extract import save_h5
from owl.models.losses import discrete_time_loss, time_bin_edges, time_bins
from owl.models.mil import build_model, risk_from_logits
from owl.train.loop import FeatureBank, event_balanced_windows, train_model


def _labels(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"event": (rng.random(n) < 0.17).astype(int),
                         "follow_up_years": rng.uniform(0.2, 12, n)},
                        index=[f"case_{i:03d}" for i in range(n)])


def test_folds_are_disjoint_and_cover_everything():
    labels = _labels()
    folds = make_folds(labels, n_folds=5, tune_frac=0.2, seed=0)
    all_val = []
    for f in folds:
        parts = [set(f["train"]), set(f["tune"]), set(f["val"])]
        assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])
        assert set().union(*parts) == set(labels.index)
        assert labels.loc[f["tune"], "event"].sum() > 0
        all_val += f["val"]
    assert sorted(all_val) == sorted(labels.index)


def test_event_balanced_windows():
    event = np.array([1] * 17 + [0] * 83)
    windows = event_balanced_windows(event, size=48, rng=np.random.default_rng(0))
    assert sorted(np.concatenate(windows).tolist()) == list(range(100))
    counts = [event[w].sum() for w in windows]
    assert max(counts) - min(counts) <= 1 and min(counts) > 0


@pytest.mark.parametrize("arch", ["abmil", "additive"])
@pytest.mark.parametrize("loss", ["cox", "discrete"])
def test_leave_one_out_matches_removing_each_tile(arch, loss):
    torch.manual_seed(0)
    model = build_model({"arch": arch, "hidden_dim": 16, "dropout": 0.0, "loss": loss, "n_bins": 4}, 8).eval()
    x = torch.randn(30, 8)
    with torch.no_grad():
        full = model(x)[0]
        brute = torch.stack([full - model(torch.cat([x[:i], x[i + 1:]]))[0] for i in range(len(x))])
    assert torch.allclose(leave_one_out(model, x), brute, atol=1e-5)


def test_discrete_time_loss_matches_hand_calculation():
    torch.manual_seed(0)
    logits, bins = torch.randn(6, 4), torch.tensor([0, 1, 3, 2, 0, 3])
    event = torch.tensor([1.0, 0, 1, 0, 0, 1])
    h = torch.sigmoid(logits)
    expected = []
    for i in range(6):
        y = int(bins[i])
        surv_through = torch.prod(1 - h[i, : y + 1])
        surv_before = torch.prod(1 - h[i, :y])
        if event[i]:
            term = -(torch.log(surv_before) + torch.log(h[i, y]))
            expected.append((term, term))
        else:
            expected.append((-torch.log(surv_through), torch.tensor(0.0)))
    alpha = 0.15
    ref = torch.stack([(1 - alpha) * t + alpha * e for t, e in expected]).mean()
    assert torch.isclose(discrete_time_loss(logits, bins, event, alpha), ref, atol=1e-5)


def test_time_bins_use_event_quartiles():
    time = np.array([1, 2, 3, 4, 5, 6, 7, 8, 20, 30.0])
    event = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0])
    edges = time_bin_edges(time, event, 4)
    assert np.allclose(edges, np.quantile(time[:8], [0.25, 0.5, 0.75]))
    assert time_bins([0.5, 4.0, 30.0], edges).tolist() == [0, 1, 3]


def test_discrete_risk_ranks_by_survival():
    early = torch.tensor([3.0, 3.0, 3.0, 3.0])
    late = torch.tensor([-3.0, -3.0, -3.0, -3.0])
    assert risk_from_logits(early) > risk_from_logits(late)


@pytest.mark.parametrize("loss", ["cox", "discrete"])
def test_train_model_runs_and_keeps_best_tune_epoch(tmp_path, loss):
    labels = _labels(60, seed=1)
    rng = np.random.default_rng(0)
    for cid in labels.index:
        n = int(rng.integers(5, 40))
        save_h5({"features": rng.normal(size=(n, 8)).astype(np.float16), "coords": np.zeros((n, 2), np.int64),
                 "section_ids": np.ones(n, np.int64), "attrs": {}}, tmp_path / f"{cid}.h5")
    folds = make_folds(labels, n_folds=3, tune_frac=0.25, seed=0)
    cfg = {"arch": "additive", "hidden_dim": 16, "dropout": 0.0, "max_tiles_train": None, "loss": loss,
           "n_bins": 4, "nll_alpha": 0.15,
           "optimizer": {"lr": 1e-3, "weight_decay": 0.0}, "epochs": 6, "window_size": 16, "lr_schedule": {"step_epochs": 3, "factor": 0.5},
           "early_stopping": {"patience": 2, "min_epochs": 2, "min_delta": 0.0}, "seed": 0}
    bank = FeatureBank(tmp_path, labels.index.tolist())
    logs = []
    model, best = train_model(cfg, bank, labels, folds[0]["train"], folds[0]["tune"], torch.device("cpu"), logs.append)
    assert 0 <= best["epoch"] < 6 and np.isfinite(best["tune_loss"])
    assert any("*" in line for line in logs)


def test_c_index_selection_keeps_highest_tune_c(tmp_path):
    labels = _labels(60, seed=1)
    rng = np.random.default_rng(0)
    for cid in labels.index:
        n = int(rng.integers(5, 40))
        save_h5({"features": rng.normal(size=(n, 8)).astype(np.float16), "coords": np.zeros((n, 2), np.int64),
                 "section_ids": np.ones(n, np.int64), "attrs": {}}, tmp_path / f"{cid}.h5")
    folds = make_folds(labels, n_folds=3, tune_frac=0.25, seed=0)
    cfg = {"arch": "additive", "hidden_dim": 16, "dropout": 0.0, "max_tiles_train": None, "loss": "cox",
           "optimizer": {"lr": 1e-3, "weight_decay": 0.0}, "epochs": 8, "window_size": 16,
           "lr_schedule": {"step_epochs": 3, "factor": 0.5},
           "early_stopping": {"patience": 100, "min_epochs": 8, "min_delta": 0.0, "metric": "c_index"}, "seed": 0}
    logs = []
    _, best = train_model(cfg, FeatureBank(tmp_path, labels.index.tolist()), labels,
                          folds[0]["train"], folds[0]["tune"], torch.device("cpu"), logs.append)
    tune_c = [float(line.split("tune_c ")[1].split()[0]) for line in logs if line.startswith("epoch")]
    assert best["tune_c"] == pytest.approx(max(tune_c), abs=1e-4)
    assert best["epoch"] == int(np.argmax(tune_c))


def test_stratified_cox_keeps_risk_sets_within_cohort():
    from owl.models.losses import cox_ph_loss
    from owl.train.loop import SurvivalObjective

    torch.manual_seed(0)
    risk = torch.randn(10, 1)
    time, event = torch.rand(10) * 5, torch.tensor([1, 0, 1, 1, 0, 1, 0, 0, 1, 0.0])
    strata = torch.tensor([0] * 5 + [1] * 5)
    obj = SurvivalObjective({"loss": "cox"}, _labels(5), [])
    a, b = slice(0, 5), slice(5, 10)
    expected = (cox_ph_loss(risk[a, 0], time[a], event[a]) * 3 + cox_ph_loss(risk[b, 0], time[b], event[b]) * 2) / 5
    assert torch.isclose(obj(risk, time, event, None, strata=strata), expected)
    plain = cox_ph_loss(risk[:, 0], time, event)
    assert torch.isclose(obj(risk, time, event, None, strata=torch.zeros(10, dtype=torch.long)), plain)
    off = SurvivalObjective({"loss": "cox", "stratify_cohort": False}, _labels(5), [])
    assert torch.isclose(off(risk, time, event, None, strata=strata), plain)


def _write_features(path, ids, rng):
    for cid in ids:
        n = int(rng.integers(5, 30))
        save_h5({"features": rng.normal(size=(n, 8)).astype(np.float16), "coords": np.zeros((n, 2), np.int64),
                 "section_ids": np.ones(n, np.int64), "attrs": {}}, path / f"{cid}.h5")


def test_extra_cohort_joins_training_only(tmp_path):
    import json

    from owl.data.labels import load_extra_cohort
    from owl.train.cv import run_cv

    rng = np.random.default_rng(0)
    main = _labels(45, seed=2)
    (tmp_path / "main").mkdir(), (tmp_path / "tcga").mkdir()
    _write_features(tmp_path / "main", main.index, rng)
    pats = [f"TCGA-AA-{i:04d}" for i in range(13)]
    slides = [f"{p}-01Z-00-DX1.x" for p in pats[:12]] + [f"{pats[0]}-01Z-00-DX2.y"]
    _write_features(tmp_path / "tcga", slides, rng)
    ev = (np.arange(13) % 3 == 0).astype(int)
    pd.DataFrame({"case_id": pats, "event": ev, "follow_up_years": rng.uniform(0.2, 4, 13)}).to_csv(
        tmp_path / "tcga.csv", index=False)
    (tmp_path / "slides.txt").write_text("\n".join(slides))
    extra = load_extra_cohort({"labels_csv": tmp_path / "tcga.csv", "slide_list": tmp_path / "slides.txt"},
                              tmp_path / "tcga")
    assert len(extra["labels"]) == 12 and extra["missing"] == [pats[12]] and len(extra["sources"][pats[0]]) == 2

    folds = make_folds(main, n_folds=3, tune_frac=0.25, seed=0)
    cfg = {"arch": "additive", "hidden_dim": 16, "dropout": 0.0, "max_tiles_train": None, "loss": "cox",
           "optimizer": {"lr": 1e-3, "weight_decay": 0.0}, "epochs": 3, "window_size": 16,
           "lr_schedule": {"step_epochs": 3, "factor": 0.5},
           "early_stopping": {"patience": 2, "min_epochs": 2, "min_delta": 0.0}, "seed": 0}
    out = tmp_path / "run"
    run_cv(cfg, main, folds, tmp_path / "main", out, torch.device("cpu"), folds_to_run=[0], extra=extra)
    oof = pd.read_csv(out / "fold0_oof.csv")
    assert set(oof.case_id) == set(folds[0]["val"])
    cal = json.loads((out / "fold0_calibration.json").read_text())
    assert len(cal["train_risks"]) == len(folds[0]["train"]) + len(folds[0]["tune"])
    assert "+ 12 extra-cohort patients in train" in (out / "fold0.log").read_text()
