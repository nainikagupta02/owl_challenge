# tests for survival metrics
import numpy as np
import torch

from owl.eval.calibration import fit_calibration, predict_years, risk_class
from owl.eval.metrics import cindex_from_years, concordance_index
from owl.models.losses import cox_ph_loss


def test_cindex_perfect_and_reversed():
    time = np.array([1.0, 2.0, 3.0, 4.0])
    event = np.array([1, 1, 1, 0])
    assert concordance_index(time, event, -time) == 1.0
    assert concordance_index(time, event, time) == 0.0


def test_cindex_matches_lifelines():
    lifelines = __import__("pytest").importorskip("lifelines.utils")
    rng = np.random.default_rng(0)
    time, event, risk = rng.uniform(0, 10, 200), rng.integers(0, 2, 200), rng.normal(size=200)
    ours = concordance_index(time, event, risk)
    theirs = lifelines.concordance_index(time, -risk, event)
    assert abs(ours - theirs) < 1e-9


def test_predicted_years_preserve_ranking():
    rng = np.random.default_rng(1)
    risk, time, event = rng.normal(size=100), rng.uniform(0.1, 10, 100), rng.integers(0, 2, 100)
    cal = fit_calibration(risk, time, event)
    years = predict_years(risk, cal)
    assert np.all(years > 0) and np.all(years <= cal["tau"])
    assert np.isclose(cindex_from_years(time, event, years), concordance_index(time, event, risk))
    assert risk_class(-10, cal) == "low" and risk_class(10, cal) == "high"


def test_cox_loss_prefers_correct_ordering():
    time = torch.tensor([1.0, 2.0, 3.0, 4.0])
    event = torch.tensor([1.0, 1.0, 1.0, 1.0])
    good = cox_ph_loss(-time, time, event)
    bad = cox_ph_loss(time, time, event)
    assert good < bad


def test_stratified_resamples_keep_event_count():
    from owl.eval.stats import stratified_resamples

    event = np.array([1] * 10 + [0] * 40)
    for idx in stratified_resamples(event, 20, seed=1):
        assert len(idx) == 50 and event[idx].sum() == 10


def test_bootstrap_interval_contains_estimate_and_paired_test():
    from owl.eval.stats import bootstrap_cindex, paired_bootstrap

    rng = np.random.default_rng(0)
    time, event = rng.uniform(0.1, 10, 300), (rng.random(300) < 0.2).astype(int)
    good = -time + rng.normal(0, 2, 300)
    noise = rng.normal(size=300)
    b = bootstrap_cindex(time, event, good, n_boot=300)
    assert b["ci_low"] <= b["c_index"] <= b["ci_high"] and b["c_index"] > 0.6
    r = paired_bootstrap(time, event, good, noise, n_boot=300)
    assert r["delta"] > 0 and r["p"] < 0.05
    same = paired_bootstrap(time, event, good, good, n_boot=100)
    assert same["delta"] == 0 and same["p"] == 1.0


def test_bh_qvalues():
    from owl.eval.stats import bh_qvalues

    q = bh_qvalues([0.01, 0.04, 0.03, 0.2])
    assert np.allclose(q, [0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.2])


def test_cindex_tie_rules():
    time = np.array([1.0, 1.0, 1.0, 2.0])
    event = np.array([1, 1, 0, 0])
    risk = np.array([3.0, 3.0, 1.0, 3.0])
    assert concordance_index(time, event, risk) == 0.75


def test_cindex_matches_scikit_survival():
    sksurv = __import__("pytest").importorskip("sksurv.metrics")
    rng = np.random.default_rng(3)
    for _ in range(20):
        n = 80
        time = rng.integers(1, 15, n).astype(float)
        event = (rng.random(n) < 0.3).astype(int)
        risk = rng.integers(0, 6, n).astype(float)
        if event.sum() == 0:
            continue
        ref = sksurv.concordance_index_censored(event.astype(bool), time, risk)[0]
        assert abs(concordance_index(time, event, risk) - ref) < 1e-12


def test_combine_oof_averages_within_fold_ranks():
    import pandas as pd

    from owl.eval.stats import combine_oof

    idx = ["a", "b", "c", "d"]
    base = pd.DataFrame({"fold": [0, 0, 1, 1], "follow_up_years": [1, 2, 3, 4], "event": [1, 0, 1, 0]}, index=idx)
    x = base.assign(score=[1.0, 0.5, 0.5, 1.0])
    y = base.assign(score=[0.5, 1.0, 0.5, 1.0])
    both = combine_oof([x, y])
    assert both.loc["a", "score"] == both.loc["b", "score"]
    assert both.loc["d", "score"] > both.loc["c", "score"]
    try:
        combine_oof([x, y.assign(fold=[1, 1, 0, 0])])
    except ValueError:
        pass
    else:
        raise AssertionError("different folds should be refused")


def test_survival_matches_rmst_and_is_monotone():
    from owl.eval.calibration import survival

    rng = np.random.default_rng(1)
    time = rng.uniform(0.5, 12, 200)
    event = (rng.random(200) < 0.3).astype(int)
    risk = rng.normal(size=200)
    cal = fit_calibration(risk, time, event)
    t = np.linspace(0, 15, 61)
    s_lo, s_hi = survival(np.array([-1.0, 1.0]), cal, t)
    assert s_lo[0] == 1.0 and np.all(np.diff(s_lo) <= 0) and np.all(s_hi <= s_lo)
    grid = np.array([0.0] + cal["event_times"] + [cal["tau"]])
    s_steps = survival(0.3, cal, grid[:-1])
    assert np.isclose((s_steps * np.diff(grid)).sum(), predict_years(0.3, cal))


def test_fit_cox_recovers_known_effect():
    from owl.eval.cox import fit_cox

    rng = np.random.default_rng(0)
    n = 3000
    x = rng.normal(size=(n, 2))
    true = np.array([0.7, -0.4])
    t_event = rng.exponential(1 / np.exp(x @ true))
    t_cens = rng.exponential(2.0, n)
    time, event = np.minimum(t_event, t_cens), (t_event <= t_cens).astype(int)
    r = fit_cox(x, time, event)
    assert np.allclose(r["coef"], true, atol=0.08)
    assert (r["p"] < 1e-6).all() and (r["hr_low"] < r["hr"]).all() and (r["hr"] < r["hr_high"]).all()
