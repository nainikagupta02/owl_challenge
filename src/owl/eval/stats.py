# bootstrap intervals, paired comparisons and bh q-values
import numpy as np
import pandas as pd

from owl.eval.metrics import concordance_index


def stratified_resamples(event, n_boot, seed=0):
    event = np.asarray(event)
    rng = np.random.default_rng(seed)
    ev, ce = np.flatnonzero(event == 1), np.flatnonzero(event == 0)
    for _ in range(n_boot):
        yield np.concatenate([rng.choice(ev, len(ev)), rng.choice(ce, len(ce))])


def bootstrap_cindex(time, event, risk, n_boot=4000, seed=0, level=0.95):
    time, event, risk = map(np.asarray, (time, event, risk))
    boots = [concordance_index(time[i], event[i], risk[i]) for i in stratified_resamples(event, n_boot, seed)]
    lo, hi = np.nanpercentile(boots, [50 * (1 - level), 50 * (1 + level)])
    return {"c_index": concordance_index(time, event, risk), "ci_low": lo, "ci_high": hi, "n": len(time),
            "n_events": int(event.sum())}


def paired_bootstrap(time, event, risk_a, risk_b, n_boot=4000, seed=0, level=0.95):
    time, event, risk_a, risk_b = map(np.asarray, (time, event, risk_a, risk_b))
    deltas = np.array([concordance_index(time[i], event[i], risk_a[i]) - concordance_index(time[i], event[i], risk_b[i])
                       for i in stratified_resamples(event, n_boot, seed)])
    deltas = deltas[np.isfinite(deltas)]
    lo, hi = np.percentile(deltas, [50 * (1 - level), 50 * (1 + level)])
    p = min(1.0, 2 * min((deltas <= 0).mean(), (deltas >= 0).mean()))
    delta = concordance_index(time, event, risk_a) - concordance_index(time, event, risk_b)
    return {"delta": delta, "ci_low": lo, "ci_high": hi, "p": p}


def bh_qvalues(p):
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    scaled = p[order] * m / np.arange(1, m + 1)
    q_sorted = np.minimum.accumulate(scaled[::-1])[::-1]
    q = np.empty(m)
    q[order] = np.minimum(q_sorted, 1.0)
    return q


def pooled_oof(run_dir, labels, suffix=""):
    parts = []
    for path in sorted(run_dir.glob(f"fold*_oof{suffix}.csv")):
        f = pd.read_csv(path, dtype={"case_id": str})
        f["score"] = f["risk"].rank(pct=True)
        f["fold"] = int(path.name.split("_")[0][4:])
        parts.append(f)
    return pd.concat(parts).set_index("case_id").join(labels[["follow_up_years", "event"]])


def combine_oof(oofs):
    first = oofs[0]
    if any(not o["fold"].equals(first["fold"].reindex(o.index)) for o in oofs[1:]):
        raise ValueError("runs to combine must use the same folds")
    mean = sum(o["score"].reindex(first.index) for o in oofs) / len(oofs)
    out = first[["fold", "follow_up_years", "event"]].assign(score=mean)
    out["score"] = out.groupby("fold")["score"].rank(pct=True)
    return out
