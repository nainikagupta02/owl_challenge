# risk to recurrence-free probabilities, restricted mean survival time and risk class
import json

import numpy as np

from owl.constants import RISK_CLASSES


def fit_calibration(risk, time, event):
    risk, time, event = map(np.asarray, (risk, time, event))
    event_times = np.unique(time[event == 1])
    hazard = []
    for t in event_times:
        d = ((time == t) & (event == 1)).sum()
        hazard.append(d / np.exp(risk[time >= t]).sum())
    return {
        "event_times": event_times.tolist(),
        "baseline_cum_hazard": np.cumsum(hazard).tolist(),
        "tau": float(time.max()),
        "risk_tertiles": np.quantile(risk, [1 / 3, 2 / 3]).tolist(),
        "train_risks": risk.tolist(),
    }


def predict_years(risk, cal):
    t = np.asarray([0.0] + cal["event_times"] + [cal["tau"]])
    h0 = np.asarray([0.0] + cal["baseline_cum_hazard"])
    surv = np.exp(-np.exp(np.atleast_1d(risk))[:, None] * h0[None, :])
    years = (surv * np.diff(t)[None, :]).sum(1)
    return years if np.ndim(risk) else float(years[0])


def survival(risk, cal, times):
    ev = np.asarray(cal["event_times"])
    h0 = np.asarray([0.0] + cal["baseline_cum_hazard"])[np.searchsorted(ev, np.asarray(times), side="right")]
    s = np.exp(-np.exp(np.atleast_1d(risk))[:, None] * h0[None, :])
    return s if np.ndim(risk) else s[0]


def cohort_percentile(risk, cal):
    return 100.0 * float((np.asarray(cal["train_risks"]) < risk).mean())


def year_cutoffs(cal):
    return np.quantile(predict_years(np.asarray(cal["train_risks"]), cal), [1 / 3, 2 / 3])


def class_from_years(years, cutoffs):
    return RISK_CLASSES[2 - int(np.searchsorted(cutoffs, years))]


def risk_class(risk, cal):
    return RISK_CLASSES[int(np.searchsorted(cal["risk_tertiles"], risk))]


def save_calibration(cal, path):
    with open(path, "w") as f:
        json.dump(cal, f, indent=2)


def load_calibration(path):
    with open(path) as f:
        return json.load(f)
