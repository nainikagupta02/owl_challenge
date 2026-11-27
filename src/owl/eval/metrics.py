# survival metrics (higher risk = earlier recurrence)
import numpy as np


def concordance_index(time, event, risk, tied_tol=1e-8):
    time, event, risk = map(np.asarray, (time, event, risk))
    concordant, comparable = 0.0, 0
    for i in np.where(event == 1)[0]:
        others = (time > time[i]) | ((time == time[i]) & (event == 0))
        tied = np.abs(risk[others] - risk[i]) <= tied_tol
        comparable += others.sum()
        concordant += (risk[others][~tied] < risk[i]).sum() + 0.5 * tied.sum()
    return concordant / comparable if comparable else float("nan")


def cindex_from_years(time, event, predicted_years):
    return concordance_index(time, event, -np.asarray(predicted_years))


def kaplan_meier(time, event):
    time, event = np.asarray(time, float), np.asarray(event, int)
    times = np.unique(time[event == 1])
    surv, s = [1.0], 1.0
    for t in times:
        at_risk = (time >= t).sum()
        s *= 1 - ((time == t) & (event == 1)).sum() / at_risk
        surv.append(s)
    return np.concatenate([[0.0], times]), np.array(surv)
