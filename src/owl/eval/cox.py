# small cox regression for cohort analyses
import math

import numpy as np


def fit_cox(X, time, event, max_iter=50, tol=1e-9):
    X = np.atleast_2d(np.asarray(X, dtype=float))
    if X.shape[0] != len(time):
        X = X.T
    time, event = np.asarray(time, dtype=float), np.asarray(event, dtype=int)
    order = np.argsort(-time, kind="stable")
    X, time, event = X[order], time[order], event[order]
    n, p = X.shape
    beta = np.zeros(p)
    for _ in range(max_iter):
        eta = X @ beta
        w = np.exp(eta - eta.max())
        s0 = np.cumsum(w)
        s1 = np.cumsum(w[:, None] * X, axis=0)
        s2 = np.cumsum(w[:, None, None] * X[:, :, None] * X[:, None, :], axis=0)
        last = np.searchsorted(-time, -time, side="right") - 1
        s0, s1, s2 = s0[last], s1[last], s2[last]
        ev = event == 1
        mean = s1[ev] / s0[ev, None]
        grad = (X[ev] - mean).sum(0)
        hess = -(s2[ev] / s0[ev, None, None] - mean[:, :, None] * mean[:, None, :]).sum(0)
        step = np.linalg.solve(hess, grad)
        beta = beta - step
        if np.abs(step).max() < tol:
            break
    cov = np.linalg.inv(-hess)
    se = np.sqrt(np.diag(cov))
    z = beta / se
    pval = np.array([math.erfc(abs(v) / math.sqrt(2)) for v in z])
    return {"coef": beta, "se": se, "z": z, "p": pval, "hr": np.exp(beta),
            "hr_low": np.exp(beta - 1.96 * se), "hr_high": np.exp(beta + 1.96 * se)}
