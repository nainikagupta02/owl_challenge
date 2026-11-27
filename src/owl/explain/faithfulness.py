# deletion faithfulness test (as in the organisers' notebook)
import math

import numpy as np
import torch

STEPS = (1, 2, 4, 8, 16, 32, 64)
SEEDS = (33, 79, 98)


def ranking(scores, tie_seed=0):
    perm = np.random.default_rng(tie_seed).permutation(len(scores))
    return perm[np.argsort(-np.asarray(scores)[perm], kind="stable")]


@torch.no_grad()
def removal_risks(model, x, order, steps=STEPS):
    n = len(x)
    ks = [math.ceil(round(p * n / 100, 6)) for p in steps]
    return [model(x[order[k:]])[0].item() if k < n else float("nan") for k in ks]


@torch.no_grad()
def removal_curves(model, x, rankings, steps=STEPS, seeds=SEEDS):
    model.eval()
    n = len(x)
    return {
        "full": model(x)[0].item(),
        "ranked": {name: removal_risks(model, x, order, steps) for name, order in rankings.items()},
        "random": [removal_risks(model, x, np.random.default_rng(s).permutation(n), steps) for s in seeds],
    }


def curve_auc(steps, abs_delta_z):
    x = np.r_[0.0, np.asarray(steps) / 100]
    y = np.r_[0.0, np.asarray(abs_delta_z)]
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2) / (x[-1] - x[0]))


def gaps(curves_years, z_sd, steps=STEPS):
    out = {}
    for name, years in curves_years["ranked"].items():
        dz = np.abs(np.asarray(years) - curves_years["full"]) / z_sd
        rand = np.mean([np.abs(np.asarray(r) - curves_years["full"]) / z_sd for r in curves_years["random"]], axis=0)
        out[name] = curve_auc(steps, dz) - curve_auc(steps, rand)
    return out
