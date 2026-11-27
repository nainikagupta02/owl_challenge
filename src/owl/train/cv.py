# k-fold training with out-of-fold risks
import json

import numpy as np
import pandas as pd
import torch

from owl.data.splits import save_folds
from owl.eval.calibration import fit_calibration, save_calibration
from owl.eval.metrics import concordance_index
from owl.models.mil import SeedEnsemble
from owl.train.loop import FeatureBank, predict, train_model


def run_cv(cfg, labels, folds, feature_dir, out_dir, device, folds_to_run=None, extra=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    save_folds(folds, out_dir / "folds.json")
    extra_ids, sources = [], {}
    if extra is not None:
        extra_ids, sources = extra["labels"].index.tolist(), extra["sources"]
        labels = pd.concat([labels.assign(stratum=0), extra["labels"][labels.columns.intersection(
            extra["labels"].columns)].assign(stratum=1)])
        with open(out_dir / "extra_train.json", "w") as f:
            json.dump({"case_ids": extra_ids, "n_events": int(extra["labels"]["event"].sum())}, f)
    bank = FeatureBank(feature_dir, labels.index.tolist(), cfg.get("features_in_memory", False), sources)
    for k, fold in enumerate(folds):
        if folds_to_run is not None and k not in folds_to_run:
            continue
        log_file = open(out_dir / f"fold{k}.log", "w")
        log = lambda s: (print(f"[fold {k}] {s}"), log_file.write(s + "\n"), log_file.flush())
        log(f"train {len(fold['train'])}, tune {len(fold['tune'])}, val {len(fold['val'])} cases"
            + (f"; + {len(extra_ids)} extra-cohort patients in train" if extra_ids else ""))
        n_seeds = cfg.get("n_seeds", 1)
        members, bests = [], []
        for j in range(n_seeds):
            if n_seeds > 1:
                log(f"seed {j + 1} of {n_seeds}")
            model, best = train_model(dict(cfg, n_seeds=1, seed=cfg["seed"] + j), bank, labels,
                                      fold["train"] + extra_ids, fold["tune"], device, log)
            members.append(model)
            bests.append(best)
        model = members[0] if n_seeds == 1 else SeedEnsemble(members)
        best = bests[0] if n_seeds == 1 else {
            "epoch": "/".join(str(b["epoch"]) for b in bests),
            "tune_loss": float(np.mean([b["tune_loss"] for b in bests])),
            "tune_c": float(np.mean([b["tune_c"] for b in bests]))}
        torch.save({"state_dict": model.state_dict(), "cfg": cfg, "in_dim": bank.dim}, out_dir / f"fold{k}.pt")

        risk = predict(model, bank, fold["val"], device)
        pd.DataFrame({"case_id": fold["val"], "risk": risk}).to_csv(out_dir / f"fold{k}_oof.csv", index=False)
        va = labels.loc[fold["val"]]
        val_c = concordance_index(va["follow_up_years"], va["event"], risk)

        fit_ids = fold["train"] + fold["tune"]
        fit = labels.loc[fit_ids]
        save_calibration(fit_calibration(predict(model, bank, fit_ids, device), fit["follow_up_years"], fit["event"]),
                         out_dir / f"fold{k}_calibration.json")
        log(f"kept epoch {best['epoch']} (tune loss {best['tune_loss']:.4f}, tune C {best['tune_c']:.4f}); "
            f"val C-index {val_c:.4f}")
        log_file.close()


def summarize_cv(labels, out_dir, suffix=""):
    files = sorted(out_dir.glob(f"fold*_oof{suffix}.csv"))
    oof = pd.concat([pd.read_csv(p, dtype={"case_id": str}) for p in files])
    oof = oof.set_index("case_id").join(labels)
    per_fold = []
    for p in files:
        f = pd.read_csv(p, dtype={"case_id": str}).set_index("case_id").join(labels)
        per_fold.append(concordance_index(f["follow_up_years"], f["event"], f["risk"]))
    summary = {
        "per_fold_c": per_fold,
        "mean_c": float(np.mean(per_fold)),
        "std_c": float(np.std(per_fold)),
        "pooled_oof_c": concordance_index(oof["follow_up_years"], oof["event"], oof["risk"]),
    }
    with open(out_dir / f"cv_summary{suffix}.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary
