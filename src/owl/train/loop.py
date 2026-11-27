# training of one model with a stratified cox loss
import numpy as np
import torch

from owl.eval.metrics import concordance_index
from owl.features.extract import load_h5
from owl.models.losses import cox_ph_loss, discrete_time_loss, time_bin_edges, time_bins
from owl.models.mil import build_model, risk_from_logits


class FeatureBank:

    def __init__(self, feature_dir, case_ids, in_memory=False, sources=None):
        self.feature_dir, self.in_memory, self.sources = feature_dir, in_memory, sources or {}
        self.data = {cid: self._read(cid) for cid in case_ids} if in_memory else {}
        self.dim = self.get(case_ids[0]).shape[1]

    def _read(self, cid):
        files = self.sources.get(cid) or [self.feature_dir / f"{cid}.h5"]
        return torch.cat([torch.from_numpy(load_h5(f)["features"]) for f in files])

    def get(self, cid, max_tiles=None, rng=None):
        x = self.data[cid] if self.in_memory else self._read(cid)
        if max_tiles and len(x) > max_tiles:
            x = x[rng.choice(len(x), max_tiles, replace=False)]
        return x.float()


def event_balanced_windows(event, size, rng):
    event = np.asarray(event)
    n_windows = max(1, int(np.ceil(len(event) / size)))
    dealt = np.concatenate([rng.permutation(np.flatnonzero(event == 1)),
                            rng.permutation(np.flatnonzero(event == 0))])
    windows = [rng.permutation(dealt[w::n_windows]) for w in range(n_windows)]
    return [windows[i] for i in rng.permutation(n_windows)]


@torch.no_grad()
def predict(model, bank, case_ids, device):
    model.eval()
    return np.array([model(bank.get(c).to(device))[0].item() for c in case_ids])


@torch.no_grad()
def predict_logits(model, bank, case_ids, device):
    model.eval()
    return torch.stack([model.logits(bank.get(c).to(device)).cpu() for c in case_ids])


class SurvivalObjective:

    def __init__(self, cfg, labels, train_ids):
        self.kind, self.labels = cfg["loss"], labels
        self.stratified = cfg.get("stratify_cohort", True)
        self.alpha = cfg.get("nll_alpha", 0.0)
        tr = labels.loc[train_ids]
        self.edges = (time_bin_edges(tr["follow_up_years"], tr["event"], cfg["n_bins"])
                      if self.kind == "discrete" else None)

    def strata(self, case_ids):
        if "stratum" not in self.labels:
            return torch.zeros(len(case_ids), dtype=torch.long)
        return torch.tensor(self.labels.loc[case_ids, "stratum"].values, dtype=torch.long)

    def targets(self, case_ids):
        sub = self.labels.loc[case_ids]
        time = torch.tensor(sub["follow_up_years"].values, dtype=torch.float32)
        event = torch.tensor(sub["event"].values, dtype=torch.float32)
        bins = (torch.tensor(time_bins(sub["follow_up_years"], self.edges)) if self.edges is not None
                else torch.zeros(len(sub), dtype=torch.long))
        return time, event, bins

    def __call__(self, logits, time, event, bins, alpha=None, strata=None):
        if self.kind == "cox":
            if strata is None or not self.stratified or len(torch.unique(strata)) == 1:
                return cox_ph_loss(logits[:, 0], time, event)
            total, n_ev = 0.0, event.sum()
            for s in torch.unique(strata):
                m = strata == s
                if event[m].sum() > 0:
                    total = total + cox_ph_loss(logits[m, 0], time[m], event[m]) * event[m].sum() / n_ev
            return total if torch.is_tensor(total) else logits.sum() * 0.0
        return discrete_time_loss(logits, bins, event, self.alpha if alpha is None else alpha)


def train_model(cfg, bank, labels, train_ids, tune_ids, device, log=print):
    rng = np.random.default_rng(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    model = build_model(cfg, bank.dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), **cfg["optimizer"])
    sched = cfg["lr_schedule"]
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=sched["step_epochs"], gamma=sched["factor"])
    objective = SurvivalObjective(cfg, labels, train_ids)
    stop = cfg["early_stopping"]

    time, event, bins = objective.targets(train_ids)
    strata = objective.strata(train_ids)
    tune_time, tune_event, tune_bins = objective.targets(tune_ids)

    by_c = stop.get("metric", "loss") == "c_index"
    best = {"tune_loss": np.inf, "epoch": -1, "tune_c": -np.inf}
    best_state = None
    for epoch in range(cfg["epochs"]):
        model.train()
        losses = []
        for idx in event_balanced_windows(event.numpy(), cfg["window_size"], rng):
            logits = torch.stack([
                model.logits(bank.get(train_ids[i], cfg["max_tiles_train"], rng).to(device))
                for i in idx
            ])
            loss = objective(logits, time[idx].to(device), event[idx].to(device), bins[idx].to(device),
                             strata=strata[idx].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        scheduler.step()

        tune_logits = predict_logits(model, bank, tune_ids, device)
        with torch.no_grad():
            tune_loss = float(objective(tune_logits, tune_time, tune_event, tune_bins, alpha=0.0))
            tune_risk = risk_from_logits(tune_logits).numpy()
        tune_c = concordance_index(tune_time.numpy(), tune_event.numpy(), tune_risk)
        improved = (tune_c > best["tune_c"] + stop["min_delta"]) if by_c \
            else (tune_loss < best["tune_loss"] - stop["min_delta"])
        log(f"epoch {epoch:3d} lr {opt.param_groups[0]['lr']:.1e} train_loss {np.mean(losses):.4f} "
            f"tune_loss {tune_loss:.4f} tune_c {tune_c:.4f}{'  *' if improved else ''}")
        if improved:
            best = {"tune_loss": tune_loss, "epoch": epoch, "tune_c": tune_c}
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif epoch >= stop["min_epochs"] and epoch - best["epoch"] >= stop["patience"]:
            log(f"early stop: no tune-{'C' if by_c else 'loss'} improvement for {stop['patience']} epochs")
            break

    model.load_state_dict(best_state)
    return model, best
