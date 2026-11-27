# survival losses (event 1 = recurred, 0 = censored)
import numpy as np
import torch
import torch.nn.functional as F


def cox_ph_loss(risk, time, event):
    if event.sum() == 0:
        return risk.sum() * 0.0
    order = torch.argsort(time, descending=True)
    risk, event = risk[order], event[order].float()
    log_cumsum = torch.logcumsumexp(risk, dim=0)
    return -((risk - log_cumsum) * event).sum() / event.sum()


def time_bin_edges(time, event, n_bins):
    event_times = np.asarray(time)[np.asarray(event) == 1]
    return np.quantile(event_times, np.linspace(0, 1, n_bins + 1)[1:-1])


def time_bins(time, edges):
    return np.digitize(np.asarray(time), edges)


def discrete_time_loss(logits, bins, event, alpha=0.0):
    event = event.float().view(-1, 1)
    y = bins.long().view(-1, 1)
    log_surv = torch.cumsum(F.logsigmoid(-logits), dim=1)
    log_surv_before = F.pad(log_surv[:, :-1], (1, 0))
    event_term = -(log_surv_before.gather(1, y) + F.logsigmoid(logits).gather(1, y)) * event
    censored_term = -log_surv.gather(1, y) * (1 - event)
    return ((1 - alpha) * (event_term + censored_term) + alpha * event_term).mean()


LOSSES = {"cox": cox_ph_loss, "discrete": discrete_time_loss}
