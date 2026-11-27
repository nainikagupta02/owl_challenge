# per-tile attribution scores
import torch

from owl.models.mil import risk_from_logits


def attention(model, x):
    with torch.no_grad():
        return model(x)[1]


def contribution(model, x):
    with torch.no_grad():
        contrib, _ = model.tile_scores(x)
    return contrib


def contribution_centred(model, x, centre):
    with torch.no_grad():
        contrib, att = model.tile_scores(x)
    return contrib - centre * att


def leave_one_out(model, x):
    if hasattr(model, "members"):
        return torch.stack([leave_one_out(m, x) for m in model.members]).mean(0)
    with torch.no_grad():
        s, r, b = model.parts(x)
        s, r, b = s.double(), r.double(), b.double()
        w = torch.exp(s - s.max()).unsqueeze(-1)
        total, weighted = w.sum(), (w * r).sum(0)
        full = risk_from_logits(b + weighted / total)
        if len(x) == 1:
            return (full - risk_from_logits(b)).float().view(1)
        without = risk_from_logits(b + (weighted - w * r) / (total - w))
        return (full - without).float()


def integrated_gradients(model, x, steps=32):
    baseline = torch.zeros_like(x)
    total = torch.zeros_like(x)
    for alpha in torch.linspace(1.0 / steps, 1.0, steps):
        xi = (baseline + alpha * (x - baseline)).requires_grad_(True)
        risk, _ = model(xi)
        (grad,) = torch.autograd.grad(risk, xi)
        total += grad
    return ((x - baseline) * total / steps).sum(-1).detach()


METHODS = {
    "attention": attention,
    "contribution": contribution,
    "contribution_centred": contribution_centred,
    "leave_one_out": leave_one_out,
    "integrated_gradients": integrated_gradients,
}


def attribute(model, x, method, centre=0.0):
    model.eval()
    if method == "contribution_centred":
        return contribution_centred(model, x, centre).cpu().numpy()
    return METHODS[method](model, x).cpu().numpy()
