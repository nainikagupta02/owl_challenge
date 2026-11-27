# slide-level mil models
import torch
from torch import nn


def risk_from_logits(z):
    if z.shape[-1] == 1:
        return z[..., 0]
    survival = torch.cumprod(torch.sigmoid(-z), dim=-1)
    return -survival.sum(-1)


class GatedAttention(nn.Module):
    def __init__(self, dim, hidden_dim, dropout):
        super().__init__()
        self.v = nn.Sequential(nn.Linear(dim, hidden_dim), nn.Tanh(), nn.Dropout(dropout))
        self.u = nn.Sequential(nn.Linear(dim, hidden_dim), nn.Sigmoid(), nn.Dropout(dropout))
        self.w = nn.Linear(hidden_dim, 1)

    def forward(self, h):
        return self.w(self.v(h) * self.u(h)).squeeze(-1)


class _AttentionMIL(nn.Module):

    def parts(self, x):
        raise NotImplementedError

    def logits(self, x):
        s, r, b = self.parts(x)
        a = torch.softmax(s, dim=0)
        return b + (a.unsqueeze(-1) * r).sum(0)

    def forward(self, x):
        s, r, b = self.parts(x)
        a = torch.softmax(s, dim=0)
        return risk_from_logits(b + (a.unsqueeze(-1) * r).sum(0)), a

    def tile_scores(self, x):
        s, r, b = self.parts(x)
        a = torch.softmax(s, dim=0)
        if r.shape[-1] == 1:
            return a * r[:, 0], a
        with torch.enable_grad():
            z = (b + (a.unsqueeze(-1) * r).sum(0)).detach().requires_grad_(True)
            (g,) = torch.autograd.grad(risk_from_logits(z), z)
        return a * (r @ g), a


class ABMIL(_AttentionMIL):

    def __init__(self, in_dim, hidden_dim=256, dropout=0.25, out_dim=1):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        self.attention = GatedAttention(hidden_dim, hidden_dim, dropout)
        self.head = nn.Linear(hidden_dim, out_dim)

    def parts(self, x):
        h = self.embed(x)
        return self.attention(h), h @ self.head.weight.T, self.head.bias


class AdditiveMIL(_AttentionMIL):

    def __init__(self, in_dim, hidden_dim=256, dropout=0.25, out_dim=1):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        self.attention = GatedAttention(hidden_dim, hidden_dim, dropout)
        self.risk = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, out_dim),
        )
        self.out_dim = out_dim

    def parts(self, x):
        h = self.embed(x)
        return self.attention(h), self.risk(h), torch.zeros(self.out_dim, device=x.device)


class SeedEnsemble(nn.Module):

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def logits(self, x):
        return torch.stack([m.logits(x) for m in self.members]).mean(0)

    def forward(self, x):
        a = torch.stack([m(x)[1] for m in self.members]).mean(0)
        return risk_from_logits(self.logits(x)), a

    def tile_scores(self, x):
        contrib, att = zip(*(m.tile_scores(x) for m in self.members))
        return torch.stack(contrib).mean(0), torch.stack(att).mean(0)


ARCHS = {"abmil": ABMIL, "additive": AdditiveMIL}


def output_size(cfg):
    return cfg["n_bins"] if cfg.get("loss", "cox") == "discrete" else 1


def build_model(cfg, in_dim):
    make = lambda: ARCHS[cfg["arch"]](in_dim, cfg["hidden_dim"], cfg["dropout"], output_size(cfg))
    n = cfg.get("n_seeds", 1)
    return make() if n == 1 else SeedEnsemble([make() for _ in range(n)])
