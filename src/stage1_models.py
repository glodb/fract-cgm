"""Tiny stage-1 networks and the three uncertainty options (all single forward pass per member, NO MC dropout):
  cutoff   : one MLP, sigmoid score; uncertainty = closeness of the score to the alert threshold
  evidential: one MLP with Dirichlet evidence head (Sensoy et al. 2018, type-II ML loss + KL annealing); u = K / S
  ensemble : M tiny MLPs (M = 3..5); uncertainty = SD of member probabilities
Architecture: in -> 32 -> 16 -> out (about 1.8 k parameters, ~1.8 kB at int8)."""
from __future__ import annotations
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as Fn

HIDDEN = (32, 16)


class TinyMLP(nn.Module):
    def __init__(self, n_in: int, n_out: int, hidden=HIDDEN):
        super().__init__()
        dims = (n_in, *hidden)
        self.hidden = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.out = nn.Linear(dims[-1], n_out)

    def forward(self, x):
        for l in self.hidden:
            x = torch.relu(l(x))
        return self.out(x)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def edl_loss(logits, y, epoch, anneal_epochs=8, lam=0.1):
    """Sensoy et al. 2018 (type-II maximum likelihood) + KL to the uniform Dirichlet on the wrong-class evidence."""
    ev = Fn.softplus(logits); alpha = ev + 1.0; S = alpha.sum(1, keepdim=True)
    Y = Fn.one_hot(y.long(), 2).float()
    nll = (Y * (torch.digamma(S) - torch.digamma(alpha))).sum(1)
    at = Y + (1 - Y) * alpha                                    # remove the evidence of the true class
    S_t = at.sum(1, keepdim=True); K = 2
    kl = (torch.lgamma(S_t.squeeze(1)) - torch.lgamma(torch.tensor(float(K))) - torch.lgamma(at).sum(1)
          + ((at - 1) * (torch.digamma(at) - torch.digamma(S_t))).sum(1))
    return (nll + min(1.0, epoch / anneal_epochs) * lam * kl).mean()


def _batches(n, bs, rng):
    idx = rng.permutation(n)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


def train_one(kind: str, Xtr, ytr, Xva, yva, seed=0, epochs=14, bs=4096, lr=3e-3, patience=3, verbose=False):
    """kind in {'cutoff', 'ensemble_member'} -> 1 logit + BCE ; 'evidential' -> 2 evidence outputs + EDL loss."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    n_out = 2 if kind == "evidential" else 1
    m = TinyMLP(Xtr.shape[1], n_out); opt = torch.optim.Adam(m.parameters(), lr=lr)
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr); Xv, yv = torch.from_numpy(Xva), torch.from_numpy(yva)
    best, best_state, bad = 1e9, None, 0

    def loss_fn(out, y, ep):
        return edl_loss(out, y, ep) if kind == "evidential" else Fn.binary_cross_entropy_with_logits(out.squeeze(1), y)

    for ep in range(epochs):
        m.train()
        for b in _batches(len(Xt), bs, rng):
            opt.zero_grad(); loss_fn(m(Xt[b]), yt[b], ep).backward(); opt.step()
        m.eval()
        with torch.no_grad():
            vl = float(loss_fn(m(Xv), yv, epochs))              # final KL weight for comparable validation loss
        if verbose:
            print(f"    epoch {ep} val loss {vl:.4f}", flush=True)
        if vl < best - 1e-4:
            best, bad = vl, 0; best_state = {k: v.clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    m.load_state_dict(best_state); m.eval()
    return m


@torch.no_grad()
def predict(kind: str, models: list, X: np.ndarray, thr: float | None = None):
    """Returns (p_anomaly, uncertainty) with uncertainty larger = less certain."""
    Xt = torch.from_numpy(X)
    if kind == "evidential":
        alpha = Fn.softplus(models[0](Xt)) + 1.0; S = alpha.sum(1)
        return (alpha[:, 1] / S).numpy(), (2.0 / S).numpy()
    ps = np.stack([torch.sigmoid(m(Xt).squeeze(1)).numpy() for m in models])
    p = ps.mean(0)
    if kind == "ensemble":
        return p, ps.std(0)
    t = 0.5 if thr is None else thr                             # cutoff: closeness to the alert threshold
    return p, 1.0 - np.abs(p - t) / max(t, 1 - t)


def ece(p: np.ndarray, y: np.ndarray, bins=15) -> float:
    edges = np.linspace(0, 1, bins + 1); idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1); e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def auroc(score: np.ndarray, y: np.ndarray) -> float:
    """Rank-based AUROC (y in {0,1}); NaN if one class is missing."""
    y = y.astype(bool)
    if y.all() or (~y).all():
        return float("nan")
    r = np.argsort(np.argsort(score)) + 1.0
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))
