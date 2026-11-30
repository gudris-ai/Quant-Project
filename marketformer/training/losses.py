from __future__ import annotations

import torch


def pinball(q_pred: torch.Tensor, y: torch.Tensor, levels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """q_pred [..., Q], y [...], mask [...] -> mean pinball loss over valid entries."""
    diff = y[..., None] - q_pred
    loss = torch.maximum(levels * diff, (levels - 1) * diff).mean(-1)
    return loss[mask].mean() if mask.any() else q_pred.sum() * 0


def masked_corr(x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, dim: int = -1, eps: float = 1e-8):
    """Pearson correlation along ``dim`` using only masked-in entries. Returns corr and number of valid."""
    m = mask.float()
    n = m.sum(dim, keepdim=True).clamp(min=1)
    xm = (x * m).sum(dim, keepdim=True) / n
    ym = (y * m).sum(dim, keepdim=True) / n
    xc, yc = (x - xm) * m, (y - ym) * m
    cov = (xc * yc).sum(dim)
    return cov / ((xc.pow(2).sum(dim) * yc.pow(2).sum(dim)).sqrt() + eps), n.squeeze(dim)


def ic_loss(score: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, min_n: int = 10) -> torch.Tensor:
    """1 - cross-sectional correlation, averaged over (date, horizon). score/y/mask: [G, N, H]."""
    c, n = masked_corr(score.transpose(1, 2), y.transpose(1, 2), mask.transpose(1, 2))
    ok = n >= min_n
    return (1 - c[ok]).mean() if ok.any() else score.sum() * 0


def listnet_loss(score: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, temp: float = 1.0) -> torch.Tensor:
    """ListNet top-one cross entropy between softmax(y) and softmax(score) per (date, horizon)."""
    neg = torch.finfo(score.dtype).min / 4
    s = score.masked_fill(~mask, neg).transpose(1, 2)
    t = (y / temp).masked_fill(~mask, neg).transpose(1, 2)
    p_true = torch.softmax(t, -1)
    logp = torch.log_softmax(s, -1)
    valid = mask.transpose(1, 2).any(-1)
    loss = -(p_true * logp.masked_fill(~mask.transpose(1, 2), 0)).sum(-1)
    return loss[valid].mean() if valid.any() else score.sum() * 0


class SupervisedLoss:
    def __init__(self, levels, horizon_weights, ic_weight: float = 1.0, listnet_weight: float = 0.0,
                 quantile_weight: float = 1.0):
        self.levels = torch.tensor(levels, dtype=torch.float32)
        self.hw = torch.tensor(horizon_weights, dtype=torch.float32)
        self.ic_w, self.ln_w, self.q_w = ic_weight, listnet_weight, quantile_weight

    def __call__(self, out: dict, y: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, dict]:
        lv = self.levels.to(y.device)
        parts = {}
        total = y.new_zeros(())
        for h in range(y.shape[-1]):
            w = float(self.hw[h])
            if w == 0:
                continue
            yh, mh = y[..., h], mask[..., h]
            lq = pinball(out["quantiles"][..., h, :], yh, lv, mh)
            li = ic_loss(out["score"][..., h : h + 1], yh[..., None], mh[..., None])
            l = self.q_w * lq + self.ic_w * li
            if self.ln_w:
                l = l + self.ln_w * listnet_loss(out["score"][..., h : h + 1], yh[..., None], mh[..., None])
            parts[f"q{h}"], parts[f"ic{h}"] = float(lq.detach()), float(li.detach())
            total = total + w * l
        return total, parts
