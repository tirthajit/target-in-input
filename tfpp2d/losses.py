"""TFPP losses and pretext metrics (2D). Defaults follow the 3D code:
masked-only Charbonnier (eps 1e-3), class-balanced BCE with a per-batch positive weight,
and label-smoothed (0.05) cross-entropy on the perturbed patches only."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def charbonnier_on_mask(pred: torch.Tensor, target: torch.Tensor, pix_mask: torch.Tensor, eps: float = 1e-3):
    """Mean Charbonnier error over pixels where pix_mask (B, 1, H, W) is 1, all channels."""
    r = torch.sqrt((pred.float() - target.float()) ** 2 + eps * eps)
    w = pix_mask.to(r.dtype).expand_as(r)
    return (r * w).sum() / w.sum().clamp_min(1e-6)


def localization_bce(logits: torch.Tensor, sel: torch.Tensor):
    """BCE on (B, P) patch logits, positives weighted by #negatives / #positives in the batch."""
    y = sel.float()
    pos = y.sum()
    pos_weight = ((y.numel() - pos) / pos.clamp_min(1.0)).detach()
    return F.binary_cross_entropy_with_logits(logits.float(), y, pos_weight=pos_weight)


def parameter_ce(logits: torch.Tensor, labels: torch.Tensor, smoothing: float = 0.05):
    """Cross-entropy on (B, P, K) logits over patches whose label is > 0."""
    m = labels > 0
    if not bool(m.any()):
        return logits.float().sum() * 0.0
    return F.cross_entropy(logits[m].float(), labels[m], label_smoothing=smoothing)


@torch.no_grad()
def localization_balanced_acc(logits: torch.Tensor, sel: torch.Tensor):
    pred = logits > 0
    tpr = (pred & sel).sum() / sel.sum().clamp_min(1)
    tnr = (~pred & ~sel).sum() / (~sel).sum().clamp_min(1)
    return 0.5 * (tpr + tnr)


@torch.no_grad()
def parameter_acc(logits: torch.Tensor, labels: torch.Tensor):
    m = labels > 0
    return ((logits.argmax(-1) == labels) & m).sum() / m.sum().clamp_min(1)
