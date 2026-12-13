"""Segmentation evaluation of a pretrained encoder (Phase 3, MedSegBench).

Two protocols, both with one fixed recipe and no model selection (the last step is reported):
  linear   frozen encoder; a per-token linear layer on the normed tokens of the four tapped depths,
           upsampled bilinearly to the image (how much segmentation the features already hold)
  finetune encoder + a light UNETR-style decoder trained end to end, with layer-wise learning-rate
           decay on the encoder. The decoder takes the final tokens at 1/patch and the tapped
           depths brought up by transposed convolutions to 1/8, 1/4, 1/2 (UNETR's skips), plus two
           convolutions on the image itself at full resolution.
Loss: cross-entropy + soft Dice over the foreground classes. Augmentation (fine-tuning only): random
scale 0.8-1.25, shift up to 10%, rotation up to 15 degrees (affine, nearest for the mask).
Metrics on the test split (and validation, when the set has one): Dice and IoU per foreground class,
pooled over all test pixels, their means, and the mean per-image Dice.
"""
from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .evaluate import _grad_scaler, autocast_ctx


# ------------------------------------------------------------------- decoder
def _gn(c: int) -> nn.GroupNorm:
    return nn.GroupNorm(min(8, c), c)


def conv_block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), _gn(cout), nn.GELU(),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), _gn(cout), nn.GELU())


def up_chain(cin: int, cout: int, k: int) -> nn.Sequential:
    """k transposed convolutions (x2 each), cin -> cout channels."""
    layers, c = [], cin
    for _ in range(k):
        layers += [nn.ConvTranspose2d(c, cout, 2, stride=2), _gn(cout), nn.GELU()]
        c = cout
    return nn.Sequential(*layers)


class UNETRLite(nn.Module):
    """Decoder from ViT tokens to per-pixel logits; patch must be a power of two (>= 2)."""

    def __init__(self, enc, n_cls: int, base: int = 256):
        super().__init__()
        n_up = int(round(math.log2(enc.patch)))
        assert 2 ** n_up == enc.patch and n_up >= 1, f"token size {enc.patch} must be a power of two"
        D, C = enc.dim, enc.in_ch
        self.n_up, self.n_taps = n_up, len(enc.taps)
        w = [max(16, base >> i) for i in range(n_up + 1)]  # widths at 1/patch, ..., 1/1
        self.bottom = nn.Sequential(nn.Conv2d(D, w[0], 1), _gn(w[0]), nn.GELU())
        self.ups = nn.ModuleList([nn.ConvTranspose2d(w[i], w[i + 1], 2, stride=2) for i in range(n_up)])
        # skips: stage i (resolution 1/patch * 2^(i+1)) takes tap -(i+2) brought up i+1 times; the last
        # stage (full resolution) takes the image
        self.skips = nn.ModuleList()
        for i in range(n_up - 1):
            if i + 2 <= self.n_taps:
                self.skips.append(up_chain(D, w[i + 1], i + 1))
            else:
                self.skips.append(None)
        self.img_skip = conv_block(C, w[n_up])
        self.fuse = nn.ModuleList([conv_block(2 * w[i + 1], w[i + 1]) for i in range(n_up)])
        self.head = nn.Conv2d(w[n_up], n_cls, 1)

    def forward(self, enc, x: torch.Tensor) -> torch.Tensor:
        tokens, _, tapped = enc(x, return_taps=True)
        B, N, D = tokens.shape
        g = enc.grid

        def grid(t):
            return t.transpose(1, 2).reshape(B, D, g, g)

        taps = [grid(nrm(h)) for nrm, h in zip(enc.tap_norms, tapped)]
        f = self.bottom(grid(tokens))
        for i in range(self.n_up):
            f = self.ups[i](f)
            if i < self.n_up - 1:
                sk = self.skips[i](taps[-(i + 2)]) if self.skips[i] is not None else torch.zeros_like(f)
            else:
                sk = self.img_skip(x)
            f = self.fuse[i](torch.cat([f, sk], dim=1))
        return self.head(f)


class LinearSeg(nn.Module):
    """Per-token linear layer on the normed tapped tokens (frozen encoder), upsampled bilinearly."""

    def __init__(self, enc, n_cls: int):
        super().__init__()
        self.lin = nn.Linear(enc.dim * len(enc.taps), n_cls)
        self.norm = nn.LayerNorm(enc.dim * len(enc.taps))

    def forward(self, enc, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            _, multi = enc.token_features(x)
        B, N, _ = multi.shape
        g = enc.grid
        logits = self.lin(self.norm(multi.float())).transpose(1, 2).reshape(B, -1, g, g)
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)


# --------------------------------------------------------------- loss, aug
def seg_loss(logits: torch.Tensor, mask: torch.Tensor, n_cls: int, eps: float = 1.0) -> torch.Tensor:
    """Cross-entropy + soft Dice (batch-pooled, foreground classes)."""
    logits = logits.float()
    ce = F.cross_entropy(logits, mask)
    prob = logits.softmax(1)[:, 1:]
    onehot = F.one_hot(mask, n_cls).permute(0, 3, 1, 2)[:, 1:].float()
    inter = (prob * onehot).sum(dim=(0, 2, 3))
    denom = prob.sum(dim=(0, 2, 3)) + onehot.sum(dim=(0, 2, 3))
    dice = (2 * inter + eps) / (denom + eps)
    return ce + (1 - dice).mean()


def seg_augment(x: torch.Tensor, m: torch.Tensor, gen: torch.Generator, flip: bool = False):
    """Random affine (scale, shift, rotation) on images (B, C, H, W) float and masks (B, H, W) long."""
    B, dev = x.shape[0], x.device

    def u(lo, hi):
        return lo + (hi - lo) * torch.rand(B, generator=gen, device=gen.device).to(dev)

    s = torch.exp(u(math.log(0.8), math.log(1.25)))
    a = u(-math.pi / 12, math.pi / 12)
    tx, ty = u(-0.1, 0.1), u(-0.1, 0.1)
    cos, sin = torch.cos(a) / s, torch.sin(a) / s
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    if flip:
        f = torch.rand(B, generator=gen, device=gen.device).to(dev) < 0.5
        theta[:, 0, 0] = torch.where(f, -theta[:, 0, 0], theta[:, 0, 0])
        theta[:, 1, 0] = torch.where(f, -theta[:, 1, 0], theta[:, 1, 0])
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    xa = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    ma = F.grid_sample(m[:, None].float(), grid, mode="nearest", padding_mode="zeros", align_corners=False)
    return xa, ma[:, 0].long()


# ------------------------------------------------------------------- metrics
@torch.no_grad()
def seg_metrics(predict, x_uint8: torch.Tensor, masks: torch.Tensor, data: dict, n_cls: int, bs: int = 16) -> dict:
    inter = torch.zeros(n_cls, dtype=torch.float64, device=x_uint8.device)
    psum, gsum = torch.zeros_like(inter), torch.zeros_like(inter)
    per_image = []
    for i in range(0, x_uint8.shape[0], bs):
        xb = (x_uint8[i : i + bs].float() / 255.0 - data["mean"]) / data["std"]
        pred = predict(xb).argmax(1)
        gt = masks[i : i + bs].long()
        rows = []
        for c in range(1, n_cls):
            p, g = pred == c, gt == c
            ic = (p & g).sum(dim=(1, 2)).double()
            pc, gc = p.sum(dim=(1, 2)).double(), g.sum(dim=(1, 2)).double()
            inter[c] += ic.sum()
            psum[c] += pc.sum()
            gsum[c] += gc.sum()
            present = (pc + gc) > 0
            d = torch.where(present, 2 * ic / (pc + gc).clamp_min(1), torch.full_like(ic, float("nan")))
            rows.append(d)
        if rows:
            per_image.append(torch.stack(rows))  # (n_cls - 1, images in the batch)
    fg = list(range(1, n_cls))
    dice = [float(2 * inter[c] / (psum[c] + gsum[c])) if psum[c] + gsum[c] > 0 else float("nan") for c in fg]
    iou = [float(inter[c] / (psum[c] + gsum[c] - inter[c])) if psum[c] + gsum[c] > 0 else float("nan") for c in fg]
    valid = [d for d in dice if d == d]
    valid_iou = [v for v in iou if v == v]
    # per-image Dice: mean over the foreground classes present in the image's mask or prediction
    per = torch.zeros(0)
    if per_image:
        img_mean = torch.nanmean(torch.cat(per_image, dim=1), dim=0)
        per = img_mean[~torch.isnan(img_mean)]
    n_img = x_uint8.shape[0]
    return {
        "dice": sum(valid) / max(1, len(valid)),
        "miou": sum(valid_iou) / max(1, len(valid_iou)),
        "dice_per_class": dice,
        "iou_per_class": iou,
        "dice_per_image": float(per.mean()) if len(per) else float("nan"),
        "n_images": int(n_img),
    }


# ------------------------------------------------------------------ training
def _subset(n: int, frac, seed: int, device) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(n, generator=g)
    if frac:
        idx = idx[: max(8, int(round(frac * n)))]
    return idx.to(device)


def train_seg(enc, data: dict, mode: str = "finetune", frac=None, steps: int = 4000, bs: int = 16,
              lr: float = 5e-4, layer_decay: float = 0.75, wd: float = 0.05, warmup_frac: float = 0.1,
              seed: int = 0, amp_dtype=None, eval_bs: int = 16) -> dict:
    """Train a segmentation head ('linear': frozen encoder; 'finetune': UNETR-lite end to end) on
    `frac` of the training images (None = all) for a fixed number of steps; report test (and val)."""
    dev = data["xtr"].device
    n_cls = int(data["n_seg"])
    fit = _subset(data["xtr"].shape[0], frac, seed, dev)
    torch.manual_seed(seed)
    model = copy.deepcopy(enc).to(dev)
    if mode == "linear":
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        head = LinearSeg(model, n_cls).to(dev)
        groups = [{"params": list(head.parameters()), "lr_scale": 1.0, "weight_decay": 0.0}]
        augment = False
    else:
        model.train()
        head = UNETRLite(model, n_cls).to(dev)
        depth = len(model.blocks)

        def layer_id(name: str) -> int:
            if name.startswith("embed"):
                return 0
            if name.startswith("blocks."):
                return int(name.split(".")[1]) + 1
            return depth + 1  # final norm, tap norms

        gmap = {}
        for name, p in model.named_parameters():
            lid = layer_id(name)
            grp = gmap.setdefault((lid, p.ndim > 1), {"params": [], "lr_scale": layer_decay ** (depth + 1 - lid),
                                                     "weight_decay": wd if p.ndim > 1 else 0.0})
            grp["params"].append(p)
        for name, p in head.named_parameters():
            grp = gmap.setdefault(("head", p.ndim > 1), {"params": [], "lr_scale": 1.0,
                                                        "weight_decay": wd if p.ndim > 1 else 0.0})
            grp["params"].append(p)
        groups = list(gmap.values())
        augment = True
    opt = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.999))
    for grp in opt.param_groups:
        grp["base_lr"] = lr * grp["lr_scale"]
    warm = max(1, int(warmup_frac * steps))
    scaler = _grad_scaler(amp_dtype is torch.float16)
    g_order = torch.Generator().manual_seed(seed + 1)
    g_aug = torch.Generator(device=dev).manual_seed(seed + 2)
    order, pos = None, 0
    losses = []
    with torch.enable_grad():
        for step in range(steps):
            if order is None or pos + bs > order.numel():
                order = fit[torch.randperm(fit.numel(), generator=g_order).to(dev)]
                pos = 0
            b = order[pos : pos + bs]
            pos += bs
            f = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))
            for grp in opt.param_groups:
                grp["lr"] = grp["base_lr"] * f
            x = data["xtr"][b].float() / 255.0
            m = data["mtr"][b].long()
            if augment:
                x, m = seg_augment(x, m, g_aug, flip=data.get("flip", False))
            x = (x - data["mean"]) / data["std"]
            with autocast_ctx(dev, amp_dtype):
                logits = head(model, x)
            loss = seg_loss(logits, m, n_cls)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if step % 50 == 0 or step == steps - 1:
                losses.append((step, float(loss)))
    model.eval()
    head.eval()

    def predict(xb):
        with autocast_ctx(dev, amp_dtype):
            return head(model, xb).float()

    out = {"mode": mode, "frac": frac, "n_train": int(fit.numel()), "steps": steps, "bs": bs, "lr": lr,
           "loss_curve": losses, "test": seg_metrics(predict, data["xte"], data["mte"], data, n_cls, eval_bs)}
    if data.get("xva") is not None and data.get("mva") is not None:
        out["val"] = seg_metrics(predict, data["xva"], data["mva"], data, n_cls, eval_bs)
    return out
