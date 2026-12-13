"""Encoder evaluation.

Frozen probes: k-NN and linear probes (full, 10% and 1% of labels) on two feature sets,
'final' (mean of the last-layer tokens) and 'multi' (the pooled multi-depth vector the TFPP
heads read); layer-wise probes; a blob probe that asks, per grid cell, whether a small blob
was inserted (local detail, a stand-in for small lesions).
Fine-tuning: end-to-end with layer-wise learning-rate decay, a fixed recipe and no model selection.
"""
from __future__ import annotations

import contextlib
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import augment


def autocast_ctx(device: torch.device, amp_dtype):
    if amp_dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=amp_dtype)


@torch.no_grad()
def extract_features(enc, x_uint8, mean, std, amp_dtype=None, bs: int = 1024):
    was_training = enc.training
    enc.eval()
    final, multi = [], []
    for i in range(0, x_uint8.shape[0], bs):
        xb = (x_uint8[i : i + bs].float() / 255.0 - mean) / std
        with autocast_ctx(xb.device, amp_dtype):
            f, z = enc.features(xb)
        final.append(f.float())
        multi.append(z.float())
    enc.train(was_training)
    return torch.cat(final), torch.cat(multi)


@torch.no_grad()
def knn_accuracy(ftr, ytr, fte, yte, n_cls: int, k: int = 20, T: float = 0.07, chunk: int = 1000) -> float:
    """Weighted k-NN on cosine similarity (InstDisc / DINO protocol)."""
    ftr, fte = F.normalize(ftr, dim=1), F.normalize(fte, dim=1)
    k = min(k, ftr.shape[0])
    correct = 0
    for i in range(0, fte.shape[0], chunk):
        sim = fte[i : i + chunk] @ ftr.T
        v, idx = sim.topk(k, dim=1)
        w = (v / T).exp()
        votes = torch.zeros(sim.shape[0], n_cls, device=sim.device).scatter_add_(1, ytr[idx], w)
        correct += (votes.argmax(1) == yte[i : i + chunk]).sum().item()
    return correct / fte.shape[0]


def _fit_linear(X, y, n_cls, lr, epochs, bs, seed):
    with torch.enable_grad():
        lin = nn.Linear(X.shape[1], n_cls).to(X.device)
        opt = torch.optim.SGD(lin.parameters(), lr=lr, momentum=0.9, nesterov=True)
        steps = epochs * math.ceil(X.shape[0] / bs)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        g = torch.Generator().manual_seed(seed)
        for _ in range(epochs):
            perm = torch.randperm(X.shape[0], generator=g).to(X.device)
            for i in range(0, X.shape[0], bs):
                b = perm[i : i + bs]
                loss = F.cross_entropy(lin(X[b]), y[b])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
    return lin


@torch.no_grad()
def _accuracy(lin, X, y) -> float:
    return (lin(X).argmax(1) == y).float().mean().item()


def linear_probe(ftr, ytr, fte, yte, n_cls, per_class=None, lrs=(0.3, 0.1, 0.03), epochs=100, bs=512,
                 val_frac=0.1, seed=0) -> dict:
    """Standardise features; hold out `val_frac` of the training set to pick the learning rate;
    fit on the rest, or on `per_class` labelled images per class drawn from it; report test accuracy.
    The split and subsets depend only on `seed`, so every arm is probed on the same images."""
    mu, sd = ftr.mean(0, keepdim=True), ftr.std(0, keepdim=True) + 1e-6
    Xtr, Xte = (ftr - mu) / sd, (fte - mu) / sd
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(Xtr.shape[0], generator=g).to(Xtr.device)
    n_val = int(round(val_frac * Xtr.shape[0]))
    val, fit = perm[:n_val], perm[n_val:]
    if per_class:
        fit = torch.cat([fit[ytr[fit] == c][:per_class] for c in range(n_cls)])
    best = None
    for lr in lrs:
        lin = _fit_linear(Xtr[fit], ytr[fit], n_cls, lr, epochs, bs, seed)
        va = _accuracy(lin, Xtr[val], ytr[val])
        if best is None or va > best["val"]:
            best = {"val": va, "lr": lr, "test": _accuracy(lin, Xte, yte), "n_train": int(fit.numel())}
    return best


def evaluate_encoder(enc, data: dict, amp_dtype=None, mode: str = "full", seed: int = 0) -> dict:
    """mode: 'full' (k-NN + linear probes), 'knn', or 'none'."""
    if mode == "none":
        return {}
    ftr, ztr = extract_features(enc, data["xtr"], data["mean"], data["std"], amp_dtype)
    fte, zte = extract_features(enc, data["xte"], data["mean"], data["std"], amp_dtype)
    ytr, yte, n_cls = data["ytr"], data["yte"], data["n_cls"]
    out = {
        "knn": knn_accuracy(ftr, ytr, fte, yte, n_cls),
        "knn_multi": knn_accuracy(ztr, ytr, zte, yte, n_cls),
    }
    if mode == "full":
        per = ytr.shape[0] / n_cls
        out["linear"] = linear_probe(ftr, ytr, fte, yte, n_cls, seed=seed)
        out["linear_multi"] = linear_probe(ztr, ytr, zte, yte, n_cls, seed=seed)
        out["linear_10pct"] = linear_probe(ftr, ytr, fte, yte, n_cls, per_class=max(1, int(0.10 * per)), seed=seed)
        out["linear_1pct"] = linear_probe(ftr, ytr, fte, yte, n_cls, per_class=max(1, int(0.01 * per)), seed=seed)
    return out


@torch.no_grad()
def whitened_knn(ftr, ytr, fte, yte, n_cls: int, shrink: float = 1e-2, k: int = 20, T: float = 0.07) -> dict:
    """k-NN on the raw features, after centring, after per-dimension standardisation, and after PCA whitening fitted on
    the training features (eigenvalues floored at `shrink` times their mean, so near-empty directions are
    not blown up into noise); plus the spectrum's effective rank and the variance share of its top
    directions. Cosine k-NN reads the geometry of the features: a gap between two encoders that closes
    after whitening lies in how variance is spread over directions, not in what the features hold."""
    xtr, xte = ftr.double(), fte.double()
    mu = xtr.mean(0, keepdim=True)
    xtr, xte = xtr - mu, xte - mu
    sd = xtr.std(0, keepdim=True) + 1e-6
    out = {
        "knn": knn_accuracy(ftr.float(), ytr, fte.float(), yte, n_cls, k, T),
        "knn_center": knn_accuracy(xtr.float(), ytr, xte.float(), yte, n_cls, k, T),
        "knn_std": knn_accuracy((xtr / sd).float(), ytr, (xte / sd).float(), yte, n_cls, k, T),
    }
    cov = xtr.T @ xtr / max(1, xtr.shape[0] - 1)
    evals, evecs = torch.linalg.eigh(cov)
    evals = evals.clamp_min(0.0)
    w = evecs / torch.sqrt(evals + shrink * evals.mean() + 1e-12)  # column j: eigenvector j / sqrt(lambda_j)
    out["knn_white"] = knn_accuracy((xtr @ w).float(), ytr, (xte @ w).float(), yte, n_cls, k, T)
    p = evals.flip(0) / evals.sum().clamp_min(1e-12)  # descending variance shares
    nz = p[p > 0]
    out["eff_rank"] = float(torch.exp(-(nz * nz.log()).sum()))
    out["top1_var"] = float(p[0])
    out["top10_var"] = float(p[:10].sum())
    out["dim"] = int(ftr.shape[1])
    out["shrink"] = shrink
    return out


# ------------------------------------------------------------------ helpers
def _grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # older PyTorch
        return torch.cuda.amp.GradScaler(enabled=enabled)


def _split(y: torch.Tensor, n_cls: int, per_class=None, val_frac: float = 0.1, seed: int = 0):
    """The seeded train/validation split linear_probe uses, with an optional per-class subset."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(y.shape[0], generator=g).to(y.device)
    n_val = int(round(val_frac * y.shape[0]))
    val, fit = perm[:n_val], perm[n_val:]
    if per_class:
        fit = torch.cat([fit[y[fit] == c][:per_class] for c in range(n_cls)])
    return fit, val


def auroc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Area under the ROC curve from the rank-sum statistic."""
    s = scores.double().flatten()
    y = labels.flatten().bool()
    n_pos = int(y.sum())
    n_neg = y.numel() - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = torch.empty_like(s)
    ranks[s.argsort()] = torch.arange(1, s.numel() + 1, device=s.device, dtype=s.dtype)
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


# --------------------------------------------------------------- floors
@torch.no_grad()
def pixel_features(x_uint8, mean, std) -> torch.Tensor:
    """Raw-pixel floor: normalised pixels flattened to (N, C*H*W)."""
    return ((x_uint8.float() / 255.0 - mean) / std).flatten(1)


def probe_suite(ftr, ytr, fte, yte, n_cls, seed: int = 0, epochs: int = 100) -> dict:
    """k-NN and linear probes (full, 10%, 1% labels) on given features."""
    per = ytr.shape[0] / n_cls
    return {
        "knn": knn_accuracy(ftr, ytr, fte, yte, n_cls),
        "linear": linear_probe(ftr, ytr, fte, yte, n_cls, epochs=epochs, seed=seed),
        "linear_10pct": linear_probe(ftr, ytr, fte, yte, n_cls, per_class=max(1, int(0.10 * per)),
                                     epochs=epochs, seed=seed),
        "linear_1pct": linear_probe(ftr, ytr, fte, yte, n_cls, per_class=max(1, int(0.01 * per)),
                                    epochs=epochs, seed=seed),
    }


# -------------------------------------------------------- layer-wise probes
@torch.no_grad()
def extract_layer_features(enc, x_uint8, mean, std, amp_dtype=None, bs: int = 1024) -> dict:
    was_training = enc.training
    enc.eval()
    feats = {}
    for i in range(0, x_uint8.shape[0], bs):
        xb = (x_uint8[i : i + bs].float() / 255.0 - mean) / std
        with autocast_ctx(xb.device, amp_dtype):
            layers = enc.features_layers(xb)
        for name, f in layers:
            feats.setdefault(name, []).append(f.float())
    enc.train(was_training)
    return {k: torch.cat(v) for k, v in feats.items()}


def layer_probes(enc, data: dict, amp_dtype=None, epochs: int = 30, seed: int = 0) -> dict:
    """k-NN and linear-probe test accuracy on mean-pooled tokens after every block."""
    ftr = extract_layer_features(enc, data["xtr"], data["mean"], data["std"], amp_dtype)
    fte = extract_layer_features(enc, data["xte"], data["mean"], data["std"], amp_dtype)
    ytr, yte, n_cls = data["ytr"], data["yte"], data["n_cls"]
    out = {}
    for name in ftr:
        out[name] = {
            "knn": knn_accuracy(ftr[name], ytr, fte[name], yte, n_cls),
            "linear": linear_probe(ftr[name], ytr, fte[name], yte, n_cls, epochs=epochs, seed=seed)["test"],
        }
    return out


# ------------------------------------------------------------- blob probe
@torch.no_grad()
def make_blob_set(x_uint8: torch.Tensor, seed: int, n: int = 4, prob: float = 0.5, chunk: int = 5000, px: int = 1):
    """Insert one soft Gaussian blob of random colour (a grey level for one-channel images) into a
    fraction `prob` of the images, centred at least 2 reference pixels inside one of the n x n grid
    cells; blob sigma is 1 or 1.5 reference pixels (px image pixels each). Returns uint8 images and
    per-cell labels (B, n*n). The draw depends only on `seed`, so every encoder is probed on the same images."""
    B, C, H, W = x_uint8.shape
    s, dev = H // n, x_uint8.device
    g = torch.Generator().manual_seed(seed)
    has = torch.rand(B, generator=g) < prob
    cell = torch.randint(0, n * n, (B,), generator=g)
    sig = torch.where(torch.rand(B, generator=g) < 0.5, torch.tensor(1.0), torch.tensor(1.5)) * px
    m = 2 * px
    cy = (cell // n).float() * s + m + torch.rand(B, generator=g) * (s - 2 * m)
    cx = (cell % n).float() * s + m + torch.rand(B, generator=g) * (s - 2 * m)
    color = torch.rand(B, C, generator=g)
    yy = torch.arange(H, device=dev, dtype=torch.float32).view(1, H, 1)
    xx = torch.arange(W, device=dev, dtype=torch.float32).view(1, 1, W)
    out = torch.empty_like(x_uint8)
    for i in range(0, B, chunk):
        sl = slice(i, i + chunk)
        d2 = (yy - cy[sl].to(dev).view(-1, 1, 1)) ** 2 + (xx - cx[sl].to(dev).view(-1, 1, 1)) ** 2
        a = 0.9 * torch.exp(-d2 / (2 * sig[sl].to(dev).view(-1, 1, 1) ** 2))
        a = (a * has[sl].to(dev).view(-1, 1, 1).float()).unsqueeze(1)
        img = (1 - a) * (x_uint8[sl].float() / 255.0) + a * color[sl].to(dev).view(-1, C, 1, 1)
        out[sl] = (img.clamp(0, 1) * 255).round().to(torch.uint8)
    labels = torch.zeros(B, n * n, dtype=torch.bool)
    labels[has, cell[has]] = True
    return out, labels.to(dev)


@torch.no_grad()
def cell_features(enc, x_uint8, mean, std, n: int, amp_dtype=None, bs: int = 1024):
    """Token features averaged over each of the n x n grid cells: final tokens (B, n*n, D) and the
    normed tapped tokens concatenated (B, n*n, D*k)."""
    was_training = enc.training
    enc.eval()
    g = enc.grid
    fin, mul = [], []
    for i in range(0, x_uint8.shape[0], bs):
        xb = (x_uint8[i : i + bs].float() / 255.0 - mean) / std
        with autocast_ctx(xb.device, amp_dtype):
            t, m = enc.token_features(xb)
        for z, acc in ((t, fin), (m, mul)):
            B, N, D = z.shape
            grid = z.float().transpose(1, 2).reshape(B, D, g, g)
            acc.append(F.adaptive_avg_pool2d(grid, n).flatten(2).transpose(1, 2))
    enc.train(was_training)
    return torch.cat(fin), torch.cat(mul)


def fit_logistic(Xtr, ytr, Xte, yte, epochs: int = 10, bs: int = 4096, lr: float = 1e-3, seed: int = 0) -> dict:
    """Class-balanced logistic regression on standardised features; test AUROC and balanced accuracy."""
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    ytr = ytr.float()
    lin = nn.Linear(Xtr.shape[1], 1).to(Xtr.device)
    opt = torch.optim.Adam(lin.parameters(), lr=lr)
    pos = ytr.mean()
    pw = ((1 - pos) / pos.clamp_min(1e-6)).detach()
    g = torch.Generator().manual_seed(seed)
    with torch.enable_grad():
        for _ in range(epochs):
            perm = torch.randperm(Xtr.shape[0], generator=g).to(Xtr.device)
            for i in range(0, Xtr.shape[0], bs):
                b = perm[i : i + bs]
                loss = F.binary_cross_entropy_with_logits(lin(Xtr[b]).squeeze(1), ytr[b], pos_weight=pw)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
    with torch.no_grad():
        s = lin(Xte).squeeze(1)
    y = yte.bool()
    pred = s > 0
    bal = 0.5 * ((pred & y).sum() / y.sum().clamp_min(1) + (~pred & ~y).sum() / (~y).sum().clamp_min(1))
    return {"auroc": auroc(s, y), "bal_acc": float(bal)}


def blob_probe(enc, data: dict, n: int = 4, amp_dtype=None, n_train: int = 20000, epochs: int = 10,
               seed: int = 0, pixels: bool = False) -> dict:
    """Per-cell linear detection of an inserted blob from frozen features ('final' and 'multi'),
    or from raw cell pixels when pixels=True (the floor)."""
    px = data.get("px", 1)
    xtr, ltr = make_blob_set(data["xtr"][:n_train], seed=1000 + seed, n=n, px=px)
    xte, lte = make_blob_set(data["xte"], seed=2000 + seed, n=n, px=px)
    ytr, yte = ltr.flatten(), lte.flatten()
    if pixels:
        from .perturb import patchify

        def cells(x):
            return patchify((x.float() / 255.0 - data["mean"]) / data["std"], n).flatten(2)

        Ftr, Fte = cells(xtr), cells(xte)
        return {"pixels": fit_logistic(Ftr.flatten(0, 1), ytr, Fte.flatten(0, 1), yte, epochs=epochs, seed=seed)}
    ftr, mtr = cell_features(enc, xtr, data["mean"], data["std"], n, amp_dtype)
    fte, mte = cell_features(enc, xte, data["mean"], data["std"], n, amp_dtype)
    return {
        "final": fit_logistic(ftr.flatten(0, 1), ytr, fte.flatten(0, 1), yte, epochs=epochs, seed=seed),
        "multi": fit_logistic(mtr.flatten(0, 1), ytr, mte.flatten(0, 1), yte, epochs=epochs, seed=seed),
    }


# ---------------------------------------------------------------- fine-tuning
@torch.no_grad()
def _classify_acc(model, head, x_uint8, y, data, amp_dtype, bs: int = 1024) -> float:
    model.eval()
    correct = 0
    for i in range(0, x_uint8.shape[0], bs):
        xb = (x_uint8[i : i + bs].float() / 255.0 - data["mean"]) / data["std"]
        with autocast_ctx(xb.device, amp_dtype):
            tokens, _ = model(xb)
            logits = head(tokens.mean(1))
        correct += (logits.argmax(1) == y[i : i + bs]).sum().item()
    return correct / x_uint8.shape[0]


def finetune(enc, data: dict, per_class=None, epochs: int = 50, bs: int = 256, lr: float = 5e-4,
             layer_decay: float = 0.75, wd: float = 0.05, warmup_frac: float = 0.1, smoothing: float = 0.1,
             seed: int = 0, amp_dtype=None) -> dict:
    """Fine-tune a copy of `enc` end to end with a LayerNorm + linear head on mean-pooled final tokens.
    Trains on the images linear_probe uses (seeded split, optional per-class subset) with one fixed
    recipe, CIFAR crop-and-flip augmentation and no model selection; reports final val and test accuracy."""
    dev = data["xtr"].device
    ytr, n_cls = data["ytr"], data["n_cls"]
    fit, val = _split(ytr, n_cls, per_class=per_class, seed=seed)
    torch.manual_seed(seed)
    model = copy.deepcopy(enc).to(dev).train()
    head = nn.Sequential(nn.LayerNorm(model.dim), nn.Linear(model.dim, n_cls)).to(dev)
    nn.init.trunc_normal_(head[1].weight, std=0.01)
    nn.init.zeros_(head[1].bias)
    depth = len(model.blocks)

    def layer_id(name: str) -> int:
        if name.startswith("embed"):
            return 0
        if name.startswith("blocks."):
            return int(name.split(".")[1]) + 1
        return depth + 1

    groups = {}
    named = [(n_, p) for n_, p in model.named_parameters()] + [(f"head.{n_}", p) for n_, p in head.named_parameters()]
    for name, p in named:
        lid = depth + 1 if name.startswith("head.") else layer_id(name)
        decay = p.ndim > 1
        grp = groups.setdefault((lid, decay), {"params": [], "lr_scale": layer_decay ** (depth + 1 - lid),
                                               "weight_decay": wd if decay else 0.0})
        grp["params"].append(p)
    opt = torch.optim.AdamW(list(groups.values()), lr=lr, betas=(0.9, 0.999))
    for grp in opt.param_groups:
        grp["base_lr"] = lr * grp["lr_scale"]
    steps_per_epoch = max(1, math.ceil(fit.numel() / bs))
    total = epochs * steps_per_epoch
    warm = max(1, int(warmup_frac * total))
    scaler = _grad_scaler(amp_dtype is torch.float16)
    g_order = torch.Generator().manual_seed(seed + 1)
    g_aug = torch.Generator(device=dev).manual_seed(seed + 2)
    step = 0
    with torch.enable_grad():
        for _ in range(epochs):
            model.train()
            order = fit[torch.randperm(fit.numel(), generator=g_order).to(dev)]
            for i in range(steps_per_epoch):
                b = order[i * bs : (i + 1) * bs]
                if b.numel() == 0:
                    continue
                f = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
                for grp in opt.param_groups:
                    grp["lr"] = grp["base_lr"] * f
                x = (augment(data["xtr"][b], g_aug, flip=data.get("flip", True)) - data["mean"]) / data["std"]
                with autocast_ctx(dev, amp_dtype):
                    tokens, _ = model(x)
                    logits = head(tokens.mean(1))
                loss = F.cross_entropy(logits.float(), ytr[b], label_smoothing=smoothing)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                step += 1
    return {
        "val": _classify_acc(model, head, data["xtr"][val], ytr[val], data, amp_dtype),
        "test": _classify_acc(model, head, data["xte"], data["yte"], data, amp_dtype),
        "n_train": int(fit.numel()),
        "epochs": epochs,
        "steps": step,
    }
