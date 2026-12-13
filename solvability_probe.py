#!/usr/bin/env python
"""Local restorers: what can a small network undo from one corrupted patch? No pretraining involved.

    # the paper's numbers: how often the rotated CT patch alone, or with a 2-pixel border, names its symmetry
    python solvability_probe.py --dataset organamnist64 --keys rotate_n4_p0.3
    # every Phase 1 setting of a dataset
    python solvability_probe.py --dataset cifar10 --out reports/solvability

For every Phase 1 setting of the dataset (tfpp2d/phase1.py), and the Phase 2 references Phase 1
did not run on it (noise at sigma 0.05 on the 64-px sets), small MLPs see ONE patch of the
perturbed image, alone (margin 0: content only) or with a 2-reference-pixel margin of its neighbours
(margin 2: content plus seams; 2 px at 32 x 32, 4 px at 64 x 64), and are trained from scratch to
    restore   the clean patch (the reconstruction target), on perturbed patches only
    detect    whether the patch was perturbed (balanced accuracy; settings with p < 1)
    classify  which parameter was applied, e.g. which rotation (settings with 2+ parameters)
The main readout, restore_frac = 1 - error(local model) / error(leaving the patch as it is), is
the share of the perturbation's damage that local cues undo. residual_img is the damage left per
image after local restoration, in normalised pixel units: what must come from context, or is lost.
Also reported: pix_mse_img (perturbation strength in pixel space) and, for erasing, avg_dist,
the mean distance from an erased pixel to the nearest visible one (SimMIM's AvgDist), in reference
pixels so that datasets of different resolution compare.
Writes <out>/solvability_<dataset>.csv, one row per setting and margin; a run with --keys merges
its rows into the table. A GPU takes about a minute per row
with the defaults.
"""
from __future__ import annotations

import argparse
import math
import time
from argparse import Namespace
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from tfpp2d.data import load_dataset, normalize
from tfpp2d.paths import out_path
from tfpp2d.perturb import PerturbConfig, Perturber, build_fold, patch_to_pixel_mask, patchify
from tfpp2d.phase1 import all_configs
from tfpp2d.phase2 import missing_references
from tfpp2d.tables import merge_rows


def make_views(data, cfg, x_uint8, seed: int):
    """Perturbed images, reconstruction targets, selection masks and fold labels."""
    px = data["px"]
    fold = build_fold(cfg.fold, Namespace(**cfg.fold_kwargs()), data["mean"].flatten(), px=px)
    pert = Perturber(PerturbConfig(**cfg.perturb_kwargs(px)), [fold])
    gen = torch.Generator(device=x_uint8.device).manual_seed(seed)
    xs, ts, sels, labs = [], [], [], []
    for i in range(0, x_uint8.shape[0], 1000):
        v = pert(x_uint8[i : i + 1000].float() / 255.0, gen)[0]
        xs.append(v["x"])
        ts.append(v["target"])
        sels.append(v["sel"])
        labs.append(v["labels"][fold.name])
    return torch.cat(xs), torch.cat(ts), torch.cat(sels), torch.cat(labs), fold


def patch_crops(x01, t01, sel, lab, n: int, margin: int, data):
    """Per patch: the perturbed patch plus `margin` pixels of its neighbours (reflect-padded at the
    image border), flattened; the target patch, flattened; its selection flag and label.
    Row order is image-major, then the row-major patch index used by patchify."""
    xn, tn = normalize(x01, data), normalize(t01, data)
    B, C, H, W = xn.shape
    s = H // n
    xp = F.pad(xn, (margin,) * 4, mode="reflect") if margin else xn
    inp = F.unfold(xp, kernel_size=s + 2 * margin, stride=s).transpose(1, 2).reshape(B * n * n, -1)
    tgt = patchify(tn, n).reshape(B * n * n, -1)
    return inp, tgt, sel.reshape(-1), lab.reshape(-1)


def centre(inp, C: int, s: int, margin: int):
    """The patch itself out of a crop: what 'leave the patch as it is' predicts."""
    k = s + 2 * margin
    return inp.view(-1, C, k, k)[:, :, margin : margin + s, margin : margin + s].reshape(inp.shape[0], -1)


def mlp(d_in: int, d_out: int, width: int) -> nn.Module:
    return nn.Sequential(nn.Linear(d_in, width), nn.GELU(), nn.Linear(width, width), nn.GELU(), nn.Linear(width, d_out))


def subsample(n_rows: int, cap: int, seed: int, device):
    if n_rows <= cap:
        return torch.arange(n_rows, device=device)
    g = torch.Generator().manual_seed(seed)
    return torch.randperm(n_rows, generator=g)[:cap].to(device)


def fit(model, X, Y, loss_fn, epochs: int, bs: int, lr: float, seed: int):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    steps = max(1, epochs * math.ceil(X.shape[0] / bs))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    g = torch.Generator().manual_seed(seed)
    model.train()
    with torch.enable_grad():
        for _ in range(epochs):
            perm = torch.randperm(X.shape[0], generator=g).to(X.device)
            for i in range(0, X.shape[0], bs):
                b = perm[i : i + bs]
                loss = loss_fn(model(X[b]), Y[b])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
    model.eval()
    return model


@torch.no_grad()
def predict(model, X, bs: int = 8192):
    return torch.cat([model(X[i : i + bs]) for i in range(0, X.shape[0], bs)])


@torch.no_grad()
def avg_dist(sel, n: int, size: int, max_images: int = 500) -> float:
    """Mean Euclidean distance from an erased pixel to the nearest visible pixel (SimMIM's AvgDist)."""
    pix = patch_to_pixel_mask(sel[:max_images], n, size)[:, 0] > 0.5  # (B, H, W), True = erased
    yy, xx = torch.meshgrid(torch.arange(size, device=sel.device), torch.arange(size, device=sel.device), indexing="ij")
    coords = torch.stack([yy.flatten(), xx.flatten()], 1).float()
    dists = []
    for m in pix.flatten(1):
        if m.all() or not m.any():
            continue
        d = torch.cdist(coords[m], coords[~m]).min(1).values
        dists.append(d.mean())
    return float(torch.stack(dists).mean()) if dists else float("nan")


def probe_setting(cfg, data, margin: int, args, dev) -> dict:
    """margin is in reference pixels; the crops use margin * px image pixels."""
    C, H, px = data["xtr"].shape[1], data["xtr"].shape[-1], data["px"]
    s, mpx = H // cfg.n, margin * px
    xtr, ttr, str_, ltr, fold = make_views(data, cfg, data["xtr"][: args.n_train], seed=args.seed)
    xte, tte, ste, lte, _ = make_views(data, cfg, data["xte"][: args.n_test], seed=args.seed + 1)
    Itr, Ttr, Str, Ltr = patch_crops(xtr, ttr, str_, ltr, cfg.n, mpx, data)
    Ite, Tte, Ste, Lte = patch_crops(xte, tte, ste, lte, cfg.n, mpx, data)
    row = {"key": cfg.key, "dataset": cfg.dataset, "family": cfg.family, "fold": cfg.fold, "n": cfg.n, "p": cfg.p,
           "strength": cfg.strength_name, "value": "" if cfg.value is None else cfg.value, "jitter": cfg.jitter,
           "jitter_scope": cfg.jitter_scope, "margin": margin, "margin_px": mpx}
    frac = float(Ste.float().mean())
    row["frac_perturbed"] = frac
    row["pix_mse_img"] = float((normalize(xte, data) - normalize(tte, data)).pow(2).mean())

    # restore: perturbed patches only, as in the reconstruction loss
    tr_idx = subsample(int(Str.sum()), args.max_crops, args.seed, dev)
    te_idx = subsample(int(Ste.sum()), args.max_crops // 4, args.seed + 1, dev)
    Xr, Yr = Itr[Str][tr_idx], Ttr[Str][tr_idx]
    Xe, Ye = Ite[Ste][te_idx], Tte[Ste][te_idx]
    torch.manual_seed(args.seed)
    model = mlp(Xr.shape[1], Yr.shape[1], args.width).to(dev)
    fit(model, Xr, Yr, F.mse_loss, args.epochs, args.bs, args.lr, args.seed)
    err_model = float((predict(model, Xe) - Ye).pow(2).mean())
    err_id = float((centre(Xe, C, s, mpx) - Ye).pow(2).mean())
    err_mean = float(Ye.pow(2).mean())  # predicting the dataset mean (0 after normalisation)
    row.update({"restore_mse_patch": err_model, "identity_mse_patch": err_id, "mean_mse_patch": err_mean,
                # undefined when the damage is nil (noise at sigma 0): nothing to restore
                "restore_frac": 1.0 - err_model / err_id if err_id > 1e-8 else "",
                "restore_vs_mean": 1.0 - err_model / max(err_mean, 1e-12),
                "residual_img": frac * err_model})

    # detect: every patch, balanced loss; undefined when every patch is perturbed
    if 0.0 < frac < 1.0:
        tr_idx = subsample(Itr.shape[0], args.max_crops, args.seed + 2, dev)
        te_idx = subsample(Ite.shape[0], args.max_crops // 4, args.seed + 3, dev)
        Xd, Yd = Itr[tr_idx], Str[tr_idx].float()
        pw = ((1 - Yd.mean()) / Yd.mean().clamp_min(1e-6)).detach()
        torch.manual_seed(args.seed + 2)
        det = mlp(Xd.shape[1], 1, args.width).to(dev)
        fit(det, Xd, Yd, lambda o, y: F.binary_cross_entropy_with_logits(o.squeeze(1), y, pos_weight=pw),
            args.epochs, args.bs, args.lr, args.seed + 2)
        pred = predict(det, Ite[te_idx]).squeeze(1) > 0
        y = Ste[te_idx]
        bal = 0.5 * ((pred & y).sum() / y.sum().clamp_min(1) + (~pred & ~y).sum() / (~y).sum().clamp_min(1))
        row["detect_bal_acc"] = float(bal)
    else:
        row["detect_bal_acc"] = ""

    # classify: which parameter (e.g. which rotation), perturbed patches only
    if fold.n_params >= 2:
        tr_idx = subsample(int(Str.sum()), args.max_crops, args.seed + 4, dev)
        te_idx = subsample(int(Ste.sum()), args.max_crops // 4, args.seed + 5, dev)
        Xc, Yc = Itr[Str][tr_idx], Ltr[Str][tr_idx] - 1
        torch.manual_seed(args.seed + 4)
        clf = mlp(Xc.shape[1], fold.n_params, args.width).to(dev)
        fit(clf, Xc, Yc, F.cross_entropy, args.epochs, args.bs, args.lr, args.seed + 4)
        acc = (predict(clf, Ite[Ste][te_idx]).argmax(1) == Lte[Ste][te_idx] - 1).float().mean()
        row.update({"param_acc": float(acc), "param_chance": 1.0 / fold.n_params})
    else:
        row.update({"param_acc": "", "param_chance": ""})
    row["avg_dist"] = avg_dist(ste, cfg.n, H) / px if cfg.fold == "M" else ""  # in reference pixels
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="cifar10")
    ap.add_argument("--configs-of", default=None,
                    help="take the Phase 1 settings of this dataset (default: --dataset); use with --dataset fake for tests")
    ap.add_argument("--keys", default="", help="comma-separated setting keys to run (default: all)")
    ap.add_argument("--margins", default="0,2", help="context margins in reference pixels (times H / 32)")
    ap.add_argument("--out", default="reports/solvability", help="relative paths are under the output root")
    ap.add_argument("--data-root", default=None, help="datasets folder (default: paths.json, TFPP_DATA or ./data)")
    ap.add_argument("--n-train", type=int, default=10000, help="training images the patches come from")
    ap.add_argument("--n-test", type=int, default=2000)
    ap.add_argument("--max-crops", type=int, default=300000, help="cap on training patches per model")
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    out = Path(out_path(args.out))
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    data = load_dataset(args.dataset, args.data_root, dev)
    settings = all_configs(args.configs_of or args.dataset)
    have = {c.key for c in settings}
    settings += [c for c in missing_references(args.configs_of or args.dataset) if c.key not in have]
    keys = {k.strip() for k in args.keys.split(",") if k.strip()}
    if keys:
        unknown = keys - {c.key for c in settings}
        if unknown:
            raise SystemExit(f"unknown setting keys {sorted(unknown)} for {args.configs_of or args.dataset}")
        settings = [c for c in settings if c.key in keys]
    rows = []
    for cfg in settings:
        for margin in (int(m) for m in args.margins.split(",")):
            t0 = time.time()
            r = probe_setting(cfg, data, margin, args, dev)
            r["dataset"] = args.dataset
            rows.append(r)
            extra = "" if r["detect_bal_acc"] == "" else f"  detect {r['detect_bal_acc']:.3f}"
            rf = "   –  " if r["restore_frac"] == "" else f"{r['restore_frac']:+.3f}"
            print(f"{cfg.key:<28} margin {margin}: restore_frac {rf}  "
                  f"residual {r['residual_img']:.4f}  pix_mse {r['pix_mse_img']:.4f}{extra}  {time.time() - t0:.0f}s",
                  flush=True)
    path = out / f"solvability_{args.dataset}.csv"
    merge_rows(path, rows, ("dataset", "key", "margin"))
    print(f"wrote {len(rows)} rows to {path}")
    return rows


if __name__ == "__main__":
    main()
