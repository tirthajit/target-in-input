#!/usr/bin/env python
"""Patch-restoration pretraining (TFPP-2D). One invocation trains one arm.

Examples
    # TFPP-2D with all three heads (the Phase 0 reference arm)
    python train.py --out runs/demo --folds R --heads rec,loc,param --seed 1
    # Two folds combined by the split scheme
    python train.py --out runs/demo2 --folds R,I --scheme split --seed 1
    # A Phase 2 pair, each fold at its own share: erase 30% of the patches, noise on the other 70%
    python train.py --out runs/demo5 --folds M,N --scheme split --fold-p M=0.3,N=1 --noise-sigma 0.05 --heads rec
    # Phase 1b's fair jitter arm: undamaged patches shift by up to 2 px, erased ones stay in place
    python train.py --out runs/demo6 --folds M --p 0.3 --heads rec --seam jitter --seam-width 2 --jitter-scope context
    # A Phase 0b arm: decoder on four depths, reconstruction loss on every patch
    python train.py --out runs/demo3 --folds R --decoder skip --rec-scope all --seed 1
    # 64 x 64 one-channel CT: 8-px tokens and every spatial knob doubled automatically
    python train.py --out runs/demo4 --dataset organamnist64 --folds R --heads rec --epochs 289 --warmup 14
    # Phase 3: Mix of erase and noise with per-fold gradient logging and one decoder per fold
    python train.py --out runs/demo7 --folds M,N --scheme mix --fold-p M=0.3,N=1 --noise-sigma 0.05 \
        --heads rec --fold-grads 100 --fold-decoders
    # Phase 3 segmentation pretraining: 512 x 512 MedSegBench images, 16-px tokens, 400k images seen
    python train.py --out runs/demo8 --dataset msb_promise12 --folds M --p 0.3 --heads rec --patch 16 \
        --bs 64 --lr 3e-4 --budget 400000 --eval-every 0 --final-eval none

Phase 3 options (two folds, reconstruction head): --fold-grads N logs, every N steps, the cosine and
the norm ratio between the reconstruction-loss gradients of the two folds' patches (per encoder block)
and the per-fold losses every epoch; --fold-loss-norm divides each fold's loss by its running mean;
--fold-decoders gives each fold its own pixel decoder; --pcgrad projects the two folds' encoder
gradients off each other when they conflict (PCGrad, Yu et al. 2020). Fold C (copy) leaves a patch
unchanged, so its loss is plain autoencoding; at --fold-p C=0 its images carry no loss at all.

Resolution: the token size defaults to image side / 8 (an 8 x 8 token grid at any resolution), and
the spatial knobs (--blur-sigma, --seam-width, --aniso-sigma, shuffle windows, augmentation padding)
are in reference pixels, 1/32 of the image side, multiplied by px = side / 32. At 32 x 32 nothing
changes. Writes <out>/config.json, history.jsonl (one line per epoch), encoder_final.pt and, last,
results.json, which the launcher treats as the "done" marker.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from itertools import combinations
from pathlib import Path

import torch

from tfpp2d.data import DATASETS, augment, load_dataset, normalize
from tfpp2d.evaluate import autocast_ctx, evaluate_encoder, extract_features, knn_accuracy
from tfpp2d.losses import (
    charbonnier_on_mask,
    localization_balanced_acc,
    localization_bce,
    parameter_acc,
    parameter_ce,
)
from tfpp2d.model import TFPP2D
from tfpp2d.paths import data_root, out_path
from tfpp2d.perturb import SCHEMES, PerturbConfig, Perturber, build_fold, gaussian_blur, patch_to_pixel_mask


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    g = p.add_argument_group("run")
    g.add_argument("--out", required=True, help="output directory for this run (relative: under the output root)")
    g.add_argument("--dataset", default="cifar10", choices=list(DATASETS))
    g.add_argument("--data-root", default=None, help="datasets folder (default: paths.json, TFPP_DATA or ./data)")
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--device", default="cuda", help="'cuda' (also ROCm) or 'cpu'")
    g.add_argument("--amp", default="bf16", choices=["bf16", "fp16", "none"])
    g = p.add_argument_group("optimisation")
    g.add_argument("--epochs", type=int, default=200)
    g.add_argument("--bs", type=int, default=512)
    g.add_argument("--lr", type=float, default=1e-3)
    g.add_argument("--wd", type=float, default=0.05)
    g.add_argument("--warmup", type=int, default=10, help="warmup epochs ('cosine' schedule)")
    g.add_argument(
        "--sched",
        default="cosine",
        choices=["cosine", "repo"],
        help="'cosine': linear warmup then one cosine over all steps. 'repo': the 3D code's behaviour, "
        "CosineAnnealingLR(T_max=epochs) stepped every iteration and again every epoch",
    )
    g.add_argument("--clip", type=float, default=0.0, help="gradient-norm clipping (0 = off)")
    g.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (smoke tests)")
    g.add_argument("--budget", type=int, default=0,
                   help="images seen in training: sets --epochs to ceil(budget / training images) and --warmup "
                   "to 5%% of that (segmentation sets of different sizes then get equal compute)")
    g = p.add_argument_group("perturbation")
    g.add_argument("--n", type=int, default=4, help="patch grid n x n (n=4 gives 8x8-pixel patches at 32 x 32)")
    g.add_argument("--p", type=float, default=0.3, help="selection rate of the where-fold")
    g.add_argument("--folds", default="R", help="one fold or two comma-separated folds from R,I,N,G,S,M,C")
    g.add_argument("--scheme", default="auto", choices=["auto", *SCHEMES], help="auto = single for one fold, stack for two")
    g.add_argument("--order", default="AB", choices=["AB", "BA"], help="stack: which fold is applied first")
    g.add_argument("--split-frac", type=float, default=0.5,
                   help="mix: probability that an image gets fold A; split without --fold-p: fold A's share")
    g.add_argument("--fold-p", default="",
                   help="per-fold shares of patches, e.g. 'M=0.3,N=1' (Phase 2): each fold damages its own share "
                   "instead of sharing --p; tfpp2d/perturb.py says how each scheme uses them")
    g.add_argument("--switch-epoch", type=int, default=-1, help="schedule: first epoch of fold B (default: half)")
    g.add_argument("--rot-group", default="d4", choices=["d4", "c4"], help="R: 7 symmetries (d4) or 3 rotations (c4)")
    g.add_argument("--int-alpha", type=float, default=1.0, help="I: blend toward the preset curve")
    g.add_argument("--noise-sigma", type=float, default=0.1, help="N: sigma of level 1 (level 2 = 2x)")
    g.add_argument("--blur-sigma", type=float, default=1.0, help="G: sigma of level 1 in reference px (level 2 = 2x)")
    g.add_argument("--shuffle-frac", type=float, default=1.0, help="S: fraction of windows shuffled")
    g.add_argument("--erase-fill", default="mean", choices=["mean", "zero"], help="M: fill colour")
    g.add_argument("--seam", default="none", choices=["none", "jitter", "feather", "ring"],
                   help="seam control; 'jitter' shifts every patch by up to --seam-width px")
    g.add_argument("--seam-width", type=int, default=1, help="jitter shift or band width, in reference px")
    g.add_argument("--jitter-scope", default="all", choices=["all", "context"],
                   help="--seam jitter: shift every patch (all) or only the undamaged ones, so a damaged patch's "
                   "target stays in place (context; Phase 1b)")
    g.add_argument("--aniso-sigma", type=float, default=0.0,
                   help="blur each image along its width before perturbation (a thick-slice stand-in), reference px")
    g = p.add_argument_group("heads and losses")
    g.add_argument("--heads", default="rec,loc,param", help="any of rec, loc, param")
    g.add_argument("--head-mode", default="global", choices=["global", "token"])
    g.add_argument("--decoder", default="mlp", choices=["mlp", "skip", "tf"],
                   help="mlp: final tokens (Phase 0); skip: tokens from four depths (UNETR-like); tf: MAE-style")
    g.add_argument("--dec-depth", type=int, default=2, help="tf decoder: number of blocks")
    g.add_argument("--dec-dim", type=int, default=128, help="tf decoder: width (multiple of 32)")
    g.add_argument("--rec-scope", default="masked", choices=["masked", "all"],
                   help="reconstruction loss on perturbed patches only (TFPP) or on every patch")
    g.add_argument("--lam-rec", type=float, default=1.0)
    g.add_argument("--lam-loc", type=float, default=0.5)
    g.add_argument("--lam-par", type=float, default=0.5)
    g.add_argument("--smoothing", type=float, default=0.05)
    g = p.add_argument_group("Phase 3: two folds under one reconstruction loss")
    g.add_argument("--fold-grads", type=int, default=0,
                   help="every N steps, log the per-fold reconstruction-gradient cosine and norm ratio (0 = off)")
    g.add_argument("--fold-loss-norm", action="store_true",
                   help="weight each fold's reconstruction loss by 1 / its running mean (EMA)")
    g.add_argument("--fold-norm-beta", type=float, default=0.99, help="EMA factor of --fold-loss-norm")
    g.add_argument("--fold-decoders", action="store_true", help="one reconstruction decoder per fold ('mlp')")
    g.add_argument("--pcgrad", action="store_true",
                   help="PCGrad on the encoder between the two folds' reconstruction losses (not with fp16)")
    g = p.add_argument_group("model (ViT-Tiny by default)")
    g.add_argument("--patch", type=int, default=0,
                   help="token size in pixels; 0 = image side / 8, an 8 x 8 token grid (4 px at 32 x 32)")
    g.add_argument("--dim", type=int, default=192)
    g.add_argument("--depth", type=int, default=12)
    g.add_argument("--attn-heads", type=int, default=3)
    g = p.add_argument_group("logging and evaluation")
    g.add_argument("--eval-every", type=int, default=20, help="k-NN monitor every N epochs (0 = off)")
    g.add_argument("--gradcos-every", type=int, default=100,
                   help="log per-block gradient cosine between head losses every N steps (0 = off)")
    g.add_argument("--final-eval", default="full", choices=["full", "knn", "none"])
    g.add_argument("--save-every", type=int, default=0, help="also save the encoder every N epochs")
    g.add_argument("--save-best", action="store_true",
                   help="also keep the epoch with the lowest training loss (as the 3D code's best.pt), "
                   "save it as encoder_best.pt and evaluate it")
    return p.parse_args(argv)


def parse_fold_p(spec: str, fold_names: list) -> dict:
    """'M=0.3,N=1' -> {'M': 0.3, 'N': 1.0}, checked against the folds in use."""
    rates = {}
    for part in (s.strip() for s in spec.split(",") if s.strip()):
        name, sep, value = part.partition("=")
        name = name.strip().upper()
        try:
            rate = float(value)
        except ValueError:
            rate = float("nan")
        if not sep or name not in fold_names or not 0.0 <= rate <= 1.0:
            raise SystemExit(f"--fold-p wants FOLD=RATE pairs for the folds in use ({','.join(fold_names)}) "
                             f"with rates in [0, 1]; got {part!r}")
        rates[name] = rate
    return rates


def make_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # older PyTorch
        return torch.cuda.amp.GradScaler(enabled=enabled)


def grad_cosines(losses: dict, groups: list) -> dict:
    """Cosine between the gradients of every pair of head losses, per encoder group and overall."""
    names = list(losses)
    params = [p for _, ps in groups for p in ps]
    flat = {}
    for name in names:
        grads = torch.autograd.grad(losses[name], params, retain_graph=True, allow_unused=True)
        vecs, i = [], 0
        for _, ps in groups:
            chunk = [
                (gr if gr is not None else torch.zeros_like(p)).float().flatten()
                for gr, p in zip(grads[i : i + len(ps)], ps)
            ]
            vecs.append(torch.cat(chunk))
            i += len(ps)
        flat[name] = vecs
    out = {}
    for a, b in combinations(names, 2):
        dots = torch.stack([va @ vb for va, vb in zip(flat[a], flat[b])])
        na = torch.stack([va.pow(2).sum() for va in flat[a]])
        nb = torch.stack([vb.pow(2).sum() for vb in flat[b]])
        cos = dots / (na * nb).sqrt().clamp_min(1e-12)
        for (gname, _), c in zip(groups, cos.tolist()):
            out[f"{gname}:{a}|{b}"] = c
        out[f"encoder:{a}|{b}"] = float(dots.sum() / (na.sum() * nb.sum()).sqrt().clamp_min(1e-12))
    return out


def fold_grad_stats(losses: dict, groups: list) -> dict:
    """For two (weighted) per-fold losses: gradient cosine and log10 norm ratio (first / second), per
    encoder group and over the whole encoder. With the losses weighted by their pixel shares, the
    norm ratio says how much each fold moves the encoder in the combined update."""
    (a, la), (b, lb) = losses.items()
    params = [p for _, ps in groups for p in ps]
    flat = {}
    for name, loss in ((a, la), (b, lb)):
        grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        vecs, i = [], 0
        for _, ps in groups:
            vecs.append(torch.cat([(gr if gr is not None else torch.zeros_like(p)).float().flatten()
                                   for gr, p in zip(grads[i : i + len(ps)], ps)]))
            i += len(ps)
        flat[name] = vecs
    out = {}
    na_all = nb_all = dot_all = 0.0
    for (gname, _), va, vb in zip(groups, flat[a], flat[b]):
        dot, na, nb = float(va @ vb), float(va.pow(2).sum()), float(vb.pow(2).sum())
        out[f"cos:{gname}"] = dot / max(1e-24, (na * nb) ** 0.5)
        out[f"lognorm:{gname}"] = 0.5 * math.log10(max(na, 1e-30) / max(nb, 1e-30))
        na_all, nb_all, dot_all = na_all + na, nb_all + nb, dot_all + dot
    out["cos:encoder"] = dot_all / max(1e-24, (na_all * nb_all) ** 0.5)
    out["lognorm:encoder"] = 0.5 * math.log10(max(na_all, 1e-30) / max(nb_all, 1e-30))
    return out


def pcgrad_step(wlosses: list, enc_params: list) -> dict:
    """PCGrad for two losses on the shared encoder: each gradient that conflicts with the other
    (negative dot product) loses its component along the other; returns the combined encoder
    gradients (to put in .grad) and the cosine before projection."""
    g = []
    for loss in wlosses:
        gr = torch.autograd.grad(loss, enc_params, retain_graph=True, allow_unused=True)
        g.append(torch.cat([(x if x is not None else torch.zeros_like(p)).float().flatten()
                            for x, p in zip(gr, enc_params)]))
    ga, gb = g
    dot = ga @ gb
    cos = dot / (ga.norm() * gb.norm()).clamp_min(1e-24)
    if dot < 0:
        ga, gb = ga - dot / gb.pow(2).sum().clamp_min(1e-24) * g[1], gb - dot / g[0].pow(2).sum().clamp_min(1e-24) * g[0]
    total = ga + gb
    out, i = [], 0
    for p in enc_params:
        out.append(total[i : i + p.numel()].view_as(p).to(p.dtype))
        i += p.numel()
    return {"grads": out, "cos": cos.detach(), "conflict": (dot < 0).float().detach()}


def _add(acc: dict, key: str, value: torch.Tensor) -> None:
    acc[key] = acc.get(key, 0.0) + value.detach().float()


def main(argv=None) -> dict:
    args = get_args(argv)
    # fold arguments are checked before any data is loaded or directory made
    fold_names = [f.strip().upper() for f in args.folds.split(",") if f.strip()]
    if not 1 <= len(fold_names) <= 2 or len(set(fold_names)) != len(fold_names):
        raise SystemExit(f"--folds needs one fold or two different folds, got {args.folds!r}")
    scheme = args.scheme if args.scheme != "auto" else ("single" if len(fold_names) == 1 else "stack")
    if (scheme == "single") != (len(fold_names) == 1):
        raise SystemExit(f"scheme {scheme!r} does not fit {len(fold_names)} fold(s)")
    fold_rates = parse_fold_p(args.fold_p, fold_names)
    per_fold = args.fold_grads or args.fold_loss_norm or args.fold_decoders or args.pcgrad
    if per_fold:
        if len(fold_names) != 2 or scheme not in ("mix", "split", "schedule", "branch"):
            raise SystemExit("--fold-grads/--fold-loss-norm/--fold-decoders/--pcgrad need two folds under "
                             "mix, split, schedule or branch (stack puts both folds on the same patches)")
        if "rec" not in {h.strip() for h in args.heads.split(",")}:
            raise SystemExit("the per-fold options act on the reconstruction loss: add rec to --heads")
        if sum([args.fold_loss_norm, args.pcgrad]) > 1:
            raise SystemExit("choose one of --fold-loss-norm and --pcgrad")
        if args.pcgrad and args.amp == "fp16":
            raise SystemExit("--pcgrad needs bf16 or fp32 (it bypasses the fp16 loss scaler)")
        if args.fold_decoders and args.decoder != "mlp":
            raise SystemExit("--fold-decoders needs --decoder mlp")
    args.out = str(out_path(args.out))
    args.data_root = data_root(args.data_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    use_cuda = args.device.startswith("cuda") and torch.cuda.is_available()
    dev = torch.device(args.device if use_cuda else "cpu")
    amp_dtype = None
    if use_cuda and args.amp != "none":
        amp_dtype = torch.bfloat16 if args.amp == "bf16" else torch.float16
        if amp_dtype is torch.bfloat16 and not torch.cuda.is_bf16_supported():
            amp_dtype = torch.float16
    scaler = make_scaler(amp_dtype is torch.float16)

    if args.pcgrad and amp_dtype is torch.float16:
        raise SystemExit("--pcgrad needs bf16 or fp32; this GPU has no bf16, use --amp none")
    data = load_dataset(args.dataset, args.data_root, dev)
    size, in_ch, px = data["xtr"].shape[-1], data["xtr"].shape[1], data["px"]
    if data.get("seg") and (args.eval_every or args.final_eval != "none"):
        print("note: segmentation set without class labels: k-NN monitor and final probes are off "
              "(evaluate with seg_eval.py)", flush=True)
        args.eval_every, args.final_eval = 0, "none"
    if args.budget > 0:
        args.epochs = max(1, math.ceil(args.budget / data["xtr"].shape[0]))
        args.warmup = max(1, round(0.05 * args.epochs))
    if args.patch <= 0:
        args.patch = size // 8  # the same 8 x 8 token grid at every resolution; config.json stores the value
    folds = [build_fold(f, args, data["mean"].flatten(), px=px) for f in fold_names]
    switch = args.switch_epoch if args.switch_epoch >= 0 else args.epochs // 2
    pcfg = PerturbConfig(n=args.n, p=args.p, scheme=scheme, order=args.order, split_frac=args.split_frac,
                         switch_epoch=switch, seam=args.seam, seam_width=args.seam_width * px,
                         fold_p=fold_rates, jitter_scope=args.jitter_scope)
    perturber = Perturber(pcfg, folds)

    heads = {h.strip() for h in args.heads.split(",") if h.strip()}
    if not heads or not heads <= {"rec", "loc", "param"}:
        raise SystemExit(f"--heads must list some of rec, loc, param; got {args.heads!r}")
    fold_classes = {f.name: f.n_params + 1 for f in folds if f.has_head}
    if "param" in heads and not fold_classes:
        print(f"note: no fold in {fold_names} has a parameter head; 'param' is ignored", flush=True)
    n_losses = ("rec" in heads) + ("loc" in heads) + (len(fold_classes) if "param" in heads else 0)
    if n_losses == 0:
        raise SystemExit("nothing to train: enable rec or loc, or use a fold with a parameter head")

    # Encoder initialisation depends only on the seed (it is built before the heads), so arms
    # that share a seed start from the same encoder weights.
    torch.manual_seed(args.seed)
    model = TFPP2D(
        n_grid=args.n, fold_classes=fold_classes, head_mode=args.head_mode,
        decoder=args.decoder, dec_depth=args.dec_depth, dec_dim=args.dec_dim,
        img_size=size, patch=args.patch, in_ch=in_ch,
        dim=args.dim, depth=args.depth, heads=args.attn_heads, rec_heads=2 if args.fold_decoders else 1,
    ).to(dev)
    enc_params = list(model.enc.parameters())
    fold_ema = {}

    decay, no_decay = [], []
    for prm in model.parameters():
        (no_decay if prm.ndim <= 1 else decay).append(prm)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.wd}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95),
    )
    N = data["xtr"].shape[0]
    steps_per_epoch = max(1, N // args.bs)
    total_steps = args.epochs * steps_per_epoch
    warm = args.warmup * steps_per_epoch
    if args.sched == "cosine":
        def lr_factor(t):
            if t < warm:
                return (t + 1) / warm
            return 0.5 * (1 + math.cos(math.pi * min(1.0, (t - warm) / max(1, total_steps - warm))))
    else:
        def lr_factor(t):  # closed form of CosineAnnealingLR(T_max=epochs); periodic beyond T_max
            return 0.5 * (1 + math.cos(math.pi * t / args.epochs))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)

    # Separate generators: data order and base augmentation are identical across arms that
    # share a seed; arms that differ only in heads also share every perturbation draw.
    g_order = torch.Generator().manual_seed(1000 * args.seed + 1)
    g_aug = torch.Generator(device=dev).manual_seed(1000 * args.seed + 2)
    g_pert = torch.Generator(device=dev).manual_seed(1000 * args.seed + 3)

    groups = [("embed", list(model.enc.embed.parameters()))] + [
        (f"block{i}", list(b.parameters())) for i, b in enumerate(model.enc.blocks, start=1)
    ]

    config = {**vars(args), "scheme": scheme, "folds_used": fold_names, "fold_classes": fold_classes,
              "fold_rates": fold_rates, "steps_per_epoch": steps_per_epoch, "device_type": dev.type,
              "amp_dtype": str(amp_dtype), "image_size": size, "in_ch": in_ch, "px_scale": px}
    (out / "config.json").write_text(json.dumps(config, indent=2))
    hist_file = open(out / "history.jsonl", "w")
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    history, step, train_time, stop = [], 0, 0.0, False
    best_loss, best_epoch, best_state = float("inf"), None, None
    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        perm = torch.randperm(N, generator=g_order).to(dev)
        acc, gc_sum, gc_n, n_it = {}, {}, 0, 0
        fg_sum, fg_n, fsum, fcnt = {}, 0, {}, {}
        for it in range(steps_per_epoch):
            idx = perm[it * args.bs : (it + 1) * args.bs]
            x = augment(data["xtr"][idx], g_aug, flip=data.get("flip", True))
            if args.aniso_sigma > 0:
                x = gaussian_blur(x, args.aniso_sigma * px, axis="x")
            views = perturber(x, g_pert, epoch)
            xin = normalize(torch.cat([v["x"] for v in views]), data)
            target = normalize(torch.cat([v["target"] for v in views]), data)
            sel = torch.cat([v["sel"] for v in views])
            labels = {f: torch.cat([v["labels"][f] for v in views]) for f in views[0]["labels"]}

            with autocast_ctx(dev, amp_dtype):
                o = model(xin)
            losses = {}
            wfold = {}
            if "rec" in heads:
                if args.rec_scope == "masked":
                    pix = patch_to_pixel_mask(sel, args.n, x.shape[-1])
                else:
                    pix = torch.ones_like(xin[:, :1])
                rec_out = o["rec"]
                if per_fold:
                    fpix = {f: patch_to_pixel_mask(labels[f] > 0, args.n, x.shape[-1]) * pix for f in fold_names}
                    if args.fold_decoders:  # every pixel from the decoder of the fold that damaged its patch
                        rec_out = o["rec_all"][0]
                        rec_out = torch.where(fpix[fold_names[1]].bool().expand_as(rec_out), o["rec_all"][1], rec_out)
                    n_all = pix.sum().clamp_min(1e-6)
                    for f in fold_names:
                        if fpix[f].sum() > 0:
                            lf = charbonnier_on_mask(rec_out, target, fpix[f])
                            wfold[f] = (lf, fpix[f].sum() / n_all)  # loss and its pixel share
                if args.fold_loss_norm and wfold:
                    terms = []
                    for f, (lf, share) in wfold.items():
                        v = float(lf.detach())
                        fold_ema[f] = v if f not in fold_ema else args.fold_norm_beta * fold_ema[f] + (1 - args.fold_norm_beta) * v
                        terms.append(share * lf / max(fold_ema[f], 1e-8))
                    losses["rec"] = sum(terms)
                else:
                    losses["rec"] = charbonnier_on_mask(rec_out, target, pix)
            if "loc" in heads:
                losses["loc"] = localization_bce(o["loc"], sel)
            if "param" in heads:
                for f in fold_classes:
                    losses[f"par_{f}"] = parameter_ce(o["par"][f], labels[f], args.smoothing)
            weights = {"rec": args.lam_rec, "loc": args.lam_loc}
            total = sum(weights.get(k, args.lam_par) * v for k, v in losses.items())

            if args.gradcos_every and step % args.gradcos_every == 0 and len(losses) >= 2:
                for k, v in grad_cosines(losses, groups).items():
                    gc_sum[k] = gc_sum.get(k, 0.0) + v
                gc_n += 1
            if args.fold_grads and step % args.fold_grads == 0 and len(wfold) == 2:
                for k, v in fold_grad_stats({f: share * lf for f, (lf, share) in wfold.items()}, groups).items():
                    fg_sum[k] = fg_sum.get(k, 0.0) + v
                fg_n += 1

            opt.zero_grad(set_to_none=True)
            pc = None
            if args.pcgrad and len(wfold) == 2 and set(losses) == {"rec"}:
                pc = pcgrad_step([share * lf for lf, share in wfold.values()], enc_params)
            scaler.scale(total).backward()
            if pc is not None:  # decoder gradients from the plain backward, encoder ones from PCGrad
                for p_, g_ in zip(enc_params, pc["grads"]):
                    p_.grad = g_
                _add(acc, "pc_cos", pc["cos"])
                _add(acc, "pc_conflict", pc["conflict"])
            if args.clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            n_it += 1

            with torch.no_grad():
                _add(acc, "loss", total)
                for k, v in losses.items():
                    _add(acc, f"loss_{k}", v)
                if "loc" in heads:
                    _add(acc, "acc_loc", localization_balanced_acc(o["loc"].float(), sel))
                if "param" in heads:
                    for f in fold_classes:
                        _add(acc, f"acc_par_{f}", parameter_acc(o["par"][f].float(), labels[f]))
                _add(acc, "sel_rate", sel.float().mean())
                for f in fold_names:  # per-fold losses: summed with a count, as a fold can miss a batch
                    if f in wfold:
                        fsum[f] = fsum.get(f, 0.0) + wfold[f][0].detach().float()
                        fcnt[f] = fcnt.get(f, 0) + 1
            if args.max_steps and step >= args.max_steps:
                stop = True
                break

        if args.sched == "repo":
            sched.step()  # the 3D code also steps once per epoch
        if use_cuda:
            torch.cuda.synchronize()
        dt = time.time() - t0
        train_time += dt
        rec = {"epoch": epoch + 1, "step": step, "time_s": round(dt, 3), "lr": opt.param_groups[0]["lr"]}
        rec.update({k: float(v) / n_it for k, v in acc.items()})
        if gc_n:
            rec["gradcos"] = {k: v / gc_n for k, v in gc_sum.items()}
        if fg_n:
            rec["foldgrad"] = {k: v / fg_n for k, v in fg_sum.items()}
        for f in fsum:
            rec[f"loss_fold_{f}"] = float(fsum[f]) / fcnt[f]
        if fold_ema:
            rec["fold_ema"] = dict(fold_ema)
        last = stop or epoch + 1 == args.epochs
        if args.eval_every and ((epoch + 1) % args.eval_every == 0 or last):
            ftr, _ = extract_features(model.enc, data["xtr"], data["mean"], data["std"], amp_dtype)
            fte, _ = extract_features(model.enc, data["xte"], data["mean"], data["std"], amp_dtype)
            rec["knn"] = knn_accuracy(ftr, data["ytr"], fte, data["yte"], data["n_cls"])
        history.append(rec)
        if args.save_best and rec["loss"] < best_loss:  # the 3D code's rule for best.pt
            best_loss, best_epoch = rec["loss"], epoch + 1
            best_state = {k: v.detach().clone() for k, v in model.enc.state_dict().items()}
        hist_file.write(json.dumps(rec) + "\n")
        hist_file.flush()
        shown = " ".join(f"{k} {rec[k]:.4f}" for k in rec if k.startswith(("loss", "acc_")) or k == "knn")
        print(f"[{out.name}] ep {epoch + 1}/{args.epochs} {shown} lr {rec['lr']:.2e} {dt:.1f}s", flush=True)
        if args.save_every and (epoch + 1) % args.save_every == 0:
            torch.save(model.enc.state_dict(), out / f"encoder_ep{epoch + 1}.pt")
        if stop:
            break
    hist_file.close()

    peak_gb = torch.cuda.max_memory_allocated() / 2**30 if use_cuda else 0.0
    torch.save(model.enc.state_dict(), out / "encoder_final.pt")
    metrics = evaluate_encoder(model.enc, data, amp_dtype, mode=args.final_eval)
    best = {}
    if best_state is not None:
        torch.save(best_state, out / "encoder_best.pt")
        best_enc = copy.deepcopy(model.enc)
        best_enc.load_state_dict(best_state)
        best = {"best_epoch": best_epoch, "best_loss": best_loss,
                "metrics_best": evaluate_encoder(best_enc, data, amp_dtype, mode=args.final_eval)}
    results = {
        "name": out.name,
        "config": config,
        "metrics": metrics,
        **best,
        "final_pretext": {k: v for k, v in history[-1].items() if k.startswith(("loss", "acc_"))},
        "epochs_run": len(history),
        "steps": step,
        "train_time_s": train_time,
        "time_per_epoch_s": train_time / max(1, len(history)),
        "peak_mem_gb": peak_gb,
        "n_params_encoder": sum(p.numel() for p in model.enc.parameters()),
        "n_params_total": sum(p.numel() for p in model.parameters()),
        "torch": torch.__version__,
        "device_name": torch.cuda.get_device_name(0) if use_cuda else "cpu",
    }
    tmp = out / "results.json.tmp"
    tmp.write_text(json.dumps(results, indent=2))
    tmp.replace(out / "results.json")
    print(f"[{out.name}] done: " + json.dumps({k: (v if not isinstance(v, dict) else v.get('test')) for k, v in metrics.items()}), flush=True)
    return results


if __name__ == "__main__":
    main()
