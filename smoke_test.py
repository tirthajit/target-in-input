#!/usr/bin/env python
"""Run this first on each machine: about fifteen minutes on CPU, a few on a GPU.

    python smoke_test.py                 # CPU
    python smoke_test.py --device cuda   # also exercises the GPU path (CUDA or ROCm)
    python smoke_test.py --only main_registry,main_pipeline          # a subset, by check name
    python smoke_test.py --datasets organamnist64,octmnist64,tinyimagenet      # also loads and converts those
    python smoke_test.py --datasets msb_promise12,msb_fhpsaop,msb_mosmedplus   # checks and caches the MedSegBench files

Synthetic data and temporary folders only, except --datasets, which reads (or downloads into) the
data root from paths.json and leaves the converted datasets in its cache folder for the real runs.

Unit checks on the corruptions (including patch jitter and the per-corruption shares), resolution
scaling, the decoders, the model and losses, and the job lists of every phase; then tiny end-to-end
runs on synthetic data, at 32 x 32 RGB and at 64 x 64 with one channel: training with every scheme and
option the experiments use, checkpoint evaluation (probes, layer-wise probes, blob probe, fine-tuning,
the whitened k-NN, floors), the local restorers, the launcher's dry runs, the copy fold, per-corruption
decoders and gradient logs, PCGrad, one run of every Phase 3 group, the segmentation pipeline
(pretraining arms and seg_eval.py) on a synthetic segmentation set, the main study's job list and the
asset script. Prints one line per check and ends with ALL CHECKS PASSED; exits non-zero otherwise.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import train  # noqa: E402
from tfpp2d.losses import charbonnier_on_mask, localization_bce, parameter_ce  # noqa: E402
from tfpp2d.model import TFPP2D, ViTEncoder  # noqa: E402
from tfpp2d.perturb import (  # noqa: E402
    Blur,
    Erase,
    Intensity,
    Noise,
    PerturbConfig,
    Perturber,
    Rotate,
    Shuffle,
    intensity_curve,
    jitter_patches,
    patch_to_pixel_mask,
    patchify,
    unpatchify,
)

CHECKS = []


def check(fn):
    CHECKS.append(fn)
    return fn


@check
def patch_roundtrip(dev, tmp):
    x = torch.rand(2, 3, 32, 32, device=dev)
    for n in (2, 4, 8):
        s = 32 // n
        p = patchify(x, n)
        assert p.shape == (2, n * n, 3, s, s)
        assert torch.equal(unpatchify(p, n), x)
        a, c = n - 1, 1  # patch in the last row, second column
        assert torch.equal(p[:, a * n + c], x[:, :, a * s : (a + 1) * s, c * s : (c + 1) * s]), "patch order"
        m = torch.zeros(2, n * n, dtype=torch.bool, device=dev)
        m[0, a * n + c] = True
        pix = patch_to_pixel_mask(m, n, 32)
        assert pix[0, 0, a * s : (a + 1) * s, c * s : (c + 1) * s].all() and pix.sum() == s * s


@check
def rotation_group(dev, tmp):
    q = torch.rand(1, 3, 8, 8, device=dev)
    outs = [q] + [Rotate.op(q, k) for k in range(1, 8)]
    for i in range(8):
        for j in range(i + 1, 8):
            assert not torch.equal(outs[i], outs[j]), f"symmetries {i} and {j} coincide"
    for k in range(1, 8):
        assert torch.equal(Rotate.op(Rotate.op(q, k), Rotate.inverse_label(k)), q), f"inverse of {k}"
    assert Rotate("d4").n_params == 7 and Rotate("c4").n_params == 3


@check
def intensity_curves(dev, tmp):
    x = torch.linspace(0, 1, 201, device=dev)
    for k in range(1, 5):
        y = intensity_curve(x, k)
        assert (y[1:] >= y[:-1] - 1e-6).all(), f"curve {k} not monotone"
        assert y.min() >= -1e-6 and y.max() <= 1 + 1e-6, f"curve {k} leaves [0, 1]"
    q = torch.rand(4, 3, 8, 8, device=dev)
    assert torch.allclose(Intensity(0.0).apply(q, torch.full((4,), 2, device=dev), None), q)


@check
def commutation(dev, tmp):
    g = torch.Generator(device=dev).manual_seed(0)
    q = torch.rand(16, 3, 8, 8, device=dev)
    li = torch.randint(1, 5, (16,), generator=g, device=dev)
    lr = torch.randint(1, 8, (16,), generator=g, device=dev)
    R, I, G = Rotate(), Intensity(1.0), Blur(1.0)
    assert torch.allclose(I.apply(R.apply(q, lr, g), li, g), R.apply(I.apply(q, li, g), lr, g), atol=1e-6), \
        "R and I should commute exactly"
    ones = torch.ones(16, dtype=torch.long, device=dev)
    assert (I.apply(G.apply(q, ones, g), li, g) - G.apply(I.apply(q, li, g), ones, g)).abs().max() > 1e-3, \
        "I and G should not commute"


@check
def shuffle_keeps_window_values(dev, tmp):
    g = torch.Generator(device=dev).manual_seed(0)
    for scale, s in ((1, 8), (2, 16)):  # 8-px patches at 32 x 32; 16-px patches at 64 x 64
        q = torch.rand(6, 3, s, s, device=dev)
        fold = Shuffle(1.0, scale=scale)
        assert fold.win == {k: w * scale for k, w in Shuffle.windows.items()}
        for k, w in fold.win.items():
            out = fold.apply(q, torch.full((6,), k, device=dev), g)
            gg = s // w

            def windows(z):
                return z.reshape(6, 3, gg, w, gg, w).permute(0, 1, 2, 4, 3, 5).reshape(6, 3, -1, w * w).sort(-1).values

            assert torch.equal(windows(out), windows(q)), "shuffle must only permute pixels inside each window"
            assert not torch.equal(out, q)


@check
def paths_resolution(dev, tmp):
    """Data and output roots from paths.json and environment variables, per-dataset subfolders,
    and the old flat ./data layout."""
    import os

    from tfpp2d import paths

    saved = {k: os.environ.get(k) for k in ("TFPP_DATA", "TFPP_OUT", "TFPP_CACHE", "TFPP_PATHS")}
    try:
        for k in saved:
            os.environ.pop(k, None)
        data, out = tmp / "pdata", tmp / "pout"
        (data / "cifar" / "cifar-10-batches-py").mkdir(parents=True)
        (data / "medmnist").mkdir()
        (data / "medmnist" / "organamnist_64.npz").write_bytes(b"")
        cfgf = tmp / "paths_test.json"
        cfgf.write_text(json.dumps({"data_root": str(data), "out_root": str(out),
                                    "dataset_dirs": {"tinyimagenet": "tiny"}}))
        os.environ["TFPP_PATHS"] = str(cfgf)
        paths.reload()
        assert paths.data_root() == str(data)
        assert paths.dataset_dir("cifar10") == data / "cifar"
        assert paths.dataset_dir("organamnist64") == data / "medmnist"
        assert paths.dataset_dir("tinyimagenet") == data / "tiny", "missing data goes to its subfolder"
        assert paths.out_path("runs/phase1") == out / "runs" / "phase1"
        assert paths.out_path(str(tmp / "abs")) == tmp / "abs", "absolute paths pass through"
        assert paths.cache_dir() == out / "cache"
        flat = tmp / "flat"  # the old layout, files straight in the data root
        (flat / "cifar-100-python").mkdir(parents=True)
        assert paths.dataset_dir("cifar100", str(flat)) == flat
        assert paths.data_root("/x") == "/x", "a command-line root wins"
        os.environ["TFPP_DATA"] = str(tmp / "envdata")
        assert paths.data_root(None, "./data") == str(tmp / "envdata"), "the variable beats the file"
        os.environ.pop("TFPP_DATA")
        assert paths.data_root(None, "./data") == str(data), "the file beats the root a run recorded"
        rows = paths.main(["--datasets", "cifar10,tinyimagenet"])
        assert [r[2] for r in rows] == [True, False]
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        paths.reload()


@check
def resolution_scaling(dev, tmp):
    """At 32 x 32 nothing changes; at 64 x 64 every spatial knob doubles."""
    import argparse

    from tfpp2d.data import augment
    from tfpp2d.evaluate import make_blob_set
    from tfpp2d.perturb import build_fold

    for H, pad in ((32, 4), (64, 8)):  # augmentation padding defaults to H / 8
        x = (torch.rand(5, 1, H, H, device=dev) * 255).to(torch.uint8)
        a = augment(x, torch.Generator(device=dev).manual_seed(0))
        b = augment(x, torch.Generator(device=dev).manual_seed(0), pad=pad)
        assert torch.equal(a, b), f"default padding at {H} x {H} should be {pad}"
    ns = argparse.Namespace(blur_sigma=1.0, shuffle_frac=1.0)
    mean = torch.zeros(1)
    assert build_fold("G", ns, mean).sigma == 1.0 and build_fold("G", ns, mean, px=2).sigma == 2.0
    assert build_fold("S", ns, mean).win == {1: 2, 2: 4} and build_fold("S", ns, mean, px=2).win == {1: 4, 2: 8}
    # jitter of 2 reference pixels at 64 x 64 shifts every patch by up to 4 px
    x = torch.rand(2, 1, 64, 64, device=dev)
    y = jitter_patches(x, 4, 4, torch.Generator(device=dev).manual_seed(0))
    s, r = 16, range(-4, 5)
    for b in range(2):
        for i in range(4):
            for j in range(4):
                core = y[b, :, i * s + 4 : (i + 1) * s - 4, j * s + 4 : (j + 1) * s - 4]
                hits = [(dy, dx) for dy in r for dx in r if torch.equal(
                    core, x[b, :, i * s + 4 + dy : (i + 1) * s - 4 + dy, j * s + 4 + dx : (j + 1) * s - 4 + dx])]
                assert len(hits) == 1, f"patch ({i}, {j}) is not one copy of the original shifted by at most 4 px"
    # blob probe: centres at least 2 px * px inside their cell, one grey level on one channel
    imgs, lab = make_blob_set(torch.zeros(64, 1, 64, 64, dtype=torch.uint8, device=dev), seed=3, n=4, px=2)
    assert imgs.shape == (64, 1, 64, 64) and lab.shape == (64, 16)
    for i in range(64):
        if lab[i].any() and imgs[i].max() > 20:
            cy, cx = divmod(int(lab[i].nonzero()[0]), 4)
            yy, xx = divmod(int(imgs[i, 0].float().argmax()), 64)
            assert cy * 16 + 3 <= yy <= cy * 16 + 12 and cx * 16 + 3 <= xx <= cx * 16 + 12, (i, yy, xx, cy, cx)


@check
def schemes(dev, tmp):
    x = torch.rand(8, 3, 32, 32, device=dev)
    folds = [Rotate(), Intensity(1.0)]
    for scheme in ("stack", "split", "mix", "branch", "schedule"):
        g = torch.Generator(device=dev).manual_seed(1)
        views = Perturber(PerturbConfig(n=4, p=0.5, scheme=scheme, switch_epoch=5), folds)(x, g, epoch=0)
        assert len(views) == (2 if scheme == "branch" else 1)
        for v in views:
            assert v["x"].shape == x.shape and v["sel"].shape == (8, 16)
            la, lb = v["labels"]["R"] > 0, v["labels"]["I"] > 0
            touched = la | lb
            assert not (touched & ~v["sel"]).any(), f"{scheme}: a fold touched an unselected patch"
            if scheme == "stack":
                assert torch.equal(la, v["sel"]) and torch.equal(lb, v["sel"])
            if scheme in ("split", "mix"):
                assert not (la & lb).any() and torch.equal(touched, v["sel"])
            if scheme == "mix":
                assert not (la.any(1) & lb.any(1)).any(), "mix: one fold per image"
            if scheme == "schedule":
                assert not lb.any() and torch.equal(la, v["sel"])
            px, p0 = patchify(v["x"], 4), patchify(x, 4)
            assert torch.equal(px[~v["sel"]], p0[~v["sel"]]), f"{scheme}: unselected patches changed"
    g = torch.Generator(device=dev).manual_seed(1)
    late = Perturber(PerturbConfig(n=4, p=0.5, scheme="schedule", switch_epoch=5), folds)(x, g, epoch=5)[0]
    assert not (late["labels"]["R"] > 0).any() and torch.equal(late["labels"]["I"] > 0, late["sel"])


@check
def seam_controls(dev, tmp):
    x = torch.rand(4, 3, 32, 32, device=dev)
    for seam in ("feather", "ring"):
        g = torch.Generator(device=dev).manual_seed(3)
        v = Perturber(PerturbConfig(n=4, p=0.5, seam=seam, seam_width=1), [Rotate()])(x, g)[0]
        assert v["x"].shape == x.shape and torch.isfinite(v["x"]).all()
        if seam == "feather":
            px, p0 = patchify(v["x"], 4), patchify(x, 4)
            assert torch.equal(px[~v["sel"]], p0[~v["sel"]])
        else:
            inner = v["x"][:, :, 2:6, 2:6]  # interior of the first patch: never inside the blurred ring
            g2 = torch.Generator(device=dev).manual_seed(3)
            raw = Perturber(PerturbConfig(n=4, p=0.5), [Rotate()])(x, g2)[0]["x"]
            assert torch.equal(inner, raw[:, :, 2:6, 2:6])


@check
def jitter_seams(dev, tmp):
    x = torch.rand(4, 3, 32, 32, device=dev)
    assert torch.equal(jitter_patches(x, 4, 0, torch.Generator(device=dev).manual_seed(0)), x), "j = 0 is the identity"
    y = jitter_patches(x, 4, 1, torch.Generator(device=dev).manual_seed(0))
    assert y.shape == x.shape and not torch.equal(y, x)
    s, shifts = 8, set()
    for b in range(4):
        for r in range(4):
            for c in range(4):
                # the patch's inner 6 x 6 pixels never reach the image border, so they must equal the
                # original shifted by exactly one offset in {-1, 0, 1}^2
                core = y[b, :, r * s + 1 : (r + 1) * s - 1, c * s + 1 : (c + 1) * s - 1]
                hits = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if torch.equal(
                    core, x[b, :, r * s + 1 + dy : (r + 1) * s - 1 + dy, c * s + 1 + dx : (c + 1) * s - 1 + dx])]
                assert len(hits) == 1, f"patch ({r}, {c}) of image {b} is not one shifted copy of the original"
                shifts.add(hits[0])
    assert len(shifts) > 1, "shifts should vary across patches"
    pert = Perturber(PerturbConfig(n=4, p=0.5, seam="jitter", seam_width=1), [Rotate()])
    v = pert(x, torch.Generator(device=dev).manual_seed(5))[0]
    pt, p0 = patchify(v["x"], 4), patchify(v["target"], 4)
    assert torch.equal(pt[~v["sel"]], p0[~v["sel"]]), "unselected patches must equal the jittered target"
    assert not torch.equal(pt[v["sel"]], p0[v["sel"]]), "selected patches must be perturbed"
    assert not torch.equal(v["target"], x), "under jitter the target is the jittered image"
    v0 = Perturber(PerturbConfig(n=4, p=0.5), [Rotate()])(x, torch.Generator(device=dev).manual_seed(5))[0]
    assert torch.equal(v0["target"], x), "without jitter the target is the input"


@check
def jitter_context(dev, tmp):
    """Phase 1b: jitter that leaves the damaged patches in place; Phase 1's random stream unchanged."""
    x = torch.rand(4, 3, 32, 32, device=dev)
    keep = torch.zeros(4, 16, dtype=torch.bool, device=dev)
    keep[:, ::3] = True
    y = jitter_patches(x, 4, 2, torch.Generator(device=dev).manual_seed(0), keep=keep)
    y_all = jitter_patches(x, 4, 2, torch.Generator(device=dev).manual_seed(0))
    py, p0, pa = patchify(y, 4), patchify(x, 4), patchify(y_all, 4)
    assert torch.equal(py[keep], p0[keep]), "kept patches must not move"
    assert torch.equal(py[~keep], pa[~keep]), "the other patches move exactly as without keep (same draws)"
    assert not torch.equal(py[~keep], p0[~keep])
    pert = Perturber(PerturbConfig(n=4, p=0.3, seam="jitter", seam_width=2, jitter_scope="context"),
                     [Erase(torch.full((3,), 0.5, device=dev))])
    v = pert(x, torch.Generator(device=dev).manual_seed(4))[0]
    pt = patchify(v["target"], 4)
    assert v["sel"].any() and torch.equal(pt[v["sel"]], p0[v["sel"]]), "a damaged patch's target stays in place"
    assert not torch.equal(pt[~v["sel"]], p0[~v["sel"]]), "undamaged patches are jittered"
    assert torch.equal(patchify(v["x"], 4)[~v["sel"]], pt[~v["sel"]]), "undamaged input patches equal the target"
    assert (patchify(v["x"], 4)[v["sel"]] == 0.5).all(), "damaged patches are erased"
    try:
        Perturber(PerturbConfig(n=4, p=0.3, scheme="branch", seam="jitter", jitter_scope="context"), [Rotate(), Rotate()])
        raise AssertionError("context jitter must refuse the two-view scheme")
    except ValueError:
        pass
    # the rewritten sampler draws as Phases 0-1 did: jitter offsets, one uniform per patch, then the fold
    for seam in ("none", "jitter"):
        g1, g2 = torch.Generator(device=dev).manual_seed(7), torch.Generator(device=dev).manual_seed(7)
        v = Perturber(PerturbConfig(n=4, p=0.3, seam=seam, seam_width=1), [Rotate()])(x, g1)[0]
        xj = jitter_patches(x, 4, 1, g2) if seam == "jitter" else x
        sel = torch.rand((4, 16), generator=g2, device=dev) < 0.3
        ib, ip = sel.nonzero(as_tuple=True)
        pts = patchify(xj, 4).clone()
        k = Rotate().sample(ib.numel(), g2)
        pts[ib, ip] = Rotate().apply(pts[ib, ip], k, g2)
        assert torch.equal(v["sel"], sel) and torch.equal(v["x"], unpatchify(pts, 4)), f"Phase 1 draws changed ({seam})"


@check
def fold_shares(dev, tmp):
    """Phase 2: with fold_p every fold keeps its own share of patches, under every scheme."""
    x = torch.rand(256, 3, 32, 32, device=dev)
    folds = {"M": Erase(torch.full((3,), 0.5, device=dev)), "N": Noise(0.05), "S": Shuffle(1.0), "R": Rotate(),
             "I": Intensity(1.0)}

    def views(a, b, scheme, rates, epoch=0, p=0.3, **kw):
        cfg = PerturbConfig(n=4, p=p, scheme=scheme, fold_p=rates, switch_epoch=5, **kw)
        return Perturber(cfg, [folds[a], folds[b]])(x, torch.Generator(device=dev).manual_seed(11), epoch)

    def share(m):
        return float(m.float().mean())

    def close(v, want, n=None):
        """A share of n independent draws (default: every patch of x) lies within five standard errors."""
        n = n or x.shape[0] * 16
        tol = 5 * math.sqrt(want * (1 - want) / n)
        assert abs(v - want) <= tol, (v, want, round(tol, 4))

    v = views("M", "N", "split", {"M": 0.3, "N": 1.0})[0]  # 30% erased, the other 70% noised
    m, n = v["labels"]["M"] > 0, v["labels"]["N"] > 0
    assert not (m & n).any() and v["sel"].all()
    close(share(m), 0.3), close(share(n), 0.7)
    v = views("N", "R", "split", {"N": 1.0, "R": 0.3})[0]  # the lower rate keeps its share
    close(share(v["labels"]["R"] > 0), 0.3), close(share(v["labels"]["N"] > 0), 0.7)
    v = views("M", "R", "split", {"M": 0.3, "R": 0.3})[0]  # they fit: 30% each, disjoint
    m, r = v["labels"]["M"] > 0, v["labels"]["R"] > 0
    assert not (m & r).any()
    close(share(m), 0.3), close(share(r), 0.3), close(share(v["sel"]), 0.6)
    v = views("S", "N", "stack", {"S": 0.5, "N": 1.0})[0]  # nested: the shuffled half is noised too
    sh, n = v["labels"]["S"] > 0, v["labels"]["N"] > 0
    assert n.all() and torch.equal(v["sel"], n)
    close(share(sh), 0.5)
    v = views("R", "I", "stack", {"R": 0.3, "I": 0.5})[0]
    r, i = v["labels"]["R"] > 0, v["labels"]["I"] > 0
    assert not (r & ~i).any(), "under Stack the lower rate's patches get both folds"
    close(share(r), 0.3), close(share(i), 0.5)
    # Mix: one fold per image (the first with probability split_frac, drawn after the per-patch
    # uniforms), each fold at its own share within its images. Checked draw for draw: 256 images
    # would pin the image share only to within about 0.03, one standard error.
    v = views("M", "N", "mix", {"M": 0.3, "N": 1.0}, split_frac=0.25)[0]
    g = torch.Generator(device=dev).manual_seed(11)  # the seed views() uses
    u = torch.rand((x.shape[0], 16), generator=g, device=dev)
    to_m = (torch.rand((x.shape[0], 1), generator=g, device=dev) < 0.25).expand(-1, 16)
    assert torch.equal(v["labels"]["M"] > 0, (u < 0.3) & to_m), "mix: the first fold on its images, at its share"
    assert torch.equal(v["labels"]["N"] > 0, ~to_m), "mix: the second fold on every other image, at its share"
    va, vb = views("M", "N", "branch", {"M": 0.3, "N": 1.0})
    close(share(va["labels"]["M"] > 0), 0.3)
    assert (vb["labels"]["N"] > 0).all() and not (va["labels"]["N"] > 0).any() and not (vb["labels"]["M"] > 0).any()
    early, late = views("R", "I", "schedule", {"R": 0.3, "I": 0.5})[0], views("R", "I", "schedule", {"R": 0.3, "I": 0.5}, 5)[0]
    close(share(early["labels"]["R"] > 0), 0.3), close(share(late["labels"]["I"] > 0), 0.5)
    assert not (early["labels"]["I"] > 0).any() and not (late["labels"]["R"] > 0).any()
    v = views("R", "I", "split", {}, p=0.5)[0]  # without fold_p, split shares p by split_frac, as before
    close(share(v["labels"]["R"] > 0), 0.25), close(share(v["labels"]["I"] > 0), 0.25)
    for bad in ({"G": 0.5}, {"R": 1.5}):
        try:
            views("R", "I", "split", bad)
            raise AssertionError(f"fold_p {bad} should be refused")
        except ValueError:
            pass


class _TokenIndex(nn.Module):  # every token "reconstructs" its own index
    def forward(self, t):
        B, N, _ = t.shape
        return torch.arange(N, device=t.device, dtype=t.dtype).view(1, N, 1).expand(B, N, 4 * 4 * 3).contiguous()


@check
def decoder_layout(dev, tmp):
    for decoder in ("mlp", "skip", "tf"):
        m = TFPP2D(n_grid=4, fold_classes={"R": 8}, decoder=decoder, dec_depth=1, dec_dim=64, img_size=32, patch=4,
                   in_ch=3, dim=64, depth=2, heads=2).to(dev)
        m.dec = _TokenIndex()
        rec = m(torch.rand(1, 3, 32, 32, device=dev))["rec"]
        p = patchify(rec, 8)  # one patch per token
        for j in range(64):
            assert (p[0, j] == j).all(), f"{decoder} decoder writes token pixels to the wrong place"


@check
def model_and_losses(dev, tmp):
    for decoder in ("mlp", "skip", "tf"):
        for mode in ("global", "token"):
            m = TFPP2D(n_grid=4, fold_classes={"R": 8, "I": 5}, head_mode=mode, decoder=decoder, dec_depth=1,
                       dec_dim=64, img_size=32, patch=4, in_ch=3, dim=64, depth=2, heads=2).to(dev)
            x = torch.randn(4, 3, 32, 32, device=dev)
            o = m(x)
            assert o["rec"].shape == (4, 3, 32, 32) and o["loc"].shape == (4, 16)
            assert o["par"]["R"].shape == (4, 16, 8) and o["par"]["I"].shape == (4, 16, 5)
            sel = torch.rand(4, 16, device=dev) < 0.3
            sel[0, 0] = True
            lab = torch.where(sel, torch.randint(1, 8, (4, 16), device=dev),
                              torch.zeros(4, 16, dtype=torch.long, device=dev))
            loss = (charbonnier_on_mask(o["rec"], x, patch_to_pixel_mask(sel, 4, 32))
                    + localization_bce(o["loc"], sel) + parameter_ce(o["par"]["R"], lab))
            loss.backward()
            assert torch.isfinite(loss) and m.enc.embed.weight.grad is not None, f"{decoder}/{mode}"
            empty = parameter_ce(o["par"]["R"].detach(), torch.zeros_like(lab))
            assert float(empty) == 0.0
    # pairing: an encoder's starting weights depend only on the seed, whatever the heads or decoder,
    # and evaluate_ckpt.py's random floor reproduces them
    states = []
    for decoder, folds in (("mlp", {"R": 8}), ("tf", {}), ("skip", {"R": 4})):
        torch.manual_seed(7)
        m = TFPP2D(n_grid=4, fold_classes=folds, decoder=decoder, img_size=32, patch=4, in_ch=3, dim=64, depth=2,
                   heads=2)
        states.append(m.enc.state_dict())
    torch.manual_seed(7)
    states.append(ViTEncoder(img_size=32, patch=4, in_ch=3, dim=64, depth=2, heads=2).state_dict())
    for st in states[1:]:
        assert all(torch.equal(st[k], states[0][k]) for k in st), "encoder initialisation must depend only on the seed"


@check
def phase1_registry(dev, tmp):
    from tfpp2d.phase1 import (B7_SPECS, IMAGE_SIZE, SECOND, SLICE_DATASETS, config_from_run, configs,
                               phase1_specs, token_size)

    assert len(phase1_specs("cifar10", set())) == 60
    for ds in SECOND:
        assert len(phase1_specs(ds, set())) == 39, ds
    cifar_keys = {c.key for c in configs("cifar10")}
    for ds in ("cifar10", *SLICE_DATASETS):
        if ds != "cifar10":
            assert {c.key for c in configs(ds)} <= cifar_keys, f"every {ds} setting must also be a CIFAR-10 setting"
        for c in configs(ds):  # each setting's training arguments map back to the same setting
            a = train.get_args(["--out", str(tmp / "x"), *c.train_args(1)])
            if a.patch <= 0:  # train.py resolves the token size once the images are loaded
                a.patch = token_size(IMAGE_SIZE[ds])
            pc = config_from_run({**vars(a), "scheme": "single", "folds_used": [a.folds.upper()]})
            assert pc is not None and pc.key == c.key and pc.dataset == ds, (ds, c.key, pc)
    for _, args in B7_SPECS:
        a = train.get_args(["--out", str(tmp / "x"), *args])
        assert config_from_run({**vars(a), "patch": 4, "scheme": "single", "folds_used": ["R"]}) is None


@check
def phase1b_phase2_registry(dev, tmp):
    from tfpp2d.phase1 import config_from_run, configs, configs_1b, phase1b_specs
    from tfpp2d.phase2 import PairConfig, missing_references, pair_configs, pair_from_run, phase2_specs

    assert len(phase1b_specs(set())) == 15 and len(phase1b_specs({"jitter"})) == 6
    keys = [c.key for c in configs_1b()]
    assert keys == ["noise_n4_p1_sig0", "noise_n4_p1_sig0.01", "noise_n4_p1_sig0.02", "erase_n4_p0.3_j2c",
                    "rotate_n4_p0.3_j2c"], keys
    assert not set(keys) & {c.key for c in configs("cifar10")}
    for c in configs_1b():  # training arguments map back to the same setting
        a = train.get_args(["--out", str(tmp / "x"), *c.train_args(1)])
        pc = config_from_run({**vars(a), "patch": 4, "scheme": "single", "folds_used": [a.folds.upper()]})
        assert pc == c and pc.phase == "1b" and c.run_name(2).startswith("p1b_"), (c, pc)
    assert len(phase2_specs("cifar10")) == 69 and len(phase2_specs("tinyimagenet")) == 72
    assert len(phase2_specs("cifar10", {"erase+noise"})) == 12 and len(phase2_specs("cifar10", {"stack"})) == 9
    assert not missing_references("cifar10")
    assert [c.key for c in missing_references("organamnist64")] == ["noise_n4_p1_sig0.05"]
    for pc in pair_configs("cifar10") + pair_configs("organamnist64"):
        a = train.get_args(["--out", str(tmp / "x"), *pc.train_args(1)])
        folds = [f.strip().upper() for f in a.folds.split(",")]
        cfg = {**vars(a), "folds_used": folds, "fold_rates": train.parse_fold_p(a.fold_p, folds)}
        assert pair_from_run(cfg) == pc, pc
        assert config_from_run({**cfg, "patch": 4}) is None, "a pair is not a Phase 1 setting"
    assert "stack" not in {pc.scheme for pc in pair_configs() if "M" in (pc.a, pc.b)}
    br = train.get_args(["--out", str(tmp / "x"), *PairConfig("M", "N", "branch").train_args(1)])
    assert (br.epochs, br.warmup) == (100, 5), "Branch runs half the epochs"
    for bad in ("M=0.3", "R=2", "R"):
        try:
            train.parse_fold_p(bad, ["R", "I"])
            raise AssertionError(f"--fold-p {bad} should be refused")
        except SystemExit:
            pass


def _strip_length(args: list) -> list:
    """A job's train.py arguments without --epochs/--warmup, so a tiny run keeps _tiny's length."""
    out, skip = [], False
    for a in args:
        if skip:
            skip = False
        elif a in ("--epochs", "--warmup"):
            skip = True
        else:
            out.append(a)
    return out


def _tiny(out, *extra, epochs="2", dataset="fake"):
    return ["--out", str(out), "--dataset", dataset, "--epochs", epochs, "--bs", "64", "--dim", "64", "--depth", "2",
            "--attn-heads", "2", "--eval-every", "1", "--gradcos-every", "5", "--warmup", "1", *extra]


@check
def end_to_end(dev, tmp):
    d = ["--device", dev.type]
    r = train.main(_tiny(tmp / "e2e_single", "--folds", "R", *d))
    assert {"knn", "linear", "linear_1pct", "linear_10pct", "knn_multi"} <= set(r["metrics"])
    hist = [json.loads(line) for line in (tmp / "e2e_single" / "history.jsonl").read_text().splitlines()]
    assert len(hist) == 2 and {"acc_loc", "acc_par_R", "gradcos", "knn"} <= set(hist[0])
    assert (tmp / "e2e_single" / "encoder_final.pt").exists()
    train.main(_tiny(tmp / "e2e_branch", "--folds", "R,I", "--scheme", "branch", "--final-eval", "knn", *d))
    train.main(_tiny(tmp / "e2e_stack", "--folds", "I,G", "--scheme", "stack", "--order", "BA", "--seam", "ring",
                     "--aniso-sigma", "1.0", "--sched", "repo", "--head-mode", "token", "--final-eval", "knn", *d))
    train.main(_tiny(tmp / "e2e_split", "--folds", "R,M", "--scheme", "split", "--final-eval", "none", *d))
    train.main(_tiny(tmp / "e2e_mix", "--folds", "N,S", "--scheme", "mix", "--heads", "rec", "--final-eval", "none", *d))
    train.main(_tiny(tmp / "e2e_schedule", "--folds", "G,N", "--scheme", "schedule", "--final-eval", "none", *d))


@check
def end_to_end_1b_2(dev, tmp):
    """Phase 1b's settings and every Phase 2 scheme with per-fold shares, through train.py."""
    from tfpp2d.phase1 import configs_1b
    from tfpp2d.phase2 import PairConfig

    d = ["--device", dev.type, "--final-eval", "none"]
    for c in configs_1b():
        train.main(_tiny(tmp / f"e2e1b_{c.key}", *c.train_args(1), *d, epochs="1"))
    cfg = json.loads((tmp / "e2e1b_erase_n4_p0.3_j2c" / "config.json").read_text())
    assert cfg["jitter_scope"] == "context" and cfg["seam"] == "jitter"
    for a, b, scheme in (("M", "N", "split"), ("S", "N", "stack"), ("N", "R", "mix"), ("M", "R", "branch"),
                         ("R", "I", "schedule")):
        out = tmp / f"e2e2_{a}{b}_{scheme}"
        r = train.main(_tiny(out, *_strip_length(PairConfig(a, b, scheme).train_args(1)), *d))
        assert r["config"]["fold_rates"] == PairConfig(a, b, scheme).fold_rates()
        hist = [json.loads(line) for line in (out / "history.jsonl").read_text().splitlines()]
        assert hist[-1]["sel_rate"] > 0 and math.isfinite(hist[-1]["loss"])


@check
def end_to_end_0b(dev, tmp):
    d = ["--device", dev.type]
    r = train.main(_tiny(tmp / "e2e_repo", "--folds", "R", "--decoder", "skip", "--rec-scope", "all", "--sched", "repo",
                         "--save-best", "--final-eval", "knn", *d))
    assert r["best_epoch"] in (1, 2) and {"knn", "knn_multi"} <= set(r["metrics_best"])
    assert (tmp / "e2e_repo" / "encoder_best.pt").exists()
    train.main(_tiny(tmp / "e2e_tf_jitter", "--folds", "R", "--decoder", "tf", "--dec-depth", "1", "--dec-dim", "64",
                     "--seam", "jitter", "--rot-group", "c4", "--final-eval", "none", *d))
    train.main(_tiny(tmp / "e2e_mim", "--folds", "M", "--p", "0.75", "--n", "8", "--heads", "rec", "--decoder", "tf",
                     "--dec-dim", "64", "--final-eval", "none", *d))
    r = train.main(_tiny(tmp / "e2e_norec", "--folds", "R", "--heads", "loc,param", "--final-eval", "none", *d))
    assert "loss_rec" not in r["final_pretext"] and "acc_par_R" in r["final_pretext"]


@check
def evaluate_checkpoints(dev, tmp):
    import evaluate_ckpt

    run = tmp / "e2e_repo"
    if not (run / "encoder_best.pt").exists():
        train.main(_tiny(run, "--folds", "R", "--save-best", "--final-eval", "none", "--device", dev.type))
    q = ["--device", dev.type, "--quick"]
    res = evaluate_ckpt.main(["--run", str(run), "--tasks", "probes,layers,blob,ft10,ft100,ft1", *q])
    assert {"probes", "layers", "blob", "ft10", "ft100", "ft1"} <= set(res)
    assert [k for k in res["layers"] if k != "seconds"] == ["embed", "block1", "block2", "final"]
    assert 0.0 <= res["blob"]["multi"]["auroc"] <= 1.0 and 0.0 <= res["ft10"]["test"] <= 1.0
    again = evaluate_ckpt.main(["--run", str(run), "--tasks", "blob", *q])
    assert again["blob"] == res["blob"], "a finished task must be skipped, not recomputed"
    best = evaluate_ckpt.main(["--run", str(run), "--which", "best", "--tasks", "blob", *q])
    assert (run / "eval_best.json").exists() and "blob" in best
    rnd = evaluate_ckpt.main(["--floor", "random", "--like", str(run), "--seed", "1", "--out",
                              str(tmp / "floors" / "random_s1"), "--tasks", "probes,blob,ft10", *q])
    assert {"probes", "blob", "ft10"} <= set(rnd)
    cfg = json.loads((tmp / "floors" / "random_s1" / "config.json").read_text())
    assert cfg["floor"] == "random" and cfg["heads"] == "" and cfg["seed"] == 1
    pix = evaluate_ckpt.main(["--floor", "pixels", "--like", str(run), "--out", str(tmp / "floors" / "pixels"),
                              "--tasks", "probes,blob,ft10", *q])
    assert {"probes", "blob"} <= set(pix) and "ft10" not in pix and "pixels" in pix["blob"]
    nd = evaluate_ckpt.main(["--run", str(run), "--tasks", "ft10_nodecay", *q])
    assert 0.0 <= nd["ft10_nodecay"]["test"] <= 1.0 and "ft10" in nd


@check
def end_to_end_64g(dev, tmp):
    """64 x 64 one-channel images: 8-px tokens, scaled knobs, every fold and the evaluation suite."""
    import evaluate_ckpt

    d = ["--device", dev.type]
    run = tmp / "e2e64_rot"
    r = train.main(_tiny(run, "--folds", "R", "--seam", "jitter", "--seam-width", "2", *d, epochs="1",
                         dataset="fake64g"))
    cfg = r["config"]
    assert (cfg["patch"], cfg["px_scale"], cfg["in_ch"], cfg["image_size"]) == (8, 2, 1, 64), cfg
    state = torch.load(run / "encoder_final.pt", map_location="cpu")
    assert tuple(state["embed.weight"].shape) == (64, 1, 8, 8)
    for extra in (["--folds", "M", "--n", "8", "--p", "0.5", "--heads", "rec"],
                  ["--folds", "S", "--heads", "rec,loc,param"],
                  ["--folds", "G", "--blur-sigma", "1.0"],
                  ["--folds", "N", "--p", "1"],
                  ["--folds", "I", "--n", "2"],
                  ["--folds", "R,M", "--scheme", "split", "--decoder", "tf", "--dec-dim", "64", "--dec-depth", "1"]):
        train.main(_tiny(tmp / f"e2e64_{extra[1].replace(',', '')}", *extra, "--final-eval", "none", *d,
                         epochs="1", dataset="fake64g"))
    q = ["--device", dev.type, "--quick"]
    res = evaluate_ckpt.main(["--run", str(run), "--tasks", "probes,layers,blob,ft10", *q])
    assert {"probes", "layers", "blob", "ft10"} <= set(res) and 0.0 <= res["blob"]["multi"]["auroc"] <= 1.0
    floors = tmp / "floors64"
    rnd = evaluate_ckpt.main(["--floor", "random", "--like", str(run), "--seed", "1", "--out",
                              str(floors / "random_s1"), "--tasks", "probes,ft10", *q])
    assert "ft10" in rnd
    pix = evaluate_ckpt.main(["--floor", "pixels", "--like", str(run), "--out", str(floors / "pixels"),
                              "--tasks", "probes,blob", *q])
    assert "pixels" in pix["blob"]


@check
def probes_64g(dev, tmp):
    """The local restorers on synthetic data with OrganAMNIST's settings at 64 x 64 (one channel)."""
    import solvability_probe

    keys = "erase_n8_p0.5,erase_n4_p0.3_j2,rotate_n4_p0.3,rotate_n4_p0.3_j2,shuffle_n4_p0.5_frac1,blur_n4_p1_sig1"
    rows = solvability_probe.main(["--dataset", "fake64g", "--configs-of", "organamnist64", "--keys", keys,
                                   "--margins", "0,2", "--n-train", "48", "--n-test", "24", "--epochs", "1",
                                   "--width", "32", "--max-crops", "3000", "--out", str(tmp / "solvability"),
                                   "--device", dev.type])
    assert len(rows) == 12 and all(r["dataset"] == "fake64g" for r in rows)
    assert {r["margin_px"] for r in rows} == {0, 4}, "a 2-reference-pixel margin is 4 px at 64 x 64"
    assert all(math.isfinite(r["restore_frac"]) and math.isfinite(r["residual_img"]) for r in rows)


@check
def solvability_probe_runs(dev, tmp):
    import solvability_probe

    keys = "erase_n8_p0.5,erase_n4_p0.3,erase_n4_p0.3_j2,rotate_n4_p0.3,rotate_n4_p0.3_j2,noise_n4_p1_sig0.15"
    rows = solvability_probe.main(["--dataset", "fake", "--configs-of", "cifar10", "--keys", keys, "--margins", "0,2",
                                   "--n-train", "64", "--n-test", "32", "--epochs", "1", "--width", "32",
                                   "--max-crops", "4000", "--out", str(tmp / "solvability"), "--device", dev.type])
    assert len(rows) == 12 and (tmp / "solvability" / "solvability_fake.csv").exists()
    by = {(r["key"], r["margin"]): r for r in rows}
    for r in rows:
        assert math.isfinite(r["restore_frac"]) and math.isfinite(r["residual_img"]) and r["pix_mse_img"] >= 0
    assert by[("noise_n4_p1_sig0.15", 2)]["detect_bal_acc"] == ""  # every patch perturbed: nothing to detect
    assert 0.0 <= by[("rotate_n4_p0.3", 2)]["detect_bal_acc"] <= 1.0
    assert by[("erase_n8_p0.5", 0)]["avg_dist"] > 0 and by[("rotate_n4_p0.3", 0)]["avg_dist"] == ""


@check
def probes_1b_2(dev, tmp):
    """Phase 1b's settings in the local restorers (merged into the table)."""
    import solvability_probe
    from tfpp2d.tables import read_rows

    keys = "noise_n4_p1_sig0,noise_n4_p1_sig0.01,erase_n4_p0.3_j2c,rotate_n4_p0.3_j2c"
    before = len(read_rows(tmp / "solvability" / "solvability_fake.csv"))
    rows = solvability_probe.main(["--dataset", "fake", "--configs-of", "cifar10", "--keys", keys, "--margins", "0,2",
                                   "--n-train", "64", "--n-test", "32", "--epochs", "1", "--width", "32",
                                   "--max-crops", "4000", "--out", str(tmp / "solvability"), "--device", dev.type])
    by = {(r["key"], r["margin"]): r for r in rows}
    assert by[("noise_n4_p1_sig0", 2)]["restore_frac"] == "" and math.isfinite(by[("erase_n4_p0.3_j2c", 2)]["restore_frac"])
    assert len(read_rows(tmp / "solvability" / "solvability_fake.csv")) == before + 8, "1b rows join the table"


@check
def launcher_dry_run(dev, tmp):
    for args, expected in ((["--phase", "0"], 29), (["--phase", "0b"], 87), (["--phase", "1"], 60),
                           (["--phase", "1", "--dataset", "organamnist64"], 39),
                           (["--phase", "1", "--dataset", "tinyimagenet"], 39), (["--phase", "1b"], 15),
                           (["--phase", "2"], 69), (["--phase", "2", "--dataset", "tinyimagenet"], 72)):
        res = subprocess.run([sys.executable, str(HERE / "launch.py"), *args, "--dry-run",
                              "--out", str(tmp / ("runs_" + "_".join(args[1::2])))], capture_output=True, text=True,
                             cwd=HERE)
        assert res.returncode == 0, res.stderr[-2000:]
        n = sum("train.py" in line for line in res.stdout.splitlines())
        assert n == expected, f"expected {expected} jobs for {' '.join(args)}, got {n}"
    # the phases whose job lists live under the output root: an empty root, so every job is listed
    env = {**__import__("os").environ, "TFPP_OUT": str(tmp / "launch_root")}
    seg6 = "erase,noise,rotate,erase+noise_mix,erase+rotate_mix,mim"
    for args, expected in ((["--phase", "3"], 93), (["--phase", "main"], 45), (["--phase", "main", "--subset", "seg"], 18),
                           (["--phase", "seg"], 81), (["--phase", "seg", "--subset", seg6], 54)):
        res = subprocess.run([sys.executable, str(HERE / "launch.py"), *args, "--dry-run"], capture_output=True,
                             text=True, cwd=HERE, env=env)
        assert res.returncode == 0, res.stderr[-2000:]
        n = sum("train.py" in line for line in res.stdout.splitlines())
        assert n == expected, f"expected {expected} jobs for {' '.join(args)}, got {n}"
    # a real launch with no output root configured stops before queueing anything (the unknown
    # --subset would stop it too, so nothing can start here even if the guard failed)
    env = {k: v for k, v in env.items() if k != "TFPP_OUT"}
    env["TFPP_PATHS"] = str(tmp / "no_paths.json")
    res = subprocess.run([sys.executable, str(HERE / "launch.py"), "--phase", "1b", "--subset", "no_such_group"],
                         capture_output=True, text=True, cwd=HERE, env=env)
    assert res.returncode != 0 and "No output root is set" in res.stderr, res.stderr[-1000:]


@check
def medseg_loader(dev, tmp):
    """MedSegBench loader (4 December 2026), on small synthetic files: grayscale CT stored as RGB with
    slightly unequal channels (MosMedPlus) becomes one channel; binary masks coded 0/1 in some images and
    0/255 in others become one foreground class; a colour set keeps three channels; the statistics are
    exact, stored with the cache and used by load_dataset."""
    import numpy as np
    from tfpp2d import data as D

    rng = np.random.default_rng(0)
    n, H = {"tr": 6, "va": 2, "ts": 3}, 64

    def write(path, x, m):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, train_images=x["tr"], train_label=m["tr"], val_images=x["va"], val_label=m["va"],
                 test_images=x["ts"], test_label=m["ts"])

    gray = {t: rng.integers(0, 256, (k, H, H), dtype=np.uint8) for t, k in n.items()}
    x, m, truth = {}, {}, {}
    for t, k in n.items():
        rgb = np.repeat(gray[t][..., None], 3, axis=-1).astype(np.int16)
        rgb[..., 0] = np.clip(rgb[..., 0] + rng.integers(-1, 2, (k, H, H)), 0, 255)  # lossy RGB storage
        x[t] = rgb.astype(np.uint8)
        truth[t] = rng.random((k, H, H)) < 0.2
        m[t] = truth[t].astype(np.uint8) * 255
        m[t][: k // 2] = truth[t][: k // 2]  # the first half coded 0/1, the rest 0/255
    # read and cache inside the temporary folder only, never in the real data or cache folders
    saved = (D.dataset_dir, D.cache_dir)
    D.dataset_dir, D.cache_dir = (lambda name, root=None: tmp / "msb_data"), (lambda: tmp / "msb_cache")
    try:
        write(tmp / "msb_data" / "mosmedplus_64.npz", x, m)
        d = D.load_dataset("msb_mosmedplus_64", None, "cpu")
        assert tuple(d["xtr"].shape) == (n["tr"], 1, H, H), d["xtr"].shape
        assert torch.equal(d["xtr"][:, 0], torch.from_numpy(gray["tr"])), "luma of the near-equal channels"
        assert d["n_seg"] == 2 and torch.equal(d["mtr"], torch.from_numpy(truth["tr"].astype(np.uint8)))
        assert torch.equal(d["mte"], torch.from_numpy(truth["ts"].astype(np.uint8)))
        ref = torch.from_numpy(gray["tr"]).double() / 255
        assert abs(float(d["mean"].flatten()[0]) - float(ref.mean())) < 1e-6
        assert abs(float(d["std"].flatten()[0]) - float(ref.std(unbiased=False))) < 1e-6
        assert (tmp / "msb_cache" / f"msb_mosmedplus_64_{D.MEDSEG_CACHE}.pt").exists()
        cached = D._load_cache(tmp / "msb_cache" / f"msb_mosmedplus_64_{D.MEDSEG_CACHE}.pt")
        assert "mean" in cached and "std" in cached, "the statistics are stored with the cache"
        # a colour set keeps its three channels
        col = {t: rng.integers(0, 256, (k, H, H, 3), dtype=np.uint8) for t, k in n.items()}
        write(tmp / "kvasir_64.npz", col, {t: truth[t].astype(np.uint8) for t in n})
        dk = D._medseg_build(tmp / "kvasir_64.npz", "kvasir")
        assert tuple(dk["xtr"].shape) == (n["tr"], 3, H, H)
        assert torch.equal(dk["xtr"], torch.from_numpy(col["tr"]).permute(0, 3, 1, 2))
    finally:
        D.dataset_dir, D.cache_dir = saved
    xx = torch.randint(0, 256, (40, 3, 48, 48), dtype=torch.uint8)
    mean, std = D.channel_stats(xx)
    xf = xx.double() / 255
    assert torch.allclose(torch.tensor(mean, dtype=torch.float64), xf.mean(dim=(0, 2, 3)), atol=1e-9)
    assert torch.allclose(torch.tensor(std, dtype=torch.float64), xf.std(dim=(0, 2, 3), unbiased=False), atol=1e-9)


def check_datasets(names):
    """Optional (--datasets): download, convert and summarise the named datasets, from the data root
    in paths.json (or TFPP_DATA)."""
    from tfpp2d.data import load_dataset
    from tfpp2d.paths import dataset_dir

    def fn(dev, tmp):
        for name in names:
            print(f"      {name}: reading {dataset_dir(name)}", flush=True)
            d = load_dataset(name, None, "cpu")
            C, H, W = d["xtr"].shape[1:]
            assert d["xtr"].dtype == torch.uint8 and H == W and H % 32 == 0 and d["xte"].shape[1:] == (C, H, W), name
            assert int(d["ytr"].max()) + 1 == d["n_cls"], name
            print(f"      {name}: train {tuple(d['xtr'].shape)}, test {tuple(d['xte'].shape)}, {d['n_cls']} classes, "
                  f"{C} channel(s) at {H} x {W}, mean {[round(v, 3) for v in d['mean'].flatten().tolist()]}, "
                  f"flips {'on' if d['flip'] else 'off'}")
            if d.get("seg"):
                counts = torch.bincount(d["mtr"].flatten().long(), minlength=d["n_seg"]).tolist()
                print(f"      {name}: segmentation, {d['n_seg']} classes incl. background, training pixels per "
                      f"class {counts}, validation split {'yes' if d.get('xva') is not None else 'no'}")

    fn.__name__ = "datasets_" + "_".join(names)
    return fn


# ------------------------------------------------------------------ Phase 3
def _strip(args: list, flags=("--epochs", "--warmup", "--dataset", "--budget", "--bs", "--patch", "--lr")) -> list:
    """A job's train.py arguments without the given flags (and their values)."""
    out, skip = [], False
    for a in args:
        if skip:
            skip = False
        elif a in flags:
            skip = True
        else:
            out.append(a)
    return out


@check
def phase3_units(dev, tmp):
    """Copy fold, per-fold decoders, the gradient diagnostics, PCGrad's projection, the segmentation pieces."""
    from tfpp2d.data import load_dataset
    from tfpp2d.perturb import Copy
    from tfpp2d.segment import LinearSeg, UNETRLite, seg_augment, seg_loss, seg_metrics

    g = torch.Generator(device=dev).manual_seed(0)
    x = torch.rand(8, 3, 32, 32, device=dev)
    pt = patchify(x, 4)
    assert torch.equal(Copy().apply(pt[0], torch.ones(pt.shape[1], dtype=torch.long, device=dev), g), pt[0])
    pert = Perturber(PerturbConfig(n=4, p=0.3, scheme="mix", fold_p={"M": 0.3, "C": 0.0}),
                     [Erase(torch.zeros(3, device=dev)), Copy()])
    v = pert(x, g)[0]
    hit = v["labels"]["M"] > 0
    assert not (v["labels"]["C"] > 0).any() and torch.equal(v["sel"], hit), "copy at rate 0 marks nothing"
    m = TFPP2D(n_grid=4, fold_classes={}, img_size=32, patch=4, in_ch=3, dim=64, depth=2, heads=2, rec_heads=2).to(dev)
    o = m(torch.randn(2, 3, 32, 32, device=dev))
    assert len(o["rec_all"]) == 2 and o["rec_all"][1].shape == (2, 3, 32, 32)
    assert "dec_extra.0.0.weight" in m.state_dict() and "dec.0.weight" in m.state_dict()
    # gradient diagnostics: identical losses -> cosine 1, log norm ratio 0; opposite -> -1
    w = nn.Parameter(torch.randn(5, device=dev))
    la, lb = (w * torch.arange(5.0, device=dev)).sum(), -(w * torch.arange(5.0, device=dev)).sum()
    st = train.fold_grad_stats({"a": la, "b": 2 * la}, [("w", [w])])
    assert abs(st["cos:encoder"] - 1) < 1e-5 and abs(st["lognorm:encoder"] + math.log10(2)) < 1e-5
    assert abs(train.fold_grad_stats({"a": la, "b": lb}, [("w", [w])])["cos:w"] + 1) < 1e-5
    # PCGrad: after projection neither gradient opposes the other
    a_ = torch.tensor([1.0, 0.0], device=dev)
    b_ = torch.tensor([-1.0, 1.0], device=dev)
    w2 = nn.Parameter(torch.zeros(2, device=dev))
    pc = train.pcgrad_step([(w2 * a_).sum(), (w2 * b_).sum()], [w2])
    ga = a_ - (a_ @ b_) / (b_ @ b_) * b_
    gb = b_ - (a_ @ b_) / (a_ @ a_) * a_
    assert torch.allclose(pc["grads"][0], ga + gb) and float(pc["conflict"]) == 1.0
    # segmentation: data, decoder, linear head, loss, augmentation, metrics
    d = load_dataset("fakeseg", None, dev)
    assert d["seg"] and d["n_seg"] == 3 and d["mtr"].shape == (96, 64, 64) and d["xtr"].shape == (96, 1, 64, 64)
    enc = ViTEncoder(img_size=64, patch=8, in_ch=1, dim=64, depth=4, heads=2).to(dev)
    xb = (d["xtr"][:4].float() / 255 - d["mean"]) / d["std"]
    for head in (UNETRLite(enc, 3).to(dev), LinearSeg(enc, 3).to(dev)):
        lg = head(enc, xb)
        assert lg.shape == (4, 3, 64, 64), lg.shape
        seg_loss(lg, d["mtr"][:4].long(), 3).backward()
    xa, ma = seg_augment(d["xtr"][:4].float() / 255, d["mtr"][:4].long(), torch.Generator(device=dev).manual_seed(1))
    assert xa.shape == (4, 1, 64, 64) and ma.shape == (4, 64, 64) and set(ma.unique().tolist()) <= {0, 1, 2}
    oracle = {"i": 0}

    def perfect(xb_):  # returns one-hot logits of the true masks, batch by batch
        i = oracle["i"]
        oracle["i"] += xb_.shape[0]
        return nn.functional.one_hot(d["mte"][i : i + xb_.shape[0]].long(), 3).permute(0, 3, 1, 2).float()

    met = seg_metrics(perfect, d["xte"], d["mte"], d, 3, bs=10)
    assert abs(met["dice"] - 1) < 1e-6 and abs(met["miou"] - 1) < 1e-6 and abs(met["dice_per_image"] - 1) < 1e-6


@check
def end_to_end_phase3(dev, tmp):
    """One run of every Phase 3 group through train.py (tiny, synthetic), with the per-fold logs."""
    from tfpp2d.phase3 import phase3_specs

    seen = {}
    for root, name, a in phase3_specs(seeds=(1,)):
        group = name.split("_")[1] if name.startswith("p3_") else root.rsplit("_", 1)[-1]
        if group in seen and not name.startswith("p3_dil"):
            continue
        seen[group] = name
        out = tmp / "p3" / name
        r = train.main(_tiny(out, *_strip(a), "--device", dev.type, "--final-eval", "none", epochs="1"))
        hist = [json.loads(line) for line in (out / "history.jsonl").read_text().splitlines()]
        h = hist[-1]
        assert math.isfinite(h["loss"]), name
        if "--fold-grads" in a and "copy0_" not in name and "schedule" not in name:
            assert "foldgrad" in h and {"cos:encoder", "lognorm:encoder", "cos:block1"} <= set(h["foldgrad"]), name
            assert any(k.startswith("loss_fold_") for k in h), name
        if "--pcgrad" in a:
            assert "pc_cos" in h and "pc_conflict" in h, name
        if "--fold-loss-norm" in a:
            assert set(h["fold_ema"]) == set(r["config"]["folds_used"]), name
    assert {"frac", "dil", "rev", "grads", "norm", "fdec", "pcgrad"} <= set(seen), seen


@check
def segmentation_pipeline(dev, tmp):
    """Segmentation pretraining arms on the synthetic set, seg_eval.py (run and floor), launcher."""
    import seg_eval
    from tfpp2d.phase3 import SEG_ARMS, seg_specs

    root = tmp / "seg" / "runs" / "seg_fakeseg"
    for _, name, a in seg_specs(["x"], arms={"erase", "erase+rotate_mix", "mim"}, seeds=(1,)):
        arm = name[len("seg_x_"):-len("_s1")]
        extra = ["--n", "8"] if arm == "mim" else []  # the 64-px synthetic set has an 8 x 8 token grid
        out = root / f"seg_fakeseg_{arm}_s1"
        r = train.main(["--out", str(out), "--dataset", "fakeseg", *_strip(a), "--patch", "8", "--bs", "32",
                        "--epochs", "1", "--warmup", "1", "--dim", "64", "--depth", "4", "--attn-heads", "2",
                        "--device", dev.type, *extra])
        assert r["metrics"] == {} and r["config"]["eval_every"] == 0, "no k-NN on segmentation sets"
    assert set(SEG_ARMS) >= {"erase", "mim"}
    run = root / "seg_fakeseg_erase_s1"
    res = seg_eval.main(["--run", str(run), "--quick", "--device", dev.type])
    assert {"lin", "ft10", "ft100"} <= set(res) and 0 <= res["ft100"]["test"]["dice"] <= 1
    seg_eval.main(["--floor", "random", "--like", str(run), "--seed", "1", "--out", str(root / "floor_random_s1"),
                   "--quick", "--tasks", "lin", "--device", dev.type])
    assert (root / "floor_random_s1" / "seg_eval.json").exists()
    for phase in ("3", "seg"):
        r = subprocess.run([sys.executable, str(HERE / "launch.py"), "--phase", phase, "--dry-run"],
                           capture_output=True, text=True, cwd=HERE, env={**__import__("os").environ, "TFPP_OUT": str(tmp)})
        assert r.returncode == 0 and ("93 jobs" in r.stdout or "81 jobs" in r.stdout), r.stdout + r.stderr


@check
def main_registry(dev, tmp):
    """The main study: 45 pretraining runs; every one parses in train.py and maps back to the arm its name says."""
    from tfpp2d.data import DATASETS, MEDMNIST
    from tfpp2d.main_study import GROUPS, arm_of, eval_plan, main_specs
    from tfpp2d.phase1 import DATASET_EPOCHS

    assert "octmnist64" in DATASETS and MEDMNIST["octmnist64"][1] == "OCTMNIST"
    assert DATASET_EPOCHS["octmnist64"] == (103, 5)
    specs = main_specs()
    assert len(specs) == 45 and len({n for _, n, _ in specs}) == 45, len(specs)
    sizes = {g: len(main_specs({g})) for g in GROUPS}
    assert sizes == {"organ": 6, "oct": 18, "octx": 3, "seg": 18}, sizes
    for _, name, args in specs:
        a = train.get_args(["--out", str(tmp / "x"), *args])
        folds = [f.strip().upper() for f in a.folds.split(",")]
        cfg = {**vars(a), "folds_used": folds, "fold_rates": train.parse_fold_p(a.fold_p, folds) if a.fold_p else {}}
        hit = arm_of(cfg)
        assert hit is not None, name
        ds, arm = hit
        assert ds == a.dataset, (name, hit)
        if name.startswith(("main_", "seg_")):
            expect = name.rsplit("_s", 1)[0].split("_", 2)[2]
        else:  # Phase 1/2-style names on OCTMNIST
            expect = {"p1_octmnist64_erase_n4_p0.3": "erase", "p1_octmnist64_rotate_n4_p0.3": "rotate",
                      "p2_octmnist64_ref_noise_n4_p1_sig0.05": "noise", "p2_octmnist64_erase+noise_mix": "erase+noise_mix",
                      "p2_octmnist64_erase+rotate_mix": "erase+rotate_mix"}[name.rsplit("_s", 1)[0]]
        assert arm == expect, (name, arm, expect)
        if "_mix" in arm:
            assert a.fold_grads == 100, name
    # interventions and other settings are not arms
    for extra in (["--fold-loss-norm"], ["--pcgrad"], ["--fold-decoders"], ["--decoder", "skip"]):
        a = train.get_args(["--out", str(tmp / "x"), *specs[0][2], *extra])
        folds = [f.strip().upper() for f in a.folds.split(",")]
        assert arm_of({**vars(a), "folds_used": folds, "fold_rates": train.parse_fold_p(a.fold_p, folds)}) is None, extra
    assert eval_plan(tmp / "no_runs_here") == {"runs": [], "floors": []}


@check
def main_pipeline(dev, tmp):
    """A copy-fold Mix with gradient logs, the whitened k-NN, the main study's launcher phases and the asset
    script."""
    import evaluate_ckpt
    import make_paper_assets

    run = tmp / "main" / "runs" / "main_fake" / "main_fake_erase+copy0.3_mix_s1"
    train.main(_tiny(run, "--folds", "M,C", "--scheme", "mix", "--p", "0.3", "--fold-p", "M=0.3,C=0.3",
                     "--heads", "rec", "--fold-grads", "1", "--final-eval", "knn", "--device", dev.type))
    hist = [json.loads(line) for line in (run / "history.jsonl").read_text().splitlines()]
    assert "foldgrad" in hist[-1] and "loss_fold_C" in hist[-1]
    res = evaluate_ckpt.main(["--run", str(run), "--tasks", "whiten", "--device", dev.type, "--quick"])
    w = res["whiten"]
    for part in ("final", "multi"):
        assert {"knn", "knn_std", "knn_white", "eff_rank", "top1_var"} <= set(w[part]), w[part]
        assert 0.0 <= w[part]["knn_white"] <= 1.0 and 1.0 <= w[part]["eff_rank"] <= w[part]["dim"]
    rnd = evaluate_ckpt.main(["--floor", "random", "--like", str(run), "--seed", "1", "--out",
                              str(tmp / "main" / "runs" / "floors_fake" / "random_s1"), "--tasks",
                              "probes,whiten", "--device", dev.type, "--quick"])
    assert "whiten" in rnd and "probes" in rnd
    env = {**__import__("os").environ, "TFPP_OUT": str(tmp / "main")}
    for args, expect in ((["--phase", "main"], "45 jobs"), (["--phase", "main", "--subset", "seg"], "18 jobs"),
                         (["--phase", "maineval"], "jobs")):
        r = subprocess.run([sys.executable, str(HERE / "launch.py"), *args, "--dry-run"], capture_output=True,
                           text=True, cwd=HERE, env=env)
        assert r.returncode == 0 and expect in r.stdout, r.stdout + r.stderr
    paper = tmp / "main" / "paper"
    make_paper_assets.main(["--root", str(tmp / "main"), "--paper", str(paper), "--no-figures"])
    assert (paper / "generated" / "numbers.tex").exists() and (paper / "generated" / "summary.md").exists()
    for name in ("tab_main", "tab_other", "tab_decomp_all", "tab_grad", "tab_rank"):  # the tables the paper inputs
        assert (paper / "generated" / f"{name}.tex").exists(), name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--keep", action="store_true", help="keep the temporary run directory")
    ap.add_argument("--only", default="", help="comma-separated check names to run (default: all)")
    ap.add_argument("--datasets", default="",
                    help="also download and check these datasets, e.g. organamnist64,organcmnist64,tinyimagenet")
    args = ap.parse_args()
    if args.datasets:
        CHECKS.append(check_datasets([d.strip() for d in args.datasets.split(",") if d.strip()]))
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but torch.cuda.is_available() is False")
    dev = torch.device(args.device)
    print(f"torch {torch.__version__} on {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""))
    tmp = Path(tempfile.mkdtemp(prefix="tfpp2d_smoke_"))
    only = {c.strip() for c in args.only.split(",") if c.strip()}
    unknown = only - {fn.__name__ for fn in CHECKS}
    if unknown:
        raise SystemExit(f"unknown check(s) {sorted(unknown)}")
    failures = 0
    for fn in CHECKS:
        if only and fn.__name__ not in only:
            continue
        t0 = time.time()
        try:
            fn(dev, tmp)
            print(f"PASS  {fn.__name__} ({time.time() - t0:.1f}s)", flush=True)
        except Exception:
            failures += 1
            print(f"FAIL  {fn.__name__}", flush=True)
            traceback.print_exc()
    if args.keep:
        print(f"kept {tmp}")
    else:
        shutil.rmtree(tmp, ignore_errors=True)
    print("ALL CHECKS PASSED" if failures == 0 else f"{failures} CHECK(S) FAILED")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
