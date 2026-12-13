"""Patch-wise corruptions ("folds") and the schemes that combine them.

Conventions
-----------
* Images are float tensors in [0, 1], shape (B, C, H, W), with H == W.
* The image is cut into an n x n grid of square patches, indexed row-major
  (patch index = row * n + col).
* Spatial knobs (blur sigma, shuffle windows, jitter width) are given in reference pixels, 1/32 of
  the image side (CIFAR-10 pixels); build_fold and the callers of jitter multiply them by
  px = H / 32, so a setting is the same relative perturbation at 32, 64 or 128 pixels.
* The "where" fold selects patches with a Bernoulli(p) draw, as in TFPP.
* A "what" fold modifies selected patches and labels every patch with an int:
  0 = untouched, 1..n_params = the parameter value applied (e.g. which rotation).
  A head that classifies the parameter sees n_params + 1 classes, mirroring the
  3D code (K = 9 logits including identity).

Folds
    R  rotation / reflection of the patch (D4 group; 'c4' = rotations only)
    I  monotone intensity remap (4 preset curves, blended toward identity by alpha)
    N  additive Gaussian noise (sigma, 2*sigma)
    G  Gaussian blur inside the patch (sigma, 2*sigma)
    S  local pixel shuffle inside w x w windows (w = 2, 4 reference pixels), Models Genesis style
    M  erase (fill with the dataset mean); no parameter head
    C  copy: leaves the patch as it is, so its reconstruction loss is plain autoencoding (the
       dilution controls; at rate 0 the images it gets carry no loss at all)

Schemes
    single    one fold (TFPP itself when the fold is R)
    stack     both folds on the same selected patches, in a given order
    split     each selected patch gets fold A or fold B
    mix       each image gets fold A or fold B on all its selected patches
    branch    two views per image: an A-view and a B-view (two forward passes)
    schedule  fold A before `switch_epoch`, fold B after

Per-fold rates (Phase 2). By default both folds use the where-fold's rate p, and split gives a
`split_frac` share of the selected patches to fold A. With `fold_p` (train.py --fold-p M=0.3,N=1),
each fold keeps its own share of patches, so a pair can run each fold at its own best setting.
One uniform draw u per patch decides every scheme, so the shares are exact in expectation:
    stack     A acts where u < p_A and B where u < p_B: the lower rate's patches get both folds
    split     A takes u < p_A and B the next p_B; if p_A + p_B > 1, the lower rate keeps its share
              and the other fold takes every remaining patch
    mix       the image's fold acts on its own share (u < p_A or u < p_B)
    branch    each view's fold acts on its own share, drawn independently
    schedule  the active fold acts on its own share

Jitter scope. seam='jitter' shifts every patch before the damage (jitter_scope 'all', Phase 0b
and 1). jitter_scope 'context' shifts only the undamaged patches, so a damaged patch's target stays
where it was: an erased patch's own shift cannot be inferred from its neighbours, which makes part
of its target unpredictable under 'all' (Phase 1b's fair jitter arm).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------- patches
def patchify(x: torch.Tensor, n: int) -> torch.Tensor:
    """(B, C, H, W) -> (B, n*n, C, s, s), row-major patch order."""
    B, C, H, W = x.shape
    assert H == W and H % n == 0, f"{H}x{W} image cannot be cut into {n}x{n} patches"
    s = H // n
    p = x.reshape(B, C, n, s, n, s).permute(0, 2, 4, 1, 3, 5)
    return p.reshape(B, n * n, C, s, s)


def unpatchify(p: torch.Tensor, n: int) -> torch.Tensor:
    """(B, n*n, C, s, s) -> (B, C, n*s, n*s); inverse of patchify."""
    B, P, C, s, _ = p.shape
    x = p.reshape(B, n, n, C, s, s).permute(0, 3, 1, 4, 2, 5)
    return x.reshape(B, C, n * s, n * s)


def patch_to_pixel_mask(m: torch.Tensor, n: int, size: int) -> torch.Tensor:
    """(B, n*n) bool/float -> (B, 1, size, size) float, nearest-neighbour upsampling."""
    B = m.shape[0]
    s = size // n
    g = m.float().view(B, 1, n, n)
    return g.repeat_interleave(s, dim=2).repeat_interleave(s, dim=3)


def border_distance(s: int, device=None) -> torch.Tensor:
    """(s, s) int tensor: distance of each pixel to the nearest patch border (0 = border)."""
    d = torch.arange(s, device=device)
    d = torch.minimum(d, s - 1 - d)
    return torch.minimum(d.view(-1, 1), d.view(1, -1))


def jitter_patches(x: torch.Tensor, n: int, j: int, gen: torch.Generator, keep: torch.Tensor | None = None) -> torch.Tensor:
    """Re-sample every patch from a window shifted by up to j pixels, independently per image and
    patch, with reflect padding at the image border. Every patch border then carries a
    discontinuity, so a seam no longer marks a perturbed patch (Doersch et al., 2015, used gaps
    and jitter between patches for the same reason). keep: optional (B, n*n) bool, patches that
    stay in place (their offsets are drawn, then set to zero, so the random stream is unchanged)."""
    if j <= 0:
        return x
    B, C, H, W = x.shape
    s, dev = H // n, x.device
    off = torch.randint(-j, j + 1, (2, B, n, n), generator=gen, device=gen.device).to(dev)
    if keep is not None:
        off = off * (~keep.to(dev)).view(1, B, n, n).long()
    xp = F.pad(x, (j, j, j, j), mode="reflect")
    pr = torch.arange(H, device=dev) // s  # patch row of every pixel row
    pc = torch.arange(W, device=dev) // s  # patch column of every pixel column
    oy = off[0][:, pr[:, None], pc[None, :]]  # (B, H, W)
    ox = off[1][:, pr[:, None], pc[None, :]]
    rows = j + torch.arange(H, device=dev).view(1, H, 1) + oy
    cols = j + torch.arange(W, device=dev).view(1, 1, W) + ox
    bidx = torch.arange(B, device=dev).view(B, 1, 1)
    return xp.permute(0, 2, 3, 1)[bidx, rows, cols].permute(0, 3, 1, 2).contiguous()


# ------------------------------------------------------------------ filtering
def _gauss_kernel(sigma: float, device, dtype) -> torch.Tensor:
    r = max(1, int(math.ceil(2.0 * sigma)))
    t = torch.arange(-r, r + 1, device=device, dtype=dtype)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    return k / k.sum()


def gaussian_blur(x: torch.Tensor, sigma: float, axis: str = "both") -> torch.Tensor:
    """Separable Gaussian blur of (N, C, h, w) with replicate padding.
    axis: 'both', 'x' (along width only) or 'y' (along height only)."""
    if sigma <= 0:
        return x
    k = _gauss_kernel(sigma, x.device, x.dtype)
    r = (k.numel() - 1) // 2
    C = x.shape[1]
    if axis in ("both", "x"):
        w = k.view(1, 1, 1, -1).repeat(C, 1, 1, 1)
        x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), w, groups=C)
    if axis in ("both", "y"):
        w = k.view(1, 1, -1, 1).repeat(C, 1, 1, 1)
        x = F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), w, groups=C)
    return x


def box_blur3(x: torch.Tensor) -> torch.Tensor:
    return F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, stride=1)


# ----------------------------------------------------------------------- folds
class Fold:
    """Base class. Subclasses set `name`, `n_params` and implement `apply`."""

    name = "?"
    n_params = 1  # number of non-identity parameter values

    @property
    def has_head(self) -> bool:
        return self.n_params >= 2

    def sample(self, k: int, gen: torch.Generator) -> torch.Tensor:
        return torch.randint(1, self.n_params + 1, (k,), generator=gen, device=gen.device)

    def apply(self, p: torch.Tensor, lab: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        """p: (k, C, s, s) selected patches in [0, 1]; lab: (k,) in 1..n_params."""
        raise NotImplementedError


class Rotate(Fold):
    """D4 symmetries of a square patch.
    Labels 1-3: rotation by 90, 180, 270 degrees.
    Labels 4-7: mirror (flip along width) composed with rotation by 0, 90, 180, 270 degrees,
    i.e. the four reflections. group='c4' keeps labels 1-3 only (proper rotations)."""

    name = "R"

    def __init__(self, group: str = "d4"):
        assert group in ("d4", "c4")
        self.n_params = 7 if group == "d4" else 3

    @staticmethod
    def op(p: torch.Tensor, k: int) -> torch.Tensor:
        if k < 4:
            return torch.rot90(p, k, dims=(2, 3))
        return torch.rot90(p, k - 4, dims=(2, 3)).flip(3)

    @staticmethod
    def inverse_label(k: int) -> int:
        return (4 - k) % 4 if k < 4 else k  # reflections are their own inverse

    def apply(self, p, lab, gen):
        out = p.clone()
        for k in range(1, self.n_params + 1):
            idx = (lab == k).nonzero(as_tuple=True)[0]
            if idx.numel():
                out[idx] = self.op(p[idx], k)
        return out


def intensity_curve(x: torch.Tensor, k: int) -> torch.Tensor:
    """Monotone increasing maps of [0, 1] onto itself."""
    if k == 1:
        return x.clamp_min(0).sqrt()  # brighten (gamma 0.5)
    if k == 2:
        return x * x  # darken (gamma 2)
    if k == 3:
        return x * x * (3 - 2 * x)  # S-curve: more contrast
    return x * (2 - 3 * x + 2 * x * x)  # inverse S-curve: less contrast


class Intensity(Fold):
    """Per-patch monotone intensity remap, applied to every channel; a Models Genesis-style
    non-linear transform with discrete presets so a head can classify it. Being per-pixel,
    it commutes exactly with R and S."""

    name = "I"
    n_params = 4

    def __init__(self, alpha: float = 1.0):
        self.alpha = float(alpha)

    def apply(self, p, lab, gen):
        out = p.clone()
        for k in range(1, 5):
            idx = (lab == k).nonzero(as_tuple=True)[0]
            if idx.numel():
                q = p[idx]
                out[idx] = (1 - self.alpha) * q + self.alpha * intensity_curve(q, k)
        return out


class Noise(Fold):
    """Additive Gaussian noise; label 1 = sigma, label 2 = 2 * sigma."""

    name = "N"
    n_params = 2

    def __init__(self, sigma: float = 0.1):
        self.sigma = float(sigma)

    def apply(self, p, lab, gen):
        scale = (lab.to(p.dtype) * self.sigma).view(-1, 1, 1, 1)
        noise = torch.randn(p.shape, generator=gen, device=p.device, dtype=p.dtype)
        return (p + scale * noise).clamp(0, 1)


class Blur(Fold):
    """Gaussian blur inside the patch; label 1 = sigma, label 2 = 2 * sigma."""

    name = "G"
    n_params = 2

    def __init__(self, sigma: float = 1.0):
        self.sigma = float(sigma)

    def apply(self, p, lab, gen):
        out = p.clone()
        for k in (1, 2):
            idx = (lab == k).nonzero(as_tuple=True)[0]
            if idx.numel():
                out[idx] = gaussian_blur(p[idx], k * self.sigma)
        return out


class Shuffle(Fold):
    """Local pixel shuffle (Models Genesis): pixels are permuted inside w x w windows,
    the same permutation for all channels; label 1 -> w = 2, label 2 -> w = 4 reference pixels
    (times `scale`, i.e. px). `frac` is the fraction of windows that get shuffled (the strength knob)."""

    name = "S"
    n_params = 2
    windows = {1: 2, 2: 4}  # in reference pixels

    def __init__(self, frac: float = 1.0, scale: int = 1):
        self.frac = float(frac)
        self.win = {k: w * int(scale) for k, w in self.windows.items()}

    def apply(self, p, lab, gen):
        out = p.clone()
        for k, w in self.win.items():
            idx = (lab == k).nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                continue
            q = p[idx]
            N, C, s, _ = q.shape
            if s % w:
                raise ValueError(f"patch size {s} is not a multiple of shuffle window {w}")
            g = s // w
            t = q.reshape(N, C, g, w, g, w).permute(0, 2, 4, 1, 3, 5).reshape(N, g, g, C, w * w)
            perm = torch.rand((N, g, g, w * w), generator=gen, device=q.device).argsort(-1)
            sh = torch.gather(t, -1, perm.unsqueeze(3).expand(-1, -1, -1, C, -1))
            if self.frac < 1:
                keep = torch.rand((N, g, g, 1, 1), generator=gen, device=q.device) >= self.frac
                sh = torch.where(keep, t, sh)
            out[idx] = sh.reshape(N, g, g, C, w, w).permute(0, 3, 1, 4, 2, 5).reshape(N, C, s, s)
        return out


class Erase(Fold):
    """Fill the patch with a constant colour (default: dataset mean). No parameter head."""

    name = "M"
    n_params = 1

    def __init__(self, fill: torch.Tensor):
        self.fill = fill.flatten()

    def apply(self, p, lab, gen):
        return self.fill.to(p).view(1, -1, 1, 1).expand_as(p).clone()


class Copy(Fold):
    """Leave the patch unchanged: the selected patches are reconstructed from themselves (an
    autoencoding share). No parameter head. Phase 3 mixes it with erasure to measure dilution."""

    name = "C"
    n_params = 1

    def apply(self, p, lab, gen):
        return p.clone()


def build_fold(name: str, args, mean01: torch.Tensor, px: int = 1) -> Fold:
    """A fold from parsed arguments; px = H / 32 scales the spatial knobs (blur sigma, shuffle windows)."""
    if name == "R":
        return Rotate(getattr(args, "rot_group", "d4"))
    if name == "I":
        return Intensity(getattr(args, "int_alpha", 1.0))
    if name == "N":
        return Noise(getattr(args, "noise_sigma", 0.1))
    if name == "G":
        return Blur(getattr(args, "blur_sigma", 1.0) * px)
    if name == "S":
        return Shuffle(getattr(args, "shuffle_frac", 1.0), scale=px)
    if name == "M":
        fill = mean01 if getattr(args, "erase_fill", "mean") == "mean" else torch.zeros_like(mean01)
        return Erase(fill)
    if name == "C":
        return Copy()
    raise ValueError(f"unknown fold {name!r}; expected one of R, I, N, G, S, M, C")


# --------------------------------------------------------------------- schemes
SCHEMES = ("single", "stack", "split", "mix", "branch", "schedule")


@dataclass
class PerturbConfig:
    n: int = 4  # patch grid (n x n)
    p: float = 0.3  # selection rate of the where-fold
    scheme: str = "single"
    order: str = "AB"  # stack: 'AB' applies folds[0] first, 'BA' folds[1] first
    split_frac: float = 0.5  # mix: probability that an image gets fold A; split without fold_p: A's share
    switch_epoch: int = 0  # schedule: first epoch of fold B
    seam: str = "none"  # 'none' | 'jitter' | 'feather' | 'ring' (see Perturber._seam)
    seam_width: int = 1  # jitter: maximum shift; feather and ring: band width (image pixels: callers scale by px)
    fold_p: dict = field(default_factory=dict)  # fold name -> its own share of patches (Phase 2); others use p
    jitter_scope: str = "all"  # seam='jitter': 'all' shifts every patch, 'context' only the undamaged ones


class Perturber:
    """Turns a clean batch into one view (or two, for 'branch') with targets for every head.

    Returns a list of views; each view is a dict with
        x       (B, C, H, W) perturbed image in [0, 1]
        sel     (B, P) bool, the patches some fold damaged (localization target, reconstruction mask)
        labels  {fold name: (B, P) long}, 0 where that fold was not applied
        target  (B, C, H, W) the clean image the reconstruction head should recover; it is the
                input batch, except under seam='jitter', where it is the jittered batch
    """

    def __init__(self, cfg: PerturbConfig, folds: list[Fold]):
        assert cfg.scheme in SCHEMES, cfg.scheme
        if cfg.scheme == "single":
            assert len(folds) == 1, "scheme 'single' takes exactly one fold"
        else:
            assert len(folds) == 2, f"scheme {cfg.scheme!r} takes exactly two folds"
        assert cfg.seam in ("none", "jitter", "feather", "ring"), cfg.seam
        assert cfg.jitter_scope in ("all", "context"), cfg.jitter_scope
        if cfg.jitter_scope == "context" and cfg.seam == "jitter" and cfg.scheme == "branch":
            raise ValueError("jitter_scope='context' needs a one-view scheme; 'branch' makes two views")
        names = {f.name for f in folds}
        unknown = set(cfg.fold_p) - names
        if unknown:
            raise ValueError(f"fold_p names {sorted(unknown)}, which are not among the folds {sorted(names)}")
        if any(not 0.0 <= float(r) <= 1.0 for r in cfg.fold_p.values()):
            raise ValueError(f"fold_p rates must lie in [0, 1], got {cfg.fold_p}")
        self.cfg, self.folds = cfg, folds
        self.P = cfg.n * cfg.n

    # -- helpers
    def _rate(self, fold) -> float:
        return float(self.cfg.fold_p.get(fold.name, self.cfg.p))

    def _zeros(self, B, device):
        return torch.zeros((B, self.P), dtype=torch.long, device=device)

    @staticmethod
    def _apply(patches, mask, fold, gen):
        lab = torch.zeros(mask.shape, dtype=torch.long, device=patches.device)
        ib, ip = mask.nonzero(as_tuple=True)
        if ib.numel():
            k = fold.sample(ib.numel(), gen)
            patches = patches.clone()
            patches[ib, ip] = fold.apply(patches[ib, ip], k, gen)
            lab[ib, ip] = k
        return patches, lab

    def split_shares(self) -> tuple:
        """Split: the share of patches fold A and fold B damage (they never overlap)."""
        cfg = self.cfg
        A, B_ = self.folds
        if not cfg.fold_p:  # the where-fold picks p of the patches; split_frac of them go to A
            return cfg.p * cfg.split_frac, cfg.p * (1.0 - cfg.split_frac)
        ra, rb = self._rate(A), self._rate(B_)
        if ra + rb <= 1.0:
            return ra, rb
        return (ra, 1.0 - ra) if ra <= rb else (1.0 - rb, rb)  # the lower rate keeps its share

    def _plan(self, u, gen, epoch):
        """Which fold damages which patches: a list of views, each a list of (fold, (B, P) bool)
        in the order the folds are applied. u: (B, P) uniform draws, one per patch."""
        cfg, dev = self.cfg, u.device
        if cfg.scheme == "single":
            (A,) = self.folds
            return [[(A, u < self._rate(A))]]
        A, B_ = self.folds
        if cfg.scheme == "stack":
            first, second = (A, B_) if cfg.order == "AB" else (B_, A)
            return [[(first, u < self._rate(first)), (second, u < self._rate(second))]]
        if cfg.scheme == "split":
            qa, qb = self.split_shares()
            return [[(A, u < qa), (B_, (u >= qa) & (u < qa + qb))]]
        if cfg.scheme == "mix":
            to_a = torch.rand((u.shape[0], 1), generator=gen, device=dev) < cfg.split_frac
            return [[(A, (u < self._rate(A)) & to_a), (B_, (u < self._rate(B_)) & ~to_a)]]
        if cfg.scheme == "branch":
            ub = torch.rand(u.shape, generator=gen, device=dev)
            return [[(A, u < self._rate(A))], [(B_, ub < self._rate(B_))]]
        f = A if epoch < cfg.switch_epoch else B_  # schedule
        return [[(f, u < self._rate(f))]]

    def _seam(self, x_clean, x_pert):
        """Seam controls applied after perturbation. 'jitter' is applied before perturbation, in
        __call__. Phase 0 showed 'feather' and 'ring' are flawed controls: feathering blends the
        unrotated original into a perturbed patch's border (a new cue), and 'ring' changes only
        the training images (a train-test shift). Prefer 'jitter'."""
        cfg = self.cfg
        if cfg.seam in ("none", "jitter"):
            return x_pert
        size = x_clean.shape[-1]
        s = size // cfg.n
        dist = border_distance(s, x_clean.device).repeat(cfg.n, cfg.n)  # (H, W)
        if cfg.seam == "feather":
            # perturbed pixels fade back toward the clean image near patch borders
            ramp = ((dist + 1).to(x_clean.dtype) / (cfg.seam_width + 1)).clamp(max=1.0)
            return x_clean + (x_pert - x_clean) * ramp
        # 'ring': smooth a band around EVERY patch border, perturbed or not,
        # so a sharp seam no longer marks a perturbed patch
        ring = dist < cfg.seam_width
        return torch.where(ring, box_blur3(x_pert), x_pert)

    def _view(self, x_clean, patches, sel, labels):
        x = unpatchify(patches, self.cfg.n)
        return {"x": self._seam(x_clean, x), "sel": sel, "labels": labels, "target": x_clean}

    # -- main entry
    @torch.no_grad()
    def __call__(self, x: torch.Tensor, gen: torch.Generator, epoch: int = 0):
        cfg, B, dev = self.cfg, x.shape[0], x.device
        context = cfg.seam == "jitter" and cfg.jitter_scope == "context"
        if cfg.seam == "jitter" and not context:
            x = jitter_patches(x, cfg.n, cfg.seam_width, gen)
        # one uniform per patch: the same draws as the where-fold's Bernoulli(p) of Phases 0-1, so a
        # single-fold run reproduces those runs exactly
        u = torch.rand((B, self.P), generator=gen, device=dev)
        plan = self._plan(u, gen, epoch)
        if context:  # damaged patches keep their place; only their neighbours move
            hit = torch.zeros_like(u, dtype=torch.bool)
            for _, m in plan[0]:
                hit = hit | m
            x = jitter_patches(x, cfg.n, cfg.seam_width, gen, keep=hit)
        patches = patchify(x, cfg.n)
        views = []
        for steps in plan:
            pt, sel = patches, torch.zeros_like(u, dtype=torch.bool)
            labels = {f.name: self._zeros(B, dev) for f in self.folds}
            for f, m in steps:
                pt, labels[f.name] = self._apply(pt, m, f, gen)
                sel = sel | m
            views.append(self._view(x, pt, sel, labels))
        return views
