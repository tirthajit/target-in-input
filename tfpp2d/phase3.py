"""Phase 3 configurations: why do compositions lose, and does the ranking hold for segmentation?
Pure Python, no torch, so the launcher stays light. Every fold runs at its Phase 2 setting (BEST);
reconstruction head only; seeds 1-3; CIFAR-10 unless noted.

Classification groups (launch.py --phase 3 --subset ...), 93 runs:
  frac      Mix of erase+noise and erase+rotate with erase on 10, 25, 75, 90% of the images
            (Phase 2 ran 50%): the shape of the dilution curve (linear toy model: convex)      24
  dilution  erase + copy under Mix: copy at rate 0 (half the images carry no loss: pure dilution),
            copy at 0.3 (half the images get plain autoencoding), and erase alone for 100 epochs
            (the erase exposure of a 50% Mix)                                                 9
  reverse   Schedule with the order reversed: rotate then erase, noise then erase              6
  grads     plain Mix (50%) of both pairs again, logging the per-fold gradient cosine and norm
            ratio per block (--fold-grads)                                                     6
  norm      Mix with each fold's loss divided by its running mean (--fold-loss-norm)           6
  fdec      Mix with one reconstruction decoder per fold (--fold-decoders)                     6
  pcgrad    Mix with PCGrad between the folds' encoder gradients (--pcgrad)                    6
  tin, organ  both erasure pairs under Mix and Schedule on Tiny ImageNet / OrganAMNIST-64, plus
            noise's single-fold reference there; named and placed as Phase 2 runs
            (runs/phase2_<dataset>), so they are read with Phase 2's runs                  15 + 15
All two-fold CIFAR-10 runs log --fold-grads 100 (the 64-px Mix runs too).

Segmentation pretraining (launch.py --phase seg --datasets promise12,...), per dataset 27 runs (the
paper reads erase, noise, rotate, both Mixes and mim):
  arms erase, noise, rotate, shuffle, intensity (singles), erase+rotate_mix, erase+noise_mix,
  erase+rotate_schedule, and mim (erase 75% of single 16-px tokens: a SimMIM-style baseline), on
  the 512 x 512 training images with 16-px tokens (a 32 x 32 token grid), the 4 x 4 perturbation
  grid (each fold the same fraction of the image as on CIFAR-10), batch 64, lr 3e-4 and 400k images
  seen whatever the set's size. Then launch.py --phase segeval: seg_eval.py's lin, ft10, ft100 on
  every run plus three random-init floors per dataset.
"""
from __future__ import annotations

from tfpp2d.phase1 import FAMILY, SEEDS, STRENGTH_ARG
from tfpp2d.phase2 import BEST, PairConfig, missing_references

FAMILY3 = {**FAMILY, "C": "copy"}
FRACS = (0.1, 0.25, 0.75, 0.9)
MIX_PAIRS = (("M", "N"), ("M", "R"))
REPLICATION = {"tin": "tinyimagenet", "organ": "organamnist64"}
GROUPS = ("frac", "dilution", "reverse", "grads", "norm", "fdec", "pcgrad", *REPLICATION)
INTERVENTIONS = {"grads": [], "norm": ["--fold-loss-norm"], "fdec": ["--fold-decoders"], "pcgrad": ["--pcgrad"]}
FOLD_GRADS = ["--fold-grads", "100"]


def pair_label(a: str, b: str) -> str:
    return f"{FAMILY3[a]}+{FAMILY3[b]}"


def strength_args(folds) -> list:
    a = []
    for f in folds:
        if f in BEST and BEST[f].value is not None:
            a += ["--" + STRENGTH_ARG[f].replace("_", "-"), f"{BEST[f].value:g}"]
    return a


def pair_args(a: str, b: str, scheme: str, seed: int, dataset: str = "cifar10") -> list:
    """train.py arguments of a Phase 2-style pair, in any order (PairConfig does the work)."""
    return PairConfig(a, b, scheme, dataset).train_args(seed)


def phase3_specs(subset: set = frozenset(), seeds=SEEDS) -> list:
    """(output subfolder, run name, train.py arguments) for the Phase 3 classification runs."""
    want = (lambda g: not subset or g in subset)
    specs = []
    root = "runs/phase3"
    for s in seeds:
        if want("frac"):
            for a, b in MIX_PAIRS:
                for f in FRACS:
                    specs.append((root, f"p3_frac_{pair_label(a, b)}_mix_f{f:g}_s{s}",
                                  pair_args(a, b, "mix", s) + ["--split-frac", f"{f:g}", *FOLD_GRADS]))
        if want("dilution"):
            for rate in (0, 0.3):
                specs.append((root, f"p3_dil_erase+copy{rate:g}_mix_s{s}",
                              ["--folds", "M,C", "--scheme", "mix", "--n", "4", "--p", "0.3",
                               "--fold-p", f"M=0.3,C={rate:g}", "--heads", "rec", "--seed", str(s), *FOLD_GRADS]))
            specs.append((root, f"p3_dil_erase_e100_s{s}",
                          BEST["M"].train_args(s) + ["--epochs", "100", "--warmup", "5"]))
        if want("reverse"):
            for a, b in (("R", "M"), ("N", "M")):
                specs.append((root, f"p3_rev_{pair_label(a, b)}_schedule_s{s}",
                              pair_args(a, b, "schedule", s)))
        for group, extra in INTERVENTIONS.items():
            if want(group):
                for a, b in MIX_PAIRS:
                    specs.append((root, f"p3_{group}_{pair_label(a, b)}_mix_s{s}",
                                  pair_args(a, b, "mix", s) + [*FOLD_GRADS, *extra]))
    for group, ds in REPLICATION.items():
        if not want(group):
            continue
        for a, b in MIX_PAIRS:
            for scheme in ("mix", "schedule"):
                pc = PairConfig(a, b, scheme, ds)
                for s in seeds:
                    extra = FOLD_GRADS if scheme == "mix" else []
                    specs.append((f"runs/phase2_{ds}", pc.run_name(s), pc.train_args(s) + extra))
        for r in missing_references(ds):
            if r.fold in {f for p in MIX_PAIRS for f in p}:
                for s in seeds:
                    specs.append((f"runs/phase2_{ds}", f"p2_{ds}_ref_{r.key}_s{s}", r.train_args(s)))
    return specs


def run_group(name: str) -> str:
    """The Phase 3 group of a run name (p3_frac_..., p3_dil_...), or ''."""
    if not name.startswith("p3_"):
        return ""
    g = name.split("_")[1]
    return {"dil": "dilution", "rev": "reverse"}.get(g, g)


# ----------------------------------------------------------- segmentation
SEG_CORE = ("promise12", "fhpsaop", "mosmedplus")  # the datasets of the paper
SEG_COMMON = ["--n", "4", "--heads", "rec", "--patch", "16", "--bs", "64", "--lr", "3e-4", "--budget", "400000",
              "--eval-every", "0", "--final-eval", "none"]


def _single(fold: str) -> list:
    c = BEST[fold]
    return ["--folds", fold, "--p", f"{c.p:g}", *strength_args([fold])]


def _pair(a: str, b: str, scheme: str) -> list:
    rates = {f: BEST[f].p for f in (a, b)}
    return ["--folds", f"{a},{b}", "--scheme", scheme, "--p", f"{max(rates.values()):g}",
            "--fold-p", ",".join(f"{f}={r:g}" for f, r in rates.items()), *strength_args([a, b])]


SEG_ARMS = {
    "erase": _single("M"),
    "noise": _single("N"),
    "rotate": _single("R"),
    "shuffle": _single("S"),
    "intensity": _single("I"),
    "erase+rotate_mix": _pair("M", "R", "mix") + FOLD_GRADS,
    "erase+noise_mix": _pair("M", "N", "mix") + FOLD_GRADS,
    "erase+rotate_schedule": _pair("M", "R", "schedule"),
    "mim": ["--folds", "M", "--p", "0.75", "--n", "32"],  # after SEG_COMMON's --n 4, so it wins
}


def seg_specs(flags, arms=None, seeds=SEEDS) -> list:
    """(output subfolder, run name, train.py arguments) for segmentation pretraining."""
    specs = []
    for flag in flags:
        for arm, a in SEG_ARMS.items():
            if arms and arm not in arms:
                continue
            for s in seeds:
                specs.append((f"runs/seg_{flag}", f"seg_{flag}_{arm}_s{s}",
                              ["--dataset", f"msb_{flag}", *SEG_COMMON, *a, "--seed", str(s)]))
    return specs
