"""The main study: what adding a corruption to masking changes, on medical images.

Pure Python, no torch, so the launcher and make_paper_assets.py stay light. Every corruption runs at
its Phase 2 setting (BEST: erase and rotation on 30% of the patches, noise at sigma 0.05 on every
patch); reconstruction head only; seeds 1-3. The single corruptions and the noise and rotation Mixes
on OrganAMNIST-64 come from the earlier phases (Phase 1 and Phase 3's 'organ' group); the
segmentation arms from launch.py --phase seg. This module adds the rest of the paper's arms.

Pretraining groups (launch.py --phase main --subset ...), 45 runs with the default datasets:
  organ   OrganAMNIST-64 (abdominal CT): Mix of erase with the copy at rate 0 (half the images carry
          no loss: the dilution control) and at 0.3 (half the images get plain autoencoding)
                                                                         -> runs/main_organamnist64    6
  oct     OCTMNIST-64 (retinal OCT): erase, noise and rotate alone, the noise and rotation Mixes and
          the copy-0.3 Mix. The single corruptions and the two Mixes are named and placed as Phase 1
          and 2 runs (runs/phase1_octmnist64, runs/phase2_octmnist64), as for OrganAMNIST; the copy
          Mix goes to runs/main_octmnist64                                                          18
  octx    OCTMNIST-64: the dilution control (copy at rate 0)               -> runs/main_octmnist64     3
  seg     MedSegBench (default promise12, fhpsaop, mosmedplus; --datasets to change): the copy-0.3
          and copy-0 Mixes under the segmentation protocol of tfpp2d/phase3.py -> runs/seg_<flag>     18
Every Mix logs the per-corruption gradients (--fold-grads 100).

Evaluation (launch.py --phase maineval): evaluate_ckpt.py on the runs that make the paper's arms,
found by configuration (arm_of) wherever they live, plus the random-init floors; then seg_eval.py on
every segmentation run (already evaluated ones are skipped). Tasks on the two classification sets:
fine-tuning on 1%, 10% and 100% of the labels and the whitened k-NN (with the effective rank).
"""
from __future__ import annotations

import json
from pathlib import Path

from tfpp2d.phase1 import DATASET_EPOCHS, FAMILY, PConfig
from tfpp2d.phase2 import BEST, PairConfig, reference
from tfpp2d.phase3 import FOLD_GRADS, SEG_COMMON

SEEDS = (1, 2, 3)
MED_CLS = ("organamnist64", "octmnist64")  # the classification sets of the main study
SEG_FLAGS = ("promise12", "fhpsaop", "mosmedplus")  # where the copy controls run
GROUPS = ("organ", "oct", "octx", "seg")
FAM = {**FAMILY, "C": "copy"}
DS_NAME = {"cifar10": "CIFAR-10", "organamnist64": "OrganAMNIST", "octmnist64": "OCTMNIST",
           "msb_promise12": "Promise12", "msb_fhpsaop": "FHPsAOP", "msb_abdomenus": "AbdomenUS",
           "msb_mosmedplus": "MosMedPlus"}
DS_MODALITY = {"cifar10": "natural images", "organamnist64": "abdominal CT", "octmnist64": "retinal OCT",
               "msb_promise12": "prostate MRI", "msb_fhpsaop": "fetal ultrasound", "msb_abdomenus": "abdominal ultrasound",
               "msb_mosmedplus": "chest CT"}


# ------------------------------------------------------------------ job lists
def copy_args(rate: float, seed: int, dataset: str = "cifar10") -> list:
    """Mix of erase (its Phase 2 share, 0.3) with the copy fold at `rate` (0 = no loss on those images)."""
    a = ["--folds", "M,C", "--scheme", "mix", "--n", "4", "--p", "0.3", "--fold-p", f"M=0.3,C={rate:g}",
         "--heads", "rec", "--seed", str(seed)]
    if dataset != "cifar10":
        epochs, warmup = DATASET_EPOCHS[dataset]
        a += ["--dataset", dataset, "--epochs", str(epochs), "--warmup", str(warmup)]
    return a + FOLD_GRADS


def main_specs(subset: set = frozenset(), seg_flags=SEG_FLAGS, seeds=SEEDS) -> list:
    """(output subfolder, run name, train.py arguments) for every pretraining run this module adds."""
    want = (lambda g: not subset or g in subset)
    specs = []
    if want("organ"):
        ds, root = "organamnist64", "runs/main_organamnist64"
        for s in seeds:
            for rate in (0, 0.3):
                specs.append((root, f"main_{ds}_erase+copy{rate:g}_mix_s{s}", copy_args(rate, s, ds)))
    if want("oct"):
        ds = "octmnist64"
        for s in seeds:
            for f in ("M", "R"):  # Phase 1 slice settings on OCT
                c = BEST[f]
                pc = PConfig(c.fold, c.n, c.p, value=c.value, dataset=ds)
                specs.append((f"runs/phase1_{ds}", pc.run_name(s), pc.train_args(s)))
            r = reference("N", ds)  # noise at sigma 0.05: a Phase 2 reference, as on OrganAMNIST
            specs.append((f"runs/phase2_{ds}", f"p2_{ds}_ref_{r.key}_s{s}", r.train_args(s)))
            for b in ("N", "R"):
                pc = PairConfig("M", b, "mix", ds)
                specs.append((f"runs/phase2_{ds}", pc.run_name(s), pc.train_args(s) + FOLD_GRADS))
            specs.append((f"runs/main_{ds}", f"main_{ds}_erase+copy0.3_mix_s{s}", copy_args(0.3, s, ds)))
    if want("octx"):
        ds = "octmnist64"
        for s in seeds:
            specs.append((f"runs/main_{ds}", f"main_{ds}_erase+copy0_mix_s{s}", copy_args(0, s, ds)))
    if want("seg"):
        for flag in seg_flags:
            for rate in (0.3, 0):
                arm = f"erase+copy{rate:g}_mix"
                for s in seeds:
                    specs.append((f"runs/seg_{flag}", f"seg_{flag}_{arm}_s{s}",
                                  ["--dataset", f"msb_{flag}", *SEG_COMMON, "--folds", "M,C", "--scheme", "mix",
                                   "--p", "0.3", "--fold-p", f"M=0.3,C={rate:g}", *FOLD_GRADS, "--seed", str(s)]))
    return specs


# ------------------------------------------------------------------ runs -> arms
SINGLE = {  # fold -> (arm, p, strength argument, value)
    "M": ("erase", 0.3, None, None),
    "N": ("noise", 1.0, "noise_sigma", 0.05),
    "R": ("rotate", 0.3, None, None),
    "S": ("shuffle", 0.5, "shuffle_frac", 1.0),
    "I": ("intensity", 0.5, "int_alpha", 1.0),
}
RATE = {f: BEST[f].p for f in BEST}  # each fold's Phase 2 share of patches


def _f(v, default=float("nan")) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _close(a, b, tol: float = 1e-6) -> bool:
    return abs(_f(a) - _f(b)) <= tol


def _partner(fold: str, rates: dict, cfg: dict):
    """The arm-name part of a mix partner ('noise', 'rotate', 'copy0.3', ...) or None if off-setting."""
    if fold == "C":
        return f"copy{_f(rates.get('C')):g}"
    if fold not in SINGLE or not _close(rates.get(fold), RATE[fold]):
        return None
    _, _, arg, value = SINGLE[fold]
    if arg and not _close(cfg.get(arg), value):
        return None
    if fold == "R" and cfg.get("rot_group", "d4") != "d4":
        return None
    return SINGLE[fold][0]


def arm_of(cfg: dict):
    """(dataset, arm) for a run (or random-init floor) that is one of the paper's arms, else None.

    Arms: erase, noise, rotate, shuffle, intensity (each at its Phase 2 setting), mim (segmentation's
    SimMIM-style baseline), erase+<partner>_mix with erase on half the images, erase+<partner>_mix_f<share>,
    erase+<partner>_schedule and <partner>+erase_schedule, erase_e100 (CIFAR-10, 100 epochs), random.
    Interventions (loss normalisation, per-fold decoders, PCGrad), other heads, decoders, seams,
    strengths or lengths are not arms."""
    ds = cfg.get("dataset", "cifar10")
    if cfg.get("floor"):
        return (ds, "random") if cfg.get("floor") == "random" else None
    heads = {h.strip() for h in str(cfg.get("heads", "")).split(",") if h.strip()}
    if heads != {"rec"}:
        return None
    plain = {"decoder": "mlp", "rec_scope": "masked", "seam": "none", "sched": "cosine", "erase_fill": "mean"}
    if any(cfg.get(k, v) != v for k, v in plain.items()):
        return None
    if _f(cfg.get("aniso_sigma", 0.0), 0.0) or cfg.get("fold_loss_norm") or cfg.get("fold_decoders") or cfg.get("pcgrad"):
        return None
    seg = str(ds).startswith("msb_") or ds == "fakeseg"
    folds = list(cfg.get("folds_used") or [f.strip().upper() for f in str(cfg.get("folds", "")).split(",") if f.strip()])
    n = int(_f(cfg.get("n", 4), 4))
    length = (int(_f(cfg.get("epochs"), -1)), int(_f(cfg.get("warmup", 10), 10)))
    standard = seg or ds not in DATASET_EPOCHS or length == DATASET_EPOCHS[ds]
    if len(folds) == 1:
        f = folds[0]
        if cfg.get("fold_p"):
            return None
        if seg and f == "M" and n == 32 and _close(cfg.get("p"), 0.75):
            return ds, "mim"
        if f not in SINGLE or n != 4:
            return None
        arm, p, arg, value = SINGLE[f]
        if not _close(cfg.get("p"), p) or (arg and not _close(cfg.get(arg), value)):
            return None
        if f == "R" and cfg.get("rot_group", "d4") != "d4":
            return None
        if standard:
            return ds, arm
        if f == "M" and ds == "cifar10" and length == (100, 5):
            return ds, "erase_e100"
        return None
    if len(folds) != 2 or n != 4 or not standard:
        return None
    rates = cfg.get("fold_rates") or {}
    if not rates and cfg.get("fold_p"):
        try:
            rates = {k.strip().upper(): float(v) for k, v in (x.split("=") for x in str(cfg["fold_p"]).split(","))}
        except ValueError:
            return None
    a, b = folds
    scheme = cfg.get("scheme")
    if scheme == "mix" and a == "M" and _close(rates.get("M"), RATE["M"]):
        part = _partner(b, rates, cfg)
        if part is None:
            return None
        share = _f(cfg.get("split_frac", 0.5), 0.5)
        return ds, f"erase+{part}_mix" + ("" if _close(share, 0.5) else f"_f{share:g}")
    if scheme == "schedule" and "M" in folds and _close(rates.get("M"), RATE["M"]):
        if int(_f(cfg.get("switch_epoch", -1), -1)) not in (-1, length[0] // 2):
            return None
        other = b if a == "M" else a
        part = _partner(other, rates, cfg)
        if part is None:
            return None
        return ds, (f"erase+{part}_schedule" if a == "M" else f"{part}+erase_schedule")
    return None


def run_priority(name: str) -> int:
    """When two runs share an arm and a seed, the lower number wins: the original run before Phase 3's
    logging reruns (p3_grads_*, identical but for the gradient log)."""
    return 2 if name.startswith("p3_grads_") else 1 if name.startswith("p3_") else 0


def read_json(p: Path) -> dict:
    try:
        v = json.loads(Path(p).read_text())
        return v if isinstance(v, dict) else {}
    except (OSError, ValueError):
        return {}


def scan_runs(runs_root: Path) -> list:
    """(run directory, config, dataset, arm) for every finished run under runs_root/<folder>/<run>
    that is one of the paper's arms."""
    out = []
    for cfg_path in sorted(Path(runs_root).glob("*/*/config.json")):
        cfg = read_json(cfg_path)
        hit = arm_of(cfg) if cfg else None
        if hit:
            out.append((cfg_path.parent, cfg, hit[0], hit[1]))
    return out


# ------------------------------------------------------------------ evaluation plan
CORE_ARMS = ("erase", "noise", "rotate", "erase+noise_mix", "erase+rotate_mix", "erase+copy0_mix",
             "erase+copy0.3_mix", "random")
EVAL_TASKS = {  # dataset -> evaluate_ckpt.py tasks for the core arms
    "organamnist64": "ft1,ft10,ft100,whiten",
    "octmnist64": "ft1,ft10,ft100,whiten",
}


def floor_dir(runs_root: Path, dataset: str) -> Path:
    return Path(runs_root) / ("floors" if dataset == "cifar10" else f"floors_{dataset}")


def eval_plan(runs_root: Path, datasets=MED_CLS) -> dict:
    """{'runs': [(run dir, tasks)], 'floors': [(floor dir, like run dir, seed, tasks)]} for the paper's
    classification arms. A run needs encoder_final.pt; logging reruns (p3_grads_*) are left out."""
    runs, like = [], {}
    for d, cfg, ds, arm in scan_runs(runs_root):
        if ds not in datasets or arm == "random" or run_priority(d.name) == 2:
            continue
        if not (d / "encoder_final.pt").exists() or not (d / "results.json").exists():
            continue
        if arm in CORE_ARMS:
            runs.append((d, EVAL_TASKS[ds]))
        if arm == "erase":
            like.setdefault(ds, d)
    floors = []
    for ds in datasets:
        if ds in like:
            tasks = "probes," + EVAL_TASKS[ds]
            for s in SEEDS:
                floors.append((floor_dir(runs_root, ds) / f"random_s{s}", like[ds], s, tasks))
    return {"runs": runs, "floors": floors}
