"""Phase 1 configurations (single corruptions at several strengths), defined once: launch.py (job
lists), solvability_probe.py (local restorers) and the analysis scripts all read this module, so a
setting has one name everywhere. Pure Python, no torch, so the launcher stays light.

Every Phase 1 configuration is a single fold trained with reconstruction only (heads 'rec',
loss on perturbed patches), at seeds 1-3. Settings already trained in Phase 0/0b carry a `reuse`
prefix: the launcher skips them and the analysis finds the old runs from their config.json.

Phase 1b adds five CIFAR-10 settings with the same machinery (configs_1b, launch.py --phase 1b):
noise at sigma 0 (a plain autoencoder: no damage, loss on every patch), 0.01 and 0.02, the weak end
of the noise curve; and erasure and rotation with 2-px jitter that leaves the damaged patches in
place (jitter_scope 'context', key suffix j2c), a jitter arm that is fair to erasure.

Datasets. CIFAR-10 carries the full map. Two second datasets repeat a 13-setting slice of it at
their native 64 x 64: OrganAMNIST (abdominal CT, whose anatomy has a fixed orientation, so rotation
and local shuffle keep their meaning) and Tiny ImageNet (natural images). Together they separate a
change of domain from a change of resolution. Spatial knobs are in reference pixels (1/32 of the
image side) and the token grid is 8 x 8 everywhere, so a setting keeps its key, and its relative
geometry, on every dataset. Each dataset trains for the optimizer steps of 200 CIFAR-10 epochs.
"""
from __future__ import annotations

from dataclasses import dataclass

FAMILY = {"M": "erase", "R": "rotate", "N": "noise", "G": "blur", "S": "shuffle", "I": "intensity"}
STRENGTH_ARG = {"N": "noise_sigma", "G": "blur_sigma", "S": "shuffle_frac", "I": "int_alpha"}
STRENGTH_TAG = {"N": "sig", "G": "sig", "S": "frac", "I": "alpha"}
FOLD_DEFAULTS = {"rot_group": "d4", "int_alpha": 1.0, "noise_sigma": 0.1, "blur_sigma": 1.0, "shuffle_frac": 1.0,
                 "erase_fill": "mean"}

# image side and training-set size of every dataset Phase 1 can train on
IMAGE_SIZE = {"cifar10": 32, "svhn": 32, "tinyimagenet": 64, "organamnist64": 64, "organamnist128": 128,
              "pathmnist64": 64, "octmnist64": 64}
TRAIN_SIZE = {"cifar10": 50000, "svhn": 73257, "tinyimagenet": 100000, "organamnist64": 34581,
              "organamnist128": 34581, "pathmnist64": 89996, "octmnist64": 97477}
SECOND = ("organamnist64", "tinyimagenet")  # the replication slices Phase 1 runs
SLICE_DATASETS = ("organamnist64", "tinyimagenet", "organamnist128", "pathmnist64", "svhn",
                  "octmnist64")  # all that can take one (OCTMNIST: the main study, tfpp2d/main_study.py)


def _length(dataset: str):
    """(epochs, warmup epochs): the optimizer steps of 200 CIFAR-10 epochs with a 10-epoch warmup."""
    if dataset == "cifar10":
        return 200, 10
    n = TRAIN_SIZE[dataset]
    return round(200 * 50000 / n), max(1, round(10 * 50000 / n))


DATASET_EPOCHS = {ds: _length(ds) for ds in TRAIN_SIZE}
DATASET_ARGS = {ds: ([] if ds == "cifar10" else ["--dataset", ds, "--epochs", str(e), "--warmup", str(w)])
                for ds, (e, w) in DATASET_EPOCHS.items()}
SEEDS = (1, 2, 3)


def token_size(image_size: int) -> int:
    """train.py's default token size: an 8 x 8 token grid at every resolution (4 px at 32 x 32)."""
    return image_size // 8


@dataclass(frozen=True)
class PConfig:
    fold: str  # R, M, N, G, S or I
    n: int  # perturbation grid: n x n patches (n = 4 gives 8-pixel patches on 32 x 32 images)
    p: float  # fraction of patches perturbed
    value: float | None = None  # strength argument of N, G, S and I (see STRENGTH_ARG)
    jitter: int = 0  # patch jitter in reference pixels (0 = none)
    rot_group: str = "d4"
    dataset: str = "cifar10"
    reuse: str = ""  # name prefix of Phase 0/0b runs that already cover this setting
    jitter_scope: str = "all"  # 'all' shifts every patch; 'context' leaves the damaged ones in place (1b)

    @property
    def family(self) -> str:
        return FAMILY[self.fold]

    @property
    def strength_name(self) -> str:
        return STRENGTH_ARG.get(self.fold, "")

    @property
    def key(self) -> str:
        parts = [self.family]
        if self.fold == "R" and self.rot_group != "d4":
            parts.append(self.rot_group)
        parts += [f"n{self.n}", f"p{self.p:g}"]
        if self.value is not None:
            parts.append(f"{STRENGTH_TAG[self.fold]}{self.value:g}")
        if self.jitter:
            parts.append(f"j{self.jitter}" + ("c" if self.jitter_scope == "context" else ""))
        return "_".join(parts)

    @property
    def phase(self) -> str:
        return "1b" if self in configs_1b(self.dataset) else "1"

    def run_name(self, seed: int) -> str:
        prefix = "p1b" if self.phase == "1b" else "p1"
        prefix += "" if self.dataset == "cifar10" else f"_{self.dataset}"
        return f"{prefix}_{self.key}_s{seed}"

    def perturb_kwargs(self, px: int = 1) -> dict:
        """Keyword arguments of tfpp2d.perturb.PerturbConfig for this setting at px = side / 32."""
        return {"n": self.n, "p": self.p, "seam": "jitter" if self.jitter else "none",
                "seam_width": max(1, self.jitter) * px, "jitter_scope": self.jitter_scope}

    def fold_kwargs(self) -> dict:
        kw = dict(FOLD_DEFAULTS)
        if self.fold == "R":
            kw["rot_group"] = self.rot_group
        if self.value is not None:
            kw[STRENGTH_ARG[self.fold]] = self.value
        return kw

    def train_args(self, seed: int) -> list:
        a = ["--folds", self.fold, "--n", str(self.n), "--p", f"{self.p:g}", "--heads", "rec", "--seed", str(seed)]
        if self.fold == "R" and self.rot_group != "d4":
            a += ["--rot-group", self.rot_group]
        if self.value is not None:
            a += ["--" + STRENGTH_ARG[self.fold].replace("_", "-"), f"{self.value:g}"]
        if self.jitter:
            a += ["--seam", "jitter", "--seam-width", str(self.jitter)]
            if self.jitter_scope != "all":
                a += ["--jitter-scope", self.jitter_scope]
        return a + DATASET_ARGS[self.dataset]


def configs(dataset: str = "cifar10") -> list:
    """Every Phase 1 configuration for a dataset, reused ones included."""
    if dataset == "cifar10":
        c = [PConfig("M", 8, p, reuse="p0b_mim_mlp" if p == 0.75 else "") for p in (0.25, 0.5, 0.75, 0.9, 0.95)]
        c += [PConfig("M", 4, p) for p in (0.3, 0.6)]
        c += [PConfig("R", 4, 0.3, reuse="p0_heads_loc0_rot0"), PConfig("R", 4, 0.75), PConfig("R", 2, 0.5),
              PConfig("R", 4, 0.3, rot_group="c4", reuse="p0b_c4_loc0_rot0")]
        c += [PConfig("N", 4, 1.0, value=v) for v in (0.05, 0.15, 0.4)]
        c += [PConfig("G", 4, 1.0, value=v) for v in (1.0, 2.5)]
        c += [PConfig("S", 4, 0.5, value=1.0), PConfig("I", 4, 0.5, value=1.0)]
        # patch jitter, which removes the border cues between patches
        c += [PConfig("R", 4, 0.3, jitter=1, reuse="p0b_jitter_loc0_rot0"), PConfig("R", 4, 0.3, jitter=2),
              PConfig("M", 4, 0.3, jitter=1), PConfig("M", 4, 0.3, jitter=2)]
        return c
    if dataset in SLICE_DATASETS:  # the same 13 keys as on CIFAR-10, every family included
        d = dataset
        c = [PConfig("M", 8, p, dataset=d) for p in (0.25, 0.5, 0.75, 0.9)]
        c += [PConfig("M", 4, 0.3, jitter=j, dataset=d) for j in (0, 2)]
        c += [PConfig("R", 4, 0.3, jitter=j, dataset=d) for j in (0, 2)] + [PConfig("R", 4, 0.75, dataset=d)]
        c += [PConfig("N", 4, 1.0, value=0.15, dataset=d), PConfig("G", 4, 1.0, value=1.0, dataset=d)]
        c += [PConfig("S", 4, 0.5, value=1.0, dataset=d), PConfig("I", 4, 0.5, value=1.0, dataset=d)]
        return c
    raise ValueError(f"no Phase 1 configurations for dataset {dataset!r}; choose cifar10 or one of {SLICE_DATASETS}")


def configs_1b(dataset: str = "cifar10") -> list:
    """Phase 1b's new settings (CIFAR-10 only): the weak end of the noise curve, down to no damage at
    all, and a jitter arm that leaves the damaged patches in place."""
    if dataset != "cifar10":
        return []
    c = [PConfig("N", 4, 1.0, value=v) for v in (0.0, 0.01, 0.02)]
    c += [PConfig(f, 4, 0.3, jitter=2, jitter_scope="context") for f in ("M", "R")]
    return c


def all_configs(dataset: str = "cifar10") -> list:
    """Every Phase 1 and 1b setting of a dataset: what the probes and analyses score."""
    return configs(dataset) + configs_1b(dataset)


def group_of(cfg: PConfig) -> str:
    """Launcher job group: jittered settings form the 'jitter' group (1B); others go by family.
    Phase 1b: 'noise' (the weak end of the noise curve) and 'jitter' (the fair jitter arm)."""
    return "jitter" if cfg.jitter else cfg.family


# Head-only training (no reconstruction) with token-level heads or a lower learning rate, 2 seeds each.
B7_SPECS = [
    (f"p1_b7_{tag}_s{s}", ["--folds", "R", "--heads", heads, *extra, "--seed", str(s)])
    for tag, heads, extra in (
        ("token_loc", "loc", ["--head-mode", "token"]),
        ("token_locrot", "loc,param", ["--head-mode", "token"]),
        ("lowlr_locrot", "loc,param", ["--lr", "3e-4"]),
    )
    for s in (1, 2)
]


def phase1_specs(dataset: str, subset: set, seeds=SEEDS) -> list:
    """(run name, train.py arguments) for every new Phase 1 run of a dataset."""
    specs = []
    for cfg in configs(dataset):
        if cfg.reuse or (subset and group_of(cfg) not in subset):
            continue
        specs += [(cfg.run_name(s), cfg.train_args(s)) for s in seeds]
    if dataset == "cifar10" and (not subset or "b7" in subset):
        specs += B7_SPECS
    return specs


def groups(dataset: str) -> set:
    g = {group_of(c) for c in configs(dataset) if not c.reuse}
    return g | ({"b7"} if dataset == "cifar10" else set())


def phase1b_specs(subset: set, seeds=SEEDS) -> list:
    """(run name, train.py arguments) for every Phase 1b run: 5 settings x 3 seeds on CIFAR-10."""
    return [(c.run_name(s), c.train_args(s)) for c in configs_1b("cifar10")
            if not subset or group_of(c) in subset for s in seeds]


def groups_1b() -> set:
    return {group_of(c) for c in configs_1b("cifar10")}


# ------------------------------------------------------------- mapping runs back
_OBJECTIVE = {"decoder": "mlp", "rec_scope": "masked", "sched": "cosine", "lam_rec": 1.0, "lr": 0.001,
              "aniso_sigma": 0.0, "scheme": "single", "erase_fill": "mean"}
_ARCH = {"bs": 512, "wd": 0.05, "dim": 192, "depth": 12, "attn_heads": 3}  # checked on real datasets, with the token size


def config_from_run(cfg: dict):
    """The PConfig a finished run trained, or None when it is not a Phase 1 setting
    (other heads, decoder, schedule, length or architecture)."""
    if cfg.get("floor"):
        return None
    heads = {h.strip() for h in str(cfg.get("heads", "")).split(",") if h.strip()}
    folds = cfg.get("folds_used") or []
    if heads != {"rec"} or len(folds) != 1 or folds[0] not in FAMILY or cfg.get("fold_p"):
        return None
    for k, v in _OBJECTIVE.items():
        if cfg.get(k, v) != v:
            return None
    dataset = cfg.get("dataset", "cifar10")
    if dataset in DATASET_EPOCHS:  # unknown datasets (the smoke test's fake sets) skip length and size checks
        if (cfg.get("epochs"), cfg.get("warmup", 10)) != DATASET_EPOCHS[dataset]:
            return None
        arch = {**_ARCH, "patch": token_size(IMAGE_SIZE[dataset])}
        if any(cfg.get(k, v) != v for k, v in arch.items()):
            return None
    seam = cfg.get("seam", "none")
    if seam not in ("none", "jitter"):
        return None
    fold = folds[0]
    jitter = int(cfg.get("seam_width", 1)) if seam == "jitter" else 0
    return PConfig(fold, int(cfg.get("n", 4)), float(cfg.get("p", 0.3)),
                   value=float(cfg.get(STRENGTH_ARG[fold], FOLD_DEFAULTS[STRENGTH_ARG[fold]])) if fold in STRENGTH_ARG else None,
                   jitter=jitter, rot_group=cfg.get("rot_group", "d4") if fold == "R" else "d4", dataset=dataset,
                   jitter_scope=cfg.get("jitter_scope", "all") if jitter else "all")
