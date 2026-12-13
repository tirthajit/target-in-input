"""Phase 2 configurations: composition of two folds, defined once for launch.py and
initial_experiments.py. Pure Python, no torch, so the launcher stays light.

Five pairs, chosen from the Phase 1 map by family. Each fold runs at its best Phase 1 setting on the
shared 4 x 4 grid of CIFAR-10, with its own share of patches (train.py --fold-p), and every pair is
compared at matched compute with the better of its two folds alone (the single-fold references are
Phase 1 runs, found by key). Reconstruction only, as in Phase 1, at seeds 1-3, without jitter, so a
pair and its references share every setting but the composition.

    pair                  schemes                      what it tests
    erase + noise         split, mix, branch, schedule does a second strong family add to the best one?
    shuffle + noise       all five                     series against parallel, two second-tier folds
    erase + rotate        split, mix, branch, schedule does a weak, locally solvable fold dilute a strong one?
    noise + rotate        all five                     series against parallel, folds of unequal value
    rotate + intensity    all five                     do two weak folds stacked beat either alone?

Erasure pairs skip Stack: a fold stacked on an erased patch has nothing left to act on. Stack applies
the first-named fold first (all three stackable pairs commute in distribution, so one order does);
Schedule runs the first-named fold for the first half of training. Branch runs two views per image,
so it trains for half the epochs to match compute. See tfpp2d/perturb.py for how each scheme uses
the per-fold shares.

On another dataset (the replications on Tiny ImageNet and OrganAMNIST), the same keys run there; single-fold references that
Phase 1 did not run on that dataset (noise at sigma 0.05 on the 64-pixel sets) join the job list.
"""
from __future__ import annotations

from dataclasses import dataclass

from tfpp2d.phase1 import DATASET_EPOCHS, FAMILY, FOLD_DEFAULTS, SEEDS, STRENGTH_ARG, PConfig, configs

# Each fold's best Phase 1 setting on the 4 x 4 grid of CIFAR-10 (no jitter): its share of patches and
# its strength argument. The single-fold reference of a pair is exactly this setting.
BEST = {
    "M": PConfig("M", 4, 0.3),
    "N": PConfig("N", 4, 1.0, value=0.05),
    "S": PConfig("S", 4, 0.5, value=1.0),
    "R": PConfig("R", 4, 0.3),
    "I": PConfig("I", 4, 0.5, value=1.0),
}
PAIRS = (("M", "N"), ("S", "N"), ("M", "R"), ("N", "R"), ("R", "I"))
SCHEMES = ("stack", "split", "mix", "branch", "schedule")


def schemes_for(a: str, b: str) -> tuple:
    return tuple(s for s in SCHEMES if not (s == "stack" and "M" in (a, b)))


def pair_name(a: str, b: str) -> str:
    return f"{FAMILY[a]}+{FAMILY[b]}"


def reference(fold: str, dataset: str = "cifar10") -> PConfig:
    """The single-fold reference setting of a fold on a dataset."""
    c = BEST[fold]
    return PConfig(c.fold, c.n, c.p, value=c.value, dataset=dataset)


def _length(dataset: str, scheme: str):
    epochs, warmup = DATASET_EPOCHS[dataset]
    if scheme == "branch":  # two views per image: half the epochs for the same forward passes
        return max(1, round(epochs / 2)), max(1, round(warmup / 2))
    return epochs, warmup


@dataclass(frozen=True)
class PairConfig:
    a: str  # first fold: applied first under Stack, trained first under Schedule
    b: str
    scheme: str
    dataset: str = "cifar10"

    @property
    def pair(self) -> str:
        return pair_name(self.a, self.b)

    @property
    def key(self) -> str:
        return f"{self.pair}_{self.scheme}"

    def run_name(self, seed: int) -> str:
        prefix = "p2" if self.dataset == "cifar10" else f"p2_{self.dataset}"
        return f"{prefix}_{self.key}_s{seed}"

    def fold_rates(self) -> dict:
        return {f: BEST[f].p for f in (self.a, self.b)}

    def train_args(self, seed: int) -> list:
        rates = self.fold_rates()
        a = ["--folds", f"{self.a},{self.b}", "--scheme", self.scheme, "--n", "4",
             "--p", f"{max(rates.values()):g}", "--fold-p", ",".join(f"{f}={r:g}" for f, r in rates.items()),
             "--heads", "rec", "--seed", str(seed)]
        for f in (self.a, self.b):
            if BEST[f].value is not None:
                a += ["--" + STRENGTH_ARG[f].replace("_", "-"), f"{BEST[f].value:g}"]
        epochs, warmup = _length(self.dataset, self.scheme)
        if self.dataset != "cifar10":
            a += ["--dataset", self.dataset]
        if (epochs, warmup) != (200, 10):
            a += ["--epochs", str(epochs), "--warmup", str(warmup)]
        return a

    def perturb_kwargs(self, epochs: int | None = None) -> dict:
        """Keyword arguments of tfpp2d.perturb.PerturbConfig (local restorers and smoke tests)."""
        rates = self.fold_rates()
        e = epochs if epochs is not None else _length(self.dataset, self.scheme)[0]
        return {"n": 4, "p": max(rates.values()), "scheme": self.scheme, "order": "AB", "split_frac": 0.5,
                "switch_epoch": e // 2, "fold_p": rates}

    def fold_kwargs(self) -> dict:
        """Fold arguments (as train.py's) for tfpp2d.perturb.build_fold: defaults plus each fold's strength."""
        kw = dict(FOLD_DEFAULTS)
        for f in (self.a, self.b):
            if BEST[f].value is not None:
                kw[STRENGTH_ARG[f]] = BEST[f].value
        return kw


def pair_configs(dataset: str = "cifar10") -> list:
    return [PairConfig(a, b, s, dataset) for a, b in PAIRS for s in schemes_for(a, b)]


def missing_references(dataset: str) -> list:
    """Single-fold references Phase 1 did not run on this dataset, as PConfigs."""
    have = {c.key for c in configs(dataset)}
    refs = {reference(f, dataset) for pair in PAIRS for f in pair}
    return sorted((c for c in refs if c.key not in have), key=lambda c: c.key)


def groups(dataset: str = "cifar10") -> set:
    g = {pair_name(a, b) for a, b in PAIRS} | set(SCHEMES)
    return g | ({"refs"} if missing_references(dataset) else set())


def phase2_specs(dataset: str = "cifar10", subset: set = frozenset(), seeds=SEEDS) -> list:
    """(run name, train.py arguments) for every Phase 2 run of a dataset. --subset takes pair names
    (erase+noise), scheme names (split) or 'refs'; a run is kept when its pair or its scheme is listed."""
    specs = []
    for c in pair_configs(dataset):
        if not subset or c.pair in subset or c.scheme in subset:
            specs += [(c.run_name(s), c.train_args(s)) for s in seeds]
    for r in missing_references(dataset):
        if not subset or "refs" in subset:
            specs += [(f"p2_{dataset}_ref_{r.key}_s{s}", r.train_args(s)) for s in seeds]
    return specs


# ------------------------------------------------------------- mapping runs back
def pair_from_run(cfg: dict):
    """The PairConfig a finished run trained, or None when it is not a Phase 2 arm."""
    if cfg.get("floor"):
        return None
    heads = {h.strip() for h in str(cfg.get("heads", "")).split(",") if h.strip()}
    folds = tuple(cfg.get("folds_used") or [])
    scheme = cfg.get("scheme")
    if heads != {"rec"} or len(folds) != 2 or folds not in PAIRS or scheme not in schemes_for(*folds):
        return None
    pc = PairConfig(folds[0], folds[1], scheme, cfg.get("dataset", "cifar10"))
    rates = cfg.get("fold_rates") or {}
    if {k: float(v) for k, v in rates.items()} != pc.fold_rates():
        return None
    for f in folds:
        if BEST[f].value is not None and float(cfg.get(STRENGTH_ARG[f], -1)) != BEST[f].value:
            return None
    if int(cfg.get("n", 4)) != 4 or cfg.get("seam", "none") != "none" or cfg.get("order", "AB") != "AB":
        return None
    if cfg.get("decoder", "mlp") != "mlp" or cfg.get("rec_scope", "masked") != "masked":
        return None
    if pc.dataset in DATASET_EPOCHS and (cfg.get("epochs"), cfg.get("warmup", 10)) != _length(pc.dataset, scheme):
        return None
    return pc
