#!/usr/bin/env python
"""The initial experiments (the paper's Appendix E, Table 7), recomputed from the runs of Phases 0 to 3.

    python initial_experiments.py                                   # output root from paths.json / TFPP_OUT
    python initial_experiments.py --root /path/to/outputs --out reports/initial_experiments.md

Reads config.json, results.json, eval_final.json and history.jsonl of the finished runs and prints one
section per row of Table 7 (also written to --out, under the output root unless absolute):

  1 Strength: 10%-label fine-tuning of every strength setting of each corruption (rate, patch size, level;
    Phases 1 and 1b; CIFAR-10, Tiny ImageNet, OrganAMNIST), the best marked, and the noise curve on CIFAR-10.
  2 Combination schemes (Phase 2 and its replications): per pair and dataset, the best scheme minus the
    better corruption alone, and the best scheme minus the worst (10%-label fine-tuning).
  3 Shares (Phase 3, CIFAR-10): erase on 10% to 90% of the images, with noise or rotation, minus erase alone
    (k-NN).
  4 Auxiliary objectives (Phase 0, CIFAR-10, rotation, seeds 1-5): the 2 x 2 factorial of the heads that
    predict where and how patches were corrupted (final-layer and multi-depth linear probes).
  5 Multi-task remedies in the 50% Mix (Phase 3, CIFAR-10): loss re-weighting, a decoder per corruption,
    PCGrad and schedules in both orders, each minus erase alone (k-NN); how often the two corruptions'
    gradients conflicted under PCGrad, and PCGrad minus the plain Mix.

Statistics as in the main study: mean and 95% t-interval over seeds, changes paired by seed; * marks an
interval that excludes zero. Pure Python and NumPy; no torch. Runs in seconds.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from tfpp2d.paths import config_path, out_root, out_root_configured  # noqa: E402
from tfpp2d.phase1 import FAMILY, config_from_run  # noqa: E402
from tfpp2d.phase2 import PAIRS, SCHEMES, pair_from_run, pair_name, reference  # noqa: E402
from tfpp2d.phase3 import FRACS, MIX_PAIRS, pair_label  # noqa: E402
from tfpp2d.stats import NAN, mean_ci, paired, significant  # noqa: E402

DATASETS = ("cifar10", "tinyimagenet", "organamnist64")  # the initial experiments' datasets
NAME = {"cifar10": "CIFAR-10", "tinyimagenet": "Tiny ImageNet", "organamnist64": "OrganAMNIST"}
HEADS_RE = re.compile(r"^p0_heads_loc(\d)_rot(\d)_s(\d+)$")


# ------------------------------------------------------------------ runs and readouts
def read_json(path: Path) -> dict:
    try:
        v = json.loads(path.read_text()) if path.exists() else {}
        return v if isinstance(v, dict) else {}
    except (OSError, ValueError):
        return {}


def load_runs(folders) -> list:
    """Every finished run (final checkpoint) under the given run folders, in folder order."""
    runs = []
    for folder in folders:
        for cfg_path in sorted(Path(folder).glob("*/config.json")):
            d = cfg_path.parent
            res, ev = read_json(d / "results.json"), read_json(d / "eval_final.json")
            if res or ev:
                runs.append({"name": d.name, "dir": d, "cfg": read_json(cfg_path), "res": res, "ev": ev})
    return runs


def _pct(v):
    if isinstance(v, dict):
        v = v.get("test")
    return None if v is None else 100.0 * float(v)


def probe(key: str):
    """A frozen readout at the end of pretraining (results.json): knn, linear, linear_multi, ..."""
    return lambda r: _pct(r["res"].get("metrics", {}).get(key))


def ft10(r):
    """Fine-tuning on 10% of the labels (evaluate_ckpt.py, eval_final.json)."""
    return _pct(r["ev"].get("ft10"))


def by_seed(rs, fn) -> dict:
    """{seed: value}; a later run with the same seed replaces an earlier one."""
    out = {}
    for r in rs:
        v = fn(r)
        if v is not None:
            out[r["cfg"].get("seed")] = v
    return out


def summary(ys: dict):
    return mean_ci(list(ys.values()))


def fmt(m, h, d: int = 1, sign: bool = False, star: bool = False) -> str:
    if math.isnan(m):
        return "–"
    s = f"{m:+.{d}f}" if sign else f"{m:.{d}f}"
    s = s if math.isnan(h) else f"{s} ± {h:.{d}f}"
    return s + (" *" if star and significant(m, h) else "")


def table(header: list, rows: list) -> list:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
        ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def folders(runs_dir: Path, names) -> list:
    return [runs_dir / n for n in names if (runs_dir / n).is_dir()]


# ------------------------------------------------------------------ 1 strength
def strength(runs_dir: Path) -> list:
    runs = load_runs(folders(runs_dir, ["phase0", "phase0b", "phase1", "phase1b"]
                                       + [f"phase1_{d}" for d in DATASETS[1:]]))
    settings = {}
    for r in runs:
        pc = config_from_run(r["cfg"])
        if pc is not None and pc.dataset in DATASETS and not pc.jitter and pc.rot_group == "d4":
            settings.setdefault((pc.dataset, pc.family), {}).setdefault(pc.key, []).append(r)
    md = ["## 1 Strength of each corruption (10%-label fine-tuning, %)", "",
          "Every strength setting (rate, patch size, level) of each corruption; ▲ marks the best on each dataset.", ""]
    for ds in DATASETS:
        rows = []
        for fam in FAMILY.values():
            got = settings.get((ds, fam), {})
            stats = {k: summary(by_seed(rs, ft10)) for k, rs in got.items()}
            stats = {k: v for k, v in stats.items() if v[2]}
            if not stats:
                continue
            best = max(stats, key=lambda k: stats[k][0])
            for k in sorted(stats):
                m, h, n = stats[k]
                rows.append([fam, k, n, fmt(m, h) + (" ▲" if k == best else "")])
        if rows:
            md += [f"### {NAME[ds]}", ""] + table(["corruption", "setting", "seeds", "FT 10%"], rows)
    curve = settings.get(("cifar10", "noise"), {})
    pts = []
    for k, rs in curve.items():
        sig = re.search(r"_sig([0-9.]+)$", k)
        if sig and "_n4_p1_" in k:
            pts.append((float(sig.group(1)), summary(by_seed(rs, ft10))))
    if pts:
        md += ["### Noise on CIFAR-10, from plain autoencoding (σ = 0) up", ""]
        md += table(["σ", "FT 10%"], [[f"{s:g}", fmt(*st[:2])] for s, st in sorted(pts)])
    return md


# ------------------------------------------------------------------ 2 combination schemes
def schemes(runs_dir: Path) -> list:
    runs = load_runs(folders(runs_dir, ["phase2"] + [f"phase2_{d}" for d in DATASETS[1:]]
                                       + ["phase0", "phase0b", "phase1"] + [f"phase1_{d}" for d in DATASETS[1:]]))
    arms, refs = {}, {}
    for r in runs:
        pc = pair_from_run(r["cfg"])
        if pc is not None and pc.dataset in DATASETS:
            arms.setdefault((pc.dataset, pc.key), []).append(r)
    ref_keys = {(ds, reference(f, ds).key): f for ds in DATASETS for pair in PAIRS for f in pair}
    for r in runs:
        pc = config_from_run(r["cfg"])
        if pc is not None and (pc.dataset, pc.key) in ref_keys:
            refs.setdefault((pc.dataset, ref_keys[(pc.dataset, pc.key)]), []).append(r)
    md = ["## 2 How two corruptions are combined (10%-label fine-tuning, points)", "",
          "Best scheme minus the better corruption alone, and best minus worst scheme; schemes are picked "
          "after the fact.", ""]
    rows, worse, better, effects = [], [], [], []
    for ds in DATASETS:
        for a, b in PAIRS:
            pair = {}
            for s in SCHEMES:
                ys = by_seed(arms.get((ds, f"{pair_name(a, b)}_{s}"), []), ft10)
                if ys:
                    pair[s] = ys
            if not pair:
                continue
            ma, mb = (summary(by_seed(refs.get((ds, f), []), ft10))[0] for f in (a, b))
            top = a if (ma if not math.isnan(ma) else -1) >= (mb if not math.isnan(mb) else -1) else b
            ref = by_seed(refs.get((ds, top), []), ft10)
            means = {s: summary(v)[0] for s, v in pair.items()}
            best_s, worst_s = max(means, key=means.get), min(means, key=means.get)
            d = paired(pair[best_s], ref)
            e = paired(pair[best_s], pair[worst_s]) if len(pair) > 1 else (NAN, NAN, 0)
            if significant(*d[:2]):
                (worse if d[0] < 0 else better).append(d[0])
            if not math.isnan(e[0]):
                effects.append(e[0])
            rows.append([NAME[ds], pair_name(a, b), f"{best_s} vs {FAMILY[top]} alone", fmt(*d[:2], sign=True, star=True),
                         f"{best_s} − {worst_s}" if len(pair) > 1 else "–", fmt(*e[:2], sign=True, star=True)])
    md += table(["dataset", "pair", "best scheme", "Δ better alone", "schemes", "Δ best − worst"], rows)
    md.append(f"Pair–dataset combinations: {len(rows)}; best scheme significantly better than the better corruption "
              f"alone: {len(better)}; significantly worse: {len(worse)}"
              + (f" (by {min(-x for x in worse):.1f} to {max(-x for x in worse):.1f} points)" if worse else "")
              + (f"; largest best − worst scheme: {max(effects):.1f} points." if effects else "."))
    return md + [""]


# ------------------------------------------------------------------ 3 and 5: Phase 3 on CIFAR-10
def phase3_runs(runs_dir: Path):
    runs = load_runs(folders(runs_dir, ["phase3", "phase2", "phase0", "phase0b", "phase1"]))
    singles, p2, p3 = {}, {}, {}
    for r in runs:
        if r["cfg"].get("dataset", "cifar10") != "cifar10":
            continue
        if r["name"].startswith("p3_"):
            p3.setdefault(r["name"].rsplit("_s", 1)[0], []).append(r)
            continue
        pc = pair_from_run(r["cfg"])
        if pc is not None:
            p2.setdefault(pc.key, []).append(r)
            continue
        c1 = config_from_run(r["cfg"])
        if c1 is not None:
            for f in ("M", "N", "R"):
                if c1.key == reference(f).key:
                    singles.setdefault(f, []).append(r)
    return singles, p2, p3


def shares(runs_dir: Path) -> list:
    singles, p2, p3 = phase3_runs(runs_dir)
    knn = probe("knn")
    erase = by_seed(singles.get("M", []), knn)
    md = ["## 3 Share of each corruption (CIFAR-10, k-NN, points)", "",
          f"Erase alone: {fmt(*summary(erase)[:2])} ({len(erase)} seeds). Δ: Mix minus erase alone, paired by seed.", ""]
    rows, deltas = [], []
    for a, b in MIX_PAIRS:
        pl = pair_label(a, b)
        pts = [(f, by_seed(p3.get(f"p3_frac_{pl}_mix_f{f:g}", []), knn)) for f in FRACS[:2]]
        pts.append((0.5, by_seed(p2.get(f"{pl}_mix", []), knn)))
        pts += [(f, by_seed(p3.get(f"p3_frac_{pl}_mix_f{f:g}", []), knn)) for f in FRACS[2:]]
        for f, ys in pts:
            d = paired(ys, erase)
            if not math.isnan(d[0]):
                deltas.append(d)
            rows.append([pl, f"{f:g}", fmt(*summary(ys)[:2]), fmt(*d[:2], sign=True, star=True)])
    md += table(["pair", "erase's share of the images", "k-NN", "Δ vs erase alone"], rows)
    below = [d for d in deltas if significant(*d[:2]) and d[0] < 0]
    if below:
        md.append(f"Significantly below erase alone: {len(below)} of {len(deltas)} shares, by "
                  f"{min(-d[0] for d in below):.1f} to {max(-d[0] for d in below):.1f} points.")
    return md + [""]


def pcgrad_conflicts(rs, skip_frac: float = 0.1):
    """Mean share of steps on which the two corruptions' encoder gradients conflicted (negative cosine),
    and their mean cosine, over the epochs after the first `skip_frac` of training, per run."""
    shares_, coss = [], []
    for r in rs:
        hs = []
        p = Path(r["dir"]) / "history.jsonl"
        if p.exists():
            for line in p.read_text().splitlines():
                try:
                    h = json.loads(line)
                except ValueError:
                    continue
                if "pc_conflict" in h:
                    hs.append(h)
        hs = hs[len(hs) // int(round(1 / skip_frac)):] if hs else []
        if hs:
            shares_.append(float(np.mean([h["pc_conflict"] for h in hs])))
            coss.append(float(np.mean([h["pc_cos"] for h in hs])))
    return mean_ci(shares_), mean_ci(coss)


def remedies(runs_dir: Path) -> list:
    singles, p2, p3 = phase3_runs(runs_dir)
    knn = probe("knn")
    erase = by_seed(singles.get("M", []), knn)
    md = ["## 5 Multi-task remedies in the 50% Mix (CIFAR-10, k-NN, points)", ""]
    rows, deltas = [], []
    for a, b in MIX_PAIRS:
        pl = pair_label(a, b)
        partner = pl.split("+")[1]
        plain = by_seed(p2.get(f"{pl}_mix", []) or p3.get(f"p3_grads_{pl}_mix", []), knn)
        rows.append([pl, "plain Mix", fmt(*summary(plain)[:2]), "–", fmt(*paired(plain, erase)[:2], sign=True, star=True)])
        for label, key in (("loss re-weighting", "norm"), ("a decoder per corruption", "fdec"), ("PCGrad", "pcgrad")):
            ys = by_seed(p3.get(f"p3_{key}_{pl}_mix", []), knn)
            d1, d2 = paired(ys, plain), paired(ys, erase)
            deltas.append(d2)
            rows.append([pl, label, fmt(*summary(ys)[:2]), fmt(*d1[:2], sign=True, star=True),
                         fmt(*d2[:2], sign=True, star=True)])
        for label, ys in ((f"erase, then {partner}", by_seed(p2.get(f"{pl}_schedule", []), knn)),
                          (f"{partner}, then erase", by_seed(p3.get(f"p3_rev_{partner}+erase_schedule", []), knn))):
            d2 = paired(ys, erase)
            deltas.append(d2)
            rows.append([pl, label, fmt(*summary(ys)[:2]), "–", fmt(*d2[:2], sign=True, star=True)])
    md += [f"Erase alone: {fmt(*summary(erase)[:2])}.", ""]
    md += table(["pair", "remedy", "k-NN", "Δ vs plain Mix", "Δ vs erase alone"], rows)
    ok = [d for d in deltas if not math.isnan(d[0])]
    if ok:
        md.append(f"Every remedy minus erase alone: {min(d[0] for d in ok):+.1f} to {max(d[0] for d in ok):+.1f} points "
                  f"({sum(significant(*d[:2]) and d[0] < 0 for d in ok)} of {len(ok)} significantly below).")
    lines = []
    for a, b in MIX_PAIRS:
        pl = pair_label(a, b)
        share, cos = pcgrad_conflicts(p3.get(f"p3_pcgrad_{pl}_mix", []))
        if share[2]:
            lines.append(f"- {pl}: the gradients conflicted on {100 * share[0]:.1f}% of steps (mean cosine "
                         f"{cos[0]:.2f}; {share[2]} runs, after the first 10% of training).")
    if lines:
        md += ["", "PCGrad between the two corruptions' loss terms:"] + lines
    return md + [""]


# ------------------------------------------------------------------ 4 auxiliary objectives
def heads(runs_dir: Path) -> list:
    runs = load_runs(folders(runs_dir, ["phase0"]))
    md = ["## 4 Auxiliary objectives (CIFAR-10, rotation; heads that predict where and how patches were "
          "corrupted; points)", ""]
    rows = []
    for key, label in (("linear", "linear probe, final layer"), ("linear_multi", "linear probe, multi-depth")):
        cells = {}
        for r in runs:
            m = HEADS_RE.match(r["name"])
            v = probe(key)(r) if m else None
            if v is not None:
                cells.setdefault((int(m[1]), int(m[2])), {})[int(m[3])] = v
        if len(cells) < 4:
            continue
        seeds = sorted(set.intersection(*(set(c) for c in cells.values())))
        y = {k: np.array([cells[k][s] for s in seeds]) for k in ((0, 0), (0, 1), (1, 0), (1, 1))}
        effects = {
            "where-head (main effect)": (y[(1, 0)] - y[(0, 0)] + y[(1, 1)] - y[(0, 1)]) / 2,
            "rotation head (main effect)": (y[(0, 1)] - y[(0, 0)] + y[(1, 1)] - y[(1, 0)]) / 2,
            "both heads vs restoration only": y[(1, 1)] - y[(0, 0)],
        }
        for name, v in effects.items():
            rows.append([label, name, len(seeds), fmt(*mean_ci(v)[:2], sign=True, star=True)])
    return md + (table(["readout", "effect", "seeds", "points"], rows) if rows else ["No Phase 0 runs found.", ""])


# ------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None, help="the output root with runs/ (default: TFPP_OUT or paths.json)")
    ap.add_argument("--out", default="reports/initial_experiments.md", help="relative paths are under the root")
    args = ap.parse_args(argv)
    if args.root:
        root = Path(args.root).expanduser().resolve()
    elif out_root_configured():
        root = out_root().resolve()
    else:
        raise SystemExit(f"No output root is set (neither TFPP_OUT nor out_root in {config_path()}); pass --root.")
    runs_dir = root / "runs"
    if not runs_dir.is_dir():
        raise SystemExit(f"{root} has no runs/ folder")
    md = ["# Initial experiments (Appendix E)", "", f"From {runs_dir}. Mean ± 95% t-interval over seeds; "
          "Δ paired by seed; * the interval excludes 0.", ""]
    md += strength(runs_dir) + schemes(runs_dir) + shares(runs_dir) + heads(runs_dir) + remedies(runs_dir)
    text = "\n".join(md) + "\n"
    out = Path(args.out) if Path(args.out).is_absolute() else root / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
