#!/usr/bin/env python
"""Tables, figures and in-text numbers of the paper, generated from the runs' outputs.

    python make_paper_assets.py --paper paper/                                 # output root from paths.json / TFPP_OUT
    python make_paper_assets.py --paper paper/ --root /path/to/outputs         # another output root
    python make_paper_assets.py --paper paper/ --data-root /path/to/datasets   # also Figure 1 (example images)
    python make_paper_assets.py --paper paper/ --check paper/main.tex          # also check a LaTeX draft

Reads every run folder under <root>/runs (config.json, results.json, eval_final.json, seg_eval.json,
history.jsonl), finds the paper's arms by their configuration (tfpp2d/main_study.py: arm_of), so it does
not matter which phase or folder a run came from, and writes

    <paper>/generated/numbers.tex   every number the text quotes, as \\res{key}
    <paper>/generated/numbers.txt   the same numbers with a one-line description, for checking
    <paper>/generated/tab_*.tex     one tabular per table (tab_main, tab_other, tab_decomp_all, tab_grad and
                                    tab_rank are the paper's)
    <paper>/generated/summary.md    every table in Markdown, with the seeds behind each cell and what is missing
    <paper>/generated/rows.csv      one row per dataset, arm and metric (mean, 95% CI, seeds, paired change)
    <paper>/figures/fig_*.pdf       Figures 1 (fig_corruptions), 2 (fig_decomp) and 3 (fig_labels), with a .png each

The rotation-naming numbers of the local restorers come from reports/solvability/solvability_<dataset>.csv
(solvability_probe.py). Statistics: mean and 95% t-interval over seeds; every change is paired by seed.
A cell with no finished runs prints '--'; summary.md lists what is missing. Needs numpy and matplotlib;
no torch. Runs in seconds.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from tfpp2d.main_study import DS_MODALITY, DS_NAME, arm_of, read_json, run_priority  # noqa: E402
from tfpp2d.paths import config_path, data_root, dataset_dir, out_root, out_root_configured  # noqa: E402
from tfpp2d.stats import mean_ci, paired  # noqa: E402

# figure style: one validated categorical order, a marker per partner as the second channel
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
CONTEXT_GREY = "#a8a7a2"


NAN = float("nan")
CLS = ("organamnist64", "octmnist64", "cifar10", "tinyimagenet")  # medical first; natural images as the control
MED = ("organamnist64", "octmnist64")
# the paper's main text covers CT and MRI; the other sets are reported in its appendix
MAIN_CLS = ("organamnist64",)
MAIN_SEG = ("msb_promise12", "msb_mosmedplus")
OTHER_CLS = ("octmnist64", "cifar10")
OTHER_SEG = ("msb_fhpsaop",)
# the sets the paper's appendix reports as a replication
APPX_CLS = ("octmnist64",)
APPX_SEG = ("msb_fhpsaop",)
PAPER_SETS = (*MAIN_CLS, *MAIN_SEG, *APPX_CLS, *APPX_SEG)
SEG = MAIN_SEG + OTHER_SEG
TAG = {"cifar10": "c10", "tinyimagenet": "tin", "organamnist64": "org", "octmnist64": "oct",
       "msb_promise12": "pro", "msb_fhpsaop": "fhp", "msb_abdomenus": "abd", "msb_mosmedplus": "mos"}
NAME = {**DS_NAME, "tinyimagenet": "Tiny ImageNet"}
MODALITY = {**DS_MODALITY, "tinyimagenet": "natural images"}

ARM_TAG = {"random": "rand", "erase": "erase", "noise": "noise", "rotate": "rotate", "mim": "mim",
           "erase+noise_mix": "mixN", "erase+rotate_mix": "mixR", "erase+copy0.3_mix": "mixC", "erase+copy0_mix": "dil",
           "erase+noise_schedule": "schN", "erase+rotate_schedule": "schR", "erase_e100": "erase100"}
ARM_TEX = {"random": "Random init", "erase": "Erase (masking)", "noise": "Noise", "rotate": "Rotate",
           "mim": "MIM (75\\% of tokens)", "erase+noise_mix": "Erase + noise", "erase+rotate_mix": "Erase + rotate",
           "erase+copy0.3_mix": "Erase + copy", "erase+copy0_mix": "Erase + nothing",
           "erase+noise_schedule": "Erase $\\to$ noise", "erase+rotate_schedule": "Erase $\\to$ rotate"}
ARM_MD = {k: v.replace("\\%", "%").replace("$\\to$", "→") for k, v in ARM_TEX.items()}
PARTNERS = ("N", "R", "C")
MIX = {"N": "erase+noise_mix", "R": "erase+rotate_mix", "C": "erase+copy0.3_mix"}
SINGLE_OF = {"N": "noise", "R": "rotate"}
PNAME = {"N": "noise", "R": "rotate", "C": "copy"}
PCOLOR = {"erase": "#2a78d6", "N": "#eb6834", "R": "#eda100", "C": "#1baf7a", "dil": CONTEXT_GREY}
PMARK = {"erase": "o", "N": "s", "R": "D", "C": "^", "dil": "o"}
DCOLOR = {"cifar10": "#2a78d6", "tinyimagenet": "#7a8fb0", "organamnist64": "#eb6834", "octmnist64": "#1baf7a",
          "msb_promise12": "#eb6834", "msb_fhpsaop": "#1baf7a", "msb_abdomenus": "#eda100", "msb_mosmedplus": "#2a78d6"}
DMARK = {"cifar10": "o", "tinyimagenet": "v", "organamnist64": "s", "octmnist64": "D",
         "msb_promise12": "s", "msb_fhpsaop": "D", "msb_abdomenus": "^", "msb_mosmedplus": "o"}
FULL, HALF = 6.0, 2.95  # text width and half of it, inches


# ====================================================================== metrics
def _pct(v):
    if isinstance(v, dict):
        v = v.get("test")
    return None if v is None else 100.0 * v


def _probe(key: str):
    """A frozen readout of results.json (k-NN and linear probes at the end of training), or of the
    'probes' task in eval_final.json (random-init floors)."""
    def f(r):
        v = r["res"].get("metrics", {}).get(key)
        if v is None:
            v = r["ev"].get("probes", {}).get(key)
        return _pct(v)
    return f


def _ft(task: str):
    """A fine-tuning task of eval_final.json (ft1, ft10, ft100)."""
    return lambda r: _pct(r["ev"].get(task))


FN = {"knn": _probe("knn"), "linear": _probe("linear"), "linear_multi": _probe("linear_multi"),
      "linear_10pct": _probe("linear_10pct"), "linear_1pct": _probe("linear_1pct"),
      "ft1": _ft("ft1"), "ft10": _ft("ft10"), "ft100": _ft("ft100")}


def _white(part: str, key: str, scale: float = 100.0):
    def f(r):
        v = (r["ev"].get("whiten") or {}).get(part, {}).get(key)
        return None if v is None else scale * float(v)
    return f


def _seg(task: str):
    def f(r):
        v = (r.get("sev") or {}).get(task)
        return None if not isinstance(v, dict) else 100.0 * float(v["test"]["dice"])
    return f


def metric_fns(probe: str) -> dict:
    fns = {
        "knn": FN["knn"], "lin": FN[probe], "ft10": FN["ft10"], "ft1": FN["ft1"], "ft100": FN["ft100"],
        "lin1": FN["linear_1pct"], "lin10": FN["linear_10pct"], "lin100": FN["linear"],
        "knnr": _white("final", "knn"), "knns": _white("final", "knn_std"), "knnw": _white("final", "knn_white"),
        "erank": _white("final", "eff_rank", 1.0), "top1": _white("final", "top1_var"),
    }
    return fns


SEG_FNS = {"lin": _seg("lin"), "ft10": _seg("ft10"), "ft100": _seg("ft100")}
METRIC_TEX = {"knn": "$k$-NN", "lin": "Probe", "ft10": "FT 10\\%", "ft1": "FT 1\\%", "ft100": "FT 100\\%",
              "lin1": "Probe 1\\%", "lin10": "Probe 10\\%", "lin100": "Probe 100\\%", "knnr": "$k$-NN",
              "knns": "$k$-NN, standardised", "knnw": "$k$-NN, whitened", "erank": "effective rank"}
SEG_TEX = {"lin": "Linear (frozen)", "ft10": "FT 10\\%", "ft100": "FT 100\\%"}


def isnan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def fnum(x, d: int = 1, sign: bool = False) -> str:
    """A number for LaTeX text or tables: a real minus sign, an optional plus sign, never '-0.0'."""
    if isnan(x):
        return "--"
    s = f"{abs(x):.{d}f}"
    if float(s) == 0.0:
        return s
    return ("\\ensuremath{-}" if x < 0 else ("+" if sign else "")) + s


def fpm(m, h, d: int = 1, sign: bool = False) -> str:
    """mean ± half-width for running text."""
    if isnan(m):
        return "--"
    return fnum(m, d, sign) if isnan(h) else f"{fnum(m, d, sign)}\\,\\ensuremath{{\\pm}}\\,{h:.{d}f}"


def tpm(m, h, d: int = 1, sign: bool = False, bold: bool = False) -> str:
    """mean ± half-width for a table cell (the interval in a smaller size)."""
    if isnan(m):
        return "--"
    core = fnum(m, d, sign)
    if bold:
        core = f"\\textbf{{{core}}}"
    return core if isnan(h) else f"{core}{{\\scriptsize\\,$\\pm$\\,{h:.{d}f}}}"


# ====================================================================== data
class Data:
    """Every run that is one of the paper's arms, grouped by (dataset, arm)."""

    def __init__(self, root: Path, probe: str = "linear_multi"):
        self.root = root
        runs_dir = root / "runs"
        if not runs_dir.is_dir():
            raise SystemExit(f"{root} has no runs/ folder: is it the output root (or an unzipped export)?")
        self.fns = metric_fns(probe)
        self.arms = defaultdict(list)
        self.train_h = 0.0
        self.n_trained = 0
        for cfg_path in sorted(runs_dir.glob("*/*/config.json")):
            d = cfg_path.parent
            res, ev, sev = read_json(d / "results.json"), read_json(d / "eval_final.json"), read_json(d / "seg_eval.json")
            if not (res or ev or sev):
                continue
            cfg = read_json(cfg_path)
            if res.get("train_time_s"):
                self.train_h += float(res["train_time_s"]) / 3600.0
                self.n_trained += 1
            hit = arm_of(cfg)
            if hit is None:
                continue
            self.arms[hit].append({"name": d.name, "dir": d, "folder": d.parent.name, "cfg": cfg, "res": res,
                                   "ev": ev, "sev": sev, "ckpt": "final"})
        for v in self.arms.values():
            v.sort(key=lambda r: (run_priority(r["name"]), r["name"]))
        self.missing = set()

    def runs(self, ds: str, arm: str) -> list:
        return self.arms.get((ds, arm), [])

    def fn(self, ds: str, metric: str):
        return (SEG_FNS if ds.startswith("msb_") else self.fns)[metric]

    def seeds(self, ds: str, arm: str, metric: str) -> dict:
        """{seed: value}: per seed, the first run in priority order that has the metric."""
        fn, out = self.fn(ds, metric), {}
        for r in self.runs(ds, arm):
            s = r["cfg"].get("seed")
            if s in out:
                continue
            try:
                v = fn(r)
            except (KeyError, TypeError, ValueError):
                v = None
            if v is not None and not math.isnan(v):
                out[s] = v
        if not out:
            self.missing.add((ds, arm, metric))
        return out

    def stat(self, ds, arm, metric):
        return mean_ci(list(self.seeds(ds, arm, metric).values()))

    def delta(self, ds, arm, base, metric):
        a, b = self.seeds(ds, arm, metric), self.seeds(ds, base, metric)
        return paired(a, b) if a and b else (NAN, NAN, 0)

    def has(self, ds) -> bool:
        return any(k[0] == ds for k in self.arms)


# ====================================================================== output helpers
class Numbers:
    """Every number the text quotes: key -> (LaTeX string, description).
    Each mean ± interval key also gets two variants for running text: key-m (the mean alone, signed as the
    key is) and key-a (the absolute mean, for 'cost 26.3 points'). numbers.txt lists only the base keys."""

    def __init__(self):
        self.items = {}
        self.variants = set()

    def put(self, key: str, tex: str, desc: str = "", variant: bool = False) -> None:
        if not re.fullmatch(r"[A-Za-z0-9.+\-]+", key):
            raise ValueError(f"bad key {key!r}")
        if key in self.items:
            raise KeyError(f"duplicate key {key}")
        self.items[key] = (tex, desc)
        if variant:
            self.variants.add(key)

    def num(self, key, x, d=1, sign=False, desc=""):
        self.put(key, fnum(x, d, sign), desc)

    def pm(self, key, m, h, d=1, sign=False, desc=""):
        self.put(key, fpm(m, h, d, sign), desc)
        self.put(f"{key}-m", fnum(m, d, sign), variant=True)
        self.put(f"{key}-a", fnum(abs(m), d), variant=True)

    def write(self, gen: Path, root: Path) -> None:
        stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        lines = [f"% Generated by make_paper_assets.py on {stamp} from {root}. Do not edit: rerun the script.",
                 "\\makeatletter",
                 "\\DeclareRobustCommand{\\res}[1]{\\ifcsname res@#1\\endcsname\\csname res@#1\\endcsname"
                 "\\else\\textbf{??#1??}\\fi}"]
        lines += [f"\\@namedef{{res@{k}}}{{{self.items[k][0]}}}" for k in sorted(self.items)]
        lines.append("\\makeatother")
        (gen / "numbers.tex").write_text("\n".join(lines) + "\n")
        base = sorted(k for k in self.items if k not in self.variants)
        plain = [f"# {len(base)} numbers from {root} ({stamp})",
                 "# every 'mean ± interval' key also exists as key-m (the mean alone) and key-a (its absolute value)"]
        for k in base:
            tex, desc = self.items[k]
            txt = (tex.replace("\\ensuremath{-}", "-").replace("\\,\\ensuremath{\\pm}\\,", " ± ")
                   .replace("\\ensuremath{\\pm}", "±").replace("\\,", " ").replace("\\%", "%"))
            plain.append(f"{k:<34} {txt:<18} {desc}")
        (gen / "numbers.txt").write_text("\n".join(plain) + "\n")


def write_tab(path: Path, colspec: str, header: list, body: list, note: str = "") -> None:
    """header and body: rows (lists of cells) or raw LaTeX lines (str)."""
    def line(r):
        return r if isinstance(r, str) else " & ".join(str(c) for c in r) + " \\\\"
    out = [f"% Generated by make_paper_assets.py. Do not edit: rerun the script.{(' ' + note) if note else ''}",
           f"\\begin{{tabular}}{{{colspec}}}", "\\toprule"]
    out += [line(r) for r in header] + ["\\midrule"] + [line(r) for r in body] + ["\\bottomrule", "\\end{tabular}"]
    path.write_text("\n".join(out) + "\n")


def md_cell(m, h, n, d=1, sign=False) -> str:
    if isnan(m):
        return "–"
    s = f"{m:+.{d}f}" if sign else f"{m:.{d}f}"
    return (s if isnan(h) else f"{s} ± {h:.{d}f}") + f" ({n})"


def md_table(header: list, rows: list) -> list:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows] + [""]


def arrow(m, h) -> str:
    """A superscript arrow when a paired change excludes zero."""
    if isnan(m) or isnan(h) or abs(m) <= h:
        return ""
    return "\\textsuperscript{$\\downarrow$}" if m < 0 else "\\textsuperscript{$\\uparrow$}"


# ====================================================================== tables and numbers
MAIN_ARMS = ("random", "erase", "noise", "rotate", "erase+noise_mix", "erase+rotate_mix", "erase+copy0.3_mix",
             "erase+copy0_mix")
MAIN_COLS = (("organamnist64", "knn", "$k$-NN"), ("organamnist64", "ft10", "FT 10\\%"),
             ("msb_promise12", "lin", "Linear"), ("msb_promise12", "ft10", "FT 10\\%"),
             ("msb_mosmedplus", "lin", "Linear"), ("msb_mosmedplus", "ft10", "FT 10\\%"))
MAIN_GROUPS = (("organamnist64", "OrganAMNIST (CT, accuracy)", 2), ("msb_promise12", "Promise12 (MRI, Dice)", 2),
               ("msb_mosmedplus", "MosMedPlus (CT, Dice)", 2))
# Appendix D: the same layout for the replication sets
APPX_COLS = (("octmnist64", "knn", "$k$-NN"), ("octmnist64", "ft10", "FT 10\\%"),
             ("msb_fhpsaop", "lin", "Linear"), ("msb_fhpsaop", "ft10", "FT 10\\%"))
APPX_GROUPS = (("octmnist64", "OCTMNIST (retinal OCT, accuracy)", 2),
               ("msb_fhpsaop", "FHPsAOP (fetal ultrasound, Dice)", 2))


def results_table(D: Data, gen: Path, rows_csv: list, cols, groups, fname: str, tag: str) -> list:
    """One frozen and one fine-tuned readout per dataset (accuracy for classification, test Dice for
    segmentation) for the single corruptions, the three Mixes and the dilution control. Arrows: a Mix
    differs significantly from erase alone (paired). Bold: the best pretraining per column."""
    cmid, start = "", 2
    for _, _, k in groups:
        cmid += f"\\cmidrule(lr){{{start}-{start + k - 1}}}"
        start += k
    header = ["& " + " & ".join(f"\\multicolumn{{{k}}}{{c}}{{{t}}}" for _, t, k in groups) + " \\\\", cmid,
              ["Pretraining"] + [lab for _, _, lab in cols]]
    best = {}
    for ds, m, _ in cols:
        vals = [v for v in (D.stat(ds, a, m)[0] for a in MAIN_ARMS if a != "random") if not isnan(v)]
        best[(ds, m)] = max(vals) if vals else NAN
    body, md = [], []
    for arm in MAIN_ARMS:
        cells, mdc = [ARM_TEX[arm]], [ARM_MD[arm]]
        for ds, m, _ in cols:
            mean, h, n = D.stat(ds, arm, m)
            mark = arrow(*D.delta(ds, arm, "erase", m)[:2]) if arm.startswith("erase+") else ""
            bold = arm != "random" and not isnan(mean) and mean == best[(ds, m)]
            cells.append(tpm(mean, h, 1, bold=bold) + mark)
            mdc.append(md_cell(mean, h, n))
            rows_csv.append({"table": tag, "dataset": ds, "arm": arm, "metric": m, "mean": mean, "ci": h, "seeds": n})
        body.append(cells)
        md.append(mdc)
        if arm == "rotate":
            body.append("\\midrule")
    write_tab(gen / fname, "l" + "c" * len(cols), header, body)
    return md_table(["arm"] + [f"{NAME[ds]} {m}" for ds, m, _ in cols], md)


def main_table(D: Data, N: Numbers, gen: Path, rows_csv: list) -> list:
    """Table 1 (CT and MRI: OrganAMNIST k-NN and 10% fine-tuning; Promise12 and MosMedPlus frozen linear head
    and 10% fine-tuning) and its Appendix D counterpart for the replication sets (OCTMNIST, FHPsAOP)."""
    out = ["## Table 1 · CT and MRI (mean ± 95% CI (seeds); segmentation: test Dice %)", ""]
    out += results_table(D, gen, rows_csv, MAIN_COLS, MAIN_GROUPS, "tab_main.tex", "main")
    out += ["## Appendix D · OCT and fetal ultrasound (mean ± 95% CI (seeds); segmentation: test Dice %)", ""]
    return out + results_table(D, gen, rows_csv, APPX_COLS, APPX_GROUPS, "tab_other.tex", "other")


def decomposition(D: Data, ds: str, metric: str) -> dict:
    """Dilution (copy-0 Mix minus erase) and each partner's interference (Mix minus copy-0 Mix)."""
    out = {"dil": D.delta(ds, "erase+copy0_mix", "erase", metric)}
    for p in PARTNERS:
        out[p] = D.delta(ds, MIX[p], "erase+copy0_mix", metric)
        out["tot" + p] = D.delta(ds, MIX[p], "erase", metric)
    return out


def frozen_metric(ds: str) -> str:
    return "lin" if ds.startswith("msb_") else "knn"


def ft_metric(ds: str) -> str:
    return "ft10"


DECOMP_MAIN = ("organamnist64", "msb_promise12", "msb_mosmedplus")
DECOMP_OTHER = ("octmnist64", "msb_fhpsaop", "cifar10")


def decomp_tables(D: Data, N: Numbers, gen: Path, rows_csv: list) -> tuple:
    """Dilution and interference per dataset: frozen readouts for the main text's sets (tab_decomp.tex) and
    for the others (tab_decomp_other.tex), and 10% fine-tuning for all of them (tab_decomp_ft.tex)."""
    every = [d for d in (*DECOMP_MAIN, *DECOMP_OTHER) if D.has(d)]
    md_all, res = [], {}
    for kind, mfn in (("frozen", frozen_metric), ("finetuned", ft_metric)):
        md = []
        for ds in every:
            m = mfn(ds)
            dec = decomposition(D, ds, m)
            res[(kind, ds)] = dec
            md.append([NAME[ds], m] + [md_cell(*dec[k], sign=True) for k in ("dil", *PARTNERS)])
            for k in ("dil", *PARTNERS):
                rows_csv.append({"table": f"decomp_{kind}", "dataset": ds, "arm": k, "metric": m, "delta": dec[k][0],
                                 "ci": dec[k][1], "seeds": dec[k][2]})
                key = f"{TAG[ds]}-{'dil' if k == 'dil' else 'int' + k}-{kind[:2]}"
                N.pm(key, dec[k][0], dec[k][1], sign=True,
                     desc=f"{NAME[ds]} {m}: " + ("dilution (copy-0 Mix minus erase)" if k == "dil" else
                                                 f"interference of {PNAME[k]} (its Mix minus the copy-0 Mix)"))
        md_all += [f"## Dilution and interference ({kind}; "
                   "dilution = copy-0 Mix − erase; interference = Mix − copy-0 Mix)", ""]
        md_all += md_table(["dataset", "metric", "dilution", "noise", "rotate", "copy"], md)
    header = ["& & & \\multicolumn{3}{c}{Interference, by partner} \\\\", "\\cmidrule(lr){4-6}",
              ["Dataset", "Readout", "Dilution", "Noise", "Rotate", "Copy"]]
    for kind, sets, fname in (("frozen", DECOMP_MAIN, "tab_decomp.tex"), ("frozen", DECOMP_OTHER, "tab_decomp_other.tex"),
                              ("finetuned", (*DECOMP_MAIN, *DECOMP_OTHER), "tab_decomp_ft.tex")):
        body = []
        for ds in [d for d in sets if (kind, d) in res]:
            dec = res[(kind, ds)]
            m = (frozen_metric if kind == "frozen" else ft_metric)(ds)
            readout = (SEG_TEX if ds.startswith("msb_") else METRIC_TEX)[m] + (" Dice" if ds.startswith("msb_") else "")
            body.append([NAME[ds], readout] + [tpm(dec[k][0], dec[k][1], 1, sign=True) for k in ("dil", *PARTNERS)])
        if not body:
            body = [["\\multicolumn{6}{c}{no results yet}"]]
        write_tab(gen / fname, "llcccc", header, body)
    return md_all, res


def masking_losses(D: Data, ds: str, arm: str) -> dict:
    """{seed: masking loss}: the erase term's training loss over a run's last epoch (results.json,
    final_pretext): its per-fold loss in a Mix or the dilution control, the loss itself for erase alone."""
    out = {}
    for r in D.runs(ds, arm):
        s = r["cfg"].get("seed")
        if s in out:
            continue
        fp = (r.get("res") or {}).get("final_pretext") or {}
        v = fp.get("loss_fold_M", fp.get("loss") if arm == "erase" else None)
        if v is not None and not isnan(float(v)):
            out[s] = float(v)
    return out


def relative_change(a: dict, b: dict) -> tuple:
    """Mean and 95% interval over seeds of 100 * (a / b - 1), paired by seed."""
    return mean_ci([100.0 * (a[s] / b[s] - 1.0) for s in a if s in b and b[s] > 0])


def mloss_table(D: Data, N: Numbers, gen: Path, dec: dict, rows_csv: list) -> list:
    """The numbers behind Figure 2 and the main evidence for the formal account (tab_decomp_all.tex): per
    dataset, the change in the masking loss (%), in the frozen readout and after fine-tuning on 10% of the
    labels or images, for the dilution control against erase alone and for each Mix against the dilution
    control, as in Eq. 2. The paper's sets only (CT and MRI, then OCT and fetal ultrasound)."""
    sets = [d for d in (*DECOMP_MAIN, *APPX_CLS, *APPX_SEG) if ("frozen", d) in dec]
    md = ["## Masking loss vs frozen readout (dilution: copy-0 Mix vs erase; partners: Mix vs copy-0 Mix)", ""]
    body, mdr = [], []
    for i, ds in enumerate(sets):
        base, dil = masking_losses(D, ds, "erase"), masking_losses(D, ds, "erase+copy0_mix")
        rel = {"dil": relative_change(dil, base) if dil and base else (NAN, NAN, 0)}
        for p in PARTNERS:
            mix = masking_losses(D, ds, MIX[p])
            rel[p] = relative_change(mix, dil) if mix and dil else (NAN, NAN, 0)
        for k in ("dil", *PARTNERS):
            N.pm(f"{TAG[ds]}-mloss-{k}", rel[k][0], rel[k][1], sign=True,
                 desc=f"{NAME[ds]}: change of the masking loss (%), " + ("dilution control vs erase alone" if k == "dil"
                                                                          else f"{PNAME[k]} Mix vs the dilution control"))
            rows_csv.append({"table": "mloss", "dataset": ds, "arm": k, "metric": "masking loss %", "delta": rel[k][0],
                             "ci": rel[k][1], "seeds": rel[k][2]})
        seg = ds.startswith("msb_")
        if i:
            body.append("\\addlinespace")
        body.append([NAME[ds], "Masking loss (\\%)"] + [tpm(rel[k][0], rel[k][1], 1, sign=True) for k in ("dil", *PARTNERS)])
        for kind, label in (("frozen", "Linear (Dice)" if seg else "$k$-NN"),
                            ("finetuned", "FT 10\\% (Dice)" if seg else "FT 10\\%")):
            dd = dec.get((kind, ds), {})
            body.append(["", label] + [tpm(*dd.get(k, (NAN, NAN, 0))[:2], 1, sign=True) for k in ("dil", *PARTNERS)])
        mdr.append([NAME[ds]] + [md_cell(*rel[k], sign=True) for k in ("dil", *PARTNERS)])
    header = ["& & & \\multicolumn{3}{c}{Partner, against the dilution control} \\\\", "\\cmidrule(lr){4-6}",
              ["Dataset", "Change in", "Dilution", "Noise", "Rotate", "Copy"]]
    write_tab(gen / "tab_decomp_all.tex", "llcccc", header, body or [["\\multicolumn{6}{c}{no results yet}"]])
    return md + md_table(["dataset", "dilution", "noise", "rotate", "copy"], mdr)


def seg_tables(D: Data, N: Numbers, gen: Path, rows_csv: list) -> list:
    sets = [d for d in SEG if D.has(d)]
    arms = ("random", "erase", "mim", "noise", "rotate", "erase+noise_mix", "erase+rotate_mix", "erase+copy0.3_mix",
            "erase+copy0_mix")
    md = ["## Segmentation, test Dice % (mean ± 95% CI (seeds))", ""]
    if not sets:
        return md + ["No segmentation runs found.", ""]
    for tasks, fname in ((("lin",), "tab_seg.tex"), (("ft10", "ft100"), "tab_seg_ft.tex")):
        if len(tasks) == 1:
            header = [["Pretraining"] + [NAME[d] for d in sets]]
        else:
            header = ["& " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{NAME[d]}}}" for d in sets) + " \\\\",
                      "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(sets))),
                      ["Pretraining"] + [SEG_TEX[t] for _ in sets for t in tasks]]
        best = {(d, t): max([v for v in (D.stat(d, a, t)[0] for a in arms if a != "random") if not isnan(v)] or [NAN])
                for d in sets for t in tasks}
        body, mdr = [], []
        for arm in arms:
            if not any(D.runs(d, arm) for d in sets):
                continue
            cells, mdc = [ARM_TEX[arm]], [ARM_MD[arm]]
            for d in sets:
                for t in tasks:
                    mean, h, n = D.stat(d, arm, t)
                    mark = arrow(*D.delta(d, arm, "erase", t)[:2]) if arm not in ("erase", "random") else ""
                    bold = arm != "random" and not isnan(mean) and mean == best[(d, t)]
                    cells.append(tpm(mean, h, 1, bold=bold) + mark)
                    mdc.append(md_cell(mean, h, n))
                    rows_csv.append({"table": "seg", "dataset": d, "arm": arm, "metric": t, "mean": mean, "ci": h, "seeds": n})
            body.append(cells)
            mdr.append(mdc)
            if arm == "rotate":
                body.append("\\midrule")
        write_tab(gen / fname, "l" + "c" * (len(sets) * len(tasks)), header, body)
        md += [f"### {', '.join(tasks)}", ""] + md_table(["arm"] + [f"{NAME[d]} {t}" for d in sets for t in tasks], mdr)
    for d in sets:
        for t in ("lin", "ft10", "ft100"):
            N.pm(f"{TAG[d]}-{t}-erase", *D.stat(d, "erase", t)[:2], desc=f"{NAME[d]}: Dice ({t}) of erase alone")
            N.pm(f"{TAG[d]}-{t}-rand", *D.stat(d, "random", t)[:2], desc=f"{NAME[d]}: Dice ({t}) of random init")
            for a in ("noise", "rotate", "mim", "erase+noise_mix", "erase+rotate_mix", "erase+copy0.3_mix", "erase+copy0_mix"):
                N.pm(f"{TAG[d]}-d-{t}-{ARM_TAG[a]}", *D.delta(d, a, "erase", t)[:2], sign=True,
                     desc=f"{NAME[d]}: Dice ({t}) of {a} minus erase alone (paired)")
    return md


def history(r: dict) -> list:
    if "_hist" not in r:
        out, p = [], Path(r["dir"]) / "history.jsonl"
        if p.exists():
            for line in p.read_text().splitlines():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        r["_hist"] = out
    return r["_hist"]


BLOCKS = ["embed"] + [f"block{i}" for i in range(1, 13)]


def grad_profiles(D: Data, skip_frac: float = 0.1) -> dict:
    """{(dataset, partner): {'profile': [mean cos per block], 'enc': (m, h, n), 'neg': share of logged
    epochs with a negative encoder cosine, 'pull': partner's gradient norm / erase's (weighted), 'early',
    'late': encoder cosine in the first and last tenth of training}} from every run with gradient logs."""
    out = {}
    for ds in ("cifar10", "organamnist64", "octmnist64", *SEG):
        for p in PARTNERS:
            runs = [r for r in D.runs(ds, MIX[p]) if any("foldgrad" in h for h in history(r))]
            if not runs:
                continue
            per_run, negs, pulls, early, late = [], [], [], [], []
            seen = set()
            for r in runs:
                s = r["cfg"].get("seed")
                if s in seen:
                    continue
                seen.add(s)
                hs = [h["foldgrad"] for h in history(r) if "foldgrad" in h]
                tenth = max(1, len(hs) // 10)
                early.append(float(np.mean([h["cos:encoder"] for h in hs[:tenth]])))
                late.append(float(np.mean([h["cos:encoder"] for h in hs[-tenth:]])))
                hs = hs[int(len(hs) * skip_frac):] or hs
                per_run.append({k: float(np.mean([h[k] for h in hs if k in h])) for k in hs[0]})
                negs.append(float(np.mean([h["cos:encoder"] < 0 for h in hs])))
                pulls.append(10 ** (-per_run[-1].get("lognorm:encoder", NAN)))
            out[(ds, p)] = {
                "profile": [float(np.mean([g.get(f"cos:{b}", NAN) for g in per_run])) for b in BLOCKS],
                "enc": mean_ci([g["cos:encoder"] for g in per_run]),
                "neg": float(np.mean(negs)), "pull": mean_ci(pulls), "early": mean_ci(early), "late": mean_ci(late),
                "n": len(per_run)}
    return out


def grad_numbers(G: dict, N: Numbers, gen: Path) -> list:
    """Cosine between the encoder gradients of erase's term and the partner's term of a Mix's loss: numbers
    for every dataset with gradient logs; ranges for the text and the compact table (tab_grad.tex: mean
    over training after the first 10%, one row per dataset of the paper) over the paper's sets only."""
    md = ["## Gradients between erasure and its partner (mean over training after the first 10%)", ""]
    rows = []
    blocks_all, enc_all, late_all = [], [], []
    for (ds, p), g in sorted(G.items(), key=lambda kv: (list(TAG).index(kv[0][0]), kv[0][1])):
        prof = [v for v in g["profile"][1:] if not isnan(v)]
        if ds in PAPER_SETS:
            blocks_all += prof
            if not isnan(g["enc"][0]):
                enc_all.append(g["enc"][0])
            if not isnan(g["late"][0]):
                late_all.append(g["late"][0])
        N.pm(f"{TAG[ds]}-gcos-{p}", *g["enc"][:2], d=2, desc=f"{NAME[ds]}: encoder gradient cosine, erase vs {PNAME[p]}")
        N.pm(f"{TAG[ds]}-gcoslate-{p}", *g["late"][:2], d=2,
             desc=f"{NAME[ds]}: encoder gradient cosine in the last 10% of training, erase vs {PNAME[p]}")
        N.pm(f"{TAG[ds]}-pull-{p}", *g["pull"][:2], d=1,
             desc=f"{NAME[ds]}: {PNAME[p]}'s gradient norm over erase's (share-weighted)")
        rows.append([NAME[ds], PNAME[p], md_cell(*g["enc"], d=2), f"{min(prof):.2f} – {max(prof):.2f}" if prof else "–",
                     f"{100 * g['neg']:.0f}%", md_cell(*g["early"], d=2), md_cell(*g["late"], d=2), md_cell(*g["pull"], d=1)])
    if blocks_all:
        N.num("grad-block-min", min(blocks_all), 2, desc="paper's sets: lowest mean per-block cosine")
        N.num("grad-block-max", max(blocks_all), 2, desc="paper's sets: highest mean per-block cosine")
    if enc_all:
        N.num("grad-enc-min", min(enc_all), 2, desc="paper's sets: lowest mean encoder cosine over datasets and partners")
        N.num("grad-enc-max", max(enc_all), 2, desc="paper's sets: highest mean encoder cosine over datasets and partners")
    if late_all:
        N.num("grad-late-min", min(late_all), 2, desc="paper's sets: lowest encoder cosine in the last 10% of training")
        N.num("grad-late-max", max(late_all), 2, desc="paper's sets: highest encoder cosine in the last 10% of training")
    body = []
    for ds in PAPER_SETS:
        if not any((ds, p) in G for p in PARTNERS):
            continue
        body.append([NAME[ds]] + [tpm(*G[(ds, p)]["enc"][:2], d=2) if (ds, p) in G else "--" for p in PARTNERS])
    write_tab(gen / "tab_grad.tex", "lccc", [["Dataset", "Noise", "Rotate", "Copy"]],
              body or [["\\multicolumn{4}{c}{no gradient logs}"]])
    return md + md_table(["dataset", "partner", "encoder cos", "block range", "negative epochs", "first 10%",
                          "last 10%", "pull (partner/erase)"], rows)


def label_tables(D: Data, N: Numbers, gen: Path, rows_csv: list) -> list:
    arms = ("random", "erase", "erase+noise_mix", "erase+rotate_mix", "erase+copy0.3_mix")
    cols = ("lin1", "lin10", "lin100", "ft1", "ft10", "ft100")
    header = ["& & \\multicolumn{3}{c}{Linear probe} & \\multicolumn{3}{c}{Fine-tuning} \\\\",
              "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}", ["Dataset", "Pretraining", "1\\%", "10\\%", "100\\%", "1\\%", "10\\%", "100\\%"]]
    body, md = [], []
    for ds in [d for d in MED if D.has(d)]:
        for i, arm in enumerate(arms):
            cells, mdc = [NAME[ds] if i == 0 else "", ARM_TEX[arm]], [NAME[ds], ARM_MD[arm]]
            for c in cols:
                if arm in ("random", "erase"):
                    m, h, n = D.stat(ds, arm, c)
                    cells.append(tpm(m, h, 1))
                    mdc.append(md_cell(m, h, n))
                else:
                    m, h, n = D.delta(ds, arm, "erase", c)
                    cells.append(tpm(m, h, 1, sign=True))
                    mdc.append(md_cell(m, h, n, sign=True))
                    if c != "ft10":  # the paired 10% fine-tuning change has its own keys (decomposition)
                        N.pm(f"{TAG[ds]}-d-{c}-{ARM_TAG[arm]}", m, h, sign=True,
                             desc=f"{NAME[ds]}: {c} of {arm} minus erase alone (paired)")
                rows_csv.append({"table": "labels", "dataset": ds, "arm": arm, "metric": c, "mean": m, "ci": h, "seeds": n})
            body.append(cells)
            md.append(mdc)
        body.append("\\midrule")
    if body and body[-1] == "\\midrule":
        body.pop()
    write_tab(gen / "tab_labels.tex", "ll" + "c" * len(cols), header, body,
              note="Rows for random init and erase: accuracy; Mix rows: change vs erase alone (paired).")
    return ["## Label sweep (random init and erase: accuracy; Mixes: change vs erase, paired)", ""] + \
        md_table(["dataset", "arm"] + list(cols), md)


def rank_table(D: Data, N: Numbers, gen: Path, rows_csv: list) -> list:
    """Effective rank of the final features (exp of the entropy of the normalised covariance spectrum,
    evaluate.whitened_knn) for the random encoder, erase, the dilution control and each Mix, and the share
    of the feature variance on the first principal direction."""
    arms = ("random", "erase", "erase+copy0_mix", "erase+noise_mix", "erase+rotate_mix", "erase+copy0.3_mix")
    header = ["& & & \\multicolumn{4}{c}{Erase in a 50\\% Mix with} \\\\", "\\cmidrule(lr){4-7}",
              ["Dataset", "Random init", "Erase alone", "nothing", "noise", "rotation", "copy"]]
    body, md = [], []
    for ds in [d for d in ("organamnist64", "octmnist64", "cifar10") if D.has(d)]:
        t = TAG[ds]
        cells, mdc = [NAME[ds]], [NAME[ds]]
        for arm in arms:
            m, h, n = D.stat(ds, arm, "erank")
            cells.append(tpm(m, h, 1))
            mdc.append(md_cell(m, h, n))
            rows_csv.append({"table": "rank", "dataset": ds, "arm": arm, "metric": "erank", "mean": m, "ci": h, "seeds": n})
        for arm in (*arms, "noise", "rotate"):
            N.pm(f"{t}-erank-{ARM_TAG[arm]}", *D.stat(ds, arm, "erank")[:2],
                 desc=f"{NAME[ds]}: effective rank of the final features, {arm}")
        for arm in arms:
            N.pm(f"{t}-top1-{ARM_TAG[arm]}", *D.stat(ds, arm, "top1")[:2], d=0,
                 desc=f"{NAME[ds]}: % of the feature variance on the first principal direction, {arm}")
        body.append(cells)
        md.append(mdc)
    write_tab(gen / "tab_rank_other.tex", "lcccccc", header,
              [r for r, ds in zip(body, [d for d in ("organamnist64", "octmnist64", "cifar10") if D.has(d)])
               if ds != "organamnist64"] or [["\\multicolumn{7}{c}{no results}"]])
    # the paper's version (Appendix C): the classification sets it reports, effective rank only
    paper_body = [[NAME[ds]] + [tpm(*D.stat(ds, a, "erank")[:2], 1) for a in arms]
                  for ds in (*MAIN_CLS, *APPX_CLS) if D.has(ds)]
    write_tab(gen / "tab_rank.tex", "lcccccc",
              ["& & & \\multicolumn{4}{c}{Erase in a 50\\% Mix with} \\\\", "\\cmidrule(lr){4-7}",
               ["Dataset", "Random init", "Erase alone", "nothing", "noise", "rotation", "copy"]],
              paper_body or [["\\multicolumn{7}{c}{no results}"]])
    return ["## Effective rank of the final features (mean ± 95% CI (seeds))", ""] + \
        md_table(["dataset", "random init", "erase", "+ nothing", "+ noise", "+ rotate", "+ copy"], md)


def gain_numbers(D: Data, N: Numbers) -> list:
    """What pretraining itself buys: erase alone minus the random encoder (paired by seed), per readout; and
    the largest gap between any segmentation Mix and erase alone after fine-tuning on 10% of the images."""
    lines = ["## Erase alone minus a random encoder (paired)", "", "| dataset | readout | gain |", "|---|---|---|"]
    for ds in [d for d in (*MED, "cifar10") if D.has(d)]:
        for m in ("knn", "lin", "ft1", "ft10", "ft100"):
            dm, dh, n = D.delta(ds, "erase", "random", m)
            N.pm(f"{TAG[ds]}-gain-{m}", dm, dh, sign=True, desc=f"{NAME[ds]}: {m} of erase minus random init")
            lines.append(f"| {NAME[ds]} | {m} | {md_cell(dm, dh, n, sign=True)} |")
    worst = NAN
    for ds in [d for d in SEG if D.has(d)]:
        for m in ("lin", "ft10", "ft100"):
            dm, dh, n = D.delta(ds, "erase", "random", m)
            N.pm(f"{TAG[ds]}-gain-{m}", dm, dh, sign=True, desc=f"{NAME[ds]}: Dice ({m}) of erase minus random init")
            lines.append(f"| {NAME[ds]} | {m} | {md_cell(dm, dh, n, sign=True)} |")
        ds_gaps = []
        for a in (*MIX.values(), "erase+copy0_mix"):
            dm, _, n = D.delta(ds, a, "erase", "ft10")
            if n and not isnan(dm):
                worst = abs(dm) if isnan(worst) else max(worst, abs(dm))
                ds_gaps.append(abs(dm))
        N.num(f"{TAG[ds]}-ft10-maxgap", max(ds_gaps) if ds_gaps else NAN, 1,
              desc=f"{NAME[ds]}: largest |Dice change| of a Mix (or the dilution control) vs erase after 10% fine-tuning")
    N.num("seg-ft10-maxgap", worst, 1, desc="largest |Dice change| of a segmentation Mix vs erase after 10% fine-tuning")
    gaps = [abs(D.delta(ds, a, "erase", "ft10")[0]) for ds in MAIN_SEG if D.has(ds)
            for a in (*MIX.values(), "erase+copy0_mix") if not isnan(D.delta(ds, a, "erase", "ft10")[0])]
    N.num("mainseg-ft10-maxgap", max(gaps) if gaps else NAN, 1,
          desc="MRI and CT segmentation (main text): largest |Dice change| of a Mix vs erase after 10% fine-tuning")
    return lines + ["", f"Largest segmentation Mix-vs-erase gap after 10% fine-tuning: {worst:.1f} Dice", ""]


FAMILIES = {  # readout family: (classification readouts, segmentation readouts)
    "frozen": (("knn",), ("lin",)),
    "sweep": (("lin1", "lin10", "lin100"), ()),
    "ft": (("ft1", "ft10", "ft100"), ("ft10", "ft100")),
}


def count_numbers(D: Data, N: Numbers) -> list:
    """How many medical comparisons put a Mix (noise, rotation, copy) significantly below or above erase
    alone, per readout family: frozen (k-NN, segmentation's linear head), the linear probe's
    label sweep, and fine-tuning. Significant: the paired 95% interval excludes zero."""
    lines = ["## Medical comparisons of each Mix with erase alone (paired; significant: the 95% interval excludes 0)", "",
             "| readouts | comparisons | below | above | which |", "|---|---|---|---|---|"]
    scopes = (("med", "all medical sets", MED, SEG), ("main", "CT and MRI (main text)", MAIN_CLS, MAIN_SEG),
              ("oth", "OCT and fetal ultrasound (appendix)", APPX_CLS, APPX_SEG))
    for scope, what, cls_sets, seg_sets in scopes:
        for fam, (cls_m, seg_m) in FAMILIES.items():
            pairs = [(ds, m) for ds in cls_sets for m in cls_m] + [(ds, m) for ds in seg_sets for m in seg_m]
            total = below = above = 0
            which = []
            for ds, m in pairs:
                if not D.has(ds):
                    continue
                for p in PARTNERS:
                    dm, dh, n = D.delta(ds, MIX[p], "erase", m)
                    if n >= 2 and not isnan(dh):
                        total += 1
                        if abs(dm) > dh:
                            below += dm < 0
                            above += dm > 0
                            which.append(f"{NAME[ds]} {m} {PNAME[p]} ({dm:+.1f} ± {dh:.1f})")
            N.num(f"{scope}-{fam}-total", total, 0, desc=f"{what}: Mix-vs-erase comparisons, {fam} readouts")
            N.num(f"{scope}-{fam}-below", below, 0, desc=f"{what}: ... significantly below erase ({fam})")
            N.num(f"{scope}-{fam}-above", above, 0, desc=f"{what}: ... significantly above erase ({fam})")
            lines.append(f"| {what} · {fam}: {', '.join(cls_m + tuple('seg ' + s for s in seg_m))} | {total} | {below} | "
                         f"{above} | {'; '.join(which) or '–'} |")
    return lines + [""]


def overview_numbers(D: Data, N: Numbers) -> None:
    N.num("n-trained", D.n_trained, 0, desc="pretraining runs found under the root (all phases)")
    N.num("train-gpuh", D.train_h, 0, desc="their summed training time, GPU-hours")
    for ds in (*CLS, *SEG):
        if D.has(ds):
            N.num(f"{TAG[ds]}-n-arms", sum(1 for (d, _) in D.arms if d == ds), 0, desc=f"{NAME[ds]}: arms with runs")


ROT_KEY = "rotate_n4_p0.3"  # the rotation setting of the paper's arms


def rotation_naming(root: Path, N: Numbers) -> list:
    """How often a local restorer (solvability_probe.py) names the applied symmetry of a rotated patch from
    the patch alone (margin 0) or with a 2-reference-pixel border of its neighbours (margin 2); chance 1/7."""
    md = ["## Local restorers: rotation named from the patch alone / with a 2-pixel border (chance 14%)", ""]
    rows = []
    for ds in MED:
        f = root / "reports" / "solvability" / f"solvability_{ds}.csv"
        if not f.exists():
            continue
        acc = {}
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                try:
                    if r.get("key") == ROT_KEY and r.get("param_acc") not in (None, ""):
                        acc[int(float(r["margin"]))] = float(r["param_acc"])
                except (KeyError, ValueError):
                    pass
        if 0 in acc:
            N.num(f"{TAG[ds]}-rotid", 100 * acc[0], 0,
                  desc=f"{NAME[ds]}: % of rotated patches whose rotation the patch alone identifies")
        if 2 in acc:
            N.num(f"{TAG[ds]}-rotid2", 100 * acc[2], 0, desc=f"{NAME[ds]}: the same with a 2-pixel border")
        if acc:
            rows.append([NAME[ds]] + [f"{100 * acc[m]:.0f}%" if m in acc else "–" for m in (0, 2)])
    return md + (md_table(["dataset", "patch alone", "with border"], rows) if rows else
                 ["No reports/solvability tables yet: run solvability_probe.py (README).", ""])


# ====================================================================== figures
def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    sans = next((f for f in ("Helvetica", "Arial", "Liberation Sans", "Nimbus Sans", "TeX Gyre Heros", "DejaVu Sans")
                 if f in have), "DejaVu Sans")
    plt.rcParams.update({
        "font.family": sans, "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6, "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "grid.color": GRID,
        "grid.linewidth": 0.5, "lines.linewidth": 1.4, "lines.markersize": 4.5, "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 150, "savefig.facecolor": "white",
        "mathtext.fontset": "dejavusans", "axes.titleweight": "normal", "axes.titlelocation": "left",
    })
    return plt


def save(fig, figs: Path, name: str) -> None:
    fig.savefig(figs / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(figs / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=220)
    import matplotlib.pyplot as plt
    plt.close(fig)


def _medmnist_example(data_root_hint, name: str, flag: str, index: int):
    """A 64 x 64 test image (2D array in [0, 1]) from <data root>/medmnist/<flag>_64.npz, or None."""
    try:
        f = Path(dataset_dir(name, data_root(data_root_hint))) / f"{flag}_64.npz"
        if not f.exists():
            return None
        with np.load(f) as z:
            x = np.asarray(z["test_images"][index], dtype=np.float64) / 255.0
        return x if x.ndim == 2 else x.mean(-1)
    except Exception as e:  # the figure is optional
        print(f"note: no {flag} example ({e})")
        return None


def _gray01(a) -> np.ndarray:
    """One image as a 2D float array in [0, 1]: channels (first or last axis) become Rec. 601 luma."""
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 3:
        if a.shape[0] in (1, 3, 4) and a.shape[-1] not in (1, 3, 4):
            a = np.moveaxis(a, 0, -1)
        a = a[..., :3]
        a = a[..., 0] if a.shape[-1] == 1 else a @ np.array([0.299, 0.587, 0.114])
    if a.ndim != 2:
        raise ValueError(f"unexpected image shape {a.shape}")
    return np.clip(a / (255.0 if a.max() > 1.0 else 1.0), 0.0, 1.0)


def _medseg_example(data_root_hint, name: str):
    """The test slice of a MedSegBench set (<data root>/medsegbench/<flag>_512.npz) with the largest labelled
    area, so the anatomy is in view, as a 2D array in [0, 1]; None without the file. NumPy only."""
    try:
        flag = name[4:]
        f = Path(dataset_dir(name, data_root(data_root_hint))) / f"{flag}_512.npz"
        if not f.exists():
            return None
        with np.load(f, allow_pickle=False) as z:
            keys = list(z.keys())

            def key(kinds):
                return next((k for k in keys if k.lower().startswith("test") and any(w in k.lower() for w in kinds)), None)

            ki, kl = key(("image", "img")), key(("label", "mask", "seg"))
            if ki is None or kl is None:
                return None
            lab = np.asarray(z[kl])
            i = int(np.argmax((lab.reshape(lab.shape[0], -1) > 0).sum(1)))
            return _gray01(np.asarray(z[ki])[i])
    except Exception as e:  # the figure is optional
        print(f"note: no {name} example ({e})")
        return None


def _corrupt(img: np.ndarray, fold: str, sel, rng, n: int = 4) -> np.ndarray:
    """NumPy mirror of the folds on a grey image, for illustration: erase (mean fill), noise (sigma 0.05
    or 0.1), rotate (one of the 7 non-identity symmetries of the square), copy (unchanged)."""
    s = img.shape[0] // n
    out = img.copy()
    for idx in sel:
        r, c = divmod(int(idx), n)
        p = img[r * s:(r + 1) * s, c * s:(c + 1) * s].copy()
        if fold == "M":
            p[:] = img.mean()
        elif fold == "N":
            p = np.clip(p + int(rng.integers(1, 3)) * 0.05 * rng.standard_normal(p.shape), 0, 1)
        elif fold == "R":
            k = int(rng.integers(1, 8))
            p = np.rot90(p, k) if k < 4 else np.rot90(p, k - 4)[:, ::-1]
        out[r * s:(r + 1) * s, c * s:(c + 1) * s] = p
    return out


def fig_corruptions(plt, figs: Path, data_root_hint) -> bool:
    """Figure 1: a CT image (OrganAMNIST) and a prostate MRI slice (Promise12, 512 px) under each corruption,
    on the 4 x 4 grid; an OCT image stands in for the MRI slice when promise12_512.npz is not found."""
    examples = []
    x = _medmnist_example(data_root_hint, "organamnist64", "organamnist", 7)
    if x is not None:
        examples.append((f"{NAME['organamnist64']} (CT)", x))
    x = _medseg_example(data_root_hint, "msb_promise12")
    if x is not None:
        examples.append((f"{NAME['msb_promise12']} (MRI)", x))
    else:
        print("note: Figure 1 shows OCT, not MRI: no medsegbench/promise12_512.npz under the data root")
        x = _medmnist_example(data_root_hint, "octmnist64", "octmnist", 3)
        if x is not None:
            examples.append((f"{NAME['octmnist64']} (OCT)", x))
    if not examples:
        print("note: Figure 1 skipped (no organamnist_64.npz, promise12_512.npz or octmnist_64.npz under the data root)")
        return False
    sel = [1, 6, 8, 11, 14]  # 5 of 16 patches, about erase's share of 0.3
    cols = [("Clean", None), ("Selected patches", "sel"), ("Erase", "M"), ("Noise (every patch)", "N"),
            ("Rotate", "R"), ("Copy (target = input)", "C")]
    fig, axes = plt.subplots(len(examples), len(cols), figsize=(FULL, 1.08 * len(examples) + 0.15), squeeze=False)
    for row, (dname, img) in enumerate(examples):
        rng = np.random.default_rng(5 + row)
        lo, hi = (0.0, 1.0) if img.shape[0] <= 128 else (float(np.percentile(img, 0.5)), float(np.percentile(img, 99.5)))
        hi = hi if hi > lo else lo + 1.0
        for col, (title, fold) in enumerate(cols):
            ax = axes[row, col]
            # noise damages every patch in training (share 1), the other folds about 30% of them
            im = img if fold in (None, "sel", "C") else _corrupt(img, fold, range(16) if fold == "N" else sel, rng)
            if fold == "sel":
                im = img * 0.35 + 0.65
                s = img.shape[0] // 4
                for idx in sel:
                    r, c = divmod(idx, 4)
                    im[r * s:(r + 1) * s, c * s:(c + 1) * s] = img[r * s:(r + 1) * s, c * s:(c + 1) * s]
            ax.imshow(im, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest" if img.shape[0] <= 128 else "none")
            if fold in ("sel", "C"):
                s = img.shape[0] // 4
                for idx in sel:
                    r, c = divmod(idx, 4)
                    ax.add_patch(plt.Rectangle((c * s - 0.5, r * s - 0.5), s, s, fill=False, edgecolor=PCOLOR["erase"],
                                               linewidth=0.8))
            if row == 0:
                ax.set_title(title, fontsize=7, loc="center", pad=3)
            if col == 0:
                ax.set_ylabel(dname, fontsize=7)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.subplots_adjust(wspace=0.05, hspace=0.08, left=0.03, right=0.995, top=0.9, bottom=0.01)
    save(fig, figs, "fig_corruptions")
    return True


def fig_decomp(plt, figs: Path, dec: dict) -> bool:
    """Bars per dataset (columns, each on its own scale: k-NN points for CT, Dice points for segmentation):
    the change of each Mix against erase alone, frozen features, split into dilution and each partner's
    interference. The main text's sets only; the fine-tuned numbers are in tab_decomp_all.tex."""
    keys = ("dil", *PARTNERS)
    sets = [d for d in DECOMP_MAIN if ("frozen", d) in dec
            and not all(isnan(dec[("frozen", d)][k][0]) for k in keys)]  # the main text's sets with data
    if not sets:
        return False
    fig, axes = plt.subplots(1, len(sets), figsize=(FULL, 1.95), squeeze=False)
    for c, d in enumerate(sets):
        seg = d.startswith("msb_")
        ax = axes[0, c]
        for x, k in enumerate(keys):
            m, h, _ = dec[("frozen", d)].get(k, (NAN, NAN, 0))
            if isnan(m):
                continue
            ax.bar([x], [m], 0.72, color=PCOLOR[k], edgecolor="white", linewidth=0.4,
                   hatch="////" if k == "dil" else None,
                   label=("dilution" if k == "dil" else f"interference: {PNAME[k]}") if c == 0 else None)
            ax.errorbar([x], [m], yerr=[0 if isnan(h) else h], fmt="none", ecolor=INK2, elinewidth=0.6, capsize=1.5)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_xticks([])
        ax.set_xlim(-0.6, len(keys) - 0.4)
        ax.tick_params(labelsize=6.5)
        ax.set_title(f"{NAME[d]} ({MODALITY[d]})", fontsize=7.5)
        ax.set_ylabel("linear-head Dice (points)" if seg else "$k$-NN accuracy (points)", fontsize=6.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=6.5, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(w_pad=0.8, rect=(0, 0, 1, 0.86))
    save(fig, figs, "fig_decomp")
    return True


def fig_labels(plt, figs: Path, D: Data) -> bool:
    sets = [d for d in MAIN_CLS if D.has(d)]  # CT in the main text; OCT's sweep is in tab_labels
    fracs = (1, 10, 100)
    series = {}
    for d in sets:
        for p in PARTNERS:
            for kind, cols in (("ft", ("ft1", "ft10", "ft100")), ("lin", ("lin1", "lin10", "lin100"))):
                pts = [D.delta(d, MIX[p], "erase", c) for c in cols]
                if any(not isnan(m) for m, _, _ in pts):
                    series[(d, p, kind)] = pts
    if not series:
        return False
    fig, axes = plt.subplots(1, len(sets), figsize=(FULL if len(sets) > 1 else HALF, 2.5), sharey=True, squeeze=False)
    for ax, d in zip(axes[0], sets):
        for (dd, p, kind), pts in series.items():
            if dd != d:
                continue
            xs = [f for f, (m, _, _) in zip(fracs, pts) if not isnan(m)]
            ys = [m for m, _, _ in pts if not isnan(m)]
            es = [0 if isnan(h) else h for m, h, _ in pts if not isnan(m)]
            ax.errorbar(xs, ys, yerr=es, color=PCOLOR[p], marker=PMARK[p], ms=3, lw=1.1, capsize=1.5,
                        ls="-" if kind == "ft" else "--",
                        label=f"{PNAME[p]}, {'fine-tuning' if kind == 'ft' else 'linear probe'}")
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_xscale("log")
        ax.set_xticks(fracs)
        ax.set_xticklabels([f"{f}%" for f in fracs])
        ax.set_xlabel("labelled training images")
        ax.set_title(NAME[d], fontsize=7.5)
    axes[0, 0].set_ylabel("Mix minus erase alone (points)")
    seen = {}
    for ax in axes[0]:
        for hnd, lab in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(lab, hnd)
    one = len(sets) == 1
    fig.legend(list(seen.values()), list(seen.keys()), loc="lower center", ncol=2 if one else 3, fontsize=6,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(w_pad=0.8, rect=(0, 0.3 if one else 0.2, 1, 1))
    save(fig, figs, "fig_labels")
    return True


# ====================================================================== check and main
NEEDED = (  # (datasets, arms, metrics) the paper's tables and figures read
    (MED, ("random", "erase", "noise", "rotate", "erase+noise_mix", "erase+rotate_mix", "erase+copy0.3_mix",
           "erase+copy0_mix"), ("knn", "ft1", "ft10", "ft100", "lin1", "lin10", "lin100", "erank")),
    (("msb_promise12", "msb_mosmedplus", "msb_fhpsaop"), ("random", "erase", "noise", "rotate", "erase+noise_mix",
                                                          "erase+rotate_mix", "erase+copy0.3_mix", "erase+copy0_mix"),
     ("lin", "ft10", "ft100")),
    (("msb_promise12", "msb_mosmedplus"), ("mim",), ("lin",)),
)


def missing_report(D: Data, N: Numbers) -> list:
    """One line per (dataset, arm) whose needed metrics are missing, with the run count found."""
    lines = []
    if "org-rotid" not in N.items:
        lines.append("Local restorers on OrganAMNIST: run python solvability_probe.py --dataset organamnist64 "
                     f"--keys {ROT_KEY}")
    for sets, arms, metrics in NEEDED:
        for ds in sets:
            for arm in arms:
                gone = [m for m in metrics if not D.seeds(ds, arm, m)]
                if gone:
                    n = len(D.runs(ds, arm))
                    lines.append(f"{NAME[ds]} · {ARM_MD.get(arm, arm)}: {', '.join(gone)} "
                                 f"({'no runs found' if n == 0 else f'{n} run(s) found, not yet evaluated'})")
    return lines


def check_draft(tex: Path, N: Numbers, paper: Path) -> int:
    text = re.sub(r"(?<!\\)%.*", "", tex.read_text())  # comments out
    keys = set(re.findall(r"\\res\{([^}]+)\}", text))
    missing = sorted(k for k in keys if k not in N.items)
    empty = sorted(k for k in keys if k in N.items and N.items[k][0] == "--")
    inputs = [m for m in re.findall(r"\\input\{([^}]+)\}", text)]
    graphics = [m for m in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text)]
    lost = [p for p in inputs if not ((tex.parent / p).exists() or (tex.parent / (p + ".tex")).exists())]
    lost += [g for g in graphics if not any((tex.parent / (g + ext)).exists() for ext in ("", ".pdf", ".png"))]
    for k in missing:
        print(f"undefined: \\res{{{k}}}")
    for k in empty:
        print(f"no data yet: \\res{{{k}}}")
    for p in lost:
        print(f"missing file: {p}")
    print(f"{tex}: {len(keys)} numbers used, {len(missing)} undefined, {len(empty)} without data, {len(lost)} files missing")
    return 1 if (missing or lost) else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paper", required=True, help="the paper folder: generated/ and figures/ are written inside it")
    ap.add_argument("--root", default=None, help="the output root with runs/ (default: TFPP_OUT or paths.json)")
    ap.add_argument("--data-root", default=None, help="datasets folder, only for Figure 1 (default: paths.json)")
    ap.add_argument("--probe", default="linear_multi", choices=["linear_multi", "linear"],
                    help="the linear probe the main tables report (default: on the multi-depth features)")
    ap.add_argument("--no-figures", action="store_true", help="tables and numbers only")
    ap.add_argument("--check", default=None, help="a .tex file: verify every \\res{key}, table and figure it uses exists")
    args = ap.parse_args(argv)
    if args.root:
        root = Path(args.root).expanduser().resolve()
    elif out_root_configured():
        root = out_root().resolve()
    else:
        raise SystemExit(f"No output root is set (neither TFPP_OUT nor out_root in {config_path()}); pass --root.")
    paper = Path(args.paper).expanduser().resolve()
    gen, figs = paper / "generated", paper / "figures"
    gen.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)

    D = Data(root, args.probe)
    N = Numbers()
    rows_csv = []
    md = [f"# Paper assets from {root}", "",
          f"Generated {datetime.datetime.now():%Y-%m-%d %H:%M}. Mean ± 95% t-interval over seeds; the number in "
          "brackets is the number of seeds. Changes are paired by seed. Arms are found by configuration "
          "(tfpp2d/main_study.py).", ""]
    overview_numbers(D, N)
    md += main_table(D, N, gen, rows_csv)
    md_dec, dec = decomp_tables(D, N, gen, rows_csv)
    md += md_dec
    md += mloss_table(D, N, gen, dec, rows_csv)
    md += seg_tables(D, N, gen, rows_csv)
    G = grad_profiles(D)
    md += grad_numbers(G, N, gen)
    md += label_tables(D, N, gen, rows_csv)
    md += rank_table(D, N, gen, rows_csv)
    md += count_numbers(D, N)
    md += gain_numbers(D, N)
    md += rotation_naming(root, N)

    written = []
    if not args.no_figures:
        plt = setup_matplotlib()
        for name, ok in (("fig_corruptions", fig_corruptions(plt, figs, args.data_root)),
                         ("fig_decomp", fig_decomp(plt, figs, dec)), ("fig_labels", fig_labels(plt, figs, D))):
            (written if ok else []).append(name)
            if not ok:
                print(f"note: {name} skipped (no data yet)")
    N.write(gen, root)
    md += ["## Figures written", ""] + [f"- figures/{n}.pdf" for n in written] + [""]
    gaps = missing_report(D, N)
    md += ["## Still missing (what the paper needs that has no finished result yet)", ""]
    md += [f"- {line}" for line in gaps] or ["- nothing: every arm the paper needs has results"]
    md.append("")
    (gen / "summary.md").write_text("\n".join(md) + "\n")
    cols = []
    for r in rows_csv:
        cols += [c for c in r if c not in cols]
    with open(gen / "rows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols or ["table"], restval="")
        w.writeheader()
        for r in rows_csv:
            w.writerow({k: ("" if isinstance(v, float) and math.isnan(v) else round(v, 4) if isinstance(v, float) else v)
                        for k, v in r.items()})
    print(f"wrote {gen}: {len(N.items)} numbers, {len(list(gen.glob('tab_*.tex')))} tables; "
          f"{len(written)} figures in {figs}; summary.md lists what is missing")
    if args.check:
        return check_draft(Path(args.check).expanduser().resolve(), N, paper)
    return 0


if __name__ == "__main__":
    sys.exit(main())
