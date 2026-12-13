#!/usr/bin/env python
"""Queue the paper's jobs across GPUs, several per GPU; safe to stop and restart.

    # the main study (README, section 4): segmentation pretraining, the added arms, every evaluation
    python launch.py --phase seg --subset erase,noise,rotate,erase+noise_mix,erase+rotate_mix,mim --gpus 0,1 --per-gpu 2
    python launch.py --phase main --gpus 0,1 --per-gpu 3
    python launch.py --phase maineval --gpus 0,1 --per-gpu 2
    # the initial experiments (README, section 5)
    python launch.py --phase 0 --subset heads --gpus 0 --per-gpu 3                  # out: runs/phase0
    python launch.py --phase 1 --gpus 0,1 --per-gpu 3                               # out: runs/phase1
    python launch.py --phase 1 --dataset organamnist64 --gpus 0,1 --per-gpu 3       # out: runs/phase1_organamnist64
    python launch.py --phase 2 --gpus 0,1 --per-gpu 3                               # out: runs/phase2
    python launch.py --phase 3 --gpus 0,1 --per-gpu 3                               # out: runs/phase3, runs/phase2_<64-px set>
    # evaluation of finished runs, by folder (and name pattern)
    python launch.py --phase eval --eval-roots runs/phase1,runs/phase2 --tasks ft10 --gpus 0,1 --per-gpu 3
    python launch.py --phase eval --eval-roots runs/phase0 --match "p0_heads_loc0_rot0_*" --tasks ft10
    # any phase: print the commands only
    python launch.py --phase main --dry-run

Relative paths (--out, --eval-roots, --floor-root) are under the output root set in paths.json
(see tfpp2d/paths.py); without one, under the current folder.
A job is skipped once its output exists (results.json for training, all requested tasks in
eval_<which>.json for evaluation), so a stopped queue resumes where it left off; an interrupted
training run restarts from scratch. Logs go next to each job's outputs. Extra flags for every job:
--train-args "..." (training) or --eval-args "..." (evaluation). Two servers can share one output
directory on shared storage if each gets a different --subset.

Phase 0 jobs (29), --subset heads,controls:
  p0_heads_loc{0,1}_rot{0,1}_s{1..5}   the 2 x 2 factorial of the heads that predict where (loc) and how
                                       (rot) patches were rotated, rotation only (Appendix E)
  p0_seam_{feather,ring}_s{1..3}        seam controls
  p0_aniso_s{1..3}                      a thick-slice stand-in

Phase 0b jobs (87), --subset any of c4,skip,tf,jitter,recall,repo,norec,mim:
  p0b_<stratum>_loc{0,1}_rot{0,1}_s{1..3}  the head factorial with one change:
      c4      proper rotations only                    skip    decoder on four depths (UNETR-like)
      tf      MAE-style 2-block decoder                 jitter  every patch shifted by up to 1 px
      recall  reconstruction loss on all patches        repo    another schedule, best-by-loss checkpoint
  p0b_norec_rot{0,1}_s{1..3}            localization alone vs with rotation, no reconstruction
  p0b_mim_{mlp,skip,tf}_s{1..3}         masked modelling: 75% of 4 x 4-pixel patches erased

Phase 1 jobs (60 on CIFAR-10), --subset any of erase,rotate,noise,blur,shuffle,intensity,jitter,b7:
  p1_<setting>_s{1..3}   one corruption, reconstruction only; settings in tfpp2d/phase1.py. Settings
                         already run in Phase 0/0b (rotation at 0 and 1 px jitter, C4, erasing
                         75% of 4-px patches) are not repeated: their runs are found by configuration.
  p1_b7_*_s{1,2}         head-only training with token-level heads or a lower learning rate
Phase 1 with --dataset organamnist64 or tinyimagenet (39 jobs each), --subset any of
erase,rotate,noise,blur,shuffle,intensity,jitter:
  p1_<dataset>_<setting>_s{1..3}   the 13-setting slice at native resolution

Phase 1b jobs (15, CIFAR-10), --subset noise,jitter:
  p1b_noise_n4_p1_sig{0,0.01,0.02}_s{1..3}   the weak end of the noise curve; sigma 0 is a plain
                                             autoencoder (no damage, loss on every patch)
  p1b_{erase,rotate}_n4_p0.3_j2c_s{1..3}     2-px jitter that leaves the damaged patches in place

Phase 2 jobs (69 on CIFAR-10), --subset any of the pairs erase+noise, shuffle+noise, erase+rotate,
noise+rotate, rotate+intensity, the schemes stack, split, mix, branch, schedule, or refs:
  p2_<pair>_<scheme>_s{1..3}   tfpp2d/phase2.py; Branch runs half the epochs (two views per image)

Phase 3 jobs (93), --subset any of frac, dilution, reverse, grads, norm, fdec, pcgrad, tin, organ:
  see tfpp2d/phase3.py. Segmentation (--phase seg, --datasets MedSegBench flags, --subset arm names):
  seg_<flag>_<arm>_s{1..3} in runs/seg_<flag>; --phase segeval adds floor_random_s{1..3} there.

Main study (--phase main, 45 jobs), --subset any of organ, oct, octx, seg; --datasets sets the
segmentation flags (default promise12,fhpsaop,mosmedplus): see tfpp2d/main_study.py. --phase maineval:
evaluate_ckpt.py on every run that is one of the paper's arms (found by configuration), the random-init
floors of OrganAMNIST-64 and OCTMNIST-64, and seg_eval.py on the segmentation runs; --subset cls or seg
to do one part.

Eval jobs: one per finished run under --eval-roots (final checkpoint, and best when saved), with
tasks from --tasks; --match keeps runs whose names match any of its comma-separated patterns;
--floors adds <floor-root>/random_s{1..3} and <floor-root>/pixels, copying the dataset and
architecture of the first run found.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from tfpp2d.paths import config_path, out_path, out_root, out_root_configured  # noqa: E402  (pure Python, no torch)
from tfpp2d.phase1 import SLICE_DATASETS, groups_1b, phase1b_specs  # noqa: E402
from tfpp2d.phase1 import groups as phase1_groups  # noqa: E402
from tfpp2d.phase1 import phase1_specs  # noqa: E402
from tfpp2d.phase2 import groups as phase2_groups  # noqa: E402
from tfpp2d.phase2 import phase2_specs  # noqa: E402
from tfpp2d.phase3 import GROUPS as PHASE3_GROUPS  # noqa: E402
from tfpp2d.phase3 import SEG_ARMS, SEG_CORE, phase3_specs, seg_specs  # noqa: E402
from tfpp2d.main_study import GROUPS as MAIN_GROUPS  # noqa: E402
from tfpp2d.main_study import SEG_FLAGS as MAIN_SEG  # noqa: E402
from tfpp2d.main_study import eval_plan, main_specs  # noqa: E402

STRATA_0B = {
    "c4": ["--rot-group", "c4"],
    "skip": ["--decoder", "skip"],
    "tf": ["--decoder", "tf"],
    "jitter": ["--seam", "jitter", "--seam-width", "1"],
    "recall": ["--rec-scope", "all"],
    "repo": ["--sched", "repo", "--save-best"],
}


@dataclass
class Job:
    name: str
    cmd: list
    done: Callable[[], bool]
    log: Path
    workdir: Path = field(default=None)


def _heads(loc: int, rot: int, rec: bool = True) -> str:
    return ",".join((["rec"] if rec else []) + (["loc"] if loc else []) + (["param"] if rot else []))


def train_job(root: Path, name: str, args: list, extra: list) -> Job:
    out = root / name
    return Job(name, [sys.executable, str(HERE / "train.py"), "--out", str(out), *args, *extra],
               done=lambda: (out / "results.json").exists(), log=out / "stdout.log", workdir=out)


def phase0_specs(subset: set, seeds_main: int = 5, seeds_ctrl: int = 3) -> list:
    specs = []
    if not subset or "heads" in subset:
        for s in range(1, seeds_main + 1):
            for loc in (0, 1):
                for rot in (0, 1):
                    specs.append((f"p0_heads_loc{loc}_rot{rot}_s{s}",
                                  ["--folds", "R", "--heads", _heads(loc, rot), "--seed", str(s)]))
    if not subset or "controls" in subset:
        for s in range(1, seeds_ctrl + 1):
            for seam in ("feather", "ring"):
                specs.append((f"p0_seam_{seam}_s{s}", ["--folds", "R", "--seam", seam, "--seed", str(s)]))
            specs.append((f"p0_aniso_s{s}", ["--folds", "R", "--aniso-sigma", "1.0", "--seed", str(s)]))
    return specs


def phase0b_specs(subset: set, seeds: int = 3) -> list:
    specs = []
    for stratum, extra in STRATA_0B.items():
        if subset and stratum not in subset:
            continue
        for s in range(1, seeds + 1):
            for loc in (0, 1):
                for rot in (0, 1):
                    specs.append((f"p0b_{stratum}_loc{loc}_rot{rot}_s{s}",
                                  ["--folds", "R", "--heads", _heads(loc, rot), "--seed", str(s), *extra]))
    if not subset or "norec" in subset:
        for s in range(1, seeds + 1):
            for rot in (0, 1):
                specs.append((f"p0b_norec_rot{rot}_s{s}",
                              ["--folds", "R", "--heads", _heads(1, rot, rec=False), "--seed", str(s)]))
    if not subset or "mim" in subset:
        for dec in ("mlp", "skip", "tf"):
            for s in range(1, seeds + 1):
                specs.append((f"p0b_mim_{dec}_s{s}", ["--folds", "M", "--p", "0.75", "--n", "8", "--heads", "rec",
                                                      "--decoder", dec, "--seed", str(s)]))
    return specs


def _has_tasks(path: Path, tasks: list) -> bool:
    if not path.exists():
        return False
    try:
        have = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return False
    return all(t in have for t in tasks)


def eval_jobs(roots: list, tasks: str, extra: list, floors: bool, floor_root: Path, match: str = "") -> list:
    task_list = [t for t in tasks.split(",") if t]
    runs = [res.parent for root in roots for res in sorted(Path(root).glob("*/results.json"))]
    patterns = [m.strip() for m in match.split(",") if m.strip()]
    if patterns:
        runs = [r for r in runs if any(fnmatch.fnmatch(r.name, m) for m in patterns)]
    # floors copy architecture and dataset from a reference run (any run has the same ViT-Tiny)
    like = next((r for r in runs if r.name == "p0_heads_loc0_rot0_s1"), runs[0] if runs else None)
    jobs = []
    for run in runs:
        for which in ("final", "best"):
            if not (run / f"encoder_{which}.pt").exists():
                continue
            out = run / f"eval_{which}.json"
            jobs.append(Job(f"eval_{which}_{run.name}",
                            [sys.executable, str(HERE / "evaluate_ckpt.py"), "--run", str(run), "--which", which,
                             "--tasks", tasks, *extra],
                            done=lambda o=out: _has_tasks(o, task_list), log=run / f"eval_{which}.log"))
    if floors:
        if like is None:
            raise SystemExit("--floors needs at least one finished run under --eval-roots to copy its config")
        for s in (1, 2, 3):
            out = floor_root / f"random_s{s}"
            ft = ["probes"] + task_list
            jobs.append(Job(f"floor_random_s{s}",
                            [sys.executable, str(HERE / "evaluate_ckpt.py"), "--floor", "random", "--like", str(like),
                             "--seed", str(s), "--out", str(out), "--tasks", ",".join(dict.fromkeys(ft)), *extra],
                            done=lambda o=out / "eval_final.json", t=ft: _has_tasks(o, list(dict.fromkeys(t))),
                            log=out / "eval_final.log", workdir=out))
        out = floor_root / "pixels"
        jobs.append(Job("floor_pixels",
                        [sys.executable, str(HERE / "evaluate_ckpt.py"), "--floor", "pixels", "--like", str(like),
                         "--out", str(out), "--tasks", "probes,blob", *extra],
                        done=lambda o=out / "eval_final.json": _has_tasks(o, ["probes", "blob"]),
                        log=out / "eval_final.log", workdir=out))
    return jobs


SEG_TASKS = "lin,ft10,ft100"


def segeval_jobs(flags: list, extra: list, tasks: str = SEG_TASKS) -> list:
    """seg_eval.py on every finished segmentation pretraining run, plus three random-init floors per set."""
    task_list = [t for t in tasks.split(",") if t]
    jobs = []
    for flag in flags:
        root = Path(out_path(f"runs/seg_{flag}")).resolve()
        runs = sorted(r.parent for r in root.glob(f"seg_{flag}_*/results.json"))
        for run in runs:
            out = run / "seg_eval.json"
            jobs.append(Job(f"segeval_{run.name}", [sys.executable, str(HERE / "seg_eval.py"), "--run", str(run),
                                                    "--tasks", tasks, *extra],
                            done=lambda o=out: _has_tasks(o, task_list), log=run / "seg_eval.log"))
        if runs:
            for s in (1, 2, 3):
                out = root / f"floor_random_s{s}"
                jobs.append(Job(f"segeval_{flag}_floor_s{s}",
                                [sys.executable, str(HERE / "seg_eval.py"), "--floor", "random", "--like", str(runs[0]),
                                 "--seed", str(s), "--out", str(out), "--tasks", tasks, *extra],
                                done=lambda o=out / "seg_eval.json": _has_tasks(o, task_list),
                                log=out / "seg_eval.log", workdir=out))
        else:
            print(f"note: no finished pretraining runs under {root} yet", flush=True)
    return jobs


def main_eval_jobs(flags: list, extra: list, parts: set) -> list:
    """The main study's evaluations: evaluate_ckpt.py on its classification arms and floors (tasks from
    tfpp2d/main_study.py), and seg_eval.py on the segmentation runs of `flags`."""
    jobs = []
    if not parts or "cls" in parts:
        plan = eval_plan(out_root() / "runs")
        for run, tasks in plan["runs"]:
            task_list = tasks.split(",")
            out = run / "eval_final.json"
            jobs.append(Job(f"eval_final_{run.name}",
                            [sys.executable, str(HERE / "evaluate_ckpt.py"), "--run", str(run), "--which", "final",
                             "--tasks", tasks, *extra],
                            done=lambda o=out, t=task_list: _has_tasks(o, t), log=run / "eval_final.log"))
        for out, like, seed, tasks in plan["floors"]:
            task_list = tasks.split(",")
            jobs.append(Job(f"floor_{out.parent.name}_random_s{seed}",
                            [sys.executable, str(HERE / "evaluate_ckpt.py"), "--floor", "random", "--like", str(like),
                             "--seed", str(seed), "--out", str(out), "--tasks", tasks, *extra],
                            done=lambda o=out / "eval_final.json", t=task_list: _has_tasks(o, t),
                            log=out / "eval_final.log", workdir=out))
        if not plan["runs"]:
            print("note: no finished runs of the paper's arms found yet under " + str(out_root() / "runs"), flush=True)
    if not parts or "seg" in parts:
        jobs += segeval_jobs(flags, extra)
    return jobs


def device_env(gpu: str) -> dict:
    """Pin a job to one card. ROCm builds read HIP_VISIBLE_DEVICES; CUDA builds CUDA_VISIBLE_DEVICES."""
    env = dict(os.environ)
    try:
        import torch

        hip = getattr(torch.version, "hip", None) is not None
    except Exception:
        hip = False
    if hip:
        env.pop("CUDA_VISIBLE_DEVICES", None)
        env["HIP_VISIBLE_DEVICES"] = gpu
    else:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    return env


def run_queue(jobs: list, gpus: list, per_gpu: int, dry_run: bool = False) -> int:
    todo = [j for j in jobs if not j.done()]
    print(f"{len(jobs)} jobs: {len(jobs) - len(todo)} already done, {len(todo)} to run", flush=True)
    if dry_run:
        for j in todo:
            print(shlex.join(j.cmd))
        return 0
    if not todo:
        return 0
    slots = [g for g in gpus for _ in range(per_gpu)]
    running, failed = [], []
    try:
        while todo or running:
            for item in list(running):
                proc, slot, job, fh, t0 = item
                if proc.poll() is None:
                    continue
                fh.close()
                running.remove(item)
                slots.append(slot)
                ok = proc.returncode == 0
                if not ok:
                    failed.append(job.name)
                status = "done" if ok else f"FAILED (exit {proc.returncode}, see {job.log})"
                print(f"{time.strftime('%H:%M:%S')} {job.name} {status} after {(time.time() - t0) / 60:.1f} min", flush=True)
            while todo and slots:
                job = todo.pop(0)
                slot = slots.pop(0)
                job.log.parent.mkdir(parents=True, exist_ok=True)
                fh = open(job.log, "w")
                proc = subprocess.Popen(job.cmd, env=device_env(slot), stdout=fh, stderr=subprocess.STDOUT, cwd=HERE)
                running.append((proc, slot, job, fh, time.time()))
                print(f"{time.strftime('%H:%M:%S')} start {job.name} on GPU {slot} ({len(todo)} queued)", flush=True)
            time.sleep(5)
    except KeyboardInterrupt:
        print("stopping running jobs ...", flush=True)
        for proc, *_ in running:
            proc.terminate()
        raise
    if failed:
        print(f"{len(failed)} job(s) failed: {', '.join(failed)}", flush=True)
    return 1 if failed else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", default="0", choices=["0", "0b", "1", "1b", "2", "3", "seg", "segeval", "main", "maineval",
                                                    "eval"])
    ap.add_argument("--dataset", default="cifar10", choices=["cifar10", *SLICE_DATASETS],
                    help="phase 1: CIFAR-10 (the full map) or a second dataset's slice; phase 2: where the pairs run")
    ap.add_argument("--datasets", default="",
                    help=f"seg/segeval: MedSegBench flags (default {','.join(SEG_CORE)}); main/maineval: where the "
                    f"segmentation controls run (default {','.join(MAIN_SEG)})")
    ap.add_argument("--subset", default="all", help="comma-separated job groups (see above), or 'all'")
    ap.add_argument("--seeds-main", type=int, default=5, help="phase 0 head factorial seeds")
    ap.add_argument("--seeds-ctrl", type=int, default=3, help="phase 0 control seeds")
    ap.add_argument("--seeds", type=int, default=3, help="phase 0b seeds")
    ap.add_argument("--gpus", default="0", help="comma-separated GPU indices on this server")
    ap.add_argument("--per-gpu", type=int, default=3, help="concurrent jobs per GPU")
    ap.add_argument("--out", default=None,
                    help="output root (default runs/phase0, runs/phase0b, runs/phase1 or runs/phase1_<dataset>)")
    ap.add_argument("--train-args", default="", help='extra train.py flags, e.g. "--epochs 100"')
    ap.add_argument("--eval-roots", default="runs/phase0", help="eval: comma-separated run roots")
    ap.add_argument("--tasks", default="layers,blob,ft10,ft100", help="eval: evaluate_ckpt.py tasks")
    ap.add_argument("--eval-args", default="", help="eval: extra evaluate_ckpt.py flags")
    ap.add_argument("--floors", action="store_true", help="eval: also evaluate the random-init and pixel floors")
    ap.add_argument("--floor-root", default="runs/floors")
    ap.add_argument("--match", default="", help='eval: run-name patterns, e.g. "p0b_norec_*,p1_b7_*"')
    ap.add_argument("--main-seeds", default="1,2,3", help="main: seeds, e.g. 4,5 to add two to the 3 there are")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    if not args.dry_run and not out_root_configured():
        # a fresh copy of the code without paths.json would put every output under the current folder
        # and look for the datasets in ./data, away from the earlier phases' runs
        raise SystemExit(f"No output root is set (neither TFPP_OUT nor out_root in {config_path()}), so outputs "
                         f"would go under {Path.cwd()}. Copy paths.json from your previous code folder, or point "
                         "TFPP_PATHS at it, and check with: python -m tfpp2d.paths. To use the current folder "
                         "anyway, set TFPP_OUT=.")
    subset = set() if args.subset == "all" else {s.strip() for s in args.subset.split(",") if s.strip()}
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]

    if args.phase in ("seg", "segeval"):
        datasets = args.datasets or ",".join(SEG_CORE)
        flags = [d.strip().removeprefix("msb_") for d in datasets.split(",") if d.strip()]
        if args.phase == "seg":
            if subset - set(SEG_ARMS):
                raise SystemExit(f"unknown --subset arm(s) {sorted(subset - set(SEG_ARMS))}; choose from {sorted(SEG_ARMS)}")
            extra = shlex.split(args.train_args)
            jobs = [train_job(Path(out_path(r)).resolve(), n, a, extra) for r, n, a in seg_specs(flags, subset)]
        else:
            jobs = segeval_jobs(flags, shlex.split(args.eval_args),
                                args.tasks if args.tasks != ap.get_default("tasks") else SEG_TASKS)
        sys.exit(run_queue(jobs, gpus, args.per_gpu, args.dry_run))
    if args.phase in ("main", "maineval"):
        flags = [d.strip().removeprefix("msb_") for d in args.datasets.split(",") if d.strip()] or list(MAIN_SEG)
        if args.phase == "main":
            if subset - set(MAIN_GROUPS):
                raise SystemExit(f"unknown --subset group(s) {sorted(subset - set(MAIN_GROUPS))}; choose from {list(MAIN_GROUPS)}")
            extra = shlex.split(args.train_args)
            seeds = tuple(int(x) for x in args.main_seeds.split(",") if x.strip())
            jobs = [train_job(Path(out_path(r)).resolve(), n, a, extra) for r, n, a in main_specs(subset, flags, seeds)]
        else:
            if subset - {"cls", "seg"}:
                raise SystemExit("--subset for maineval: any of cls, seg")
            jobs = main_eval_jobs(flags, shlex.split(args.eval_args), subset)
        sys.exit(run_queue(jobs, gpus, args.per_gpu, args.dry_run))
    if args.phase == "3":
        if subset - set(PHASE3_GROUPS):
            raise SystemExit(f"unknown --subset group(s) {sorted(subset - set(PHASE3_GROUPS))}; choose from {list(PHASE3_GROUPS)}")
        extra = shlex.split(args.train_args)
        jobs = [train_job(Path(out_path(r)).resolve(), n, a, extra) for r, n, a in phase3_specs(subset)]
        sys.exit(run_queue(jobs, gpus, args.per_gpu, args.dry_run))
    if args.phase == "eval":
        roots = [Path(out_path(r.strip())).resolve() for r in args.eval_roots.split(",") if r.strip()]
        jobs = eval_jobs(roots, args.tasks, shlex.split(args.eval_args), args.floors,
                         Path(out_path(args.floor_root)).resolve(), args.match)
    else:
        suffix = "" if args.dataset == "cifar10" else f"_{args.dataset}"
        default_out = {"0": "runs/phase0", "0b": "runs/phase0b", "1": f"runs/phase1{suffix}", "1b": "runs/phase1b",
                       "2": f"runs/phase2{suffix}"}
        if args.phase in ("0", "0b", "1b") and args.dataset != "cifar10":
            raise SystemExit(f"phase {args.phase} runs on CIFAR-10 only")
        out = Path(out_path(args.out or default_out[args.phase])).resolve()
        if args.phase == "0":
            known = {"heads", "controls"}
            specs = phase0_specs(subset, args.seeds_main, args.seeds_ctrl)
        elif args.phase == "0b":
            known = set(STRATA_0B) | {"norec", "mim"}
            specs = phase0b_specs(subset, args.seeds)
        elif args.phase == "1b":
            known = groups_1b()
            specs = phase1b_specs(subset)
        elif args.phase == "2":
            known = phase2_groups(args.dataset)
            specs = phase2_specs(args.dataset, subset)
        else:
            known = phase1_groups(args.dataset)
            specs = phase1_specs(args.dataset, subset)
        if subset - known:
            raise SystemExit(f"unknown --subset group(s) {sorted(subset - known)}; choose from {sorted(known)}")
        extra = shlex.split(args.train_args)
        jobs = [train_job(out, name, a, extra) for name, a in specs]
    sys.exit(run_queue(jobs, gpus, args.per_gpu, args.dry_run))


if __name__ == "__main__":
    main()
