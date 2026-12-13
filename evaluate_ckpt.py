#!/usr/bin/env python
"""Evaluate finished runs further, and evaluation floors, without retraining.

    # layer-wise probes, the blob probe and fine-tuning for one finished run
    python evaluate_ckpt.py --run runs/phase0/p0_heads_loc1_rot1_s1
    # the best-by-training-loss checkpoint of a run trained with --save-best
    python evaluate_ckpt.py --run runs/phase0b/p0b_repo_loc1_rot1_s1 --which best
    # floors: a random encoder (identical to seed 1's starting weights; fine-tuning it is
    # training from scratch) and raw pixels
    python evaluate_ckpt.py --floor random --like runs/phase0/p0_heads_loc0_rot0_s1 --seed 1 --out runs/floors/random_s1
    python evaluate_ckpt.py --floor pixels --like runs/phase0/p0_heads_loc0_rot0_s1 --out runs/floors/pixels

Tasks (comma-separated --tasks):
    probes  k-NN and linear probes at 100/10/1% labels (pretrained runs already have these in results.json)
    layers  k-NN and linear probe on mean-pooled tokens after every block
    blob    per-cell linear detection of a small inserted blob (local detail; AUROC)
    ft10    end-to-end fine-tuning on 10% of the labels (100 epochs)
    ft100   end-to-end fine-tuning on all labels (50 epochs)
    ft1     end-to-end fine-tuning on 1% of the labels (200 epochs; noisy)
    ft10_nodecay  as ft10 but without layer-wise learning-rate decay
    whiten  k-NN on the final and multi-depth features raw, standardised and PCA-whitened, with the
            spectrum's effective rank (the paper's effective-rank table)

Results go to <run>/eval_<which>.json (floors: <out>/eval_final.json), one key per task, written
after each task. Tasks already present are skipped unless --force, so a stopped job resumes.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from tfpp2d.data import load_dataset
from tfpp2d.evaluate import (
    blob_probe,
    evaluate_encoder,
    extract_features,
    finetune,
    layer_probes,
    pixel_features,
    probe_suite,
    whitened_knn,
)
from tfpp2d.model import ViTEncoder
from tfpp2d.paths import data_root, out_path

TASKS = ("probes", "layers", "blob", "ft10", "ft100", "ft1", "ft10_nodecay", "whiten")
FT = {  # task: (fraction of labels per class, epochs, batch size, extra fine-tuning arguments)
    "ft10": (0.10, 100, 256, {}),
    "ft100": (None, 50, 256, {}),
    "ft1": (0.01, 200, 128, {}),
    "ft10_nodecay": (0.10, 100, 256, {"layer_decay": 1.0}),
}


def write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def build_encoder(cfg: dict, data: dict) -> ViTEncoder:
    return ViTEncoder(
        img_size=data["xtr"].shape[-1], patch=cfg.get("patch", 4), in_ch=data["xtr"].shape[1],
        dim=cfg.get("dim", 192), depth=cfg.get("depth", 12), heads=cfg.get("attn_heads", 3),
    )


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="finished run directory (config.json and encoder_<which>.pt)")
    ap.add_argument("--which", default="final", choices=["final", "best"])
    ap.add_argument("--floor", choices=["random", "pixels"], help="evaluate a floor instead of a run")
    ap.add_argument("--like", help="floors: a run whose config sets the architecture and dataset")
    ap.add_argument("--seed", type=int, default=1, help="floor 'random': initialisation seed")
    ap.add_argument("--out", help="floors: output directory")
    ap.add_argument("--tasks", default="layers,blob,ft10,ft100")
    ap.add_argument("--data-root", default=None,
                    help="default: paths.json or TFPP_DATA, else the data root the run recorded")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--amp", default="bf16", choices=["bf16", "fp16", "none"])
    ap.add_argument("--eval-seed", type=int, default=0,
                    help="seed for label subsets, probe order and fine-tuning; keep it fixed across arms")
    ap.add_argument("--quick", action="store_true", help="tiny epoch counts (smoke tests only)")
    ap.add_argument("--force", action="store_true", help="recompute tasks already in the output file")
    args = ap.parse_args(argv)
    args.run, args.like, args.out = (str(out_path(p)) if p else p for p in (args.run, args.like, args.out))

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    unknown = [t for t in tasks if t not in TASKS]
    if unknown:
        raise SystemExit(f"unknown task(s) {unknown}; choose from {', '.join(TASKS)}")

    if args.floor:
        if not (args.like and args.out):
            raise SystemExit("--floor needs --like <run dir> and --out <dir>")
        cfg = json.loads((Path(args.like) / "config.json").read_text())
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg = {**cfg, "floor": args.floor, "seed": args.seed if args.floor == "random" else 0,
               "heads": "", "out": str(out_dir)}
        (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))
        eval_file, ckpt = out_dir / "eval_final.json", None
        if args.floor == "pixels":
            dropped = [t for t in tasks if t not in ("probes", "blob")]
            if dropped:
                print(f"pixels floor: skipping {dropped} (only probes and blob apply)", flush=True)
            tasks = [t for t in tasks if t in ("probes", "blob")]
    else:
        if not args.run:
            raise SystemExit("give --run <run dir>, or --floor with --like and --out")
        run = Path(args.run)
        cfg = json.loads((run / "config.json").read_text())
        eval_file, ckpt = run / f"eval_{args.which}.json", run / f"encoder_{args.which}.pt"
        if not ckpt.exists():
            raise SystemExit(f"{ckpt} not found")

    use_cuda = args.device.startswith("cuda") and torch.cuda.is_available()
    dev = torch.device(args.device if use_cuda else "cpu")
    amp_dtype = None
    if use_cuda and args.amp != "none":
        amp_dtype = torch.bfloat16 if args.amp == "bf16" and torch.cuda.is_bf16_supported() else torch.float16
    data = load_dataset(cfg.get("dataset", "cifar10"), data_root(args.data_root, cfg.get("data_root")), dev)

    enc = None
    if args.floor != "pixels":
        if args.floor == "random":
            torch.manual_seed(args.seed)  # same call order as train.py, so these are seed s's starting weights
        enc = build_encoder(cfg, data).to(dev)
        if ckpt is not None:
            try:
                state = torch.load(ckpt, map_location=dev, weights_only=True)
            except TypeError:  # PyTorch < 1.13
                state = torch.load(ckpt, map_location=dev)
            enc.load_state_dict(state)
        enc.eval()

    results = json.loads(eval_file.read_text()) if eval_file.exists() else {}
    results.update({"checkpoint": args.which if not args.floor else args.floor, "eval_seed": args.eval_seed})
    q = args.quick
    for task in tasks:
        if task in results and not args.force:
            print(f"{task}: already done, skipping", flush=True)
            continue
        t0 = time.time()
        if task == "probes":
            if enc is None:
                ftr = pixel_features(data["xtr"], data["mean"], data["std"])
                fte = pixel_features(data["xte"], data["mean"], data["std"])
                res = probe_suite(ftr, data["ytr"], fte, data["yte"], data["n_cls"], seed=args.eval_seed,
                                  epochs=5 if q else 100)
            else:
                res = evaluate_encoder(enc, data, amp_dtype, mode="full", seed=args.eval_seed)
        elif task == "layers":
            res = layer_probes(enc, data, amp_dtype, epochs=2 if q else 30, seed=args.eval_seed)
        elif task == "whiten":
            ftr, ztr = extract_features(enc, data["xtr"], data["mean"], data["std"], amp_dtype)
            fte, zte = extract_features(enc, data["xte"], data["mean"], data["std"], amp_dtype)
            res = {"final": whitened_knn(ftr, data["ytr"], fte, data["yte"], data["n_cls"]),
                   "multi": whitened_knn(ztr, data["ytr"], zte, data["yte"], data["n_cls"])}
        elif task == "blob":
            # a fixed 4 x 4 cell grid for every run, so runs pretrained with other --n stay comparable
            res = blob_probe(enc, data, n=4, amp_dtype=amp_dtype, n_train=512 if q else 20000,
                             epochs=1 if q else 10, seed=args.eval_seed, pixels=enc is None)
        else:
            frac, epochs, bs, extra = FT[task]
            per = data["ytr"].shape[0] / data["n_cls"]
            per_class = max(1, int(frac * per)) if frac else None
            res = finetune(enc, data, per_class=per_class, epochs=2 if q else epochs, bs=64 if q else bs,
                           seed=args.eval_seed, amp_dtype=amp_dtype, **extra)
        res = {**res, "seconds": round(time.time() - t0, 1)} if isinstance(res, dict) else res
        results[task] = res
        write_json(eval_file, results)
        print(f"{task}: done in {time.time() - t0:.0f}s", flush=True)
    write_json(eval_file, results)
    return results


if __name__ == "__main__":
    main()
