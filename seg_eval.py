#!/usr/bin/env python
"""Segmentation evaluation of pretrained encoders on MedSegBench (Phase 3).

    # one finished pretraining run (its config names the dataset)
    python seg_eval.py --run runs/seg_promise12/seg_promise12_erase_s1
    # the random-init floor (seed s's starting weights; fine-tuning it is training from scratch)
    python seg_eval.py --floor random --like runs/seg_promise12/seg_promise12_erase_s1 --seed 1 \
        --out runs/seg_promise12/floor_random_s1

Tasks (--tasks, comma-separated):
    lin      frozen encoder, per-token linear layer on the four tapped depths (100% of the labels)
    ft10     UNETR-lite decoder + encoder fine-tuned on 10% of the training images
    ft100    the same on all training images
Fixed steps and one recipe for every arm, no model selection; tfpp2d/segment.py has the details.
Results go to <run>/seg_eval.json, one key per task, written after each task; tasks already there
are skipped unless --force, so a stopped job resumes.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from tfpp2d.data import load_dataset
from tfpp2d.model import ViTEncoder
from tfpp2d.paths import data_root, out_path
from tfpp2d.segment import train_seg

TASKS = {  # task: (mode, fraction of training images, steps, batch size, learning rate)
    "lin": ("linear", None, 2000, 16, 1e-3),
    "ft10": ("finetune", 0.10, 2000, 16, 5e-4),
    "ft100": ("finetune", None, 4000, 16, 5e-4),
}


def write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="finished pretraining run (config.json and encoder_final.pt)")
    ap.add_argument("--floor", choices=["random"], help="evaluate the random-init floor instead")
    ap.add_argument("--like", help="floor: a run whose config sets architecture and dataset")
    ap.add_argument("--seed", type=int, default=1, help="floor: initialisation seed")
    ap.add_argument("--out", help="floor: output directory")
    ap.add_argument("--dataset", default=None, help="evaluate on another set than the one pretrained on")
    ap.add_argument("--tasks", default="lin,ft10,ft100")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--amp", default="bf16", choices=["bf16", "fp16", "none"])
    ap.add_argument("--eval-seed", type=int, default=0, help="label subset and head seed; keep fixed across arms")
    ap.add_argument("--quick", action="store_true", help="a few steps (smoke tests)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    args.run, args.like, args.out = (str(out_path(p)) if p else p for p in (args.run, args.like, args.out))
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    bad = [t for t in tasks if t not in TASKS]
    if bad:
        raise SystemExit(f"unknown task(s) {bad}; choose from {', '.join(TASKS)}")

    if args.floor:
        if not (args.like and args.out):
            raise SystemExit("--floor needs --like <run dir> and --out <dir>")
        cfg = json.loads((Path(args.like) / "config.json").read_text())
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg = {**cfg, "floor": "random", "seed": args.seed, "out": str(out_dir)}
        (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))
        eval_file, ckpt = out_dir / "seg_eval.json", None
    else:
        if not args.run:
            raise SystemExit("give --run <run dir>, or --floor random with --like and --out")
        run = Path(args.run)
        cfg = json.loads((run / "config.json").read_text())
        eval_file, ckpt = run / "seg_eval.json", run / "encoder_final.pt"
        if not ckpt.exists():
            raise SystemExit(f"{ckpt} not found")

    use_cuda = args.device.startswith("cuda") and torch.cuda.is_available()
    dev = torch.device(args.device if use_cuda else "cpu")
    amp_dtype = None
    if use_cuda and args.amp != "none":
        amp_dtype = torch.bfloat16 if args.amp == "bf16" and torch.cuda.is_bf16_supported() else torch.float16
    dataset = args.dataset or cfg["dataset"]
    data = load_dataset(dataset, data_root(args.data_root, cfg.get("data_root")), dev)
    if not data.get("seg"):
        raise SystemExit(f"{dataset} is not a segmentation set (msb_<flag> or fakeseg)")

    if args.floor:
        torch.manual_seed(args.seed)  # train.py builds the encoder first after this call
    enc = ViTEncoder(img_size=data["xtr"].shape[-1], patch=cfg["patch"], in_ch=data["xtr"].shape[1],
                     dim=cfg.get("dim", 192), depth=cfg.get("depth", 12), heads=cfg.get("attn_heads", 3)).to(dev)
    if ckpt is not None:
        try:
            state = torch.load(ckpt, map_location=dev, weights_only=True)
        except TypeError:
            state = torch.load(ckpt, map_location=dev)
        enc.load_state_dict(state)

    results = json.loads(eval_file.read_text()) if eval_file.exists() else {}
    results.update({"dataset": dataset, "n_seg": int(data["n_seg"]), "eval_seed": args.eval_seed,
                    "checkpoint": "random" if args.floor else "final"})
    for task in tasks:
        if task in results and not args.force:
            print(f"{task}: already done, skipping", flush=True)
            continue
        mode, frac, steps, bs, lr = TASKS[task]
        t0 = time.time()
        res = train_seg(enc, data, mode=mode, frac=frac, steps=10 if args.quick else steps, bs=4 if args.quick else bs,
                        lr=lr, seed=args.eval_seed, amp_dtype=amp_dtype)
        res["seconds"] = round(time.time() - t0, 1)
        results[task] = res
        write_json(eval_file, results)
        print(f"{task}: test Dice {res['test']['dice']:.4f} mIoU {res['test']['miou']:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    write_json(eval_file, results)
    return results


if __name__ == "__main__":
    main()
