"""Where datasets and outputs live, set once per server, so the project folder holds only code.

Configure with paths.json next to the code (copy paths.example.json) or with environment
variables, which win over the file; command-line flags (--data-root, --out, ...) win over both.

    paths.json key    variable      meaning
    data_root         TFPP_DATA     your datasets folder, one subfolder per dataset
    out_root          TFPP_OUT      runs/, reports/ and cache/ go here
    cache_dir         TFPP_CACHE    optional: converted datasets (.pt); default <out_root>/cache
    dataset_dirs      -             optional: subfolder names that differ from DEFAULT_DIRS, e.g.
                                    {"cifar10": "cifar/torchvision", "medmnist": "medmnist_plus"}
                      TFPP_PATHS    optional: read this file instead of <project>/paths.json

A dataset is looked up in <data_root>/<subfolder>. When that folder lacks its files but
<data_root> itself has them (the old flat ./data layout), <data_root> is used; otherwise the
subfolder is where a first download goes. Relative output paths in every command resolve under
out_root, so `--eval-roots runs/phase1` means <out_root>/runs/phase1; absolute paths are used as
given. With nothing configured, everything stays where it was: ./data and the current folder.

    python -m tfpp2d.paths      # the resolved roots and where each dataset was found

Pure Python, no torch: the launcher and the analysis scripts import it too.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
DEFAULT_DIRS = {"cifar10": "cifar", "cifar100": "cifar", "svhn": "svhn", "tinyimagenet": "tinyimagenet",
                "medmnist": "medmnist"}
CHECK = "cifar10,tinyimagenet,organamnist64,octmnist64,msb_promise12,msb_fhpsaop,msb_mosmedplus"  # the paper's datasets
# MedSegBench files the loader can fetch itself (Zenodo record 13358372), with the MD5 listed in
# MedSegBench's info.py; any other MedSegBench file has to be put into <data_root>/medsegbench by hand
MEDSEG_URL = "https://zenodo.org/records/13358372/files/{name}?download=1"
MEDSEG_FILES = {
    "promise12_512.npz": "6943b242f5b8d65600fe6486eb71b483",
    "promise12_256.npz": "f5dbdbfe05b80808c4d541a63f64521c",
    "promise12_128.npz": "879618db3641a09fa6bdec6be93e13c5",
    "mosmedplus_512.npz": "15fa5aa86962803e93e6d683dcf329d5",
    "mosmedplus_256.npz": "9a5cc1ee6c714cd64783814df5d6ec63",
    "mosmedplus_128.npz": "537e46abb7623a1c988ef49c32f66d7d",
    "fhpsaop_512.npz": "337d11e705ae507d94fbc8f06bc15ae5",
    "fhpsaop_256.npz": "db6f6aa47f03dd67d2f1d23d2ce7081e",
    "fhpsaop_128.npz": "650747dbd726fb5560ca767af979537c",
}
_CONFIG = None


def _expand(v) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(v))))


def config_path() -> Path:
    return _expand(os.environ["TFPP_PATHS"]) if os.environ.get("TFPP_PATHS") else PROJECT / "paths.json"


def _config() -> dict:
    global _CONFIG
    if _CONFIG is None:
        p = config_path()
        if p.exists():
            try:
                _CONFIG = json.loads(p.read_text())
            except json.JSONDecodeError as e:
                raise SystemExit(f"{p} is not valid JSON ({e}); see paths.example.json") from e
            if not isinstance(_CONFIG, dict):
                raise SystemExit(f"{p} must hold a JSON object; see paths.example.json")
        else:
            _CONFIG = {}
    return _CONFIG


def reload() -> None:
    """Forget the cached paths.json (tests)."""
    global _CONFIG
    _CONFIG = None


# --------------------------------------------------------------------- data
def data_root(cli=None, recorded=None) -> str:
    """The datasets folder: a command-line flag, else TFPP_DATA, else paths.json, else the root a
    run recorded in its config.json, else ./data. The machine's setting beats the recorded one, so
    runs trained before the data moved still find it."""
    for v in (cli, os.environ.get("TFPP_DATA"), _config().get("data_root"), recorded):
        if v:
            return str(_expand(v))
    return "./data"


def layout(name: str):
    """(subfolder key, files or folders whose presence shows the dataset is there)."""
    if name == "cifar10":
        return "cifar10", ["cifar-10-batches-py"]
    if name == "cifar100":
        return "cifar100", ["cifar-100-python"]
    if name == "svhn":
        return "svhn", ["train_32x32.mat"]
    if name in ("tinyimagenet", "tinyimagenet_ref"):
        return "tinyimagenet", ["tiny-imagenet-200.zip", "tiny-imagenet-200"]
    if name.startswith("msb_"):  # msb_promise12 -> medsegbench/promise12_512.npz
        flag, _, size = name[4:].rpartition("_")
        if not (flag and size.isdigit()):
            flag, size = name[4:], "512"
        return "medsegbench", [f"{flag}_{size}.npz"]
    m = re.fullmatch(r"([a-z0-9]+mnist(?:3d)?)(\d+)", name)  # organamnist64 -> organamnist_64.npz
    if m:
        return "medmnist", [f"{m.group(1)}_{m.group(2)}.npz"]
    return None, []


def _has(folder: Path, markers) -> bool:
    return any((folder / m).exists() for m in markers)


def dataset_dir(name: str, root=None) -> Path:
    """The folder a dataset is read from, or first downloaded to."""
    root = Path(data_root(root))
    key, markers = layout(name)
    if key is None:  # synthetic sets need no folder
        return root
    dirs = {**DEFAULT_DIRS, **(_config().get("dataset_dirs") or {})}
    sub = dirs.get(name) or dirs.get(key) or key
    cand = root / _expand(sub)  # an absolute subfolder replaces the root
    if _has(cand, markers) or not _has(root, markers):
        return cand
    return root  # the old flat layout: files straight in the data root


# ------------------------------------------------------------------ outputs
def out_root() -> Path:
    v = os.environ.get("TFPP_OUT") or _config().get("out_root")
    return _expand(v) if v else Path(".")


def out_root_configured() -> bool:
    """Whether TFPP_OUT or the paths file sets the output root (otherwise it is the current folder)."""
    return bool(os.environ.get("TFPP_OUT") or _config().get("out_root"))


def out_path(p):
    """A relative output path resolved under out_root; absolute paths, None and '' pass through."""
    if p is None or p == "":
        return p
    q = _expand(p)
    return q if q.is_absolute() else out_root() / q


def cache_dir() -> Path:
    v = os.environ.get("TFPP_CACHE") or _config().get("cache_dir")
    return _expand(v) if v else out_path("cache")


# --------------------------------------------------------------------- check
def _source(var: str, key: str) -> str:
    if os.environ.get(var):
        return f"from ${var}"
    if _config().get(key):
        return f"from {config_path()}"
    return "default"


def main(argv=None) -> list:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", default=CHECK, help=f"comma-separated datasets to look for (default: {CHECK})")
    args = ap.parse_args(argv)
    cfg = config_path()
    print(f"paths file    {cfg} ({'read' if cfg.exists() else 'none; using variables and defaults'})")
    print(f"data root     {Path(data_root()).resolve()}  ({_source('TFPP_DATA', 'data_root')})")
    print(f"output root   {out_root().resolve()}  ({_source('TFPP_OUT', 'out_root')})")
    src = _source("TFPP_CACHE", "cache_dir")
    print(f"cache         {cache_dir().resolve()}  ({'under the output root' if src == 'default' else src})")
    rows = []
    for name in (n.strip() for n in args.datasets.split(",") if n.strip()):
        d = dataset_dir(name)
        _, markers = layout(name)
        hit = next((m for m in markers if (d / m).exists()), None)
        if hit:
            status = f"found ({hit})"
        elif name.startswith("msb_") and markers[0] not in MEDSEG_FILES:
            status = f"not there yet: put {markers[0]} (from MedSegBench) into this folder"
        elif name.startswith("msb_"):
            status = f"not there yet: the first load downloads {markers[0]} from Zenodo into this folder"
        else:
            status = "not there yet: the first load downloads it into this folder"
        rows.append((name, str(d.resolve()), bool(hit)))
        print(f"  {name:<15} {d.resolve()}  {status}")
    cached = sorted(p.name for p in cache_dir().glob("*.pt")) if cache_dir().exists() else []
    print(f"converted     {', '.join(cached) if cached else 'none yet'}")
    return rows


if __name__ == "__main__":
    main()
