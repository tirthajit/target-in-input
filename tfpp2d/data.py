"""Datasets held entirely on the GPU, plus GPU-side base augmentation.

Every dataset is square uint8 (N, C, H, W) at its native resolution, with H a multiple of 32.
Nothing is resized: load_dataset returns px = H / 32, and train.py scales the token size and every
spatial knob by px, so one setting means the same relative perturbation at every resolution.

    cifar10, cifar100    32 x 32 RGB (torchvision)
    svhn                 32 x 32 RGB (torchvision); no horizontal flips (digits)
    tinyimagenet         64 x 64 RGB, 200 classes, 100,000 training images; tested on the 10,000-image
                         validation split, since the test split has no labels. Read from
                         tiny-imagenet-200.zip or the extracted tiny-imagenet-200/ folder; downloaded
                         once from cs231n.stanford.edu if neither is there
    tinyimagenet_ref     classes 100-199 of tinyimagenet, relabelled 0-99 (a reference set)
    organamnist64, organamnist128
                         MedMNIST+ abdominal CT: axial slices through 11 organs, one channel; no flips,
                         because left and right organs are separate classes; the official test split
                         (other scans than training)
    organcmnist64, organcmnist128
                         the coronal view of the same scans
    pathmnist64          MedMNIST+ colon pathology, 9 classes, RGB; tested on the validation split, since
                         the official test split comes from another clinical centre. Not a Phase 1 set:
                         tissue has no canonical orientation, so rotation and local shuffle lose their meaning
    octmnist64           MedMNIST+ retinal OCT (B-scans), 4 classes (CNV, DME, drusen, normal), one channel,
                         97,477 training images; the official test split (1,000 images, other patients).
                         The retinal layers run across the image, so rotation keeps its meaning (unlike
                         PathMNIST); horizontal flips are allowed (left and right eyes mirror each other)
    fake, fake64g        tiny synthetic sets for the smoke test (32 x 32 RGB; 64 x 64 one-channel, no flips)
    msb_<flag>, msb_<flag>_<size>
                         MedSegBench segmentation sets (Phase 3 segmentation), read from
                         <data root>/medsegbench/<flag>_<size>.npz (size 512 unless named); the files in
                         paths.MEDSEG_FILES are downloaded from Zenodo on first use. Images only for
                         pretraining (ytr/yte are dummies, n_cls 1); the masks come with them as
                         mtr/mva/mte (class ids 0..n_seg-1) with xva, n_seg and seg=True. No flips
                         (left/right anatomy). Grayscale modalities that MedSegBench stores as RGB
                         (MosMedPlus) are kept as one channel. See MEDSEG for the known flags.
    fakeseg              a tiny synthetic segmentation set (64 x 64, one channel, 3 classes) for the smoke test

MedMNIST+ sets need `pip install medmnist` (version 3 or later, for the 64 and 128 sizes).
Where files are read from, downloaded to and cached is set in tfpp2d/paths.py (paths.json): each
dataset lives in its own subfolder of the data root, and the converted tensors (Tiny ImageNet,
MedMNIST+) are cached under the output root's cache/ folder. The data is small enough to live on
the device, so there is no DataLoader and no CPU bottleneck; this is what makes packing 3-4 runs
per card practical.
"""
from __future__ import annotations

import contextlib
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from .paths import MEDSEG_FILES, MEDSEG_URL, cache_dir, data_root, dataset_dir

STATS = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "cifar100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
}
MEDMNIST = {  # name: (flag, class in the medmnist package, image size, horizontal flips allowed, test split)
    "organamnist64": ("organamnist", "OrganAMNIST", 64, False, "test"),
    "organamnist128": ("organamnist", "OrganAMNIST", 128, False, "test"),
    "organcmnist64": ("organcmnist", "OrganCMNIST", 64, False, "test"),
    "organcmnist128": ("organcmnist", "OrganCMNIST", 128, False, "test"),
    "pathmnist64": ("pathmnist", "PathMNIST", 64, True, "val"),
    "octmnist64": ("octmnist", "OCTMNIST", 64, True, "test"),
}
# MedSegBench flags (file <flag>_<size>.npz); the comment gives modality, classes incl. background, images
MEDSEG = {
    "promise12": "prostate MRI, 2, ~1.5k",
    "mosmedplus": "chest CT, COVID-19 findings (MosMedData+), 2, ~2.7k",
    "fhpsaop": "fetal head + pubic symphysis ultrasound, 3, 4k",
    "abdomenus": "abdominal ultrasound, multi-organ, ~900",
    "busi": "breast ultrasound lesions, 2, 647",
    "covidquex": "chest X-ray lungs, 2, ~2.9k",
    "usforkidney": "kidney ultrasound, 2, ~4.6k",
    "ultrasoundnerve": "brachial plexus ultrasound, 2, ~2.3k",
    "kvasir": "polyp endoscopy (RGB), 2, 1k",
    "isic2018": "skin lesion dermoscopy (RGB), 2, ~3.7k",
}
MEDSEG_SIZES = (512, 256, 128)
MEDSEG_RGB = ("kvasir", "isic2018")  # colour images; every other set above is a grayscale modality
MEDSEG_BINARY = ("promise12", "mosmedplus", "busi", "covidquex", "usforkidney", "ultrasoundnerve", "kvasir",
                 "isic2018")  # background + one class
# converted MedSegBench sets are cached as msb_<flag>_<size>_<MEDSEG_CACHE>.pt. v2 (4 December 2026): grayscale
# modalities stored as RGB become one channel, binary masks with stray values are cleaned, and the
# normalisation statistics are stored, so the jobs that share a cache do not each recompute them
MEDSEG_CACHE = "v2"


def medseg_name(name: str):
    """'msb_promise12' -> ('promise12', 512); 'msb_busi_256' -> ('busi', 256); else None."""
    if not name.startswith("msb_"):
        return None
    rest = name[4:]
    flag, _, size = rest.rpartition("_")
    if flag and size.isdigit():
        return flag, int(size)
    return rest, 512


SEG_DATASETS = tuple(f"msb_{f}" for f in MEDSEG) + tuple(f"msb_{f}_{s}" for f in MEDSEG for s in MEDSEG_SIZES[1:])
DATASETS = ("cifar10", "cifar100", "svhn", "tinyimagenet", "tinyimagenet_ref", *MEDMNIST, "fake", "fake64g",
            *SEG_DATASETS, "fakeseg")
TINY_URL = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"
TINY_MD5 = "90528d7ca1a48142e341f4ef8d21d0de"


def fake_images(y: torch.Tensor, g: torch.Generator, size: int = 32, channels: int = 3) -> torch.Tensor:
    """Class-dependent colour + oriented ramp + noise, as uint8 (B, channels, size, size)."""
    B = y.numel()
    base = torch.rand(10, channels, 1, 1, generator=g)
    yy, xx = torch.meshgrid(torch.linspace(0, 1, size), torch.linspace(0, 1, size), indexing="ij")
    angle = y.float() * (math.pi / 5)
    ramp = torch.cos(angle).view(B, 1, 1, 1) * xx + torch.sin(angle).view(B, 1, 1, 1) * yy
    img = 0.5 * base[y] + 0.4 * ramp + 0.1 * torch.rand(B, channels, size, size, generator=g)
    return (img.clamp(0, 1) * 255).to(torch.uint8)


def _stats_np(x) -> tuple:
    """Per-channel mean and std of uint8 images (N, C, H, W) (a NumPy array), in [0, 1] units, from exact
    integer sums over chunks of about 16M values, so the temporaries stay below ~0.3 GB at any image
    size. (The earlier version held float64 copies of the whole training set: about 25 GB at its peak
    for MosMedPlus stored as RGB, in every job at once.)"""
    import numpy as np

    N, C, H, W = x.shape
    step = max(1, (1 << 24) // max(1, C * H * W))
    s, s2 = np.zeros(C, dtype=np.int64), np.zeros(C, dtype=np.int64)
    for i in range(0, N, step):
        v = x[i : i + step].astype(np.int64)
        s += v.sum(axis=(0, 2, 3))
        s2 += (v * v).sum(axis=(0, 2, 3))
    n = float(N * H * W)
    mean = s / (n * 255.0)
    std = np.sqrt(np.maximum(s2 / (n * 255.0 * 255.0) - mean * mean, 1e-12))
    return tuple(float(v) for v in mean), tuple(float(v) for v in std)


def channel_stats(x_uint8: torch.Tensor, chunk: int | None = None):
    """Per-channel mean and std of uint8 images (N, C, H, W), in [0, 1] units (see _stats_np; `chunk` is
    kept for old callers and ignored)."""
    return _stats_np(x_uint8.cpu().numpy())


def _load_cache(path: Path) -> dict:
    try:
        return torch.load(path, weights_only=True)
    except TypeError:  # PyTorch < 1.13
        return torch.load(path)


def _save_cache(obj: dict, path: Path) -> None:
    """Write-then-rename, so another process never reads a half-written cache."""
    tmp = Path(str(path) + f".tmp{os.getpid()}")
    torch.save(obj, tmp)
    tmp.replace(path)


@contextlib.contextmanager
def _prepare_lock(name: str):
    """Several queued jobs can start at once on a fresh server: one downloads and converts while
    the others wait for its cache (POSIX file lock; without one, prepare data with the smoke test first)."""
    cache_dir().mkdir(parents=True, exist_ok=True)
    with open(cache_dir() / f".{name}.lock", "w") as fh:
        try:
            import fcntl

            fcntl.flock(fh, fcntl.LOCK_EX)
        except (ImportError, OSError):
            pass
        yield


# ------------------------------------------------------------------ MedMNIST+
def _medmnist_split(cls, split: str, root: str, size: int):
    """Instantiate a MedMNIST split at `size`. Releases before 3.0 have no size argument and would
    silently give 28 x 28 images, so they are refused."""
    Path(root).mkdir(parents=True, exist_ok=True)
    for kwargs in ({"size": size, "root": root}, {"size": size}):
        try:
            return cls(split=split, download=True, **kwargs)
        except TypeError:
            continue
    raise SystemExit(f"medmnist cannot load {cls.__name__} at {size} x {size}; "
                     "version 3 or later is needed: pip install -U medmnist")


def _medmnist(name: str, folder: Path) -> dict:
    """A MedMNIST+ set read (or downloaded) through the medmnist package from `folder`, converted
    once to uint8 tensors in the cache folder."""
    flag, _, size, _, _ = MEDMNIST[name]
    cache = cache_dir() / f"{flag}_{size}.pt"
    if cache.exists():
        return _load_cache(cache)
    with _prepare_lock(f"{flag}_{size}"):
        if cache.exists():  # another job prepared it while this one waited
            return _load_cache(cache)
        out = _medmnist_build(name, str(folder))
        _save_cache(out, cache)
    return out


def _medmnist_build(name: str, root: str) -> dict:
    flag, class_name, size, _, _ = MEDMNIST[name]
    try:
        import medmnist
        import numpy as np
    except ImportError as e:
        raise SystemExit(f"{name} needs the medmnist package (version 3 or later): pip install medmnist") from e
    cls = getattr(medmnist, class_name)
    out = {}
    for split, tag in (("train", "tr"), ("val", "va"), ("test", "ts")):
        ds = _medmnist_split(cls, split, root, size)
        imgs = np.asarray(ds.imgs)
        if tuple(imgs.shape[1:3]) != (size, size):
            raise SystemExit(f"{flag} {split}: expected {size} x {size} images, got {tuple(imgs.shape[1:3])}; "
                             "upgrade medmnist (pip install -U medmnist)")
        x = torch.from_numpy(imgs)
        x = x.unsqueeze(1) if x.ndim == 3 else x.permute(0, 3, 1, 2)  # grayscale keeps its single channel
        out[f"x{tag}"] = x.contiguous()
        out[f"y{tag}"] = torch.from_numpy(np.asarray(ds.labels)).long().view(-1)
        print(f"{flag} {split}: {tuple(out['x' + tag].shape)}", flush=True)
    return out


# ---------------------------------------------------------------- MedSegBench
def _npz_key(keys, split: str, kind: str):
    """The npz key holding a split's images ('image') or masks ('label'/'mask'), e.g. train_images,
    train_label; None when absent (MedSegBench names vary slightly between sets)."""
    want = ("image", "img") if kind == "image" else ("label", "mask", "seg")
    for k in keys:
        lk = k.lower()
        if lk.startswith(split) and any(w in lk for w in want):
            return k
    return None


def _images_np(a, what: str, gray: bool):
    """MedSegBench images (or masks) -> contiguous uint8 (N, C, H, W), converted a few images at a time,
    so a 512-pixel set never needs a float or int64 copy of itself. Three channels (four: the alpha is
    dropped) become one when they are equal, or always for a grayscale modality (gray=True), by Rec. 601
    luma in integers, which returns equal channels unchanged."""
    import numpy as np

    a = np.asarray(a)
    if a.ndim == 3:
        a = a[:, None]
    elif a.ndim == 4 and a.shape[-1] in (1, 3, 4) and a.shape[1] not in (1, 3, 4):
        a = a.transpose(0, 3, 1, 2)  # a view; each chunk is copied below
    if a.ndim != 4:
        raise SystemExit(f"{what}: unexpected array shape {a.shape}")
    if a.shape[1] == 4:
        a = a[:, :3]
    N, C, H, W = a.shape
    scale = None
    if a.dtype != np.uint8:  # floats in [0, 1] are scaled to 0..255; anything else is clipped to it
        scale = 255.0 if (float(a.max()) if a.size else 0.0) <= 1.0 else 1.0
    step = max(1, (1 << 24) // max(1, C * H * W))

    def u8(i):
        v = a[i : i + step]
        return v if scale is None else (v.astype(np.float64) * scale).clip(0, 255).astype(np.uint8)

    if C == 3:
        diff, equal = 0, True
        for i in range(0, N, step):
            v = u8(i).astype(np.int16)
            d = np.abs(v[:, 0] - v[:, 1]) + np.abs(v[:, 1] - v[:, 2])
            diff += int(d.sum(dtype=np.int64))
            equal = equal and not d.any()
        if equal or gray:
            out = np.empty((N, 1, H, W), dtype=np.uint8)
            for i in range(0, N, step):
                v = u8(i).astype(np.uint32)
                out[i : i + step, 0] = ((299 * v[:, 0] + 587 * v[:, 1] + 114 * v[:, 2] + 500) // 1000).astype(np.uint8)
            if not equal:
                mean_diff = diff / max(1, N * H * W)
                print(f"note: {what}: a grayscale modality stored as 3 channels that are not all equal (mean "
                      f"|R-G| + |G-B| = {mean_diff:.3f} grey levels); converted to one channel"
                      + ("; that is a large difference, so check that these images are really grayscale"
                         if mean_diff > 8 else ""), flush=True)
            return out
    out = np.empty((N, C, H, W), dtype=np.uint8)
    for i in range(0, N, step):
        out[i : i + step] = u8(i)
    return out


def _class_ids(masks: dict, flag: str, what: str):
    """Masks per split (uint8 (N, C, H, W), C = 1, or 3 for colour-coded masks) -> class ids
    (uint8 (N, H, W)) and the mask values they stand for. Each distinct value of the training masks is
    one class, in increasing order, so 0/255, 0/1 and 0/127/255 masks all become 0..K-1 with background
    (the smallest value) as 0; values absent from training become background. In a binary set
    (MEDSEG_BINARY), masks with more than two values (mixed 0/1 and 0/255 coding, or smoothed edges) count
    every value above the background as foreground. Works a few images at a time."""
    import numpy as np

    chans = {m.shape[1] for m in masks.values()}
    if len(chans) != 1 or chans - {1, 3}:
        raise SystemExit(f"{what}: masks with {sorted(chans)} channels; expected 1, or 3 for colour-coded masks")
    tr = masks["tr"]
    step = max(1, (1 << 24) // max(1, tr.shape[1] * tr.shape[2] * tr.shape[3]))
    ids = {}
    if chans == {1}:
        counts = np.zeros(256, dtype=np.int64)
        for i in range(0, tr.shape[0], step):
            counts += np.bincount(tr[i : i + step].reshape(-1), minlength=256)
        values = np.flatnonzero(counts)
        lut, known = np.zeros(256, dtype=np.uint8), np.zeros(256, dtype=bool)
        if flag in MEDSEG_BINARY and values.size > 2:
            shown = ", ".join(f"{v} ({100 * counts[v] / counts.sum():.3g}%)" for v in values[:8])
            print(f"note: {what}: binary masks with {values.size} distinct values: {shown}"
                  f"{', ...' if values.size > 8 else ''}; every value above {values[0]} counts as foreground",
                  flush=True)
            lut[values[0] + 1 :] = 1
            known[:] = True
            values = values[:2]  # the background value and the smallest foreground value
        else:
            if values.size > 64:
                raise SystemExit(f"{what}: {values.size} distinct mask values; expected class masks")
            lut[values] = np.arange(values.size, dtype=np.uint8)
            known[values] = True
        for tag, m in masks.items():
            out, unknown = np.empty((m.shape[0], m.shape[2], m.shape[3]), dtype=np.uint8), 0
            for i in range(0, m.shape[0], step):
                c = m[i : i + step, 0]
                out[i : i + step] = lut[c]
                unknown += int(np.count_nonzero(~known[c]))
            if unknown:
                print(f"note: {flag} {tag}: {unknown} mask pixels carry values absent from training; set to background",
                      flush=True)
            ids[tag] = out
        return ids, values.astype(np.int64)

    def codes(m, i):  # colour-coded masks: one class per colour
        c = m[i : i + step].astype(np.int64)
        return c[:, 0] * 65536 + c[:, 1] * 256 + c[:, 2]

    found = set()
    for i in range(0, tr.shape[0], step):
        found.update(np.unique(codes(tr, i)).tolist())
        if len(found) > 64:
            raise SystemExit(f"{what}: more than 64 distinct mask colours; expected class masks")
    values = np.array(sorted(found), dtype=np.int64)
    for tag, m in masks.items():
        out, unknown = np.empty((m.shape[0], m.shape[2], m.shape[3]), dtype=np.uint8), 0
        for i in range(0, m.shape[0], step):
            c = codes(m, i)
            idx = np.searchsorted(values, c).clip(max=values.size - 1)
            hit = values[idx] == c
            unknown += int(np.count_nonzero(~hit))
            out[i : i + step] = np.where(hit, idx, 0).astype(np.uint8)
        if unknown:
            print(f"note: {flag} {tag}: {unknown} mask pixels carry values absent from training; set to background",
                  flush=True)
        ids[tag] = out
    return ids, values


def _medseg_download(path: Path) -> None:
    """Fetch one of the MedSegBench files in paths.MEDSEG_FILES from Zenodo and check its MD5."""
    import urllib.request

    md5 = MEDSEG_FILES.get(path.name)
    if md5 is None:
        raise SystemExit(f"{path} not found. Download {path.name} from MedSegBench (https://zenodo.org/records/13358372, "
                         f"or `pip install medsegbench` and load it with size={path.stem.rsplit('_', 1)[-1]}) "
                         f"and put it in {path.parent}")
    url = MEDSEG_URL.format(name=path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = Path(str(path) + ".part")
    print(f"{path.name} is not in {path.parent}; downloading {url} ...", flush=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (tfpp2d)"})
        with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
            total, done, shown = int(r.headers.get("Content-Length") or 0), 0, -1
            for block in iter(lambda: r.read(1 << 22), b""):
                f.write(block)
                done += len(block)
                if total and 10 * done // total > shown:
                    shown = 10 * done // total
                    print(f"  {10 * shown}% of {total / 1e9:.2f} GB", flush=True)
    except Exception as e:  # no internet, a proxy, or the record moved
        part.unlink(missing_ok=True)
        raise SystemExit(f"could not download {url} ({e}). Fetch it on a machine with internet access, e.g. "
                         f"wget -O {path} '{url}', and check: md5sum {path} (expect {md5})") from e
    got = _md5(part)
    if got != md5:
        part.unlink(missing_ok=True)
        raise SystemExit(f"the download of {url} has MD5 {got}, not {md5}, so it is incomplete and was deleted; "
                         "run the same command again")
    part.replace(path)
    print(f"  saved {path} (MD5 checked)", flush=True)


def _medseg_build(path: Path, flag: str) -> dict:
    import numpy as np

    if not path.exists():
        _medseg_download(path)
    elif path.name in MEDSEG_FILES and _md5(path) != MEDSEG_FILES[path.name]:
        print(f"note: {path} does not have the MD5 that MedSegBench lists ({MEDSEG_FILES[path.name]}); if loading "
              f"fails, delete it and run again to download a fresh copy", flush=True)
    z = np.load(path, allow_pickle=False)
    keys = list(z.keys())
    xs, masks = {}, {}
    for split, tag in (("train", "tr"), ("val", "va"), ("test", "ts")):
        ki, kl = _npz_key(keys, split, "image"), _npz_key(keys, split, "label")
        if ki is None or kl is None:
            if split == "val":
                continue
            raise SystemExit(f"{path}: no {split} images/labels among the keys {keys}")
        xs[tag] = _images_np(z[ki], f"{path.name}:{ki}", gray=flag not in MEDSEG_RGB)
        masks[tag] = _images_np(z[kl], f"{path.name}:{kl}", gray=False)
        if xs[tag].shape[-2:] != masks[tag].shape[-2:]:
            raise SystemExit(f"{path}: images and masks of split {tag} differ in size")
        print(f"{flag} {split}: images {xs[tag].shape}, masks {masks[tag].shape}", flush=True)
    ids, values = _class_ids(masks, flag, path.name)
    mean, std = _stats_np(xs["tr"])
    out = {f"x{t}": torch.from_numpy(v) for t, v in xs.items()}
    out.update({f"m{t}": torch.from_numpy(v) for t, v in ids.items()})
    out["values"] = torch.from_numpy(values)
    out["mean"], out["std"] = torch.tensor(mean, dtype=torch.float64), torch.tensor(std, dtype=torch.float64)
    print(f"{flag}: {xs['tr'].shape[1]} channel(s), {len(values)} classes incl. background, "
          f"mean {[round(v, 4) for v in mean]}, std {[round(v, 4) for v in std]}", flush=True)
    return out


def _medseg(name: str, folder: Path) -> dict:
    flag, size = medseg_name(name)
    key = f"msb_{flag}_{size}_{MEDSEG_CACHE}"
    cache = cache_dir() / f"{key}.pt"
    if cache.exists():
        return _load_cache(cache)
    with _prepare_lock(key):
        if cache.exists():  # another job prepared it while this one waited
            return _load_cache(cache)
        out = _medseg_build(folder / f"{flag}_{size}.npz", flag)
        _save_cache(out, cache)
    return out


def fake_seg(n: int, g: torch.Generator, size: int = 64):
    """Blobs on a ramp: class 1 = bright discs, class 2 = dark squares; uint8 (n, 1, size, size) + masks."""
    yy, xx = torch.meshgrid(torch.arange(size).float(), torch.arange(size).float(), indexing="ij")
    x = torch.empty(n, 1, size, size)
    m = torch.zeros(n, size, size, dtype=torch.uint8)
    for i in range(n):
        img = 0.3 + 0.2 * (xx / size) + 0.05 * torch.rand(size, size, generator=g)
        cy, cx, r = (torch.rand(3, generator=g) * torch.tensor([size * 0.6, size * 0.6, size * 0.12])
                     + torch.tensor([size * 0.2, size * 0.2, size * 0.08]))
        disc = (yy - cy) ** 2 + (xx - cx) ** 2 < r * r
        sy, sx = (torch.rand(2, generator=g) * size * 0.7).long()
        sq = torch.zeros(size, size, dtype=torch.bool)
        sq[sy : sy + size // 6, sx : sx + size // 6] = True
        img[disc], img[sq] = 0.9, 0.05
        m[i][disc], m[i][sq] = 1, 2
        x[i, 0] = img
    return (x.clamp(0, 1) * 255).to(torch.uint8), m


# --------------------------------------------------------------- Tiny ImageNet
def _md5(path: Path, chunk: int = 1 << 20) -> str:
    import hashlib

    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


class _Folder:
    """The extracted tiny-imagenet-200/ folder behind the two ZipFile methods the reader uses."""

    def __init__(self, base: Path):
        self.base = base

    def read(self, member: str) -> bytes:
        return (self.base / member).read_bytes()

    def namelist(self) -> list:
        return [p.relative_to(self.base).as_posix() for p in (self.base / "tiny-imagenet-200").rglob("*") if p.is_file()]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _tinyimagenet(folder: Path) -> dict:
    """Tiny ImageNet decoded from the official zip or its extracted folder, cached as uint8 tensors."""
    cache = cache_dir() / "tinyimagenet_64.pt"
    if cache.exists():
        return _load_cache(cache)
    with _prepare_lock("tinyimagenet_64"):
        if cache.exists():  # another job prepared it while this one waited
            return _load_cache(cache)
        out = _tinyimagenet_build(Path(folder))
        _save_cache(out, cache)
    return out


def _tinyimagenet_build(folder: Path) -> dict:
    import io
    import zipfile

    import numpy as np
    from PIL import Image

    zpath = folder / "tiny-imagenet-200.zip"
    if (folder / "tiny-imagenet-200" / "wnids.txt").exists() and not zpath.exists():
        print(f"reading the extracted Tiny ImageNet in {folder / 'tiny-imagenet-200'}", flush=True)
        source = _Folder(folder)
    else:
        if not zpath.exists():
            import urllib.request

            folder.mkdir(parents=True, exist_ok=True)
            print(f"downloading {TINY_URL} (about 240 MB) to {folder} ...", flush=True)
            part = Path(str(zpath) + ".part")
            try:
                urllib.request.urlretrieve(TINY_URL, part)
            except Exception as e:  # no internet, a proxy, or the host moved
                raise SystemExit(f"could not download Tiny ImageNet ({e}). Fetch {TINY_URL} on a machine with "
                                 f"internet access and put it at {zpath}") from e
            part.replace(zpath)
        if _md5(zpath) != TINY_MD5:
            print(f"note: {zpath} does not have the usual MD5 ({TINY_MD5}); checking its contents instead",
                  flush=True)
        source = zipfile.ZipFile(zpath)
    with source as z:
        wnids = sorted(z.read("tiny-imagenet-200/wnids.txt").decode().split())
        cls = {w: i for i, w in enumerate(wnids)}

        def decode(member: str):
            with Image.open(io.BytesIO(z.read(member))) as im:
                return np.asarray(im.convert("RGB"), dtype=np.uint8)  # a few images are grayscale

        train = sorted(m for m in z.namelist() if m.startswith("tiny-imagenet-200/train/") and m.endswith(".JPEG"))
        ann = [line.split() for line in z.read("tiny-imagenet-200/val/val_annotations.txt").decode().splitlines()
               if line.strip()]
        val = [(f"tiny-imagenet-200/val/images/{a[0]}", cls[a[1]]) for a in ann]
        if len(wnids) != 200 or len(train) != 100000 or len(val) != 10000:
            where = zpath if isinstance(z, zipfile.ZipFile) else folder / "tiny-imagenet-200"
            raise SystemExit(f"{where} looks incomplete ({len(wnids)} classes, {len(train)} training and "
                             f"{len(val)} validation images); replace it with a complete copy")
        print(f"decoding {len(train)} training and {len(val)} validation images ...", flush=True)
        xtr = np.stack([decode(m) for m in train])
        ytr = [cls[m.split("/")[2]] for m in train]
        xva = np.stack([decode(m) for m, _ in val])
    return {"xtr": torch.from_numpy(xtr).permute(0, 3, 1, 2).contiguous(), "ytr": torch.tensor(ytr),
            "xte": torch.from_numpy(xva).permute(0, 3, 1, 2).contiguous(), "yte": torch.tensor([c for _, c in val])}


def _class_range(d: dict, lo: int, hi: int) -> dict:
    """The images of classes lo..hi-1, relabelled from 0."""
    out = {}
    for xk, yk in (("xtr", "ytr"), ("xte", "yte")):
        keep = (d[yk] >= lo) & (d[yk] < hi)
        out[xk], out[yk] = d[xk][keep], d[yk][keep] - lo
    return out


# ------------------------------------------------------------------ loading
def load_dataset(name: str, root: str | None = None, device="cpu") -> dict:
    """Returns uint8 images (N, C, H, W) and labels on `device`, normalisation stats, n_cls, whether
    horizontal flips are a valid augmentation, the image size and px = size / 32. `root` is the data
    root (default: tfpp2d/paths.py); each dataset is read from its own subfolder of it."""
    flip, mean, std, seg = True, None, None, None
    folder = dataset_dir(name, data_root(root))
    if name in ("cifar10", "cifar100"):
        import torchvision

        cls = torchvision.datasets.CIFAR10 if name == "cifar10" else torchvision.datasets.CIFAR100
        tr = cls(str(folder), train=True, download=True)
        te = cls(str(folder), train=False, download=True)

        def to_tensor(ds):
            return torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous()

        xtr, xte = to_tensor(tr), to_tensor(te)
        ytr, yte = torch.tensor(tr.targets), torch.tensor(te.targets)
        mean, std = STATS[name]
        n_cls = 10 if name == "cifar10" else 100
    elif name == "svhn":
        import torchvision

        tr = torchvision.datasets.SVHN(str(folder), split="train", download=True)
        te = torchvision.datasets.SVHN(str(folder), split="test", download=True)
        xtr, xte = torch.from_numpy(tr.data).contiguous(), torch.from_numpy(te.data).contiguous()
        ytr, yte = torch.from_numpy(tr.labels).long(), torch.from_numpy(te.labels).long()
        n_cls, flip = 10, False
    elif name in ("tinyimagenet", "tinyimagenet_ref"):
        d = _tinyimagenet(folder)
        if name == "tinyimagenet_ref":
            d = _class_range(d, 100, 200)
        xtr, ytr, xte, yte = d["xtr"], d["ytr"], d["xte"], d["yte"]
        n_cls = 200 if name == "tinyimagenet" else 100
    elif name in MEDMNIST:
        _, _, _, flip, test_split = MEDMNIST[name]
        d = _medmnist(name, folder)
        xtr, ytr = d["xtr"], d["ytr"]
        xte, yte = (d["xts"], d["yts"]) if test_split == "test" else (d["xva"], d["yva"])
        n_cls = int(ytr.max()) + 1
    elif name in ("fake", "fake64g"):
        g = torch.Generator().manual_seed(0)
        ytr = torch.randint(0, 10, (1024,), generator=g)
        yte = torch.randint(0, 10, (256,), generator=g)
        size, channels = (32, 3) if name == "fake" else (64, 1)
        xtr, xte = fake_images(ytr, g, size, channels), fake_images(yte, g, size, channels)
        n_cls = 10
        if name == "fake":
            mean, std = (0.5, 0.5, 0.5), (0.25, 0.25, 0.25)
        else:
            flip = False
    elif medseg_name(name) or name == "fakeseg":
        if name == "fakeseg":
            g = torch.Generator().manual_seed(0)
            d = {}
            for tag, n in (("tr", 96), ("va", 16), ("ts", 32)):
                d[f"x{tag}"], d[f"m{tag}"] = fake_seg(n, g)
        else:
            d = _medseg(name, folder)
            if "mean" in d:  # stored with the cache, so the jobs sharing it do not each recompute them
                mean, std = tuple(d["mean"].tolist()), tuple(d["std"].tolist())
        seg = {"mtr": d["mtr"], "mte": d["mts"], "xva": d.get("xva"), "mva": d.get("mva"),
               "n_seg": int(max(int(d[k].max()) for k in ("mtr", "mts"))) + 1}
        xtr, xte = d["xtr"], d["xts"]
        ytr, yte = torch.zeros(xtr.shape[0], dtype=torch.long), torch.zeros(xte.shape[0], dtype=torch.long)
        n_cls, flip = 1, False
    else:
        raise ValueError(f"unknown dataset {name!r}; choose from {', '.join(DATASETS)}")
    if mean is None:
        mean, std = channel_stats(xtr)
    H = xtr.shape[-1]
    if xtr.shape[-2] != H or H % 32:
        raise ValueError(f"{name}: images must be square with a side that is a multiple of 32, got {tuple(xtr.shape[1:])}")

    def stat(v):
        return torch.tensor(v, dtype=torch.float32, device=device).view(1, -1, 1, 1)

    out = {
        "xtr": xtr.to(device),
        "ytr": ytr.long().to(device),
        "xte": xte.to(device),
        "yte": yte.long().to(device),
        "mean": stat(mean),
        "std": stat(std),
        "n_cls": n_cls,
        "flip": flip,
        "name": name,
        "size": H,
        "px": H // 32,
    }
    if seg is not None:  # segmentation sets: masks and the validation split ride along
        out.update({k: (v.to(device) if torch.is_tensor(v) else v) for k, v in seg.items()})
        out["seg"] = True
    return out


def augment(x_uint8: torch.Tensor, gen: torch.Generator, pad: int | None = None, flip: bool = True) -> torch.Tensor:
    """Standard CIFAR augmentation on the GPU, scaled with the image: reflect-pad by H / 8 pixels
    (4 at 32 x 32) and random-crop back, then a horizontal flip. Returns float images in [0, 1]."""
    x = x_uint8.float() / 255.0
    B, C, H, W = x.shape
    dev = x.device
    if pad is None:
        pad = H // 8
    if pad:
        xp = F.pad(x, (pad, pad, pad, pad), mode="reflect")
        oy = torch.randint(0, 2 * pad + 1, (B,), generator=gen, device=gen.device).to(dev)
        ox = torch.randint(0, 2 * pad + 1, (B,), generator=gen, device=gen.device).to(dev)
        rows = oy[:, None] + torch.arange(H, device=dev)[None, :]  # (B, H)
        cols = ox[:, None] + torch.arange(W, device=dev)[None, :]  # (B, W)
        bidx = torch.arange(B, device=dev)[:, None, None]
        x = xp.permute(0, 2, 3, 1)[bidx, rows[:, :, None], cols[:, None, :]].permute(0, 3, 1, 2)
    if flip:
        f = torch.rand(B, generator=gen, device=gen.device).to(dev) < 0.5
        x = torch.where(f.view(B, 1, 1, 1), x.flip(3), x)
    return x.contiguous()


def normalize(x: torch.Tensor, data: dict) -> torch.Tensor:
    return (x - data["mean"]) / data["std"]
