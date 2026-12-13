"""CSV tables the local restorers write (solvability_probe.py). Pure Python, no torch.

A run on a few settings (--keys) merges its rows into its CSV table instead of replacing it, so new
settings join the rows already there.
"""
from __future__ import annotations

import csv
from pathlib import Path


def _key(row: dict, cols) -> tuple:
    return tuple(str(row.get(c, "")) for c in cols)


def read_rows(path) -> list:
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def merge_rows(path, rows: list, key_cols) -> list:
    """Write `rows` to the CSV at `path`, keeping the rows already there whose key (the values of
    `key_cols`) differs; a re-scored setting replaces its old row. Returns every row written."""
    path = Path(path)
    new = {_key(r, key_cols) for r in rows}
    kept = [r for r in read_rows(path) if _key(r, key_cols) not in new]
    cols = []
    for r in kept + rows:
        cols += [c for c in r if c not in cols]
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, restval="")
        w.writeheader()
        w.writerows(kept + rows)
    tmp.replace(path)
    return kept + rows
