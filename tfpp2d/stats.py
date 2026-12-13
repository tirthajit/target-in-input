"""Statistics shared by the analysis scripts: mean and 95% t-interval over seeds, and changes paired by
seed. Pure Python and NumPy, no torch."""
from __future__ import annotations

import math

import numpy as np

NAN = float("nan")
NAN3 = (NAN, NAN, 0)
# two-sided 95% t quantiles, used when SciPy is not installed
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
        10: 2.228, 15: 2.131, 20: 2.086, 30: 2.042}


def t975(df: int) -> float:
    try:
        from scipy import stats

        return float(stats.t.ppf(0.975, df))
    except Exception:
        if df > 30:
            return 1.96
        return T975.get(df) or T975[min(T975, key=lambda k: abs(k - df))]


def mean_ci(values):
    """(mean, half-width of the 95% t-interval, n). One value: no interval (NaN); none: NaN."""
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return NAN, NAN, 0
    if v.size == 1:
        return float(v[0]), NAN, 1
    return float(v.mean()), t975(v.size - 1) * float(v.std(ddof=1)) / math.sqrt(v.size), int(v.size)


def paired(a: dict, b: dict):
    """Mean and 95% interval of a - b over the seeds both have ({seed: value} each)."""
    shared = sorted(set(a) & set(b))
    return mean_ci([a[s] - b[s] for s in shared]) if shared else NAN3


def significant(m, h) -> bool:
    """Whether a 95% interval excludes zero."""
    return not (math.isnan(m) or math.isnan(h)) and abs(m) > h
