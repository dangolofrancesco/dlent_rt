"""Statistics used in every table.

* "mean +- sd": mean over seeds and the standard deviation over seeds (ddof = 1):
  how much a single run varies from seed to seed.
* paired difference: d_s = X(model, s) - X(base, s) on the same seed (same arrivals,
  same bids, so the common noise cancels); mean with a 95% Student-t interval,
  n - 1 degrees of freedom. An interval without 0 = significant at 5%.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def mean_sd(x) -> tuple[float, float]:
    x = np.asarray(x, float)
    return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else 0.0


def paired(df: pd.DataFrame, metric: str, model: str, base: str = "DLENT-RT",
           by: str = "seed") -> dict:
    a = df[df.model == model].set_index(by)[metric]
    b = df[df.model == base].set_index(by)[metric]
    d = (a - b).dropna().to_numpy(float)
    n = len(d)
    if n < 2:
        return dict(mean=float(d.mean()) if n else np.nan, lo=np.nan, hi=np.nan, p=np.nan, n=n)
    se = d.std(ddof=1) / np.sqrt(n)
    tq = stats.t.ppf(0.975, n - 1)
    p = float(2 * stats.t.sf(abs(d.mean() / se), n - 1)) if se > 0 else 0.0
    return dict(mean=float(d.mean()), lo=float(d.mean() - tq * se), hi=float(d.mean() + tq * se),
                p=p, n=n, above=int((d > 0).sum()))


def fmt_money(x: float) -> str:
    return f"{x:,.1f}".replace("-", "−")


def fmt_pm(x, digits: int = 1) -> str:
    m, s = mean_sd(x)
    return f"{m:,.{digits}f} ± {s:,.{digits}f}"


def fmt_interval(r: dict) -> str:
    if not np.isfinite(r["lo"]):
        return f"{r['mean']:+,.1f}".replace("-", "\u2212")
    s = f"{r['mean']:+,.1f} [{r['lo']:+,.1f}, {r['hi']:+,.1f}]"
    return s.replace("-", "−")
