"""Pareto fronts in (V up, Pi up, K down): dominance shares and hypervolume."""
from __future__ import annotations

import numpy as np


def _obj(P: np.ndarray) -> np.ndarray:
    """(V, Pi, K) -> all-maximise (V, Pi, -K)."""
    P = np.asarray(P, float)
    return np.column_stack([P[:, 0], P[:, 1], -P[:, 2]])


def dominates(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.all(a >= b) and np.any(a > b))


def front_mask(P: np.ndarray) -> np.ndarray:
    """True for the points of P (rows V, Pi, K) not dominated by another point of P."""
    X = _obj(P)
    n = len(X)
    return np.array([not any(dominates(X[j], X[i]) for j in range(n) if j != i) for i in range(n)])


def dominated_share(PA: np.ndarray, PB: np.ndarray) -> float:
    """Share of B's front points dominated by at least one point of A's front."""
    A = _obj(PA)[front_mask(PA)]
    B = _obj(PB)[front_mask(PB)]
    if len(B) == 0:
        return np.nan
    return float(np.mean([any(dominates(a, b) for a in A) for b in B]))


def hypervolume(P: np.ndarray, ref: np.ndarray) -> float:
    """Exact 3-D hypervolume of the front of P (rows V, Pi, K) above the reference point
    ref = (V_ref, Pi_ref, K_ref) (worst values). Points outside the box are dropped."""
    X = _obj(P)[front_mask(P)]
    r = _obj(np.asarray(ref, float)[None])[0]
    X = X[np.all(X > r, axis=1)]
    if len(X) == 0:
        return 0.0
    # slice along the third objective: sum of 2-D areas between consecutive levels
    zs = np.sort(np.unique(X[:, 2]))[::-1]
    vol, prev = 0.0, None
    levels = list(zs) + [r[2]]
    for k in range(len(zs)):
        z_hi, z_lo = levels[k], levels[k + 1]
        S = X[X[:, 2] >= z_hi][:, :2]
        vol += _area2d(S, r[:2]) * (z_hi - z_lo)
    return float(vol)


def _area2d(S: np.ndarray, r: np.ndarray) -> float:
    S = S[np.argsort(-S[:, 0])]
    area, best_y = 0.0, r[1]
    for k in range(len(S)):
        x, y = S[k]
        x_next = S[k + 1, 0] if k + 1 < len(S) else r[0]
        best_y = max(best_y, y)
        area += (x - x_next) * (best_y - r[1])
    return area
