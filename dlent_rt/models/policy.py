"""
The event-driven loop shared by every model, with ONE physical-capacity gate, so models differ only in their
admission rule:

    simulate(stream, occ, policy), for each arrival i in arrival order (tick t):
        policy.before_arrival(i, t)
        occ.release_until(t)            physical releases of the jobs that finished
        want  = policy.want(i, t)       the model's admission wish (oracle, reserve, real thinning)
        fits  = occ.fits(A_i)           physical gate: U + A_i <= c
        admit = want and fits           if admitted: occ.add(i, A_i, t, D_i)
        policy.record(i, t, want, fits, admit)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .core.occupancy import Occupancy


class Policy(Protocol):
    def before_arrival(self, i: int, t: int) -> None: ...
    def want(self, i: int, t: int) -> bool: ...
    def record(self, i: int, t: int, want: bool, fits: bool, admit: bool) -> None: ...


@dataclass
class SimResult:
    admit: np.ndarray            # (n,) bool: admitted
    want: np.ndarray             # (n,) bool: the policy wanted to admit
    phys_reject: np.ndarray      # (n,) bool: wanted but blocked by the physical gate


def simulate(stream, occ: Occupancy, policy: Policy) -> SimResult:
    """Run `policy` over every arrival of `stream` with the physical-capacity gate of `occ`."""
    n = stream.n
    admit, want_a, phys = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)
    for i in range(n):
        t = int(stream.tick[i])
        policy.before_arrival(i, t)
        occ.release_until(t)
        want = bool(policy.want(i, t))
        fits = occ.fits(stream.A[i])
        ok = want and fits
        if ok:
            occ.add(i, stream.A[i], t, int(stream.D[i]))
        policy.record(i, t, want, fits, ok)
        admit[i], want_a[i], phys[i] = ok, want, want and not fits
    return SimResult(admit=admit, want=want_a, phys_reject=phys)
