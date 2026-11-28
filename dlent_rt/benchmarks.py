"""
Hindsight references (not online policies). All are scored on the same scale as the models (dollars over the
window; type rewards with Phase 0's carbon scale s_C).

FLUID      the fluid LP-RS by type on a window with HINDSIGHT statistics: every arrival of the window, true
           durations, the bid law refitted on the window, Phase 0's grid and types (models.core.reinit
           .build_window_state with hindsight_cfg). The benchmark the theory measures regret against. Not an upper
           bound: it decides on each type's average, an online policy job by job.
FLUID(k)   the same with a k-bin grid (the discretization study).
JOB-FLUID  the same LP with every job as its own type (no discretization): max sum_j R_j x_j subject to
           sum_j A_ij d_j x_j <= c_i x window hours, 0 <= x <= 1.
UB         sum of the positive realised rewards: no capacity limit, so no policy can do better.

With a change at t*, FLUID = FLUID[0, t*) + FLUID[t*, end) (the change is known in hindsight).
Pareto: fluid_objectives (V, Pi, K of FLUID at given weights) and fluid_eps_constraint (max V + Pi s.t. K <= eps).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.optimize import linprog

from .instance import Instance, get_phase0
from .models.core.reinit import build_window_state, hindsight_cfg

# HiGHS with tight tolerances (see lp_oracle: with the defaults it can stop well below the optimum)
_TIGHT = dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10)


def _window_idx(inst: Instance, a_h: float, b_h: float) -> np.ndarray:
    h = inst.hours
    return np.flatnonzero((h >= a_h) & (h < b_h))


def _ticks(inst: Instance, a_h: float, b_h: float) -> int:
    return max(int(round((b_h - a_h) * 3600.0 / inst.cfg.time.tick_seconds)), 1)


def _hindsight(inst: Instance, a_h: float, b_h: float, cfg=None, state0=None):
    cfg = inst.cfg if cfg is None else cfg
    st0 = inst.state0 if state0 is None else state0
    idx = _window_idx(inst, a_h, b_h)
    W = _ticks(inst, a_h, b_h)
    st, dg = build_window_state(inst.S, idx, idx, W, st0, inst.ds, hindsight_cfg(cfg))
    return st, dg, W


def fluid(inst: Instance, a_h: float = 0.0, b_h: float | None = None, k_star: int | None = None) -> dict:
    """FLUID on [a_h, b_h): $ over the window, value per hour and the hindsight tau ($ / machine / h)."""
    b_h = inst.horizon_h if b_h is None else b_h
    st0 = None
    if k_star is not None and k_star != inst.cfg.grid.k_star:
        cfg_k = replace(inst.cfg, grid=replace(inst.cfg.grid, k_star=int(k_star)))
        st0 = get_phase0(cfg_k, inst.ds)
    st, dg, W = _hindsight(inst, a_h, b_h, state0=st0)
    per_tick_h = 3600.0 / inst.cfg.time.tick_seconds
    return dict(value=float(st.lam_star * W), per_hour=float(st.lam_star * per_tick_h),
                tau=(np.asarray(st.tau) * per_tick_h).tolist())


def job_fluid(inst: Instance, a_h: float = 0.0, b_h: float | None = None) -> float:
    b_h = inst.horizon_h if b_h is None else b_h
    idx = _window_idx(inst, a_h, b_h)
    R = inst.J.R[idx]
    keep = R > 0
    if not keep.any():
        return 0.0
    vol = inst.S.A[idx][keep] * inst.S.duration_hours[idx][keep, None]
    share = vol / (np.asarray(inst.ds.capacity, float) * (b_h - a_h))          # rows scaled to O(1)
    res = linprog(-R[keep], A_ub=share.T, b_ub=np.ones(share.shape[1]), bounds=(0, 1), method="highs",
                  options=_TIGHT)
    assert res.status == 0, res.message
    return float(-res.fun)


def upper_bound(inst: Instance, a_h: float = 0.0, b_h: float | None = None) -> float:
    b_h = inst.horizon_h if b_h is None else b_h
    return float(np.maximum(inst.J.R[_window_idx(inst, a_h, b_h)], 0).sum())


def references(inst: Instance) -> dict:
    """FLUID and UB over the run; with a change at t*: FLUID = before + after, and the after parts alone."""
    T = inst.horizon_h
    sc = inst.cfg.scenario
    out = dict(UB=upper_bound(inst))
    if sc.kind == "none":
        f = fluid(inst)
        out.update(FLUID=f["value"], tau_fluid=f["tau"])
    else:
        ts = float(sc.t_star_hours)
        f1, f2 = fluid(inst, 0.0, ts), fluid(inst, ts, T)
        out.update(FLUID=f1["value"] + f2["value"], FLUID_after=f2["value"], UB_after=upper_bound(inst, ts, T),
                   tau_fluid=f1["tau"], tau_fluid_after=f2["tau"])
    return out


# --------------------------------------------------------------------------- Pareto
def _objective_cfg(cfg, lambdas):
    l1, l2, l3 = (float(x) for x in lambdas)
    return replace(cfg, objective=replace(cfg.objective, lambda1=l1, lambda2=l2, lambda3=l3))


def _terms(st, s_C: float):
    return st.v_bar, st.phi_bar - st.C_elec_bar, s_C * st.C_carbon_bar


def fluid_objectives(inst: Instance, lambdas) -> dict:
    """(V, Pi, K) over the run of FLUID when it maximises lambda1 V + lambda2 Pi - lambda3 K (no-change stream)."""
    cfg = _objective_cfg(inst.cfg, lambdas)
    st, dg, W = _hindsight(inst, 0.0, inst.horizon_h, cfg=cfg)
    V, Pi, K = _terms(st, inst.state0.carbon_price)
    w = st.p * dg.x * W
    return dict(V=float((w * V).sum()), Pi=float((w * Pi).sum()), K=float((w * K).sum()))


def fluid_eps_constraint(inst: Instance, eps_K: float) -> dict:
    """max V + Pi  s.t.  K <= eps_K over the run and the capacity rows: the epsilon-constraint front."""
    st, _, W = _hindsight(inst, 0.0, inst.horizon_h)
    V, Pi, K = _terms(st, inst.state0.carbon_price)
    p = st.p
    keep = (p > 0) & ((V + Pi) > 0)
    p, V, Pi, K, v = p[keep], V[keep], Pi[keep], K[keep], st.v[keep]
    c = np.asarray(inst.ds.capacity, float)
    # rows scaled to O(1) (capacity shares, K / eps): the per-tick coefficients are ~1e-6 and would sit inside the
    # solver's feasibility tolerance
    A = np.vstack([(p[:, None] * v / c).T, p * K * W / max(eps_K, 1e-12)])
    res = linprog(-(p * (V + Pi) * W), A_ub=A, b_ub=np.ones(A.shape[0]), bounds=(0, 1), method="highs",
                  options=_TIGHT)
    assert res.status == 0, res.message
    x = res.x
    return dict(V=float((p * V * x).sum() * W), Pi=float((p * Pi * x).sum() * W), K=float((p * K * x).sum() * W),
                mu=float(-res.ineqlin.marginals[-1]) / max(eps_K, 1e-12))
