"""
LP-RS solver. The type reward is the linear sum of dlent_rt.reward; augmented Chebyshev lives only in
dlent_rt.pareto (offline Pareto fronts).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import highspy

_HIGHS_BANNER_SHOWN = False


def _new_highs() -> highspy.Highs:
    """highspy.Highs() without its banner: HiGHS prints it to the process stdout on the first construction in a
    process, before any option can be set, so that one construction runs with file descriptor 1 on /dev/null."""
    global _HIGHS_BANNER_SHOWN
    if _HIGHS_BANNER_SHOWN:
        return highspy.Highs()
    import os
    import sys
    sys.stdout.flush()
    saved, null = os.dup(1), os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(null, 1)
        h = highspy.Highs()
    finally:
        os.dup2(saved, 1)
        os.close(saved)
        os.close(null)
    _HIGHS_BANNER_SHOWN = True
    return h


# LP-RS
@dataclass
class LPResult:
    optimum: float               # objective value  hat_lambda_*
    x: np.ndarray                # primal admission fractions, (n_support,)
    tau: np.ndarray              # dual shadow prices on capacity, (|I|,)
    support_idx: np.ndarray      # indices (into the type list) that were in support
    status: str


def solve_lp_rs(
    p: np.ndarray,              # type probabilities (n_types,)
    r: np.ndarray,              # type reward r~ per type (n_types,)
    v: np.ndarray,              # expected resource volume (n_types, |I|)
    c: np.ndarray,              # capacity (|I|,)
    presolve: bool = True,
) -> LPResult:
    """
    Solve the fluid LP-RS:

        max_x   sum_j p_j r_j x_j
        s.t.    sum_j p_j v_ij x_j <= c_i   for all i
                0 <= x_j <= 1

    Returns optimum, primal x*, and dual tau* (>= 0) on the capacity rows.
    Only types with p_j > 0 enter the LP (support).
    """
    n_types = len(p)
    n_res = len(c)
    support = np.where(p > 0.0)[0]
    if support.size == 0:
        return LPResult(0.0, np.zeros(0), np.zeros(n_res), support, "empty_support")

    ps = p[support]
    rs = r[support]
    vs = v[support]                                  # (n_support, |I|)
    ns = support.size

    obj = -(ps * rs)                                 # (ns,)
    c = np.asarray(c, float)

    h = _new_highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("presolve", "on" if presolve else "off")
    # Tight tolerances: the per-tick coefficients are tiny (p_j r_j ~ 1e-7), inside HiGHS's default tolerances
    # (1e-7), where it stops early, up to ~10% below the optimum. The duality gap is checked below.
    h.setOptionValue("primal_feasibility_tolerance", 1e-10)
    h.setOptionValue("dual_feasibility_tolerance", 1e-10)
    inf = highspy.kHighsInf

    lp = highspy.HighsLp()
    lp.num_col_ = ns
    lp.num_row_ = n_res
    lp.sense_ = highspy.ObjSense.kMinimize
    lp.col_cost_ = obj
    lp.col_lower_ = np.zeros(ns)
    lp.col_upper_ = np.ones(ns)
    lp.row_lower_ = np.full(n_res, -inf)
    lp.row_upper_ = c

    # constraint matrix a_ij = ps_j v_ij (row i, column j), column-wise (CSC), vectorised
    A = sp.csc_matrix((ps[:, None] * vs).T)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = A.indptr.astype(np.int32)
    lp.a_matrix_.index_ = A.indices.astype(np.int32)
    lp.a_matrix_.value_ = A.data.astype(float)
    lp.a_matrix_.num_col_ = ns
    lp.a_matrix_.num_row_ = n_res

    h.passModel(lp)
    h.run()

    status = h.getModelStatus()
    status_str = h.modelStatusToString(status)
    sol = h.getSolution()

    x = np.array(sol.col_value, dtype=float)
    # dual on rows: highs returns row_dual; sign convention -> take absolute value
    # of the shadow price (capacity constraints are <=, duals are <= 0 in min
    # form; the economic shadow price is non-negative).
    row_dual = np.array(sol.row_dual, dtype=float)
    tau = np.abs(row_dual)

    optimum = float((ps * rs * x).sum())
    # duality check: D(tau) = sum_j p_j max(0, r_j - tau . v_j) + tau . c >= optimum, equal at the optimum
    dual = float((ps * np.maximum(0.0, rs - vs @ tau)).sum() + tau @ c)
    if dual - optimum > 1e-6 * max(abs(dual), 1e-300):
        status_str = f"{status_str} (duality gap {(dual - optimum) / abs(dual):.1e})"

    return LPResult(
        optimum=optimum,
        x=x,
        tau=tau,
        support_idx=support,
        status=status_str,
    )
