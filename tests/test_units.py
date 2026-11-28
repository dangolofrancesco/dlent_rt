import numpy as np
import pytest

from dlent_rt.bid import MyersonModel
from dlent_rt.config import load_config, scenario_names
from dlent_rt.grid import build_valuation_grid
from dlent_rt.lp_oracle import solve_lp_rs
from dlent_rt.mechanism import admit_and_pay, threshold_kstar


def test_configs_load():
    cfg = load_config()
    assert cfg.model_name == "DLENT-RT" and cfg.oracle.kind == "live" and cfg.thinning.mode == "virtual"
    assert cfg.tests.L == 28.26 and cfg.tests.test2.fac == 0.999 and cfg.reinit.merge_after == ("timeout",)
    for m in ["THEO", "A_THIN", "A_ORACLE", "NOLEARN", "GREEDY"]:
        load_config(model=m)
    assert load_config(model="THEO").tests.test2.fac == 0.601
    names = scenario_names()
    assert names[0] == "S-none" and len(names) == 17
    for s in names:
        load_config(scenario=s)


def test_unknown_key_raises():
    with pytest.raises(ValueError):
        load_config(overrides={"tests": {"test2": {"facc": 1.0}}})


def test_kstar_upper_set_and_raise():
    m = np.array([[-1.0, -1.0], [-0.5, 0.2], [0.1, 0.3]])
    assert threshold_kstar(m).tolist() == [3, 2]
    with pytest.raises(ValueError):
        threshold_kstar(np.array([[0.5], [-0.1]]))


def test_threshold_payment_truthful_ir():
    grid = build_valuation_grid(np.geomspace(0.01, 1.0, 50), 16)
    kstar, reserve = 6, 0.02
    pays = []
    for b in np.geomspace(0.005, 2.0, 200):
        ok, res_ok, L, pay = admit_and_pay(b, grid, kstar, reserve)
        if ok and res_ok:
            assert 0 < pay <= b + 1e-12            # individually rational
            pays.append(pay)
    assert np.allclose(pays, pays[0])               # the payment does not depend on the bid: truthful


def test_phi_increasing_and_scaling():
    m = MyersonModel(mu=-0.045, sigma=0.3)
    b = np.geomspace(0.2, 5, 100)
    phi = m.phi_job(b, 1.0)
    assert np.all(np.diff(phi) > 0)
    # scoring of a bid multiplier k: phi under the moved law = phi_job(b, k c) = k phi_job(b / k, c)
    k = 0.5
    assert np.allclose(m.phi_job(b, k * 1.3), k * m.phi_job(b / k, 1.3))


def test_lp_rs_small():
    p = np.array([1.0, 1.0])
    r = np.array([2.0, 1.0])
    v = np.array([[1.0], [1.0]])
    res = solve_lp_rs(p, r, v, np.array([1.0]))
    assert np.isclose(res.optimum, 2.0) and np.allclose(res.x, [1, 0])
    assert 1.0 - 1e-9 <= res.tau[0] <= 2.0 + 1e-9          # any dual in [1, 2] is optimal (degenerate)


def test_lp_rs_optimal_with_tiny_coefficients():
    """Per-tick LPs have coefficients ~1e-7; the solution must still match the dual bound."""
    from scipy.optimize import minimize
    rng = np.random.default_rng(0)
    n = 3000
    p = rng.random(n) * 1e-5
    r = rng.lognormal(-3, 1, n) - 0.01
    v = rng.lognormal(0, 1, (n, 2)) * 0.5
    c = (p[:, None] * v).sum(0) * 0.4
    res = solve_lp_rs(p, r, v, c)
    D = lambda t: (p * np.maximum(0, r - v @ np.maximum(t, 0))).sum() + np.maximum(t, 0) @ c
    best = min((minimize(D, t0, method="Nelder-Mead", options=dict(xatol=1e-14, fatol=1e-16, maxiter=40000))
                for t0 in (np.zeros(2), res.tau)), key=lambda m: m.fun)
    assert res.optimum >= best.fun * (1 - 1e-6)
    assert "gap" not in res.status
