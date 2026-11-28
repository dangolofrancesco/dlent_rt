import numpy as np

from dlent_rt.benchmarks import fluid, job_fluid, references, upper_bound
from dlent_rt.config import deep_merge, load_config
from dlent_rt.instance import make_instance, run_model
from dlent_rt.models.core.monitor import PhaseMonitor
from dlent_rt.scenarios import post_change


def _cfg(ov, model=None, scenario=None, extra=None):
    return load_config(model=model, scenario=scenario, overrides=deep_merge(ov, extra or {}))


def test_run_models_and_ladder(small_overrides):
    cfg = _cfg(small_overrides)
    inst = make_instance(cfg)
    out = {}
    for m in ["DLENT-RT", "THEO", "A_THIN", "A_ORACLE", "NOLEARN", "GREEDY"]:
        r = run_model(_cfg(small_overrides, model=m), inst)
        T = r.totals
        assert np.isfinite(T["R"]) and T["admitted"] > 0
        assert T["payments"] <= T["V"] + 1e-9                     # IR in total: payments <= value
        out[m] = T["R"]
    assert out["NOLEARN"] == run_model(_cfg(small_overrides, model="NOLEARN"), inst).totals["R"]   # deterministic
    ub, jf, fl = upper_bound(inst), job_fluid(inst), fluid(inst)["value"]
    assert ub >= jf - 1e-6 and jf > 0 and fl > 0
    assert max(out.values()) <= ub + 1e-6


def test_capacity_never_exceeded(small_overrides):
    cfg = _cfg(small_overrides)
    inst = make_instance(cfg)
    from dlent_rt.models.dlent import DLENTModel
    m = DLENTModel(inst.ds, inst.state0, cfg, stream=inst.S)
    m.run()
    S, adm = inst.S, m.admitted
    ev = np.r_[S.tick[adm], S.tick[adm] + S.D[adm]]
    dA = np.r_[S.A[adm], -S.A[adm]]
    o = np.lexsort((np.r_[np.ones(adm.sum()), np.zeros(adm.sum())], ev))   # releases before admissions at a tie
    U = np.cumsum(dA[o], axis=0)
    assert np.all(U <= inst.ds.capacity + 1e-9)


def test_scenarios(small_overrides):
    base = make_instance(_cfg(small_overrides))
    for sc in ["bids x0.5 t*200", "load +50% t*240", "load -60% t*240", "alt t*96"]:
        cfg = _cfg(small_overrides, scenario=sc, extra={"scenario": {"t_star_hours": 30.0, "period_hours": 10.0}})
        inst = make_instance(cfg)
        S = inst.S
        assert np.all(np.diff(S.tick) > 0)
        post = post_change(S.tick, cfg)
        n_post0 = post_change(base.S.tick, cfg).sum()
        if cfg.scenario.kind == "bids":
            assert np.allclose(S.v[post], 0.5 * base.S.v[post]) and np.allclose(S.v[~post], base.S.v[~post])
        if cfg.scenario.kind == "load":
            assert abs(post.sum() / n_post0 - cfg.scenario.factor) < 0.1
        ref = references(inst)
        assert ref["FLUID_after"] > 0 and ref["UB_after"] >= ref["FLUID_after"] * 0.5
        r = run_model(cfg, inst)
        assert "R_after" in r.totals


def test_eps2_margin_formula():
    class M:                       # minimal stand-in for the model
        cfg = load_config()
        c = np.ones(2); a_max = 0.2 * np.ones(2); gamma = 1.0
    st = type("St", (), {"col": staticmethod(lambda x: x), "d_bar": np.ones(3)})()
    mon = PhaseMonitor(M, st, 0, 0.0, 1000, 48.0, 0.0)
    g, L, W, n, s = 0.01, 28.26, 1000, 400, 0.05
    want = (g * g / np.sqrt(W) + 4 * g / np.sqrt(W) + 5 * s * np.sqrt(2 * L / n) + 35 * g * L / (3 * (n - 1))
            + 2 * g * g / np.sqrt(n) + 4 * g / np.sqrt(n))
    assert np.isclose(mon.eps2(n, s), want)
