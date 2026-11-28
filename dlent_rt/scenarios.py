"""
Non-stationary scenarios (configs/scenarios.yaml): a change injected into the STREAM at t* (scenario.t_star_hours
after the stream start), after the bids are generated. Nothing else changes: not the cost bases, the requests, the
durations, the prices, the carbon, nor H (Phase 0).

  bids  b -> k b for the arrivals at or after t* (k = scenario.factor): the markup law m = b / c moves from
        LogNormal(mu, sigma) to LogNormal(mu + ln k, sigma)
  alt   the same on alternate periods of scenario.period_hours from t* (k on [t*, t* + P), 1 on the next P, ...)
  load  the arrivals at or after t* x k: k < 1 keeps a random share k of them; k > 1 adds (k - 1) N copies of random
        post-change arrivals, each at a random second of the same hour (ticks kept unique)

Scoring. The realised reward of a job uses phi under the TRUE law of its bid. With a markup factor k_j,
b / (k_j c) follows the pre-change law, so phi_true(b) = phi_job(b, k_j c) under Phase 0's model: one formula for
every scenario (k_j = 1 before t*), the same for every model and benchmark.
"""
from __future__ import annotations

from dataclasses import fields, replace

import numpy as np

from .bid import MyersonModel

SCENARIO_SEED_OFFSET = 3          # load resampling: rng(run.seed + 3)


def t_star_step(cfg) -> int:
    """t* in stream steps (arrival_step = tick - 1, 0 at the stream start)."""
    return int(round(cfg.scenario.t_star_hours * 3600.0 / cfg.time.tick_seconds))


def has_change(cfg) -> bool:
    return cfg.scenario.kind != "none"


def post_change(tick, cfg) -> np.ndarray:
    """True for the arrivals at or after t* (tick is 1-based); all False without a change."""
    if not has_change(cfg):
        return np.zeros(np.shape(tick), bool)
    return np.asarray(tick) - 1 >= t_star_step(cfg)


def markup_factor(tick, cfg) -> np.ndarray:
    """k_j of every arrival: the multiplier of its bid (1 before t*, and for the load scenarios)."""
    sc = cfg.scenario
    tick = np.asarray(tick)
    k = np.ones(tick.shape)
    if sc.kind == "bids":
        k[post_change(tick, cfg)] = sc.factor
    elif sc.kind == "alt":
        h = (tick - 1) * cfg.time.tick_seconds / 3600.0 - sc.t_star_hours
        on = (h >= 0) & (np.floor(h / sc.period_hours) % 2 == 0)
        k[on] = sc.factor
    return k


def _take(S, idx):
    """The StreamData rows idx (every per-job array)."""
    out = {}
    for f in fields(S):
        x = getattr(S, f.name)
        out[f.name] = x[idx] if isinstance(x, np.ndarray) and x.shape[:1] == (S.n,) else x
    out["n"] = int(len(idx))
    return replace(S, **out)


def _resample_load(S, cfg):
    sc = cfg.scenario
    rng = np.random.default_rng(cfg.run.seed + SCENARIO_SEED_OFFSET)
    post = post_change(S.tick, cfg)
    pre_idx, post_idx = np.flatnonzero(~post), np.flatnonzero(post)
    if sc.factor < 1:
        keep = post_idx[rng.random(post_idx.size) < sc.factor]
        return _take(S, np.concatenate([pre_idx, keep]))
    n_extra = int(round((sc.factor - 1) * post_idx.size))
    extra = rng.choice(post_idx, size=n_extra, replace=True)
    hour = int(round(3600.0 / cfg.time.tick_seconds))
    start = ((S.tick[extra] - 1) // hour) * hour
    new_tick = np.maximum(start + rng.integers(0, hour, size=n_extra), t_star_step(cfg)) + 1
    idx = np.concatenate([np.arange(S.n), extra])
    tick = np.concatenate([S.tick, new_tick])
    order = np.lexsort((np.r_[np.zeros(S.n), np.ones(n_extra)], tick))      # originals first at a tie
    T = _take(S, idx[order])
    t = tick[order].astype(np.int64)
    for i in range(1, t.size):                    # at most one arrival per tick: nudge a collision forward
        if t[i] <= t[i - 1]:
            t[i] = t[i - 1] + 1
    return replace(T, tick=t)


def apply_scenario(S, cfg):
    """The stream with the scenario applied (bids: b x k_j; load: resampled). S itself for 'none'."""
    kind = cfg.scenario.kind
    if kind == "none":
        return S
    if kind == "load":
        return _resample_load(S, cfg)
    k = markup_factor(S.tick, cfg)
    v = np.asarray(S.v, float) * k
    phi = MyersonModel.known_markup(cfg.bid.sigma).phi_job(v, k * np.asarray(S.cost_base, float))
    return replace(S, v=v, phi_gen=np.asarray(phi), k=k)


def true_markup(cfg, k: float = 1.0) -> dict:
    """The true markup law after a bid multiplier k (generator: mu0 = -sigma^2 / 2)."""
    s = float(cfg.bid.sigma)
    return dict(mu=-0.5 * s ** 2 + float(np.log(k)), sigma=s)


def scored_job_terms(S, model0, s_C: float, lam):
    """reward.job_terms of every stream job under the TRUE law of its bid: phi_job(b, k_j c) with Phase 0's model."""
    from .reward import job_terms
    c = np.asarray(S.cost_base, float) * (np.ones(S.n) if S.k is None else np.asarray(S.k, float))
    return job_terms(S.v, c, S.duration_hours, S.C_elec, S.C_carbon, model0, s_C, lam)
