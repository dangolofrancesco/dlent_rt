"""
DLENT-RT, the online model of the thesis (and, by configuration, every model it is compared with).

Per arrival j at tick t (shared loop dlent_rt.models.policy.simulate):
  1. ORACLE. The bin k of the hourly bid b_j and the column (priority, hardware profile) give the type. The margin of
     every bin of the column is
        live   r~_k - tau . v_k with the job's OWN electricity and carbon cost, estimated at arrival from its power,
               the column's estimated duration and the price / carbon intensity of now (never the true duration)
        frozen r~_k - tau . v_k with the type averages (the paper's Lemma 1)
     k* = the lowest bin with margin > 0 (the margin increases with the bin: an upper set).
  2. MECHANISM. Reserve r_j = P_j x price(t). Wanted iff bin(b_j) >= k* and b_j >= r_j; hourly payment
     max(L_{k*}, r_j) <= b_j: a threshold price, so truthful and individually rational.
  3. THINNING. real: a wanted job is kept with probability p (THEO, A_THIN). virtual (DLENT-RT): the policy is not
     thinned; the coin only decides which wanted jobs Test 1 counts. none: no coin.
  4. PHYSICAL GATE: admitted iff the job fits in the free capacity now (simulate).
  5. TESTS (models.core.monitor), per arrival: Test 1, Test 2, Test 3, timeout. A failure ends the phase after the
     arrival; ReInit (models.core.reinit.build_window_state) re-estimates the statistics on the test's window and
     solves the LP-RS for new shadow prices tau.

learning.enabled = false: Phase 0's state for the whole run (NOLEARN); policy.tau_zero: tau = 0 (GREEDY);
policy.tau_schedule: tau installed at given hours (the HINDSIGHT-tau diagnostic of the full trace).

Realised results (reward, V, Pi, K) use the job's true duration, the price and carbon of its arrival hour, phi under
the true law of its bid (dlent_rt.scenarios.scored_job_terms) and Phase 0's carbon scale s_C: one scale for every
model and benchmark.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

from ..mechanism import admit_and_pay, reserve_price, threshold_kstar
from ..phase0 import PhaseState, assign_type_ids, column_ids
from ..scenarios import has_change, post_change, scored_job_terms
from .core.monitor import Fire, PhaseMonitor
from .core.occupancy import Occupancy
from .core.reinit import build_window_state
from .core.stream import StreamData, build_stream
from .policy import simulate


@dataclass
class RunResult:
    model: str
    seed: int
    scenario: dict
    totals: dict                                  # R, V, Pi, K, admissions, phase ends (and *_after with a change)
    hourly: dict                                  # per hour: reward, V, Pi, K, admitted, wanted, gate_rej, tau
    phases: list = field(default_factory=list)    # one dict per phase


class DLENTModel:
    def __init__(self, ds, state0: PhaseState, cfg, stream: Optional[StreamData] = None):
        self.ds, self.state0, self.cfg = ds, state0, cfg
        self.S = build_stream(ds, cfg) if stream is None else stream
        S = self.S
        self.h_tick = cfg.time.tick_seconds / 3600.0
        self.hours = (np.asarray(S.tick, float) - 1) * self.h_tick
        self.horizon_h = max(float(ds.T), float(S.tick[-1])) * self.h_tick
        self.c = np.asarray(ds.capacity, float)
        self.a_max = np.asarray(ds.limit_report.quota, float)          # Q = 0.2 c: Test 1's threshold c - Q
        ts, grid = state0.type_space, state0.grid
        self.k_bin = grid.assign(S.v)                                   # grid and types are fixed from Phase 0
        self.tid = assign_type_ids(ts, self.k_bin, S.priority, S.hw_idx)
        self.col = column_ids(ts, S.priority, S.hw_idx)
        self.qi = np.searchsorted(ts.priorities, S.priority)
        self._shape = (ts.k_star, len(ts.priorities), ts.n_hw)
        self.coins = np.random.default_rng(cfg.run.seed + cfg.online.thinning_seed_offset).random(S.n)
        self.lam = (cfg.objective.lambda1, cfg.objective.lambda2, cfg.objective.lambda3)
        self.s_C = float(state0.carbon_price)
        self.r_unit = float(state0.r_max)                               # Tests 2-3 reward unit (gamma = 1)
        self.gamma = 1.0
        self.J = scored_job_terms(S, state0.myerson, self.s_C, cfg.objective)
        self.live = cfg.oracle.kind == "live"
        self.learn = bool(cfg.learning.enabled)
        self.tau_per_h = 3600.0 / cfg.time.tick_seconds                 # tau [$ / machine / tick] -> [$ / machine / h]
        self.schedule = sorted(cfg.policy.tau_schedule or [], key=lambda x: x[0])

    # ------------------------------------------------------------------ phases
    def _install(self, state: PhaseState, tau: Optional[np.ndarray] = None):
        if self.cfg.policy.tau_zero:
            tau = np.zeros_like(state.tau)
        self.st = state if tau is None else replace(state, tau=np.asarray(tau, float))
        st = self.st
        self.margin = (st.r_tilde - st.v @ st.tau).reshape(self._shape)
        self.k_star = threshold_kstar(self.margin)
        self.dq_h = st.col(st.d_bar).reshape(self._shape[1:]) * self.h_tick

    def _new_phase(self, state, i0, t0_h, W_prev, timeout_h, prev_def):
        self._install(state)
        self.i0, self.t0_h = i0, t0_h
        self.mon = (PhaseMonitor(self, self.st, i0, t0_h, W_prev, timeout_h, prev_def) if self.learn else None)

    def _end_phase(self, fire: Fire):
        i, t_h = fire.i, fire.t_h
        a = max(int(np.searchsorted(self.hours, fire.window_start_h, side="left")), self.i0)
        a = min(a, i)
        idx = np.arange(a, i + 1)
        W_ticks = max(int(round((t_h - self.hours[a]) / self.h_tick)) + 1, 1)
        new, dg = build_window_state(self.S, idx, idx[self.admitted[a:i + 1]], W_ticks, self.st, self.ds, self.cfg,
                                     reason=fire.reason)
        self.phases.append(self._phase_record(i + 1, t_h, fire.reason, fire.window_start_h, fire.detail,
                                              merged=dg.stats_merged, next_tau=dg.tau))
        W_prev = i + 1 - self.i0
        timeout_h = 2.0 * max(t_h - self.t0_h, 1.0)
        self._new_phase(new, i + 1, t_h, W_prev, timeout_h, self.mon.mean_hour_deficit)

    def _phase_record(self, i_end, t_end_h, reason, window_start_h, detail, merged=False, next_tau=None):
        st = self.st
        return dict(start=float(self.t0_h), end=float(t_end_h), reason=reason, window_start=float(window_start_h),
                    n_arrivals=int(i_end - self.i0), n_admitted=int(self.admitted[self.i0:i_end].sum()),
                    tau=(st.tau * self.tau_per_h).tolist(), mu=float(st.myerson.mu), sigma=float(st.myerson.sigma),
                    max_ratio_test2=float(self.mon.max_ratio2) if self.mon is not None else np.nan,
                    stats_merged=bool(merged), detail=detail)

    # ------------------------------------------------------------------ policy hooks
    def before_arrival(self, i: int, t: int) -> None:
        while self._sched_i < len(self.schedule) and self.hours[i] >= self.schedule[self._sched_i][0]:
            self._install(self.st, np.asarray(self.schedule[self._sched_i][1], float) / self.tau_per_h)
            self._sched_i += 1

    def _live_margin(self, i: int) -> np.ndarray:
        """The margin of every bid bin of the job's column with its own costs estimated at arrival."""
        st, S = self.st, self.S
        K, Q, A = self._shape
        qi, hw = int(self.qi[i]), int(S.hw_idx[i])
        ids = (np.arange(K) * Q + qi) * A + hw
        E = float(S.power_kw[i]) * float(self.dq_h[qi, hw])            # estimated energy [kWh]
        l1, l2, l3 = self.lam
        r = (st.r_tilde[ids] - l2 * (E * float(S.price[i]) - st.C_elec_bar[ids])
             - l3 * self.s_C * (E * float(S.ci[i]) - st.C_carbon_bar[ids]))
        return r - st.v[ids] @ st.tau

    def want(self, i: int, t: int) -> bool:
        S = self.S
        kstar = int(threshold_kstar(self._live_margin(i))) if self.live else int(self.k_star[self.qi[i], S.hw_idx[i]])
        reserve = float(reserve_price(S.power_kw[i], S.price[i]))
        bin_ok, res_ok, _, pay = admit_and_pay(S.v[i], self.st.grid, kstar, reserve)
        self._pay = pay
        want = bin_ok and res_ok
        self._wanted = want
        if want and self.cfg.thinning.mode == "real":
            return bool(self.coins[i] < self.cfg.thinning.p)
        return want

    def record(self, i: int, t: int, want: bool, fits: bool, admit: bool) -> None:
        h = min(int(self.hours[i]), self.nh - 1)
        hr = self.hr
        hr["arrivals"][h] += 1
        hr["wanted"][h] += self._wanted
        hr["gate_rej"][h] += want and not fits
        hr["tau"][h] = self.st.tau * self.tau_per_h
        if admit:
            self.admitted[i] = True
            self.pay[i] = self._pay * float(self.S.duration_hours[i])
            J = self.J
            hr["reward"][h] += J.R[i]; hr["V"][h] += J.cv[i]; hr["Pi"][h] += J.profit[i]; hr["K"][h] += J.carbon_usd[i]
            hr["admitted"][h] += 1
        if self.mon is not None:
            fire = self.mon.step(i, float(self.hours[i]), self._wanted, admit, float(self.coins[i]))
            if fire is not None:
                self._end_phase(fire)

    # ------------------------------------------------------------------ run
    def run(self) -> RunResult:
        S, cfg = self.S, self.cfg
        self.nh = int(np.ceil(self.horizon_h))
        self.hr = {k: np.zeros(self.nh) for k in ("reward", "V", "Pi", "K", "admitted", "wanted", "gate_rej",
                                                    "arrivals")}
        self.hr["tau"] = np.zeros((self.nh, self.c.size))
        self.admitted = np.zeros(S.n, bool)
        self.pay = np.zeros(S.n)
        self.phases: list = []
        self._sched_i = 0
        self._new_phase(self.state0, 0, 0.0, self.ds.H.n, cfg.tests.timeout.first_hours, 0.0)
        occ = Occupancy(self.c, record=False)
        sim = simulate(S, occ, self)
        self.phases.append(self._phase_record(S.n, self.horizon_h, "end", self.t0_h, {}))
        return RunResult(model=cfg.model_name, seed=cfg.run.seed, scenario=_scenario_dict(cfg),
                         totals=self._totals(sim), hourly={k: v.tolist() for k, v in self.hr.items()},
                         phases=self.phases)

    def _totals(self, sim) -> dict:
        J, adm, S = self.J, self.admitted, self.S
        out = dict(R=float(J.R[adm].sum()), V=float(J.cv[adm].sum()), Pi=float(J.profit[adm].sum()),
                   K=float(J.carbon_usd[adm].sum()), carbon_kg=float(J.carbon_kg[adm].sum()),
                   payments=float(self.pay[adm].sum()), admitted=int(adm.sum()), arrivals=int(S.n),
                   wanted=int(sim.want.sum()), gate_rej=int(sim.phys_reject.sum()), n_phases=len(self.phases),
                   s_C=self.s_C, r_max=self.r_unit, horizon_h=self.horizon_h)
        for r in ("test1", "test2", "test3", "timeout"):
            out[f"ends_{r}"] = sum(p["reason"] == r for p in self.phases)
        if has_change(self.cfg):
            post = adm & post_change(S.tick, self.cfg)
            out.update(R_after=float(J.R[post].sum()), V_after=float(J.cv[post].sum()),
                       Pi_after=float(J.profit[post].sum()), K_after=float(J.carbon_usd[post].sum()))
        return out


def _scenario_dict(cfg) -> dict:
    sc = cfg.scenario
    if sc.kind == "none":
        return dict(kind="none")
    return dict(kind=sc.kind, factor=sc.factor, t_star=sc.t_star_hours, period=sc.period_hours)
