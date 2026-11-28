"""
The non-stationarity tests of one phase of DLENT-RT: Test 1, Test 2, Test 3 and the timeout.

Time is EVENT time: the tests take one step per arrival (the paper's tick-by-tick sums over null ticks are replaced
by sums over arrivals). Rewards are in units of r_max (Phase 0's largest positive r~; gamma forced to 1), so every
per-step quantity below is "r_max per arrival". g = c_gamma * gamma = c_gamma.

Test 1 (demand). After a 24 h warm-up, for each resource i:
    sum over the COUNTED jobs still running of A_i  <=  c_i - a_max,i          (a_max = Q = 0.2 c: threshold 0.8 c)
  counted = jobs the oracle wanted and a virtual coin U < p kept (thinning.mode virtual: the policy itself is not
  thinned; gate rejects included), or the admitted jobs (real thinning / none). A gate-rejected job never runs: it
  is counted with its column's estimated duration (tests.test1.reject_duration = estimated, observable online) or
  with its true duration (trace).

Test 2 (loss). From the warm-up end tau2 (6 h), with n arrivals since tau2:
    (1/n) sum_t [ fac lam_t - R_t ]  <=  eps2(n)
    eps2(n) = g eta(W) + 4 g / sqrt(W) + 5 s sqrt(2 L / n) + 35 g L / (3 (n - 1)) + 2 g eta(n) + 4 g / sqrt(n)
  lam_t: the LP-RS value per arrival on [tau2, t]; R_t: the type reward of the admitted job (0 if rejected). Both
  use the phase's window statistics and the bid law refitted on it (every refresh_hours and on doubling of n, from
  refit_min_arrivals arrivals; before that the phase-start law). s: running standard deviation of the summands
  (empirical Bernstein); eta(n) = g / sqrt(n) (capacities normalised to 1); W = previous phase length in arrivals.

Test 3 (opportunity). At every refresh, windows of 1, 2, 4, ... h ending now:
    fail if lam(W_h) > lam~ + 3 m1(n_w) + 2 g^2 / sqrt(n_w)
    lam~ = running min over the refreshes of lam(tau2 : t) + 2 m1(n),   m1(n) = s_w sqrt(2 L / n) + 7 g L / (3 (n - 1))
  s_w: standard deviation of the per-arrival LP contributions r~_j x_j of the window.

Timeout: the phase ends when it is longer than timeout_h (48 h for the first phase, then 2 x the previous phase).

ReInit windows (Fire.window_start):
  Test 2   adaptive: every later hourly deficit above its running median, at least min_window_hours; else a one-sided
           CUSUM against the previous phase's mean hourly deficit
  Test 3   the shortest failing window, extended to at least min_window_hours
  Test 1, timeout   the phase (timeout: statistics merged with the previous ones, cfg.reinit.merge_after)
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field, replace

import numpy as np

from .reinit import build_window_state


@dataclass
class Fire:
    reason: str               # test1 | test2 | test3 | timeout
    i: int                    # the arrival at which the test failed (the phase ends after it)
    t_h: float                # its time (hours from the stream start)
    window_start_h: float     # ReInit window [window_start_h, t_h]
    detail: dict = field(default_factory=dict)


class PhaseMonitor:
    def __init__(self, model, state, i0: int, t0_h: float, W_prev: int, timeout_h: float, prev_mean_deficit: float):
        self.M, self.st = model, state
        cfg = model.cfg
        T = cfg.tests
        self.cfg, self.T = cfg, T
        self.i0, self.t0 = i0, t0_h
        on = bool(T.enabled)
        self.on1, self.on2, self.on3 = on and T.test1.enabled, on and T.test2.enabled, on and T.test3.enabled
        self.on_to = on and T.timeout.enabled
        self.timeout_h = timeout_h
        self.L, self.g = float(T.L), float(T.c_gamma) * float(model.gamma)
        self.W = max(int(W_prev), 2)
        self.prev_mean_deficit = float(prev_mean_deficit)
        # Test 1
        self.t1_start = t0_h + T.test1.warmup_hours
        self.thr1 = model.c - model.a_max
        self.count = np.zeros_like(model.c)
        self.heap: list = []
        self.virtual = cfg.thinning.mode == "virtual"
        self.p = float(cfg.thinning.p)
        self.rej_est = T.test1.reject_duration == "estimated"
        self.d_col_h = state.col(state.d_bar) * cfg.time.tick_seconds / 3600.0     # column's estimated duration
        # Tests 2 and 3
        self.tau2 = t0_h + T.warmup_hours
        self.fac = float(T.test2.fac)
        self.i2 = None
        self.n = 0
        self.S1 = self.S2 = 0.0
        self.win = None                 # the refreshed window state (refitted bid law)
        self.lam = 0.0                  # LP value per arrival on [tau2, t] (r_max units)
        self.next_refresh = self.tau2
        self.n_at_refresh = 0
        self.hour_def: list[float] = []
        self.lam_tilde = np.inf
        self.max_ratio2 = 0.0
        self.n_refresh = 0
        self.cfg_refit = replace(cfg, phase_transition=replace(cfg.phase_transition, n_min=T.refit_min_arrivals),
                                 reinit=replace(cfg.reinit, merge_after=()))

    # ------------------------------------------------------------------ per arrival
    def step(self, i: int, t_h: float, want: bool, admit: bool, coin: float) -> Fire | None:
        M = self.M
        if self.on1 and t_h >= self.t1_start:
            while self.heap and self.heap[0][0] <= t_h:
                _, j = heapq.heappop(self.heap)
                self.count -= M.S.A[j]
            counted = (want and coin < self.p) if self.virtual else admit
            if counted:
                d = M.S.duration_hours[i] if (admit or not self.rej_est) else self.d_col_h[M.col[i]]
                heapq.heappush(self.heap, (t_h + d, i))
                self.count += M.S.A[i]
                if np.any(self.count > self.thr1 + 1e-12):
                    return Fire("test1", i, t_h, self.t0, detail=dict(load=(self.count / M.c).tolist()))
        if (self.on2 or self.on3) and t_h >= self.tau2:
            if self.i2 is None:
                self.i2 = i
            if t_h >= self.next_refresh or (self.n > 50 and self.n >= 2 * max(self.n_at_refresh, 1)):
                f = self.refresh(i, t_h)
                if f is not None:
                    return f
        if self.on2 and t_h >= self.tau2 and self.win is not None:
            R = float(self.win.r_tilde[M.tid[i]]) / M.r_unit if admit else 0.0
            d = self.fac * self.lam - R
            self.S1 += d
            self.S2 += d * d
            self.n += 1
            h = int(t_h - self.tau2)
            while len(self.hour_def) <= h:
                self.hour_def.append(0.0)
            self.hour_def[h] += d
            if self.n > 2:
                mean = self.S1 / self.n
                s = np.sqrt(max(self.S2 / self.n - mean * mean, 0.0))
                eps = self.eps2(self.n, s)
                self.max_ratio2 = max(self.max_ratio2, mean / eps)
                if mean > eps:
                    return Fire("test2", i, t_h, self._test2_window(t_h), detail=dict(ratio=mean / eps, n=self.n))
        if self.on_to and t_h - self.t0 > self.timeout_h:
            return Fire("timeout", i, t_h, self.t0)
        return None

    # ------------------------------------------------------------------ margins
    def eps2(self, n: int, s: float) -> float:
        g, L, W = self.g, self.L, self.W
        eta = lambda k: g / np.sqrt(k)
        return (g * eta(W) + 4 * g / np.sqrt(W) + 5 * s * np.sqrt(2 * L / n) + 35 * g * L / (3 * (n - 1))
                + 2 * g * eta(n) + 4 * g / np.sqrt(n))

    def m1(self, n: int, s: float) -> float:
        return s * np.sqrt(2 * self.L / n) + 7 * self.g * self.L / (3 * max(n - 1, 1))

    # ------------------------------------------------------------------ window LP (r_max units, per arrival)
    def _window(self, a: int, b: int, hours: float, prev):
        """The window state of the arrivals [a, b) (admitted ones for the durations) and its LP value per arrival,
        with the std of the per-arrival LP contributions."""
        M = self.M
        idx = np.arange(a, b)
        W_ticks = max(int(round(hours * 3600.0 / self.cfg.time.tick_seconds)), 1)
        st, dg = build_window_state(M.S, idx, idx[M.admitted[a:b]], W_ticks, prev, M.ds, self.cfg_refit)
        n = b - a
        lam = st.lam_star * W_ticks / n / M.r_unit
        contrib = st.r_tilde[M.tid[a:b]] * dg.x[M.tid[a:b]] / M.r_unit
        return st, float(lam), float(contrib.std()), n

    def refresh(self, i: int, t_h: float) -> Fire | None:
        a = self.i2
        if i - a < 2:                     # too few arrivals: retry at the next arrival
            return None
        hours = max(t_h - self.tau2, 1e-6)
        rf = self.T.refresh_hours
        self.next_refresh = self.tau2 + (np.floor(hours / rf) + 1) * rf
        self.n_at_refresh = self.n
        self.n_refresh += 1
        win, lam, s, n = self._window(a, i, hours, self.st)
        self.win, self.lam = win, lam
        if not self.on3:
            return None
        self.lam_tilde = min(self.lam_tilde, lam + 2 * self.m1(n, s))
        Wh = 1.0
        S_h = self.M.hours
        while Wh <= hours + 1e-9:
            a_w = max(int(np.searchsorted(S_h, t_h - Wh, side="left")), a)
            if i - a_w >= 2:
                _, lw, sw, nw = self._window(a_w, i, Wh, self.st)
                if lw > self.lam_tilde + 3 * self.m1(nw, sw) + 2 * self.g ** 2 / np.sqrt(nw):
                    start = max(t_h - max(Wh, self.cfg.reinit.min_window_hours), self.t0)
                    return Fire("test3", i, t_h, start, detail=dict(window_h=Wh))
            Wh *= 2
        return None

    # ------------------------------------------------------------------ ReInit window after Test 2
    def _test2_window(self, t_h: float) -> float:
        D = np.asarray(self.hour_def)
        min_h = self.cfg.reinit.min_window_hours
        if D.size == 0:
            return self.t0
        med = np.array([np.median(D[:h + 1]) for h in range(D.size)])
        above = D > med
        h0 = D.size
        for h in range(D.size - 1, -1, -1):
            if not above[h]:
                break
            h0 = h
        start = self.tau2 + h0
        if t_h - start >= min_h:
            return max(start, self.t0)
        S, last0 = 0.0, -1
        for h, d in enumerate(D):
            S = max(0.0, S + d - self.prev_mean_deficit)
            if S == 0.0:
                last0 = h
        start = min(self.tau2 + last0 + 1, t_h - min_h)
        return max(start, self.t0)

    @property
    def mean_hour_deficit(self) -> float:
        return float(np.mean(self.hour_def)) if self.hour_def else 0.0
