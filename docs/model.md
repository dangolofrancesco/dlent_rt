# DLENT-RT: model and parameters

Every value is in `configs/final.yaml`. Notation: resources i in {CPU, RAM}, capacity c_i, request A_ij (machines),
duration d_j (hours), hourly bid b_j ($/h). Time: one tick = 1 s; the tests take one step per arrival (event time).

## Data and cluster (`data.py`, `preprocess.py`)

* **History H**: the jobs of the first 7 days (Phase 0). **Stream**: the next 360 h (controlled experiments) or the
  whole trace (`data.stream_hours: null`, full-trace experiment).
* **Effective duration** = CPU-hours used / CPU request (the span overstates the work); floor 1 minute, cap 24 h.
* **Capacity** c_i = f x mean offered demand of H (sum_j A_ij d_j / span of H), f = 0.5.
* **Quota** Q = 0.2 c, by a fixed point (c is computed on H after the quota): larger jobs are not accepted, so
  a_max / c = 0.2.
* **Columns**: priority tier (5) x hardware profile (32 k-means++ profiles on log requests, fitted on H): 160.

## Economics (`bid.py`, `energy.py`, `reward.py`)

* **Cost base** c_j = U0 (1 + ln q_j) + gamma1 cores_j + gamma2 GB_j ($/h); gamma1 = 0.0332 $/vCPU-h,
  gamma2 = 0.00445 $/GiB-h; U0 = the hourly resource cost of the median job of H; 1.0 machine = 64 cores / 256 GB.
* **Bids** b_j = c_j m_j, m ~ LogNormal(-sigma^2/2, sigma), sigma = 0.3.
* **Bid law (belief)**: ln(b / c) ~ N(mu, sigma^2), fitted on H, on every ReInit window and, inside Test 2, on the
  current phase.
* **Virtual value** phi(b) = b - (1 - F(b)) / f(b) (Myerson; increasing).
* **Power** P_j = PUE (P_core cores kappa(sc) + P_GB GB), PUE 1.10; energy = P_j d_j.
* **Objectives** per admitted job: V = b d; Pi = phi(b) d - C_elec; K = s_C x kgCO2.
  Reward R = lambda1 V + lambda2 Pi - lambda3 K, lambdas (1, 1, 1).
* **Carbon scale** s_C = D_q / K_q on H's types (p-weighted 0.9-quantiles: D_q = mean of the quantiles of V and |Pi|,
  K_q of the kgCO2), frozen for the run.
* **Realised reward**: true duration, price and carbon intensity of the arrival hour, phi under the TRUE law of the
  bid (`scenarios.scored_job_terms`), Phase 0's s_C. The same scale for every model and benchmark.

## Grid, types, Phase 0 (`grid.py`, `phase0.py`, `lp_oracle.py`)

k* = 128 geometric bins on the hourly bid, from the smallest to the largest bid of H (fixed for the run). A type =
(bin, column); its value uses the bin's lower edge L_k (the discretization error, and the threshold payment). Per
type: arrival rate p (per tick), column means of duration, energy, costs and request (volume v = A_col d_col),
type reward r~. The LP-RS max sum_j p_j r~_j x_j s.t. sum_j p_j v_ij x_j <= c_i gives the shadow prices tau.

## Online decision (`models/dlent.py`, `mechanism.py`)

* **Live oracle**: the margin of every bin of the job's column is r~_k - tau . v_k with the job's own electricity and
  carbon cost estimated at arrival (its power x the column's estimated duration x the price / carbon of now).
  Frozen oracle (THEO, A_ORACLE, GREEDY): the type averages.
* **Threshold**: k* = the lowest bin with margin > 0. Reserve r_j = P_j x price(t). Wanted iff bin(b_j) >= k* and
  b_j >= r_j. Hourly payment max(L_{k*}, r_j) <= b_j: truthful and individually rational.
* **Thinning**: none in the policy (virtual, p = 0.25, inside Test 1 only); real thinning in THEO (0.65) and A_THIN
  (0.25).
* **Physical gate**: admitted iff the job fits in the free capacity now.

## Tests (`models/core/monitor.py`; event time, rewards in units of r_max, gamma = 1, g = c_gamma = 0.01)

* **Test 1** (after 24 h): sum of A_i over the counted jobs still running <= c_i - a_max,i (= 0.8 c). Counted =
  wanted jobs kept by a virtual coin U < 0.25, gate rejects included. Gate-rejected jobs: the column's estimated
  duration (default, observable) or the true duration (`reject_duration: trace`).
* **Test 2** (after a 6 h warm-up): (1/n) sum (fac lam_t - R_t) <= eps2(n),
  eps2 = g eta(W) + 4g/sqrt(W) + 5 s sqrt(2L/n) + 35 g L / (3(n-1)) + 2 g eta(n) + 4g/sqrt(n),
  fac = 0.999, L = 28.26, eta(n) = g / sqrt(n), s = running standard deviation (empirical Bernstein),
  W = previous phase length (arrivals); lam_t and R_t with the bid law refitted on the phase (hourly and on doubling
  of n, from 500 arrivals).
* **Test 3** (at every refresh): windows 1, 2, 4, ... h; fail if lam(W) > lam~ + 3 m1(n_w) + 2 g^2 / sqrt(n_w),
  lam~ = running min of lam(phase) + 2 m1(n), m1(n) = s_w sqrt(2L/n) + 7 g L / (3(n-1)).
* **Timeout**: 48 h, then 2 x the previous phase.

## ReInit (`models/core/reinit.py`)

* Window: Test 2 adaptive (every later hourly deficit above its running median, >= 6 h), else a one-sided CUSUM
  against the previous phase's mean deficit; Test 3 the shortest failing window (>= 6 h); Test 1 and timeout the
  phase.
* Statistics on the window: arrival rates and cost bases from all arrivals, durations / energy / request from the
  admitted jobs (columns without data carry their previous values); the bid law refitted (>= 80 arrivals); the
  LP-RS gives the new tau. Replaced after Tests 1-3, merged (count-weighted) after a timeout.

## Models and benchmarks

| Name | Definition |
|---|---|
| DLENT-RT | the model above |
| THEO | the paper's model: real thinning p_U = 0.65, frozen oracle, fac = 0.601 |
| A_THIN | DLENT-RT with real thinning at p = 0.25 instead of the virtual one |
| A_ORACLE | DLENT-RT with the frozen oracle |
| NOLEARN | Phase 0 prices forever (no tests, no ReInit) |
| GREEDY | frozen oracle with tau = 0: every type with positive expected reward that fits |
| FLUID | hindsight fluid LP by type on the window (benchmark, not an upper bound); with a change, before + after t* |
| FLUID(k) | the same with a k-bin grid |
| JOB-FLUID | the same LP with every job as its own type (no discretization) |
| UB | sum of positive rewards, no capacity limit |

## Scenarios (`configs/scenarios.yaml`, `scenarios.py`)

Bids x 0.75 / 0.5 / 0.25 at t* = 200, 215, 240 h; bids x 1.15 / 1.2 / 1.3 at 215 h; load +50% / -60% / -80% at
240 h; alternating bids x 1.3 every 96 h from 96 h. Bids x k: the markup law moves by ln k; scored with
phi_job(b, k c). Load: a random share kept, or random post-change arrivals duplicated within the same hour.

## Provenance of this code

The code up to the week-34 version (branch `cleanup-week30`, 3 Nov 2026) is the original. The changes of weeks
35-42 were re-implemented from the Week 35 specification after the original working copy was lost; these points
follow the specification but are a re-implementation:

1. event-time Tests 2 and 3 with empirical-Bernstein margins, the refit of the bid law inside Test 2, Test 3's
   windows (`models/core/monitor.py`); the paper's tick-time monitor was removed;
2. Test 1 with virtual thinning and the `reject_duration` option;
3. the ReInit windows (adaptive / CUSUM for Test 2, shortest window for Test 3) and the merge after a timeout only;
4. W of the first phase = the number of arrivals of H (only the two small g-terms of eps2 depend on it);
5. the 16 scenarios with a per-job bid multiplier, and the load scenarios (random share / duplicates in the same
   hour, ticks kept unique);
6. the benchmarks FLUID(k), JOB-FLUID (an LP over jobs with the volume constraint over the window), UB, and the
   Pareto helpers;
7. the experiments cache, the analysis and the notebooks.

A rerun on the real data should be compared with the Week 35 tables before the numbers are used in the thesis.
