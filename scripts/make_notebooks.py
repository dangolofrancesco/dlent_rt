"""Write the result notebooks (one per result of the thesis) into notebooks/.

    python scripts/make_notebooks.py

Every notebook runs on the data of configs/final.yaml (the Google trace, see data/README.md); with
DLENT_DATA=synthetic on the synthetic files of scripts/data/make_synthetic.py. DLENT_QUICK=1: a fast check
(1 seed, few scenarios). Runs are cached under results/ (dlent_rt.experiments).
"""
from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).resolve().parents[1] / "notebooks"

SETUP = '''import os, sys
sys.path.insert(0, os.path.abspath(".."))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import Markdown, display
from dlent_rt.config import load_config, scenario_names
from dlent_rt.experiments import run_grid, run_one, load_runs, cell_config, SEEDS, MODELS, pareto_lambdas, lambda_overrides
from dlent_rt.instance import make_instance
from dlent_rt.analysis import tables, stats, plots
QUICK = os.environ.get("DLENT_QUICK", "0") == "1"
SYNTH = os.environ.get("DLENT_DATA", "") == "synthetic"
SEEDS_ = SEEDS[:1] if QUICK else SEEDS
FIG = os.path.abspath(os.path.join(os.environ.get("DLENT_RESULTS", "../results"), "figures")); os.makedirs(FIG, exist_ok=True)
md = lambda df: display(Markdown(tables.to_markdown(df)))
print("data:", load_config().data.batch_csv, "| seeds:", SEEDS_, "| quick:", QUICK)'''

NB = {}

NB["01_data_and_phase0"] = ("Data, cluster and Phase 0", [
"""Instance: history H (7 days), stream (360 h), capacity c = f x mean offered demand of H, job quota
Q = 0.2 c, hardware columns, bid law and carbon scale s_C fitted on H, and the Phase 0 shadow prices of the LP-RS.""",
"""inst = make_instance(cfg := load_config()); ds, st0, S = inst.ds, inst.state0, inst.S
pos = (st0.p > 0) & (st0.r_tilde > 0)
pd.Series({
  "jobs in H": ds.H.n, "jobs in the stream": S.n, "stream hours": inst.horizon_h,
  "jobs removed by the quota": ds.limit_report.n_quota_rejected,
  "capacity c (CPU, RAM), machines": np.round(ds.capacity, 4), "quota Q = 0.2 c": np.round(ds.limit_report.quota, 4),
  "hardware profiles": ds.hw_catalogue.n_profiles, "u0 ($/h)": round(st0.u0, 5),
  "bid law (mu, sigma)": (round(st0.myerson.mu, 3), round(st0.myerson.sigma, 3)),
  "grid ratio rho (k* = 128)": round(st0.grid.ratio, 4), "s_C ($/kgCO2)": round(st0.carbon_price, 3),
  "types observed in H": int((st0.p > 0).sum()), "share of observed types with r~ > 0": round(pos.sum() / (st0.p > 0).sum(), 3),
  "offered positive load / c (CPU, RAM)": np.round((st0.p[pos, None] * st0.v[pos]).sum(0) / ds.capacity, 3),
  "Phase 0 tau ($/machine/h)": np.round(st0.tau * 3600 / cfg.time.tick_seconds, 3),
  "Tests 2-3 reward unit r_max ($)": round(st0.r_max, 4),
}).to_frame("value")""",
"""h = np.minimum(inst.hours.astype(int), int(np.ceil(inst.horizon_h)) - 1); nh = h.max() + 1
arr = np.bincount(h, minlength=nh)
vol = np.vstack([np.bincount(h, weights=S.A[:, i] * S.duration_hours, minlength=nh) / ds.capacity[i] for i in range(2)])
fig, ax = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
ax[0].plot(arr, c="k", lw=0.8); ax[0].set_ylabel("arrivals / h")
ax[1].plot(vol[0], label="CPU volume / c"); ax[1].plot(vol[1], label="RAM volume / c"); ax[1].legend(); ax[1].set_xlabel("hours")
fig.tight_layout()""",
])

NB["02_main_no_change"] = ("Main results, no change (f1)", [
"""All models on the stationary stream (S-none): reward and its parts, share of FLUID and the paired difference with
DLENT-RT (same seed, 95% t-interval). Mean ± sd over the seeds.""",
"""runs, refs = run_grid(MODELS, ["S-none"], SEEDS_)
md(tables.scenario_table(runs, refs, "S-none"))""",
"""fig = plots.f1_main(runs, refs.FLUID.mean(), refs.UB.mean()); fig.savefig(f"{FIG}/f1_main_snone.png", dpi=150)""",
"""# what each component is worth (paired with DLENT-RT)
rows = []
for mo, what in [("A_THIN", "virtual thinning -> real thinning"), ("A_ORACLE", "live oracle -> frozen"),
                 ("THEO", "both (the paper's model)"), ("NOLEARN", "tests + ReInit -> none"), ("GREEDY", "no shadow prices")]:
    rows.append({"change from DLENT-RT": what, "model": mo, "R - DLENT-RT (95%)": stats.fmt_interval(stats.paired(runs, "R", mo))})
md(pd.DataFrame(rows))""",
"""# admissions, gate rejections and phase ends
runs.groupby("model")[["admitted", "wanted", "gate_rej", "n_phases", "ends_test1", "ends_test2", "ends_test3", "ends_timeout"]].mean().round(1)""",
])

NB["03_nonstationary"] = ("After a change: the 16 scenarios (f2, tables)", [
"""A change at t*: bid level x k, load +50% / -60% / -80%, alternating bid regimes. Measure: reward after t* and its
share of the post-change fluid (FLUID on [t*, end]). One table per scenario in the same format as the no-change
table: four in the main text, the other twelve in the appendix.""",
"""SC = scenario_names()[1:]
if QUICK: SC = ["bids x0.5 t*200", "bids x1.3 t*215", "load -60% t*240"]
runs, refs = run_grid(MODELS, SC, SEEDS_)
df = tables._shares(runs, refs)
fig = plots.f2_post_change(df); fig.savefig(f"{FIG}/f2_nonstationary.png", dpi=150)""",
"""MAIN = [s for s in ["bids x0.5 t*200", "bids x1.3 t*215", "alt t*96", "bids x0.25 t*200"] if s in SC]
for sc in MAIN:
    display(Markdown(f"### {sc}")); md(tables.scenario_table(runs, refs, sc))""",
"""rk = tables.ranking(runs, "R_after")
sig = rk[rk.model.isin(["NOLEARN", "GREEDY"])]
print("DLENT-RT significantly above NOLEARN / GREEDY after t*:", (sig.verdict == "below 0").sum(), "of", len(sig))
ao = rk[rk.model == "A_ORACLE"]
print("above A_ORACLE:", (ao.verdict == "below 0").sum(), "of", len(ao), "| below:", (ao.verdict == "above 0").sum())
rk""",
"""display(Markdown("## Appendix"))
for sc in [s for s in SC if s not in MAIN]:
    display(Markdown(f"### {sc}")); md(tables.scenario_table(runs, refs, sc))""",
])

NB["04_tests"] = ("The tests: false alarms and detection", [
"""Phase ends by test without a change (false alarms), and the first phase end after t* in each scenario (which test,
hours after t*). Diagnostic: Test 3 with Test 1 switched off.""",
"""SC = ["S-none", "bids x0.5 t*200", "bids x0.25 t*200", "bids x1.3 t*215", "load +50% t*240", "load -60% t*240", "alt t*96"]
if QUICK: SC = SC[:4]
R = load_runs(["DLENT-RT"], SC, SEEDS_)
rows = []
for r in R:
    ts = r["scenario"].get("t_star")
    ends = [p for p in r["phases"] if p["reason"] != "end"]
    first = next((p for p in ends if ts is not None and p["end"] >= ts), None)
    rows.append(dict(scenario=r["scenario_name"], seed=r["seed"],
                     **{k: sum(p["reason"] == k for p in ends) for k in ("test1", "test2", "test3", "timeout")},
                     first_after=None if first is None else first["reason"],
                     delay_h=np.nan if first is None else round(first["end"] - ts, 1)))
D = pd.DataFrame(rows); D""",
"""D.groupby("scenario")[["test1", "test2", "test3", "timeout", "delay_h"]].agg(["mean", "median"]).round(2)""",
"""# largest Test 2 ratio LHS / margin per phase (1 = the test fires), no change
pd.DataFrame([dict(seed=r["seed"], phase=k, end=round(p["end"], 1), reason=p["reason"], max_ratio_test2=round(p["max_ratio_test2"], 3))
              for r in R if r["scenario_name"] == "S-none" for k, p in enumerate(r["phases"])])""",
"""# diagnostic: Test 3 alone on value rises (Test 1 off)
R3 = load_runs(["DLENT-RT"], ["S-none", "bids x1.3 t*215"], SEEDS_, overrides={"tests": {"test1": {"enabled": False}}})
pd.DataFrame([dict(scenario=r["scenario_name"], seed=r["seed"],
                   test3_ends=[round(p["end"], 1) for p in r["phases"] if p["reason"] == "test3"]) for r in R3])""",
])

NB["05_pareto"] = ("Pareto: the trade-off with carbon (f3, f8, f9)", [
"""rho = lambda3 / lambda1 with lambda1 = lambda2 (only the ratio matters; for rho > 1 the weights are
(1/rho, 1/rho, 1)). FLUID against rho on a dense grid, every model on 20 values, one front per algorithm with
dominance shares and hypervolume, and the check that every weighted-sum point lies on the epsilon-constraint front.""",
"""from dlent_rt.benchmarks import fluid_objectives, fluid_eps_constraint
RHO = [0, 0.1, 0.1266, 0.1604, 0.2031, 0.2572, 0.3257, 0.4125, 0.5223, 0.6615, 0.8377, 1.061, 1.343, 1.701, 2.154, 2.728, 3.455, 4.375, 5.541, 10]
if QUICK: RHO = [0, 0.5, 1.061, 2.154, 5.541]
fl = []
for s in SEEDS_:
    inst = make_instance(cell_config(None, "S-none", s))
    for rho in sorted(set(list(np.r_[0, np.logspace(-2, 2, 25 if QUICK else 81)]) + RHO)):
        fl.append(dict(seed=s, rho=rho, **fluid_objectives(inst, pareto_lambdas(rho))))
fl = pd.DataFrame(fl)
fig = plots.f8_fluid_rho(fl); fig.savefig(f"{FIG}/f8_fluid_rho.png", dpi=150)
mk = fl.groupby("rho").K.mean(); K0 = mk.iloc[0]
print("FLUID K first -1% at rho =", mk[mk <= 0.99 * K0].index.min(), "| -50% at rho =", mk[mk <= 0.5 * K0].index.min())""",
"""rows = []
for rho in RHO:
    runs, _ = run_grid(MODELS, ["S-none"], SEEDS_, overrides=lambda_overrides(rho), refs=False)
    runs["rho"] = rho; rows.append(runs)
P = pd.concat(rows)
fig = plots.f3_rho(P, fl[fl.rho.isin(RHO)].groupby("rho")[["V", "Pi", "K"]].mean().reset_index()); fig.savefig(f"{FIG}/f3_pareto.png", dpi=150)""",
"""from dlent_rt.analysis.pareto import dominated_share, hypervolume
pts = P.groupby(["model", "rho"])[["V", "Pi", "K"]].mean().reset_index()
fpts = fl[fl.rho.isin(RHO)].groupby("rho")[["V", "Pi", "K"]].mean().reset_index().assign(model="FLUID")
allp = pd.concat([pts, fpts])
fig = plots.f9_fronts(allp); fig.savefig(f"{FIG}/f9_fronts.png", dpi=150)
names = [m for m in MODELS if m in set(pts.model)]
arr = {n: allp[allp.model == n][["V", "Pi", "K"]].to_numpy() for n in names + ["FLUID"]}
dom = pd.DataFrame({b: {a: round(dominated_share(arr[a], arr[b]), 2) for a in arr} for b in arr})
display(Markdown("**Share of B's front (columns) dominated by A's front (rows)**")); display(dom)
ref = np.array([allp.V.min(), allp.Pi.min(), allp.K.max()])
hv = {n: hypervolume(arr[n], ref) / hypervolume(arr["FLUID"], ref) for n in arr}
pd.Series(hv, name="hypervolume / FLUID").round(3)""",
"""# check: every weighted-sum point of FLUID lies on the epsilon-constraint front (max V + Pi s.t. K <= eps)
inst = make_instance(cell_config(None, "S-none", SEEDS_[0])); gaps = []
for rho in RHO:
    o = fluid_objectives(inst, pareto_lambdas(rho)); e = fluid_eps_constraint(inst, o["K"])
    gaps.append(100 * ((e["V"] + e["Pi"]) - (o["V"] + o["Pi"])) / max(abs(e["V"] + e["Pi"]), 1e-12))
print(f"largest gap (epsilon-constraint - weighted sum): {max(gaps):.2e} %")""",
])

NB["06_full_trace"] = ("Full trace: real changes (f4)", [
"""The whole stream after H (data.stream_hours = null). CHANGES: the hours where the Google trace changes (312, 480,
528 h; none in the synthetic data). HINDSIGHT-tau = NOLEARN with each segment's hindsight fluid prices installed at
the segment start: how much re-learning the prices could gain.""",
"""from dlent_rt.benchmarks import fluid
OV = {"data": {"stream_hours": None}}
inst0 = make_instance(cell_config(None, "S-none", SEEDS_[0], OV))
CHANGES = [] if SYNTH else [312, 480, 528]
SEG = [0] + [c for c in CHANGES if c < inst0.horizon_h] + [inst0.horizon_h]
MOD = ["DLENT-RT", "THEO", "NOLEARN", "GREEDY"]
R = load_runs(MOD, ["S-none"], SEEDS_, overrides=OV)
def seg_rewards(r):
    h = np.asarray(r["hourly"]["reward"]); return [h[int(a):int(np.ceil(b))].sum() for a, b in zip(SEG[:-1], SEG[1:])]
labels = [f"{a:g}-{b:g} h" for a, b in zip(SEG[:-1], SEG[1:])]
SR = pd.DataFrame([dict(model=r["model"], seed=r["seed"], **dict(zip(labels, seg_rewards(r)))) for r in R])
SR.groupby("model")[labels].mean().round(1)""",
"""dl = [r for r in R if r["model"] == "DLENT-RT"]
ends = {"DLENT-RT: " + k: [p["end"] for r in dl for p in r["phases"] if p["reason"] == k] for k in ("test1", "test2", "test3", "timeout")}
fig = plots.f4_full_trace(np.asarray(dl[0]["hourly"]["arrivals"]), ends, SR.groupby("model")[labels].mean().T, CHANGES)
fig.savefig(f"{FIG}/f4_full_trace.png", dpi=150)""",
"""# HINDSIGHT-tau: NOLEARN with each segment's fluid prices ($/machine/h)
rows = []
for s in SEEDS_:
    inst = make_instance(cell_config(None, "S-none", s, OV))
    sched = [[a, fluid(inst, a, b)["tau"]] for a, b in zip(SEG[:-1], SEG[1:])]
    r = run_one("NOLEARN", "S-none", s, {**OV, "policy": {"tau_schedule": sched}})
    rows.append(dict(model="HINDSIGHT-tau", seed=s, **dict(zip(labels, seg_rewards(r)))))
H = pd.concat([SR, pd.DataFrame(rows)])
H.groupby("model")[labels].mean().round(1)""",
])

NB["07_cluster_size"] = ("Cluster size (f5)", [
"""Share of FLUID against the capacity rule f (c = f x mean demand of H). Without scarcity the prices go to 0 and
there is nothing to learn.""",
"""rows = []
for f in [0.5, 0.75, 1.0]:
    runs, refs = run_grid(["DLENT-RT", "NOLEARN", "GREEDY"], ["S-none", "load +50% t*240"], SEEDS_, overrides={"capacity": {"f": f}})
    d = tables._shares(runs, refs); d["f"] = f; rows.append(d)
C = pd.concat(rows)
fig = plots.f5_cluster(C); fig.savefig(f"{FIG}/f5_cluster_size.png", dpi=150)
C.groupby(["scenario", "f", "model"]).share_FLUID.mean().unstack().round(3)""",
])

NB["08_discretization"] = ("Discretization error vs online loss (f6)", [
"""The ladder UB >= JOB-FLUID >= FLUID(128) >= DLENT-RT: JOB-FLUID - FLUID(128) is the static discretization error
(the grid), FLUID(128) - DLENT-RT the online loss. FLUID(k) / JOB-FLUID against the rounding bound 1 / rho(k) of the
geometric grid.""",
"""from dlent_rt.benchmarks import fluid, job_fluid, upper_bound
from dlent_rt.grid import build_valuation_grid
KS = [16, 32, 64, 128, 256, 512, 1024, 2048]
if QUICK: KS = [32, 128, 512]
runs, refs = run_grid(["DLENT-RT"], ["S-none"], SEEDS_)
lad = {"UB": [], "JOB-FLUID": [], "FLUID(128)": [], "DLENT-RT": list(runs.sort_values("seed").R)}
fk, rb = [], {}
for s in SEEDS_:
    inst = make_instance(cell_config(None, "S-none", s)); jf = job_fluid(inst)
    lad["UB"].append(upper_bound(inst)); lad["JOB-FLUID"].append(jf); lad["FLUID(128)"].append(fluid(inst)["value"])
    for k in KS:
        fk.append(dict(seed=s, k=k, share=fluid(inst, k_star=k)["value"] / jf))
        rb[k] = 1 / build_valuation_grid(inst.state0.bids.v_rate, k).ratio
fk = pd.DataFrame(fk)
fig = plots.f6_discretization(lad, fk, pd.Series(rb)); fig.savefig(f"{FIG}/f6_discretization.png", dpi=150)
L = {k: np.mean(v) for k, v in lad.items()}
print({k: round(v, 1) for k, v in L.items()})
print("grid loss:", round(L["JOB-FLUID"] - L["FLUID(128)"], 1), f"({100*(1-L['FLUID(128)']/L['JOB-FLUID']):.1f}%)",
      "| online loss:", round(L["FLUID(128)"] - L["DLENT-RT"], 1), f"({100*(1-L['DLENT-RT']/L['FLUID(128)']):.1f}%)")""",
])

NB["09_shadow_prices"] = ("Shadow prices (f7)", [
"""tau_CPU and tau_RAM per hour of DLENT-RT against the hindsight fluid prices on each phase's own window.""",
"""from dlent_rt.benchmarks import fluid
for sc in ["S-none", "bids x0.5 t*215", "load +50% t*240"]:
    R = load_runs(["DLENT-RT"], [sc], SEEDS_)
    inst = make_instance(cell_config(None, sc, SEEDS_[0]))
    hs = [{"phases": [dict(start=p["start"], end=p["end"], tau=fluid(inst, p["start"], p["end"])["tau"]) for p in R[0]["phases"] if p["end"] - p["start"] > 1]}]
    fig = plots.f7_tau(R, hs, sc); fig.savefig(f"{FIG}/f7_tau_{sc.split()[0]}_{sc.split()[-1]}.png", dpi=150)
    tau = np.asarray(R[0]["hourly"]["tau"])
    print(sc, "| hours with tau > 0 (CPU, RAM):", np.round((tau > 0).mean(0), 2), "| mean tau:", np.round(tau.mean(0), 3))""",
])

NB["10_test1_robustness"] = ("Test 1: estimated vs true durations of gate-rejected jobs", [
"""A gate-rejected job never runs, so an online system cannot know its duration. The default counts it with its
column's estimated duration (`estimated`); `trace` uses its true duration. Paired differences (estimated - trace).""",
"""SC = ["S-none", "load +50% t*240", "bids x1.3 t*215", "bids x0.5 t*200", "alt t*96"]
if QUICK: SC = SC[:2]
a, _ = run_grid(["DLENT-RT"], SC, SEEDS_, refs=False)
b, _ = run_grid(["DLENT-RT"], SC, SEEDS_, overrides={"tests": {"test1": {"reject_duration": "trace"}}}, refs=False)
a["model"], b["model"] = "estimated", "trace"
X = pd.concat([a, b]); rows = []
for sc in SC:
    d = X[X.scenario == sc]
    rows.append(dict(scenario=sc, test1_ends=f"{d[d.model=='trace'].ends_test1.mean():.1f} -> {d[d.model=='estimated'].ends_test1.mean():.1f}",
                     R=stats.fmt_interval(stats.paired(d, "R", "estimated", "trace")),
                     R_after=stats.fmt_interval(stats.paired(d, "R_after", "estimated", "trace")) if "R_after" in d and d.R_after.notna().any() else "-"))
md(pd.DataFrame(rows))""",
])

NB["11_trace_volume"] = ("Arrivals, volume and value over time (f11)", [
"""Data only: per hour, arrivals, offered volume (request x duration / c) with the true durations and with Phase 0's
estimated durations, and the hindsight value sum max(R_j, 0).""",
"""OV = {"data": {"stream_hours": None}}
inst = make_instance(cell_config(None, "S-none", SEEDS_[0], OV)); S, c, st0 = inst.S, inst.ds.capacity, inst.state0
nh = int(np.ceil(inst.horizon_h)); h = np.minimum(inst.hours.astype(int), nh - 1)
d_est = st0.col(st0.d_bar)[inst.model.col] * inst.cfg.time.tick_seconds / 3600
bc = lambda w: np.bincount(h, weights=w, minlength=nh)
HR = pd.DataFrame(dict(arrivals=bc(np.ones(S.n)),
    vol_cpu=bc(S.A[:, 0] * S.duration_hours) / c[0], vol_ram=bc(S.A[:, 1] * S.duration_hours) / c[1],
    vol_cpu_est=bc(S.A[:, 0] * d_est) / c[0], vol_ram_est=bc(S.A[:, 1] * d_est) / c[1],
    value=bc(np.maximum(inst.J.R, 0))))
CH = [] if SYNTH else [312, 480, 528]
fig = plots.f11_volume(None, HR, CH); fig.savefig(f"{FIG}/f11_trace_volume.png", dpi=150)
seg = pd.cut(HR.index, [0] + CH + [nh], right=False)
HR.groupby(seg, observed=True).mean().round(3)""",
])


def main():
    OUT.mkdir(exist_ok=True)
    for name, (title, cells) in NB.items():
        nb = nbf.v4.new_notebook()
        nb.cells = [nbf.v4.new_markdown_cell(f"# {title}\n\n{cells[0]}"),
                    nbf.v4.new_code_cell(SETUP)]
        nb.cells += [nbf.v4.new_code_cell(c) for c in cells[1:]]
        for i, cell in enumerate(nb.cells):          # stable ids: regenerating gives the same files
            cell["id"] = f"{name[:2]}-{i}"
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nbf.write(nb, OUT / f"{name}.ipynb")
        print("wrote", name)


if __name__ == "__main__":
    main()
