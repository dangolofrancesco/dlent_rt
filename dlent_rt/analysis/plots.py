"""Figures f1-f11 (matplotlib). Each takes tidy data and returns the figure."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {"DLENT-RT": "#2a78d6", "THEO": "#e8683a", "A_THIN": "#7b5fc4",
          "A_ORACLE": "#1aa876", "NOLEARN": "#8a8a8a", "GREEDY": "#b8860b",
          "FLUID": "#000000", "UB": "#d33"}
ORDER = ["DLENT-RT", "THEO", "A_THIN", "A_ORACLE", "NOLEARN", "GREEDY"]


def f1_main(df: pd.DataFrame, fluid: float, ub: float):
    """Reward and its parts per model (bars: mean, whiskers: sd over seeds)."""
    models = [m for m in ORDER if m in set(df.model)]
    parts = [("R", "#2a78d6"), ("V", "#1aa876"), ("Pi", "#e8683a"), ("K", "#8a8a80")]
    fig, ax = plt.subplots(figsize=(11, 4))
    w = 0.2
    for k, (p, col) in enumerate(parts):
        g = df.groupby("model")[p]
        ax.bar(np.arange(len(models)) + (k - 1.5) * w, g.mean()[models], w,
               yerr=g.std()[models], color=col, label=p, capsize=2)
    ax.axhline(fluid, ls="--", c="k", lw=1, label="FLUID (R)")
    ax.axhline(ub, ls=":", c="k", lw=1, label="UB (R)")
    ax.set_xticks(range(len(models)), models)
    ax.set_ylabel("$ over the run")
    ax.legend(ncol=6, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.08), frameon=False)
    ax.set_title("No change: reward and its parts", loc="left", fontsize=10)
    fig.tight_layout()
    return fig


def f2_post_change(df: pd.DataFrame):
    """Share of the post-change fluid per scenario (x) and model (colour), seed means."""
    g = df.groupby(["scenario", "model"])["share_post"].mean().unstack()
    fig, ax = plt.subplots(figsize=(13, 4))
    models = [m for m in ORDER if m in g.columns]
    for k, mo in enumerate(models):
        ax.scatter(np.arange(len(g)) + (k - len(models) / 2) * 0.1, g[mo], s=14,
                   color=COLORS[mo], label=mo)
    ax.axhline(1, c="k", lw=0.8)
    ax.set_xticks(range(len(g)), g.index, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("share of the post-change fluid")
    ax.legend(ncol=len(models), fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.12), frameon=False)
    fig.tight_layout()
    return fig


def f3_rho(df: pd.DataFrame, fluid: pd.DataFrame | None = None):
    """V, Pi, K against rho = lambda3 / lambda1 (three panels)."""
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for ax, p, lab in zip(axs, ["V", "Pi", "K"], ["V (customer value), $", "Π (profit), $", "K (carbon cost), $"]):
        for mo in [m for m in ORDER if m in set(df.model)]:
            g = df[df.model == mo].groupby("rho")[p].mean()
            ax.plot(np.maximum(g.index, 0.05), g.values, "o-", ms=3, color=COLORS[mo], label=mo)
        if fluid is not None:
            ax.plot(np.maximum(fluid.rho, 0.05), fluid[p], "--", c="k", label="FLUID")
        ax.set_xscale("log")
        ax.set_xlabel("ρ = λ3 / λ1 (ρ = 0 drawn at 0.05)")
        ax.set_ylabel(lab)
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    return fig


def f4_full_trace(hourly_arrivals: np.ndarray, ends: dict, seg_rewards: pd.DataFrame,
                  changes=(312, 480, 528)):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 7))
    h = np.arange(len(hourly_arrivals))
    daily = pd.Series(hourly_arrivals).rolling(24, center=True, min_periods=1).mean()
    a1.step(h, daily, c="grey", label="arrivals per hour (24 h mean)")
    y = daily.max() * 1.1
    for k, (name, ts) in enumerate(ends.items()):
        a1.scatter(ts, np.full(len(ts), y * (1 + 0.04 * k)), marker="v", s=25, label=name)
    for c in changes:
        a1.axvline(c, c="r", ls="--", lw=0.8)
    a1.legend(fontsize=8)
    a1.set_xlabel("hours")
    seg_rewards.plot.bar(ax=a2, rot=0)
    a2.set_ylabel("reward, $")
    fig.tight_layout()
    return fig


def f5_cluster(df: pd.DataFrame):
    scen = list(df.scenario.unique())
    fig, axs = plt.subplots(1, len(scen), figsize=(6 * len(scen), 4), squeeze=False)
    for ax, sc in zip(axs[0], scen):
        d = df[df.scenario == sc]
        for mo in [m for m in ORDER if m in set(d.model)]:
            g = d[d.model == mo].groupby("f")["share_FLUID"].mean()
            ax.plot(g.index, g.values, "o-", color=COLORS[mo], label=mo)
        ax.set_title(sc, loc="left", fontsize=9)
        ax.set_xlabel("f (capacity rule)")
        ax.set_ylabel("share of FLUID")
    axs[0, 0].legend(fontsize=8)
    fig.tight_layout()
    return fig


def f6_discretization(ladder: dict, fk: pd.DataFrame, ratio_bound: pd.Series):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4))
    names = list(ladder)
    sd = [np.std(ladder[n], ddof=1) if len(ladder[n]) > 1 else 0.0 for n in names]
    a1.bar(names, [np.mean(ladder[n]) for n in names], yerr=sd,
           color=["#d33", "#111", "#888", "#2a78d6"][: len(names)], capsize=3)
    a1.set_ylabel("$ over the run")
    a1.set_title("The ladder (no change)", loc="left", fontsize=10)
    g = fk.groupby("k")["share"].mean()
    a2.plot(g.index, g.values, "o-", c="k", label="FLUID(k) / JOB-FLUID")
    a2.plot(ratio_bound.index, ratio_bound.values, ":", c="r", label="1/ρ(k) rounding bound")
    a2.set_xscale("log", base=2)
    a2.set_xlabel("grid size k*")
    a2.set_ylabel("share of JOB-FLUID")
    a2.legend(fontsize=8)
    fig.tight_layout()
    return fig


def f7_tau(runs: list[dict], hindsight: list[dict], title: str):
    fig, axs = plt.subplots(1, 2, figsize=(13, 3.6))
    for ax, i, name in zip(axs, (0, 1), ("τ_CPU", "τ_RAM")):
        for r in runs:
            tau = np.asarray(r["hourly"]["tau"])[:, i]
            ax.step(np.arange(len(tau)), tau, lw=1.5 if r["seed"] == runs[0]["seed"] else 0.6,
                    c="#2a78d6" if r["seed"] == runs[0]["seed"] else "#aaa")
        for hs in hindsight:
            for ph in hs["phases"]:
                ax.hlines(ph["tau"][i], ph["start"], ph["end"], colors="#2a78d6", linestyles="--", lw=1)
        ax.set_title(f"{title}: {name}", loc="left", fontsize=9)
        ax.set_xlabel("hours")
        ax.set_ylabel("$ per machine per hour")
    fig.tight_layout()
    return fig


def f8_fluid_rho(fl: pd.DataFrame):
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for ax, p in zip(axs, ["V", "Pi", "K"]):
        g = fl.groupby("rho")[p]
        x = np.maximum(g.mean().index, 0.01)
        ax.plot(x, g.mean().values, c="k")
        ax.fill_between(x, g.mean() - g.std(), g.mean() + g.std(), color="#ddd")
        ax.set_xscale("log")
        ax.set_xlabel("ρ = λ3 / λ1")
        ax.set_ylabel(p + ", $")
    fig.tight_layout()
    return fig


def f9_fronts(points: pd.DataFrame):
    from .pareto import front_mask
    fig, axs = plt.subplots(1, 2, figsize=(14, 5))
    for ax, ycol, ylab in zip(axs, ["V", "Pi"], ["V (higher is better)", "Π (higher is better)"]):
        for mo in [m for m in ORDER + ["FLUID"] if m in set(points.model)]:
            P = points[points.model == mo].sort_values("K")
            mask = front_mask(P[["V", "Pi", "K"]].to_numpy())
            ax.plot(P.K[mask], P[ycol][mask], "o-", ms=4, color=COLORS[mo],
                    label=f"{mo} ({mask.sum()} of {len(P)} on its front)")
            ax.scatter(P.K[~mask], P[ycol][~mask], facecolors="none", edgecolors=COLORS[mo], s=18)
        ax.set_xlabel("K (carbon cost), $ (lower is better)")
        ax.set_ylabel(ylab)
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    return fig


def f11_volume(seg: pd.DataFrame, hourly: pd.DataFrame, changes=(312, 480, 528)):
    fig, axs = plt.subplots(4, 1, figsize=(12, 11), sharex=True)
    roll = lambda s: s.rolling(24, center=True, min_periods=1).mean()
    axs[0].plot(roll(hourly["arrivals"]), c="k"); axs[0].set_ylabel("arrivals / h")
    for col, c in (("vol_ram", "#2a78d6"), ("vol_cpu", "#e8683a")):
        axs[1].plot(roll(hourly[col]), c=c, label=col + " (true D)")
        axs[1].plot(roll(hourly[col + "_est"]), c=c, ls="--", label=col + " (Phase 0 D)")
    axs[1].set_ylabel("volume / c"); axs[1].legend(fontsize=8)
    axs[2].plot(roll(hourly["value"]), c="k"); axs[2].set_ylabel("Σ max(R,0), $/h")
    axs[3].plot(roll(hourly["value"]) / roll(hourly["vol_ram"] + 1e-12), c="#2a78d6", label="per RAM unit-hour")
    axs[3].plot(roll(hourly["value"]) / roll(hourly["vol_cpu"] + 1e-12), c="#e8683a", label="per CPU unit-hour")
    axs[3].set_ylabel("value density"); axs[3].legend(fontsize=8); axs[3].set_xlabel("hours")
    for ax in axs:
        for c in changes:
            ax.axvline(c, c="r", ls="--", lw=0.7)
    fig.tight_layout()
    return fig
