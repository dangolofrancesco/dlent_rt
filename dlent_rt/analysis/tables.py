"""Results tables in the thesis format (one per scenario)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .stats import fmt_interval, fmt_pm, paired

ORDER = ["DLENT-RT", "NOLEARN", "A_ORACLE", "GREEDY", "THEO", "A_THIN"]


def _shares(runs: pd.DataFrame, refs: pd.DataFrame) -> pd.DataFrame:
    df = runs.merge(refs[[c for c in refs.columns if c in
                          ("seed", "scenario_name", "FLUID", "UB", "FLUID_after", "UB_after")]],
                    left_on=["scenario", "seed"], right_on=["scenario_name", "seed"], how="left")
    df["share_FLUID"] = df["R"] / df["FLUID"]
    if "FLUID_after" in df and "R_after" in df:
        df["share_post"] = df["R_after"] / df["FLUID_after"]
    return df


def scenario_table(runs: pd.DataFrame, refs: pd.DataFrame, scenario: str,
                   models=ORDER, base: str = "DLENT-RT") -> pd.DataFrame:
    """No change: Model | R | Share of FLUID | R - base.  With a change: also R after t*,
    share of the post-change fluid and the paired difference after t*."""
    df = _shares(runs[runs.scenario == scenario], refs[refs.scenario_name == scenario])
    change = df["R_after"].notna().any() if "R_after" in df else False
    rows = []
    for mo in [m for m in models if m in set(df.model)]:
        d = df[df.model == mo]
        row = {"Model": mo, "R ($)": fmt_pm(d["R"]), "Share of FLUID": fmt_pm(d["share_FLUID"], 3)}
        if change:
            row["R after t* ($)"] = fmt_pm(d["R_after"])
            row["Share of post-change fluid"] = fmt_pm(d["share_post"], 3)
            row["R after t* − " + base + " (95% interval)"] = (
                "–" if mo == base else fmt_interval(paired(df, "R_after", mo, base)))
        else:
            row["R − " + base + " (95% interval)"] = (
                "–" if mo == base else fmt_interval(paired(df, "R", mo, base)))
        rows.append(row)
    r = refs[refs.scenario_name == scenario]
    ref = {"Model": "FLUID / UB", "R ($)": f"{fmt_pm(r['FLUID'])} / {fmt_pm(r['UB'])}"}
    if change:
        ref["R after t* ($)"] = f"{fmt_pm(r['FLUID_after'])} / {fmt_pm(r['UB_after'])}"
    rows.append(ref)
    return pd.DataFrame(rows).fillna("")


def ranking(runs: pd.DataFrame, metric: str = "R_after", base: str = "DLENT-RT") -> pd.DataFrame:
    """Paired differences model - base for every scenario (the source of the 'x of 32' counts)."""
    out = []
    for sc in runs.scenario.unique():
        d = runs[runs.scenario == sc]
        if metric not in d or d[metric].isna().all():
            continue
        for mo in sorted(set(d.model) - {base}):
            r = paired(d, metric, mo, base)
            if r["n"] < 2 or not np.isfinite(r["lo"]):
                verdict = "n/a (one seed)"
            elif r["lo"] <= 0 <= r["hi"]:
                verdict = "includes 0"
            else:
                verdict = "above 0" if r["lo"] > 0 else "below 0"
            out.append(dict(scenario=sc, model=mo, **r, verdict=verdict))
    return pd.DataFrame(out)


def to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)
