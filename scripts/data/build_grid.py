"""
Build the hourly grid file (price + carbon intensity, UTC) from PJM day-ahead LMPs and EIA-930 generation by fuel.

    python scripts/data/build_grid.py                 # method A -> data/grid_pjm_comed_2019.csv (data.grid_csv)
    python scripts/data/build_grid.py --carbon aC     # robustness variant (a-C) -> data/grid_carbon_aC.csv

Inputs:
  data/da_hrl_lmps.csv   PJM Data Miner 2, da_hrl_lmps, pnode COMED, type ZONE (downloaded by hand, EPT range
                         2019-04-30 .. 2019-06-02 inclusive); price = total_lmp_da ($/MWh) / 1000, hour =
                         datetime_beginning_utc
  data/raw/eia/pjm_fuel_type_hourly_2019-04-30_2019-06-03.csv   scripts/data/fetch_eia.py
  data/raw/eia/pjm_demand_hourly_2019-04-30_2019-06-03.csv      scripts/data/fetch_eia.py ... demand (--carbon aC only)

Carbon (kgCO2/kWh), from EIA hour ENDING t assigned to hour BEGINNING t - 1 h (end-1h shift; PJM labels hours by
their beginning):
  A  (default) sum_f gen_f EF_f / sum_f gen_f, EF = eGRID2019 PJM (BA19) coal / gas / oil output rates, other =
     the residual that closes eGRID's PJM CO2 total; nuclear, hydro, solar, wind 0. See data/README.md.
  aC same numerator with EIA's 2019 U.S. coal 2,257 and gas 976 lb/MWh, divided by PJM DEMAND (EIA-930 D): matches the
     old hand-built file within 1.9%; for the robustness check only (results/data_check/report.md).

Output columns: timestamp_utc (naive UTC hour beginning), elec_price_per_kWh, carbon_intensity_kgCO2_per_kWh.
The build REFUSES to write if any hour of [START, END] is missing or duplicated in PJM or EIA (it lists them): no
hour is ever filled.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PJM = ROOT / "data" / "da_hrl_lmps.csv"
EIA_FUEL = ROOT / "data" / "raw" / "eia" / "pjm_fuel_type_hourly_2019-04-30_2019-06-03.csv"
EIA_DEMAND = ROOT / "data" / "raw" / "eia" / "pjm_demand_hourly_2019-04-30_2019-06-03.csv"
OUT = {"A": ROOT / "data" / "grid_pjm_comed_2019.csv", "aC": ROOT / "data" / "grid_carbon_aC.csv"}
START, END = pd.Timestamp("2019-05-01 00:00"), pd.Timestamp("2019-06-03 00:00")   # hour beginning, inclusive
PNODE, PTYPE = "COMED", "ZONE"

LB_PER_MWH = 0.45359237e-3          # 1 lb/MWh in kg/kWh
EF_LB_PER_MWH = {                   # per EIA-930 fuel code; codes not listed (NUC, WAT, SUN, WND) emit 0
    "A": {"COL": 2123.128, "NG": 879.228, "OIL": 1586.061, "OTH": 1160.7},    # eGRID2019 PJM; OTH residual
    "aC": {"COL": 2257.0, "NG": 976.0, "OIL": 1586.061, "OTH": 1160.7},       # EIA 2019 U.S. coal / gas
}


def hour_check(t: pd.Series, name: str) -> list[str]:
    """Problems of an hourly UTC index on [START, END]: missing and duplicated hours."""
    t = t[(t >= START) & (t <= END)]
    full = pd.date_range(START, END, freq="h")
    miss = full.difference(pd.DatetimeIndex(t))
    dup = t[t.duplicated()].unique()
    out = []
    if len(miss):
        out.append(f"{name}: {len(miss)} missing hours: {', '.join(str(x) for x in miss[:50])}"
                   + (" ..." if len(miss) > 50 else ""))
    if len(dup):
        out.append(f"{name}: {len(dup)} duplicated hours: {', '.join(str(x) for x in dup[:50])}")
    return out


def pjm_prices(path: Path = PJM) -> pd.Series:
    p = pd.read_csv(path)
    p = p[(p["pnode_name"] == PNODE) & (p["type"] == PTYPE)]
    if "row_is_current" in p.columns:
        p = p[p["row_is_current"].astype(str).str.lower() == "true"]
    t = pd.to_datetime(p["datetime_beginning_utc"], format="%m/%d/%Y %I:%M:%S %p")
    return pd.Series(p["total_lmp_da"].to_numpy(float) / 1000.0, index=t, name="elec_price_per_kWh").sort_index()


def carbon(method: str) -> pd.Series:
    e = pd.read_csv(EIA_FUEL, parse_dates=["hour_beginning_utc"])
    gen = e.pivot(index="hour_beginning_utc", columns="fueltype", values="value_MWh")     # end-1h shift
    ef = EF_LB_PER_MWH[method]
    emis = sum(gen[f] * ef.get(f, 0.0) * LB_PER_MWH for f in gen.columns)             # t CO2 per hour
    if method == "A":
        denom = gen.sum(axis=1)
    else:
        d = pd.read_csv(EIA_DEMAND, parse_dates=["hour_beginning_utc"]).set_index("hour_beginning_utc")["demand_MWh"]
        denom = d.reindex(gen.index)
    return (emis / denom).rename("carbon_intensity_kgCO2_per_kWh")


def main(method: str = "A", out: Path | None = None) -> None:
    out = out or OUT[method]
    price, ci = pjm_prices(), carbon(method)
    problems = hour_check(price.index.to_series(), "PJM") + hour_check(ci.index.to_series(), "EIA")
    if problems:
        sys.exit("STOP, nothing written:\n  " + "\n  ".join(problems))
    hours = pd.date_range(START, END, freq="h")
    g = pd.DataFrame({"timestamp_utc": hours, "elec_price_per_kWh": price.reindex(hours).to_numpy(),
                      "carbon_intensity_kgCO2_per_kWh": ci.reindex(hours).to_numpy()})
    if g.isna().any().any():
        sys.exit(f"STOP, nothing written: NaN in {g.columns[g.isna().any()].tolist()}")
    g.to_csv(out, index=False)
    print(f"{len(g)} hours {START} .. {END} (carbon {method}) -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--carbon", choices=["A", "aC"], default="A")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    main(a.carbon, a.out)
