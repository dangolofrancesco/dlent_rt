"""
Write a synthetic job file and grid file in the SAME format as the real ones (data/README.md), so every notebook
runs without the Google trace:

    python scripts/data/make_synthetic.py            # -> data/synthetic/batch_synthetic.csv, grid_synthetic.csv
    DLENT_DATA=synthetic jupyter lab                 # configs/synthetic.yaml points the config at these files

The numbers are NOT the thesis results: the generator only mimics the shape of the trace (lognormal requests and
durations, a mild daily cycle with bursty hours, Google's five priority tiers, an hourly price and carbon series).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
T0 = pd.Timestamp("2019-05-01 07:00", tz="UTC")


def jobs(days: float, rate: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    H = int(days * 24)
    hour = np.arange(H)
    lam = rate * (1 + 0.10 * np.sin(2 * np.pi * (hour % 24) / 24)) * np.where(rng.random(H) < 0.05, 1.3, 1.0)
    n_h = rng.poisson(lam)
    t = np.concatenate([h + np.sort(rng.random(k)) for h, k in zip(hour, n_h)])     # hours from T0
    n = t.size
    tier = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.35, 0.40, 0.05, 0.15, 0.05])
    sc = rng.choice([0, 1, 2, 3], size=n, p=[0.45, 0.30, 0.20, 0.05])
    z = rng.standard_normal(n)
    cpu = np.exp(np.log(0.003) + 1.2 * z)
    ram = np.exp(np.log(0.002) + 1.2 * (0.8 * z + 0.6 * rng.standard_normal(n)))
    eff = np.minimum(np.exp(np.log(0.25) + 1.3 * rng.standard_normal(n)), 30.0)
    span = eff * rng.uniform(1.0, 2.5, n)
    return pd.DataFrame({
        "collection_id": np.arange(1, n + 1),
        "arrival_utc": (T0 + pd.to_timedelta(t * 3600, unit="s")).astype(str),
        "priority_tier": tier, "scheduling_class": sc,
        "CPU": cpu, "RAM": ram, "duration": span, "CPU_hours_real": cpu * eff,
    })


def grid(days: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 1)
    H = int(days * 24) + 48
    ts = T0.floor("D") + pd.to_timedelta(np.arange(H), unit="h")
    hod = ts.hour.to_numpy()
    price = 0.028 + 0.010 * np.sin(2 * np.pi * (hod - 10) / 24) + 0.003 * rng.standard_normal(H)
    ci = 0.45 + 0.05 * np.sin(2 * np.pi * (hod - 4) / 24) + 0.02 * rng.standard_normal(H)
    return pd.DataFrame({"timestamp_utc": ts.tz_localize(None).astype(str),
                         "elec_price_per_kWh": np.maximum(price, 0.005),
                         "carbon_intensity_kgCO2_per_kWh": np.maximum(ci, 0.1)})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=float, default=31.0)
    ap.add_argument("--rate", type=float, default=150.0, help="mean arrivals per hour")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "synthetic")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    J = jobs(a.days, a.rate, a.seed)
    J.to_csv(a.out / "batch_synthetic.csv", index=False)
    grid(a.days, a.seed).to_csv(a.out / "grid_synthetic.csv", index=False)
    print(f"wrote {len(J):,} jobs and the grid series to {a.out}")


if __name__ == "__main__":
    main()
