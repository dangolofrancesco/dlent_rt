"""
Download EIA-930 hourly net generation by energy source for one balancing authority (the Hourly Electric Grid
Monitor), from the EIA API v2, into data/raw/eia/.

    python scripts/data/fetch_eia.py                                   # PJM, hour-ending 2019-04-30 00 -> 2019-06-03 01 UTC (hour-beginning to 06-03 00 after the end-1h shift)
    python scripts/data/fetch_eia.py PJM 2019-04-30T00 2019-06-03T01   # respondent, start, end (UTC hours, inclusive)
    python scripts/data/fetch_eia.py PJM 2019-04-30T00 2019-06-03T01 demand   # hourly demand (D), for the check only

API route: electricity/rto/fuel-type-data, frequency "hourly" (= UTC; "local-hourly" would be the BA's local time),
data column "value" (net generation, MWh in the hour), facets respondent = the BA, all fuel types (EIA-930 codes:
COL coal, NG natural gas, NUC nuclear, OIL petroleum, WAT hydro, SUN solar, WND wind, OTH other; later years add
battery / pumped-storage codes). The EIA-930 period is the hour ENDING at the timestamp; the file keeps EIA's
"period" as is and adds hour_ending_utc and hour_beginning_utc (= hour_ending - 1 h) so the merge with PJM
(datetime_beginning_utc) is explicit.

Key: EIA_API_KEY in .env, falling back to EIA. The key is sent as a query parameter and NEVER printed or written: error
messages report only the HTTP status and EIA's error text. Get a free key at https://www.eia.gov/opendata/register.php.

Outputs (data/raw/eia/):
  <ba>_fuel_type_hourly_<start>_<end>.csv   one row per (hour, fuel): period, respondent, fueltype, type_name,
                                            value_MWh, value_units, hour_ending_utc, hour_beginning_utc
  <ba>_fuel_type_hourly_<start>_<end>.meta.json   route, facets, rows, download time (no key)
  <ba>_demand_hourly_<start>_<end>.csv      ("demand") period, respondent, demand_MWh, value_units, hour_*_utc

The carbon intensity (method A, data/README.md) is computed from the fuel file by scripts/data/build_grid.py.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "raw" / "eia"
URL = "https://api.eia.gov/v2/electricity/rto/fuel-type-data/data/"
URL_REGION = "https://api.eia.gov/v2/electricity/rto/region-data/data/"
PAGE = 5000                       # EIA API v2 maximum rows per request


def api_key() -> str:
    load_dotenv(ROOT / ".env")
    key = os.environ.get("EIA_API_KEY") or os.environ.get("EIA")
    if not key:
        sys.exit("No EIA key: set EIA_API_KEY (or EIA) in .env, or download the file by hand (see data/README.md).")
    return key


def get_all(url: str, params: dict) -> list[dict]:
    """Every row of an EIA API v2 data request (pages of PAGE rows); the key is added here and never shown."""
    key, rows, offset = api_key(), [], 0
    while True:
        p = {"api_key": key, "frequency": "hourly", "data[0]": "value", **params, "offset": offset, "length": PAGE}
        try:
            r = requests.get(url, params=p, timeout=120)
        except requests.RequestException as e:          # the message may contain the URL (and the key): drop it
            sys.exit(f"EIA request failed ({type(e).__name__}); no response received")
        body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        if r.status_code != 200 or "response" not in body:
            sys.exit(f"EIA API error: HTTP {r.status_code}: {str(body.get('error', body))[:300]}")
        res = body["response"]
        data = res.get("data", [])
        rows += data
        total = int(res.get("total", 0))
        print(f"  offset {offset}: {len(data)} rows (total {total})")
        offset += len(data)
        if not data or offset >= total:
            break
        time.sleep(0.5)
    return rows


def hours(df: pd.DataFrame) -> pd.DataFrame:
    df["hour_ending_utc"] = pd.to_datetime(df["period"], format="%Y-%m-%dT%H")
    df["hour_beginning_utc"] = df["hour_ending_utc"] - pd.Timedelta(hours=1)
    return df


def fetch(respondent: str, start: str, end: str) -> pd.DataFrame:
    """Net generation by energy source (MWh per hour, one row per hour and fuel)."""
    rows = get_all(URL, {"facets[respondent][]": respondent, "start": start, "end": end,
                         "sort[0][column]": "period", "sort[0][direction]": "asc",
                         "sort[1][column]": "fueltype", "sort[1][direction]": "asc"})
    df = pd.DataFrame(rows)
    df = df.rename(columns={"value": "value_MWh", "value-units": "value_units", "type-name": "type_name"})
    df["value_MWh"] = pd.to_numeric(df["value_MWh"], errors="coerce")
    df = hours(df)
    keep = ["period", "respondent", "fueltype", "type_name", "value_MWh", "value_units", "hour_ending_utc",
            "hour_beginning_utc"]
    return df[[c for c in keep if c in df.columns]].sort_values(["hour_ending_utc", "fueltype"]).reset_index(drop=True)


def fetch_demand(respondent: str, start: str, end: str) -> pd.DataFrame:
    """Hourly demand (EIA-930 type D, MWh per hour). Not used by the grid file (method A divides by generation); kept
    for the check against the old hand-built series (results/data_check/report.md, variant a-C)."""
    rows = get_all(URL_REGION, {"facets[respondent][]": respondent, "facets[type][]": "D", "start": start, "end": end,
                                "sort[0][column]": "period", "sort[0][direction]": "asc"})
    df = pd.DataFrame(rows).rename(columns={"value": "demand_MWh", "value-units": "value_units"})
    df["demand_MWh"] = pd.to_numeric(df["demand_MWh"], errors="coerce")
    df = hours(df)
    return df[["period", "respondent", "demand_MWh", "value_units", "hour_ending_utc", "hour_beginning_utc"]]


def main(respondent: str = "PJM", start: str = "2019-04-30T00", end: str = "2019-06-03T01", what: str = "fuel") -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    kind = "demand" if what == "demand" else "fuel_type"
    stem = f"{respondent.lower()}_{kind}_hourly_{start[:10]}_{end[:10]}"
    t0 = time.time()
    df = fetch_demand(respondent, start, end) if what == "demand" else fetch(respondent, start, end)
    df.to_csv(OUT / f"{stem}.csv", index=False)
    meta = dict(source="EIA-930 Hourly Electric Grid Monitor, EIA API v2",
                route=URL_REGION if what == "demand" else URL, frequency="hourly (UTC)", respondent=respondent,
                start=start, end=end, period_convention="hour ending (UTC)", rows=len(df),
                downloaded_utc=pd.Timestamp.now("UTC").isoformat(), seconds=round(time.time() - t0, 1))
    if what != "demand":
        meta["fuel_types"] = sorted(df["fueltype"].unique().tolist())
    (OUT / f"{stem}.meta.json").write_text(json.dumps(meta, indent=2))
    print(f"{len(df)} rows -> {OUT / (stem + '.csv')}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
