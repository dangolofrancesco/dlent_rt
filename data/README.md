# Data

Nothing here is committed (see `.gitignore`). The code reads the two files named in `configs/final.yaml`.

## 1. Jobs: Google Cluster Trace v3 (2019) -> `data/batch_v2_300k.csv`

One row per job (cell a, May 2019):

| column | meaning |
|---|---|
| collection_id | job id |
| arrival_utc | first usage start, UTC with its time zone (trace t = 600 s is 2019-05-01 07:00 UTC) |
| priority_tier | Google tiers 1..5 (priority bin edges -1, 99, 115, 119, 359) |
| scheduling_class | 0..3 |
| CPU, RAM | SUM of the instances' first requests (normalised: 1.0 = the largest machine) |
| CPU_hours_real | sum over the instances of request x running span (effective duration = CPU_hours_real / CPU) |
| duration | first start to last end, hours (used only where the CPU request is 0) |

Sample: the N jobs with the smallest `FARM_FINGERPRINT(salt || collection_id)` among the jobs that start and end
inside the trace (a uniform, reproducible sample; a larger N is a superset). Build it with BigQuery credentials:

```bash
pip install -e ".[data]"
python scripts/data/fetch_v2.py dry                          # cost of the scans
python scripts/data/fetch_v2.py run 300000 data/raw/v2_300k
python scripts/data/build_v2.py data/raw/v2_300k data/batch_v2_300k.csv
```

## 2. Grid: PJM day-ahead prices + EIA carbon intensity -> `data/grid_data_may_2019_filled.csv`

| column | meaning |
|---|---|
| timestamp_utc | hour, UTC |
| elec_price_per_kWh | PJM day-ahead hourly LMP, $/MWh / 1000 |
| carbon_intensity_kgCO2_per_kWh | EIA hourly grid carbon intensity of the region |

`scripts/data/fill_grid.py` fills the missing hours (1-3 June) so the file covers the whole trace window.

## Synthetic data

`python scripts/data/make_synthetic.py` writes `data/synthetic/batch_synthetic.csv` and `grid_synthetic.csv` in the
formats above; `DLENT_DATA=synthetic` makes the code read them (`configs/synthetic.yaml`).
