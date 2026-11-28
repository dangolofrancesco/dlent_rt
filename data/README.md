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
| carbon_intensity_kgCO2_per_kWh | hourly CO2 intensity of PJM's generation (method A below) |

Coverage: every UTC hour from 2019-05-01 00:00 to 2019-06-03 00:00 (the trace ends 1 June 07:00 UTC; jobs run up to
24 h). `scripts/data/fill_grid.py` (copying 30-31 May into 1-3 June) is no longer used: the PJM download covers the
window.

### Carbon intensity: method A

EIA-930 hourly net generation by energy source for the balancing authority PJM (EIA API v2, route
electricity/rto/fuel-type-data, frequency hourly = UTC; key EIA_API_KEY or EIA in .env):

```bash
python scripts/data/fetch_eia.py      # -> data/raw/eia/pjm_fuel_type_hourly_2019-04-30_2019-06-03.csv
```

    intensity_t = sum_f gen_{f,t} EF_f / sum_f gen_{f,t}        (kgCO2/kWh; all 8 fuels in the denominator)

Direct (combustion) CO2 rates of PJM from EPA eGRID2019, sheet BA19, row PJM (lb/MWh x 0.45359237e-3 = kg/kWh):

| EIA-930 fuel | eGRID2019 field | lb/MWh | kg/kWh |
|---|---|---|---|
| COL coal | BACCO2RT | 2123.128 | 0.96303 |
| NG natural gas | BAGCO2RT | 879.228 | 0.39881 |
| OIL petroleum | BAOCO2RT | 1586.061 | 0.71943 |
| OTH other | residual (below) | 1160.7 | 0.52647 |
| NUC, WAT, SUN, WND | none | 0 | 0 |

"Other" (EIA-930 OTH: biomass, other fossil, other) has no eGRID fuel-specific rate. It is set so that eGRID's own 2019
PJM generation reproduces eGRID's PJM CO2 total: (BACO2AN x 2000 - coal, oil and gas CO2) / (BAGENABM + BAGENAOF +
BAGENAGT + BAGENAOP) = 1160.7 lb/MWh; with it, the PJM annual rate is exactly eGRID's 807.177 lb/MWh (0.3661 kg/kWh).
OTH is ~1% of PJM generation (OTH = 0 lowers the series by ~1%).

Time: an EIA-930 hour is labelled by its END; PJM's by its beginning (datetime_beginning_utc). The intensity of EIA
hour-ending t is assigned to hour-beginning t - 1 h (end-1h shift) before the merge.

The old hand-built file is matched within 1.9% by (a-C) (EIA 2019 U.S. coal 2,257 / gas 976 lb/MWh, emissions divided
by PJM demand); method A is used because it is the standard generation-based rate; the level difference is absorbed by
s_C. The hourly shape is not identical: normalised by its 0.9-quantile on H, A differs from (a-C) by 2.4% on average,
6.3% at p95 and 17% at most (results/data_check/report.md).

Sources:
- EIA-930 Hourly Electric Grid Monitor: https://www.eia.gov/electricity/930-content/about.html and the API
  https://www.eia.gov/opendata/
- EPA eGRID2019 data (BA19 sheet): https://www.epa.gov/sites/default/files/2021-02/egrid2019_data.xlsx; technical
  guide: https://www.epa.gov/sites/default/files/2021-02/documents/egrid2019_technical_guide.pdf
- EIA Today in Energy (2019 U.S. coal / gas lb/MWh, variant a-C only): https://www.eia.gov/todayinenergy/detail.php?id=48296

## Synthetic data

`python scripts/data/make_synthetic.py` writes `data/synthetic/batch_synthetic.csv` and `grid_synthetic.csv` in the
formats above; `DLENT_DATA=synthetic` makes the code read them (`configs/synthetic.yaml`).
