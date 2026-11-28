"""
Run models on (scenario, seed) cells with an on-disk cache, for the notebooks.

    from dlent_rt.experiments import run_grid
    runs, refs = run_grid(models=["DLENT-RT", "NOLEARN"], scenarios=["S-none"], seeds=[42, 43])

Each run is stored as JSON under results/runs/ and reused when the same (model, scenario, seed, overrides,
configuration, data files) is asked again; the references (FLUID, UB) under results/refs/.
The seed sets run.seed: the bids of H and of the stream, the coins and the load resampling (the arrivals, requests
and durations come from the trace and are the same for every seed).
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .benchmarks import references
from .config import REPO_ROOT, deep_merge, load_config, scenario_names
from .instance import config_hash, data_fingerprint, make_instance, run_model, to_json_dict

SEEDS = [42, 43, 44, 45, 46]
MODELS = ["DLENT-RT", "THEO", "A_THIN", "A_ORACLE", "NOLEARN", "GREEDY"]


def results_dir() -> Path:
    d = Path(os.environ.get("DLENT_RESULTS", REPO_ROOT / "results"))
    for sub in ("runs", "refs"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d


def cell_config(model: str | None, scenario: str, seed: int, overrides: dict | None = None):
    return load_config(model=model, scenario=scenario, overrides=deep_merge(overrides or {}, {"run": {"seed": seed}}))


def _json(x):
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def run_one(model: str, scenario: str, seed: int, overrides: dict | None = None, force: bool = False) -> dict:
    cfg = cell_config(model, scenario, seed, overrides)
    key = config_hash(["run", model, scenario, seed, cfg.to_dict(), data_fingerprint(cfg)])
    path = results_dir() / "runs" / f"{key}.json"
    if path.exists() and not force:
        return json.loads(path.read_text())
    out = to_json_dict(run_model(cfg, make_instance(cfg)))
    out.update(model=model, scenario_name=scenario, overrides=overrides or {}, key=key)
    path.write_text(json.dumps(out, default=_json))
    return out


def refs_one(scenario: str, seed: int, overrides: dict | None = None, force: bool = False) -> dict:
    """FLUID / UB of a (scenario, seed) cell (independent of the model)."""
    cfg = cell_config(None, scenario, seed, overrides)
    d = cfg.to_dict()
    key = config_hash(["refs", scenario, seed, {k: v for k, v in d.items() if k not in
                                                ("model_name", "oracle", "thinning", "tests", "reinit", "learning",
                                                 "policy")}, data_fingerprint(cfg)])
    path = results_dir() / "refs" / f"{key}.json"
    if path.exists() and not force:
        return json.loads(path.read_text())
    out = references(make_instance(cfg))
    out.update(scenario_name=scenario, seed=seed, overrides=overrides or {})
    path.write_text(json.dumps(out, default=_json))
    return out


def _job(args):
    kind, a = args
    return run_one(*a) if kind == "run" else refs_one(*a)


def run_grid(models=MODELS, scenarios=("S-none",), seeds=SEEDS, overrides: dict | None = None,
             workers: int | None = None, refs: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run every (model, scenario, seed) (in parallel processes); returns (runs table, references table)."""
    jobs = [("run", (mo, sc, s, overrides)) for sc in scenarios for s in seeds for mo in models]
    if refs:
        jobs += [("ref", (sc, s, overrides)) for sc in scenarios for s in seeds]
    workers = workers or int(os.environ.get("DLENT_WORKERS", 0)) or max(1, min(len(jobs), (os.cpu_count() or 2) - 1))
    if workers == 1:
        outs = [_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(workers) as ex:
            outs = list(ex.map(_job, jobs, chunksize=1))
    runs = [o for (k, _), o in zip(jobs, outs) if k == "run"]
    rf = [o for (k, _), o in zip(jobs, outs) if k == "ref"]
    return runs_table(runs), pd.DataFrame(rf)


def runs_table(runs: list[dict]) -> pd.DataFrame:
    rows = []
    for r in runs:
        row = dict(model=r["model"], scenario=r["scenario_name"], seed=r["seed"])
        row.update(r["totals"])
        rows.append(row)
    return pd.DataFrame(rows)


def load_runs(models, scenarios, seeds=SEEDS, overrides=None) -> list[dict]:
    """Full run records (hourly series and phases) from the cache (runs the missing ones)."""
    run_grid(models, scenarios, seeds, overrides, refs=False)
    return [run_one(mo, sc, s, overrides) for sc in scenarios for s in seeds for mo in models]


def pareto_lambdas(rho: float) -> list[float]:
    """Weights (lambda1, lambda2, lambda3) on the axis rho = lambda3 / lambda1 with lambda1 = lambda2 (only the
    ratio matters); for rho > 1 (1 / rho, 1 / rho, 1)."""
    return [1.0, 1.0, rho] if rho <= 1 else [1.0 / rho, 1.0 / rho, 1.0]


def lambda_overrides(rho: float) -> dict:
    l1, l2, l3 = pareto_lambdas(rho)
    return {"objective": {"lambda1": l1, "lambda2": l2, "lambda3": l3}}


ALL_SCENARIOS = scenario_names
