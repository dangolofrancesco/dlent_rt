"""
Fill the results cache for every result of the thesis (then the notebooks only read it):

    python scripts/run_experiments.py                 # all (5 seeds): main, 16 scenarios, Pareto, cluster, Test 1, full trace
    python scripts/run_experiments.py main scenarios  # some groups only
    DLENT_DATA=synthetic DLENT_WORKERS=4 python scripts/run_experiments.py main

Groups: main, scenarios, pareto, cluster, test1, full.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dlent_rt.config import scenario_names                                       # noqa: E402
from dlent_rt.experiments import MODELS, SEEDS, lambda_overrides, run_grid      # noqa: E402

RHO = [0, 0.1, 0.1266, 0.1604, 0.2031, 0.2572, 0.3257, 0.4125, 0.5223, 0.6615, 0.8377, 1.061, 1.343, 1.701, 2.154,
       2.728, 3.455, 4.375, 5.541, 10]

GROUPS = {
    "main": lambda: run_grid(MODELS, ["S-none"], SEEDS),
    "scenarios": lambda: run_grid(MODELS, scenario_names()[1:], SEEDS),
    "pareto": lambda: [run_grid(MODELS, ["S-none"], SEEDS, overrides=lambda_overrides(r), refs=False) for r in RHO],
    "cluster": lambda: [run_grid(["DLENT-RT", "NOLEARN", "GREEDY"], ["S-none", "load +50% t*240"], SEEDS,
                                 overrides={"capacity": {"f": f}}) for f in (0.5, 0.75, 1.0)],
    "test1": lambda: run_grid(["DLENT-RT"], ["S-none", "load +50% t*240", "bids x1.3 t*215", "bids x0.5 t*200",
                                             "alt t*96"], SEEDS,
                              overrides={"tests": {"test1": {"reject_duration": "trace"}}}, refs=False),
    "full": lambda: run_grid(["DLENT-RT", "THEO", "NOLEARN", "GREEDY"], ["S-none"], SEEDS,
                             overrides={"data": {"stream_hours": None}}),
}

if __name__ == "__main__":
    for g in sys.argv[1:] or list(GROUPS):
        print(f"== {g}", flush=True)
        GROUPS[g]()
    print("done: results/ is filled")
