import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def small_data(tmp_path_factory):
    """A small synthetic data set (9.5 days, 150 arrivals per hour) in the real files' format."""
    out = tmp_path_factory.mktemp("data")
    subprocess.run([sys.executable, str(ROOT / "scripts/data/make_synthetic.py"), "--days", "9.5", "--rate", "150",
                    "--out", str(out)], check=True, capture_output=True)
    return out


@pytest.fixture(scope="session")
def small_overrides(small_data):
    return {"data": {"batch_csv": str(small_data / "batch_synthetic.csv"),
                     "grid_csv": str(small_data / "grid_synthetic.csv"), "stream_hours": 48.0},
            "tests": {"timeout": {"first_hours": 24.0}}, "time": {"d_max_ratio_abort": 1.0}}
