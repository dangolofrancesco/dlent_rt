"""
One experiment cell = (configuration, seed, scenario). `make_instance(cfg)` loads the data and runs Phase 0 (both
cached in-process: the data depend only on the data keys, Phase 0 also on the seed and the economics), then builds
the stream with the scenario. `run_model(cfg)` runs the online model on it.

    inst = make_instance(load_config(model="DLENT-RT", scenario="bids x0.5 t*200"))
    res = run_model(inst.cfg, inst)
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np

from .config import Config, resolve_path
from .data import Dataset, load_dataset
from .models.core.stream import StreamData
from .models.dlent import DLENTModel, RunResult
from .phase0 import PhaseState, run_phase0

DATA_KEYS = ("data", "time", "hardware", "limits", "capacity")
PHASE0_KEYS = DATA_KEYS + ("run", "energy_model", "bid", "normalization", "objective", "grid", "constants", "lp",
                           "confidence", "online")
_DS: dict = {}
_P0: dict = {}


def config_hash(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def data_fingerprint(cfg: Config) -> dict:
    """Size and modification time of the data files (a new file gives new cache keys)."""
    out = {}
    for k in ("batch_csv", "grid_csv"):
        p = resolve_path(getattr(cfg.data, k))
        out[k] = [p.stat().st_size, int(p.stat().st_mtime)] if p.exists() else None
    return out


def _key(cfg: Config, keys) -> str:
    d = cfg.to_dict()
    return config_hash([{k: d[k] for k in keys}, data_fingerprint(cfg)])


def get_dataset(cfg: Config) -> Dataset:
    k = _key(cfg, DATA_KEYS)
    if k not in _DS:
        _DS[k] = load_dataset(cfg)
    return _DS[k]


def get_phase0(cfg: Config, ds: Dataset) -> PhaseState:
    k = _key(cfg, PHASE0_KEYS)
    if k not in _P0:
        _P0[k] = run_phase0(ds, cfg)
    return _P0[k]


@dataclass
class Instance:
    cfg: Config
    ds: Dataset
    state0: PhaseState
    model: DLENTModel           # holds the stream (S), its hours, type ids and realised terms (J); not yet run

    @property
    def S(self) -> StreamData:
        return self.model.S

    @property
    def J(self):
        return self.model.J

    @property
    def hours(self) -> np.ndarray:
        return self.model.hours

    @property
    def horizon_h(self) -> float:
        return self.model.horizon_h


def make_instance(cfg: Config) -> Instance:
    ds = get_dataset(cfg)
    st0 = get_phase0(cfg, ds)
    return Instance(cfg=cfg, ds=ds, state0=st0, model=DLENTModel(ds, st0, cfg))


def run_model(cfg: Config, inst: Instance | None = None) -> RunResult:
    """Run the online model of `cfg` (on `inst`'s stream when given; it must come from the same data and seed)."""
    inst = make_instance(cfg) if inst is None else inst
    return DLENTModel(inst.ds, inst.state0, cfg, stream=inst.S).run()


def to_json_dict(res: RunResult) -> dict:
    return asdict(res)
