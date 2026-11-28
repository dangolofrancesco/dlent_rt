"""
Configuration of DLENT-RT. One file holds the final model: configs/final.yaml. The other models of the thesis are
a few overrides of it (configs/models.yaml); the non-stationary scenarios are in configs/scenarios.yaml.

    cfg = load_config()                                   # the final model (DLENT-RT)
    cfg = load_config(model="THEO")                       # final.yaml + models.yaml["THEO"]
    cfg = load_config(overrides={"capacity": {"f": 0.75}})

Unknown keys raise (strict), so a typo in a YAML file cannot pass silently.
"""
from __future__ import annotations

import copy
from dataclasses import MISSING, asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "configs"


@dataclass(frozen=True)
class RunCfg:
    seed: int = 42                  # bids (seed + online.bid_seed_offset) and the coins (seed + thinning_seed_offset)


@dataclass(frozen=True)
class ColumnsCfg:
    collection_id: str = "collection_id"
    datetime: str = "arrival_utc"           # time-zone aware; converted to naive UTC (the grid's time base)
    priority: str = "priority_tier"         # Google tiers 1..5
    scheduling_class: str = "scheduling_class"
    requested_cpu: str = "CPU"              # SUM of the instances' first requests (machines)
    requested_ram: str = "RAM"
    duration_hours: str = "duration"        # job span; used only where the CPU request is 0
    cpu_hours_real: str = "CPU_hours_real"  # effective duration = CPU_hours_real / CPU request


@dataclass(frozen=True)
class DataCfg:
    batch_csv: str = "data/batch_v2_300k.csv"
    grid_csv: str = "data/grid_data_may_2019_filled.csv"
    columns: ColumnsCfg = field(default_factory=ColumnsCfg)
    h_days: float = 7.0                     # H = the jobs of the first 7 days
    stream_hours: Optional[float] = 360.0   # stream used after H; null = the whole trace


@dataclass(frozen=True)
class TimeCfg:
    tick_seconds: float = 1.0
    d_cap_hours: float = 24.0
    duration_floor_hours: float = 0.016667
    d_max_ratio_abort: float = 0.10


@dataclass(frozen=True)
class HardwareCfg:
    n_profiles: int = 32
    log_space: bool = True
    fit_on: str = "H"
    hw_floor: float = 1.0e-5


@dataclass(frozen=True)
class LimitsCfg:
    quota_share: float = 0.2
    quota_tol: float = 0.01
    xi_warn_threshold: float = 0.25


@dataclass(frozen=True)
class CapacityCfg:
    f: float = 0.5


@dataclass(frozen=True)
class EnergyModelCfg:
    machine_cores: float = 64
    machine_ram_gb: float = 256
    p_core: float = 15.0
    p_gb: float = 0.35
    pue: float = 1.10


@dataclass(frozen=True)
class BidCfg:
    gamma1: float = 0.0332
    gamma2: float = 0.00445
    sigma: float = 0.3
    sigma_update: str = "phase"            # phase | cumulative | fixed


@dataclass(frozen=True)
class NormalizationCfg:
    quantile: float = 0.90


@dataclass(frozen=True)
class ObjectiveCfg:
    lambda1: float = 1.0                   # customer value
    lambda2: float = 1.0                   # profit
    lambda3: float = 1.0                   # carbon


@dataclass(frozen=True)
class GridCfg:
    k_star: int = 128
    priority_classes: tuple = (1, 2, 3, 4, 5)


@dataclass(frozen=True)
class ConfidenceCfg:
    delta: Optional[float] = None          # used only by the paper's error parameters (THEO's p_U, diagnostics)
    delta_power: int = 3


@dataclass(frozen=True)
class ConstantsCfg:
    xi_override: Optional[float] = 0.001
    gamma_override: Optional[float] = 1.0
    r_max_quantile: float = 0.8


@dataclass(frozen=True)
class OracleCfg:
    kind: str = "live"                     # live | frozen


@dataclass(frozen=True)
class LpCfg:
    presolve: bool = True


@dataclass(frozen=True)
class ThinningCfg:
    mode: str = "virtual"                  # none | real | virtual (virtual = only inside Test 1)
    p: float = 0.25


@dataclass(frozen=True)
class Test1Cfg:
    enabled: bool = True
    warmup_hours: float = 24.0
    reject_duration: str = "estimated"     # estimated | trace


@dataclass(frozen=True)
class Test2Cfg:
    enabled: bool = True
    fac: float = 0.999


@dataclass(frozen=True)
class Test3Cfg:
    enabled: bool = True


@dataclass(frozen=True)
class TimeoutCfg:
    enabled: bool = True
    first_hours: float = 48.0


@dataclass(frozen=True)
class TestsCfg:
    enabled: bool = True
    L: Optional[float] = 28.26
    delta: float = 0.05
    c_gamma: float = 0.01
    warmup_hours: float = 6.0
    refresh_hours: float = 1.0
    refit_min_arrivals: int = 500
    test1: Test1Cfg = field(default_factory=Test1Cfg)
    test2: Test2Cfg = field(default_factory=Test2Cfg)
    test3: Test3Cfg = field(default_factory=Test3Cfg)
    timeout: TimeoutCfg = field(default_factory=TimeoutCfg)


@dataclass(frozen=True)
class ReinitCfg:
    min_window_hours: float = 6.0
    merge_after: tuple = ("timeout",)      # statistics merged after these ends, replaced after the others


@dataclass(frozen=True)
class PhaseTransitionCfg:
    n_min: int = 80


@dataclass(frozen=True)
class LearningCfg:
    enabled: bool = True


@dataclass(frozen=True)
class PolicyCfg:
    tau_zero: bool = False
    tau_schedule: Optional[list] = None    # [[t_hours, [tau_cpu, tau_ram] ($/machine/h)], ...]


@dataclass(frozen=True)
class OnlineCfg:
    bid_seed_offset: int = 1
    thinning_seed_offset: int = 2


@dataclass(frozen=True)
class ScenarioCfg:
    kind: str = "none"                     # none | bids | load | alt
    factor: float = 1.0
    t_star_hours: float = 240.0
    period_hours: float = 96.0


@dataclass(frozen=True)
class Config:
    model_name: str = "DLENT-RT"
    run: RunCfg = field(default_factory=RunCfg)
    data: DataCfg = field(default_factory=DataCfg)
    time: TimeCfg = field(default_factory=TimeCfg)
    hardware: HardwareCfg = field(default_factory=HardwareCfg)
    limits: LimitsCfg = field(default_factory=LimitsCfg)
    capacity: CapacityCfg = field(default_factory=CapacityCfg)
    energy_model: EnergyModelCfg = field(default_factory=EnergyModelCfg)
    bid: BidCfg = field(default_factory=BidCfg)
    normalization: NormalizationCfg = field(default_factory=NormalizationCfg)
    objective: ObjectiveCfg = field(default_factory=ObjectiveCfg)
    grid: GridCfg = field(default_factory=GridCfg)
    confidence: ConfidenceCfg = field(default_factory=ConfidenceCfg)
    constants: ConstantsCfg = field(default_factory=ConstantsCfg)
    oracle: OracleCfg = field(default_factory=OracleCfg)
    lp: LpCfg = field(default_factory=LpCfg)
    thinning: ThinningCfg = field(default_factory=ThinningCfg)
    tests: TestsCfg = field(default_factory=TestsCfg)
    reinit: ReinitCfg = field(default_factory=ReinitCfg)
    phase_transition: PhaseTransitionCfg = field(default_factory=PhaseTransitionCfg)
    learning: LearningCfg = field(default_factory=LearningCfg)
    policy: PolicyCfg = field(default_factory=PolicyCfg)
    online: OnlineCfg = field(default_factory=OnlineCfg)
    scenario: ScenarioCfg = field(default_factory=ScenarioCfg)

    def validate(self) -> "Config":
        assert self.oracle.kind in ("frozen", "live")
        assert self.thinning.mode in ("none", "real", "virtual")
        assert 0 < self.thinning.p <= 1
        assert self.tests.test1.reject_duration in ("estimated", "trace")
        assert self.bid.sigma_update in ("phase", "cumulative", "fixed")
        assert self.scenario.kind in ("none", "bids", "load", "alt")
        assert self.capacity.f > 0 and 0 < self.limits.quota_share <= 1
        assert self.grid.k_star >= 2 and self.hardware.n_profiles >= 1
        assert 0 < self.normalization.quantile < 1
        return self

    def to_dict(self) -> dict:
        return asdict(self)


def _from_dict(cls: type, data: dict, path: str = "") -> Any:
    known = {f.name: f for f in fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise ValueError(f"unknown config key(s) at '{path or 'root'}': {sorted(unknown)}")
    kw = {}
    for name, f in known.items():
        if name not in data:
            continue
        val = data[name]
        sub = f.default_factory if f.default_factory is not MISSING else None  # type: ignore
        sub_cls = type(sub()) if callable(sub) and is_dataclass(sub()) else None
        if sub_cls is not None and isinstance(val, dict):
            kw[name] = _from_dict(sub_cls, val, f"{path}.{name}".lstrip("."))
        elif isinstance(val, list) and name in ("priority_classes", "merge_after"):
            kw[name] = tuple(val)
        else:
            kw[name] = val
    return cls(**kw)


def deep_merge(base: dict, over: Optional[dict]) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def read_yaml(name: str | Path) -> dict:
    p = Path(name)
    if not p.is_absolute() and not p.exists():
        p = CONFIG_DIR / name
    with open(p) as fh:
        return yaml.safe_load(fh) or {}


def load_config(path: str | Path = "final.yaml", model: Optional[str] = None,
                overrides: Optional[dict] = None, scenario: Optional[str] = None) -> Config:
    """final.yaml, then the model's overrides, then the scenario, then `overrides`.
    Set DLENT_DATA=synthetic to read configs/synthetic.yaml on top (the synthetic data set)."""
    import os
    raw = read_yaml(path)
    if os.environ.get("DLENT_DATA", "") == "synthetic":
        raw = deep_merge(raw, read_yaml("synthetic.yaml"))
    if model is not None:
        models = read_yaml("models.yaml")
        if model not in models:
            raise KeyError(f"unknown model {model!r}; known: {list(models)}")
        raw = deep_merge(raw, models[model] or {})
        raw["model_name"] = model
    if scenario is not None:
        raw = deep_merge(raw, {"scenario": scenario_dict(scenario)})
    raw = deep_merge(raw, overrides)
    return _from_dict(Config, raw).validate()


def scenario_dict(name: str) -> dict:
    sc = read_yaml("scenarios.yaml")
    if name not in sc:
        raise KeyError(f"unknown scenario {name!r}; known: {list(sc)}")
    return dict(sc[name])


def scenario_names() -> list[str]:
    return list(read_yaml("scenarios.yaml"))


def resolve_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def default_config() -> Config:
    return load_config()
