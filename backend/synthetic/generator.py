"""Synthetic scenario generator (Option A: anomalies injected into a generated normal baseline).

Baseline = learned weekly profile (2018) + block-bootstrapped real residual days (same weekday, detrended),
so cross-sensor correlation and temporal structure stay realistic. PUMP_1 comes from the same real day.
Every output row set is labelled source='synthetic'.
"""
import sys
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import MODELS_DIR, PROJECT_ROOT  # noqa: E402
from app.features.engine import weekly_slot  # noqa: E402
from app.features.zones import ZONES  # noqa: E402
from app.ingestion.loader import load_group  # noqa: E402

STEPS_PER_DAY = 288
RUN_DAYS = 21
EVENT_START_DAY = 14         # first 14 days are normal: 7 days of history + 7 fully-referenced normal days

# Effect calibration estimated from real BattLeDIM leak labels (2018 and 2019 agree):
#   network-mean pressure falls ~0.010 m per m3/h leak; inflow rises ~1.1 m3/h per m3/h leak.
# Assumption: leak zone feels the full effect, other zones feel OTHER_ZONE_WEIGHT of it.
OTHER_ZONE_WEIGHT = 0.4
K_PRESSURE_LEAK_ZONE = 0.010 / ((1 + 3 * OTHER_ZONE_WEIGHT) / 4)   # = 0.018 m per m3/h
INFLOW_GAIN = 1.1
CONSUMPTION_PRESSURE_WEIGHT = 0.7   # demand surge / night use: uniform pressure effect, all zones

PRESSURE = [s for z in ZONES.values() for s in z]
SCENARIOS = [
    "small_leak", "gradual_leak", "burst", "high_consumption",
    "sensor_fault", "missing_data", "night_consumption",
]


@dataclass
class Event:
    scenario: str
    run_id: str
    start: pd.Timestamp
    end: pd.Timestamp
    zone: str = "All"
    sensors: list = field(default_factory=list)
    magnitude: float = np.nan      # peak extra flow, m3/h (leaks/consumption) or hours (faults)
    notes: str = ""


class BaselineBuilder:
    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        fp = joblib.load(MODELS_DIR / "feature_profile.joblib")
        self.profile = fp.profile
        f18 = pd.read_pickle(PROJECT_ROOT / "data/processed/features_2018.pkl")
        self.cols = list(self.profile.columns)                      # 33 pressure + p227 + p235 + T1
        res = f18[[f"res_{c}" for c in self.cols]].copy()
        res.columns = self.cols
        trend = res.rolling(7 * STEPS_PER_DAY, center=True, min_periods=STEPS_PER_DAY).mean()
        detr = res - trend                                         # removes slow real-leak drift
        pump = load_group("flow", 2018)["PUMP_1"]
        self.days: dict[int, list] = {w: [] for w in range(7)}
        for d, g in detr.groupby(detr.index.date):
            if len(g) == STEPS_PER_DAY and not g.isna().any().any():
                p = pump.loc[g.index]
                self.days[pd.Timestamp(d).dayofweek].append((g.to_numpy(), p.to_numpy()))

    def build(self, start: pd.Timestamp, n_days: int = RUN_DAYS) -> pd.DataFrame:
        """Normal-behaviour baseline starting on `start` (a Monday)."""
        idx = pd.date_range(start, periods=n_days * STEPS_PER_DAY, freq="5min")
        out = np.empty((len(idx), len(self.cols)))
        pump = np.empty(len(idx))
        for d in range(n_days):
            sl = slice(d * STEPS_PER_DAY, (d + 1) * STEPS_PER_DAY)
            w = idx[sl.start].dayofweek
            blk, p = self.days[w][self.rng.integers(len(self.days[w]))]
            exp = self.profile.loc[weekly_slot(idx[sl])].to_numpy()
            out[sl], pump[sl] = exp + blk, p
        df = pd.DataFrame(out, index=idx, columns=self.cols)
        df["PUMP_1"] = pump
        return df


# ---------------------------------------------------------------- effects
def _pressure_drop(df: pd.DataFrame, q: np.ndarray, zone: str | None, weight_other: float, k: float) -> None:
    """Subtract k*q from pressure sensors; `zone` gets weight 1, others weight_other (None = uniform)."""
    for z, sensors in ZONES.items():
        w = 1.0 if (zone is None or z == zone) else weight_other
        df[sensors] = df[sensors].to_numpy() - (k * w * q)[:, None]


def _add_inflow(df: pd.DataFrame, extra: np.ndarray) -> None:
    a, b = df["p227"].to_numpy(), df["p235"].to_numpy()
    share = a / np.clip(a + b, 1e-6, None)
    df["p227"] = a + extra * share
    df["p235"] = b + extra * (1 - share)


def inject_leak(df: pd.DataFrame, q: np.ndarray, zone: str) -> None:
    _pressure_drop(df, q, zone, OTHER_ZONE_WEIGHT, K_PRESSURE_LEAK_ZONE)
    _add_inflow(df, INFLOW_GAIN * q)


def inject_consumption(df: pd.DataFrame, extra: np.ndarray) -> None:
    """Extra withdrawal, spread over all zones (no single leak location)."""
    _pressure_drop(df, extra, None, 1.0, CONSUMPTION_PRESSURE_WEIGHT * K_PRESSURE_LEAK_ZONE)
    _add_inflow(df, extra)


# ---------------------------------------------------------------- scenarios
def make_run(builder: BaselineBuilder, scenario: str, run_idx: int, global_idx: int) -> tuple[pd.DataFrame, Event]:
    rng = builder.rng
    start_ts = pd.Timestamp("2019-01-07") + pd.Timedelta(days=RUN_DAYS * global_idx)   # always a Monday
    df = builder.build(start_ts)
    n = len(df)
    run_id = f"{scenario}_{run_idx:02d}"
    t0 = EVENT_START_DAY * STEPS_PER_DAY + int(rng.integers(0, STEPS_PER_DAY))        # random time of day
    t_end = n
    zone = str(rng.choice(list(ZONES)))
    q = np.zeros(n)
    ev = Event(scenario, run_id, df.index[t0], df.index[-1], zone=zone)
    hours = df.index.hour.to_numpy()

    if scenario == "small_leak":
        mag = rng.uniform(3, 8); q[t0:] = mag
        inject_leak(df, q, zone); ev.magnitude = mag
    elif scenario == "gradual_leak":
        mag = rng.uniform(8, 25); ramp = int(rng.uniform(2, 4) * STEPS_PER_DAY)
        q[t0:] = mag; q[t0:t0 + ramp] = np.linspace(0, mag, ramp)[: n - t0]
        inject_leak(df, q, zone); ev.magnitude = mag; ev.notes = f"ramp {ramp / STEPS_PER_DAY:.1f} d"
    elif scenario == "burst":
        mag = rng.uniform(20, 40); dur = int(rng.uniform(1.5, 3) * STEPS_PER_DAY)
        t_end = min(n, t0 + dur); q[t0:t_end] = mag
        inject_leak(df, q, zone); ev.magnitude = mag; ev.end = df.index[t_end - 1]
        ev.notes = "repaired at end"
    elif scenario == "high_consumption":
        a = rng.uniform(0.15, 0.35); dur = int(rng.uniform(2, 4) * STEPS_PER_DAY)
        t_end = min(n, t0 + dur)
        base_in = (df["p227"] + df["p235"]).to_numpy()
        extra = np.zeros(n); day = (hours >= 6) & (hours < 22)
        extra[t0:t_end] = (a * base_in * day)[t0:t_end]
        inject_consumption(df, extra); ev.zone = "All"; ev.magnitude = float(extra.max())
        ev.end = df.index[t_end - 1]; ev.notes = f"+{a:.0%} daytime (06-22h) demand"
    elif scenario == "sensor_fault":
        pool = [s for s in PRESSURE if s != "n215"] + ["p227", "p235"]
        sensor = str(rng.choice(pool)); dur = int(rng.uniform(1, 2.5) * STEPS_PER_DAY)
        t_end = min(n, t0 + dur)
        df.loc[df.index[t0:t_end], sensor] = df[sensor].iloc[t0]       # stuck at last value
        ev.zone, ev.sensors, ev.magnitude = "Sensor", [sensor], dur / 12
        ev.end = df.index[t_end - 1]; ev.notes = "stuck/frozen value"
    elif scenario == "missing_data":
        k = int(rng.integers(3, 7)); sensors = list(rng.choice(PRESSURE + ["p227", "p235"], k, replace=False))
        t_end = min(n, t0 + 3 * STEPS_PER_DAY)
        for s in sensors:
            for _ in range(int(rng.integers(4, 9))):
                a = int(rng.integers(t0, t_end - 100)); b = a + int(rng.integers(24, 97))   # 2-8 h gaps
                df.iloc[a:b, df.columns.get_loc(s)] = np.nan
        df.iloc[t0:t_end] = df.iloc[t0:t_end].mask(rng.random((t_end - t0, df.shape[1])) < 0.01)
        ev.zone, ev.sensors, ev.magnitude = "Sensor", [str(s) for s in sensors], k
        ev.end = df.index[t_end - 1]; ev.notes = "2-8 h dropouts + 1% random NaN"
    elif scenario == "night_consumption":
        mag = rng.uniform(8, 40); nights = int(rng.integers(3, 6))
        night = (hours >= 1) & (hours < 5)
        extra = np.zeros(n)
        day0 = t0 // STEPS_PER_DAY + (0 if hours[t0] < 1 else 1)          # first full night after start
        for d in range(day0, min(day0 + nights, n // STEPS_PER_DAY)):
            sl = slice(d * STEPS_PER_DAY, (d + 1) * STEPS_PER_DAY)
            extra[sl] = mag * night[sl]
        inject_consumption(df, extra); ev.zone = "All"; ev.magnitude = mag
        last = int(np.flatnonzero(extra)[-1]); ev.start = df.index[int(np.flatnonzero(extra)[0])]; ev.end = df.index[last]
        ev.notes = f"+{mag:.1f} m3/h between 01:00-05:00 for {nights} nights"
        t0 = int(np.flatnonzero(extra)[0]); t_end = last + 1
    else:
        raise ValueError(scenario)

    df["is_anomaly"] = 0
    df.iloc[t0:t_end, df.columns.get_loc("is_anomaly")] = 1
    df["scenario"] = scenario
    df["run_id"] = run_id
    df["source"] = "synthetic"
    return df, ev


def generate_all(runs_per_scenario: int = 10, seed: int = 42):
    builder = BaselineBuilder(seed)
    runs, events, g = {}, [], 0
    for sc in SCENARIOS:
        for i in range(runs_per_scenario):
            df, ev = make_run(builder, sc, i, g)
            runs[ev.run_id] = df; events.append(ev); g += 1
    return runs, pd.DataFrame([e.__dict__ for e in events])
