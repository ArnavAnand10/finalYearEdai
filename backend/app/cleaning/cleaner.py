"""Causal cleaning of sensor series.

Every rule only looks at the current and past readings, so the same code
works for offline training data and for streaming data.

Quality flags: ok | frozen | outlier | imputed | missing
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

OK, FROZEN, OUTLIER, IMPUTED, MISSING = "ok", "frozen", "outlier", "imputed", "missing"


@dataclass
class CleaningConfig:
    frozen_min_run: int = 72            # 6 h at 5 min
    hampel_window: int = 12             # past 1 h
    # Deliberately loose: on BattLeDIM, tighter settings flagged real pump-switch responses
    # (pressure n54/n429) and the 3-5 AM minimum-night-flow dip (p227/p235). This only catches wild jumps.
    hampel_n_sigma: float = 20.0
    scale_floor_frac: float = 0.10      # min scale = frac * series std (avoids zero-MAD false flags)
    max_ffill_steps: int = 6            # short gaps: carry last good value (30 min)
    min_value: dict = field(default_factory=lambda: {"pressure": 0.0, "flow": 0.0, "level": 0.0, "demand": 0.0})
    # sensors where a constant 0 is a valid state (PUMP_1 = tank-filling pump, off when tank is full)
    zero_is_valid: tuple = ("PUMP_1",)
    # sensors skipped by the spike filter because on/off steps are real (PUMP_1)
    skip_hampel: tuple = ("PUMP_1",)


def build_profile(clean: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """Typical value per (weekday, hour) and sensor, from readings flagged ok.
    Fit on the training year only."""
    ok = clean.where(flags == OK)
    key = [ok.index.dayofweek, ok.index.hour]
    return ok.groupby(key).median()


def _frozen_mask(s: pd.Series, min_run: int, exempt_zero: bool) -> pd.Series:
    """True from the min_run-th identical reading onward (causal)."""
    run_id = (s != s.shift()).cumsum()
    pos_in_run = s.groupby(run_id).cumcount() + 1
    mask = pos_in_run >= min_run
    if exempt_zero:
        mask &= s != 0
    return mask & s.notna()


def _hampel_mask(s: pd.Series, window: int, n_sigma: float, floor: float) -> pd.Series:
    """Compare each point to the median of the PREVIOUS `window` points."""
    past = s.shift(1)
    med = past.rolling(window, min_periods=window // 2).median()
    q75 = past.rolling(window, min_periods=window // 2).quantile(0.75)
    q25 = past.rolling(window, min_periods=window // 2).quantile(0.25)
    scale = ((q75 - q25) / 1.349).clip(lower=floor)
    return ((s - med).abs() > n_sigma * scale) & med.notna()


def clean_series(
    s: pd.Series,
    group: str,
    cfg: CleaningConfig | None = None,
    profile: pd.Series | None = None,
) -> tuple[pd.Series, pd.Series]:
    """Return (clean values, quality flags) for one sensor."""
    cfg = cfg or CleaningConfig()
    name = s.name
    flags = pd.Series(OK, index=s.index, dtype="object")
    x = s.astype(float).copy()

    # 1. physically invalid
    invalid = x < cfg.min_value.get(group, -np.inf)
    x[invalid] = np.nan
    flags[invalid] = MISSING
    flags[s.isna()] = MISSING

    # 2. frozen runs
    frozen = _frozen_mask(x, cfg.frozen_min_run, exempt_zero=name in cfg.zero_is_valid)
    flags[frozen & (flags == OK)] = FROZEN

    # 3. spikes (computed on values that are not already bad)
    if name not in cfg.skip_hampel:
        base = x.where(flags == OK)
        floor = max(float(base.std()) * cfg.scale_floor_frac, 1e-9)
        spikes = _hampel_mask(base, cfg.hampel_window, cfg.hampel_n_sigma, floor)
        flags[spikes & (flags == OK)] = OUTLIER

    # 4. mask bad points
    bad = flags != OK
    x[bad] = np.nan

    # 5. impute: short gaps carry last good value, long gaps use weekday/hour profile
    gap_len = bad.groupby((~bad).cumsum()).cumsum()
    filled = x.ffill()
    short = bad & (gap_len <= cfg.max_ffill_steps) & filled.notna()
    x[short] = filled[short]
    flags[short] = IMPUTED

    long_gap = bad & ~short
    if profile is not None and long_gap.any():
        keys = pd.MultiIndex.from_arrays([x.index.dayofweek, x.index.hour])
        prof = pd.Series(profile.reindex(keys).to_numpy(), index=x.index)
        usable = long_gap & prof.notna()
        x[usable] = prof[usable]
        flags[usable] = IMPUTED
    # anything still NaN stays flagged with its original reason (frozen/outlier/missing)
    return x, flags


def clean_group(
    df: pd.DataFrame,
    group: str,
    cfg: CleaningConfig | None = None,
    profile: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean every column of a wide DataFrame. Returns (values, flags)."""
    vals, flgs = {}, {}
    for col in df.columns:
        p = profile[col] if profile is not None and col in profile.columns else None
        vals[col], flgs[col] = clean_series(df[col], group, cfg, p)
    return pd.DataFrame(vals, index=df.index), pd.DataFrame(flgs, index=df.index)
