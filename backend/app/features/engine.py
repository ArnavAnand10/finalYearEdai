"""Feature engineering: weekly-profile residuals, rolling stats, minimum night flow.

All features are causal (use only current and past data) so they work in streaming.
The weekly profile and residual scale are fitted on the training year only.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.features.zones import UNRELIABLE_SENSORS, ZONES, zone_members

SLOTS_PER_WEEK = 7 * 288
NIGHT_START_H, NIGHT_END_H = 1, 5          # minimum-night-flow window [1:00, 5:00)
INFLOW_SENSORS = ("p227", "p235")
PUMP = "PUMP_1"


def weekly_slot(idx: pd.DatetimeIndex) -> np.ndarray:
    return (idx.dayofweek * 288 + idx.hour * 12 + idx.minute // 5).to_numpy()


@dataclass
class FeatureProfile:
    profile: pd.DataFrame   # index 0..2015 (weekly slot), one column per residual sensor
    sigma: pd.Series        # residual std per sensor on the fit data


def fit_profile(
    values: pd.DataFrame,
    flags: pd.DataFrame | None = None,
    fit_mask: pd.Series | None = None,
    smooth_slots: int = 5,
) -> FeatureProfile:
    """Median per weekly slot, circularly smoothed. `fit_mask` (bool Series) optionally limits the fit rows."""
    x = values.copy()
    if flags is not None:
        x = x.where(flags == "ok")
    if fit_mask is not None:
        x = x[fit_mask.reindex(x.index).fillna(False).to_numpy()]
    slots = weekly_slot(x.index)
    prof = x.groupby(slots).median().reindex(range(SLOTS_PER_WEEK))
    prof = prof.interpolate(limit_direction="both")
    pad = smooth_slots // 2
    wrapped = pd.concat([prof.iloc[-pad:], prof, prof.iloc[:pad]]) if pad else prof
    prof = wrapped.rolling(smooth_slots, center=True).mean().iloc[pad : pad + SLOTS_PER_WEEK] if pad else prof
    prof.index = range(SLOTS_PER_WEEK)
    resid = x - prof.loc[slots].set_axis(x.index).to_numpy()
    sigma = resid.std().replace(0, np.nan).fillna(1e-6)
    return FeatureProfile(profile=prof, sigma=sigma)


def residuals(values: pd.DataFrame, fp: FeatureProfile) -> pd.DataFrame:
    cols = [c for c in fp.profile.columns if c in values.columns]
    slots = weekly_slot(values.index)
    expected = fp.profile[cols].loc[slots].set_axis(values.index)
    return values[cols] - expected


def min_night_flow(inflow: pd.Series) -> pd.DataFrame:
    """Causal minimum night flow: the minimum of the last COMPLETED 1-5 AM window.

    The value changes once per day, at 05:00, and is held until the next night completes.
    (A running minimum inside the window is biased high early in the night and produced
    large false deviations, so it is not used.)"""
    h = inflow.index.hour
    night = (h >= NIGHT_START_H) & (h < NIGHT_END_H)
    date = pd.Series(inflow.index.date, index=inflow.index)
    daily = inflow.where(night).groupby(date).min()            # one value per calendar date
    daily.index = pd.to_datetime(daily.index)
    # night of date D is complete from NIGHT_END_H on; before that, the previous night is the latest
    eff = pd.to_datetime(date.to_numpy()) - pd.to_timedelta((h < NIGHT_END_H).astype(int), unit="D")
    mnf = pd.Series(daily.reindex(eff).to_numpy(), index=inflow.index)
    avg24 = inflow.rolling(288, min_periods=48).mean()
    out = pd.DataFrame({"mnf": mnf, "mnf_ratio": mnf / avg24})
    # change versus the mean of the 7 nights before the latest completed night
    base = daily.shift(1).rolling(7, min_periods=3).mean()
    out["mnf_dev_7d"] = mnf.to_numpy() - base.reindex(eff).to_numpy()
    # noise-reduced version: mean of the last 3 completed nights vs the 7 nights before those
    m3 = daily.rolling(3, min_periods=2).mean()
    base3 = daily.shift(3).rolling(7, min_periods=3).mean()
    out["mnf_3n"] = m3.reindex(eff).to_numpy()
    out["mnf_dev_3n"] = (m3 - base3).reindex(eff).to_numpy()
    return out


def build_features(
    clean: dict[str, pd.DataFrame],
    fp: FeatureProfile,
    adjust=None,
) -> pd.DataFrame:
    """`clean` maps group name -> cleaned wide DataFrame (pressure, flow, level).
    `adjust` (optional, see features/conditioning.py) conditions the pressure residuals on the pump state and may carry
    its own noise scale in `adjust.sigma`."""
    pressure, flow, level = clean["pressure"], clean["flow"], clean["level"]
    values = pd.concat([pressure, flow[list(INFLOW_SENSORS)], level], axis=1)
    res = residuals(values, fp)
    sigma = fp.sigma
    if adjust is not None:
        res = adjust(res)
        sigma = getattr(adjust, "sigma", fp.sigma)
    z = res / sigma.reindex(res.columns)

    feats = {}
    for c in res.columns:
        feats[f"res_{c}"] = res[c]
        feats[f"z_{c}"] = z[c]
        feats[f"res1h_{c}"] = res[c].rolling(12, min_periods=6).mean()
        feats[f"res24h_{c}"] = res[c].rolling(288, min_periods=48).mean()

    p_cols = [c for c in pressure.columns if c not in UNRELIABLE_SENSORS]
    zp = z[p_cols]
    net = pd.DataFrame(index=values.index)
    net["net_mean_res"] = res[p_cols].mean(axis=1)
    net["net_min_z"] = zp.min(axis=1)
    net["net_frac_low"] = (zp < -2).mean(axis=1)
    for name, w in (("1h", 12), ("6h", 72), ("24h", 288)):
        net[f"net_mean_res_{name}"] = net["net_mean_res"].rolling(w, min_periods=max(w // 2, 1)).mean()
        net[f"net_frac_low_{name}"] = net["net_frac_low"].rolling(w, min_periods=max(w // 2, 1)).mean()

    inflow = flow[list(INFLOW_SENSORS)].sum(axis=1)
    net["inflow"] = inflow
    net["inflow_res"] = res[list(INFLOW_SENSORS)].sum(axis=1)
    net["inflow_res_24h"] = net["inflow_res"].rolling(288, min_periods=48).mean()
    net["pump_on"] = (flow[PUMP] > 0).astype(float) if PUMP in flow.columns else np.nan
    net = pd.concat([net, min_night_flow(inflow)], axis=1)

    # zone-level aggregates (localisation features)
    for zone in ZONES:
        m = [s for s in zone_members(zone) if s in z.columns]
        key = zone.lower().replace("-", "")
        net[f"zone_{key}_res"] = res[m].mean(axis=1)
        net[f"zone_{key}_minz"] = z[m].min(axis=1)
        net[f"zone_{key}_frac_low"] = (z[m] < -2).mean(axis=1)
        net[f"zone_{key}_res_1h"] = net[f"zone_{key}_res"].rolling(12, min_periods=6).mean()
        net[f"zone_{key}_res_24h"] = net[f"zone_{key}_res"].rolling(288, min_periods=48).mean()

    # calendar context
    net["hour"] = values.index.hour + values.index.minute / 60
    net["dow"] = values.index.dayofweek

    return pd.concat([pd.DataFrame(feats, index=values.index), net], axis=1)
