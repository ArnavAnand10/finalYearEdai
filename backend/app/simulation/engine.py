"""Simulation and ML inference engine for AquaWatch.

Supports both:
  1. Built-in synthetic L-Town test streams (using the saved 2018 feature_profile.joblib
     plus realistic correlated residuals and BattLeDIM-calibrated anomaly injection).
  2. Real BattLeDIM 2019 SCADA CSVs when placed in data/raw/.

All feature engineering, ML scoring, incident tracking, and classification use the exact
causal production pipeline and saved models from backend/models/.
"""
from __future__ import annotations

import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# Ensure `detectors.py` (pickled as top-level `detectors`) is importable
_TRAINING_DIR = str(Path(__file__).resolve().parents[2] / "training")
if _TRAINING_DIR not in sys.path:
    sys.path.insert(0, _TRAINING_DIR)

from app.alerting.incidents import Incident, IncidentTracker  # noqa: E402
from app.classification.incident_classifier import (  # noqa: E402
    PRE_STEPS,
    describe,
    fit_thresholds,
    rank_zones,
)
from app.cleaning.cleaner import CleaningConfig, clean_group  # noqa: E402
from app.config import MODELS_DIR, RAW_DIR  # noqa: E402
from app.features.conditioning import Adjust  # noqa: E402
from app.features.delta import _ZK, model_table  # noqa: E402
from app.features.engine import build_features, weekly_slot  # noqa: E402
from app.features.local import local_features  # noqa: E402
from app.features.zones import UNRELIABLE_SENSORS, ZONES  # noqa: E402
from app.ingestion.loader import load_group  # noqa: E402

STEPS_PER_DAY = 288
WARMUP_DAYS = 9
RUN_DAYS = 15
EVENT_START_DAY = 11  # playback starts at day 9.5 (~1.5 days normal before event)
PLAYBACK_START_STEP = int(9.5 * STEPS_PER_DAY)

OTHER_ZONE_WEIGHT = 0.4
K_PRESSURE_LEAK_ZONE = 0.010 / ((1 + 3 * OTHER_ZONE_WEIGHT) / 4)
INFLOW_GAIN = 1.1
CONSUMPTION_PRESSURE_WEIGHT = 0.7

SCENARIO_CATALOG = [
    {
        "id": "burst",
        "name": "Sudden Pipe Burst",
        "description": "Abrupt high-flow pipe rupture (22-35 m3/h) causing localized pressure drop and sharp inflow spike.",
        "supports_zone": True,
        "default_zone": "Central",
    },
    {
        "id": "gradual_leak",
        "name": "Gradual Incipient Leak",
        "description": "Slowly growing leak ramping from 0 to 16 m3/h over 36 hours in a target zone.",
        "supports_zone": True,
        "default_zone": "East",
    },
    {
        "id": "small_leak",
        "name": "Small Continuous Leak",
        "description": "Persistent small leak (6-8 m3/h) with subtle localized pressure drop.",
        "supports_zone": True,
        "default_zone": "West",
    },
    {
        "id": "high_consumption",
        "name": "Daytime Demand Surge",
        "description": "Abnormally high daytime consumption (+28%) spread across all zones.",
        "supports_zone": False,
        "default_zone": "All",
    },
    {
        "id": "night_consumption",
        "name": "Unexpected Night Usage",
        "description": "Unusual water withdrawal during 01:00-05:00 minimum-night-flow window.",
        "supports_zone": False,
        "default_zone": "All",
    },
    {
        "id": "sensor_fault",
        "name": "Frozen Pressure Sensor",
        "description": "Malfunctioning pressure sensor stuck at a constant reading.",
        "supports_zone": True,
        "default_zone": "North-West",
    },
]


def has_real_2019_data() -> bool:
    return all(
        (RAW_DIR / f"2019_{s}.csv").exists()
        for s in ("SCADA_Pressures", "SCADA_Flows", "SCADA_Levels")
    )


def list_scenarios() -> list[dict]:
    items = list(SCENARIO_CATALOG)
    if has_real_2019_data():
        items.append({
            "id": "real_2019",
            "name": "BattLeDIM Real 2019 (14-Day Window)",
            "description": "Replay real 2019 BattLeDIM SCADA sensor readings from data/raw/.",
            "supports_zone": False,
            "default_zone": "All",
        })
    return items


class ModelBundle:
    """Singleton container for all trained AquaWatch models."""

    def __init__(self) -> None:
        self.fp = joblib.load(MODELS_DIR / "feature_profile.joblib")
        self.conditioner = joblib.load(MODELS_DIR / "pump_conditioner.joblib")
        det_blob = joblib.load(MODELS_DIR / "detectors.joblib")
        self.detectors = det_blob["models"]
        self.thresholds = det_blob["thresholds"]
        self.feature_cols = det_blob["feature_cols"]

        reg_blob = joblib.load(MODELS_DIR / "leakflow_regressor_local.joblib")
        self.reg_models = reg_blob["models"]
        self.reg_cols_base = reg_blob["cols_base"]
        self.reg_cols_local = reg_blob["cols_local"]


_BUNDLE: ModelBundle | None = None


def get_bundle() -> ModelBundle:
    global _BUNDLE
    if _BUNDLE is None:
        _BUNDLE = ModelBundle()
    return _BUNDLE


def _generate_synthetic_baseline(
    bundle: ModelBundle, start_ts: pd.Timestamp, n_days: int, seed: int
) -> tuple[pd.DataFrame, dict]:
    """Generate realistic L-Town SCADA series from feature_profile.joblib + correlated AR(1) noise."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start_ts, periods=n_days * STEPS_PER_DAY, freq="5min")
    n = len(idx)
    cols = list(bundle.fp.profile.columns)
    slots = weekly_slot(idx)
    expected = bundle.fp.profile.loc[slots].to_numpy(dtype=float)

    # Correlated AR(1) residuals: common network demand swing + zone swing + sensor noise
    sigma = bundle.fp.sigma.reindex(cols).fillna(0.5).to_numpy(dtype=float)
    noise = np.zeros((n, len(cols)), dtype=float)
    common_ar = np.zeros(n, dtype=float)
    zone_ar = {z: np.zeros(n, dtype=float) for z in ZONES}
    for t in range(1, n):
        common_ar[t] = 0.90 * common_ar[t - 1] + 0.35 * rng.normal()
        for z in ZONES:
            zone_ar[z][t] = 0.85 * zone_ar[z][t - 1] + 0.30 * rng.normal()

    col_idx = {c: i for i, c in enumerate(cols)}
    for i, c in enumerate(cols):
        eps = np.zeros(n, dtype=float)
        for t in range(1, n):
            eps[t] = 0.70 * eps[t - 1] + 0.45 * rng.normal()
        z_name = next((z for z, members in ZONES.items() if c in members), None)
        if z_name is not None:
            combined = 0.50 * common_ar + 0.35 * zone_ar[z_name] + 0.55 * eps
        else:
            combined = 0.60 * common_ar + 0.60 * eps
        noise[:, i] = combined * sigma[i] * 0.65

    df = pd.DataFrame(expected + noise, index=idx, columns=cols)
    # Realistic tank-filling pump schedule (on during low-demand / night & mid-day top-ups)
    hours = idx.hour + idx.minute / 60.0
    pump_on = ((hours >= 0.5) & (hours < 5.5)) | ((hours >= 13.0) & (hours < 15.5))
    df["PUMP_1"] = np.where(pump_on, 95.0 + rng.normal(0, 1.5, size=n), 0.0).clip(min=0.0)
    return df, {"expected": pd.DataFrame(expected, index=idx, columns=cols)}


def _inject_scenario(
    df: pd.DataFrame, scenario: str, zone: str, seed: int
) -> dict:
    """Inject a BattLeDIM-style anomaly starting at EVENT_START_DAY."""
    rng = np.random.default_rng(seed + 101)
    n = len(df)
    t0 = EVENT_START_DAY * STEPS_PER_DAY + 36  # 03:00 AM on day 11
    t_end = n
    target_zone = zone if zone in ZONES else "Central"
    q = np.zeros(n, dtype=float)
    meta = {
        "scenario": scenario,
        "target_zone": target_zone if scenario in ("burst", "gradual_leak", "small_leak", "sensor_fault") else "All",
        "event_start_idx": t0,
        "event_end_idx": t_end - 1,
        "true_magnitude": 0.0,
        "target_sensor": None,
    }

    def pressure_drop(qty: np.ndarray, z: str | None, weight_other: float, k: float):
        for zn, sensors in ZONES.items():
            w = 1.0 if (z is None or zn == z) else weight_other
            df[sensors] = df[sensors].to_numpy() - (k * w * qty)[:, None]

    def add_inflow(extra: np.ndarray):
        a = df["p227"].to_numpy()
        b = df["p235"].to_numpy()
        share = a / np.clip(a + b, 1e-6, None)
        df["p227"] = a + extra * share
        df["p235"] = b + extra * (1.0 - share)

    if scenario == "burst":
        mag = 28.0
        q[t0:] = mag
        pressure_drop(q, target_zone, OTHER_ZONE_WEIGHT, K_PRESSURE_LEAK_ZONE)
        add_inflow(INFLOW_GAIN * q)
        meta["true_magnitude"] = mag
    elif scenario == "gradual_leak":
        mag = 16.0
        ramp = int(1.5 * STEPS_PER_DAY)
        q[t0:] = mag
        q[t0 : t0 + ramp] = np.linspace(0.0, mag, min(ramp, n - t0))
        pressure_drop(q, target_zone, OTHER_ZONE_WEIGHT, K_PRESSURE_LEAK_ZONE)
        add_inflow(INFLOW_GAIN * q)
        meta["true_magnitude"] = mag
    elif scenario == "small_leak":
        mag = 7.5
        q[t0:] = mag
        pressure_drop(q, target_zone, OTHER_ZONE_WEIGHT, K_PRESSURE_LEAK_ZONE)
        add_inflow(INFLOW_GAIN * q)
        meta["true_magnitude"] = mag
    elif scenario == "high_consumption":
        hours = df.index.hour.to_numpy()
        day = (hours >= 6) & (hours < 22)
        base_in = (df["p227"] + df["p235"]).to_numpy()
        extra = np.zeros(n, dtype=float)
        extra[t0:] = (0.28 * base_in * day)[t0:]
        pressure_drop(extra, None, 1.0, CONSUMPTION_PRESSURE_WEIGHT * K_PRESSURE_LEAK_ZONE)
        add_inflow(extra)
        meta["true_magnitude"] = float(extra.max())
    elif scenario == "night_consumption":
        hours = df.index.hour.to_numpy()
        night = (hours >= 1) & (hours < 5)
        extra = np.zeros(n, dtype=float)
        extra[t0:] = 18.0 * night[t0:]
        pressure_drop(extra, None, 1.0, CONSUMPTION_PRESSURE_WEIGHT * K_PRESSURE_LEAK_ZONE)
        add_inflow(extra)
        meta["true_magnitude"] = 18.0
    elif scenario == "sensor_fault":
        pool = [s for s in ZONES[target_zone] if s not in UNRELIABLE_SENSORS]
        sensor = str(rng.choice(pool))
        df.loc[df.index[t0:], sensor] = df[sensor].iloc[t0]
        meta["target_sensor"] = sensor
        meta["true_magnitude"] = 1.0

    return meta


@dataclass
class SimulationRun:
    sim_id: str
    scenario: str
    target_zone: str
    timestamps: list[str]
    playback_start: int
    total_steps: int
    event_meta: dict
    steps: list[dict] = field(default_factory=list)
    acknowledged_alerts: set[int] = field(default_factory=set)

    def step_payload(self, idx: int, window: int = 120) -> dict:
        idx = max(self.playback_start, min(idx, self.total_steps - 1))
        cur = self.steps[idx]
        lo = max(self.playback_start, idx - window + 1)
        history = [
            {
                "idx": self.steps[i]["idx"],
                "time": self.steps[i]["time"],
                "xgb_prob": self.steps[i]["xgb_prob"],
                "if_norm": self.steps[i]["if_norm"],
                "leak_flow_pred": self.steps[i]["leak_flow_pred"],
                "net_pressure_res": self.steps[i]["net_pressure_res"],
                "inflow": self.steps[i]["inflow"],
                "inflow_expected": self.steps[i]["inflow_expected"],
            }
            for i in range(lo, idx + 1)
        ]
        incidents = [
            {**inc, "acknowledged": inc["id"] in self.acknowledged_alerts}
            for inc in cur["incidents"]
        ]
        return {
            **cur,
            "incidents": incidents,
            "history": history,
            "playback_start": self.playback_start,
            "total_steps": self.total_steps,
            "event_meta": self.event_meta,
        }


def run_simulation(scenario: str = "burst", zone: str = "Central", seed: int = 42) -> SimulationRun:
    bundle = get_bundle()
    p_cols = [s for z in ZONES.values() for s in z]
    f_cols = ["p227", "p235", "PUMP_1"]
    l_cols = ["T1"]

    if scenario == "real_2019" and has_real_2019_data():
        p_raw = load_group("pressure", 2019).iloc[: RUN_DAYS * STEPS_PER_DAY]
        f_raw = load_group("flow", 2019).iloc[: RUN_DAYS * STEPS_PER_DAY]
        l_raw = load_group("level", 2019).iloc[: RUN_DAYS * STEPS_PER_DAY]
        slots = weekly_slot(p_raw.index)
        expected_df = bundle.fp.profile.loc[slots].set_axis(p_raw.index)
        event_meta = {
            "scenario": "real_2019",
            "target_zone": "All",
            "event_start_idx": PLAYBACK_START_STEP,
            "event_end_idx": len(p_raw) - 1,
            "true_magnitude": 0.0,
            "target_sensor": None,
        }
    else:
        start_ts = pd.Timestamp("2019-03-04 00:00:00")
        raw_df, extra = _generate_synthetic_baseline(bundle, start_ts, RUN_DAYS, seed)
        expected_df = extra["expected"]
        event_meta = _inject_scenario(raw_df, scenario, zone, seed)
        p_raw = raw_df[p_cols]
        f_raw = raw_df[f_cols]
        l_raw = raw_df[l_cols]

    # 1. Causal cleaning
    cfg = CleaningConfig()
    p_clean, p_flags = clean_group(p_raw, "pressure", cfg)
    f_clean, f_flags = clean_group(f_raw, "flow", cfg)
    l_clean, l_flags = clean_group(l_raw, "level", cfg)
    clean = {"pressure": p_clean, "flow": f_clean, "level": l_clean}
    flags = {"pressure": p_flags, "flow": f_flags, "level": l_flags}

    # 2. Causal feature engineering + pump conditioning
    adjust = Adjust(bundle.conditioner, f_clean["PUMP_1"], bundle.fp.sigma)
    feats = build_features(clean, bundle.fp, adjust=adjust)
    mt = model_table(feats, flags)
    rel_p_cols = [c for c in p_cols if c not in UNRELIABLE_SENSORS]
    res_p = feats[[f"res_{c}" for c in rel_p_cols]].copy()
    res_p.columns = rel_p_cols
    loc = local_features(res_p)

    # 3. ML scoring
    X_det = mt[bundle.feature_cols]
    xgb_scores = bundle.detectors["xgb"].score(X_det)
    xgb_synth_scores = bundle.detectors["xgb_synth"].score(X_det)
    if_scores = bundle.detectors["if"].score(X_det)
    base_scores = bundle.detectors["baselines"].score(X_det)

    X_reg = pd.concat([mt[bundle.reg_cols_base], loc[bundle.reg_cols_local]], axis=1).to_numpy(np.float32)
    reg_main_pred = np.clip(bundle.reg_models["xgb_reg + LOCAL"].predict(X_reg), 0.0, None)

    thr_xgb = float(bundle.thresholds["xgboost"])
    thr_if = float(bundle.thresholds["isolation_forest"])

    # Fit incident classifier thresholds on normal pre-event window
    norm_slice = mt.iloc[WARMUP_DAYS * STEPS_PER_DAY : min(EVENT_START_DAY * STEPS_PER_DAY, len(mt))]
    if len(norm_slice) < 100:
        norm_slice = mt.iloc[WARMUP_DAYS * STEPS_PER_DAY :]
    cls_thresholds = fit_thresholds(norm_slice)

    # Zone stds on normal window for calibrated zone probability softmax
    zone_cols = {z: f"d_zone_{z.lower().replace('-', '')}_res_6h" for z in ZONES}
    zone_stds = {
        z: max(float(norm_slice[c].std()), 1e-3) for z, c in zone_cols.items()
    }

    # 4. Run causal IncidentTracker & build step snapshots
    tracker = IncidentTracker(thr_primary=thr_xgb, thr_secondary=thr_if)
    steps: list[dict] = []
    idx_ts = p_clean.index

    # Pre-extract arrays for fast iteration
    inflow_arr = (f_clean["p227"] + f_clean["p235"]).to_numpy(float)
    inflow_exp_arr = (expected_df["p227"] + expected_df["p235"]).to_numpy(float)
    net_res_arr = feats["net_mean_res"].to_numpy(float)
    pump_arr = f_clean["PUMP_1"].to_numpy(float)
    tank_arr = l_clean["T1"].to_numpy(float)

    for i in range(len(idx_ts)):
        xp = float(xgb_scores[i]) if np.isfinite(xgb_scores[i]) else 0.0
        xs = float(xgb_synth_scores[i]) if np.isfinite(xgb_synth_scores[i]) else 0.0
        ifs = float(if_scores[i]) if np.isfinite(if_scores[i]) else 0.0
        if_norm = float(np.clip(0.5 + (ifs - thr_if) / max(abs(thr_if) * 0.4, 1e-3), 0.0, 1.0))
        reg_flow = float(reg_main_pred[i]) if np.isfinite(reg_main_pred[i]) else 0.0

        changed = tracker.update(i, xp, ifs)

        # Classify open/recently closed incidents when they open or every 6 steps while open
        if tracker.current is not None and (changed is tracker.current or (i - tracker.current.open_idx) % 6 == 0):
            lo = max(tracker.current.open_idx - PRE_STEPS, 0)
            win = mt.iloc[lo : i + 1]
            if len(win) > 0:
                tracker.current.classification = describe(win, cls_thresholds)

        # Skip building heavy UI dicts before playback_start
        if i < PLAYBACK_START_STEP:
            continue

        # Zone probabilities: softmax of negative standardized zone 6h pressure delta
        zone_drops = {}
        zone_z = {}
        for z, col in zone_cols.items():
            val = float(mt[col].iloc[i]) if np.isfinite(mt[col].iloc[i]) else 0.0
            zone_drops[z] = round(val, 4)
            zone_z[z] = max(0.0, -val / zone_stds[z])

        anomaly_strength = float(np.clip(xp / max(thr_xgb, 1e-3), 0.0, 1.5))
        logits = np.array([zone_z[z] * (0.8 + 0.6 * anomaly_strength) for z in ZONES])
        logits = logits - logits.max()
        exp_l = np.exp(logits)
        probs = exp_l / exp_l.sum()
        zone_probs = {z: round(float(p), 4) for z, p in zip(ZONES, probs)}

        # Confidence level combining XGBoost, Isolation Forest, Regressor, and Tracker
        if tracker.current is not None and tracker.current.confirmed:
            conf_level = "Confirmed"
            conf_score = min(0.99, 0.72 + 0.25 * xp + 0.1 * if_norm)
        elif xp >= thr_xgb and (ifs >= thr_if or reg_flow >= 3.0):
            conf_level = "High"
            conf_score = min(0.92, 0.55 + 0.30 * xp + 0.10 * if_norm)
        elif xp >= thr_xgb * 0.65 or ifs >= thr_if:
            conf_level = "Medium"
            conf_score = min(0.74, 0.35 + 0.35 * xp)
        else:
            conf_level = "Low"
            conf_score = max(0.05, 0.30 * xp)

        # Sensor snapshot
        sensors_state = {}
        for s in p_cols:
            val = float(p_clean[s].iloc[i]) if np.isfinite(p_clean[s].iloc[i]) else 0.0
            exp_v = float(expected_df[s].iloc[i])
            res_v = float(feats[f"res_{s}"].iloc[i]) if np.isfinite(feats[f"res_{s}"].iloc[i]) else 0.0
            z_v = float(feats[f"z_{s}"].iloc[i]) if np.isfinite(feats[f"z_{s}"].iloc[i]) else 0.0
            sensors_state[s] = {
                "value": round(val, 2),
                "expected": round(exp_v, 2),
                "residual": round(res_v, 3),
                "z": round(z_v, 2),
                "quality": str(p_flags[s].iloc[i]),
            }

        # Serialize incidents
        inc_list = []
        for inc in tracker.incidents:
            cls = inc.classification or {}
            inc_list.append({
                "id": inc.id,
                "status": inc.status,
                "confirmed": inc.confirmed,
                "open_idx": inc.open_idx,
                "open_time": idx_ts[inc.open_idx].isoformat(),
                "close_time": idx_ts[inc.close_idx].isoformat() if inc.close_idx is not None else None,
                "peak_score": round(inc.peak_score, 3),
                "type": cls.get("type", "analyzing"),
                "severity": cls.get("severity", "medium"),
                "est_flow_m3h": cls.get("est_flow_m3h", round(reg_flow, 1)),
                "zone": cls.get("zone") or max(zone_probs, key=zone_probs.get),
                "reasons": cls.get("reasons", []),
            })

        predicted_zone = max(zone_probs, key=zone_probs.get)
        if tracker.current and tracker.current.classification.get("zone"):
            predicted_zone = tracker.current.classification["zone"]

        steps.append({
            "idx": i,
            "time": idx_ts[i].isoformat(),
            "xgb_prob": round(xp, 4),
            "xgb_threshold": round(thr_xgb, 4),
            "xgb_synth_prob": round(xs, 4),
            "if_score": round(ifs, 4),
            "if_threshold": round(thr_if, 4),
            "if_norm": round(if_norm, 4),
            "leak_flow_pred": round(reg_flow, 2),
            "baselines": {
                "zscore_pressure": round(float(base_scores["zscore_pressure"][i]), 2) if np.isfinite(base_scores["zscore_pressure"][i]) else 0.0,
                "iqr_robust": round(float(base_scores["iqr_robust"][i]), 2) if np.isfinite(base_scores["iqr_robust"][i]) else 0.0,
                "night_flow": round(float(base_scores["night_flow"][i]), 2) if np.isfinite(base_scores["night_flow"][i]) else 0.0,
            },
            "confidence_level": conf_level,
            "confidence_score": round(conf_score, 4),
            "alert_active": tracker.current is not None,
            "predicted_zone": predicted_zone,
            "zone_probs": zone_probs,
            "zone_drops_m": zone_drops,
            "net_pressure_res": round(float(net_res_arr[i]) if np.isfinite(net_res_arr[i]) else 0.0, 3),
            "inflow": round(float(inflow_arr[i]), 2),
            "inflow_expected": round(float(inflow_exp_arr[i]), 2),
            "pump_flow": round(float(pump_arr[i]), 1),
            "tank_level": round(float(tank_arr[i]), 2),
            "sensors": sensors_state,
            "incidents": inc_list,
        })

    # Pad index alignment so steps[idx] works directly by original step index
    padded_steps: list[dict] = [{} for _ in range(PLAYBACK_START_STEP)] + steps

    return SimulationRun(
        sim_id=uuid.uuid4().hex[:10],
        scenario=scenario,
        target_zone=event_meta["target_zone"],
        timestamps=[t.isoformat() for t in idx_ts],
        playback_start=PLAYBACK_START_STEP,
        total_steps=len(idx_ts),
        event_meta=event_meta,
        steps=padded_steps,
    )
