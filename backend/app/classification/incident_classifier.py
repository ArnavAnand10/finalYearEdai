"""Turn an open incident into: type, severity, probable zone and the evidence behind them (rule based, explainable).

Evidence is summarised from the model-table rows from just before the alert opened up to the time of classification, so
the same function works for offline evaluation (a slice of a DataFrame with a time index) and live (the rows stored since
the alert opened). The longer the incident has run, the more evidence (nights, daytimes) it covers.

Types: leak, burst, high_consumption, night_consumption, sensor_fault, missing_data, unknown.
"Significant" means beyond the 1% / 99% quantile that the same column reaches in normal operation (fit_thresholds), so no
magnitude is hand-picked. Only the structure of the rules (what each type physically does) is written by hand:
  * leak / burst: water is lost in ONE place: a pressure drop concentrated in one zone and extra inflow day and night.
    A burst is a leak that is also large and sudden.
  * high consumption: extra inflow in the DAYTIME only, spread over all zones, normal night flow.
  * night consumption: extra inflow at NIGHT only.
  * sensor fault / missing data: data-quality flags and no matching change in pressure/inflow.
"""
import numpy as np
import pandas as pd

from app.features.delta import _ZK
from app.features.zones import ZONES

PRE_STEPS = 12                   # rows before the alert opened that are included in the evidence window
EARLY_STEPS = 12                 # rows right after opening used to judge how sudden the event is
SIG_Q = 0.01                     # "significant" = beyond this quantile of normal operation
LOCALISED_RATIO = 1.6            # leak zone's pressure drop vs the mean of the other zones
INFLOW_PER_LEAK = 1.1            # inflow rises 1.1 m3/h per m3/h leaked (calibrated on real BattLeDIM labels)
MISSING_SHARE = 0.02             # share of watched sensors missing in 6 h that counts as a data problem
BURST_MIN_FLOW = 20.0            # m3/h (also the medium/high severity boundary)
BURST_EARLY_SHARE = 0.6          # share of the final inflow rise already present right after opening
NIGHT_HOURS, DAY_HOURS = (4, 6), (16, 20)      # hours at which the 6 h inflow delta covers the night / the daytime
ZONE_NAMES = dict(zip(_ZK, ZONES))                      # 'northwest' -> 'North-West'
ZONE_COL = {z: f"d_zone_{k}_res_6h" for k, z in ZONE_NAMES.items()}

NEEDED = ["d_net_mean_res_6h", "d_net_mean_res_24h", "d_inflow_res_6h", "d_inflow_res_24h", "mnf_dev_3n",
          "q_frozen_max_6h", "q_missing_6h"] + list(ZONE_COL.values())

SEVERITY_ORDER = ["low", "medium", "high", "critical"]
SEVERITY_FLOW_BANDS = (8.0, 20.0, 35.0)      # estimated extra flow in m3/h: <8 low, <20 medium, <35 high, else critical


def _hour_mask(idx: pd.DatetimeIndex, hours: tuple[int, int]) -> np.ndarray:
    return (idx.hour >= hours[0]) & (idx.hour < hours[1])


def fit_thresholds(normal: pd.DataFrame) -> dict:
    """Lower (1%) and upper (99%) quantile of every evidence column over normal-operation rows."""
    q = normal[NEEDED].quantile([SIG_Q, 1 - SIG_Q])
    T = {c: (float(q.loc[SIG_Q, c]), float(q.loc[1 - SIG_Q, c])) for c in NEEDED}
    q6 = normal["d_inflow_res_6h"]
    T["q_night"] = (None, float(q6[_hour_mask(normal.index, NIGHT_HOURS)].quantile(1 - SIG_Q)))
    T["q_day"] = (None, float(q6[_hour_mask(normal.index, DAY_HOURS)].quantile(1 - SIG_Q)))
    return T


def evidence(rows: pd.DataFrame) -> dict:
    """Summarise the incident window. `rows` = model-table rows from (open - PRE_STEPS) to the classification time."""
    q6 = rows["d_inflow_res_6h"]
    night, day = q6[_hour_mask(rows.index, NIGHT_HOURS)], q6[_hour_mask(rows.index, DAY_HOURS)]
    early = q6.iloc[PRE_STEPS: PRE_STEPS + EARLY_STEPS]
    return dict(
        dP6=float(rows["d_net_mean_res_6h"].min()), dP24=float(rows["d_net_mean_res_24h"].min()),
        dQ6=float(q6.max()), dQ24=float(rows["d_inflow_res_24h"].max()),
        dQ_early=float(early.max()) if len(early) else float("nan"),
        q_night=float(night.max()) if len(night) else float("nan"),
        q_day=float(day.max()) if len(day) else float("nan"),
        night=float(rows["mnf_dev_3n"].max()),
        frozen=float(rows["q_frozen_max_6h"].max()), missing=float(rows["q_missing_6h"].max()),
        zone_mean={z: float(rows[c].mean()) for z, c in ZONE_COL.items()}, n_rows=len(rows))


def rank_zones(ev: dict) -> list[tuple[str, float]]:
    """Zones ordered by pressure drop (largest drop first); value = mean zone residual delta (m, negative = drop)."""
    return sorted(ev["zone_mean"].items(), key=lambda kv: kv[1])


def is_localised(ev: dict, T: dict) -> bool:
    """One zone drops clearly more than the others AND below its own normal range."""
    drops = np.array([-v for v in ev["zone_mean"].values()])
    k = drops.argmax()
    others = np.delete(drops, k).mean()
    zone = list(ev["zone_mean"])[k]
    return bool(drops[k] > 0 and drops[k] >= LOCALISED_RATIO * max(others, 1e-9)
                and ev["zone_mean"][zone] < T[ZONE_COL[zone]][0] * 0.5)


def estimated_flow(ev: dict) -> float:
    """Extra flow in m3/h implied by the inflow rise (0 if inflow did not rise)."""
    return max(0.0, max(ev["dQ6"], ev["dQ24"]) / INFLOW_PER_LEAK)


def classify(ev: dict, T: dict) -> tuple[str, list[str]]:
    """Decision list; returns (type, reasons)."""
    p_drop = ev["dP6"] < T["d_net_mean_res_6h"][0] or ev["dP24"] < T["d_net_mean_res_24h"][0]
    night_up = ev["q_night"] > T["q_night"][1] if ev["q_night"] == ev["q_night"] else False
    day_up = ev["q_day"] > T["q_day"][1] if ev["q_day"] == ev["q_day"] else ev["dQ6"] > T["d_inflow_res_6h"][1]
    any_q = ev["dQ6"] > T["d_inflow_res_6h"][1] or ev["dQ24"] > T["d_inflow_res_24h"][1] or night_up or day_up
    mnf_up = ev["night"] > T["mnf_dev_3n"][1]
    local = is_localised(ev, T)
    water = p_drop or any_q or local
    why = []
    if ev["missing"] > MISSING_SHARE:        # missing readings corrupt the other evidence, so they are reported first
        return "missing_data", [f"{ev['missing']:.0%} of watched sensors missing in 6 h; other evidence unreliable"]
    if not water:
        if ev["frozen"] >= 1:
            return "sensor_fault", [f"{int(ev['frozen'])} sensor(s) frozen, no pressure/inflow change"]
        return ("night_consumption", ["night flow up only"]) if mnf_up else \
            ("unknown", ["abnormal score but no pressure, inflow, night-flow or data-quality evidence"])
    if p_drop:
        why.append("pressure below its normal level")
    if any_q:
        why.append("inflow above its normal level")
    if night_up and not day_up and not local:
        return "night_consumption", why + ["extra inflow at night only"]
    if local:
        why.append("pressure drop concentrated in one zone")
        sudden = ev["dQ_early"] >= BURST_EARLY_SHARE * max(ev["dQ6"], 1e-9)
        if estimated_flow(ev) >= BURST_MIN_FLOW and sudden:
            return "burst", why + ["large and sudden"]
        return "leak", why
    if day_up and not night_up:
        return "high_consumption", why + ["extra daytime inflow, spread over all zones, night flow normal"]
    if any_q or p_drop:
        return "high_consumption", why + ["spread over all zones"]
    return "unknown", why + ["no clear pattern"]


def severity(kind: str, est_flow: float) -> str:
    if kind in ("sensor_fault", "missing_data", "unknown"):
        return "low"
    lvl = int(np.searchsorted(SEVERITY_FLOW_BANDS, est_flow, side="right"))
    if kind == "burst":
        lvl = min(lvl + 1, 3)
    return SEVERITY_ORDER[lvl]


def describe(rows: pd.DataFrame, T: dict) -> dict:
    """Full classification record of one incident (what the API stores and the dashboard shows)."""
    ev = evidence(rows)
    kind, reasons = classify(ev, T)
    est = estimated_flow(ev)
    ranking = rank_zones(ev)
    return dict(type=kind, severity=severity(kind, est), est_flow_m3h=round(est, 1),
                zone=ranking[0][0] if kind in ("leak", "burst") else None,
                zone_ranking=[(z, round(v, 3)) for z, v in ranking], reasons=reasons, evidence=ev)
