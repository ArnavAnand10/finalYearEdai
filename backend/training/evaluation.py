"""Alert logic, threshold calibration and event-level metrics (shared by all detectors)."""
import numpy as np
import pandas as pd

STEP_MIN = 5
K_OPEN = 12      # consecutive steps above threshold before an alert opens (1 h)
K_CLOSE = 24     # steps below threshold before an open incident closes (2 h)
DAYS_PER_MONTH = 30


def find_incidents(above: np.ndarray, k_open: int = K_OPEN, k_close: int = K_CLOSE) -> list[list[int]]:
    """Alert opens at the k_open-th consecutive step above threshold; stays open until k_close steps below.
    Returns [[open_idx, end_idx], ...]."""
    a = np.r_[False, above.astype(bool), False].astype(np.int8)
    d = np.diff(a)
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)       # runs are [s, e)
    incidents: list[list[int]] = []
    for s, e in zip(starts, ends):
        if incidents and s - incidents[-1][1] < k_close:
            incidents[-1][1] = e                                         # gap too short: same incident
        elif e - s >= k_open:
            incidents.append([s + k_open - 1, e])
    # a short run that follows an open incident but not within k_close is a new run that must reach k_open itself
    return incidents


def false_alarms(scores: dict, normal: dict, thr: float) -> int:
    """Alerts that open inside the normal window of each run. normal[rid] = (lo, hi) step indices."""
    n = 0
    for rid, s in scores.items():
        lo, hi = normal[rid]
        inc = find_incidents(np.nan_to_num(s[:hi], nan=-np.inf) > thr)
        n += sum(1 for o, _ in inc if lo <= o < hi)
    return n


def normal_days(normal: dict) -> float:
    return sum(hi - lo for lo, hi in normal.values()) / 288.0


def calibrate(scores: dict, normal: dict, budget_per_month: float = 2.0) -> float:
    """Smallest threshold whose false-alarm rate on the normal windows is <= budget."""
    pool = np.concatenate([np.nan_to_num(s[lo:hi], nan=-np.inf) for (rid, s), (lo, hi)
                           in ((kv, normal[kv[0]]) for kv in scores.items())])
    pool = pool[np.isfinite(pool)]
    days = normal_days(normal)
    cands = np.quantile(pool, 1 - np.logspace(-0.3, -5, 150))
    for thr in np.unique(cands):
        if false_alarms(scores, normal, thr) / days * DAYS_PER_MONTH <= budget_per_month:
            return float(thr)
    return float(pool.max())


def evaluate_synthetic(scores: dict, info: dict, thr: float) -> pd.DataFrame:
    """One row per run: detected within the event window, TTD (h), false alarms in the normal window."""
    rows = []
    for rid, s in scores.items():
        i = info[rid]
        inc = find_incidents(np.nan_to_num(s, nan=-np.inf) > thr)
        opens = np.array([o for o, _ in inc], dtype=int)
        in_event = opens[(opens >= i["t0"]) & (opens < i["t_end"] + 12)] if len(opens) else opens
        in_normal = opens[(opens >= i["lo"]) & (opens < i["t0"])] if len(opens) else opens
        rows.append(dict(run_id=rid, scenario=i["scenario"], detected=bool(len(in_event)),
                         ttd_h=(in_event[0] - i["t0"]) * STEP_MIN / 60 if len(in_event) else np.nan,
                         false_alarms=len(in_normal)))
    return pd.DataFrame(rows)


def summarise_synthetic(res: pd.DataFrame, normal: dict, budget_days: float | None = None) -> pd.DataFrame:
    days = budget_days or normal_days(normal)
    g = res.groupby("scenario", sort=False)
    out = pd.DataFrame({
        "recall": g["detected"].mean(),
        "ttd_median_h": g["ttd_h"].median(),
        "ttd_p90_h": g["ttd_h"].quantile(0.9),
    })
    out.loc["ALL"] = [res["detected"].mean(), res["ttd_h"].median(), res["ttd_h"].quantile(0.9)]
    out.attrs["false_alarms_per_month"] = res["false_alarms"].sum() / days * DAYS_PER_MONTH
    out.attrs["event_precision"] = res["detected"].sum() / max(res["detected"].sum() + res["false_alarms"].sum(), 1)
    return out


def evaluate_real(score: pd.Series, events: pd.DataFrame, thr: float, year: int,
                  windows_days=(1, 3, 7)) -> dict:
    """Detection of leak onsets in `year`: an onset is detected if an alert OPENS within W days of it."""
    s = np.nan_to_num(score.to_numpy(), nan=-np.inf)
    idx = score.index
    inc = find_incidents(s > thr)
    open_t = idx[[o for o, _ in inc]] if inc else pd.DatetimeIndex([])
    end_t = idx[[min(e, len(idx) - 1) for _, e in inc]] if inc else pd.DatetimeIndex([])
    ev = events[events.start.dt.year == year].copy()
    res = {"alerts": len(inc), "alerts_per_month": len(inc) / ((idx[-1] - idx[0]).days / 30)}
    for W in windows_days:
        hit, ttd = [], []
        for _, r in ev.iterrows():
            m = open_t[(open_t >= r.start) & (open_t <= r.start + pd.Timedelta(days=W))]
            hit.append(len(m) > 0); ttd.append((m[0] - r.start).total_seconds() / 3600 if len(m) else np.nan)
        ev[f"hit_{W}d"], ev[f"ttd_{W}d"] = hit, ttd
        res[f"recall_{W}d"] = float(np.mean(hit))
    res["ttd_median_h_3d"] = float(np.nanmedian(ev["ttd_3d"])) if ev["hit_3d"].any() else np.nan
    # alerts matched to no onset window (3 d) of any leak, and those already open when an onset happens
    allev = events.start
    unmatched = sum(1 for t in open_t if not any((t >= s0) and (t <= s0 + pd.Timedelta(days=3)) for s0 in allev))
    res["alerts_unmatched_3d"] = unmatched
    res["onsets_with_alert_already_open"] = int(sum(
        any((o < r.start) and (e >= r.start) for o, e in zip(open_t, end_t)) for _, r in ev.iterrows()))
    res["by_size"] = ev.groupby("size_class", observed=True)["hit_3d"].agg(["mean", "size"]).round(2).to_dict("index")
    res["by_type"] = ev.groupby("leak_type")["hit_3d"].agg(["mean", "size"]).round(2).to_dict("index")
    res["events"] = ev
    return res
