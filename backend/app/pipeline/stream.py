"""Streaming engine: one 5-minute reading in, scores / alerts / incident updates out. No database code here.

For every new reading the engine keeps a rolling buffer of the last 14 days, recomputes cleaning and features on the buffer
(about 0.6 s), scores the newest row with the XGBoost classifier (primary) and Isolation Forest (confirmation), runs the
streaming alert tracker, and (re)classifies any open incident (type, severity, zone, evidence) 0 h, 6 h, daily up to 3 days
after it opened, and when it closes. Everything is causal, so results match the offline pipeline (see tests/verify_stream).

Two independent states are kept, one per data source ('real' | 'synthetic'), because their alert thresholds differ.
"""
import json
from collections import deque
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd

from app.alerting.incidents import IncidentTracker
from app.classification.incident_classifier import PRE_STEPS, describe
from app.cleaning.cleaner import clean_group
from app.config import MODELS_DIR
from app.features.delta import model_table
from app.features.engine import build_features, weekly_slot
from app.features.zones import UNRELIABLE_SENSORS, ZONES

P_SENSORS = [s for z in ZONES.values() for s in z]          # 33 pressure sensors
F_SENSORS = ["p227", "p235", "PUMP_1"]
L_SENSORS = ["T1"]
ALL_SENSORS = P_SENSORS + F_SENSORS + L_SENSORS
WATCHED = [s for s in P_SENSORS if s not in UNRELIABLE_SENSORS] + ["p227", "p235"]
STEP = pd.Timedelta(minutes=5)
BUFFER_STEPS = 14 * 288          # history needed by the features (8-day reference + night-flow nights)
MIN_STEPS = 8 * 288 + 12         # steps needed before scoring starts
MAX_GAP = 3 * 288                # a longer gap resets the buffer
HIST_STEPS = 6 * 288             # model-table rows kept for incident evidence
RECLASSIFY_AGES = [0, 72, 288, 576, 864]


class Artifacts:
    """Models and configuration loaded once."""
    def __init__(self, models_dir=MODELS_DIR):
        live = joblib.load(models_dir / "live_models.joblib")
        self.xgb, self.xgb_cols = live["xgb"], live["xgb_cols"]
        self.iforest, self.if_cols = live["if"], live["if_cols"]
        self.fp = joblib.load(models_dir / "feature_profile.joblib")
        self.imputation = joblib.load(models_dir / "imputation_profile.joblib")
        cfg = json.loads((models_dir / "live_config.json").read_text())
        self.thresholds = cfg["thresholds"]
        self.T = {k: {c: tuple(v) for c, v in d.items()} for k, d in cfg["incident_thresholds"].items()}


@dataclass
class StepResult:
    time: pd.Timestamp
    scored: bool
    source: str
    raw: dict = field(default_factory=dict)
    clean: dict = field(default_factory=dict)          # sensor -> (value, quality)
    features: dict = field(default_factory=dict)
    score: float = float("nan")
    if_score: float = float("nan")
    is_anomaly: bool = False
    incident: dict | None = None                        # current/updated incident record, if any
    incident_event: str | None = None                   # 'opened' | 'updated' | 'closed' | None
    quality: dict = field(default_factory=dict)
    health: float = 100.0
    status: str = "Normal"
    note: str = ""


class StreamState:
    def __init__(self, source: str, art: Artifacts):
        self.source, self.art = source, art
        prof = "real" if source == "real" else "synthetic"
        self.thr_x, self.thr_i = art.thresholds[prof]["xgb"], art.thresholds[prof]["if"]
        self.T = art.T[prof]
        self.reset()

    def reset(self):
        self.times: deque = deque(maxlen=BUFFER_STEPS)
        self.vals: deque = deque(maxlen=BUFFER_STEPS)
        self.hist: dict[int, tuple] = {}                # n -> (time, model-table row array)
        self.hist_cols: list[str] = []
        self.n = -1                                     # global step counter (every 5-min slot, gaps included)
        self.tracker = IncidentTracker(self.thr_x, self.thr_i)
        self.incidents: dict[int, dict] = {}
        self.recent: deque = deque(maxlen=3000)         # recent scored steps for the API
        self.last: StepResult | None = None
        self.last_feats: pd.Series | None = None

    # ------------------------------------------------------------------ buffer
    def _row(self, values: dict) -> np.ndarray:
        return np.array([np.nan if values.get(s) is None else float(values[s]) for s in ALL_SENSORS], dtype=float)

    def _push(self, ts: pd.Timestamp, row: np.ndarray) -> list[int]:
        """Append the reading, filling skipped 5-minute slots with NaN rows. Returns the step numbers of gap slots."""
        gaps = []
        if self.times:
            last = self.times[-1]
            k = int((ts - last) / STEP)
            if k > MAX_GAP:
                self.reset()
            else:
                for j in range(1, k):
                    self.times.append(last + j * STEP)
                    self.vals.append(np.full(len(ALL_SENSORS), np.nan))
                    self.n += 1
                    gaps.append(self.n)
        self.times.append(ts)
        self.vals.append(row)
        self.n += 1
        return gaps

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(np.vstack(self.vals), index=pd.DatetimeIndex(self.times), columns=ALL_SENSORS)

    # ------------------------------------------------------------------ main entry
    def ingest(self, ts: pd.Timestamp, values: dict, score: bool = True) -> StepResult:
        ts = pd.Timestamp(ts).tz_localize(None).floor("5min")
        if self.times and ts <= self.times[-1]:
            return StepResult(ts, False, self.source, note="duplicate or out-of-order timestamp ignored")
        row = self._row(values)
        gaps = self._push(ts, row)
        for g in gaps:                                  # gap slots count as 'no signal' for the alert tracker
            self.tracker.update(g, float("nan"), float("nan"))
        res = StepResult(ts, False, self.source, raw={s: (None if np.isnan(v) else float(v)) for s, v in zip(ALL_SENSORS, row)})
        if not score:
            return res
        if len(self.times) < MIN_STEPS:
            res.note = f"warming up: {len(self.times)}/{MIN_STEPS} steps buffered"
            return res
        return self._score(res)

    def _score(self, res: StepResult) -> StepResult:
        art, buf = self.art, self.frame()
        cl, fl = {}, {}
        for g, cols in (("pressure", P_SENSORS), ("flow", F_SENSORS), ("level", L_SENSORS)):
            cl[g], fl[g] = clean_group(buf[cols], g, profile=art.imputation[g])
        feats = build_features(cl, art.fp)
        mt = model_table(feats, fl)
        last = mt.iloc[-1]
        self.last_feats = feats.iloc[-1]
        # scores
        x = last[art.xgb_cols].to_numpy(dtype=np.float32)[None, :]
        s_x = float(art.xgb.predict_proba(x)[0, 1])
        xi = np.nan_to_num(last[art.if_cols].to_numpy(dtype=float), nan=0.0)[None, :]
        s_i = float(-art.iforest.score_samples(xi)[0])
        res.scored, res.score, res.if_score = True, s_x, s_i
        res.is_anomaly = s_x > self.thr_x
        res.features = {c: (None if pd.isna(v) else float(v)) for c, v in last.items()}
        res.clean = {s: (None if pd.isna(cl[g].iloc[-1][s]) else float(cl[g].iloc[-1][s]), str(fl[g].iloc[-1][s]))
                     for g in cl for s in cl[g].columns}
        # model-table history for incident evidence
        if not self.hist_cols:
            self.hist_cols = list(mt.columns)
        self.hist[self.n] = (res.time, last.to_numpy(dtype=float))
        for k in [k for k in self.hist if k < self.n - HIST_STEPS]:
            del self.hist[k]
        # data quality summary on the watched sensors
        flags = pd.concat([fl["pressure"][[s for s in WATCHED if s in P_SENSORS]], fl["flow"][["p227", "p235"]]], axis=1).iloc[-1]
        res.quality = {q: int((flags == q).sum()) for q in ("ok", "frozen", "outlier", "imputed", "missing")}
        # alert tracker
        before = self.tracker.current
        changed = self.tracker.update(self.n, s_x, s_i)
        cur = self.tracker.current
        if changed is not None and changed.status == "open":
            rec = self._new_incident(changed, res.time)
            res.incident, res.incident_event = rec, "opened"
        elif changed is not None and changed.status == "closed":
            rec = self.incidents[changed.id]
            self._refresh(rec, changed, res.time, closed=True)
            res.incident, res.incident_event = rec, "closed"
        elif cur is not None:
            rec = self.incidents[cur.id]
            age = self.n - cur.open_idx
            was_confirmed = rec["confirmed"]
            if age in RECLASSIFY_AGES or (cur.confirmed and not was_confirmed):
                self._refresh(rec, cur, res.time)
                res.incident, res.incident_event = rec, "updated"
            else:
                rec["peak_score"] = cur.peak_score
        res.health, res.status = self._health(res)
        self.last = res
        self.recent.append(dict(time=res.time, score=s_x, if_score=s_i, is_anomaly=res.is_anomaly,
                                open_incident=(self.tracker.current.id if self.tracker.current else None)))
        return res

    # ------------------------------------------------------------------ incidents
    def _rows(self, lo_n: int, hi_n: int) -> pd.DataFrame:
        ns = [k for k in sorted(self.hist) if lo_n <= k <= hi_n]
        return pd.DataFrame([self.hist[k][1] for k in ns], index=pd.DatetimeIndex([self.hist[k][0] for k in ns]),
                            columns=self.hist_cols)

    def _classify(self, inc, upto_n: int) -> dict:
        rows = self._rows(inc.open_idx - PRE_STEPS, min(upto_n, inc.open_idx + 864))
        d = describe(rows, self.T)
        f = self.last_feats
        zs = sorted([(float(f[f"z_{s}"]), s) for s in P_SENSORS if s not in UNRELIABLE_SENSORS and f"z_{s}" in f and pd.notna(f[f"z_{s}"])])
        d["sensors"] = [s for z, s in zs[:3] if z < -2.0]
        return d

    def _new_incident(self, inc, now: pd.Timestamp) -> dict:
        rec = dict(local_id=inc.id, db_id=None, source=self.source, status="open", confirmed=False, tier="warning",
                   open_time=now, start_time=self.times[len(self.times) - 1 - (self.n - inc.start_idx)] if (self.n - inc.start_idx) < len(self.times) else now,
                   end_time=None, peak_score=inc.peak_score)
        self.incidents[inc.id] = rec
        self._refresh(rec, inc, now)
        return rec

    def _refresh(self, rec: dict, inc, now: pd.Timestamp, closed: bool = False):
        d = self._classify(inc, self.n)
        rec.update(type=d["type"], severity=d["severity"], est_flow_m3h=d["est_flow_m3h"], zone=d["zone"],
                   zone_ranking=d["zone_ranking"], reasons=d["reasons"], sensors=d["sensors"],
                   evidence={k: v for k, v in d["evidence"].items()},
                   confirmed=inc.confirmed, tier="confirmed" if inc.confirmed else "warning",
                   peak_score=inc.peak_score, updated_at=now)
        if closed:
            rec["status"], rec["end_time"] = "closed", now
        rec["message"] = self._message(rec)

    @staticmethod
    def _message(rec: dict) -> str:
        zone = f" Probable zone: {rec['zone']}." if rec.get("zone") else ""
        sens = f" Affected sensors: {', '.join(rec['sensors'])}." if rec.get("sensors") else ""
        mins = int(((rec["end_time"] or rec["updated_at"]) - rec["open_time"]).total_seconds() // 60)
        tier = "confirmed by a second detector" if rec["confirmed"] else "single-detector warning"
        return (f"{rec['severity'].title()}-severity {rec['type'].replace('_', ' ')} alert ({tier}). Opened {rec['open_time']:%d-%b-%Y %H:%M}."
                f"{zone}{sens} Estimated extra flow {rec['est_flow_m3h']} m3/h. Abnormal for {mins} min so far. "
                f"Evidence: {'; '.join(rec['reasons'])}. Recommended action: operator inspection of the indicated area.")

    # ------------------------------------------------------------------ health
    def _health(self, res: StepResult) -> tuple[float, str]:
        pen = {"low": 10, "medium": 25, "high": 45, "critical": 65}
        h = 100.0
        cur = self.tracker.current
        if cur is not None:
            rec = self.incidents[cur.id]
            h -= pen[rec["severity"]]
        elif res.is_anomaly:
            h -= 10
        n_watched = max(sum(res.quality.values()), 1)
        h -= 0.5 * 100 * (n_watched - res.quality.get("ok", 0)) / n_watched
        h = float(np.clip(h, 0, 100))
        status = "High Risk" if (cur is not None and self.incidents[cur.id]["severity"] in ("high", "critical")) else \
            "Warning" if (cur is not None or res.is_anomaly) else "Normal"
        return h, status

    # ------------------------------------------------------------------ evidence (expected vs actual)
    def evidence_series(self, hours: int = 48) -> dict:
        """Actual vs expected network-mean pressure and total inflow over the last `hours` (expected = weekly profile)."""
        buf = self.frame().iloc[-hours * 12:]
        slots = weekly_slot(buf.index)
        prof = self.art.fp.profile
        rel = [s for s in P_SENSORS if s not in UNRELIABLE_SENSORS]
        exp_p = prof[rel].loc[slots].mean(axis=1).to_numpy()
        exp_q = prof[["p227", "p235"]].loc[slots].sum(axis=1).to_numpy()
        j = lambda a: [None if pd.isna(x) else round(float(x), 3) for x in a]
        return dict(time=[t.isoformat() for t in buf.index], pressure_actual=j(buf[rel].mean(axis=1)), pressure_expected=j(exp_p),
                    inflow_actual=j(buf[["p227", "p235"]].sum(axis=1)), inflow_expected=j(exp_q))

    def sensor_series(self, sensor: str, hours: int = 24) -> dict:
        buf = self.frame().iloc[-hours * 12:]
        slots = weekly_slot(buf.index)
        exp = self.art.fp.profile[sensor].loc[slots].to_numpy() if sensor in self.art.fp.profile.columns else [np.nan] * len(buf)
        j = lambda a: [None if pd.isna(x) else round(float(x), 3) for x in a]
        return dict(time=[t.isoformat() for t in buf.index], actual=j(buf[sensor]), expected=j(exp))


class Engine:
    """Holds one StreamState per source."""
    def __init__(self, art: Artifacts | None = None):
        self.art = art or Artifacts()
        self.states: dict[str, StreamState] = {}

    def state(self, source: str) -> StreamState:
        if source not in self.states:
            self.states[source] = StreamState(source, self.art)
        return self.states[source]
