"""TimescaleDB persistence (psycopg 3, synchronous). The engine stays database-free; the API calls this after each step."""
import json
import math
from datetime import timezone
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg
from psycopg.types.json import Jsonb

from app.config import DB_DSN, SIGNAL_GROUPS
from app.features.zones import ZONE_OF
from app.pipeline.stream import F_SENSORS, L_SENSORS, P_SENSORS

SCHEMA = Path(__file__).with_name("schema.sql")
MIGRATIONS = """
ALTER TABLE incidents ADD COLUMN IF NOT EXISTS confirmed BOOLEAN DEFAULT FALSE;
ALTER TABLE incidents ADD COLUMN IF NOT EXISTS tier TEXT;
ALTER TABLE incidents ADD COLUMN IF NOT EXISTS peak_score DOUBLE PRECISION;
ALTER TABLE incidents ADD COLUMN IF NOT EXISTS est_flow_m3h DOUBLE PRECISION;
ALTER TABLE incidents ADD COLUMN IF NOT EXISTS reasons TEXT[];
ALTER TABLE incidents ADD COLUMN IF NOT EXISTS zone_ranking JSONB;
ALTER TABLE incidents ADD COLUMN IF NOT EXISTS open_time TIMESTAMPTZ;
ALTER TABLE incidents ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ;
ALTER TABLE alerts ADD COLUMN IF NOT EXISTS tier TEXT;
ALTER TABLE alerts ADD COLUMN IF NOT EXISTS severity TEXT;
"""


def _ts(t: pd.Timestamp):
    return t.to_pydatetime().replace(tzinfo=timezone.utc)


def _clean(o):
    """JSON-safe: NaN/inf -> None, numpy -> python."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if (math.isnan(o) or math.isinf(o)) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


class Store:
    def __init__(self, dsn: str = DB_DSN):
        self.conn = psycopg.connect(dsn, autocommit=True)

    def migrate(self):
        self.conn.execute(SCHEMA.read_text())
        self.conn.execute(MIGRATIONS)
        sensors = []
        for s in P_SENSORS:
            sensors.append((s, "pressure", "m", ZONE_OF.get(s)))
        for s in F_SENSORS:
            sensors.append((s, "flow", "m3/h", None))
        for s in L_SENSORS:
            sensors.append((s, "level", "m", None))
        with self.conn.cursor() as cur:
            cur.executemany("INSERT INTO sensors (sensor_id, sensor_type, unit, zone) VALUES (%s,%s,%s,%s) "
                            "ON CONFLICT (sensor_id) DO NOTHING", sensors)

    # ------------------------------------------------------------------ writes
    def write_step(self, res, scenario: str | None = None):
        t = _ts(res.time)
        with self.conn.cursor() as cur:
            cur.executemany("INSERT INTO raw_readings (time, sensor_id, value, source, scenario) VALUES (%s,%s,%s,%s,%s)",
                            [(t, s, v, res.source, scenario) for s, v in res.raw.items()])
            if not res.scored:
                return
            cur.executemany("INSERT INTO clean_readings (time, sensor_id, value, quality, source) VALUES (%s,%s,%s,%s,%s)",
                            [(t, s, v, q, res.source) for s, (v, q) in res.clean.items()])
            cur.executemany("INSERT INTO features (time, sensor_id, feature, value, source) VALUES (%s,%s,%s,%s,%s)",
                            [(t, "network", f, v, res.source) for f, v in res.features.items()])
            cur.executemany("INSERT INTO anomaly_scores (time, scope, model, score, is_anomaly, source) VALUES (%s,%s,%s,%s,%s,%s)",
                            [(t, "network", "xgboost_classifier", res.score, res.is_anomaly, res.source),
                             (t, "network", "isolation_forest", res.if_score, False, res.source)])

    def save_incident(self, rec: dict) -> int:
        """Insert (first time) or update an incident and its alert. Returns the incident id."""
        vals = dict(start_time=_ts(rec["start_time"]), end_time=_ts(rec["end_time"]) if rec["end_time"] is not None else None,
                    anomaly_type=rec["type"], severity=rec["severity"], probability=_clean(rec["peak_score"]),
                    zone=rec["zone"], sensors=rec["sensors"], evidence=Jsonb(_clean(rec["evidence"])), source=rec["source"],
                    confirmed=rec["confirmed"], tier=rec["tier"], peak_score=_clean(rec["peak_score"]),
                    est_flow_m3h=_clean(rec["est_flow_m3h"]), reasons=rec["reasons"], zone_ranking=Jsonb(_clean(rec["zone_ranking"])),
                    open_time=_ts(rec["open_time"]), updated_at=_ts(rec["updated_at"]))
        cols = list(vals)
        with self.conn.cursor() as cur:
            if rec["db_id"] is None:
                cur.execute(f"INSERT INTO incidents ({','.join(cols)}) VALUES ({','.join(['%s'] * len(cols))}) RETURNING incident_id",
                            list(vals.values()))
                rec["db_id"] = cur.fetchone()[0]
                cur.execute("INSERT INTO alerts (incident_id, created_at, status, message, tier, severity) VALUES (%s,%s,%s,%s,%s,%s)",
                            (rec["db_id"], _ts(rec["open_time"]), "open", rec["message"], rec["tier"], rec["severity"]))
            else:
                sets = ",".join(f"{c}=%s" for c in cols)
                cur.execute(f"UPDATE incidents SET {sets} WHERE incident_id=%s", list(vals.values()) + [rec["db_id"]])
                cur.execute("UPDATE alerts SET message=%s, tier=%s, severity=%s, status=%s WHERE incident_id=%s",
                            (rec["message"], rec["tier"], rec["severity"], "closed" if rec["status"] == "closed" else "open", rec["db_id"]))
        return rec["db_id"]

    def clear_source(self, source: str):
        with self.conn.cursor() as cur:
            cur.execute("DELETE FROM alerts WHERE incident_id IN (SELECT incident_id FROM incidents WHERE source=%s)", (source,))
            for tbl in ("incidents", "raw_readings", "clean_readings", "features", "anomaly_scores"):
                cur.execute(f"DELETE FROM {tbl} WHERE source=%s", (source,))

    # ------------------------------------------------------------------ reads
    def _rows(self, sql: str, params=()) -> list[dict]:
        with self.conn.cursor(row_factory=psycopg.rows.dict_row) as cur:
            cur.execute(sql, params)
            return [json.loads(json.dumps(r, default=str)) for r in cur.fetchall()]

    def incidents(self, source: str | None = None, types: list[str] | None = None, status: str | None = None, limit: int = 100):
        q, p = "SELECT * FROM incidents WHERE TRUE", []
        if source:
            q += " AND source=%s"; p.append(source)
        if types:
            q += " AND anomaly_type = ANY(%s)"; p.append(types)
        if status:
            q += " AND (CASE WHEN end_time IS NULL THEN 'open' ELSE 'closed' END)=%s"; p.append(status)
        return self._rows(q + " ORDER BY start_time DESC LIMIT %s", p + [limit])

    def alerts(self, source: str | None = None, status: str | None = None, limit: int = 100):
        q = ("SELECT a.alert_id, a.incident_id, a.created_at, a.status, a.tier, a.severity, a.message, i.anomaly_type, i.zone, "
             "i.sensors, i.est_flow_m3h, i.source FROM alerts a JOIN incidents i USING (incident_id) WHERE TRUE")
        p = []
        if source:
            q += " AND i.source=%s"; p.append(source)
        if status:
            q += " AND a.status=%s"; p.append(status)
        return self._rows(q + " ORDER BY a.created_at DESC LIMIT %s", p + [limit])

    def anomalies(self, source: str | None = None, limit: int = 200):
        q, p = "SELECT time, model, score, source FROM anomaly_scores WHERE is_anomaly", []
        if source:
            q += " AND source=%s"; p.append(source)
        return self._rows(q + " ORDER BY time DESC LIMIT %s", p + [limit])

    def counts(self, source: str):
        return self._rows("SELECT anomaly_type, severity, confirmed, count(*) n FROM incidents WHERE source=%s "
                          "GROUP BY 1,2,3 ORDER BY 1,2", (source,))
