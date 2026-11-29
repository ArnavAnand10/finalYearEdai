"""FastAPI backend. One process: ingestion, cleaning, features, detection, incidents, storage and the read API.

Run from backend/:   .venv/Scripts/uvicorn app.api.main:app --port 8000
Env:  AQUAWATCH_DB=off  runs without TimescaleDB (state kept in memory only).
"""
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.pipeline.stream import ALL_SENSORS, MIN_STEPS, Engine

STATE: dict = {"engine": None, "store": None, "db_error": None, "latency_ms": [], "steps": 0}


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["engine"] = Engine()
    if os.getenv("AQUAWATCH_DB", "on").lower() != "off":
        try:
            from app.db.store import Store
            st = Store()
            st.migrate()
            STATE["store"] = st
        except Exception as e:                       # keep serving from memory if the database is unavailable
            STATE["db_error"] = str(e)
    yield


app = FastAPI(title="AquaWatch", version="0.1", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class Reading(BaseModel):
    timestamp: datetime
    source: Literal["real", "synthetic"] = "real"
    scenario: Optional[str] = None
    values: dict[str, Optional[float]] = Field(..., description="sensor_id -> value (null = missing)")


class BootstrapBody(BaseModel):
    source: Literal["real", "synthetic"] = "real"
    readings: list[dict] = Field(..., description='[{"timestamp": ..., "values": {...}}, ...] history used to fill the buffer')


def _state(source: str):
    return STATE["engine"].state(source)


def _safe(o):
    """JSON cannot carry NaN or infinity: turn them into null (evidence values can be NaN when a window has no night or day rows)."""
    if isinstance(o, dict):
        return {k: _safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_safe(v) for v in o]
    if isinstance(o, float) and (o != o or o in (float("inf"), float("-inf"))):
        return None
    return o


def _public(rec: dict | None) -> dict | None:
    if rec is None:
        return None
    return _safe(_public_raw(rec))


def _public_raw(rec: dict) -> dict:
    out = {k: v for k, v in rec.items() if k not in ("evidence",)}
    out["incident_id"] = rec["db_id"] or rec["local_id"]
    out["evidence_summary"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec["evidence"].items() if k != "zone_mean"}
    out["zone_mean_delta_m"] = {k: round(v, 3) for k, v in rec["evidence"].get("zone_mean", {}).items()}
    for k in ("open_time", "start_time", "end_time", "updated_at"):
        out[k] = rec[k].isoformat() if rec.get(k) is not None else None
    return out


@app.get("/health")
def health():
    lat = STATE["latency_ms"][-200:]
    return {"status": "ok", "database": "connected" if STATE["store"] else f"off ({STATE['db_error'] or 'disabled'})",
            "steps_processed": STATE["steps"], "avg_latency_ms": round(sum(lat) / len(lat), 1) if lat else None,
            "max_latency_ms": round(max(lat), 1) if lat else None,
            "buffers": {s: len(st.times) for s, st in STATE["engine"].states.items()}}


@app.post("/bootstrap")
def bootstrap(body: BootstrapBody):
    """Fill the history buffer (about 8+ days needed before scoring starts). Nothing is scored or stored."""
    st = _state(body.source)
    n = 0
    for r in body.readings:
        res = st.ingest(pd.Timestamp(r["timestamp"]), r["values"], score=False)
        n += 0 if res.note else 1
    return {"accepted": n, "buffered_steps": len(st.times), "needed_before_scoring": MIN_STEPS}


@app.post("/sensor-reading")
def sensor_reading(r: Reading):
    unknown = [k for k in r.values if k not in ALL_SENSORS]
    if len(unknown) == len(r.values):
        raise HTTPException(422, f"no known sensor ids; expected some of {ALL_SENSORS}")
    st = _state(r.source)
    t0 = time.perf_counter()
    res = st.ingest(pd.Timestamp(r.timestamp), {k: v for k, v in r.values.items() if k in ALL_SENSORS}, score=True)
    ms = (time.perf_counter() - t0) * 1000
    if res.note.startswith("duplicate"):
        raise HTTPException(409, res.note)
    store = STATE["store"]
    if store is not None:
        store.write_step(res, r.scenario)
        if res.incident is not None:
            store.save_incident(res.incident)
    STATE["steps"] += 1
    if res.scored:
        STATE["latency_ms"].append(ms)
    return {"time": res.time.isoformat(), "scored": res.scored, "note": res.note, "score": res.score if res.scored else None,
            "if_score": res.if_score if res.scored else None, "is_anomaly": res.is_anomaly, "status": res.status,
            "network_health": round(res.health, 1), "incident_event": res.incident_event,
            "incident": _public(res.incident), "latency_ms": round(ms, 1)}


@app.get("/latest-status")
def latest_status(source: Literal["real", "synthetic"] = "real"):
    st = _state(source)
    r = st.last
    if r is None:
        return {"source": source, "scored": False, "buffered_steps": len(st.times), "needed_before_scoring": MIN_STEPS,
                "status": "Warming up" if st.times else "No data"}
    cur = st.tracker.current
    return {"source": source, "time": r.time.isoformat(), "status": r.status, "network_health": round(r.health, 1),
            "score": r.score, "if_score": r.if_score, "threshold": st.thr_x, "is_anomaly": r.is_anomaly,
            "quality": r.quality, "open_incident": _public(st.incidents[cur.id]) if cur else None,
            "latest_values": {s: v for s, v in r.raw.items()}}


@app.get("/network-geometry")
def network_geometry_endpoint():
    """Static drawing data: sensor positions and all pipe segments from the L-Town network file."""
    from app.features.pipe_zones import network_geometry
    return network_geometry()


@app.get("/network-map")
def network_map(source: Literal["real", "synthetic"] = "real"):
    """Per-sensor state for the map: latest value, data quality, deviation from normal (z), and the zone summary."""
    from app.classification.incident_classifier import ZONE_COL, ZONE_NAMES
    from app.features.zones import UNRELIABLE_SENSORS, ZONE_OF
    st = _state(source)
    r, f = st.last, st.last_feats
    if r is None or f is None:
        raise HTTPException(404, "no scored data yet")
    cur = st.tracker.current
    inc = st.incidents[cur.id] if cur else None
    affected = set(inc["sensors"]) if inc else set()
    sensors = []
    for s, zone in ZONE_OF.items():
        val, q = r.clean.get(s, (None, "missing"))
        z = f.get(f"z_{s}")
        sensors.append(dict(id=s, zone=zone, value=val, quality=q, z=None if z is None or pd.isna(z) else round(float(z), 2),
                            reliable=s not in UNRELIABLE_SENSORS, affected=s in affected))
    def _d(v):
        return 0.0 if v is None or v != v else float(v)
    zones = {zone: dict(delta_6h_m=round(_d(r.features.get(ZONE_COL[zone])), 3), probable=bool(inc and inc.get("zone") == zone))
             for zone in ZONE_NAMES.values()}
    return {"time": r.time.isoformat(), "status": r.status, "sensors": sensors, "zones": zones,
            "incident": _public(inc) if inc else None}


@app.get("/network-health")
def network_health(source: Literal["real", "synthetic"] = "real"):
    st = _state(source)
    r = st.last
    if r is None:
        raise HTTPException(404, "no scored data yet")
    open_inc = [_public(i) for i in st.incidents.values() if i["status"] == "open"]
    return {"time": r.time.isoformat(), "network_health": round(r.health, 1), "status": r.status, "active_alerts": len(open_inc),
            "open_incidents": open_inc, "sensor_quality": r.quality,
            "definition": "100 minus a penalty for the open incident severity (low 10, medium 25, high 45, critical 65) and for the share of watched sensors that are not 'ok'"}


@app.get("/anomalies")
def anomalies(source: Literal["real", "synthetic"] = "real", limit: int = Query(200, le=2000)):
    if STATE["store"] is not None:
        return STATE["store"].anomalies(source, limit)
    return [dict(time=x["time"].isoformat(), score=x["score"]) for x in reversed(_state(source).recent) if x["is_anomaly"]][:limit]


def _mem_incidents(source, types=None, status=None):
    out = [i for i in _state(source).incidents.values() if (not types or i["type"] in types) and (not status or i["status"] == status)]
    return [_public(i) for i in sorted(out, key=lambda i: i["open_time"], reverse=True)]


@app.get("/leaks")
def leaks(source: Literal["real", "synthetic"] = "real", status: Optional[Literal["open", "closed"]] = None, limit: int = 100):
    """Probable leaks and bursts (incidents classified as leak or burst)."""
    if STATE["store"] is not None:
        return STATE["store"].incidents(source, ["leak", "burst"], status, limit)
    return _mem_incidents(source, ["leak", "burst"], status)[:limit]


@app.get("/incidents")
def incidents(source: Literal["real", "synthetic"] = "real", status: Optional[Literal["open", "closed"]] = None, limit: int = 100):
    if STATE["store"] is not None:
        return STATE["store"].incidents(source, None, status, limit)
    return _mem_incidents(source, None, status)[:limit]


@app.get("/alerts")
def alerts(source: Literal["real", "synthetic"] = "real", status: Optional[Literal["open", "closed"]] = None, limit: int = 100):
    if STATE["store"] is not None:
        return STATE["store"].alerts(source, status, limit)
    out = []
    for i in _mem_incidents(source, None, status)[:limit]:
        out.append(dict(alert_id=i["incident_id"], created_at=i["open_time"], status=i["status"], tier=i["tier"], severity=i["severity"],
                        message=i["message"], anomaly_type=i["type"], zone=i["zone"], sensors=i["sensors"]))
    return out


@app.get("/incidents/{incident_id}/evidence")
def incident_evidence(incident_id: int, source: Literal["real", "synthetic"] = "real", hours: int = 48):
    """Expected (weekly profile) vs actual network pressure and inflow, plus the classification evidence."""
    st = _state(source)
    rec = next((i for i in st.incidents.values() if incident_id in (i["db_id"], i["local_id"])), None)
    if rec is None:
        raise HTTPException(404, "incident not in memory (evidence series is kept for the current run)")
    return {"incident": _public(rec), "series": st.evidence_series(hours)}


@app.get("/sensor/{sensor_id}")
def sensor(sensor_id: str, source: Literal["real", "synthetic"] = "real", hours: int = 24):
    if sensor_id not in ALL_SENSORS:
        raise HTTPException(404, f"unknown sensor; known: {ALL_SENSORS}")
    st = _state(source)
    if not st.times:
        raise HTTPException(404, "no data yet")
    last = st.last.clean.get(sensor) if st.last else None
    return {"sensor_id": sensor_id, "latest": last[0] if last else None, "quality": last[1] if last else None,
            "series": st.sensor_series(sensor, hours)}


@app.get("/analytics")
def analytics(source: Literal["real", "synthetic"] = "real"):
    st = _state(source)
    recs = list(st.incidents.values())
    by = {}
    for i in recs:
        by.setdefault(i["type"], 0)
        by[i["type"]] += 1
    lat = STATE["latency_ms"][-500:]
    return {"incidents": len(recs), "by_type": by, "confirmed": sum(i["confirmed"] for i in recs),
            "est_flow_total_m3h": round(sum(i["est_flow_m3h"] for i in recs if i["type"] in ("leak", "burst")), 1),
            "steps_scored": len(st.recent), "avg_latency_ms": round(sum(lat) / len(lat), 1) if lat else None}


@app.get("/series")
def series(source: Literal["real", "synthetic"] = "real", hours: int = 24):
    """Recent detector scores for the live chart."""
    st = _state(source)
    rows = list(st.recent)[-hours * 12:]
    return {"threshold": st.thr_x, "points": [dict(time=x["time"].isoformat(), score=x["score"], if_score=x["if_score"],
                                                   is_anomaly=x["is_anomaly"]) for x in rows]}


@app.post("/reset")
def reset(source: Literal["real", "synthetic"] = "real", clear_db: bool = False):
    _state(source).reset()
    if clear_db and STATE["store"] is not None:
        STATE["store"].clear_source(source)
    return {"reset": source, "database_cleared": bool(clear_db and STATE["store"])}
