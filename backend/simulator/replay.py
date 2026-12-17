"""Sensor simulator: replays recorded data into the AquaWatch API as if it were a live sensor network.

Run from backend/ (API must be running):
  real BattLeDIM 2019, from a chosen time:
    .venv/Scripts/python simulator/replay.py --source real --start 2019-04-15 --steps 600 --interval 2
  a synthetic scenario run (e.g. a burst); --from-day must be >= 9 so the history buffer can fill:
    .venv/Scripts/python simulator/replay.py --source synthetic --run burst_03 --from-day 11 --steps 1000 --interval 1.5
  list synthetic run ids:  .venv/Scripts/python simulator/replay.py --source synthetic --list

Before streaming, the previous 9+ days are sent in one fast /bootstrap call (they only fill the buffer and are not scored).
Each streamed step is one POST /sensor-reading containing all sensors for that 5-minute timestamp, sent every --interval s.
Readings are labelled with their source ('real' or 'synthetic'); synthetic data is never presented as real.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
import pandas as pd
import requests

from app.config import PROJECT_ROOT
from app.ingestion.loader import load_group
from app.pipeline.stream import ALL_SENSORS

BOOT_DAYS = 9


def load_real():
    return pd.concat([load_group(g, 2019) for g in ("pressure", "flow", "level")], axis=1)


def load_synthetic(path: Path):
    return joblib.load(path)


def to_payload(row: pd.Series, cols):
    return {c: (None if pd.isna(row[c]) else float(row[c])) for c in cols}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--source", choices=["real", "synthetic"], default="real")
    ap.add_argument("--start", default="2019-04-15", help="real: first streamed timestamp")
    ap.add_argument("--run", default="burst_03", help="synthetic: run id")
    default_runs = next((p for p in (PROJECT_ROOT / "data" / "synthetic_test_seed7" / "synthetic_runs.joblib",
                                     PROJECT_ROOT / "data" / "synthetic" / "synthetic_runs.joblib") if p.exists()),
                        PROJECT_ROOT / "data" / "synthetic" / "synthetic_runs.joblib")
    ap.add_argument("--runs-file", default=str(default_runs))
    ap.add_argument("--from-day", type=int, default=11, help="synthetic: first streamed day")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--interval", type=float, default=2.0, help="seconds between readings")
    ap.add_argument("--no-reset", action="store_true", help="do not reset the API state first")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()

    if a.source == "real":
        data = load_real()
        scenario = None
        t_start = pd.Timestamp(a.start)
    else:
        runs = load_synthetic(Path(a.runs_file))
        if a.list:
            print(sorted(runs))
            return
        df = runs[a.run]
        data, scenario = df, a.run
        t_start = df.index[0] + pd.Timedelta(days=a.from_day)
    cols = [c for c in ALL_SENSORS if c in data.columns]
    boot = data.loc[t_start - pd.Timedelta(days=BOOT_DAYS): t_start - pd.Timedelta(minutes=5)]
    stream = data.loc[t_start:].iloc[: a.steps]
    if boot.empty or stream.empty:
        sys.exit("not enough data around the requested start")

    if not a.no_reset:
        requests.post(f"{a.api}/reset", params={"source": a.source, "clear_db": "true"}, timeout=60).raise_for_status()
    print(f"[{a.source}{'/' + scenario if scenario else ''}] bootstrapping {len(boot)} steps ({boot.index[0]} .. {boot.index[-1]})")
    for i in range(0, len(boot), 1000):
        chunk = boot.iloc[i: i + 1000]
        body = {"source": a.source, "readings": [{"timestamp": t.isoformat(), "values": to_payload(r, cols)} for t, r in chunk.iterrows()]}
        requests.post(f"{a.api}/bootstrap", json=body, timeout=120).raise_for_status()
    print(f"streaming {len(stream)} steps, one every {a.interval}s ...")
    for t, r in stream.iterrows():
        t0 = time.time()
        body = {"timestamp": t.isoformat(), "source": a.source, "scenario": scenario, "values": to_payload(r, cols)}
        resp = requests.post(f"{a.api}/sensor-reading", json=body, timeout=60)
        resp.raise_for_status()
        j = resp.json()
        ev = j["incident_event"]
        line = f"{t}  score {j['score']:.3f}  {j['status']:<9} health {j['network_health']:>5}  {j['latency_ms']:>6.0f} ms"
        if ev:
            inc = j["incident"]
            line += f"  <-- incident {ev}: {inc['type']} / {inc['severity']} / zone {inc['zone']} / {inc['tier']}"
        print(line, flush=True)
        time.sleep(max(0.0, a.interval - (time.time() - t0)))


if __name__ == "__main__":
    main()
