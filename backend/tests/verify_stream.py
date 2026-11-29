"""Check that the streaming engine reproduces the offline pipeline (run manually, takes a few minutes).

Run from backend/:   .venv/Scripts/python.exe tests/verify_stream.py
Bootstraps 14 days of real 2019 data, streams the next N steps one at a time, and compares each step's features and
XGBoost / Isolation Forest scores with the offline model table for the same timestamps.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from app.config import PROJECT_ROOT
from app.ingestion.loader import load_group
from app.pipeline.stream import ALL_SENSORS, Engine

N_STEPS = 300
START = pd.Timestamp("2019-04-15 00:00")


def main():
    eng = Engine()
    st = eng.state("real")
    raw = pd.concat([load_group("pressure", 2019), load_group("flow", 2019), load_group("level", 2019)], axis=1)[ALL_SENSORS]
    boot = raw.loc[START - pd.Timedelta(days=14): START - pd.Timedelta(minutes=5)]
    for ts, r in boot.iterrows():
        st.ingest(ts, r.to_dict(), score=False)
    print(f"bootstrapped {len(boot)} steps; streaming {N_STEPS} steps ...")
    off = pd.read_pickle(PROJECT_ROOT / "data" / "processed" / "model_real_v2_2019.pkl")
    art = eng.art
    sx_off = art.xgb.predict_proba(off[art.xgb_cols].to_numpy(np.float32))[:, 1]
    si_off = -art.iforest.score_samples(np.nan_to_num(off[art.if_cols].to_numpy(float), nan=0.0))
    pos = {t: i for i, t in enumerate(off.index)}
    rows, t0 = [], time.time()
    for ts, r in raw.loc[START: START + pd.Timedelta(minutes=5 * (N_STEPS - 1))].iterrows():
        res = st.ingest(ts, r.to_dict())
        i = pos[ts]
        fdiff = np.nanmax(np.abs(np.array([res.features[c] if res.features[c] is not None else np.nan for c in art.xgb_cols], float)
                                 - off[art.xgb_cols].iloc[i].to_numpy(float)))
        rows.append(dict(t=ts, s_stream=res.score, s_off=sx_off[i], i_stream=res.if_score, i_off=si_off[i], fdiff=fdiff))
    R = pd.DataFrame(rows)
    el = time.time() - t0
    print(f"{el / N_STEPS:.2f} s per step")
    print(f"XGBoost score: max |stream - offline| = {np.abs(R.s_stream - R.s_off).max():.4f}, corr {np.corrcoef(R.s_stream, R.s_off)[0, 1]:.4f}")
    print(f"IForest score: max |stream - offline| = {np.abs(R.i_stream - R.i_off).max():.4f}")
    print(f"feature max abs difference over the model columns: median {R.fdiff.median():.2e}, max {R.fdiff.max():.2e}")
    print(f"steps flagged anomalous: stream {(R.s_stream > st.thr_x).sum()}, offline {(R.s_off > st.thr_x).sum()}")


if __name__ == "__main__":
    main()
