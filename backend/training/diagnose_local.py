"""Do the LOCAL pressure features see real onsets better than the current ones? (2018 only, with a placebo)

Run from backend/:   .venv/Scripts/python.exe training/diagnose_local.py
Builds data/processed/local_real_{2018,2019}.pkl (continuous 2018-2019 stream) if missing, then compares on 2018:
  OLD (current 10 features) | LOCAL (12 new) | OLD+LOCAL
by the share of onsets whose post-onset peak is in the top 5% of the year vs the same share at ordinary times.
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

from app.config import PROJECT_ROOT
from app.features.local import local_features
from app.features.zones import UNRELIABLE_SENSORS, ZONE_OF
from diagnose_v2 import OLD, WARMUP, forward_max, sign_of

warnings.filterwarnings("ignore")
PROC = PROJECT_ROOT / "data" / "processed"
HORIZONS, TH = (1, 3, 7, 14), 0.95


def build():
    if (PROC / "local_real_2018.pkl").exists():
        return
    sens = [s for s in ZONE_OF if s not in UNRELIABLE_SENSORS]
    res = pd.concat([pd.read_pickle(PROC / f"features_{y}.pkl")[[f"res_{s}" for s in sens]] for y in (2018, 2019)])
    res.columns = sens
    loc = local_features(res)
    for y in (2018, 2019):
        loc[loc.index.year == y].to_pickle(PROC / f"local_real_{y}.pkl")
    print("built local features:", loc.shape)


def main():
    build()
    loc = pd.read_pickle(PROC / "local_real_2018.pkl")
    old = pd.read_pickle(PROC / "model_real_v2_2018.pkl")[list(OLD)]
    ev_all = pd.read_csv(PROC / "real_events.csv", parse_dates=["start", "end", "peak_time"])
    ev = ev_all[ev_all.start.dt.year == 2018]
    idx = old.index
    on_t = np.array([idx.searchsorted(s) for s in ev.start]); on_t = on_t[on_t >= WARMUP]
    all_on = np.array([idx.searchsorted(s) for s in ev_all.start])
    groups = {"OLD": list(OLD), "LOCAL": list(loc.columns), "OLD+LOCAL": list(OLD) + list(loc.columns)}
    data = pd.concat([old, loc], axis=1)
    rows, single = [], {}
    for H in HORIZONS:
        steps = H * 288
        pct = {}
        for c in groups["OLD+LOCAL"]:
            x = (-1 if c.startswith("loc_") and ("min" in c or "top3" in c) else (+1 if c.startswith("loc_n3") else sign_of(c))) * data[c].astype(float)
            m = forward_max(x, steps)
            pct[c] = m.iloc[WARMUP: len(m) - steps].rank(pct=True).reindex(idx)
        P = pd.DataFrame(pct)
        pm = np.ones(len(idx), bool); pm[:WARMUP] = False; pm[len(idx) - steps:] = False
        for t in all_on:
            pm[max(t - 288, 0): t + 7 * 288] = False
        single[H] = (P.iloc[on_t] >= TH).mean()
        for g, cols in groups.items():
            hit = (P[cols] >= TH).any(axis=1)
            rows.append(dict(H=H, group=g, onsets=hit.iloc[on_t].mean(), placebo=hit[pm].mean()))
    R = pd.DataFrame(rows)
    R["gap"] = R.onset_gap = R.onsets - R.placebo
    print(f"2018, {len(on_t)} onsets. onsets = share with the group in its top 5% after the start; placebo = same at ordinary times\n")
    print(R.pivot(index="group", columns="H", values=["onsets", "placebo", "gap"]).round(2).to_string())
    F = pd.DataFrame(single)
    F["max"] = F.max(axis=1)
    print("\nBest single features (share of onsets in top 5%):")
    print(F.sort_values("max", ascending=False).head(10).round(2).to_string())


if __name__ == "__main__":
    main()
