"""Step-2 diagnosis on 2018 ONLY (tuning year): do the new step / slow features see real onsets, and is that more than
chance?  'Chance' = the share of ordinary start times (not within 7 days after any real onset) where the same feature
group also has a post-start peak in its own top 5%. Reporting the onset rate next to that placebo rate matters because a
group of many features hits the top-5% by luck often.

Run from backend/:   .venv/Scripts/python.exe training/diagnose_v2.py [--final-2019]   (2019 only with the flag)
"""
import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from app.config import PROJECT_ROOT

warnings.filterwarnings("ignore", category=RuntimeWarning)
PROC = PROJECT_ROOT / "data" / "processed"
OUT = PROJECT_ROOT / "data" / "results"
WARMUP = 8 * 288
HORIZONS = (1, 3, 7, 14, 30)
TH = 0.95

OLD = {"d_net_mean_res_1h": -1, "d_net_mean_res_6h": -1, "d_net_mean_res_24h": -1, "d_net_min_z_24h": -1,
       "d_net_frac_low_24h": +1, "d_inflow_res_6h": +1, "d_inflow_res_24h": +1, "mnf_dev_3n": +1,
       "mnf_dev_7d": +1, "mnf_ratio": +1}


def sign_of(col: str) -> int:
    """+1 when a rise is anomalous, -1 when a drop is anomalous."""
    if col in OLD:
        return OLD[col]
    if "frac_low" in col or "inflow" in col or "mnf" in col:
        return +1
    return -1                                    # pressure residual / min-z / zone residual: a drop is anomalous


def forward_max(x: pd.Series, steps: int) -> pd.Series:
    return x[::-1].rolling(steps, min_periods=max(steps // 4, 1)).max()[::-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final-2019", action="store_true", help="use 2019 instead of the 2018 tuning year")
    year = 2019 if ap.parse_args().final_2019 else 2018
    df = pd.read_pickle(PROC / f"model_real_v2_{year}.pkl")
    ev_all = pd.read_csv(PROC / "real_events.csv", parse_dates=["start", "end", "peak_time"])
    ev = ev_all[ev_all.start.dt.year == year]
    groups = {
        "OLD (step-1 set)": list(OLD),
        "STEP (abrupt)": [c for c in df.columns if c.startswith("st_")],
        "SLOW (incipient)": [c for c in df.columns if c.startswith("lg_")],
    }
    groups["NEW = STEP+SLOW"] = groups["STEP (abrupt)"] + groups["SLOW (incipient)"]
    groups["ALL"] = sum(groups.values(), [])[:0] + groups["OLD (step-1 set)"] + groups["NEW = STEP+SLOW"]
    idx = df.index
    on_t = np.array([idx.searchsorted(s) for s in ev.start])
    all_on = np.array([idx.searchsorted(s) for s in ev_all.start])
    print(f"Year {year} (tuning year). {len(ev)} onsets; {(on_t >= WARMUP).sum()} after the 8-day warm-up.\n")
    rows, per_feature = [], {}
    for H in HORIZONS:
        steps = H * 288
        pct = {}
        for c in sum(groups.values(), []):
            if c in pct:
                continue
            x = sign_of(c) * df[c].astype(float)
            m = forward_max(x, steps)
            if c.startswith("lg_"):
                m = m - x                                          # growth after t, not the level already reached
            valid = m.iloc[WARMUP: len(m) - steps]
            pct[c] = valid.rank(pct=True).reindex(idx)
        P = pd.DataFrame(pct)
        placebo_mask = np.ones(len(idx), bool)
        placebo_mask[:WARMUP] = False
        placebo_mask[len(idx) - steps:] = False
        for t in all_on:
            placebo_mask[max(t - 288, 0): t + 7 * 288] = False
        per_feature[H] = (P.iloc[on_t[on_t >= WARMUP]] >= TH).mean()
        for g, cols in groups.items():
            hit = (P[cols] >= TH).any(axis=1)
            avail = P[cols].notna().any(axis=1)
            for kind, sel in (("all", slice(None)), ("abrupt", ev.leak_type.eq("abrupt").to_numpy()),
                              ("incipient", ev.leak_type.eq("incipient").to_numpy())):
                t = on_t[sel]
                t = t[(t >= WARMUP)]
                ok = avail.iloc[t].to_numpy()
                rows.append(dict(H=H, group=g, kind=kind, n=int(ok.sum()),
                                 onset_rate=hit.iloc[t][ok].mean() if ok.any() else np.nan,
                                 placebo_rate=hit[placebo_mask & avail.to_numpy()].mean()))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / f"diagnosis_v2_{year}.csv", index=False)
    pd.set_option("display.width", 200)
    for kind in ("all", "abrupt", "incipient"):
        print(f"=== onsets: {kind}   (onset_rate vs placebo_rate = share of ordinary times where the group also fires) ===")
        t = R[R.kind == kind].pivot(index="group", columns="H", values=["onset_rate", "placebo_rate"])
        n = R[(R.kind == kind) & (R.H == 3)].set_index("group")["n"]
        t.columns = [f"{a[:5]}_{b}d" for a, b in t.columns]
        t.insert(0, "n_onsets", n)
        print(t.round(2).to_string(), "\n")
    print("Single features, share of onsets in the top 5% (all types), best first:")
    F = pd.DataFrame(per_feature)
    F["max"] = F.max(axis=1)
    print(F.sort_values("max", ascending=False).head(15).round(2).to_string())


if __name__ == "__main__":
    main()
