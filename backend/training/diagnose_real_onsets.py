"""Read-only diagnosis: can ANY current feature see each real leak onset?

For every real onset and every key feature, take the strongest value (in the anomalous direction) over the next H days
and rank it against the same quantity at every other start time of that year. Percentile >= 0.95 means the feature
visibly moved after the onset compared with ordinary periods. No model is trained here and no thresholds are tuned.

Run from backend/:   .venv/Scripts/python.exe training/diagnose_real_onsets.py
"""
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
HORIZONS = (1, 3, 7)
TH = 0.95

# feature -> sign (+1: a rise is anomalous, -1: a drop is anomalous)
FEATURES = {
    "d_net_mean_res_1h": -1, "d_net_mean_res_6h": -1, "d_net_mean_res_24h": -1,
    "d_net_min_z_24h": -1, "d_net_frac_low_24h": +1,
    "d_inflow_res_6h": +1, "d_inflow_res_24h": +1,
    "mnf_dev_3n": +1, "mnf_dev_7d": +1, "mnf_ratio": +1,
}
ZONE_RES = ["d_zone_{}_res_24h"]       # zone-min feature is built below


def forward_max(x: pd.Series, steps: int) -> pd.Series:
    """max of x over [t, t+steps) (forward-looking)."""
    return x[::-1].rolling(steps, min_periods=max(steps // 4, 1)).max()[::-1]


def main():
    ev = pd.read_csv(PROC / "real_events.csv", parse_dates=["start", "end", "peak_time"])
    ev["ramp_days"] = (ev.peak_time - ev.start).dt.total_seconds() / 86400
    rows = []
    for year in (2018, 2019):
        df = pd.read_pickle(PROC / f"model_real_{year}.pkl")
        zcols = [c for c in df.columns if c.startswith("d_zone_") and c.endswith("_res_24h")]
        feats = {k: s * df[k] for k, s in FEATURES.items()}
        feats["zone_min_res_24h"] = -df[zcols].min(axis=1)          # strongest zone pressure drop
        for H in HORIZONS:
            steps = H * 288
            ranks = {}
            for name, x in feats.items():
                m = forward_max(x, steps)
                valid = m.iloc[WARMUP: len(m) - steps].dropna().to_numpy()
                ranks[name] = (m, np.sort(valid))
            for _, e in ev[ev.start.dt.year == year].iterrows():
                t = df.index.searchsorted(e.start)
                if t < WARMUP:
                    continue
                row = dict(year=year, pipe=e["pipe"], start=e.start, H=H, leak_type=e.leak_type,
                           peak_flow=e.peak_flow_m3h, size=str(e.size_class), ramp_days=round(e.ramp_days, 1),
                           active_before=int(((ev.start < e.start) & (ev.end > e.start)).sum()))
                for name, (m, srt) in ranks.items():
                    v = m.iloc[t]
                    row[name] = np.nan if np.isnan(v) else np.searchsorted(srt, v) / len(srt)
                rows.append(row)
    D = pd.DataFrame(rows)
    names = list(FEATURES) + ["zone_min_res_24h"]
    D["best"] = D[names].max(axis=1)
    D["best_feature"] = D[names].idxmax(axis=1)
    D["any95"] = D["best"] >= TH
    D.to_csv(OUT / "real_onset_diagnosis.csv", index=False)

    n_on = D.groupby("year").pipe_count if False else D[D.H == 3].groupby("year").size().to_dict()
    print(f"Onsets analysed (after warm-up): {n_on}.  Share of onsets where a feature's post-onset peak is in the top 5% of the year\n")
    for H in HORIZONS:
        d = D[D.H == H]
        print(f"--- horizon {H} d ---")
        tab = pd.DataFrame({y: (g[names] >= TH).mean() for y, g in d.groupby("year")})
        tab["both"] = (d[names] >= TH).mean()
        tab.loc["ANY feature"] = [g["any95"].mean() for _, g in d.groupby("year")] + [d["any95"].mean()]
        print(tab.round(2).to_string(), "\n")
    d3 = D[D.H == 3]
    print("--- horizon 3 d: share of onsets with ANY feature in the top 5%, by group ---")
    for col in ("size", "leak_type"):
        print(d3.groupby(col)["any95"].agg(["mean", "size"]).round(2).to_string(), "\n")
    d3 = d3.assign(overlap=pd.cut(d3.active_before, [-1, 2, 6, 99], labels=["0-2 active", "3-6 active", "7+ active"]))
    print(d3.groupby("overlap", observed=True)["any95"].agg(["mean", "size"]).round(2).to_string(), "\n")
    print("Correlation of best percentile with peak flow / ramp days / leaks already active (H=3):")
    print(d3[["best", "peak_flow", "ramp_days", "active_before"]].corr(method="spearman")["best"].round(2).to_string())
    print("\nOnsets with NO feature in the top 5% even at 7 days:")
    d7 = D[D.H == 7]
    print(d7[~d7.any95][["year", "pipe", "start", "leak_type", "peak_flow", "ramp_days", "active_before", "best"]]
          .round(2).to_string(index=False))


if __name__ == "__main__":
    main()
