"""Fair real-2019 comparison: every detector gets the SAME alert rate, and is compared with random alert timing.

Run from backend/:   .venv/Scripts/python.exe training/real_eval_fixed_rate.py

Why: with the synthetic thresholds the detectors raise 11-21 alerts/month on real 2019, so a 3-day credit window is hit
often by chance. Here each detector's threshold is set (without using labels) so that it raises at most R alerts per month
on 2019, then recall is compared with the recall of the same number of alerts placed at random times (Monte Carlo).
Needs data/results from train_eval.py (models in backend/models/detectors.joblib).
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import joblib
import numpy as np
import pandas as pd

from app.config import MODELS_DIR, PROJECT_ROOT
from evaluation import find_incidents
from train_eval import load_real, score_models

warnings.filterwarnings("ignore", category=RuntimeWarning)
OUT = PROJECT_ROOT / "data" / "results"
RATES = (2.0, 5.0)                 # alerts per month
WINDOWS = (1, 3, 7)                # credit windows in days
N_RANDOM = 2000
rng = np.random.default_rng(0)


def threshold_for_rate(score: np.ndarray, max_alerts: int) -> float:
    """Smallest threshold giving <= max_alerts incidents (labels are not used)."""
    s = np.nan_to_num(score, nan=-np.inf)
    cands = np.unique(np.quantile(s[np.isfinite(s)], 1 - np.logspace(-0.5, -4.5, 200)))
    for t in cands:
        if len(find_incidents(s > t)) <= max_alerts:
            return float(t)
    return float(cands[-1])


def hits(open_t: pd.DatetimeIndex, onsets: pd.DatetimeIndex, w: int) -> np.ndarray:
    return np.array([bool(((open_t >= o) & (open_t <= o + pd.Timedelta(days=w))).any()) for o in onsets])


def main():
    r18, r19, ev = load_real()
    ev19 = ev[ev.start.dt.year == 2019].reset_index(drop=True)
    onsets = pd.DatetimeIndex(ev19.start)
    bundle = joblib.load(MODELS_DIR / "detectors.joblib")
    scores = {n: np.asarray(s, dtype=float) for n, s in score_models(bundle["models"], r19).items()}
    idx = r19.index
    months = (idx[-1] - idx[0]).days / 30
    # random baseline needs alert opens to land inside the scored (non-warm-up) period
    valid = idx[8 * 288:]
    rows = []
    for rate in RATES:
        max_alerts = int(round(rate * months))
        for n, s in scores.items():
            thr = threshold_for_rate(s, max_alerts)
            inc = find_incidents(np.nan_to_num(s, nan=-np.inf) > thr)
            open_t = idx[[o for o, _ in inc]] if inc else pd.DatetimeIndex([])
            row = dict(rate_per_month=rate, detector=n, alerts=len(inc))
            for w in WINDOWS:
                h = hits(open_t, onsets, w)
                rand = np.array([hits(pd.DatetimeIndex(rng.choice(valid, size=max(len(inc), 1), replace=False)), onsets, w).mean()
                                 for _ in range(N_RANDOM)])
                row[f"recall_{w}d"] = h.mean()
                row[f"random_{w}d"] = rand.mean()
                row[f"p_{w}d"] = float((rand >= h.mean() - 1e-9).mean())   # share of random draws doing at least as well
            m = open_t[(open_t >= onsets[0])]
            first = [(open_t[(open_t >= o) & (open_t <= o + pd.Timedelta(days=3))][:1]) for o in onsets]
            ttd = [(f[0] - o).total_seconds() / 3600 for f, o in zip(first, onsets) if len(f)]
            row["ttd_median_h_3d"] = float(np.median(ttd)) if ttd else np.nan
            # detected within 3 days, by size
            h3 = hits(open_t, onsets, 3)
            for sc in ("small(<10)", "medium(10-20)", "large(>20)"):
                mask = (ev19.size_class == sc).to_numpy()
                row[f"r3d_{sc.split('(')[0]}"] = h3[mask].mean() if mask.any() else np.nan
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "real2019_fixed_rate.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"Real 2019: {len(onsets)} onsets, {months:.1f} months scored. p = share of {N_RANDOM} random placements "
          f"doing at least as well (small p = better than chance).\n")
    for rate in RATES:
        d = df[df.rate_per_month == rate].drop(columns="rate_per_month").set_index("detector")
        print(f"--- {rate} alerts/month ---")
        print(d.round(2).to_string(), "\n")


if __name__ == "__main__":
    main()
