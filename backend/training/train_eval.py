"""Train all detectors, calibrate them to one false-alarm budget, evaluate on synthetic runs and real 2019.

Run from backend/:   .venv/Scripts/python.exe training/train_eval.py [--seed 0] [--budget 2.0] [--folds 5]

Protocol (agreed 2026-11-28):
  * Synthetic: grouped CV by run (each run is scored only by models that never saw it). Detectors are scored
    out-of-fold, then ONE threshold per detector is calibrated on the pooled out-of-fold normal windows so that every
    detector has the same false-alarm budget (default 2 per month). Recall and time to detection are compared at that point.
  * Real: models fitted on all synthetic runs (XGBoost also on real 2018 onset windows) are scored on 2019, which is
    never used for training or calibration. The synthetic threshold is reused unchanged.
  * XGBoost is run twice: `xgboost` (synthetic + real 2018 labels) and `xgboost_synth` (synthetic only).
Outputs: data/results/*.csv|json and backend/models/detectors.joblib
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import joblib
import numpy as np
import pandas as pd

from app.config import MODELS_DIR, PROJECT_ROOT
from detectors import Baselines, IFDetector, XGBDetector, feature_cols, real_labels
from evaluation import (calibrate, evaluate_real, evaluate_synthetic, normal_days, summarise_synthetic)

warnings.filterwarnings("ignore", category=RuntimeWarning)       # all-NaN slices in warm-up rows are expected
PROC = PROJECT_ROOT / "data" / "processed"
OUT = PROJECT_ROOT / "data" / "results"
WARMUP = 8 * 288          # delta / night-flow features need ~8 days of history; earlier rows are mostly NaN
POST_EVENT_BUFFER = 288   # rows within 1 day after an event ends are ambiguous for supervised training

try:
    import xgboost  # noqa: F401
    HAVE_XGB = True
except ImportError:
    HAVE_XGB = False


# ----------------------------------------------------------------------------- data
def load_synthetic():
    S = pd.read_pickle(PROC / "model_synth.pkl")
    runs, info = {}, {}
    for rid, g in S.groupby("run_id", sort=False):
        a = g["is_anomaly"].to_numpy()
        nz = np.flatnonzero(a)
        runs[rid] = g
        info[rid] = dict(scenario=g["scenario"].iloc[0], lo=WARMUP, t0=int(nz[0]), t_end=int(nz[-1]) + 1,
                         fold=int(g["fold"].iloc[0]))
    normal = {rid: (i["lo"], i["t0"]) for rid, i in info.items()}
    return runs, info, normal


def load_real():
    r18, r19 = (pd.read_pickle(PROC / f"model_real_{y}.pkl") for y in (2018, 2019))
    ev = pd.read_csv(PROC / "real_events.csv", parse_dates=["start", "end", "peak_time"])
    return r18, r19, ev


# ----------------------------------------------------------------------------- training frames
def normal_frame(runs, info, rids):
    return pd.concat([runs[r].iloc[info[r]["lo"]:info[r]["t0"]] for r in rids])


def supervised_frame(runs, info, rids, real18=None, real_ev=None):
    xs, ys = [], []
    for r in rids:
        g, i = runs[r], info[r]
        y = g["is_anomaly"].to_numpy().astype(float)
        y[i["t_end"]: i["t_end"] + POST_EVENT_BUFFER] = np.nan         # ambiguous right after the event
        xs.append(g.iloc[i["lo"]:]); ys.append(pd.Series(y[i["lo"]:], index=g.index[i["lo"]:]))
    X, y = pd.concat(xs), pd.concat(ys)
    if real18 is not None:
        lab = real_labels(real18.index, real_ev[real_ev.start.dt.year == 2018])
        lab = lab.iloc[WARMUP:]
        X = pd.concat([X, real18.iloc[WARMUP:]])
        y = pd.concat([y.reset_index(drop=True), lab.reset_index(drop=True)], ignore_index=True)
        X = X.reset_index(drop=True)
    else:
        X, y = X.reset_index(drop=True), y.reset_index(drop=True)
    keep = y.notna().to_numpy()
    return X[keep], y[keep].to_numpy().astype(int)


# ----------------------------------------------------------------------------- one model set
def fit_models(runs, info, rids, real18, real_ev, seed):
    m = {"baselines": Baselines().fit(normal_frame(runs, info, rids)),
         "if": IFDetector(seed=seed).fit(normal_frame(runs, info, rids))}
    if HAVE_XGB:
        X, y = supervised_frame(runs, info, rids, real18, real_ev)
        m["xgb"] = XGBDetector(seed=seed).fit(X, y)
        X, y = supervised_frame(runs, info, rids)
        m["xgb_synth"] = XGBDetector(seed=seed).fit(X, y)
    return m


def score_models(m, df) -> dict[str, np.ndarray]:
    out = dict(m["baselines"].score(df))
    out["isolation_forest"] = m["if"].score(df)
    if "xgb" in m:
        out["xgboost"] = m["xgb"].score(df)
        out["xgboost_synth"] = m["xgb_synth"].score(df)
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=float, default=2.0, help="false alarms per month on normal windows")
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not HAVE_XGB:
        print("WARNING: xgboost is not installed; XGBoost detectors are skipped.")

    runs, info, normal = load_synthetic()
    r18, r19, ev = load_real()
    print(f"synthetic: {len(runs)} runs, {normal_days(normal):.0f} normal days; "
          f"real 2018 {r18.shape}, real 2019 {r19.shape}, {len(ev)} real events")

    # ---- 1. out-of-fold scores on synthetic runs
    oof: dict[str, dict] = {}
    for k in range(a.folds):
        train = [r for r, i in info.items() if i["fold"] != k]
        test = [r for r, i in info.items() if i["fold"] == k]
        m = fit_models(runs, info, train, r18, ev, a.seed)
        for r in test:
            for name, s in score_models(m, runs[r]).items():
                oof.setdefault(name, {})[r] = np.asarray(s, dtype=float)
        print(f"fold {k}: trained on {len(train)} runs, scored {len(test)}")

    # ---- 2. one threshold per detector, same false-alarm budget
    thr = {n: calibrate(s, normal, a.budget) for n, s in oof.items()}
    joblib.dump({"oof": oof, "thr": thr, "info": info, "normal": normal}, OUT / "oof_scores.joblib")   # for step 8
    syn_tables, per_run = {}, []
    for n, s in oof.items():
        res = evaluate_synthetic(s, info, thr[n])
        res.insert(0, "detector", n)
        per_run.append(res)
        syn_tables[n] = summarise_synthetic(res, normal)
    pd.concat(per_run).to_csv(OUT / "synthetic_per_run.csv", index=False)

    summary = pd.DataFrame({
        n: {"threshold": thr[n], "recall": t.loc["ALL", "recall"], "ttd_median_h": t.loc["ALL", "ttd_median_h"],
            "ttd_p90_h": t.loc["ALL", "ttd_p90_h"], "false_alarms_per_month": t.attrs["false_alarms_per_month"],
            "event_precision": t.attrs["event_precision"]} for n, t in syn_tables.items()}).T
    summary.to_csv(OUT / "synthetic_summary.csv")
    by_scn = pd.DataFrame({n: t["recall"].drop("ALL") for n, t in syn_tables.items()})
    by_scn.to_csv(OUT / "synthetic_recall_by_scenario.csv")
    ttd_scn = pd.DataFrame({n: t["ttd_median_h"].drop("ALL") for n, t in syn_tables.items()})
    ttd_scn.to_csv(OUT / "synthetic_ttd_by_scenario.csv")
    print(f"\n=== Synthetic (grouped CV), threshold calibrated to <= {a.budget}/month ===")
    print(summary.round(3).to_string())
    print("\nRecall by scenario:\n" + by_scn.round(2).to_string())
    print("\nMedian time to detection (h) by scenario:\n" + ttd_scn.round(1).to_string())

    # ---- 3. final models on all synthetic runs (+ real 2018), tested on untouched real 2019
    final = fit_models(runs, info, list(runs), r18, ev, a.seed)
    real_scores = {n: pd.Series(s, index=r19.index) for n, s in score_models(final, r19).items()}
    real_out, real_rows = {}, []
    for n, s in real_scores.items():
        r = evaluate_real(s, ev, thr[n], 2019)
        r["events"].to_csv(OUT / f"real2019_events_{n}.csv", index=False)
        real_out[n] = {k: v for k, v in r.items() if k != "events"}
        real_rows.append(dict(detector=n, **{k: r[k] for k in (
            "alerts", "alerts_per_month", "recall_1d", "recall_3d", "recall_7d", "ttd_median_h_3d",
            "alerts_unmatched_3d", "onsets_with_alert_already_open")}))
    real_df = pd.DataFrame(real_rows).set_index("detector")
    real_df.to_csv(OUT / "real2019_summary.csv")
    (OUT / "real2019_detail.json").write_text(json.dumps(real_out, indent=2, default=str))
    n_on = int((ev.start.dt.year == 2019).sum())
    print(f"\n=== Real 2019 ({n_on} leak onsets; synthetic thresholds, never trained on 2019) ===")
    print(real_df.round(2).to_string())
    print("\nRecall within 3 days by leak size:")
    for n, r in real_out.items():
        print(f"  {n}: {r['by_size']}")

    # ---- 4. XGBoost feature importance (what the model relies on)
    if HAVE_XGB:
        imp = final["xgb"].importances().head(15)
        imp.to_csv(OUT / "xgboost_importance_top15.csv")
        print("\nXGBoost top features:\n" + imp.round(3).to_string())

    # ---- 5. persist
    joblib.dump({"models": final, "thresholds": thr, "budget_per_month": a.budget, "seed": a.seed,
                 "feature_cols": feature_cols(r19)}, MODELS_DIR / "detectors.joblib")
    print(f"\nSaved results to {OUT} and models to {MODELS_DIR / 'detectors.joblib'}")


if __name__ == "__main__":
    main()
