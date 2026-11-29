"""Standard classification metrics for the report (confusion matrix, accuracy, precision, recall, F1, ...).

Run from backend/:   .venv/Scripts/python.exe training/report_metrics.py

Two levels, both at the SAME alert rate for every model (label-free threshold, ~2 alerts/month on real 2019):
  POINT level: every 5-minute step is a sample. Truth (real 2019): 1 = within 3 days after a real leak start, 0 = no leak
    start in the previous 14 days (and not right after a repair), ambiguous steps dropped. Prediction: 1 = an alert is open.
    ROC-AUC / PR-AUC use the raw score (no threshold).
  EVENT level: TP = leak starts with an alert opening within 3 days; FN = leak starts missed; matched alerts / all alerts =
    event precision. Alerts not within 3 days after ANY real leak start are counted as "unmatched" (not necessarily false:
    a leak is almost always active on this network).
Also the same point-level metrics on held-out synthetic runs (is_anomaly labels) for the detectors trained on them.
Writes data/results/metrics_*.csv and metrics_report.md
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from app.config import MODELS_DIR, PROJECT_ROOT
from detectors import real_labels
from evaluation import find_incidents
from real_eval_fixed_rate import threshold_for_rate
from train_eval import WARMUP, score_models

warnings.filterwarnings("ignore")
PROC, OUT = PROJECT_ROOT / "data" / "processed", PROJECT_ROOT / "data" / "results"
RATE = 2.0


def point_metrics(y, pred, score=None) -> dict:
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    tp, fp = int(((y == 1) & (pred == 1)).sum()), int(((y == 0) & (pred == 1)).sum())
    tn, fn = int(((y == 0) & (pred == 0)).sum()), int(((y == 1) & (pred == 0)).sum())
    d = lambda a, b: a / b if b else float("nan")
    prec, rec, spec = d(tp, tp + fp), d(tp, tp + fn), d(tn, tn + fp)
    mcc_den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    out = dict(TP=tp, FP=fp, TN=tn, FN=fn, accuracy=d(tp + tn, len(y)), majority_class_accuracy=max(y.mean(), 1 - y.mean()),
               precision=prec, recall=rec, specificity=spec, FPR=d(fp, fp + tn), FNR=d(fn, fn + tp),
               F1=d(2 * prec * rec, prec + rec) if prec == prec and rec == rec else float("nan"),
               balanced_accuracy=(rec + spec) / 2, MCC=(tp * tn - fp * fn) / mcc_den if mcc_den else float("nan"),
               positives=int(y.sum()), n=len(y))
    if score is not None:
        s = np.nan_to_num(np.asarray(score, float), nan=np.nanmin(score))
        out["ROC_AUC"], out["PR_AUC"] = roc_auc_score(y, s), average_precision_score(y, s)
        out["PR_AUC_chance"] = float(y.mean())
    return out


def alert_state(score, thr, n) -> np.ndarray:
    pred = np.zeros(n, bool)
    for o, e in find_incidents(np.nan_to_num(np.asarray(score, float), nan=-np.inf) > thr):
        pred[o:e] = True
    return pred


def real_2019():
    ev = pd.read_csv(PROC / "real_events.csv", parse_dates=["start", "end", "peak_time"])
    cols = list(pd.read_pickle(PROC / "model_real_2018.pkl").columns)
    base = pd.read_pickle(PROC / "model_real_v2_2019.pkl")[cols]
    loc = pd.read_pickle(PROC / "local_real_2019.pkl")
    full = pd.concat([base, loc], axis=1)
    idx = base.index
    reg = joblib.load(MODELS_DIR / "leakflow_regressor_local.joblib")["models"]
    old = score_models(joblib.load(MODELS_DIR / "detectors.joblib")["models"], base)
    scores = {
        "XGBoost regressor + local (MAIN)": reg["xgb_reg + LOCAL"].predict(full.to_numpy(np.float32)),
        "XGBoost regressor (old features)": reg["xgb_reg (old features)"].predict(base.to_numpy(np.float32)),
        "Ridge + local": reg["ridge + LOCAL"].predict(full.to_numpy(np.float32)),
        "XGBoost classifier": old["xgboost"], "Isolation Forest": old["isolation_forest"],
        "night-flow rule": old["night_flow"], "z-score rule": old["zscore_pressure"]}
    lab = real_labels(idx, ev).to_numpy()
    use = ~np.isnan(lab) & (np.arange(len(idx)) >= WARMUP)
    months = (idx[-1] - idx[0]).days / 30
    n_max = int(round(RATE * months))
    on19 = ev[ev.start.dt.year == 2019].reset_index(drop=True)
    all_on = ev.start
    rows_p, rows_e, cms = [], [], {}
    for name, s in scores.items():
        s = np.asarray(s, float)
        thr = threshold_for_rate(s, n_max)
        pred = alert_state(s, thr, len(idx))
        m = point_metrics(lab[use], pred[use], s[use])
        rows_p.append(dict(model=name, **m))
        inc = find_incidents(np.nan_to_num(s, nan=-np.inf) > thr)
        open_t = idx[[o for o, _ in inc]] if inc else pd.DatetimeIndex([])
        det, ttd = [], []
        for _, r in on19.iterrows():
            hit = open_t[(open_t >= r.start) & (open_t <= r.start + pd.Timedelta(days=3))]
            det.append(len(hit) > 0)
            if len(hit):
                ttd.append((hit[0] - r.start).total_seconds() / 3600)
        matched = sum(any((t >= s0) and (t <= s0 + pd.Timedelta(days=3)) for s0 in all_on) for t in open_t)
        tp_e, fn_e = int(sum(det)), int(len(det) - sum(det))
        prec_e = matched / len(open_t) if len(open_t) else float("nan")
        rec_e = tp_e / len(det)
        rows_e.append(dict(model=name, alerts=len(open_t), TP_leaks_found=tp_e, FN_leaks_missed=fn_e,
                           matched_alerts=matched, unmatched_alerts=len(open_t) - matched,
                           unmatched_per_month=(len(open_t) - matched) / months, event_precision=prec_e,
                           event_recall=rec_e, event_F1=(2 * prec_e * rec_e / (prec_e + rec_e)) if prec_e + rec_e else float("nan"),
                           ttd_median_h=float(np.median(ttd)) if ttd else float("nan"),
                           ttd_min_h=min(ttd) if ttd else float("nan"), ttd_max_h=max(ttd) if ttd else float("nan")))
    return pd.DataFrame(rows_p).set_index("model"), pd.DataFrame(rows_e).set_index("model"), months


def synthetic():
    blob = joblib.load(OUT / "oof_scores.joblib")
    oof, thr, info = blob["oof"], blob["thr"], blob["info"]
    S = pd.read_pickle(PROC / "model_synth.pkl")
    lab = {r: g["is_anomaly"].to_numpy() for r, g in S.groupby("run_id", sort=False)}
    names = {"xgboost": "XGBoost classifier", "xgboost_synth": "XGBoost classifier (synthetic only)",
             "isolation_forest": "Isolation Forest", "night_flow": "night-flow rule", "zscore_pressure": "z-score rule",
             "iqr_robust": "IQR rule"}
    rows = []
    for k, nm in names.items():
        ys, ps, ss = [], [], []
        for rid, s in oof[k].items():
            i = info[rid]
            pred = alert_state(s, thr[k], len(s))
            keep = np.zeros(len(s), bool)
            keep[i["lo"]:] = True
            keep[i["t_end"]: i["t_end"] + 288] = False                  # day after the event ends is ambiguous
            ys.append(lab[rid][keep]); ps.append(pred[keep]); ss.append(np.asarray(s, float)[keep])
        rows.append(dict(model=nm, **point_metrics(np.concatenate(ys), np.concatenate(ps), np.concatenate(ss))))
    return pd.DataFrame(rows).set_index("model")


def main():
    P, E, months = real_2019()
    Sy = synthetic()
    P.to_csv(OUT / "metrics_real2019_point.csv"); E.to_csv(OUT / "metrics_real2019_event.csv")
    Sy.to_csv(OUT / "metrics_synthetic_point.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    cm = ["TP", "FP", "TN", "FN"]
    sc = ["accuracy", "majority_class_accuracy", "precision", "recall", "specificity", "FPR", "FNR", "F1", "balanced_accuracy", "MCC", "ROC_AUC", "PR_AUC", "PR_AUC_chance"]
    print(f"=== REAL 2019, POINT level (5-min steps; truth = 3 days after a real leak start), alert rate ~{RATE}/month ===")
    print(P[cm + ["positives", "n"]].to_string())
    print(P[sc].round(3).to_string(), "\n")
    print(f"=== REAL 2019, EVENT level (19 real leak starts; credit window 3 days; {months:.1f} months) ===")
    print(E.round(2).to_string(), "\n")
    print("=== SYNTHETIC held-out runs, POINT level (truth = is_anomaly) ===")
    print(Sy[cm + ["positives", "n"]].to_string())
    print(Sy[sc].round(3).to_string())
    fence = lambda df: "```\n" + df.to_string() + "\n```"
    md = ["# Metrics for the report", "", f"Alert rate: about {RATE} alerts per month on real 2019 for every model (label-free threshold).", "",
          "## Real 2019, point level", fence(P[cm + sc].round(3)), "", "## Real 2019, event level",
          fence(E.round(2))]          # synthetic metrics are deliberately NOT in the report file (circular, see context)
    (OUT / "metrics_report.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nSaved: {OUT / 'metrics_report.md'} and metrics_*.csv")


if __name__ == "__main__":
    main()
