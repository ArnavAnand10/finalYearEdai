"""Step 8 evaluation: alerts -> incidents -> type / severity / zone, on synthetic runs (out-of-fold) and real 2019.

Run from backend/ after train_eval.py:   .venv/Scripts/python.exe training/run_incident_eval.py

Synthetic: scores are the out-of-fold scores saved by train_eval.py (thresholds = 2 false alarms/month on normal windows).
  Classification evidence thresholds come from the synthetic NORMAL windows only (no anomaly labels used).
Real 2019: final models, label-free thresholds giving ~2 alerts/month, evidence thresholds from real 2018.
  Rules were designed on physics and looked at on synthetic data, so synthetic type scores are optimistic.
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from app.alerting.incidents import run_offline
from app.classification.incident_classifier import (PRE_STEPS, describe, fit_thresholds, rank_zones, evidence)
from app.config import MODELS_DIR, PROJECT_ROOT
from app.features.pipe_zones import pipe_zone_table
from real_eval_fixed_rate import threshold_for_rate
from train_eval import WARMUP, score_models

warnings.filterwarnings("ignore")
PROC, OUT = PROJECT_ROOT / "data" / "processed", PROJECT_ROOT / "data" / "results"
TRUE_TYPE = {"small_leak": "leak", "gradual_leak": "leak", "burst": "burst", "high_consumption": "high_consumption",
             "night_consumption": "night_consumption", "sensor_fault": "sensor_fault", "missing_data": "missing_data"}
CLASSES = ["leak", "burst", "high_consumption", "night_consumption", "sensor_fault", "missing_data", "unknown"]
INITIAL, FINAL_MAX = 72, 3 * 288          # classify 6 h after the alert opened, and again at close or after 3 days


def window(df, inc, upto):
    lo = max(inc.open_idx - PRE_STEPS, 0)
    hi = min(inc.end_idx, inc.open_idx + upto, len(df))
    return df.iloc[lo:max(hi, lo + 1)]


def synthetic():
    S = pd.read_pickle(PROC / "model_synth_v2.pkl")
    blob = joblib.load(OUT / "oof_scores.joblib")
    oof, thr, info, normal = blob["oof"], blob["thr"], blob["info"], blob["normal"]
    ev = pd.read_csv(PROC.parent / "synthetic" / "synthetic_events.csv").set_index("run_id")
    runs = {rid: g for rid, g in S.groupby("run_id", sort=False)}
    T = fit_thresholds(pd.concat([runs[r].iloc[lo:hi] for r, (lo, hi) in normal.items()]))
    rows, false_inc = [], []
    for rid, g in runs.items():
        i = info[rid]
        incs = run_offline(oof["xgboost"][rid], thr["xgboost"], oof["isolation_forest"][rid], thr["isolation_forest"])
        for inc in incs:
            if i["lo"] <= inc.open_idx < i["t0"]:
                false_inc.append(dict(run_id=rid, confirmed=inc.confirmed))
        hit = [x for x in incs if i["t0"] <= x.open_idx < i["t_end"] + 12]
        if not hit:
            rows.append(dict(run_id=rid, scenario=i["scenario"], detected=False))
            continue
        inc = hit[0]
        ini, fin = describe(window(g, inc, INITIAL), T), describe(window(g, inc, FINAL_MAX), T)
        zr = [z for z, _ in rank_zones(evidence(window(g, inc, FINAL_MAX)))]
        rows.append(dict(run_id=rid, scenario=i["scenario"], detected=True, confirmed=inc.confirmed,
                         true_type=TRUE_TYPE[i["scenario"]], pred_initial=ini["type"], pred_final=fin["type"],
                         severity=fin["severity"], est_flow=fin["est_flow_m3h"], true_mag=ev.loc[rid, "magnitude"],
                         true_zone=ev.loc[rid, "zone"], zone_top1=zr[0], zone_top2=zr[:2], reasons="; ".join(fin["reasons"])))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "step8_synthetic_incidents.csv", index=False)
    D = R[R.detected]
    print(f"=== SYNTHETIC: {len(D)}/{len(R)} runs detected by XGBoost incidents; {len(false_inc)} false incidents in normal windows ===")
    fc = pd.DataFrame(false_inc)
    print(f"IF confirmation rate: true incidents {D.confirmed.mean():.2f}  vs false alarms "
          f"{fc.confirmed.mean() if len(fc) else float('nan'):.2f}  (n={len(fc)})\n")
    for col in ("pred_initial", "pred_final"):
        f1 = f1_score(D.true_type, D[col], labels=CLASSES[:6], average="macro", zero_division=0)
        acc = (D.true_type == D[col]).mean()
        print(f"--- type, {col}: accuracy {acc:.2f}, macro-F1 {f1:.2f}")
    print("\nConfusion matrix (rows = true, cols = predicted at the end):")
    cm = pd.DataFrame(confusion_matrix(D.true_type, D.pred_final, labels=CLASSES), index=CLASSES, columns=CLASSES)
    print(cm.loc[CLASSES[:6]].to_string())
    print("\nPer-scenario type accuracy (final):")
    print(D.assign(ok=D.true_type == D.pred_final).groupby("scenario", sort=False).ok.agg(["mean", "size"]).round(2).to_string())
    L = D[D.scenario.isin(["small_leak", "gradual_leak", "burst"])]
    L = L.assign(t1=L.zone_top1 == L.true_zone, t2=[z[:2] if False else (tz in z) for tz, z in zip(L.true_zone, L.zone_top2)])
    print(f"\nZone (leak scenarios, n={len(L)}): top-1 {L.t1.mean():.2f}, top-2 {L.t2.mean():.2f}; by scenario:")
    print(L.groupby("scenario", sort=False)[["t1", "t2"]].mean().round(2).to_string())
    rho = spearmanr(L.est_flow, L.true_mag)
    print(f"\nSeverity: Spearman(estimated flow, true leak flow) on leak scenarios = {rho.correlation:.2f} (n={len(L)})")
    print(D.groupby("scenario", sort=False).severity.value_counts().unstack(fill_value=0).to_string())
    return T


def real():
    blob = joblib.load(MODELS_DIR / "detectors.joblib")
    r18, r19 = (pd.read_pickle(PROC / f"model_real_v2_{y}.pkl") for y in (2018, 2019))
    ev = pd.read_csv(PROC / "real_events.csv", parse_dates=["start", "end", "peak_time"])
    ev = ev[ev.start.dt.year == 2019].reset_index(drop=True)
    pz = pipe_zone_table()
    ev["true_zone"] = ev["pipe"].map(pz["zone"])
    T = fit_thresholds(r18.iloc[WARMUP:])
    sc = {k: np.asarray(v, float) for k, v in score_models(blob["models"], r19).items()}
    months = (r19.index[-1] - r19.index[0]).days / 30
    n_alerts = int(round(2 * months))
    thr_x, thr_i = threshold_for_rate(sc["xgboost"], n_alerts), threshold_for_rate(sc["isolation_forest"], n_alerts)
    incs = run_offline(sc["xgboost"], thr_x, sc["isolation_forest"], thr_i)
    print(f"\n=== REAL 2019: {len(incs)} incidents (~2/month, thresholds label-free), {sum(i.confirmed for i in incs)} confirmed by Isolation Forest ===")
    rows = []
    for inc in incs:
        d = describe(window(r19, inc, FINAL_MAX), T)
        rows.append(dict(open=r19.index[inc.open_idx], confirmed=inc.confirmed, type=d["type"], severity=d["severity"],
                         est_flow=d["est_flow_m3h"], zone=rank_zones(d["evidence"])[0][0]))
    I = pd.DataFrame(rows)
    I.to_csv(OUT / "step8_real2019_incidents.csv", index=False)
    print("Types:", I.type.value_counts().to_dict(), "| severity:", I.severity.value_counts().to_dict())
    m = []
    for _, e in ev.iterrows():
        near = I[(I.open >= e.start) & (I.open <= e.start + pd.Timedelta(days=3))]
        if len(near):
            r = near.iloc[0]
            m.append(dict(pipe=e["pipe"], size=e.peak_flow_m3h, true_zone=e.true_zone, pred_zone=r.zone, type=r.type,
                          est_flow=r.est_flow, confirmed=r.confirmed))
    M = pd.DataFrame(m)
    print(f"\nOnsets with an incident within 3 days: {len(M)}/{len(ev)}")
    if len(M):
        print(f"zone top-1 on those: {(M.true_zone == M.pred_zone).mean():.2f} (chance 0.25; proxy ground truth = nearest sensor's zone)")
        print(f"types: {M.type.value_counts().to_dict()} | confirmed by IF: {M.confirmed.mean():.2f}")
        if len(M) > 3:
            print(f"Spearman(est flow, true peak flow) = {spearmanr(M.est_flow, M['size']).correlation:.2f}")
        M.to_csv(OUT / "step8_real2019_matched.csv", index=False)


if __name__ == "__main__":
    synthetic()
    real()
