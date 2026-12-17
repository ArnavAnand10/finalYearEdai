"""Package everything the live backend loads (no training code needed at runtime).

Run from backend/:   .venv/Scripts/python.exe training/export_live_artifacts.py
Writes backend/models/: live_models.joblib (XGBoost classifier + Isolation Forest as plain objects + column lists),
imputation_profile.joblib (weekday/hour medians fitted on 2018, used by the cleaner) and live_config.json:
  alert thresholds for two profiles
    "synthetic": calibrated on synthetic normal windows (<= 2 false alarms/month, from the out-of-fold scores)
    "real":      label-free, so the final models raise about 2 alerts/month on real 2019 scores (no labels used)
  incident-classifier thresholds (1%/99% quantiles of normal operation) for both profiles.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import joblib
import numpy as np
import pandas as pd

from app.cleaning.cleaner import build_profile, clean_group
from app.classification.incident_classifier import fit_thresholds
from app.config import MODELS_DIR, PROJECT_ROOT
from app.ingestion.loader import load_group
from real_eval_fixed_rate import threshold_for_rate
from train_eval import WARMUP, load_synthetic, score_models

PROC, OUT = PROJECT_ROOT / "data" / "processed", PROJECT_ROOT / "data" / "results"
GROUPS = ("pressure", "flow", "level")


def jsonable(T):
    return {k: [None if x is None else float(x) for x in v] for k, v in T.items()}


def main():
    bundle = joblib.load(MODELS_DIR / "detectors.joblib")
    m = bundle["models"]
    live = {"xgb": m["xgb"].model, "xgb_cols": list(m["xgb"].cols), "if": m["if"].model, "if_cols": list(m["if"].cols)}
    joblib.dump(live, MODELS_DIR / "live_models.joblib")

    prof = {}
    for g in GROUPS:
        v, f = clean_group(load_group(g, 2018), g)
        prof[g] = build_profile(v, f)
    joblib.dump(prof, MODELS_DIR / "imputation_profile.joblib")

    # ---- thresholds
    syn_thr = joblib.load(OUT / "oof_scores.joblib")["thr"]
    r18, r19 = (pd.read_pickle(PROC / f"model_real_v2_{y}.pkl") for y in (2018, 2019))
    cols = list(pd.read_pickle(PROC / "model_real_2018.pkl").columns)
    sc = score_models(m, r19[cols])
    months = (r19.index[-1] - r19.index[0]).days / 30
    n_alerts = int(round(2 * months))
    real_thr = {"xgboost": threshold_for_rate(np.asarray(sc["xgboost"], float), n_alerts),
                "isolation_forest": threshold_for_rate(np.asarray(sc["isolation_forest"], float), n_alerts)}
    runs, info, normal = load_synthetic()
    T_syn = fit_thresholds(pd.concat([runs[r].iloc[lo:hi] for r, (lo, hi) in normal.items()]))
    T_real = fit_thresholds(r18[cols].iloc[WARMUP:])
    cfg = {"thresholds": {"synthetic": {"xgb": float(syn_thr["xgboost"]), "if": float(syn_thr["isolation_forest"])},
                          "real": {"xgb": real_thr["xgboost"], "if": real_thr["isolation_forest"]}},
           "incident_thresholds": {"synthetic": jsonable(T_syn), "real": jsonable(T_real)},
           "note": "real thresholds are label-free (about 2 alerts/month on real 2019 scores); synthetic from out-of-fold calibration"}
    (MODELS_DIR / "live_config.json").write_text(json.dumps(cfg, indent=1))
    print("thresholds:", json.dumps(cfg["thresholds"]))


if __name__ == "__main__":
    main()
