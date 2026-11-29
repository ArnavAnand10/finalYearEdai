"""SYNTHETIC test of the chosen regressor (trained on REAL 2018, old 43 features; the local features are not built for synthetic runs).

Run from backend/:   .venv/Scripts/python.exe training/synthetic_test_regressor.py
Every number printed or saved here is on SYNTHETIC data (70 generated runs). It is not a real-data result.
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
from evaluation import calibrate, evaluate_synthetic, summarise_synthetic
from train_eval import load_synthetic

warnings.filterwarnings("ignore")
OUT = PROJECT_ROOT / "data" / "results"


def main():
    runs, info, normal = load_synthetic()
    blob = joblib.load(MODELS_DIR / "leakflow_regressor_local.joblib")
    model = blob["models"]["xgb_reg (old features)"]
    cols = blob["cols_base"]
    scores = {rid: model.predict(g[cols].to_numpy(np.float32)).astype(float) for rid, g in runs.items()}
    thr = calibrate(scores, normal, 2.0)
    res = evaluate_synthetic(scores, info, thr)
    res.insert(0, "data_source", "SYNTHETIC")
    res.to_csv(OUT / "SYNTHETIC_regressor_per_run.csv", index=False)
    t = summarise_synthetic(res, normal)
    print("##### SYNTHETIC DATA (70 generated runs) - NOT a real-data result #####")
    print(f"threshold calibrated to <= 2 false alarms/month on synthetic normal windows: {thr:.3f}")
    print(t.round(2).to_string())
    print(f"false alarms per month: {t.attrs['false_alarms_per_month']:.2f} | event precision: {t.attrs['event_precision']:.2f}")


if __name__ == "__main__":
    main()
