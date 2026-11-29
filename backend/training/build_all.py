"""Rebuild every derived file from the raw BattLeDIM CSVs (they are not stored in git: too large).

Run from backend/:   .venv/Scripts/python.exe training/build_all.py [--skip-train]
Order (about 20-30 minutes in total on a laptop):
  1 build_features        data/processed/features_{2018,2019}.pkl      (cleaning + causal features)
  2 synthetic/generate    data/synthetic/synthetic_runs.joblib         (70 labelled synthetic runs, seed 42)
  3 build_model_tables    data/processed/model_*.pkl, real_events.csv
  4 build_model_tables_v2 data/processed/model_real_v2_*.pkl, model_synth_v2.pkl
  5 train_eval            models/detectors.joblib, data/results/*      (5-fold CV, final fit, real-2019 test)
  6 export_live_artifacts models/live_models.joblib, imputation_profile.joblib, live_config.json  (what the API loads)
The committed models/ folder already contains the outputs of steps 5-6, so you only need this script to reproduce them.
"""
import subprocess
import sys
import time
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
STEPS = [("build_features", "training/build_features.py"), ("generate synthetic data", "synthetic/generate.py"),
         ("build model tables", "training/build_model_tables.py"), ("build model tables v2", "training/build_model_tables_v2.py"),
         ("train and evaluate", "training/train_eval.py"), ("export live artifacts", "training/export_live_artifacts.py")]


def main():
    steps = STEPS[:4] if "--skip-train" in sys.argv else STEPS
    for i, (name, script) in enumerate(steps, 1):
        t = time.time()
        print(f"\n=== [{i}/{len(steps)}] {name} ({script}) ===", flush=True)
        r = subprocess.run([sys.executable, script], cwd=BACKEND)
        if r.returncode != 0:
            sys.exit(f"step failed: {script}")
        print(f"--- done in {time.time() - t:.0f} s", flush=True)
    print("\nAll done.")


if __name__ == "__main__":
    main()
