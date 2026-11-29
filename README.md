# AquaWatch: water leak and anomaly detection on BattLeDIM

Time-series anomaly detection for a water distribution network (L-Town). The pipeline cleans 5-minute SCADA data, builds
change-detection features, detects abnormal behaviour with an XGBoost classifier, opens alerts, and classifies each incident
(type, severity, probable zone).

Status: data pipeline, models, evaluation and incident logic are done. The streaming simulator, FastAPI backend,
TimescaleDB writes and the React dashboard are not built yet.

## Data
* **Real:** BattLeDIM / L-Town benchmark (Zenodo record 4017659, CC-BY-4.0): 2018 and 2019, 5-minute readings from 33 pressure
  sensors, 2 inflow sensors, one tank level and a pump, plus the real leak records (33 leaks). Not included in this repo
  (download from Zenodo into `data/raw/`; the network file `L-TOWN.inp` and the dataset config are included).
* **Synthetic (labelled `synthetic`):** 7 generated scenarios (small leak, gradual leak, burst, high consumption, sensor fault,
  missing data, night consumption), built on the real 2018 baseline with injected effects. See `data/synthetic/README.md`.
  The synthetic data is easier than the real data, so synthetic scores are optimistic.

## Model
XGBoost classifier (300 trees, depth 4) on 43 delta / night-flow / data-quality features. Trained on synthetic runs plus real 2018
leak-onset windows. An alert opens when the score stays above a threshold for 1 hour. Other detectors for comparison: z-score, IQR
and night-flow rules (statistical baselines), Isolation Forest, and an XGBoost regressor trained on real 2018 leak flow.

## Results (about 2 alerts per month)
| Test | Precision | Recall | Notes |
|---|---|---|---|
| Real 2019 (19 leaks, never trained on) | about 0.48 | 0.42 (8 of 19 within 3 days) | median delay 38 h; random timing finds about 16% |
| Synthetic, fresh seed (SYNTHETIC) | 0.77 | 0.96 | controlled test on generated data |

About half of the real leaks barely show in the sensors (small, slow-growing or hidden by other leaks), which limits real-data
recall. Real false alarms cannot be measured cleanly because a leak is almost always active. Plain accuracy is not used.

## Layout
* `backend/app`: cleaning, features, detection, alerting (incident tracker), classification (type, severity, zone), db schema
* `backend/training`: training, evaluation and experiment scripts; `backend/synthetic`: scenario generator; `backend/tests`
* `docs/architecture.md`: architecture and decisions; `docker-compose.yml`: TimescaleDB

## Reproduce
```
cd backend
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt      # Python 3.11
# put the BattLeDIM CSV files in data/raw/ (Zenodo 4017659)
.venv/Scripts/python training/build_features.py
.venv/Scripts/python synthetic/generate.py
.venv/Scripts/python training/build_model_tables.py
.venv/Scripts/python training/train_eval.py
.venv/Scripts/python -m pytest tests -q
```
