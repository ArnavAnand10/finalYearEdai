# AquaWatch: water leak and anomaly detection on BattLeDIM

Time-series anomaly detection for a water distribution network (L-Town). The pipeline cleans 5-minute SCADA data, builds
change-detection features, detects abnormal behaviour with an XGBoost classifier, opens alerts, and classifies each incident
(type, severity, probable zone).

Status: data pipeline, models, evaluation, incident logic, the streaming engine, the FastAPI backend and the sensor simulator
are done. The React dashboard and the report are not built yet. **To run it, see [`docs/GETTING_STARTED.md`](docs/GETTING_STARTED.md).**

## Data
* **Real:** BattLeDIM / L-Town benchmark (Zenodo record 4017659, CC-BY-4.0): 2018 and 2019, 5-minute readings from 33 pressure
  sensors, 2 inflow sensors, one tank level and a pump, plus the real leak records (33 leaks). The CSV files, the network
  file `L-TOWN.inp` and the dataset config are included in `data/raw/` (CC-BY-4.0, please cite the Zenodo record).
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
* `backend/app`: cleaning, features, detection, alerting (incident tracker), classification (type, severity, zone), simulation engine (`simulation/`), FastAPI server (`api/main.py`), db schema
* `backend/training`: training, evaluation and experiment scripts; `backend/synthetic`: scenario generator; `backend/tests`
* `frontend`: React + Vite + TypeScript + Tailwind dashboard (L-Town network map, live 33-sensor table, ML analytics & incident alerts)
* `docs/architecture.md`: architecture and decisions; `docker-compose.yml`: TimescaleDB

## Running the AquaWatch Web App

### 1. Backend (FastAPI + ML Models)
```powershell
cd backend
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt      # Python 3.11
.venv\Scripts\uvicorn app.api.main:app --reload --port 8000
```
- Uses the pre-trained models in `backend/models/` (`detectors.joblib`, `leakflow_regressor_local.joblib`, `feature_profile.joblib`, `pump_conditioner.joblib`) and the L-Town network in `data/raw/L-TOWN.inp`.
- Runs built-in BattLeDIM-calibrated synthetic scenarios out of the box, and automatically enables **BattLeDIM Real 2019** replay if the 2019 SCADA CSVs are placed in `data/raw/`.

### 2. Frontend (React + Vite)
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` in your browser:
1. Select a scenario and target zone in the top bar, then click **Run Simulation**.
2. Use **Network & Sensors** to inspect the animated L-Town pipe network, pressure residuals, and live 33-sensor readings.
3. Switch to **ML Analytics** to view XGBoost leak probabilities, confidence levels, zone localization breakdown, time-series charts, and incident alerts.

## Reproduce Training & Tests
```
cd backend
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt      # Python 3.11
.venv/Scripts/python -m pytest tests -q
.venv/Scripts/python -m uvicorn app.api.main:app --port 8000               # API (AQUAWATCH_DB=off to run without the database)
.venv/Scripts/python simulator/replay.py --source real --start 2019-04-15 --steps 600 --interval 2
.venv/Scripts/python training/build_all.py                                  # rebuild derived data / retrain (optional, ~25 min)
```
Full instructions, endpoints and caveats: [`docs/GETTING_STARTED.md`](docs/GETTING_STARTED.md).
