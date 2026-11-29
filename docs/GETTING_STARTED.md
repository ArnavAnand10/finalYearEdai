# Getting started

Everything needed to run AquaWatch from a fresh clone. Commands are for Windows PowerShell; on macOS/Linux use
`.venv/bin/python` instead of `.venv\Scripts\python.exe`.

## 0. What is here and what is not
* **Done:** data pipeline, models, evaluation, incident logic (type / severity / zone), the streaming engine, the FastAPI
  backend, the TimescaleDB layer and the sensor simulator.
* **Also built:** the React dashboard (`frontend/`).
* **Not built yet:** the consumption forecast, Docker services for the backend and dashboard, the report. The database layer is
  written but has only been tested in memory-only mode so far (see section 6).
* **In git:** all code, the small trained models (`backend/models/`), the raw BattLeDIM CSVs (`data/raw/`, CC-BY-4.0, Zenodo
  record 4017659), result tables (`data/results/`).
* **Not in git (rebuilt by script):** `data/processed/*.pkl` and the synthetic runs `data/synthetic/*.joblib` (files over 100 MB).

## 1. Prerequisites
* Python 3.11, Git, Docker Desktop (for TimescaleDB). Node.js only once the dashboard exists.

## 2. Install
```powershell
git clone https://github.com/ArnavAnand10/finalYearEdai.git
cd finalYearEdai\backend
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pytest tests -q          # 33 tests should pass
```

## 3. Run the live system without rebuilding anything
The trained models and the config the API loads are committed (`backend/models/live_models.joblib`, `imputation_profile.joblib`,
`feature_profile.joblib`, `live_config.json`).

**Database (optional but intended):** start Docker Desktop, then from the repo root
```powershell
docker compose up -d          # TimescaleDB on localhost:5432, user/password/db = aquawatch (local dev defaults)
```
**API** (from `backend/`); `AQUAWATCH_DB=off` runs it in memory only, without the database:
```powershell
$env:AQUAWATCH_DB="off"       # leave unset to use TimescaleDB
.venv\Scripts\python.exe -m uvicorn app.api.main:app --port 8000
```
Open http://localhost:8000/docs for the interactive API docs.

**Simulator** (second terminal, from `backend/`). It sends 9 days of history in one fast call (fills the buffer, not scored) and then
one reading every `--interval` seconds:
```powershell
# real BattLeDIM 2019 from a chosen time
.venv\Scripts\python.exe simulator\replay.py --source real --start 2019-04-15 --steps 600 --interval 2
# a synthetic scenario (needs the synthetic data, see section 4); --from-day >= 9
.venv\Scripts\python.exe simulator\replay.py --source synthetic --list
.venv\Scripts\python.exe simulator\replay.py --source synthetic --run burst_03 --from-day 13 --steps 700 --interval 1
```
Processing takes about 0.7 s per step, so use `--interval 1` or more. Each line shows the detector score, status, network health,
latency and, when it happens, `incident opened / updated / closed` with type, severity, zone and tier.

**Dashboard** (React + Vite, needs Node.js 20+; third terminal, from the repo root):
```powershell
cd frontend
npm install
npm run dev                   # http://localhost:5173, talks to the API on localhost:8000 through /api
```
Start the API and the simulator first; the dashboard follows whichever data source (real or synthetic) is being streamed. It shows the
live network map (pipes and sensors from `L-TOWN.inp`), a status headline, alerts, the detector score timeline, the
expected-versus-actual evidence for an alert, a sensor table with 24-hour charts, and history / performance. Synthetic data is
always shown with a banner. If the API runs elsewhere set `VITE_API_TARGET=http://host:port` before `npm run dev`.

**Endpoints** (all take `?source=real|synthetic`): `POST /sensor-reading`, `POST /bootstrap`, `GET /latest-status`,
`/network-health`, `/anomalies`, `/leaks`, `/incidents`, `/alerts`, `/incidents/{id}/evidence` (expected vs actual),
`/sensor/{id}`, `/series`, `/analytics`, `/network-map` and `/network-geometry` (drawing data), `/health` (includes processing latency),
`POST /reset`.

## 4. Rebuild the derived data (only if you need to reproduce or retrain)
```powershell
cd backend
.venv\Scripts\python.exe training\build_all.py          # about 20-30 min: features, synthetic data, model tables, training, export
.venv\Scripts\python.exe training\build_all.py --skip-train   # data only
```
Run scripts from `backend/`. Order and what each step writes is documented at the top of `training/build_all.py`.
The synthetic data (`data/synthetic/`, seed 42) is needed for `--source synthetic` replays.

## 5. How the system works
```
simulator --REST--> FastAPI (/sensor-reading)
   -> 14-day rolling buffer -> cleaning (frozen, spikes, gaps) -> causal features (weekly-profile residuals, deltas, night flow, zones)
   -> XGBoost classifier score (+ Isolation Forest confirmation) -> alert tracker (open after 1 h above threshold)
   -> incident classifier: type, severity, probable zone, evidence -> TimescaleDB -> read endpoints
```
* Code: `backend/app/pipeline/stream.py` (engine), `app/alerting/incidents.py` (alert state machine), `app/classification/`
  (type / severity / zone rules), `app/features/` (features), `app/api/main.py`, `app/db/store.py`, `simulator/replay.py`.
* `tests/verify_stream.py` checks that the streaming engine reproduces the offline pipeline (differences are 0 on 300 steps).
* Thresholds: `live_config.json` has two profiles. `synthetic` = at most 2 false alarms/month on synthetic normal windows;
  `real` = label-free, about 2 alerts/month on real 2019 scores.
* Every row carries `source = real | synthetic`. Do not mix them in reports: synthetic scores are optimistic.

## 6. Known status and caveats
* Real BattLeDIM 2019 (never trained on), about 2 alerts/month: the XGBoost classifier finds 8 of 19 leaks within 3 days,
  event precision about 0.48, median delay 38 h. Synthetic scores (recall 0.96, precision 0.77) are on generated data.
* Plain accuracy is not used (almost every moment is normal). About half the real leaks barely show in the sensors.
* The TimescaleDB write path (`app/db/store.py`) is written but was not yet tested against a running database; first thing to do
  is `docker compose up -d`, start the API without `AQUAWATCH_DB=off`, run a replay, and check `/health` shows `connected`.
* The brief also lists a consumption forecast (not built).

## 7. Next steps for the team
1. Test the database path end to end (section 6).
2. Review the dashboard against a longer replay and polish it (it was built and compiled but only lightly tested).
3. Docker Compose services for the backend and dashboard.
4. Consumption forecast (listed in the brief).
5. Technical report (data, architecture, models, experiments, evaluation, limitations).
