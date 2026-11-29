# AquaWatch: handoff notes for agents and new team members

Read this first, then `docs/GETTING_STARTED.md` (how to run) and `docs/architecture.md` (design). Last updated 2026-11-29.

## Goal
Course project "AquaWatch" (water consumption and leak anomaly intelligence). Expected output is an end-to-end working prototype, not
just a model: data pipeline + ML detector + API + dashboard + alerting + evaluation + technical report. Grading weights: streaming /
data engineering 25%, anomaly model 20%, architecture 15%, dashboard 10%, accuracy 10%, innovation 10%, IoT 5%, documentation 5%.
The brief also lists a consumption forecast (not built). Deadline and team size are unknown.

## Data
* **Real:** BattLeDIM L-Town (Zenodo 4017659, CC-BY-4.0), `data/raw/` (committed). 2018 and 2019, 5-min steps, 33 pressure + 2 inflow
  (`p227`, `p235`) + `PUMP_1` + tank `T1`, 33 real leaks (14 start in 2018, 19 in 2019). The 82 demand meters carry no leak signal
  (2019 is 98.6% identical to 2018): never use them.
* **Synthetic:** 7 scenarios x 10 runs (small leak, gradual leak, burst, high consumption, sensor fault, missing data, night
  consumption), 21 days each, event around day 15, built on the real 2018 weekly profile + bootstrapped real 2018 residuals with
  injected effects (generator: `backend/synthetic/`; assumptions: `data/synthetic/README.md`). Set 1 = seed 42 (training), set 2 =
  seed 7 (extra test). Not in git (>100 MB); rebuild with `backend/training/build_all.py`.
* Real and synthetic are always kept separate and every row carries `source = real | synthetic`. Label every synthetic result as
  synthetic; it is easy data and its scores are optimistic.

## Decisions (do not reopen without a reason)
* Chosen model: **XGBoost classifier** (300 trees, depth 4, 43 delta / night-flow / data-quality features), trained on synthetic set 1 +
  real 2018 labelled windows (positive = 3 days after a real leak start, negative = no start in the previous 14 days, ambiguous
  dropped). Alert opens after the score stays above threshold for 12 steps (1 h) and closes after 24 steps below. Isolation Forest only
  confirms an alert (tier `confirmed`). An XGBoost regressor trained on real 2018 leak flow performs about the same on real 2019.
* Allowed model families: statistical baselines (z-score, IQR, night flow), Isolation Forest, XGBoost. No PCA, One-Class SVM, LOF,
  autoencoder. z-score / IQR / night-flow are baselines, not ML models.
* Out of scope: Kafka/MQTT, ESP32, Grafana, exact pipe localisation, LLM, water theft. Single FastAPI process, REST ingestion,
  TimescaleDB, React dashboard with polling.
* Zones: 4 zones from correlation clustering of pressure residuals (West, Central, East, North-West); sensor `n215` is unreliable
  and excluded from aggregates. `PUMP_1` zeros are the tank pump being off, not a fault.
* Incident type / severity / zone are hand-written rules (`backend/app/classification/`), not trained models. Severity bands by
  estimated extra flow: <8 low, <20 medium, <35 high, otherwise critical (burst +1 level).

## Evaluation rules
* Report: event precision / recall / F1, time to detection, false alarms per month, zone accuracy. Never headline plain accuracy
  (almost every step is normal). Compare models at the same alert rate (label-free threshold) and against random alert timing.
* Honest test = real 2019, never used for training or thresholds. Tune on 2018 only. A leak is active almost all the time on this
  network, so real false alarms cannot be measured cleanly.
* Real 2019 at about 2 alerts/month: XGBoost classifier finds 8 of 19 leaks within 3 days (event precision about 0.48, median delay 38 h);
  random timing finds about 16%. Synthetic set 2 (SYNTHETIC): recall 0.96, precision 0.77. About half of the real leaks barely show in
  the sensors, so real recall stays modest. Detection delay is far above the brief's 5-15 minute expectation; say so in the report.

## Tried and did NOT help on real 2019 (do not repeat)
Step and slow-leak features (`delta2.py`), local pressure features (`local.py`), conditioning pressure on the pump
(`conditioning.py`), more real training data (walk-forward), training on 2018+2019 (in-sample), blending models, and Ridge vs XGBoost.
The only precision gain: keeping alerts that two detectors agree on (regressor + classifier: precision 0.50 -> 0.69, same leaks
found; chosen after seeing 2019, so optimistic). Possible bigger lever not tried: hydraulic model of `L-TOWN.inp` (WNTR).

## Code map (run everything from `backend/`)
* `app/cleaning`, `app/features` (engine, delta, zones, pipe_zones), `app/alerting/incidents.py` (streaming alert state machine),
  `app/classification/incident_classifier.py`, `app/pipeline/stream.py` (streaming engine), `app/api/main.py`, `app/db/store.py`.
* `training/`: build, train, evaluation and experiment scripts (`train_eval.py` is the main one); `synthetic/`: generator;
  `simulator/replay.py`: sensor replay; `tests/` (33 pytest tests) and `tests/verify_stream.py`.
* The saved pickles under `backend/models/` reference the `training/detectors.py` classes, so `backend/training` must be on `sys.path`
  when loading `detectors.joblib`; the API uses `live_models.joblib` (plain sklearn/xgboost objects) instead.
* The streaming engine reproduces the offline pipeline exactly (verified) and needs about 0.7 s per 5-minute step.

## Status and next work
Done: pipeline, models, evaluation, incident logic, streaming engine, FastAPI endpoints, simulator, getting-started guide.
To do, in order: (1) test the TimescaleDB write path end to end (written, never run against a live database: start Docker Desktop, run
`docker compose up -d`, start the API without `AQUAWATCH_DB=off`, replay, `/health` must show `connected`); (2) React dashboard
(network overview, live score chart, alert list, sensor detail, alert evidence expected vs actual, analytics); (3) Docker Compose
services for backend and dashboard; (4) consumption forecast; (5) technical report incl. limitations.

## Working agreements
Clarify before large or irreversible steps (installs, deleting data, pushes). Keep results honest and reproducible: scripts write
to `data/results/`, and anything synthetic is stamped SYNTHETIC. Do not commit large data (>100 MB), `.venv`, or secrets.
