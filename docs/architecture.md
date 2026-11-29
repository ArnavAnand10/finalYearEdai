# AquaWatch: Architecture and Decisions

Status: high-level architecture agreed on 2026-11-28. No code written yet.

## 1. Goal

An MVP water-monitoring platform that ingests 5-minute sensor data, learns normal behaviour, detects abnormal behaviour (probable leaks and other anomalies), classifies and ranks incidents, estimates the probable zone, raises alerts and shows everything on a dashboard.

Primary user: water utility network operator. Sensor-based only (no images, no hardware). No LLM component.

## 2. Data

**Primary dataset:** BattLeDIM L-Town (Zenodo record 4017659, CC-BY-4.0), stored in `data/raw`.

| Signal | Count | Units |
|---|---|---|
| Pressure sensors | 33 | m |
| Flow sensors (`p227`, `p235`, `PUMP_1`) | 3 | m3/h |
| Tank level (`T1`) | 1 | m |
| AMR demand meters | 82 | L/h |
| Leak ground truth (per pipe) | 14 cols (2018), 23 cols (2019) | m3/h |

- 2018 = historical (training) year, 2019 = evaluation (test) year.
- Resolution 5 minutes, 105,120 rows per file per year.
- CSV quirks: `;` separator, `,` decimal.
- `dataset_configuration.yaml` lists 33 leaks (14 starting in 2018, 19 in 2019), abrupt or incipient. The EDA report says 28 (14 per year). Discrepancy to be verified in profiling.
- Known data issues from the EDA report: pressure sensor `n215` about 25% frozen, flow sensor `PUMP_1` about 30% frozen. Leak labels are extremely imbalanced (at least one leak active in 97.8% of 2018 hours and 100% of 2019 hours).

**Synthetic data (approved, Option A):** inject labelled anomalies into a copy of cleaned BattLeDIM normal behaviour so data stays realistic. All synthetic rows carry `source = 'synthetic'`. Seven scenarios:

1. Small continuous leak
2. Gradually increasing leak
3. Sudden burst
4. Abnormally high consumption
5. Sensor malfunction (stuck/frozen)
6. Missing readings
7. Unexpected night-time consumption

For each scenario, document: how it was generated, normal assumptions, leak assumptions, noise added, start and end time, severity, and expected model behaviour.

## 3. Data flow

```
BattLeDIM CSVs (+ synthetic)
   |
[1] Simulator --REST--> [2] Ingestion API (FastAPI)
                              |
                       [3-7 inside the same FastAPI backend]
                       cleaning -> features -> detector ->
                       classification/severity/zone -> alerts
                              |
                         TimescaleDB
                              |
                       [8] API endpoints  <--polling-->  [9] React dashboard
```

| # | Stage | Input | What it does | Output |
|---|---|---|---|---|
| 1 | Sensor simulator | CSVs | Replays one 5-minute timestamp (all sensors) every 2-5 s, speed configurable | HTTP POSTs |
| 2 | Ingestion API | Reading batches | Schema check, stores raw row unchanged | `raw_readings` |
| 3 | Validation/cleaning | Raw rows | Duplicates, timestamps, frozen-sensor masking, Hampel outlier filter, gap imputation (EDA pipeline, applied incrementally) | `clean_readings` with quality flags |
| 4 | Feature engine | Clean readings + baseline profile | Subtract weekday/hour profile (learned on 2018 only) to get residuals; rolling stats; minimum night flow | `features` |
| 5 | Detector | Features | Baselines (z-score, IQR, minimum night flow) and ML (Isolation Forest + one more); model loaded from disk | `anomaly_scores` |
| 6 | Classification, severity, zone | Scores + evidence | Type (leak, burst, high consumption, pressure anomaly, sensor issue, unknown); severity (low/medium/high/critical); probable zone; groups consecutive abnormal windows into incidents | `incidents` |
| 7 | Alerting | Incidents | Opens, updates and closes alerts by threshold | `alerts` |
| 8 | FastAPI endpoints | Tables | `POST /sensor-reading`, `GET /latest-status`, `/anomalies`, `/leaks`, `/sensor/{id}`, `/network-health`, `/alerts` | JSON |
| 9 | React dashboard | API (polling) | Network overview, live charts, alert list, sensor detail, alert evidence (expected vs actual), analytics | UI |

**Offline side (run once before streaming):** train and evaluate models on 2018, test on 2019, save the baseline profile and model files. The evaluation script produces the report metrics.

## 4. Decisions log

| Decision | Choice | Notes |
|---|---|---|
| Dataset | BattLeDIM + synthetic (Option A: inject into normal data) | Synthetic always labelled |
| Granularity | 5-minute for the main pipeline | Hourly can be derived as a view |
| Streaming | Simulated replay through REST | No Kafka/MQTT |
| Storage | TimescaleDB (Docker) | User decision |
| Backend | FastAPI, single process | No separate worker |
| Frontend | React | Polling every few seconds, no WebSockets |
| Zones | Correlation clustering of pressure sensors (on seasonal residuals) | No official zone labels exist; flow sensors and tank are outside the clustering |
| Synthetic scenarios | All 7 | See section 2 |
| Deployment | Docker Compose | TimescaleDB, backend, simulator, dashboard |

## 5. Out of scope (MVP)

Kafka/MQTT, autoencoder, ESP32/hardware, Grafana, exact pipe-level localisation, image/thermal/satellite data, LLM explanations, water-theft detection.

## 6. Evaluation

Do not report plain accuracy. Report:
- event recall
- time to detection (TTD)
- false alarms per month
- zone-level localisation accuracy
- precision, recall, F1 at the chosen threshold
- processing latency

Because 2019 has no clean normal period, false-alarm evaluation uses the synthetic scenarios and/or pre-leak windows (to be finalised during profiling).

## 7. Grading weights (for prioritisation)

Streaming/data engineering 25%, anomaly model 20%, architecture 15%, dashboard 10%, accuracy 10%, innovation 10%, IoT integration 5%, documentation 5%.

## 8. Open items

- Deadline and team size (not yet given).
- Verify the 33-vs-28 leak count against the raw files.
- Decide exact false-alarm evaluation method (see section 6).
- Decide whether to download `L-TOWN_Real.inp` (177 MB, not needed unless doing hydraulic localisation).
- Project code layout (to be agreed before writing code).
