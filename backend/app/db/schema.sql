CREATE EXTENSION IF NOT EXISTS timescaledb;

-- Sensor registry
CREATE TABLE IF NOT EXISTS sensors (
    sensor_id   TEXT PRIMARY KEY,
    sensor_type TEXT NOT NULL CHECK (sensor_type IN ('pressure', 'flow', 'level', 'demand')),
    unit        TEXT,
    zone        TEXT
);

-- Raw readings exactly as ingested (long format)
CREATE TABLE IF NOT EXISTS raw_readings (
    time      TIMESTAMPTZ      NOT NULL,
    sensor_id TEXT             NOT NULL,
    value     DOUBLE PRECISION,
    source    TEXT             NOT NULL DEFAULT 'real' CHECK (source IN ('real', 'synthetic')),
    scenario  TEXT
);
SELECT create_hypertable('raw_readings', 'time', if_not_exists => TRUE);
CREATE INDEX IF NOT EXISTS raw_readings_sensor_time ON raw_readings (sensor_id, time DESC);

-- Cleaned readings with quality flags
CREATE TABLE IF NOT EXISTS clean_readings (
    time      TIMESTAMPTZ      NOT NULL,
    sensor_id TEXT             NOT NULL,
    value     DOUBLE PRECISION,
    quality   TEXT             NOT NULL DEFAULT 'ok',  -- ok | frozen | outlier | imputed | missing
    source    TEXT             NOT NULL DEFAULT 'real'
);
SELECT create_hypertable('clean_readings', 'time', if_not_exists => TRUE);
CREATE INDEX IF NOT EXISTS clean_readings_sensor_time ON clean_readings (sensor_id, time DESC);

-- Engineered features (residuals, rolling stats, min night flow)
CREATE TABLE IF NOT EXISTS features (
    time      TIMESTAMPTZ      NOT NULL,
    sensor_id TEXT             NOT NULL,
    feature   TEXT             NOT NULL,
    value     DOUBLE PRECISION,
    source    TEXT             NOT NULL DEFAULT 'real'
);
SELECT create_hypertable('features', 'time', if_not_exists => TRUE);

-- Detector output per time step
CREATE TABLE IF NOT EXISTS anomaly_scores (
    time      TIMESTAMPTZ      NOT NULL,
    scope     TEXT             NOT NULL,  -- network | zone:<id> | sensor:<id>
    model     TEXT             NOT NULL,
    score     DOUBLE PRECISION NOT NULL,
    is_anomaly BOOLEAN         NOT NULL,
    source    TEXT             NOT NULL DEFAULT 'real'
);
SELECT create_hypertable('anomaly_scores', 'time', if_not_exists => TRUE);

-- Grouped abnormal periods
CREATE TABLE IF NOT EXISTS incidents (
    incident_id   BIGSERIAL PRIMARY KEY,
    start_time    TIMESTAMPTZ NOT NULL,
    end_time      TIMESTAMPTZ,
    anomaly_type  TEXT NOT NULL,  -- leak | burst | high_consumption | pressure_anomaly | sensor_issue | unknown
    severity      TEXT NOT NULL CHECK (severity IN ('low', 'medium', 'high', 'critical')),
    probability   DOUBLE PRECISION,
    zone          TEXT,
    sensors       TEXT[],
    evidence      JSONB,
    source        TEXT NOT NULL DEFAULT 'real'
);

CREATE TABLE IF NOT EXISTS alerts (
    alert_id     BIGSERIAL PRIMARY KEY,
    incident_id  BIGINT REFERENCES incidents (incident_id),
    created_at   TIMESTAMPTZ NOT NULL,
    status       TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'acknowledged', 'closed')),
    message      TEXT
);
