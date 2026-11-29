from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
SYNTHETIC_DIR = PROJECT_ROOT / "data" / "synthetic"
MODELS_DIR = PROJECT_ROOT / "backend" / "models"

DB_DSN = "postgresql://aquawatch:aquawatch@localhost:5432/aquawatch"

SAMPLING_MINUTES = 5
YEARS = (2018, 2019)  # 2018 = historical/training, 2019 = evaluation
TRAIN_YEAR = 2018
TEST_YEAR = 2019

# signal group -> (file suffix, sensor_type, unit)
SIGNAL_GROUPS = {
    "pressure": ("SCADA_Pressures", "pressure", "m"),
    "flow": ("SCADA_Flows", "flow", "m3/h"),
    "level": ("SCADA_Levels", "level", "m"),
    "demand": ("SCADA_Demands", "demand", "L/h"),
}
