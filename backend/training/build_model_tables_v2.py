"""Model tables v2 = v1 columns + step + slow features.

Real data is cleaned and featurised as ONE continuous 2018-2019 stream (as in production), then split by year, so the
slow (weeks-long) references have history at the start of 2019. Everything is causal, so 2018 rows are unaffected by 2019.
Imputation profile and weekly profile are still fitted on 2018 only.
Writes data/processed/model_real_v2_{2018,2019}.pkl and model_synth_v2.pkl.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
import pandas as pd

from app.cleaning.cleaner import build_profile, clean_group
from app.config import MODELS_DIR, PROJECT_ROOT, SYNTHETIC_DIR
from app.features.delta2 import model_table_v2
from app.features.engine import build_features
from app.features.zones import ZONES
from app.ingestion.loader import load_group

OUT = PROJECT_ROOT / "data" / "processed"
fp = joblib.load(MODELS_DIR / "feature_profile.joblib")
GROUPS = ("pressure", "flow", "level")
PRESS = [s for z in ZONES.values() for s in z]

# ---------------------------------------------------------------- real: one continuous stream
raw = {(g, y): load_group(g, y) for g in GROUPS for y in (2018, 2019)}
imp_profile = {}
for g in GROUPS:
    v, f = clean_group(raw[(g, 2018)], g)
    imp_profile[g] = build_profile(v, f)
cl, fl = {}, {}
for g in GROUPS:
    both = pd.concat([raw[(g, 2018)], raw[(g, 2019)]])
    cl[g], fl[g] = clean_group(both, g, profile=imp_profile[g])
mt = model_table_v2(build_features(cl, fp), fl)
for y in (2018, 2019):
    part = mt[mt.index.year == y]
    part.to_pickle(OUT / f"model_real_v2_{y}.pkl")
    print(f"real v2 {y}: {part.shape}, NaN share {part.isna().mean().mean():.3f}")

# sanity: v1 columns of 2018 must equal the old table (causality); 2019 may differ only through history
old = pd.read_pickle(OUT / "model_real_2018.pkl")
new = pd.read_pickle(OUT / "model_real_v2_2018.pkl")[old.columns]
diff = np.nanmax(np.abs(old.to_numpy(dtype=float) - new.to_numpy(dtype=float)))
print(f"max |v1 - v2| over shared 2018 columns: {diff:.2e}")

# ---------------------------------------------------------------- synthetic runs
runs = joblib.load(SYNTHETIC_DIR / "synthetic_runs.joblib")
old_s = pd.read_pickle(OUT / "model_synth.pkl")
meta = old_s[["run_id", "scenario", "is_anomaly", "day", "fold"]]
parts = []
for rid, df in runs.items():
    c, f = {}, {}
    c["pressure"], f["pressure"] = clean_group(df[PRESS], "pressure")
    c["flow"], f["flow"] = clean_group(df[["p227", "p235", "PUMP_1"]], "flow")
    c["level"], f["level"] = clean_group(df[["T1"]], "level")
    parts.append(model_table_v2(build_features(c, fp), f))
S = pd.concat(parts)
for col in meta.columns:
    S[col] = meta[col].to_numpy()
S.to_pickle(OUT / "model_synth_v2.pkl")
print(f"synthetic v2: {S.shape}")
