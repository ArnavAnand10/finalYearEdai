"""Build model-ready tables (delta + quality + night features) for real years and synthetic runs."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import pandas as pd
import yaml

from app.cleaning.cleaner import build_profile, clean_group
from app.config import MODELS_DIR, PROJECT_ROOT, RAW_DIR, SYNTHETIC_DIR
from app.features.delta import model_table
from app.features.engine import build_features
from app.features.zones import ZONES
from app.ingestion.loader import load_group, load_leakages

OUT = PROJECT_ROOT / "data" / "processed"
fp = joblib.load(MODELS_DIR / "feature_profile.joblib")
GROUPS = ("pressure", "flow", "level")
PRESS = [s for z in ZONES.values() for s in z]

# ---------------------------------------------------------------- real years
raw = {(g, y): load_group(g, y) for g in GROUPS for y in (2018, 2019)}
imp_profile = {}
for g in GROUPS:
    v, f = clean_group(raw[(g, 2018)], g)
    imp_profile[g] = build_profile(v, f)
for y in (2018, 2019):
    cl, fl = {}, {}
    for g in GROUPS:
        cl[g], fl[g] = clean_group(raw[(g, y)], g, profile=imp_profile[g])
    feats = build_features(cl, fp)
    mt = model_table(feats, fl)
    mt.to_pickle(OUT / f"model_real_{y}.pkl")
    print(f"real {y}: {mt.shape}, NaN share {mt.isna().mean().mean():.3f}")

# ---------------------------------------------------------------- real leak events
cfg = yaml.safe_load((RAW_DIR / "dataset_configuration.yaml").read_text())
rows = []
for item in cfg["leakages"][1:]:
    p = [x.strip() for x in item.split(",")]
    rows.append(dict(pipe=p[0], start=pd.Timestamp(p[1]), end=pd.Timestamp(p[2]), diameter_m=float(p[3]),
                     leak_type=p[4], peak_time=pd.Timestamp(p[5])))
ev = pd.DataFrame(rows)
peak = pd.concat([load_leakages(2018), load_leakages(2019)]).max()
ev["peak_flow_m3h"] = ev["pipe"].map(lambda p: float(peak.get(p, float("nan"))))
ev["repaired"] = ev["end"] < pd.Timestamp("2019-12-31 23:50")
ev["size_class"] = pd.cut(ev["peak_flow_m3h"], [0, 10, 20, 1e9], labels=["small(<10)", "medium(10-20)", "large(>20)"])
ev.to_csv(OUT / "real_events.csv", index=False)
print(f"real events: {len(ev)} ({(ev.start.dt.year == 2018).sum()} start 2018, {(ev.start.dt.year == 2019).sum()} start 2019); "
      f"repaired {int(ev.repaired.sum())}; size classes {ev.size_class.value_counts().to_dict()}")

# ---------------------------------------------------------------- synthetic runs
runs = joblib.load(SYNTHETIC_DIR / "synthetic_runs.joblib")
events = pd.read_csv(SYNTHETIC_DIR / "synthetic_events.csv", parse_dates=["start", "end"]).set_index("run_id")
parts = []
for rid, df in runs.items():
    cl, fl = {}, {}
    cl["pressure"], fl["pressure"] = clean_group(df[PRESS], "pressure")
    cl["flow"], fl["flow"] = clean_group(df[["p227", "p235", "PUMP_1"]], "flow")
    cl["level"], fl["level"] = clean_group(df[["T1"]], "level")
    mt = model_table(build_features(cl, fp), fl)
    mt["run_id"] = rid
    mt["scenario"] = events.loc[rid, "scenario"]
    mt["is_anomaly"] = df["is_anomaly"].to_numpy()
    mt["day"] = (df.index - df.index[0]).days
    parts.append(mt)
S = pd.concat(parts)
scen = list(dict.fromkeys(S["scenario"]))
fold_of = {}
for sc in scen:
    for i, rid in enumerate(sorted(S.loc[S.scenario == sc, "run_id"].unique())):
        fold_of[rid] = i % 5
S["fold"] = S["run_id"].map(fold_of)
S.to_pickle(OUT / "model_synth.pkl")
print(f"synthetic: {S.shape}, runs={S.run_id.nunique()}, folds={S.groupby('fold').run_id.nunique().to_dict()}")
