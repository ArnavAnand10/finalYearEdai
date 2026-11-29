"""Step 4: clean 2018+2019, fit profile on 2018 only, build features, sanity-check against leak labels."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from app.cleaning.cleaner import build_profile, clean_group
from app.config import MODELS_DIR, PROJECT_ROOT
from app.features.engine import INFLOW_SENSORS, build_features, fit_profile
from app.ingestion.loader import load_group, load_leakages

OUT = PROJECT_ROOT / "data" / "processed"; OUT.mkdir(exist_ok=True)
GROUPS = ("pressure", "flow", "level")

raw = {(g, y): load_group(g, y) for g in GROUPS for y in (2018, 2019)}
clean = {}
for g in GROUPS:
    v18, f18 = clean_group(raw[(g, 2018)], g)
    prof = build_profile(v18, f18)                     # cleaner's imputation profile, 2018 only
    for y in (2018, 2019):
        clean[(g, y)] = clean_group(raw[(g, y)], g, profile=prof)

def vals(y): return {g: clean[(g, y)][0] for g in GROUPS}
fit_cols = pd.concat([vals(2018)["pressure"], vals(2018)["flow"][list(INFLOW_SENSORS)], vals(2018)["level"]], axis=1)
fit_flags = pd.concat([clean[("pressure", 2018)][1], clean[("flow", 2018)][1][list(INFLOW_SENSORS)], clean[("level", 2018)][1]], axis=1)
fp = fit_profile(fit_cols, fit_flags)
MODELS_DIR.mkdir(exist_ok=True); joblib.dump(fp, MODELS_DIR / "feature_profile.joblib")

feats = {y: build_features(vals(y), fp) for y in (2018, 2019)}
for y, f in feats.items():
    f.to_pickle(OUT / f"features_{y}.pkl")
    print(f"{y}: features shape={f.shape}, share NaN={f.isna().mean().mean():.4f}")

print("\n--- sanity check against leak ground truth ---")
for y in (2018, 2019):
    lk = load_leakages(y); total = lk.sum(axis=1); n_active = (lk > 0).sum(axis=1)
    f = feats[y].dropna(subset=["net_mean_res_24h", "mnf"])
    t = total.reindex(f.index)
    print(f"\n{y}: total leak flow mean={t.mean():.1f} m3/h (range {t.min():.1f}-{t.max():.1f})")
    for col, sign in [("net_mean_res_24h", -1), ("net_frac_low_24h", 1), ("net_mean_res_6h", -1) if "net_mean_res_6h" in f else ("net_mean_res_1h", -1), ("mnf", 1), ("mnf_ratio", 1), ("inflow_res_24h", 1)]:
        r = spearmanr(f[col], t).statistic
        print(f"  Spearman({col}, total leak flow) = {r:+.3f}")
    if y == 2018:
        y_bin = (n_active.reindex(f.index) > 0).astype(int)
        for col, sign in [("net_mean_res_24h", -1), ("net_frac_low_24h", 1)]:
            print(f"  ROC-AUC any-leak vs {col}: {roc_auc_score(y_bin, sign * f[col]):.3f}  (negatives={int((y_bin==0).sum())})")
