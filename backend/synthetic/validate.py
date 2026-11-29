"""Check that synthetic scenarios behave as designed once passed through cleaning + features."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib, numpy as np, pandas as pd
from app.cleaning.cleaner import clean_group
from app.config import MODELS_DIR, SYNTHETIC_DIR
from app.features.engine import build_features
from app.features.zones import ZONES

runs = joblib.load(SYNTHETIC_DIR / "synthetic_runs.joblib")
ev = pd.read_csv(SYNTHETIC_DIR / "synthetic_events.csv", parse_dates=["start", "end"]).set_index("run_id")
fp = joblib.load(MODELS_DIR / "feature_profile.joblib")
PRESS = [s for z in ZONES.values() for s in z]
rows = []
for rid, df in runs.items():
    cl, fl = {}, {}
    cl["pressure"], fl["pressure"] = clean_group(df[PRESS], "pressure")
    cl["flow"], fl["flow"] = clean_group(df[["p227", "p235", "PUMP_1"]], "flow")
    cl["level"], fl["level"] = clean_group(df[["T1"]], "level")
    f = build_features(cl, fp)
    e = ev.loc[rid]; lab = df["is_anomaly"].astype(bool)
    pre, dur = ~lab & (df.index < e.start), lab
    late = lab & (df.index >= e.start + pd.Timedelta(hours=36))      # after rolling windows have filled
    zk = e.zone.lower().replace("-", "")
    r = dict(run=rid, scenario=e.scenario,
             pre_dres24=f.loc[pre, "net_mean_res_24h"].mean(), pre_std=f.loc[pre, "net_mean_res_24h"].std(),
             d_pressure=f.loc[late, "net_mean_res_24h"].mean() - f.loc[pre, "net_mean_res_24h"].mean(),
             d_inflow=f.loc[late, "inflow_res_24h"].mean() - f.loc[pre, "inflow_res_24h"].mean(),
             max_mnf_dev=f.loc[dur, "mnf_dev_7d"].max(), pre_mnf_dev=f.loc[pre, "mnf_dev_7d"].abs().max(),
             max_mnf3_dev=f.loc[dur, "mnf_dev_3n"].max(), pre_mnf3_dev=f.loc[pre, "mnf_dev_3n"].abs().max(),
             mean_mnf3_dev=f.loc[late, "mnf_dev_3n"].mean())
    if e.zone in ZONES:
        own = f.loc[late, f"zone_{zk}_res_24h"].mean() - f.loc[pre, f"zone_{zk}_res_24h"].mean()
        oth = np.mean([f.loc[late, f"zone_{z.lower().replace('-','')}_res_24h"].mean() - f.loc[pre, f"zone_{z.lower().replace('-','')}_res_24h"].mean() for z in ZONES if z != e.zone])
        top = min(ZONES, key=lambda z: f.loc[late, f"zone_{z.lower().replace('-','')}_res_24h"].mean())
        r.update(d_own_zone=own, d_other_zones=oth, zone_correct=int(top == e.zone))
    if e.scenario == "sensor_fault":
        s = eval(e.sensors)[0] if isinstance(e.sensors, str) else e.sensors[0]
        g = "flow" if s.startswith("p") else "pressure"
        r["fault_flag_share"] = float((fl[g].loc[lab.values, s] == "frozen").mean() + (fl[g].loc[lab.values, s] == "imputed").mean())
    if e.scenario == "missing_data":
        allf = pd.concat([fl["pressure"], fl["flow"][["p227", "p235"]]], axis=1)
        r["missing_share_in_event"] = float((allf.loc[lab.values] != "ok").to_numpy().mean())
        r["false_flags_pre"] = float((allf.loc[pre.values] != "ok").to_numpy().mean())
    rows.append(r)
R = pd.DataFrame(rows)
pd.set_option("display.width", 200); pd.set_option("display.float_format", lambda x: f"{x:.3f}")
print("Mean per scenario (d_* = event minus pre-event, features: 24h rolling residuals):")
print(R.drop(columns="run").groupby("scenario").mean(numeric_only=True).to_string())
print("\nPre-event (normal) sanity: mean net_mean_res_24h = %.3f, std = %.3f, max |mnf_dev_7d| mean = %.2f" % (R.pre_dres24.mean(), R.pre_std.mean(), R.pre_mnf_dev.mean()))
lz = R[R.zone_correct.notna()] if "zone_correct" in R else None
if lz is not None: print("\nZone with strongest pressure drop == true leak zone (leak scenarios):", lz.groupby("scenario").zone_correct.mean().round(2).to_dict())
