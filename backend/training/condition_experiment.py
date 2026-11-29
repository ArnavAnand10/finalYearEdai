"""Experiment: condition pressure on the pump state, rebuild features, retrain the regressor, compare.

Run from backend/:   .venv/Scripts/python.exe training/condition_experiment.py
Rule fixed in advance: the conditioned features are adopted only if the 2018 time-block CV improves (Spearman or 2018
out-of-fold recall). 2019 is scored once, at the end, and printed whatever the outcome.
Stage 1: fit the conditioner on 2018, report noise reduction on 2019 (held out).
Stage 2: rebuild real features (continuous 2018-2019 stream) with conditioned residuals (+ local features).
Stage 3: XGBoost regressor on real 2018 (target = change in total leak flow); baseline = same model without conditioning.
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import r2_score

from app.cleaning.cleaner import build_profile, clean_group
from app.config import MODELS_DIR, PROJECT_ROOT
from app.features.conditioning import Adjust, PumpConditioner
from app.features.delta import model_table
from app.features.engine import build_features, residuals
from app.features.local import local_features
from app.features.zones import UNRELIABLE_SENSORS, ZONE_OF
from app.ingestion.loader import load_group, load_leakages
from evaluation import find_incidents
from real_eval_fixed_rate import hits, threshold_for_rate
from train_eval import WARMUP
from train_real_leakflow import N_BLOCKS, PURGE, eval_scores, make_xgb

warnings.filterwarnings("ignore")
PROC, OUT = PROJECT_ROOT / "data" / "processed", PROJECT_ROOT / "data" / "results"
GROUPS = ("pressure", "flow", "level")
SENS = [s for s in ZONE_OF]                      # all pressure sensors with a zone
RELIABLE = [s for s in SENS if s not in UNRELIABLE_SENSORS]


def streams():
    fp = joblib.load(MODELS_DIR / "feature_profile.joblib")
    raw = {(g, y): load_group(g, y) for g in GROUPS for y in (2018, 2019)}
    prof = {}
    for g in GROUPS:
        v, f = clean_group(raw[(g, 2018)], g)
        prof[g] = build_profile(v, f)
    cl, fl = {}, {}
    for g in GROUPS:
        cl[g], fl[g] = clean_group(pd.concat([raw[(g, 2018)], raw[(g, 2019)]]), g, profile=prof[g])
    return fp, cl, fl


def main():
    fp, cl, fl = streams()
    values = pd.concat([cl["pressure"], cl["flow"][["p227", "p235"]], cl["level"]], axis=1)
    res = residuals(values, fp)
    pump = cl["flow"]["PUMP_1"]
    idx = res.index
    fit_mask = (idx.year == 2018) & (np.arange(len(idx)) >= WARMUP)

    # ---------------- stage 1: conditioner and noise reduction (2019 held out) ----------------
    cond = PumpConditioner().fit(res, pump, fit_mask, SENS)
    joblib.dump(cond, MODELS_DIR / "pump_conditioner.joblib")
    rc = cond.transform(res, pump)
    t19 = idx.year == 2019
    r2 = {s: r2_score(res[s][t19].fillna(0), (res[s] - rc[s])[t19].fillna(0)) for s in SENS}
    print("=== Stage 1: share of pressure-residual variance explained by pump state (2019, held out) ===")
    print(pd.Series(r2).describe().round(3).to_string())
    top = pd.Series(r2).sort_values(ascending=False).head(6).round(3).to_dict()
    print("most affected sensors:", top)
    nm_b, nm_a = res[RELIABLE].median(axis=1)[t19], rc[RELIABLE].median(axis=1)[t19]
    print(f"2019 median-pressure residual std: before {nm_b.std():.4f} m, after {nm_a.std():.4f} m")
    sw = (pump > 0).astype(float).diff().abs().fillna(0).rolling(3).max() > 0
    print(f"mean |median residual| within 15 min of a pump switch: before {nm_b[sw[t19]].abs().mean():.4f}, "
          f"after {nm_a[sw[t19]].abs().mean():.4f}\n")

    # ---------------- stage 2: rebuild features with conditioned residuals ----------------
    adj = Adjust(cond, pump, fp.sigma)
    mt_c = model_table(build_features(cl, fp, adjust=adj), fl)
    loc_c = local_features(rc[RELIABLE])
    cols = list(pd.read_pickle(PROC / "model_real_2018.pkl").columns)
    base = pd.concat([pd.read_pickle(PROC / f"model_real_v2_{y}.pkl")[cols] for y in (2018, 2019)])
    base_loc = pd.concat([pd.read_pickle(PROC / f"local_real_{y}.pkl") for y in (2018, 2019)])
    X_base = pd.concat([base, base_loc], axis=1)
    X_cond = pd.concat([mt_c[cols], loc_c], axis=1)
    X_cond.to_pickle(PROC / "model_real_cond_all.pkl")

    # ---------------- stage 3: regressor, 2018 time-block CV then 2019 once ----------------
    ev = pd.read_csv(PROC / "real_events.csv", parse_dates=["start", "end", "peak_time"])
    tot = pd.concat([load_leakages(2018).sum(axis=1), load_leakages(2019).sum(axis=1)])
    y_all = (tot.rolling(288).mean() - tot.rolling(7 * 288).mean().shift(288)).reindex(idx)
    is18, is19 = idx.year == 2018, idx.year == 2019
    keep = is18 & (np.arange(len(idx)) >= WARMUP) & y_all.notna().to_numpy()
    sets = {"baseline (no conditioning)": X_base, "conditioned on pump": X_cond}
    n18 = int(is18.sum())
    edges = np.linspace(0, n18, N_BLOCKS + 1).astype(int)
    oof = {k: np.full(n18, np.nan) for k in sets}
    for b in range(N_BLOCKS):
        lo, hi = edges[b], edges[b + 1]
        tr = keep[:n18].copy(); tr[max(lo - PURGE, 0): hi + PURGE] = False
        te = np.zeros(n18, bool); te[lo:hi] = True
        for k, X in sets.items():
            Xa = X.to_numpy(np.float32)[:n18]
            m = make_xgb().fit(Xa[tr], y_all.to_numpy()[:n18][tr])
            oof[k][te] = m.predict(Xa[te])
    y18 = y_all.to_numpy()[:n18]
    ok = keep[:n18] & ~np.isnan(oof["baseline (no conditioning)"])
    print("=== Stage 3a: 2018 time-block CV (tuning year) ===")
    for k, p in oof.items():
        print(f"{k}: Spearman {spearmanr(p[ok], y18[ok]).correlation:.3f}, R2 {r2_score(y18[ok], p[ok]):.3f}")
    i18 = idx[:n18]
    on18 = pd.DatetimeIndex(ev[(ev.start.dt.year == 2018) & (ev.start >= i18[WARMUP])].start)
    r18 = eval_scores({k: pd.Series(p, index=i18) for k, p in oof.items()}, i18, on18, rate_list=(2.0,))
    print("2018 out-of-fold alerts at 2/month vs", len(on18), "onsets:")
    print(r18[["model", "alerts", "recall_3d", "random_3d", "recall_7d"]].round(2).to_string(index=False))

    print("\n=== Stage 3b: REAL 2019, scored once (19 leaks) ===")
    on19 = pd.DatetimeIndex(ev[ev.start.dt.year == 2019].start)
    i19 = idx[is19]
    months = (i19[-1] - i19[0]).days / 30
    rows = []
    for k, X in sets.items():
        m = make_xgb().fit(X.to_numpy(np.float32)[keep], y_all.to_numpy()[keep])
        s = m.predict(X.to_numpy(np.float32)[is19])
        for rate in (1.0, 2.0, 3.0):
            thr = threshold_for_rate(s, int(round(rate * months)))
            inc = find_incidents(s > thr)
            op = i19[[o for o, _ in inc]]
            matched = sum(any(o <= t <= o + pd.Timedelta(days=3) for o in ev.start) for t in op)
            f3, f7 = hits(op, on19, 3), hits(op, on19, 7)
            ttd = [(op[(op >= o) & (op <= o + pd.Timedelta(days=3))][0] - o).total_seconds() / 3600 for o, h in zip(on19, f3) if h]
            rows.append(dict(model=k, rate=rate, alerts=len(op), precision=matched / max(len(op), 1), found_3d=int(f3.sum()),
                             found_7d=int(f7.sum()), ttd_median_h=float(np.median(ttd)) if ttd else np.nan))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "condition_experiment_real2019.csv", index=False)
    print(R.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
