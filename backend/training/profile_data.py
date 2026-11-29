"""Step 2: read-only profiling of the raw BattLeDIM data."""
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import RAW_DIR, SIGNAL_GROUPS, YEARS  # noqa: E402
from app.ingestion.loader import load_group, load_leakages  # noqa: E402


def frozen_fraction(s: pd.Series, min_run: int = 72) -> float:
    """Fraction of samples inside runs of >= min_run identical values (72 = 6 h at 5 min)."""
    run_id = (s != s.shift()).cumsum()
    run_len = s.groupby(run_id).transform("size")
    return float((run_len >= min_run).mean())


print("=== Structure and quality ===")
for group in SIGNAL_GROUPS:
    for year in YEARS:
        df = load_group(group, year)
        idx = df.index
        steps = idx.to_series().diff().dropna().value_counts()
        print(f"\n{year} {group}: shape={df.shape}, {idx.min()} -> {idx.max()}")
        print(f"  step sizes: {dict(steps.head(3))}, duplicates: {int(idx.duplicated().sum())}")
        print(f"  missing values: {int(df.isna().sum().sum())}, negatives: {int((df < 0).sum().sum())}")
        ff = df.apply(frozen_fraction).sort_values(ascending=False)
        top = ff[ff > 0.01]
        print(f"  sensors with >1% frozen (>=6h runs): {dict(top.round(3))}")
        print(f"  value range: min={df.min().min():.2f}, median={df.stack().median():.2f}, max={df.max().max():.2f}")

print("\n=== Leak labels ===")
cfg = yaml.safe_load((RAW_DIR / "dataset_configuration.yaml").read_text())
rows = []
for item in cfg["leakages"][1:]:
    parts = [p.strip() for p in item.split(",")] if isinstance(item, str) else item
    rows.append(parts)
print(f"yaml leak entries: {len(rows)}")

for year in YEARS:
    lk = load_leakages(year)
    active = lk > 0
    ever = active.any()
    starts = {c: lk.index[active[c]].min() for c in lk.columns[ever]}
    print(f"\n{year}: leak columns={lk.shape[1]}, columns with any leak flow={int(ever.sum())}")
    print(f"  hours-fraction with >=1 active leak: {float(active.any(axis=1).mean()):.3f}")
    print(f"  max simultaneous leaks: {int(active.sum(axis=1).max())}")
    print(f"  leaks starting this year: {sum(1 for t in starts.values() if t.year == year)}")
    print(f"  leaks already active on Jan 1: {int(active.iloc[0].sum())}")
    print(f"  leak-free timesteps: {int((~active.any(axis=1)).sum())}")
    print(f"  peak leak flow range: {lk.max().max():.2f} m3/h")
