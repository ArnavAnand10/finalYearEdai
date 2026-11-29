"""Run the cleaner on real BattLeDIM data and report flag shares. Read-only (no DB writes)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from app.cleaning.cleaner import build_profile, clean_group
from app.ingestion.loader import load_group

for group in ("pressure", "flow", "level"):
    raw18 = load_group(group, 2018)
    v18, f18 = clean_group(raw18, group)              # pass 1: no profile
    profile = build_profile(v18, f18)                 # fit on 2018 only
    for year in (2018, 2019):
        raw = raw18 if year == 2018 else load_group(group, year)
        v, f = clean_group(raw, group, profile=profile)
        share = f.stack().value_counts(normalize=True).round(4).to_dict()
        print(f"{group} {year}: {share}  | NaN left: {int(v.isna().sum().sum())}")
        worst = (f != "ok").mean().sort_values(ascending=False).head(3).round(3).to_dict()
        print(f"   worst sensors (share not ok): {worst}")
