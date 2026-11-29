"""Read BattLeDIM CSV files (';' separator, ',' decimal) into DataFrames."""
import pandas as pd

from app.config import RAW_DIR, SIGNAL_GROUPS, YEARS


def load_group(group: str, year: int) -> pd.DataFrame:
    """Wide DataFrame indexed by timestamp, one column per sensor."""
    suffix = SIGNAL_GROUPS[group][0]
    path = RAW_DIR / f"{year}_{suffix}.csv"
    df = pd.read_csv(path, sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")
    df.columns = [c.strip() for c in df.columns]
    return df


def load_leakages(year: int) -> pd.DataFrame:
    path = RAW_DIR / f"{year}_Leakages.csv"
    df = pd.read_csv(path, sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")
    df.columns = [c.strip() for c in df.columns]
    return df


def load_all(group: str) -> pd.DataFrame:
    """Both years concatenated for one signal group."""
    return pd.concat([load_group(group, y) for y in YEARS])
