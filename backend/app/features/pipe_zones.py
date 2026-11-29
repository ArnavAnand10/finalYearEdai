"""Approximate ground truth: which of the 4 zones is a pipe in?

The network file gives node coordinates and each pipe's end nodes. A pipe's position is the midpoint of its end nodes and
it is assigned to the zone of the NEAREST pressure sensor (straight-line distance, unreliable sensor n215 ignored).
This is an approximation (no hydraulic distance), so real zone accuracy is a proxy, not an exact figure.
"""
import numpy as np
import pandas as pd

from app.config import RAW_DIR
from app.features.zones import UNRELIABLE_SENSORS, ZONE_OF


def _parse_inp(path=None):
    path = path or RAW_DIR / "L-TOWN.inp"
    coords, pipes, sec = {}, {}, None
    for line in path.read_text(errors="ignore").splitlines():
        s = line.strip()
        if s.startswith("["):
            sec = s
            continue
        if not s or s.startswith(";"):
            continue
        p = s.split()
        if sec == "[COORDINATES]":
            coords[p[0]] = (float(p[1]), float(p[2]))
        elif sec == "[PIPES]":
            pipes[p[0]] = (p[1], p[2])
    return coords, pipes


def pipe_zone_table(path=None) -> pd.DataFrame:
    """Index = pipe id; columns: x, y, zone, dist_to_sensor."""
    coords, pipes = _parse_inp(path)
    sensors = [s for s in ZONE_OF if s not in UNRELIABLE_SENSORS and s in coords]
    sxy = np.array([coords[s] for s in sensors])
    rows = {}
    for pid, (a, b) in pipes.items():
        if a not in coords or b not in coords:
            continue
        mid = (np.array(coords[a]) + np.array(coords[b])) / 2
        d = np.sqrt(((sxy - mid) ** 2).sum(axis=1))
        k = int(d.argmin())
        rows[pid] = dict(x=mid[0], y=mid[1], zone=ZONE_OF[sensors[k]], dist_to_sensor=float(d[k]),
                         nearest_sensor=sensors[k])
    return pd.DataFrame.from_dict(rows, orient="index")
