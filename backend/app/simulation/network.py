"""Parse L-TOWN.inp into a JSON-serialisable network graph with zones, sensors, and normalized coordinates."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from app.config import RAW_DIR
from app.features.zones import UNRELIABLE_SENSORS, ZONE_OF, ZONES

FLOW_SENSOR_PIPES = {"p227", "p235", "PUMP_1"}


def _convex_hull(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Andrew's monotone chain convex hull for zone polygon overlay."""
    pts = sorted(set(points))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _expand_hull(hull: list[tuple[float, float]], pad: float = 28.0) -> list[list[float]]:
    if not hull:
        return []
    cx = sum(p[0] for p in hull) / len(hull)
    cy = sum(p[1] for p in hull) / len(hull)
    out = []
    for x, y in hull:
        dx, dy = x - cx, y - cy
        d = max((dx * dx + dy * dy) ** 0.5, 1e-6)
        out.append([round(x + pad * dx / d, 2), round(y + pad * dy / d, 2)])
    return out


@lru_cache(maxsize=1)
def load_network(inp_path: Path | None = None) -> dict:
    """Parse L-TOWN.inp into nodes, links, sensors, and zone metadata for the frontend."""
    path = inp_path or (RAW_DIR / "L-TOWN.inp")
    nodes_meta: dict[str, dict] = {}
    links_raw: list[dict] = []
    coords: dict[str, tuple[float, float]] = {}
    sec: str | None = None

    for raw_line in path.read_text(errors="ignore").splitlines():
        s = raw_line.strip()
        if s.startswith("["):
            sec = s
            continue
        if not s or s.startswith(";"):
            continue
        data_part, _, comment_part = s.partition(";")
        p = data_part.split()
        if not p:
            continue
        comment = comment_part.upper()

        if sec == "[JUNCTIONS]":
            nodes_meta[p[0]] = {
                "id": p[0],
                "kind": "junction",
                "elevation": float(p[1]),
                "sensor_type": "pressure" if "PRESSURE SENSOR" in comment else None,
            }
        elif sec == "[RESERVOIRS]":
            nodes_meta[p[0]] = {
                "id": p[0],
                "kind": "reservoir",
                "elevation": float(p[1]),
                "sensor_type": None,
            }
        elif sec == "[TANKS]":
            nodes_meta[p[0]] = {
                "id": p[0],
                "kind": "tank",
                "elevation": float(p[1]),
                "sensor_type": "level" if "LEVEL SENSOR" in comment else None,
            }
        elif sec == "[PIPES]":
            links_raw.append({
                "id": p[0],
                "node1": p[1],
                "node2": p[2],
                "kind": "pipe",
                "length": float(p[3]),
                "diameter": float(p[4]),
                "is_flow_sensor": p[0] in FLOW_SENSOR_PIPES,
            })
        elif sec == "[PUMPS]":
            links_raw.append({
                "id": p[0],
                "node1": p[1],
                "node2": p[2],
                "kind": "pump",
                "length": 0.0,
                "diameter": 300.0,
                "is_flow_sensor": p[0] in FLOW_SENSOR_PIPES,
            })
        elif sec == "[VALVES]":
            links_raw.append({
                "id": p[0],
                "node1": p[1],
                "node2": p[2],
                "kind": "valve",
                "length": 0.0,
                "diameter": float(p[3]),
                "is_flow_sensor": False,
            })
        elif sec == "[COORDINATES]":
            coords[p[0]] = (float(p[1]), float(p[2]))

    # Normalize coordinates to a 1000 x H SVG viewBox (flipping Y so North is up)
    xs = [c[0] for c in coords.values()]
    ys = [c[1] for c in coords.values()]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max(max_x - min_x, 1.0)
    span_y = max(max_y - min_y, 1.0)
    pad = 40.0
    width = 1000.0
    height = round((width - 2 * pad) * (span_y / span_x) + 2 * pad, 1)
    scale = (width - 2 * pad) / span_x

    def to_svg(xy: tuple[float, float]) -> tuple[float, float]:
        sx = pad + (xy[0] - min_x) * scale
        sy = height - pad - (xy[1] - min_y) * scale
        return round(sx, 2), round(sy, 2)

    svg_coords = {nid: to_svg(xy) for nid, xy in coords.items()}

    # Pressure sensor coordinates for nearest-sensor zone assignment
    sensors = [s for s in ZONE_OF if s not in UNRELIABLE_SENSORS and s in svg_coords]
    sxy = np.array([svg_coords[s] for s in sensors])

    def nearest_sensor_and_zone(x: float, y: float) -> tuple[str, str]:
        d = np.sqrt(((sxy - np.array([x, y])) ** 2).sum(axis=1))
        k = int(d.argmin())
        s = sensors[k]
        return s, ZONE_OF[s]

    nodes = []
    node_zone: dict[str, str] = {}
    for nid, meta in nodes_meta.items():
        if nid not in svg_coords:
            continue
        sx, sy = svg_coords[nid]
        if nid in ZONE_OF:
            zone = ZONE_OF[nid]
            ns = nid
        else:
            ns, zone = nearest_sensor_and_zone(sx, sy)
        node_zone[nid] = zone
        nodes.append({
            **meta,
            "x": sx,
            "y": sy,
            "zone": zone,
            "nearest_sensor": ns,
            "is_pressure_sensor": nid in ZONE_OF,
            "is_unreliable": nid in UNRELIABLE_SENSORS,
        })

    links = []
    for lk in links_raw:
        n1, n2 = lk["node1"], lk["node2"]
        if n1 not in svg_coords or n2 not in svg_coords:
            continue
        mx = (svg_coords[n1][0] + svg_coords[n2][0]) / 2.0
        my = (svg_coords[n1][1] + svg_coords[n2][1]) / 2.0
        ns, zone = nearest_sensor_and_zone(mx, my)
        links.append({
            **lk,
            "x1": svg_coords[n1][0],
            "y1": svg_coords[n1][1],
            "x2": svg_coords[n2][0],
            "y2": svg_coords[n2][1],
            "mx": round(mx, 2),
            "my": round(my, 2),
            "zone": zone,
            "nearest_sensor": ns,
        })

    zones_info = {}
    for zname, members in ZONES.items():
        z_pts = [svg_coords[n["id"]] for n in nodes if n["zone"] == zname]
        s_pts = [svg_coords[m] for m in members if m in svg_coords]
        cx = sum(p[0] for p in s_pts) / max(len(s_pts), 1)
        cy = sum(p[1] for p in s_pts) / max(len(s_pts), 1)
        hull = _expand_hull(_convex_hull(z_pts), pad=22.0)
        zones_info[zname] = {
            "name": zname,
            "sensors": members,
            "cx": round(cx, 2),
            "cy": round(cy, 2),
            "hull": hull,
            "node_count": len(z_pts),
            "pipe_count": sum(1 for l in links if l["zone"] == zname),
        }

    return {
        "viewBox": {"width": width, "height": height},
        "nodes": nodes,
        "links": links,
        "zones": zones_info,
        "pressure_sensors": [s for z in ZONES.values() for s in z],
        "flow_sensors": ["p227", "p235", "PUMP_1"],
        "level_sensors": ["T1"],
    }
