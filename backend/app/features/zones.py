"""Pressure-sensor zones, from correlation clustering of 2018 hourly residuals
(average linkage, 1 - correlation; validated against sensor coordinates and stable on 2019).

n215 is unreliable (frozen, residual correlation 0.20) and is excluded from aggregates;
n229 clusters alone but correlates normally (0.78). Both are placed in Central, their
nearest zone by distance.
"""

ZONES: dict[str, list[str]] = {
    "West": ["n105", "n114", "n332", "n469", "n495", "n506", "n516", "n549"],
    "Central": ["n54", "n163", "n188", "n342", "n410", "n415", "n429", "n458", "n519", "n613",
                "n229", "n215"],
    "East": ["n288", "n296", "n636", "n644", "n679", "n722", "n726", "n740", "n752", "n769"],
    "North-West": ["n1", "n4", "n31"],
}

UNRELIABLE_SENSORS = ("n215",)   # excluded from network and zone aggregates

ZONE_OF: dict[str, str] = {s: z for z, members in ZONES.items() for s in members}


def zone_members(zone: str, include_unreliable: bool = False) -> list[str]:
    return [s for s in ZONES[zone] if include_unreliable or s not in UNRELIABLE_SENSORS]
