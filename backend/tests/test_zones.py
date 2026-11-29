import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.features.zones import UNRELIABLE_SENSORS, ZONE_OF, ZONES, zone_members  # noqa: E402


def test_all_33_pressure_sensors_in_exactly_one_zone():
    sensors = [s for m in ZONES.values() for s in m]
    assert len(sensors) == 33
    assert len(set(sensors)) == 33
    assert set(ZONE_OF) == set(sensors)


def test_unreliable_sensor_excluded_from_aggregates_only():
    assert "n215" in ZONES["Central"]
    assert "n215" not in zone_members("Central")
    assert "n215" in zone_members("Central", include_unreliable=True)
    assert UNRELIABLE_SENSORS == ("n215",)
