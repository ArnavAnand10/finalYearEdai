"""Tests for L-Town network parser, simulation engine, and FastAPI handlers."""
from app.api.main import (
    StartSimulationRequest,
    acknowledge_incident,
    get_network,
    get_scenarios,
    get_simulation_state,
    health,
    start_simulation,
)
from app.simulation.engine import run_simulation
from app.simulation.network import load_network


def test_load_network():
    net = load_network()
    assert len(net["nodes"]) > 700
    assert len(net["links"]) > 800
    assert set(net["zones"].keys()) == {"West", "Central", "East", "North-West"}
    assert len(net["pressure_sensors"]) == 33


def test_run_simulation_burst():
    sim = run_simulation(scenario="burst", zone="Central", seed=42)
    assert sim.total_steps > sim.playback_start
    after_idx = min(sim.total_steps - 1, sim.event_meta["event_start_idx"] + 36)
    payload = sim.step_payload(after_idx)
    assert 0.0 <= payload["xgb_prob"] <= 1.0
    assert payload["confidence_level"] in {"Low", "Medium", "High", "Confirmed"}
    assert abs(sum(payload["zone_probs"].values()) - 1.0) < 0.02
    assert payload["leak_flow_pred"] >= 0.0


def test_api_handlers():
    h = health()
    assert h["status"] == "ok"
    assert h["models_loaded"] is True

    net = get_network()
    assert "nodes" in net and "links" in net

    scn = get_scenarios()
    assert len(scn["scenarios"]) >= 6

    started = start_simulation(StartSimulationRequest(scenario="gradual_leak", zone="East", seed=7))
    assert "sim_id" in started
    assert "zone_probs" in started

    stepped = get_simulation_state(sim_id=started["sim_id"], idx=started["idx"] + 12, window=48)
    assert stepped["idx"] == started["idx"] + 12
    assert len(stepped["history"]) <= 48

    ack = acknowledge_incident(1, sim_id=started["sim_id"])
    assert ack["status"] == "acknowledged"
