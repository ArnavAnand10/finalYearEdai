"""FastAPI backend for AquaWatch L-Town simulation and ML leak detection."""
from __future__ import annotations

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.features.zones import ZONES
from app.simulation.engine import (
    SimulationRun,
    get_bundle,
    has_real_2019_data,
    list_scenarios,
    run_simulation,
)
from app.simulation.network import load_network

app = FastAPI(title="AquaWatch API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_SIM_RUNS: dict[str, SimulationRun] = {}
_CURRENT_SIM_ID: str | None = None


class StartSimulationRequest(BaseModel):
    scenario: str = "burst"
    zone: str = "Central"
    seed: int = 42


def _get_or_create_sim(sim_id: str | None = None) -> SimulationRun:
    global _CURRENT_SIM_ID
    if sim_id and sim_id in _SIM_RUNS:
        return _SIM_RUNS[sim_id]
    if _CURRENT_SIM_ID and _CURRENT_SIM_ID in _SIM_RUNS:
        return _SIM_RUNS[_CURRENT_SIM_ID]
    sim = run_simulation(scenario="burst", zone="Central", seed=42)
    _SIM_RUNS[sim.sim_id] = sim
    _CURRENT_SIM_ID = sim.sim_id
    return sim


@app.get("/api/health")
def health():
    bundle = get_bundle()
    return {
        "status": "ok",
        "models_loaded": True,
        "detectors": list(bundle.detectors.keys()),
        "regressors": list(bundle.reg_models.keys()),
        "has_real_2019": has_real_2019_data(),
    }


@app.get("/api/network")
def get_network():
    return load_network()


@app.get("/api/scenarios")
def get_scenarios():
    return {
        "scenarios": list_scenarios(),
        "zones": list(ZONES.keys()),
    }


@app.post("/api/simulation/start")
def start_simulation(req: StartSimulationRequest):
    global _CURRENT_SIM_ID
    sim = run_simulation(scenario=req.scenario, zone=req.zone, seed=req.seed)
    _SIM_RUNS.clear()
    _SIM_RUNS[sim.sim_id] = sim
    _CURRENT_SIM_ID = sim.sim_id
    # Start 6 hours (72 steps) before event onset so user sees normal baseline then onset
    initial_idx = max(sim.playback_start, sim.event_meta["event_start_idx"] - 72)
    payload = sim.step_payload(initial_idx)
    payload["sim_id"] = sim.sim_id
    return payload


@app.get("/api/simulation/state")
def get_simulation_state(
    sim_id: str | None = Query(default=None),
    idx: int | None = Query(default=None),
    window: int = Query(default=144, ge=12, le=576),
):
    sim = _get_or_create_sim(sim_id)
    target_idx = idx if idx is not None else max(sim.playback_start, sim.event_meta["event_start_idx"] - 72)
    payload = sim.step_payload(target_idx, window=window)
    payload["sim_id"] = sim.sim_id
    return payload


@app.post("/api/simulation/acknowledge/{incident_id}")
def acknowledge_incident(incident_id: int, sim_id: str | None = Query(default=None)):
    sim = _get_or_create_sim(sim_id)
    if incident_id <= 0:
        raise HTTPException(status_code=400, detail="Invalid incident id")
    sim.acknowledged_alerts.add(incident_id)
    return {"status": "acknowledged", "incident_id": incident_id}
