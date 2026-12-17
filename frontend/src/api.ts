import type { NetworkGraph, ScenarioInfo, SimulationState } from './types';

const BASE = '/api';

export async function fetchNetwork(): Promise<NetworkGraph> {
  const res = await fetch(`${BASE}/network`);
  if (!res.ok) throw new Error(`Failed to fetch network: ${res.status}`);
  return res.json();
}

export async function fetchScenarios(): Promise<{ scenarios: ScenarioInfo[]; zones: string[] }> {
  const res = await fetch(`${BASE}/scenarios`);
  if (!res.ok) throw new Error(`Failed to fetch scenarios: ${res.status}`);
  return res.json();
}

export async function startSimulation(
  scenario: string,
  zone: string,
  seed = 42,
): Promise<SimulationState> {
  const res = await fetch(`${BASE}/simulation/start`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ scenario, zone, seed }),
  });
  if (!res.ok) throw new Error(`Failed to start simulation: ${res.status}`);
  return res.json();
}

export async function fetchSimulationState(
  simId: string,
  idx: number,
  window = 144,
): Promise<SimulationState> {
  const params = new URLSearchParams({
    sim_id: simId,
    idx: String(idx),
    window: String(window),
  });
  const res = await fetch(`${BASE}/simulation/state?${params}`);
  if (!res.ok) throw new Error(`Failed to fetch simulation state: ${res.status}`);
  return res.json();
}

export async function acknowledgeIncident(simId: string, incidentId: number): Promise<void> {
  const res = await fetch(`${BASE}/simulation/acknowledge/${incidentId}?sim_id=${encodeURIComponent(simId)}`, {
    method: 'POST',
  });
  if (!res.ok) throw new Error(`Failed to acknowledge incident: ${res.status}`);
}
