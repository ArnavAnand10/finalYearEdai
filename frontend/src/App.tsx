import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  BarChart3,
  Droplets,
  Layers,
  Map as MapIcon,
  Pause,
  Play,
  RotateCcw,
  SkipForward,
  Waves,
} from 'lucide-react';
import {
  acknowledgeIncident,
  fetchNetwork,
  fetchScenarios,
  fetchSimulationState,
  startSimulation,
} from './api';
import { IncidentsFeed } from './components/IncidentsFeed';
import { NetworkMap } from './components/NetworkMap';
import { ProbabilityPanel } from './components/ProbabilityPanel';
import { SensorDataPanel } from './components/SensorDataPanel';
import { TimeSeriesCharts } from './components/TimeSeriesCharts';
import type { NetworkGraph, ScenarioInfo, SimulationState } from './types';

type PageTab = 'network' | 'analytics';

const SPEEDS = [
  { label: '1x', steps: 1, ms: 700 },
  { label: '5x', steps: 3, ms: 400 },
  { label: '20x', steps: 8, ms: 260 },
  { label: '60x', steps: 20, ms: 200 },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<PageTab>('network');
  const [network, setNetwork] = useState<NetworkGraph | null>(null);
  const [scenarios, setScenarios] = useState<ScenarioInfo[]>([]);
  const [zones, setZones] = useState<string[]>(['West', 'Central', 'East', 'North-West']);
  const [selectedScenario, setSelectedScenario] = useState('burst');
  const [selectedZone, setSelectedZone] = useState('Central');

  const [simState, setSimState] = useState<SimulationState | null>(null);
  const [initialIdx, setInitialIdx] = useState<number>(0);
  const [runningSim, setRunningSim] = useState(false);
  const [initLoading, setInitLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [playing, setPlaying] = useState(false);
  const [speedIdx, setSpeedIdx] = useState(1);
  const [selectedSensor, setSelectedSensor] = useState<string | null>(null);
  const [showZoneHulls, setShowZoneHulls] = useState(true);
  const [showFlowAnim, setShowFlowAnim] = useState(true);

  const simRef = useRef<SimulationState | null>(null);
  simRef.current = simState;

  // Initial load: network topology + scenario list only (do NOT auto-start simulation)
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        setInitLoading(true);
        const [net, scn] = await Promise.all([fetchNetwork(), fetchScenarios()]);
        if (cancelled) return;
        setNetwork(net);
        setScenarios(scn.scenarios);
        setZones(scn.zones);
      } catch (e) {
        if (!cancelled) setError(e instanceof Error ? e.message : 'Failed to connect to backend');
      } finally {
        if (!cancelled) setInitLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  const handleRunSimulation = useCallback(async () => {
    try {
      setPlaying(false);
      setRunningSim(true);
      setError(null);
      const next = await startSimulation(selectedScenario, selectedZone);
      setSimState(next);
      setInitialIdx(next.idx);
      setPlaying(true);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to start simulation');
    } finally {
      setRunningSim(false);
    }
  }, [selectedScenario, selectedZone]);

  const handleReset = useCallback(async () => {
    if (!simRef.current) return;
    setPlaying(false);
    try {
      const resetState = await fetchSimulationState(simRef.current.sim_id, initialIdx);
      setSimState(resetState);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to reset simulation');
    }
  }, [initialIdx]);

  // Playback timer
  useEffect(() => {
    if (!playing || runningSim || !simRef.current) return;
    const speed = SPEEDS[speedIdx];
    const timer = window.setInterval(async () => {
      const cur = simRef.current;
      if (!cur) return;
      const nextIdx = cur.idx + speed.steps;
      if (nextIdx >= cur.total_steps) {
        setPlaying(false);
        return;
      }
      try {
        const updated = await fetchSimulationState(cur.sim_id, nextIdx);
        setSimState(updated);
      } catch {
        // ignore transient poll errors
      }
    }, speed.ms);
    return () => window.clearInterval(timer);
  }, [playing, speedIdx, runningSim]);

  const handleScrub = async (newIdx: number) => {
    if (!simState) return;
    setPlaying(false);
    try {
      const updated = await fetchSimulationState(simState.sim_id, newIdx);
      setSimState(updated);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Seek failed');
    }
  };

  const handleAcknowledge = async (incidentId: number) => {
    if (!simState) return;
    await acknowledgeIncident(simState.sim_id, incidentId);
    const updated = await fetchSimulationState(simState.sim_id, simState.idx);
    setSimState(updated);
  };

  const activeScenarioMeta = scenarios.find((s) => s.id === selectedScenario);
  const openAlertsCount = simState
    ? simState.incidents.filter((i) => i.status === 'open').length
    : 0;

  if (error) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-slate-950 p-6">
        <div className="max-w-md p-6 rounded-xl bg-slate-900 border border-red-500/40 text-center space-y-3">
          <h1 className="text-lg font-bold text-red-400">Backend Connection Error</h1>
          <p className="text-sm text-slate-300">{error}</p>
          <button
            onClick={() => setError(null)}
            className="px-4 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs text-slate-200"
          >
            Dismiss
          </button>
        </div>
      </div>
    );
  }

  if (initLoading || !network) {
    return (
      <div className="min-h-screen flex flex-col items-center justify-center bg-slate-950 gap-3">
        <div className="w-10 h-10 rounded-full border-2 border-cyan-400 border-t-transparent animate-spin" />
        <p className="text-sm text-slate-300">Loading L-Town Network Topology...</p>
      </div>
    );
  }

  const progressMin = simState ? simState.playback_start : 0;
  const progressMax = simState ? simState.total_steps - 1 : 100;
  const onsetPct = simState
    ? ((simState.event_meta.event_start_idx - progressMin) / Math.max(progressMax - progressMin, 1)) * 100
    : 0;

  return (
    <div className="min-h-screen flex flex-col bg-slate-950 text-slate-100">
      {/* Top Bar: Brand + Page Tabs + Simulation Setup */}
      <header className="border-b border-slate-800 bg-slate-950/90 backdrop-blur-md px-4 lg:px-6 py-3 sticky top-0 z-30">
        <div className="flex flex-wrap items-center justify-between gap-3">
          {/* Brand + Page Navigation */}
          <div className="flex items-center gap-5">
            <div className="flex items-center gap-2.5">
              <div className="w-9 h-9 rounded-lg bg-cyan-500/15 border border-cyan-500/40 flex items-center justify-center">
                <Droplets className="w-5 h-5 text-cyan-400" />
              </div>
              <div>
                <div className="flex items-center gap-2">
                  <h1 className="text-base font-bold tracking-tight text-white">AquaWatch</h1>
                  <span className="px-2 py-0.5 rounded text-[10px] font-semibold bg-cyan-500/15 text-cyan-300 border border-cyan-500/30">
                    L-Town
                  </span>
                </div>
                <p className="text-[11px] text-slate-400 hidden sm:block">
                  BattLeDIM Smart Water Network
                </p>
              </div>
            </div>

            {/* Two-Page Tab Switcher */}
            <nav className="flex items-center rounded-lg bg-slate-900 border border-slate-800 p-1 text-xs">
              <button
                onClick={() => setActiveTab('network')}
                className={`flex items-center gap-1.5 px-3 py-1.5 rounded-md font-medium transition ${
                  activeTab === 'network'
                    ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/30'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                <MapIcon className="w-3.5 h-3.5" />
                Network & Sensors
              </button>
              <button
                onClick={() => setActiveTab('analytics')}
                className={`flex items-center gap-1.5 px-3 py-1.5 rounded-md font-medium transition ${
                  activeTab === 'analytics'
                    ? 'bg-indigo-500/20 text-indigo-300 border border-indigo-500/30'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                <BarChart3 className="w-3.5 h-3.5" />
                ML Analytics
                {openAlertsCount > 0 && (
                  <span className="ml-1 px-1.5 py-0.2 rounded-full bg-red-500 text-white text-[10px] font-bold">
                    {openAlertsCount}
                  </span>
                )}
              </button>
            </nav>
          </div>

          {/* Select Scenario & Zone -> Run Simulation */}
          <div className="flex flex-wrap items-center gap-2">
            <select
              value={selectedScenario}
              onChange={(e) => {
                const id = e.target.value;
                setSelectedScenario(id);
                const meta = scenarios.find((s) => s.id === id);
                if (meta?.default_zone && meta.default_zone !== 'All') {
                  setSelectedZone(meta.default_zone);
                }
              }}
              className="px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-700 text-xs text-slate-100 focus:outline-none focus:border-cyan-500"
            >
              {scenarios.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.name}
                </option>
              ))}
            </select>

            {activeScenarioMeta?.supports_zone && (
              <select
                value={selectedZone}
                onChange={(e) => setSelectedZone(e.target.value)}
                className="px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-700 text-xs text-slate-100 focus:outline-none focus:border-cyan-500"
              >
                {zones.map((z) => (
                  <option key={z} value={z}>
                    Zone: {z}
                  </option>
                ))}
              </select>
            )}

            <button
              onClick={handleRunSimulation}
              disabled={runningSim}
              className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-cyan-600 hover:bg-cyan-500 disabled:opacity-60 text-xs font-semibold text-white shadow-sm transition cursor-pointer"
            >
              {runningSim ? (
                <>
                  <span className="w-3.5 h-3.5 rounded-full border-2 border-white border-t-transparent animate-spin" />
                  Running...
                </>
              ) : (
                <>
                  <Play className="w-3.5 h-3.5 fill-current" />
                  Run Simulation
                </>
              )}
            </button>
          </div>
        </div>

        {/* Playback Controls Bar (shown once a simulation has been run) */}
        {simState ? (
          <div className="mt-3 pt-2.5 border-t border-slate-800/80 flex flex-wrap items-center gap-3">
            <div className="flex items-center gap-1.5">
              <button
                onClick={() => setPlaying((p) => !p)}
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-semibold text-white transition"
              >
                {playing ? (
                  <Pause className="w-3.5 h-3.5 text-amber-400" />
                ) : (
                  <Play className="w-3.5 h-3.5 text-emerald-400" />
                )}
                {playing ? 'Pause' : 'Play'}
              </button>
              <button
                onClick={handleReset}
                title="Reset to start of this simulation"
                className="flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-slate-800/80 hover:bg-slate-700 text-xs text-slate-200 transition"
              >
                <RotateCcw className="w-3.5 h-3.5" /> Reset
              </button>
              <button
                onClick={() => handleScrub(Math.min(progressMax, simState.idx + 12))}
                title="Jump +1 hour"
                className="p-1.5 rounded-lg bg-slate-800/80 hover:bg-slate-700 text-slate-300 transition"
              >
                <SkipForward className="w-3.5 h-3.5" />
              </button>
            </div>

            {/* Speed Selector */}
            <div className="flex items-center rounded-lg bg-slate-900 border border-slate-800 p-0.5 text-[11px]">
              {SPEEDS.map((sp, i) => (
                <button
                  key={sp.label}
                  onClick={() => setSpeedIdx(i)}
                  className={`px-2 py-1 rounded-md font-mono transition ${
                    speedIdx === i
                      ? 'bg-cyan-500/20 text-cyan-300 font-semibold'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {sp.label}
                </button>
              ))}
            </div>

            {/* Timeline Scrubber */}
            <div className="relative flex-1 min-w-[200px] flex items-center gap-3">
              <div className="relative flex-1 flex items-center">
                <div
                  title="Anomaly Onset"
                  style={{ left: `${Math.min(100, Math.max(0, onsetPct))}%` }}
                  className="absolute -top-1.5 w-0.5 h-4 bg-amber-400 pointer-events-none z-10"
                />
                <input
                  type="range"
                  min={progressMin}
                  max={progressMax}
                  value={simState.idx}
                  onChange={(e) => handleScrub(Number(e.target.value))}
                  className="w-full accent-cyan-400 cursor-pointer"
                />
              </div>
              <span className="font-mono text-xs text-slate-300 whitespace-nowrap">
                {new Date(simState.time).toLocaleString()}
              </span>
            </div>

            {/* Map Layer Toggles (on Network tab) */}
            {activeTab === 'network' && (
              <div className="flex items-center gap-2 text-xs">
                <button
                  onClick={() => setShowZoneHulls((v) => !v)}
                  className={`flex items-center gap-1 px-2.5 py-1 rounded-lg border transition ${
                    showZoneHulls
                      ? 'bg-indigo-500/15 border-indigo-500/40 text-indigo-300'
                      : 'bg-slate-900 border-slate-800 text-slate-400'
                  }`}
                >
                  <Layers className="w-3.5 h-3.5" /> Zones
                </button>
                <button
                  onClick={() => setShowFlowAnim((v) => !v)}
                  className={`flex items-center gap-1 px-2.5 py-1 rounded-lg border transition ${
                    showFlowAnim
                      ? 'bg-cyan-500/15 border-cyan-500/40 text-cyan-300'
                      : 'bg-slate-900 border-slate-800 text-slate-400'
                  }`}
                >
                  <Waves className="w-3.5 h-3.5" /> Flow Anim
                </button>
              </div>
            )}
          </div>
        ) : (
          <div className="mt-2.5 pt-2 border-t border-slate-800/60 flex items-center justify-between text-xs text-slate-400">
            <span>
              <strong className="text-slate-200">{activeScenarioMeta?.name}:</strong>{' '}
              {activeScenarioMeta?.description}
            </span>
            <span className="text-cyan-400 font-medium hidden md:inline">
              Select scenario & zone, then click Run Simulation →
            </span>
          </div>
        )}
      </header>

      {/* Page Content */}
      {activeTab === 'network' ? (
        <main className="flex-1 p-4 lg:p-5 grid grid-cols-1 xl:grid-cols-12 gap-4">
          <div className="xl:col-span-8 min-h-[540px]">
            <NetworkMap
              network={network}
              state={simState}
              selectedSensor={selectedSensor}
              onSelectSensor={setSelectedSensor}
              showZoneHulls={showZoneHulls}
              showFlowAnim={showFlowAnim}
            />
          </div>
          <div className="xl:col-span-4">
            <SensorDataPanel
              network={network}
              state={simState}
              selectedSensor={selectedSensor}
              onSelectSensor={setSelectedSensor}
              onOpenAnalytics={() => setActiveTab('analytics')}
            />
          </div>
        </main>
      ) : (
        <main className="flex-1 p-4 lg:p-5">
          {!simState ? (
            <div className="h-[60vh] flex flex-col items-center justify-center text-center gap-3 rounded-xl bg-slate-900/50 border border-slate-800 p-8">
              <BarChart3 className="w-10 h-10 text-indigo-400" />
              <h2 className="text-base font-semibold text-slate-100">
                No Simulation Running Yet
              </h2>
              <p className="text-xs text-slate-400 max-w-md">
                Select a test scenario and target zone in the top bar, then click{' '}
                <strong className="text-cyan-300">Run Simulation</strong> to view live XGBoost
                probabilities, confidence levels, zone localization, and incident alerts.
              </p>
              <button
                onClick={handleRunSimulation}
                disabled={runningSim}
                className="mt-2 flex items-center gap-1.5 px-4 py-2 rounded-lg bg-cyan-600 hover:bg-cyan-500 text-xs font-semibold text-white transition"
              >
                <Play className="w-3.5 h-3.5 fill-current" /> Run {activeScenarioMeta?.name}
              </button>
            </div>
          ) : (
            <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
              <div className="xl:col-span-5">
                <ProbabilityPanel state={simState} />
              </div>
              <div className="xl:col-span-7 flex flex-col gap-4">
                <TimeSeriesCharts state={simState} />
                <IncidentsFeed incidents={simState.incidents} onAcknowledge={handleAcknowledge} />
              </div>
            </div>
          )}
        </main>
      )}
    </div>
  );
}
