import React, { useMemo, useState } from 'react';
import { Radio, Search, ArrowRight, AlertTriangle } from 'lucide-react';
import type { NetworkGraph, SimulationState } from '../types';

interface Props {
  network: NetworkGraph;
  state: SimulationState | null;
  selectedSensor: string | null;
  onSelectSensor: (id: string | null) => void;
  onOpenAnalytics: () => void;
}

export const SensorDataPanel: React.FC<Props> = ({
  network,
  state,
  selectedSensor,
  onSelectSensor,
  onOpenAnalytics,
}) => {
  const [zoneFilter, setZoneFilter] = useState<string>('All');
  const [query, setQuery] = useState('');

  const sensorNodes = useMemo(
    () => network.nodes.filter((n) => n.is_pressure_sensor),
    [network.nodes],
  );

  const rows = useMemo(() => {
    return sensorNodes
      .filter((n) => (zoneFilter === 'All' ? true : n.zone === zoneFilter))
      .filter((n) => n.id.toLowerCase().includes(query.trim().toLowerCase()))
      .map((n) => {
        const reading = state?.sensors[n.id];
        return {
          id: n.id,
          zone: n.zone,
          isUnreliable: n.is_unreliable,
          value: reading?.value ?? null,
          expected: reading?.expected ?? null,
          residual: reading?.residual ?? null,
          z: reading?.z ?? null,
          quality: reading?.quality ?? 'idle',
        };
      })
      .sort((a, b) => (a.z ?? 0) - (b.z ?? 0));
  }, [sensorNodes, state, zoneFilter, query]);

  const isAnomaly = state ? state.alert_active || state.xgb_prob >= state.xgb_threshold : false;

  return (
    <div className="flex flex-col gap-3 h-full">
      {/* Compact Anomaly Banner (links to ML Analytics page) */}
      {state && isAnomaly && (
        <div className="p-3 rounded-xl bg-red-500/10 border border-red-500/40 flex items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-xs text-red-200">
            <AlertTriangle className="w-4 h-4 text-red-400 shrink-0" />
            <div>
              <div className="font-semibold">
                Anomaly in {state.predicted_zone} ({Math.round(state.xgb_prob * 100)}% prob)
              </div>
              <div className="text-[11px] text-red-300/80">
                Est. {state.leak_flow_pred.toFixed(1)} m³/h · {state.confidence_level} confidence
              </div>
            </div>
          </div>
          <button
            onClick={onOpenAnalytics}
            className="flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-red-500/20 hover:bg-red-500/30 text-red-200 text-[11px] font-semibold whitespace-nowrap transition"
          >
            ML Analytics <ArrowRight className="w-3 h-3" />
          </button>
        </div>
      )}

      {/* Network Hydraulic Telemetry */}
      <div className="grid grid-cols-2 sm:grid-cols-4 xl:grid-cols-2 gap-2">
        <div className="p-3 rounded-xl bg-slate-900/70 border border-slate-800">
          <div className="text-[10px] text-slate-400 uppercase tracking-wider">Total Inflow</div>
          <div className="text-base font-mono font-bold text-emerald-400 mt-0.5">
            {state ? `${state.inflow.toFixed(1)} m³/h` : '—'}
          </div>
          <div className="text-[10px] text-slate-500">
            {state ? `Expected ${state.inflow_expected.toFixed(1)} m³/h` : 'p227 + p235'}
          </div>
        </div>
        <div className="p-3 rounded-xl bg-slate-900/70 border border-slate-800">
          <div className="text-[10px] text-slate-400 uppercase tracking-wider">Net Pressure ΔP</div>
          <div
            className={`text-base font-mono font-bold mt-0.5 ${
              state && state.net_pressure_res < -0.15 ? 'text-red-400' : 'text-cyan-300'
            }`}
          >
            {state
              ? `${state.net_pressure_res >= 0 ? '+' : ''}${state.net_pressure_res.toFixed(2)} m`
              : '—'}
          </div>
          <div className="text-[10px] text-slate-500">Mean residual</div>
        </div>
        <div className="p-3 rounded-xl bg-slate-900/70 border border-slate-800">
          <div className="text-[10px] text-slate-400 uppercase tracking-wider">Tank T1 Level</div>
          <div className="text-base font-mono font-bold text-sky-300 mt-0.5">
            {state ? `${state.tank_level.toFixed(2)} m` : '—'}
          </div>
          <div className="text-[10px] text-slate-500">Max 4.00 m</div>
        </div>
        <div className="p-3 rounded-xl bg-slate-900/70 border border-slate-800">
          <div className="text-[10px] text-slate-400 uppercase tracking-wider">PUMP_1 Flow</div>
          <div className="text-base font-mono font-bold text-slate-100 mt-0.5">
            {state ? (state.pump_flow > 0 ? `${state.pump_flow.toFixed(1)} m³/h` : 'OFF') : '—'}
          </div>
          <div className="text-[10px] text-slate-500">n54 → T1</div>
        </div>
      </div>

      {/* Live 33 Pressure Sensors Table */}
      <div className="flex-1 flex flex-col rounded-xl bg-slate-900/70 border border-slate-800 overflow-hidden min-h-[340px]">
        <div className="p-3 border-b border-slate-800 space-y-2">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Radio className="w-4 h-4 text-cyan-400" />
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
                Live Pressure Sensors ({rows.length})
              </h3>
            </div>
            <span className="text-[10px] text-slate-400">Sorted by ΔP Z-score</span>
          </div>

          <div className="flex items-center gap-2">
            <div className="relative flex-1">
              <Search className="w-3.5 h-3.5 text-slate-500 absolute left-2.5 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Filter sensor ID (e.g. n54)..."
                className="w-full pl-8 pr-2.5 py-1.5 rounded-lg bg-slate-950 border border-slate-800 text-xs text-slate-200 placeholder:text-slate-500 focus:outline-none focus:border-cyan-500"
              />
            </div>
            <select
              value={zoneFilter}
              onChange={(e) => setZoneFilter(e.target.value)}
              className="px-2.5 py-1.5 rounded-lg bg-slate-950 border border-slate-800 text-xs text-slate-200 focus:outline-none focus:border-cyan-500"
            >
              <option value="All">All Zones</option>
              {Object.keys(network.zones).map((z) => (
                <option key={z} value={z}>
                  {z}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="flex-1 overflow-y-auto max-h-[420px]">
          <table className="w-full text-left text-xs">
            <thead className="sticky top-0 bg-slate-950/95 text-[10px] uppercase text-slate-400 border-b border-slate-800">
              <tr>
                <th className="py-2 px-3">Sensor</th>
                <th className="py-2 px-2">Zone</th>
                <th className="py-2 px-2 text-right">Pressure</th>
                <th className="py-2 px-2 text-right">ΔP</th>
                <th className="py-2 px-3 text-right">Z</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {rows.map((r) => {
                const isSel = selectedSensor === r.id;
                const zVal = r.z ?? 0;
                const rowTone =
                  r.quality === 'frozen' || r.isUnreliable
                    ? 'text-slate-400'
                    : zVal <= -2.0
                      ? 'bg-red-500/10 text-red-200'
                      : zVal <= -1.0
                        ? 'bg-amber-500/5 text-amber-200'
                        : 'text-slate-200';
                return (
                  <tr
                    key={r.id}
                    onClick={() => onSelectSensor(isSel ? null : r.id)}
                    className={`cursor-pointer hover:bg-slate-800/60 transition ${rowTone} ${
                      isSel ? 'ring-1 ring-inset ring-cyan-400 bg-cyan-500/10' : ''
                    }`}
                  >
                    <td className="py-1.5 px-3 font-mono font-semibold flex items-center gap-1.5">
                      <span
                        className={`w-2 h-2 rounded-full ${
                          r.quality === 'frozen' || r.isUnreliable
                            ? 'bg-slate-500'
                            : zVal <= -2.0
                              ? 'bg-red-500'
                              : zVal <= -1.0
                                ? 'bg-amber-400'
                                : 'bg-cyan-400'
                        }`}
                      />
                      {r.id}
                    </td>
                    <td className="py-1.5 px-2 text-[11px] text-slate-400">{r.zone}</td>
                    <td className="py-1.5 px-2 text-right font-mono">
                      {r.value !== null ? `${r.value.toFixed(1)}m` : '—'}
                    </td>
                    <td
                      className={`py-1.5 px-2 text-right font-mono ${
                        r.residual !== null && r.residual < -0.2 ? 'text-red-400' : 'text-slate-300'
                      }`}
                    >
                      {r.residual !== null
                        ? `${r.residual >= 0 ? '+' : ''}${r.residual.toFixed(2)}`
                        : '—'}
                    </td>
                    <td className="py-1.5 px-3 text-right font-mono">
                      {r.z !== null ? `${r.z.toFixed(1)}σ` : '—'}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
