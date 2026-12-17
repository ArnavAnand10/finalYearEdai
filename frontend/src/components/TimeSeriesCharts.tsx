import React from 'react';
import type { SimulationState } from '../types';

interface Props {
  state: SimulationState;
}

function buildPolyline(
  points: { x: number; y: number }[],
  w: number,
  h: number,
  yMin: number,
  yMax: number,
): string {
  if (points.length === 0) return '';
  const span = Math.max(yMax - yMin, 1e-6);
  return points
    .map((p) => {
      const px = (p.x * w).toFixed(1);
      const py = (h - ((p.y - yMin) / span) * h).toFixed(1);
      return `${px},${py}`;
    })
    .join(' ');
}

export const TimeSeriesCharts: React.FC<Props> = ({ state }) => {
  const hist = state.history;
  const n = Math.max(hist.length - 1, 1);
  const w = 520;
  const h1 = 96;
  const h2 = 96;

  // Chart 1: XGBoost Probability & IF Confirmation
  const xgbPts = hist.map((p, i) => ({ x: i / n, y: p.xgb_prob }));
  const ifPts = hist.map((p, i) => ({ x: i / n, y: p.if_norm }));
  const thrY = h1 - state.xgb_threshold * h1;

  // Chart 2: Inflow vs Expected & Network Pressure Residual
  const inflows = hist.flatMap((p) => [p.inflow, p.inflow_expected]);
  const qMin = Math.min(...inflows, 100) * 0.95;
  const qMax = Math.max(...inflows, 200) * 1.05;
  const inflowPts = hist.map((p, i) => ({ x: i / n, y: p.inflow }));
  const expPts = hist.map((p, i) => ({ x: i / n, y: p.inflow_expected }));

  // Event onset marker if visible in current window
  const firstIdx = hist[0]?.idx ?? 0;
  const lastIdx = hist[hist.length - 1]?.idx ?? 0;
  const onsetIdx = state.event_meta.event_start_idx;
  const onsetX =
    onsetIdx >= firstIdx && onsetIdx <= lastIdx
      ? ((onsetIdx - firstIdx) / n) * w
      : null;

  return (
    <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
      {/* Chart 1: ML Probability & Confirmation */}
      <div className="p-3.5 rounded-xl bg-slate-900/70 border border-slate-800">
        <div className="flex items-center justify-between mb-2">
          <span className="text-xs font-semibold text-slate-200">
            ML Leak Probability & Confirmation
          </span>
          <div className="flex items-center gap-3 text-[10px] text-slate-400">
            <span className="flex items-center gap-1">
              <span className="w-2.5 h-0.5 bg-cyan-400 inline-block" /> XGBoost
            </span>
            <span className="flex items-center gap-1">
              <span className="w-2.5 h-0.5 bg-purple-400 inline-block" /> IF Confirm
            </span>
            <span className="flex items-center gap-1">
              <span className="w-2.5 h-0.5 border-t border-dashed border-red-400 inline-block" /> Threshold
            </span>
          </div>
        </div>
        <svg viewBox={`0 0 ${w} ${h1}`} className="w-full h-24 overflow-visible">
          <line x1={0} y1={thrY} x2={w} y2={thrY} stroke="#ef4444" strokeDasharray="4 4" strokeOpacity={0.7} />
          {onsetX !== null && (
            <line x1={onsetX} y1={0} x2={onsetX} y2={h1} stroke="#f59e0b" strokeDasharray="3 3" strokeOpacity={0.8} />
          )}
          <polyline
            fill="none"
            stroke="#a855f7"
            strokeWidth="1.4"
            strokeOpacity={0.75}
            points={buildPolyline(ifPts, w, h1, 0, 1)}
          />
          <polyline
            fill="none"
            stroke="#22d3ee"
            strokeWidth="2"
            points={buildPolyline(xgbPts, w, h1, 0, 1)}
          />
        </svg>
      </div>

      {/* Chart 2: Total Network Inflow vs Expected */}
      <div className="p-3.5 rounded-xl bg-slate-900/70 border border-slate-800">
        <div className="flex items-center justify-between mb-2">
          <span className="text-xs font-semibold text-slate-200">
            Network Inflow (p227 + p235) vs Expected Baseline
          </span>
          <div className="flex items-center gap-3 text-[10px] text-slate-400">
            <span className="flex items-center gap-1">
              <span className="w-2.5 h-0.5 bg-emerald-400 inline-block" /> Actual ({state.inflow.toFixed(1)} m³/h)
            </span>
            <span className="flex items-center gap-1">
              <span className="w-2.5 h-0.5 bg-slate-400 inline-block" /> Baseline ({state.inflow_expected.toFixed(1)} m³/h)
            </span>
          </div>
        </div>
        <svg viewBox={`0 0 ${w} ${h2}`} className="w-full h-24 overflow-visible">
          {onsetX !== null && (
            <line x1={onsetX} y1={0} x2={onsetX} y2={h2} stroke="#f59e0b" strokeDasharray="3 3" strokeOpacity={0.8} />
          )}
          <polyline
            fill="none"
            stroke="#94a3b8"
            strokeWidth="1.4"
            strokeDasharray="4 3"
            points={buildPolyline(expPts, w, h2, qMin, qMax)}
          />
          <polyline
            fill="none"
            stroke="#34d399"
            strokeWidth="2"
            points={buildPolyline(inflowPts, w, h2, qMin, qMax)}
          />
        </svg>
      </div>
    </div>
  );
};
