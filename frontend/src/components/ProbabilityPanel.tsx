import React from 'react';
import { ShieldAlert, ShieldCheck, Activity, Gauge } from 'lucide-react';
import type { SimulationState } from '../types';

interface Props {
  state: SimulationState;
}

const CONF_STYLES: Record<string, { badge: string; bar: string; text: string }> = {
  Confirmed: {
    badge: 'bg-red-500/20 text-red-300 border-red-500/50',
    bar: 'bg-red-500',
    text: 'XGBoost + Isolation Forest Confirmed',
  },
  High: {
    badge: 'bg-orange-500/20 text-orange-300 border-orange-500/50',
    bar: 'bg-orange-500',
    text: 'High Multi-Model Agreement',
  },
  Medium: {
    badge: 'bg-amber-500/20 text-amber-300 border-amber-500/50',
    bar: 'bg-amber-400',
    text: 'Elevated Anomaly Signal',
  },
  Low: {
    badge: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40',
    bar: 'bg-emerald-500',
    text: 'Normal Baseline Operation',
  },
};

export const ProbabilityPanel: React.FC<Props> = ({ state }) => {
  const pct = Math.round(state.xgb_prob * 100);
  const thrPct = Math.round(state.xgb_threshold * 100);
  const confPct = Math.round(state.confidence_score * 100);
  const confStyle = CONF_STYLES[state.confidence_level] ?? CONF_STYLES.Low;
  const isAboveThr = state.xgb_prob >= state.xgb_threshold;

  // Radial gauge arc
  const r = 44;
  const circ = 2 * Math.PI * r;
  const dashOffset = circ * (1 - Math.min(1, Math.max(0, state.xgb_prob)));

  const sortedZones = Object.entries(state.zone_probs).sort((a, b) => b[1] - a[1]);

  return (
    <div className="flex flex-col gap-3">
      {/* Primary ML Probability & Confidence Card */}
      <div className="p-4 rounded-xl bg-slate-900/70 border border-slate-800">
        <div className="flex items-center justify-between mb-3">
          <div className="flex items-center gap-2">
            <Gauge className="w-4 h-4 text-cyan-400" />
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
              Leak Prediction & Confidence
            </h3>
          </div>
          <span className={`px-2 py-0.5 rounded-full text-[11px] font-semibold border ${confStyle.badge}`}>
            {state.confidence_level} ({confPct}%)
          </span>
        </div>

        <div className="flex items-center gap-4">
          {/* SVG Circular Probability Gauge */}
          <div className="relative w-28 h-28 shrink-0 flex items-center justify-center">
            <svg className="w-28 h-28 -rotate-90" viewBox="0 0 108 108">
              <circle
                cx="54"
                cy="54"
                r={r}
                fill="none"
                stroke="#1e293b"
                strokeWidth="9"
              />
              <circle
                cx="54"
                cy="54"
                r={r}
                fill="none"
                stroke={isAboveThr ? '#ef4444' : state.xgb_prob > 0.35 ? '#f59e0b' : '#06b6d4'}
                strokeWidth="9"
                strokeLinecap="round"
                strokeDasharray={circ}
                strokeDashoffset={dashOffset}
                className="transition-all duration-300"
              />
            </svg>
            <div className="absolute inset-0 flex flex-col items-center justify-center">
              <span className="text-2xl font-bold font-mono text-white">{pct}%</span>
              <span className="text-[10px] text-slate-400">XGB Prob</span>
            </div>
          </div>

          <div className="flex-1 space-y-2 text-xs">
            <div className="flex items-center justify-between">
              <span className="text-slate-400">Alert Threshold:</span>
              <span className="font-mono text-slate-200">{thrPct}%</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-slate-400">Est. Leak Flow:</span>
              <span className="font-mono font-semibold text-cyan-300">
                {state.leak_flow_pred.toFixed(1)} m³/h
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-slate-400">IF Confirmation:</span>
              <span
                className={`font-mono font-semibold ${
                  state.if_score >= state.if_threshold ? 'text-red-400' : 'text-slate-300'
                }`}
              >
                {Math.round(state.if_norm * 100)}%
              </span>
            </div>
            <div className="pt-1 border-t border-slate-800/80 flex items-center gap-1.5 text-[11px] text-slate-400">
              {state.alert_active ? (
                <ShieldAlert className="w-3.5 h-3.5 text-red-400 shrink-0" />
              ) : (
                <ShieldCheck className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
              )}
              <span>{confStyle.text}</span>
            </div>
          </div>
        </div>
      </div>

      {/* Zone Localization Probability Breakdown */}
      <div className="p-4 rounded-xl bg-slate-900/70 border border-slate-800">
        <div className="flex items-center justify-between mb-2.5">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
            Zone Leak Probabilities
          </h3>
          <span className="text-[11px] text-slate-400">6h ΔP Localization</span>
        </div>
        <div className="space-y-2.5">
          {sortedZones.map(([zone, prob], i) => {
            const zPct = Math.round(prob * 100);
            const drop = state.zone_drops_m[zone] ?? 0;
            const isTop = i === 0 && (state.alert_active || isAboveThr);
            return (
              <div key={zone} className="space-y-1">
                <div className="flex items-center justify-between text-xs">
                  <span className={`font-medium ${isTop ? 'text-red-300' : 'text-slate-200'}`}>
                    {zone} {isTop && '· Probable Source'}
                  </span>
                  <span className="font-mono text-slate-300">
                    {zPct}% <span className="text-slate-500">({drop >= 0 ? '+' : ''}{drop.toFixed(2)} m)</span>
                  </span>
                </div>
                <div className="h-2 w-full rounded-full bg-slate-800 overflow-hidden">
                  <div
                    className={`h-full rounded-full transition-all duration-300 ${
                      isTop ? 'bg-red-500' : i === 0 ? 'bg-cyan-400' : 'bg-slate-500'
                    }`}
                    style={{ width: `${Math.max(4, zPct)}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Ensemble Model Comparison */}
      <div className="p-4 rounded-xl bg-slate-900/70 border border-slate-800">
        <div className="flex items-center gap-2 mb-2.5">
          <Activity className="w-3.5 h-3.5 text-indigo-400" />
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
            Backend ML Ensemble
          </h3>
        </div>
        <div className="grid grid-cols-2 gap-2 text-xs">
          <div className="p-2 rounded-lg bg-slate-950/60 border border-slate-800/80">
            <div className="text-[10px] text-slate-400">XGBoost (2018+Synth)</div>
            <div className="font-mono font-semibold text-slate-100">{(state.xgb_prob * 100).toFixed(1)}%</div>
          </div>
          <div className="p-2 rounded-lg bg-slate-950/60 border border-slate-800/80">
            <div className="text-[10px] text-slate-400">XGBoost (Synth Only)</div>
            <div className="font-mono font-semibold text-slate-100">{(state.xgb_synth_prob * 100).toFixed(1)}%</div>
          </div>
          <div className="p-2 rounded-lg bg-slate-950/60 border border-slate-800/80">
            <div className="text-[10px] text-slate-400">XGB Regressor (MAIN)</div>
            <div className="font-mono font-semibold text-cyan-300">{state.leak_flow_pred.toFixed(1)} m³/h</div>
          </div>
          <div className="p-2 rounded-lg bg-slate-950/60 border border-slate-800/80">
            <div className="text-[10px] text-slate-400">Night Flow / Z-Score</div>
            <div className="font-mono font-semibold text-slate-200">
              {state.baselines.night_flow.toFixed(1)}σ / {state.baselines.zscore_pressure.toFixed(1)}σ
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
