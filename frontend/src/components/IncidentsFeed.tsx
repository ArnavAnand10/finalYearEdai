import React from 'react';
import { Bell, CheckCircle2, Flame } from 'lucide-react';
import type { IncidentRecord } from '../types';

interface Props {
  incidents: IncidentRecord[];
  onAcknowledge: (id: number) => void;
}

const SEV_COLOR: Record<string, string> = {
  critical: 'bg-red-500/20 text-red-300 border-red-500/50',
  high: 'bg-orange-500/20 text-orange-300 border-orange-500/50',
  medium: 'bg-amber-500/20 text-amber-300 border-amber-500/50',
  low: 'bg-slate-700/50 text-slate-300 border-slate-600',
};

export const IncidentsFeed: React.FC<Props> = ({ incidents, onAcknowledge }) => {
  const ordered = [...incidents].reverse();

  return (
    <div className="p-4 rounded-xl bg-slate-900/70 border border-slate-800 flex flex-col gap-3">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Bell className="w-4 h-4 text-amber-400" />
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
            Detected Incidents & Alerts
          </h3>
        </div>
        <span className="text-[11px] font-mono text-slate-400">
          {incidents.length} total
        </span>
      </div>

      {ordered.length === 0 ? (
        <div className="py-6 text-center text-xs text-slate-500">
          No incidents opened yet. Monitoring 5-minute SCADA stream...
        </div>
      ) : (
        <div className="space-y-2.5 max-h-64 overflow-y-auto pr-1">
          {ordered.map((inc) => (
            <div
              key={inc.id}
              className={`p-3 rounded-lg border text-xs transition ${
                inc.status === 'open'
                  ? 'bg-red-950/25 border-red-500/40'
                  : 'bg-slate-950/50 border-slate-800'
              }`}
            >
              <div className="flex items-center justify-between gap-2 mb-1.5">
                <div className="flex items-center gap-1.5 font-semibold text-slate-100">
                  <Flame className={`w-3.5 h-3.5 ${inc.status === 'open' ? 'text-red-400' : 'text-slate-400'}`} />
                  <span className="capitalize">{inc.type.replace('_', ' ')}</span>
                  <span className="text-slate-500">#{inc.id}</span>
                </div>
                <div className="flex items-center gap-1.5">
                  {inc.confirmed && (
                    <span className="px-1.5 py-0.5 rounded bg-purple-500/20 border border-purple-500/40 text-purple-300 text-[10px] font-semibold">
                      IF Confirmed
                    </span>
                  )}
                  <span className={`px-1.5 py-0.5 rounded border text-[10px] font-semibold uppercase ${SEV_COLOR[inc.severity] ?? SEV_COLOR.medium}`}>
                    {inc.severity}
                  </span>
                </div>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-300 mb-1.5">
                <span>
                  Zone: <strong className="text-white">{inc.zone}</strong> · Flow:{' '}
                  <strong className="font-mono text-cyan-300">{inc.est_flow_m3h} m³/h</strong>
                </span>
                <span className="font-mono text-slate-400">
                  Peak: {(inc.peak_score * 100).toFixed(0)}%
                </span>
              </div>

              {inc.reasons.length > 0 && (
                <ul className="text-[11px] text-slate-400 list-disc list-inside space-y-0.5 mb-2">
                  {inc.reasons.map((r, idx) => (
                    <li key={idx}>{r}</li>
                  ))}
                </ul>
              )}

              <div className="flex items-center justify-between pt-1.5 border-t border-slate-800/70 text-[10px] text-slate-400">
                <span>Opened: {new Date(inc.open_time).toLocaleString()}</span>
                {inc.acknowledged ? (
                  <span className="flex items-center gap-1 text-emerald-400 font-medium">
                    <CheckCircle2 className="w-3 h-3" /> Acknowledged
                  </span>
                ) : (
                  <button
                    onClick={() => onAcknowledge(inc.id)}
                    className="px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 transition"
                  >
                    Acknowledge
                  </button>
                )}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
