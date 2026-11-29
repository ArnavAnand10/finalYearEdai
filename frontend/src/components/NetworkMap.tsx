import React, { useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Droplets,
  Maximize2,
  Radio,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import type { NetworkGraph, NetworkNode, SimulationState } from '../types';

interface Props {
  network: NetworkGraph;
  state: SimulationState | null;
  selectedSensor: string | null;
  onSelectSensor: (id: string | null) => void;
  showZoneHulls: boolean;
  showFlowAnim: boolean;
}

const ZONE_BASE_COLORS: Record<string, string> = {
  West: '#38bdf8',
  Central: '#818cf8',
  East: '#34d399',
  'North-West': '#fbbf24',
};

function residualColor(z: number, isAlertZone: boolean): string {
  if (z <= -2.5) return '#ef4444';
  if (z <= -1.4) return '#f59e0b';
  if (isAlertZone && z <= -0.7) return '#fb923c';
  return '#0ea5e9';
}

export const NetworkMap: React.FC<Props> = ({
  network,
  state,
  selectedSensor,
  onSelectSensor,
  showZoneHulls,
  showFlowAnim,
}) => {
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [dragging, setDragging] = useState(false);
  const dragStart = useRef({ x: 0, y: 0, px: 0, py: 0 });
  const [hoveredNode, setHoveredNode] = useState<NetworkNode | null>(null);

  const isAnomaly = state ? state.alert_active || state.xgb_prob >= state.xgb_threshold : false;
  const predictedZone = state?.predicted_zone ?? '';

  const hotspotSensors = useMemo(() => {
    if (!state || !isAnomaly) return new Set<string>();
    const entries = Object.entries(state.sensors)
      .filter(([id]) => id !== 'n215')
      .map(([id, s]) => ({ id, z: s.z }))
      .sort((a, b) => a.z - b.z);
    return new Set(entries.slice(0, 2).filter((e) => e.z < -0.6).map((e) => e.id));
  }, [state, isAnomaly]);

  const inflowRatio =
    state && state.inflow_expected > 0 ? state.inflow / state.inflow_expected : 1;
  const fastFlow = inflowRatio > 1.12 || isAnomaly;

  const handleWheel = (e: React.WheelEvent) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.12 : 0.89;
    setZoom((z) => Math.min(4.5, Math.max(0.8, z * factor)));
  };

  const handleMouseDown = (e: React.MouseEvent) => {
    if ((e.target as HTMLElement).dataset.interactive) return;
    setDragging(true);
    dragStart.current = { x: e.clientX, y: e.clientY, px: pan.x, py: pan.y };
  };

  const handleMouseMove = (e: React.MouseEvent) => {
    if (!dragging) return;
    setPan({
      x: dragStart.current.px + (e.clientX - dragStart.current.x),
      y: dragStart.current.py + (e.clientY - dragStart.current.y),
    });
  };

  const handleMouseUp = () => setDragging(false);

  const resetView = () => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  };

  const activeNode =
    hoveredNode ||
    (selectedSensor ? network.nodes.find((n) => n.id === selectedSensor) ?? null : null);
  const activeReading = activeNode && state ? state.sensors[activeNode.id] : null;

  return (
    <div className="relative flex flex-col h-full bg-slate-900/70 border border-slate-800 rounded-xl overflow-hidden">
      {/* Map Header */}
      <div className="flex items-center justify-between px-4 py-2.5 border-b border-slate-800/80 bg-slate-950/60 backdrop-blur-sm z-10">
        <div className="flex items-center gap-2.5">
          <span
            className={`inline-flex h-2.5 w-2.5 rounded-full ${
              state ? 'bg-cyan-400 animate-pulse' : 'bg-slate-500'
            }`}
          />
          <h2 className="text-sm font-semibold tracking-wide text-slate-100">
            L-Town Water Distribution Network
          </h2>
          <span className="text-xs text-slate-400 hidden sm:inline">
            ({network.nodes.length} nodes · {network.links.length} pipes · 33 sensors)
          </span>
        </div>

        <div className="flex items-center gap-1.5">
          {state && isAnomaly && (
            <div className="flex items-center gap-1.5 px-2.5 py-1 mr-1 rounded-full bg-red-500/15 border border-red-500/40 text-red-300 text-xs font-medium animate-pulse">
              <AlertTriangle className="w-3.5 h-3.5" />
              <span>
                Leak Region: {predictedZone} ({Math.round((state.zone_probs[predictedZone] ?? 0) * 100)}%)
              </span>
            </div>
          )}
          <button
            onClick={() => setZoom((z) => Math.min(4.5, z * 1.2))}
            title="Zoom In"
            className="p-1.5 rounded-lg bg-slate-800/80 hover:bg-slate-700 text-slate-300 transition"
          >
            <ZoomIn className="w-3.5 h-3.5" />
          </button>
          <button
            onClick={() => setZoom((z) => Math.max(0.8, z * 0.82))}
            title="Zoom Out"
            className="p-1.5 rounded-lg bg-slate-800/80 hover:bg-slate-700 text-slate-300 transition"
          >
            <ZoomOut className="w-3.5 h-3.5" />
          </button>
          <button
            onClick={resetView}
            title="Reset Zoom & Pan"
            className="p-1.5 rounded-lg bg-slate-800/80 hover:bg-slate-700 text-slate-300 transition"
          >
            <Maximize2 className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Interactive SVG Canvas */}
      <div
        className="relative flex-1 overflow-hidden cursor-grab active:cursor-grabbing select-none bg-[radial-gradient(circle_at_center,_#0f172a_0%,_#020617_100%)]"
        onWheel={handleWheel}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={handleMouseUp}
      >
        <svg
          viewBox={`0 0 ${network.viewBox.width} ${network.viewBox.height}`}
          className="w-full h-full transition-transform duration-75"
          style={{
            transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
            transformOrigin: 'center center',
          }}
        >
          <defs>
            <radialGradient id="leakGlow" cx="50%" cy="50%" r="50%">
              <stop offset="0%" stopColor="#ef4444" stopOpacity="0.45" />
              <stop offset="60%" stopColor="#ef4444" stopOpacity="0.15" />
              <stop offset="100%" stopColor="#ef4444" stopOpacity="0" />
            </radialGradient>
            <filter id="glow" x="-30%" y="-30%" width="160%" height="160%">
              <feGaussianBlur stdDeviation="3.5" result="blur" />
              <feMerge>
                <feMergeNode in="blur" />
                <feMergeNode in="SourceGraphic" />
              </feMerge>
            </filter>
          </defs>

          {/* 1. Zone Hull Overlays */}
          {showZoneHulls &&
            Object.values(network.zones).map((z) => {
              const isPred = isAnomaly && z.name === predictedZone;
              const prob = state?.zone_probs[z.name] ?? 0.25;
              const pts = z.hull.map((p) => p.join(',')).join(' ');
              const baseColor = ZONE_BASE_COLORS[z.name] ?? '#38bdf8';
              return (
                <polygon
                  key={z.name}
                  points={pts}
                  fill={isPred ? '#ef4444' : baseColor}
                  fillOpacity={isPred ? 0.16 + prob * 0.18 : 0.05}
                  stroke={isPred ? '#ef4444' : baseColor}
                  strokeOpacity={isPred ? 0.85 : 0.28}
                  strokeWidth={isPred ? 2.2 : 1.1}
                  strokeDasharray={isPred ? undefined : '6 4'}
                />
              );
            })}

          {/* 2. Highlighted Leak Region Ambient Halo */}
          {isAnomaly && network.zones[predictedZone] && (
            <circle
              cx={network.zones[predictedZone].cx}
              cy={network.zones[predictedZone].cy}
              r={135}
              fill="url(#leakGlow)"
              className="pointer-events-none"
            />
          )}

          {/* 3. Pipes, Pumps & Valves */}
          {network.links.map((lk) => {
            const sensor = state?.sensors[lk.nearest_sensor];
            const zVal = sensor?.z ?? 0;
            const isPredZone = isAnomaly && lk.zone === predictedZone;
            const stroke =
              lk.kind === 'pump'
                ? state && state.pump_flow > 0
                  ? '#22d3ee'
                  : '#64748b'
                : lk.kind === 'valve'
                  ? '#a855f7'
                  : residualColor(zVal, isPredZone);

            const isHighlighted = isPredZone || zVal <= -1.4;
            const strokeW =
              lk.kind === 'pump'
                ? 3.2
                : lk.diameter >= 250
                  ? 2.2
                  : lk.diameter >= 150
                    ? 1.5
                    : 1.0;

            return (
              <g key={lk.id}>
                <line
                  x1={lk.x1}
                  y1={lk.y1}
                  x2={lk.x2}
                  y2={lk.y2}
                  stroke={stroke}
                  strokeWidth={strokeW}
                  strokeOpacity={isHighlighted ? 0.92 : 0.45}
                  strokeLinecap="round"
                />
                {state && showFlowAnim && lk.kind !== 'valve' && (lk.diameter >= 150 || isHighlighted) && (
                  <line
                    x1={lk.x1}
                    y1={lk.y1}
                    x2={lk.x2}
                    y2={lk.y2}
                    stroke={isHighlighted ? '#fef08a' : '#7dd3fc'}
                    strokeWidth={Math.max(0.8, strokeW * 0.55)}
                    strokeOpacity={isHighlighted ? 0.85 : 0.35}
                    className={fastFlow && isHighlighted ? 'pipe-flow-fast' : 'pipe-flow-anim'}
                  />
                )}
              </g>
            );
          })}

          {/* 4. Non-sensor Junctions */}
          {network.nodes
            .filter((n) => !n.is_pressure_sensor && n.kind === 'junction')
            .map((n) => (
              <circle
                key={n.id}
                cx={n.x}
                cy={n.y}
                r={1.3}
                fill="#475569"
                fillOpacity={0.65}
              />
            ))}

          {/* 5. Reservoirs & Tank T1 */}
          {network.nodes
            .filter((n) => n.kind === 'reservoir' || n.kind === 'tank')
            .map((n) => (
              <g
                key={n.id}
                data-interactive="true"
                className="cursor-pointer"
                onMouseEnter={() => setHoveredNode(n)}
                onMouseLeave={() => setHoveredNode(null)}
              >
                <rect
                  x={n.x - 6}
                  y={n.y - 6}
                  width={12}
                  height={12}
                  rx={n.kind === 'tank' ? 6 : 2}
                  fill={n.kind === 'tank' ? '#06b6d4' : '#3b82f6'}
                  stroke="#f8fafc"
                  strokeWidth={1.5}
                />
                <text x={n.x + 9} y={n.y + 3} fontSize="9" fontWeight="600" fill="#e2e8f0">
                  {n.id}
                </text>
              </g>
            ))}

          {/* 6. 33 Pressure Sensors + Pulsing Leak Radar */}
          {network.nodes
            .filter((n) => n.is_pressure_sensor)
            .map((n) => {
              const s = state?.sensors[n.id];
              const zVal = s?.z ?? 0;
              const isSelected = selectedSensor === n.id;
              const isHotspot = hotspotSensors.has(n.id);
              const isFrozen = s?.quality === 'frozen' || n.is_unreliable;
              const fill = isFrozen
                ? '#94a3b8'
                : zVal <= -2.0
                  ? '#ef4444'
                  : zVal <= -1.0
                    ? '#f59e0b'
                    : '#22d3ee';

              return (
                <g
                  key={n.id}
                  data-interactive="true"
                  className="cursor-pointer"
                  onClick={() => onSelectSensor(isSelected ? null : n.id)}
                  onMouseEnter={() => setHoveredNode(n)}
                  onMouseLeave={() => setHoveredNode(null)}
                >
                  {isHotspot && (
                    <>
                      <circle
                        cx={n.x}
                        cy={n.y}
                        r={12}
                        fill="none"
                        stroke="#ef4444"
                        strokeWidth={2}
                        className="leak-radar-ring"
                      />
                      <circle
                        cx={n.x}
                        cy={n.y}
                        r={12}
                        fill="none"
                        stroke="#f97316"
                        strokeWidth={1.5}
                        style={{ animationDelay: '0.8s' }}
                        className="leak-radar-ring"
                      />
                    </>
                  )}
                  <circle
                    cx={n.x}
                    cy={n.y}
                    r={isSelected || isHotspot ? 5.5 : 4}
                    fill={fill}
                    stroke={isSelected ? '#ffffff' : '#0f172a'}
                    strokeWidth={isSelected ? 2 : 1.2}
                    filter={isHotspot ? 'url(#glow)' : undefined}
                  />
                  {(isSelected || isHotspot) && (
                    <text x={n.x + 7} y={n.y - 5} fontSize="9.5" fontWeight="700" fill="#f8fafc">
                      {n.id}
                    </text>
                  )}
                </g>
              );
            })}

          {/* 7. Zone Floating Labels */}
          {Object.values(network.zones).map((z) => {
            const prob = state ? Math.round((state.zone_probs[z.name] ?? 0.25) * 100) : null;
            const isPred = isAnomaly && z.name === predictedZone;
            return (
              <g key={`lbl-${z.name}`} className="pointer-events-none">
                <rect
                  x={z.cx - 46}
                  y={z.cy - 12}
                  width={92}
                  height={22}
                  rx={6}
                  fill={isPred ? '#7f1d1d' : '#0f172a'}
                  fillOpacity={0.85}
                  stroke={isPred ? '#ef4444' : '#334155'}
                  strokeWidth={isPred ? 1.5 : 1}
                />
                <text
                  x={z.cx}
                  y={z.cy + 2.5}
                  textAnchor="middle"
                  fontSize="9.5"
                  fontWeight="700"
                  fill={isPred ? '#fecaca' : '#cbd5e1'}
                >
                  {prob !== null ? `${z.name} · ${prob}%` : z.name}
                </text>
              </g>
            );
          })}
        </svg>

        {/* Legend */}
        <div className="absolute bottom-3 left-3 flex flex-wrap items-center gap-3 px-3 py-1.5 rounded-lg bg-slate-950/85 border border-slate-800 text-[11px] text-slate-300 backdrop-blur-sm">
          <span className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-cyan-400" /> Normal Sensor
          </span>
          <span className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-amber-400" /> Pressure Drop
          </span>
          <span className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-red-500" /> Leak Hotspot
          </span>
          <span className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-sm bg-blue-500" /> Reservoir / Tank
          </span>
        </div>

        {/* Sensor / Node Inspector Card */}
        {activeNode && (
          <div className="absolute top-3 right-3 w-64 p-3 rounded-xl bg-slate-950/90 border border-slate-700/80 shadow-xl backdrop-blur-md text-xs z-20">
            <div className="flex items-center justify-between mb-1.5">
              <div className="flex items-center gap-1.5 font-semibold text-slate-100">
                {activeNode.is_pressure_sensor ? (
                  <Radio className="w-3.5 h-3.5 text-cyan-400" />
                ) : (
                  <Droplets className="w-3.5 h-3.5 text-blue-400" />
                )}
                <span>{activeNode.id}</span>
              </div>
              <span className="px-2 py-0.5 rounded bg-slate-800 text-slate-300 text-[10px]">
                {activeNode.zone}
              </span>
            </div>
            {activeReading ? (
              <div className="space-y-1 text-slate-300">
                <div className="flex justify-between">
                  <span className="text-slate-400">Live Pressure:</span>
                  <span className="font-mono font-semibold text-white">{activeReading.value} m</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-400">Expected (2018):</span>
                  <span className="font-mono">{activeReading.expected} m</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-400">Residual (ΔP):</span>
                  <span
                    className={`font-mono font-semibold ${
                      activeReading.residual < -0.2 ? 'text-red-400' : 'text-emerald-400'
                    }`}
                  >
                    {activeReading.residual >= 0 ? '+' : ''}
                    {activeReading.residual} m
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-400">Z-Score:</span>
                  <span className="font-mono">{activeReading.z} σ</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-400">Quality Flag:</span>
                  <span
                    className={`uppercase text-[10px] font-semibold ${
                      activeReading.quality === 'ok' ? 'text-emerald-400' : 'text-amber-400'
                    }`}
                  >
                    {activeReading.quality}
                  </span>
                </div>
              </div>
            ) : (
              <div className="text-slate-400">
                {activeNode.kind === 'tank'
                  ? `Tank Level: ${state ? `${state.tank_level} m` : 'Ready'}`
                  : `Elevation: ${activeNode.elevation.toFixed(1)} m (${activeNode.kind})`}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
