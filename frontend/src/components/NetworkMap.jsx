import { useMemo, useState } from 'react'
import { get, usePoll } from '../api.js'
import { zColor } from '../util.js'

const W = 1000
const PAD = 36
const ZONE_TINT = { West: '#DCE9EE', Central: '#E3EBDD', East: '#EFE9D9', 'North-West': '#E9E1ED' }

function hull(points) {
  const p = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1])
  if (p.length < 3) return p
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
  const lower = []
  for (const q of p) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], q) <= 0) lower.pop()
    lower.push(q)
  }
  const upper = []
  for (const q of [...p].reverse()) {
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], q) <= 0) upper.pop()
    upper.push(q)
  }
  return lower.slice(0, -1).concat(upper.slice(0, -1))
}

// grow a polygon away from its centre so zone shading reaches past the outermost sensors
function inflate(poly, by) {
  const cx = poly.reduce((s, p) => s + p[0], 0) / poly.length
  const cy = poly.reduce((s, p) => s + p[1], 0) / poly.length
  return poly.map(([x, y]) => {
    const dx = x - cx
    const dy = y - cy
    const d = Math.hypot(dx, dy) || 1
    return [x + (dx / d) * by, y + (dy / d) * by]
  })
}

export default function NetworkMap({ source, selected, onSelect }) {
  const geo = usePoll(() => get('/network-geometry'), 60000, []).data
  const { data: map, error } = usePoll(() => get('/network-map', { source }), 3000, [source])
  const [hover, setHover] = useState(null)

  const proj = useMemo(() => {
    if (!geo) return null
    const b = geo.bounds
    const dx = b.x1 - b.x0
    const dy = b.y1 - b.y0
    const s = (W - 2 * PAD) / dx
    const H = Math.round(dy * s + 2 * PAD)
    return { H, px: (x) => PAD + (x - b.x0) * s, py: (y) => H - PAD - (y - b.y0) * s }
  }, [geo])

  const shapes = useMemo(() => {
    if (!geo || !proj) return null
    const byZone = {}
    geo.sensors.forEach((s) => (byZone[s.zone] ||= []).push([proj.px(s.x), proj.py(s.y)]))
    return Object.entries(byZone).map(([zone, pts]) => {
      const h = inflate(hull(pts), 34)
      const cx = pts.reduce((a, p) => a + p[0], 0) / pts.length
      const cy = pts.reduce((a, p) => a + p[1], 0) / pts.length
      return { zone, path: h.map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join('') + 'Z', cx, cy }
    })
  }, [geo, proj])

  if (!geo || !proj) return <div className="map-empty">Loading network drawing…</div>
  const stateBySensor = Object.fromEntries((map?.sensors || []).map((s) => [s.id, s]))
  const zoneState = map?.zones || {}
  const hovered = hover ? stateBySensor[hover] : null
  const hoverPos = hover ? geo.sensors.find((s) => s.id === hover) : null

  return (
    <figure className="map" aria-label="Map of the L-Town network with pressure sensors coloured by how far they are from normal">
      <svg viewBox={`0 0 ${W} ${proj.H}`} role="group" className="map-svg">
        {shapes.map((z) => {
          const probable = zoneState[z.zone]?.probable
          return (
            <g key={z.zone}>
              <path d={z.path} fill={ZONE_TINT[z.zone] || '#E4EAE8'} stroke={probable ? '#C0392B' : 'none'} strokeWidth={probable ? 2.5 : 0}
                className={probable ? 'zone-probable' : ''} />
              <text x={z.cx} y={z.cy - 44} textAnchor="middle" className="zone-label">{z.zone}</text>
            </g>
          )
        })}
        <g className="pipes">
          {geo.pipes.map((p, i) => (
            <line key={i} x1={proj.px(p[0])} y1={proj.py(p[1])} x2={proj.px(p[2])} y2={proj.py(p[3])} />
          ))}
        </g>
        {geo.sensors.map((s) => {
          const st = stateBySensor[s.id]
          const x = proj.px(s.x)
          const y = proj.py(s.y)
          const isSel = selected === s.id
          const reliable = st ? st.reliable : true
          return (
            <g key={s.id} role="button" tabIndex={0} className="sensor"
              aria-label={`Sensor ${s.id}, ${s.zone} zone${st?.z != null ? `, ${st.z} noise units from normal` : ''}`}
              onMouseEnter={() => setHover(s.id)} onMouseLeave={() => setHover(null)} onFocus={() => setHover(s.id)} onBlur={() => setHover(null)}
              onClick={() => onSelect(s.id)} onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && onSelect(s.id)}>
              {st?.affected && <circle cx={x} cy={y} r="15" className="affected-ring" />}
              {isSel && <circle cx={x} cy={y} r="11.5" fill="none" stroke="#17303A" strokeWidth="2" />}
              <circle cx={x} cy={y} r="7" fill={reliable ? zColor(st?.z) : '#F4F7F6'} stroke={reliable ? '#17303A' : '#6B8E9A'}
                strokeWidth={reliable ? 0.8 : 1.6} strokeDasharray={reliable ? undefined : '2.5 2'} />
            </g>
          )
        })}
        {hoverPos && hovered && (
          <g transform={`translate(${Math.min(proj.px(hoverPos.x) + 14, W - 190)},${Math.max(proj.py(hoverPos.y) - 56, 6)})`} pointerEvents="none">
            <rect width="176" height="50" rx="4" fill="#17303A" />
            <text x="10" y="20" className="tip-title">{hovered.id} · {hovered.zone}</text>
            <text x="10" y="39" className="tip-body">
              {hovered.value != null ? `${hovered.value.toFixed(1)} m` : 'no value'}
              {hovered.z != null ? `, ${hovered.z > 0 ? '+' : ''}${hovered.z} from normal` : ''}
            </text>
          </g>
        )}
      </svg>
      <figcaption className="map-legend">
        <span className="legend-scale" aria-hidden="true" />
        <span>Pressure vs normal: lower than usual</span>
        <span className="legend-spacer" />
        <span><i className="legend-dash" aria-hidden="true" />Unreliable sensor, ignored by the detector</span>
        {error && <span className="legend-warn">Waiting for data from the API</span>}
      </figcaption>
    </figure>
  )
}
