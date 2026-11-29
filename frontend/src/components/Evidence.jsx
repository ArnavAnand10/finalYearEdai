import { useEffect, useState } from 'react'
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { get } from '../api.js'
import { fmtClock, fmtDateTime, fmtDay, parseT, SEVERITY, typeLabel } from '../util.js'

function ExpectedActual({ title, unit, times, actual, expected, openAt }) {
  const rows = times.map((t, i) => ({ t: parseT(t), actual: actual[i], expected: expected[i] }))
  const span = rows.length ? (rows[rows.length - 1].t - rows[0].t) / 86400000 : 0
  const tick = (t) => (span > 1.2 ? `${fmtDay(t)} ${fmtClock(t)}` : fmtClock(t))
  return (
    <div className="ea">
      <h3>{title}</h3>
      <div role="img" aria-label={`${title}: actual against expected`}>
        <ResponsiveContainer width="100%" height={210}>
          <LineChart data={rows} margin={{ top: 8, right: 12, bottom: 0, left: -6 }}>
            <CartesianGrid stroke="#C9D6D8" strokeDasharray="2 4" vertical={false} />
            <XAxis dataKey="t" type="number" scale="time" domain={['dataMin', 'dataMax']} tickFormatter={tick} tick={{ fill: '#4A6169', fontSize: 12 }} minTickGap={48} />
            <YAxis tick={{ fill: '#4A6169', fontSize: 12 }} domain={['auto', 'auto']} unit={` ${unit}`} width={64} />
            <Tooltip labelFormatter={(t) => fmtDateTime(t)} formatter={(v, n) => [`${Number(v).toFixed(2)} ${unit}`, n]} contentStyle={{ background: '#17303A', border: 0, borderRadius: 4 }} labelStyle={{ color: '#C4D0D3' }} itemStyle={{ color: '#F4F7F6' }} />
            {openAt && <ReferenceLine x={openAt} stroke="#C0392B" strokeDasharray="4 3" label={{ value: 'Alert opened', position: 'insideTopLeft', fill: '#C0392B', fontSize: 12 }} />}
            <Line dataKey="expected" name="Expected (normal weekly pattern)" stroke="#8FA7AE" strokeWidth={2} strokeDasharray="6 4" dot={false} isAnimationActive={false} />
            <Line dataKey="actual" name="Actual" stroke="#1F6F8B" strokeWidth={2} dot={false} isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  )
}

export default function Evidence({ source, incidentId }) {
  const [state, setState] = useState({ loading: false, data: null, error: null })
  useEffect(() => {
    if (incidentId == null) return undefined
    let alive = true
    const load = async () => {
      try {
        const data = await get(`/incidents/${incidentId}/evidence`, { source, hours: 48 })
        if (alive) setState({ loading: false, data, error: null })
      } catch (error) {
        if (alive) setState((s) => ({ loading: false, data: s.data, error }))
      }
    }
    setState((s) => ({ ...s, loading: true }))
    load()
    const timer = setInterval(load, 6000)
    return () => {
      alive = false
      clearInterval(timer)
    }
  }, [source, incidentId])

  if (incidentId == null) return <p className="empty">Select an alert to see why it was raised and how the readings differ from normal.</p>
  if (state.error && !state.data) {
    return <p className="empty">{state.error.status === 404 ? 'The expected-against-actual series is kept for the current run only, and this alert is from an earlier run.' : 'The evidence could not be loaded from the API.'}</p>
  }
  if (!state.data) return <p className="empty">Loading evidence…</p>
  const { incident: inc, series } = state.data
  const openAt = parseT(inc.open_time)
  const sev = SEVERITY[inc.severity] || SEVERITY.low
  const ranking = inc.zone_ranking || []
  const maxDrop = Math.max(0.001, ...ranking.map(([, v]) => Math.abs(v)))
  return (
    <div className="evidence">
      <div className="why">
        <h3>Why AquaWatch raised this alert</h3>
        <p className="why-lead" style={{ '--sev': sev.color }}>{sev.label}-severity {typeLabel(inc.type)}{inc.zone ? `, ${inc.zone} zone` : ''}</p>
        <ul>
          {(inc.reasons || []).map((r) => <li key={r}>{r}</li>)}
          <li>{inc.tier === 'confirmed' ? 'A second detector (Isolation Forest) also fired.' : 'Only the main detector has fired so far.'}</li>
          {inc.est_flow_m3h > 0 && <li>Inflow is about {inc.est_flow_m3h} m³/h above normal.</li>}
          {inc.sensors?.length > 0 && <li>Sensors furthest below normal: {inc.sensors.join(', ')}.</li>}
        </ul>
        <h4>Pressure change by zone</h4>
        <ul className="zone-bars">
          {ranking.map(([zone, v]) => (
            <li key={zone}>
              <span className="zb-name">{zone}</span>
              <span className="zb-track"><span className="zb-fill" style={{ width: `${(Math.abs(v) / maxDrop) * 100}%`, opacity: v < 0 ? 1 : 0.3 }} /></span>
              <span className="zb-val">{v > 0 ? '+' : ''}{v.toFixed(2)} m</span>
            </li>
          ))}
        </ul>
        <p className="fine">Change in the zone's mean pressure compared with the week before, over the last 6 hours. Opened {fmtDateTime(inc.open_time)}.</p>
        {inc.message && <p className="message">{inc.message}</p>}
      </div>
      <div className="ea-pair">
        <ExpectedActual title="Network pressure" unit="m" times={series.time} actual={series.pressure_actual} expected={series.pressure_expected} openAt={openAt} />
        <ExpectedActual title="Total inflow" unit="m³/h" times={series.time} actual={series.inflow_actual} expected={series.inflow_expected} openAt={openAt} />
      </div>
    </div>
  )
}
