import { useMemo, useState } from 'react'
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { get, usePoll } from '../api.js'
import { fmtClock, fmtDateTime, fmtDay, parseT, zColor } from '../util.js'

const UNIT = { p227: 'm³/h', p235: 'm³/h', PUMP_1: 'm³/h', T1: 'm' }
const QUALITY = { ok: 'Fine', frozen: 'Frozen value', missing: 'Missing', outlier: 'Spike removed', imputed: 'Filled in' }

function SensorChart({ source, sensor }) {
  const { data } = usePoll(() => get(`/sensor/${sensor}`, { source, hours: 24 }), 5000, [source, sensor])
  if (!data) return <p className="empty">Loading {sensor}…</p>
  const s = data.series
  const rows = s.time.map((t, i) => ({ t: parseT(t), actual: s.actual[i], expected: s.expected[i] }))
  const unit = UNIT[sensor] || 'm'
  return (
    <div className="sensor-chart" role="img" aria-label={`${sensor}, last 24 hours, actual against expected`}>
      <h3>{sensor}, last 24 hours</h3>
      <ResponsiveContainer width="100%" height={200}>
        <LineChart data={rows} margin={{ top: 8, right: 12, bottom: 0, left: -6 }}>
          <CartesianGrid stroke="#C9D6D8" strokeDasharray="2 4" vertical={false} />
          <XAxis dataKey="t" type="number" scale="time" domain={['dataMin', 'dataMax']} tickFormatter={(t) => fmtClock(t)} tick={{ fill: '#4A6169', fontSize: 12 }} minTickGap={48} />
          <YAxis tick={{ fill: '#4A6169', fontSize: 12 }} domain={['auto', 'auto']} unit={` ${unit}`} width={64} />
          <Tooltip labelFormatter={(t) => `${fmtDay(t)} ${fmtClock(t)}`} formatter={(v, n) => [`${Number(v).toFixed(2)} ${unit}`, n]} contentStyle={{ background: '#17303A', border: 0, borderRadius: 4 }} labelStyle={{ color: '#C4D0D3' }} itemStyle={{ color: '#F4F7F6' }} />
          <Line dataKey="expected" name="Expected" stroke="#8FA7AE" strokeWidth={2} strokeDasharray="6 4" dot={false} isAnimationActive={false} />
          <Line dataKey="actual" name="Actual" stroke="#1F6F8B" strokeWidth={2} dot={false} isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}

export default function Sensors({ source, selected, onSelect }) {
  const { data } = usePoll(() => get('/network-map', { source }), 3000, [source])
  const [sort, setSort] = useState('z')
  const rows = useMemo(() => {
    const r = [...(data?.sensors || [])]
    if (sort === 'id') return r.sort((a, b) => a.id.localeCompare(b.id, undefined, { numeric: true }))
    if (sort === 'zone') return r.sort((a, b) => a.zone.localeCompare(b.zone) || a.id.localeCompare(b.id, undefined, { numeric: true }))
    return r.sort((a, b) => (a.z ?? 99) - (b.z ?? 99))
  }, [data, sort])
  if (!data) return <p className="empty">The sensor list appears once readings are being scored.</p>
  return (
    <div className="sensors">
      <div className="sensor-table-wrap">
        <table className="sensor-table">
          <caption className="visually-hidden">Pressure sensors and how far each is from its normal level</caption>
          <thead>
            <tr>
              <th scope="col"><button type="button" onClick={() => setSort('id')}>Sensor</button></th>
              <th scope="col"><button type="button" onClick={() => setSort('zone')}>Zone</button></th>
              <th scope="col" className="num">Latest</th>
              <th scope="col"><button type="button" onClick={() => setSort('z')}>Compared with normal</button></th>
              <th scope="col">Data</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((s) => (
              <tr key={s.id} className={selected === s.id ? 'is-selected' : ''}>
                <th scope="row"><button type="button" onClick={() => onSelect(s.id)}>{s.id}</button></th>
                <td>{s.zone}</td>
                <td className="num">{s.value != null ? s.value.toFixed(1) : 'n/a'}</td>
                <td>
                  <span className="zbar" aria-hidden="true"><span style={{ width: `${Math.min(Math.abs(s.z ?? 0), 4) / 4 * 100}%`, background: zColor(s.z) }} /></span>
                  <span className="zval">{s.z == null ? 'n/a' : `${s.z > 0 ? '+' : ''}${s.z}`}</span>
                </td>
                <td>{QUALITY[s.quality] || s.quality}{!s.reliable ? ' (ignored)' : ''}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="fine">Comparison is in noise units: 0 is normal, negative means the pressure is lower than usual for this time of the week. Updated {fmtDateTime(data.time)}.</p>
      </div>
      <div className="sensor-side">
        {selected ? <SensorChart source={source} sensor={selected} /> : <p className="empty">Select a sensor in the table or on the map to see its last 24 hours against the expected pattern.</p>}
      </div>
    </div>
  )
}
