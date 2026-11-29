import { useMemo } from 'react'
import { Area, CartesianGrid, ComposedChart, Line, ReferenceArea, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { fmtClock, fmtDateTime, fmtDay, parseT } from '../util.js'

export default function ScoreTimeline({ series, alerts }) {
  const data = useMemo(() => (series?.points || []).map((p) => ({ t: parseT(p.time), score: p.score, iso: p.if_score })), [series])
  if (!data.length) return <p className="empty">The detector score appears here once readings are being scored.</p>
  const thr = series.threshold
  const t0 = data[0].t
  const t1 = data[data.length - 1].t
  const bands = (alerts || []).map((a) => ({ a, x1: parseT(a.created_at) })).filter((b) => b.x1 >= t0 && b.x1 <= t1)
  const spanDays = (t1 - t0) / 86400000
  const tick = (t) => (spanDays > 1.2 ? `${fmtDay(t)} ${fmtClock(t)}` : fmtClock(t))
  return (
    <div className="chart" role="img" aria-label="Detector score over time with the alert level marked">
      <ResponsiveContainer width="100%" height={230}>
        <ComposedChart data={data} margin={{ top: 8, right: 12, bottom: 0, left: -12 }}>
          <CartesianGrid stroke="#C9D6D8" strokeDasharray="2 4" vertical={false} />
          <XAxis dataKey="t" type="number" scale="time" domain={['dataMin', 'dataMax']} tickFormatter={tick} tick={{ fill: '#4A6169', fontSize: 12 }} minTickGap={48} />
          <YAxis domain={[0, 1]} tick={{ fill: '#4A6169', fontSize: 12 }} />
          <Tooltip labelFormatter={(t) => fmtDateTime(t)} formatter={(v, n) => [Number(v).toFixed(3), n]} contentStyle={{ background: '#17303A', border: 0, borderRadius: 4, color: '#F4F7F6' }} labelStyle={{ color: '#C4D0D3' }} itemStyle={{ color: '#F4F7F6' }} />
          {bands.map((b, i) => <ReferenceLine key={i} x={b.x1} stroke="#C0392B" strokeDasharray="4 3" />)}
          <ReferenceLine y={thr} stroke="#C0392B" strokeWidth={1.5} label={{ value: 'Alert level', position: 'insideTopRight', fill: '#C0392B', fontSize: 12 }} />
          <Area type="monotone" dataKey="score" name="Detector score" stroke="#1F6F8B" strokeWidth={2} fill="#1F6F8B" fillOpacity={0.12} dot={false} isAnimationActive={false} />
          <Line type="monotone" dataKey="iso" name="Second detector (Isolation Forest)" stroke="#8FA7AE" strokeWidth={1.4} strokeDasharray="5 3" dot={false} isAnimationActive={false} />
        </ComposedChart>
      </ResponsiveContainer>
      <p className="chart-note">Solid line: main detector (XGBoost). Dashed grey: second detector. Red dashed vertical lines mark when an alert opened.</p>
    </div>
  )
}
