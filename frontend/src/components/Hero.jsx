import { fmtDateTime, plural, SEVERITY, typeLabel } from '../util.js'

function headline(status, inc) {
  if (!status || status.status === 'No data') return { tone: 'idle', title: 'No readings yet', body: null }
  if (status.status === 'Warming up' || status.scored === false) {
    return { tone: 'idle', title: 'Collecting history', body: `${status.buffered_steps} of ${status.needed_before_scoring} readings buffered. Scoring starts once about nine days of readings are in.` }
  }
  if (inc) {
    const where = inc.zone ? ` in the ${inc.zone} zone` : ''
    const tone = ['high', 'critical'].includes(inc.severity) ? 'risk' : 'warn'
    const lead = ['leak', 'burst'].includes(inc.type) ? 'Probable ' : ''
    return {
      tone,
      title: `${SEVERITY[inc.severity]?.label || ''}-severity ${lead}${typeLabel(inc.type)}${where}`,
      body: `Opened ${fmtDateTime(inc.open_time)}. ${inc.est_flow_m3h ? `Estimated extra flow ${inc.est_flow_m3h} m³/h. ` : ''}${inc.confirmed ? 'A second detector agrees.' : 'Only one detector has fired so far.'}${inc.sensors?.length ? ` Sensors most affected: ${inc.sensors.join(', ')}.` : ''}`,
    }
  }
  if (status.is_anomaly) return { tone: 'warn', title: 'Readings look unusual', body: 'The detector is above its alert level. An alert opens if this lasts one hour.' }
  return { tone: 'ok', title: 'Network operating normally', body: `Detector score ${status.score?.toFixed(2)} against an alert level of ${status.threshold?.toFixed(2)}.` }
}

export default function Hero({ status, health, source }) {
  const inc = status?.open_incident
  const h = headline(status, inc)
  const q = status?.quality
  const bad = q ? (q.frozen || 0) + (q.missing || 0) + (q.outlier || 0) : 0
  return (
    <section className={`hero tone-${h.tone}`} aria-live="polite">
      <div className="hero-main">
        <p className="hero-time">{status?.time ? `Latest reading ${fmtDateTime(status.time)}` : 'Waiting for the first reading'}</p>
        <h1>{h.title}</h1>
        {h.body && <p className="hero-body">{h.body}</p>}
        {source === 'synthetic' && <p className="hero-note">This is generated test data, not the real network.</p>}
        {!status?.time && (
          <p className="hero-body">Start the sensor simulator, for example <code>python simulator/replay.py --source {source} --steps 600 --interval 2</code>.</p>
        )}
      </div>
      <dl className="hero-stats">
        <div><dt>Network health</dt><dd>{health != null ? Math.round(health) : 'n/a'}<span> / 100</span></dd></div>
        <div><dt>Sensors with data problems</dt><dd>{q ? bad : 'n/a'}<span>{q ? ` of ${plural(Object.values(q).reduce((a, b) => a + b, 0), 'watched sensor')}` : ''}</span></dd></div>
      </dl>
    </section>
  )
}
