import { get, usePoll } from '../api.js'
import { plural, typeLabel } from '../util.js'

// Fixed benchmark results from the project's evaluation (data/results). Real and synthetic are kept apart on purpose.
const BENCH = [
  { label: 'Real BattLeDIM 2019', note: 'Never used for training. About 2 alerts a month.', rows: [['Real leaks found within 3 days', '8 of 19'], ['Alerts that matched a leak start', 'about 48%'], ['Median delay', '38 hours']], real: true },
  { label: 'Generated test data (synthetic)', note: 'Built on the 2018 network, so easier than real data.', rows: [['Events found', '96%'], ['Alerts that were real events', '77%'], ['Median delay', '6 hours']], real: false },
]

export default function Analytics({ source }) {
  const a = usePoll(() => get('/analytics', { source }), 5000, [source]).data
  const h = usePoll(() => get('/health'), 5000, []).data
  const types = a ? Object.entries(a.by_type).sort((x, y) => y[1] - x[1]) : []
  const maxN = Math.max(1, ...types.map(([, n]) => n))
  return (
    <div className="analytics">
      <div className="an-col">
        <h3>This run</h3>
        {!a ? <p className="empty">Waiting for data.</p> : (
          <>
            <dl className="facts">
              <div><dt>Incidents</dt><dd>{a.incidents}</dd></div>
              <div><dt>Confirmed by two detectors</dt><dd>{a.confirmed}</dd></div>
              <div><dt>Readings scored</dt><dd>{a.steps_scored}</dd></div>
              <div><dt>Estimated leak flow</dt><dd>{a.est_flow_total_m3h} m³/h</dd></div>
            </dl>
            {types.length > 0 && (
              <ul className="type-bars" aria-label="Incidents by type">
                {types.map(([t, n]) => (
                  <li key={t}><span className="tb-name">{typeLabel(t)}</span><span className="tb-track"><span style={{ width: `${(n / maxN) * 100}%` }} /></span><span className="tb-n">{n}</span></li>
                ))}
              </ul>
            )}
            {a.incidents === 0 && <p className="fine">No incidents in this run so far.</p>}
          </>
        )}
      </div>
      <div className="an-col">
        <h3>System</h3>
        {!h ? <p className="empty">Waiting for the API.</p> : (
          <dl className="facts">
            <div><dt>Processing time per reading</dt><dd>{h.avg_latency_ms != null ? `${h.avg_latency_ms} ms` : 'n/a'}</dd></div>
            <div><dt>Slowest reading</dt><dd>{h.max_latency_ms != null ? `${h.max_latency_ms} ms` : 'n/a'}</dd></div>
            <div><dt>Readings processed</dt><dd>{h.steps_processed}</dd></div>
            <div><dt>Database</dt><dd className="db">{h.database.startsWith('connected') ? 'Connected' : 'Not connected'}</dd></div>
          </dl>
        )}
        <p className="fine">{h ? plural(Object.keys(h.buffers).length, 'data source') + ' active.' : ''}</p>
      </div>
      <div className="an-col bench">
        <h3>How well the detector does</h3>
        {BENCH.map((b) => (
          <div key={b.label} className={`bench-block ${b.real ? 'is-real' : 'is-synth'}`}>
            <h4>{b.label}</h4>
            <p className="fine">{b.note}</p>
            <dl className="facts">{b.rows.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
          </div>
        ))}
        <p className="fine">About half of the real leaks barely show in the sensors, so real recall stays modest. Plain accuracy is not shown because almost every moment is normal.</p>
      </div>
    </div>
  )
}
