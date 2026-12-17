import { fmtDateTime, SEVERITY, typeLabel } from '../util.js'

export default function AlertList({ alerts, selectedId, onSelect }) {
  const rows = alerts || []
  return (
    <section className="alerts" aria-labelledby="alerts-h">
      <h2 id="alerts-h">Alerts</h2>
      {rows.length === 0 ? (
        <p className="empty">No alerts yet. An alert opens when the detector stays above its alert level for one hour.</p>
      ) : (
        <ul className="alert-list">
          {rows.map((a) => {
            const id = a.incident_id ?? a.alert_id
            const sev = SEVERITY[a.severity] || SEVERITY.low
            return (
              <li key={a.alert_id ?? id}>
                <button type="button" className={`alert-row ${selectedId === id ? 'is-selected' : ''}`} onClick={() => onSelect(id)}
                  style={{ '--sev': sev.color }}>
                  <span className="alert-title">{sev.label}-severity {typeLabel(a.anomaly_type)}{a.zone ? `, ${a.zone}` : ''}</span>
                  <span className="alert-meta">
                    {fmtDateTime(a.created_at)}
                    {a.status === 'open' ? ' · still open' : ' · closed'}
                    {a.tier === 'confirmed' ? ' · two detectors agree' : ' · one detector'}
                  </span>
                </button>
              </li>
            )
          })}
        </ul>
      )}
    </section>
  )
}
