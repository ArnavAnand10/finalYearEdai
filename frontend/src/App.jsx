import { useEffect, useState } from 'react'
import { get, usePoll } from './api.js'
import AlertList from './components/AlertList.jsx'
import Analytics from './components/Analytics.jsx'
import Evidence from './components/Evidence.jsx'
import Hero from './components/Hero.jsx'
import NetworkMap from './components/NetworkMap.jsx'
import ScoreTimeline from './components/ScoreTimeline.jsx'
import Sensors from './components/Sensors.jsx'

const SOURCES = [['real', 'Real data'], ['synthetic', 'Generated test data']]

export default function App() {
  const [source, setSource] = useState('real')
  const [chosen, setChosen] = useState(false)
  const [selectedSensor, setSelectedSensor] = useState(null)
  const [selectedIncident, setSelectedIncident] = useState(null)

  const { data: health, error: apiDown } = usePoll(() => get('/health'), 5000, [])
  // until the user picks a source, follow whichever one the simulator is feeding
  useEffect(() => {
    if (chosen || !health) return
    const keys = Object.keys(health.buffers || {})
    if (keys.length === 1 && keys[0] !== source) setSource(keys[0])
  }, [health, chosen, source])

  const status = usePoll(() => get('/latest-status', { source }), 3000, [source]).data
  const nh = usePoll(() => get('/network-health', { source }).catch(() => null), 3000, [source]).data
  const alerts = usePoll(() => get('/alerts', { source }), 4000, [source]).data
  const series = usePoll(() => get('/series', { source, hours: 48 }), 4000, [source]).data

  useEffect(() => { setSelectedIncident(null); setSelectedSensor(null) }, [source])
  const defaultIncident = alerts && alerts.length ? (alerts[0].incident_id ?? alerts[0].alert_id) : null
  const activeIncident = selectedIncident ?? defaultIncident

  return (
    <>
      <header className="topbar">
        <div className="brand">AquaWatch<span> water network monitoring</span></div>
        <div className="topbar-right">
          <div className="seg" role="radiogroup" aria-label="Data source">
            {SOURCES.map(([k, label]) => (
              <button key={k} type="button" role="radio" aria-checked={source === k} className={source === k ? 'on' : ''}
                onClick={() => { setSource(k); setChosen(true) }}>{label}</button>
            ))}
          </div>
          <span className={`api-state ${apiDown ? 'down' : 'up'}`}>{apiDown ? 'API not reachable' : 'API connected'}</span>
        </div>
      </header>
      {source === 'synthetic' && <div className="synthetic-banner" role="note">Showing generated test data. These readings are synthetic and are not from the real network.</div>}

      <main>
        <Hero status={status} health={nh?.network_health ?? status?.network_health} source={source} />

        <section className="band overview" aria-label="Network overview">
          <div className="overview-map">
            <h2 className="visually-hidden">Network map</h2>
            <NetworkMap source={source} selected={selectedSensor} onSelect={setSelectedSensor} />
          </div>
          <AlertList alerts={alerts} selectedId={activeIncident} onSelect={setSelectedIncident} />
        </section>

        <section className="band" aria-labelledby="score-h">
          <h2 id="score-h">Detector score, last 48 hours</h2>
          <ScoreTimeline series={series} alerts={alerts} />
        </section>

        <section className="band tint" aria-labelledby="ev-h">
          <h2 id="ev-h">Alert evidence</h2>
          <Evidence source={source} incidentId={activeIncident} />
        </section>

        <section className="band" aria-labelledby="sens-h">
          <h2 id="sens-h">Sensors</h2>
          <Sensors source={source} selected={selectedSensor} onSelect={setSelectedSensor} />
        </section>

        <section className="band tint" aria-labelledby="an-h">
          <h2 id="an-h">History and detector performance</h2>
          <Analytics source={source} />
        </section>
      </main>
      <footer className="foot">AquaWatch uses the BattLeDIM L-Town benchmark (CC-BY-4.0). Synthetic data is always labelled as such.</footer>
    </>
  )
}
