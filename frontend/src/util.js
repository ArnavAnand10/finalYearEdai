// Timestamps from the API are clock times without a reliable zone (the database returns +00:00, the live engine returns none).
// Treat the first 19 characters as UTC and always format in UTC so every view shows the same clock time as the data.
export function parseT(s) {
  if (!s) return NaN
  return Date.parse(String(s).slice(0, 19).replace(' ', 'T') + 'Z')
}

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
const two = (n) => String(n).padStart(2, '0')

export function fmtDateTime(s) {
  const t = typeof s === 'number' ? s : parseT(s)
  if (Number.isNaN(t)) return 'n/a'
  const d = new Date(t)
  return `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]} ${two(d.getUTCHours())}:${two(d.getUTCMinutes())}`
}

export function fmtClock(t) {
  const d = new Date(t)
  return `${two(d.getUTCHours())}:${two(d.getUTCMinutes())}`
}

export function fmtDay(t) {
  const d = new Date(t)
  return `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]}`
}

export const SEVERITY = {
  low: { color: '#6B8E9A', label: 'Low' },
  medium: { color: '#D99A00', label: 'Medium' },
  high: { color: '#D2552B', label: 'High' },
  critical: { color: '#9E1F2D', label: 'Critical' },
}

export const TYPE_LABEL = {
  leak: 'leak',
  burst: 'burst',
  high_consumption: 'high consumption',
  night_consumption: 'night-time consumption',
  sensor_fault: 'sensor fault',
  missing_data: 'missing data',
  unknown: 'unclassified anomaly',
}

export const typeLabel = (t) => TYPE_LABEL[t] || String(t || '').replace(/_/g, ' ')

const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16))
export function mix(a, b, t) {
  const A = hex(a)
  const B = hex(b)
  const k = Math.max(0, Math.min(1, t))
  return '#' + A.map((v, i) => Math.round(v + (B[i] - v) * k).toString(16).padStart(2, '0')).join('')
}

// deviation of a sensor from its normal level, in noise units: negative = pressure lower than normal
export function zColor(z) {
  if (z === null || z === undefined) return '#C4D0D3'
  if (z >= 0) return mix('#8FA7AE', '#2E8B6F', Math.min(z, 3) / 3 * 0.6)
  return mix('#8FA7AE', '#C0392B', Math.min(-z, 4) / 4)
}

export const plural = (n, one, many) => `${n} ${n === 1 ? one : many || one + 's'}`
