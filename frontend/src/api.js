import { useEffect, useRef, useState } from 'react'

const BASE = import.meta.env.VITE_API_URL || '/api'

export async function get(path, params = {}) {
  const clean = Object.entries(params).filter(([, v]) => v !== undefined && v !== null && v !== '')
  const qs = new URLSearchParams(clean).toString()
  const res = await fetch(`${BASE}${path}${qs ? `?${qs}` : ''}`)
  if (!res.ok) {
    const err = new Error(`${res.status}`)
    err.status = res.status
    throw err
  }
  return res.json()
}

/** Poll `fn` every `ms`. Returns { data, error }. data keeps its last value while a request fails. */
export function usePoll(fn, ms, deps = []) {
  const [state, setState] = useState({ data: null, error: null })
  const fnRef = useRef(fn)
  fnRef.current = fn
  useEffect(() => {
    let alive = true
    let timer
    const run = async () => {
      try {
        const data = await fnRef.current()
        if (alive) setState({ data, error: null })
      } catch (error) {
        if (alive) setState((s) => ({ data: s.data, error }))
      }
      if (alive) timer = setTimeout(run, ms)
    }
    run()
    return () => {
      alive = false
      clearTimeout(timer)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps)
  return state
}
