import { useEffect, useRef, useState } from 'react'

/** Adds `in-view` once the element scrolls into view (used for drawn lines and bars). */
export function useInView(options = { threshold: 0.25 }) {
  const ref = useRef(null)
  const [inView, setInView] = useState(false)
  useEffect(() => {
    const el = ref.current
    if (!el) return
    const io = new IntersectionObserver(([e]) => {
      if (e.isIntersecting) { setInView(true); io.disconnect() }
    }, options)
    io.observe(el)
    return () => io.disconnect()
  }, [])
  return [ref, inView]
}

export const prefersReducedMotion = () =>
  typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches

/** Animated number that eases towards `value`. */
export function useCountUp(value, ms = 900) {
  const [shown, setShown] = useState(value)
  const from = useRef(value)
  useEffect(() => {
    if (prefersReducedMotion()) { setShown(value); return }
    const start = performance.now(), a = from.current
    let raf
    const tick = (t) => {
      const k = Math.min(1, (t - start) / ms), e = 1 - Math.pow(1 - k, 3)
      setShown(a + (value - a) * e)
      if (k < 1) raf = requestAnimationFrame(tick); else from.current = value
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [value])
  return shown
}

// Mirror of backend/app/core/scoring.py apply_mode, for the interactive demo.
export const MODES = {
  easy: { gamma: 0.7, floor: 0.12, full_at: 0.8, penalty: 0.0, rounding: 'up', label: 'Easy', blurb: 'Generous partial credit' },
  moderate: { gamma: 1.0, floor: 0.2, full_at: 0.9, penalty: 0.1, rounding: 'nearest', label: 'Moderate', blurb: 'Tracks the predicted human grade' },
  strict: { gamma: 1.45, floor: 0.32, full_at: 0.96, penalty: 0.3, rounding: 'down', label: 'Strict', blurb: 'Missing concepts cost marks' },
}

export function applyMode(rel, coverage, max, mode) {
  const m = MODES[mode]
  if (rel < m.floor) return 0
  let frac = Math.pow(Math.min(1, (rel - m.floor) / (m.full_at - m.floor)), m.gamma)
  frac *= (1 - m.penalty) + m.penalty * Math.min(1, coverage / 0.7)
  const step = max >= 2 ? 0.5 : 0.25
  const r = frac * max / step
  const f = m.rounding === 'up' ? Math.ceil(r - 1e-9) : m.rounding === 'down' ? Math.floor(r) : Math.round(r)
  return Math.min(max, f * step)
}

export const fmt = (n) => (Math.round(n * 2) / 2).toString()
