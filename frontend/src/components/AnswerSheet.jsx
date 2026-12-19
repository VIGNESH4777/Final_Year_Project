import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { prefersReducedMotion } from '../hooks.js'

// The hero: a handwritten answer is written, scanned, highlighted and marked in red pen.
const LINES = [
  [{ t: 'Overfitting happens when a model ' }],
  [{ t: 'learns the training data', hl: 1 }, { t: ' too well,' }],
  [{ t: 'including its ' }, { t: 'noise', hl: 2 }, { t: '. It performs poorly' }],
  [{ t: 'on ' }, { t: 'unseen test data', hl: 3 }, { t: '. We can reduce' }],
  [{ t: 'it using ' }, { t: 'dropout', hl: 4 }, { t: ' and ' }, { t: 'early stopping', hl: 5 }, { t: '.' }],
]
const PHASES = ['is-writing', 'is-scanning', 'is-marked']
const TIMES = [3600, 2400, 5200]

export default function AnswerSheet() {
  const [cycle, setCycle] = useState(0)
  const [phase, setPhase] = useState(prefersReducedMotion() ? 3 : 0)
  const ref = useRef(null)

  useLayoutEffect(() => {
    if (ref.current) ref.current.style.setProperty('--sheet-h', `${ref.current.offsetHeight}px`)
  })

  useEffect(() => {
    if (prefersReducedMotion()) return
    if (phase > 2) return
    const id = setTimeout(() => {
      if (phase === 2) { setCycle((c) => c + 1); setPhase(0) } else setPhase(phase + 1)
    }, TIMES[phase])
    return () => clearTimeout(id)
  }, [phase, cycle])

  const cls = phase >= 3 ? 'is-writing is-done is-marked' : PHASES.slice(0, phase + 1).join(' ')
  const tick = (n, d) => (
    <svg className="pen-overlay" style={{ left: 12, top: `calc(var(--line) * ${n} + 30px)`, width: 34, height: 30, position: 'absolute', '--d': d }} viewBox="0 0 34 30" aria-hidden="true">
      <path className="pen" style={{ '--len': 40, '--d': d }} d="M4 16 L13 25 L30 4" />
    </svg>
  )

  return (
    <figure style={{ margin: 0 }} aria-label="Animated example: a handwritten answer being read and marked">
      <div className={`sheet ${cls}`} ref={ref} key={cycle}>
        <div className="scan-beam" />
        <div className="sheet-head"><span>Roll no. 21AD001</span><span>Machine Learning, IA-II</span></div>
        {LINES.map((parts, i) => (
          <div className="sheet-line" key={i} style={{ '--i': i }}>
            {i === 0 && <span className="qmark">Q1.</span>}
            <span className="ink">
              {parts.map((p, j) => p.hl
                ? <span key={j} className="mark-hl" style={{ '--d': p.hl }}>{p.t}</span>
                : <span key={j}>{p.t}</span>)}
            </span>
          </div>
        ))}
        <div className="sheet-line" />
        {tick(2, 1)}
        {tick(4, 2)}
        {tick(5, 3)}
        <div className="score-scribble">
          4½<span style={{ fontSize: '1.3rem' }}>/5</span>
          <svg className="pen-overlay" style={{ left: -18, top: -16, width: 'calc(100% + 36px)', height: 'calc(100% + 30px)' }} viewBox="0 0 120 80" preserveAspectRatio="none" aria-hidden="true">
            <path className="pen" style={{ '--len': 330, '--d': 0 }} d="M60 6 C 100 4, 116 26, 112 44 C 108 66, 70 76, 40 72 C 12 68, 4 48, 10 30 C 16 14, 38 6, 66 9" />
          </svg>
        </div>
        <div className="margin-note" style={{ left: 82, top: 'calc(var(--line) * 6 + 32px)' }}>+ regularisation would make it complete</div>
      </div>
      <figcaption className="sheet-caption">
        <span className={phase === 0 || phase === 3 ? 'on' : ''}>Handwriting recognised</span>
        <span className={phase === 1 || phase === 3 ? 'on' : ''}>Meaning compared with the reference</span>
        <span className={phase >= 2 ? 'on' : ''}>Marked with feedback</span>
      </figcaption>
    </figure>
  )
}
