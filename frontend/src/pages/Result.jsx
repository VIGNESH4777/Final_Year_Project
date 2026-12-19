import { useEffect, useState } from 'react'
import { api } from '../api.js'
import { MODES, fmt, useCountUp } from '../hooks.js'

const STAGES = [
  ['convert', 'Converting PDF pages to images'],
  ['preprocess', 'Denoising, deskewing and binarising'],
  ['ocr', 'Recognising handwriting'],
  ['segment', 'Correcting spelling and splitting answers'],
  ['reference', 'Preparing reference answers'],
  ['score', 'Comparing meaning and scoring'],
  ['report', 'Writing the PDF report'],
]
const ENGINE = { crnn: 'the built-in handwriting model', trocr: 'Microsoft TrOCR', tesseract: 'Tesseract', 'pdf-text-layer': 'the PDF text layer' }
const tone = (p) => (p >= 70 ? 'var(--ok)' : p >= 40 ? 'var(--mid)' : 'var(--pen)')

function Progress({ ev }) {
  const idx = STAGES.findIndex(([k]) => k === ev.stage)
  return (
    <div className="wrap progress-wrap">
      <div>
        <h1 style={{ fontSize: 'var(--step-4)' }}>Marking {ev.student_name ? `${ev.student_name}'s` : 'the'} script</h1>
        <p className="muted" style={{ marginTop: 10 }}>{ev.filename}, {MODES[ev.mode].label} mode</p>
        <ol className="stages" aria-live="polite">
          {STAGES.map(([k, label], i) => {
            const state = ev.status === 'queued' ? '' : i < idx ? 'done' : i === idx ? 'current' : ''
            return (
              <li key={k} className={state}>
                <svg width="24" height="24" viewBox="0 0 24 24" aria-hidden="true">
                  <circle cx="12" cy="12" r="10" fill="none" stroke={state === 'done' ? 'var(--ink)' : 'var(--rule)'} strokeWidth="2" />
                  <path className="tick" d="M7 12.5l3.2 3.2L17 9" fill="none" stroke="var(--pen)" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
                <span>{label}</span>
              </li>
            )
          })}
        </ol>
        <div className="bigbar" role="progressbar" aria-valuenow={Math.round(ev.progress * 100)} aria-valuemin="0" aria-valuemax="100"><i style={{ width: `${Math.max(4, ev.progress * 100)}%` }} /></div>
        {ev.status === 'queued' && <p className="muted" style={{ marginTop: 12 }}>Waiting for the previous script to finish.</p>}
      </div>
      <div className="scan-frame" aria-hidden="true">
        {idx >= 2 ? <img src={api.pageUrl(ev.id, 1)} alt="" onError={(e) => { e.currentTarget.style.display = 'none' }} />
          : <div className="sheet" style={{ height: '100%', transform: 'none', boxShadow: 'none' }} />}
        <div className="scan-beam" />
      </div>
    </div>
  )
}

function highlight(text, words) {
  if (!text) return <em className="muted">No answer found for this question.</em>
  if (!words?.length) return text
  const re = new RegExp(`\\b(${words.map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|')})\\w*`, 'gi')
  const out = []; let last = 0, m
  while ((m = re.exec(text))) { out.push(text.slice(last, m.index), <mark key={m.index}>{m[0]}</mark>); last = m.index + m[0].length }
  out.push(text.slice(last))
  return out
}

function Question({ q, first }) {
  return (
    <details className="qr" open={first}>
      <summary>
        <span className="qn">Q{q.number}</span>
        <span><div className="qt">{q.question}</div><div className="qv" style={{ color: tone(q.percentage) }}>{q.verdict}</div></span>
        <span className="qbar" aria-hidden="true"><i style={{ width: `${q.percentage}%`, background: tone(q.percentage) }} /></span>
        <span className="qm" style={{ color: tone(q.percentage) }}>{fmt(q.marks)}<small style={{ fontSize: '1rem', color: 'var(--ink-3)' }}>/{q.max_marks}</small></span>
        <svg className="chev" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round"><path d="M6 9l6 6 6-6" /></svg>
      </summary>
      <div className="qr-body">
        <div>
          <h4>Recognised answer, with matched concepts highlighted</h4>
          <p className="handwritten-answer">{highlight(q.student_answer, q.matched_concepts)}</p>
        </div>
        <div className="two-col">
          <div>
            <h4>Key concepts covered</h4>
            <div className="chips">{q.matched_concepts.length ? q.matched_concepts.map((c) => <span className="chip-ok" key={c}>{c}</span>) : <span className="muted">None found</span>}</div>
          </div>
          <div>
            <h4>Key concepts missing</h4>
            <div className="chips">{q.missing_concepts.length ? q.missing_concepts.map((c) => <span className="chip-miss" key={c}>{c}</span>) : <span className="muted">None</span>}</div>
          </div>
        </div>
        <div><h4>Feedback</h4><p className="feedback">{q.feedback}</p></div>
        <div>
          <h4>Reference answer ({q.reference_source})</h4>
          <p className="muted" style={{ lineHeight: 1.6 }}>{q.reference_answer}</p>
        </div>
        <div className="kv">
          <span>Predicted grade <b>{Math.round(q.relevance * 100)}%</b></span>
          <span>BERT similarity <b>{q.similarity.toFixed(2)}</b></span>
          <span>Concept coverage <b>{Math.round(q.concept_coverage * 100)}%</b></span>
        </div>
      </div>
    </details>
  )
}

function Done({ ev, setEv }) {
  const r = ev.result
  const [tab, setTab] = useState('text')
  const [switching, setSwitching] = useState('')
  const total = useCountUp(r.total_marks)
  const pct = r.max_marks ? r.total_marks / r.max_marks : 0
  const C = 2 * Math.PI * 78
  const changeMode = async (m) => {
    if (m === ev.mode) return
    setSwitching(m)
    try { setEv(await api.setMode(ev.id, m)) } finally { setSwitching('') }
  }
  return (
    <div className="wrap">
      <div className="result-head">
        <div className="dial">
          <svg width="180" height="180" viewBox="0 0 180 180" aria-hidden="true">
            <circle className="track" cx="90" cy="90" r="78" fill="none" strokeWidth="12" />
            <circle className="val" cx="90" cy="90" r="78" fill="none" strokeWidth="12" strokeDasharray={C} strokeDashoffset={C * (1 - pct)} />
          </svg>
          <div className="center"><div><strong>{fmt(total)}</strong><span> / {r.max_marks}</span><br /><span>{r.percentage.toFixed(1)}%</span></div></div>
        </div>
        <div className="result-meta">
          <div style={{ display: 'flex', alignItems: 'center', gap: 20 }}>
            <h1>{ev.student_name || 'Student'}{ev.roll_number && <span className="muted" style={{ fontWeight: 500, fontSize: '0.55em' }}> {ev.roll_number}</span>}</h1>
            <span className="grade-stamp" key={r.grade + ev.mode} aria-label={`Grade ${r.grade}`} title={r.grade === "O" ? "Outstanding" : `Grade ${r.grade}`}>{r.grade}</span>
          </div>
          <p>{ev.exam_title || 'Answer script'}. {r.pages} page{r.pages > 1 ? 's' : ''} read with {ENGINE[r.ocr_engine] || r.ocr_engine} at {Math.round(r.ocr_confidence * 100)}% confidence.</p>
        </div>
        <div className="result-actions">
          <div className="segmented" role="group" aria-label="Evaluation mode">
            {Object.entries(MODES).map(([id, m]) => (
              <button key={id} aria-pressed={ev.mode === id} onClick={() => changeMode(id)} disabled={!!switching}>
                {switching === id ? 'Re-marking…' : m.label}
              </button>
            ))}
          </div>
          <a className="btn btn--ink" href={api.reportUrl(ev.id)}>Download PDF report</a>
        </div>
      </div>
      <p className="overall">{r.overall_feedback}</p>
      <div className="qresults">
        {r.questions.map((q, i) => <Question key={q.number} q={q} first={i === 0} />)}
      </div>
      <div className="tabs" role="tablist">
        {[['text', 'Recognised text'], ['pages', 'Scanned pages'], ['fixes', 'Spelling corrections']].map(([k, l]) => (
          <button key={k} role="tab" aria-selected={tab === k} onClick={() => setTab(k)}>{l}</button>
        ))}
      </div>
      <div className="tab-panel" role="tabpanel">
        {tab === 'text' && <div className="ocr-text">{r.ocr_text || 'No text recognised.'}</div>}
        {tab === 'pages' && (
          <div className="pages">
            {Array.from({ length: Math.min(r.pages, 6) }, (_, i) => <img key={i} src={api.pageUrl(ev.id, i + 1)} alt={`Cleaned page ${i + 1}`} />)}
          </div>
        )}
        {tab === 'fixes' && (r.spelling_fixes.length
          ? <div className="chips">{r.spelling_fixes.map(([a, b], i) => <span key={i} className="chip-ok" style={{ background: 'var(--rule-soft)', color: 'var(--ink)' }}><s style={{ color: 'var(--pen)' }}>{a}</s> {b}</span>)}</div>
          : <p className="muted">No corrections were needed.</p>)}
      </div>
    </div>
  )
}

export default function Result({ id }) {
  const [ev, setEv] = useState(null)
  const [err, setErr] = useState('')
  useEffect(() => {
    let stop = false, t
    const poll = async () => {
      try {
        const e = await api.evaluation(id)
        if (stop) return
        setEv(e)
        if (e.status === 'queued' || e.status === 'running') t = setTimeout(poll, 900)
      } catch (e) { setErr(e.message) }
    }
    poll()
    return () => { stop = true; clearTimeout(t) }
  }, [id])

  if (err) return <div className="wrap section"><p className="error">Could not load this evaluation: {err}</p></div>
  if (!ev) return <div className="wrap section"><p className="muted">Loading…</p></div>
  if (ev.status === 'failed') return (
    <div className="wrap section">
      <h1 style={{ fontSize: 'var(--step-4)' }}>This script could not be evaluated</h1>
      <p className="error" style={{ marginTop: 18 }}>{ev.error}</p>
      <a className="btn" style={{ marginTop: 24 }} href="#/evaluate">Try another script</a>
    </div>
  )
  if (ev.status !== 'done') return <Progress ev={ev} />
  return <Done ev={ev} setEv={setEv} />
}
