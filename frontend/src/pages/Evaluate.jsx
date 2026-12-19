import { useState } from 'react'
import { go } from '../App.jsx'
import { SAMPLE_EXAM, api } from '../api.js'
import { MODES } from '../hooks.js'

const blank = (n) => ({ number: n, question: '', max_marks: 5, reference_answer: '', reference_source: 'teacher', _src: '' })

function QuestionCard({ q, onChange, onRemove, canRemove }) {
  const [loading, setLoading] = useState('')
  const [err, setErr] = useState('')
  const fetchRef = async (source) => {
    if (q.question.trim().length < 5) { setErr('Write the question first, then fetch a reference.'); return }
    setLoading(source); setErr('')
    try {
      const r = await api.fetchReference(q.question, source)
      onChange({ ...q, reference_answer: r.text, reference_source: 'teacher', _src: `${source === 'api' ? 'Wikipedia API' : 'Web search'}: ${r.title || r.url}` })
    } catch (e) { setErr(e.message) } finally { setLoading('') }
  }
  const id = `q${q.number}`
  return (
    <div className="qcard">
      <div className="qcard-head">
        <span className="qnum" aria-hidden="true">Q{q.number}</span>
        <div className="field">
          <label htmlFor={`${id}-text`}>Question {q.number}</label>
          <input id={`${id}-text`} className="input" value={q.question} placeholder="e.g. Explain the backpropagation algorithm."
            onChange={(e) => onChange({ ...q, question: e.target.value })} />
        </div>
        <div className="field">
          <label htmlFor={`${id}-marks`}>Marks</label>
          <input id={`${id}-marks`} className="input" type="number" min="0.5" max="100" step="0.5" value={q.max_marks}
            onChange={(e) => onChange({ ...q, max_marks: Number(e.target.value) })} />
        </div>
        <button className="icon-btn" onClick={onRemove} disabled={!canRemove} aria-label={`Remove question ${q.number}`} title="Remove question">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round"><path d="M6 6l12 12M18 6L6 18" /></svg>
        </button>
      </div>
      <div className="field">
        <label htmlFor={`${id}-ref`}>Reference answer</label>
        <textarea id={`${id}-ref`} className="textarea" value={q.reference_answer}
          placeholder="Type the model answer, or fetch one below. Left empty, a reference is fetched automatically during evaluation."
          onChange={(e) => onChange({ ...q, reference_answer: e.target.value, _src: '' })} />
      </div>
      <div className="ref-tools">
        <button className="link-btn" onClick={() => fetchRef('api')} disabled={!!loading}>{loading === 'api' ? 'Fetching…' : 'Fetch from Wikipedia API'}</button>
        <button className="link-btn" onClick={() => fetchRef('scrape')} disabled={!!loading}>{loading === 'scrape' ? 'Searching the web…' : 'Fetch by web search'}</button>
        {q._src && <span className="src">Source: {q._src}. Review it before evaluating.</span>}
      </div>
      {err && <p className="error">{err}</p>}
    </div>
  )
}

export default function Evaluate() {
  const [title, setTitle] = useState('')
  const [questions, setQuestions] = useState([blank(1)])
  const [file, setFile] = useState(null)
  const [over, setOver] = useState(false)
  const [mode, setMode] = useState('moderate')
  const [engine, setEngine] = useState('auto')
  const [student, setStudent] = useState('')
  const [roll, setRoll] = useState('')
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')

  const loadSample = () => {
    setTitle(SAMPLE_EXAM.title)
    setQuestions(SAMPLE_EXAM.questions.map((q) => ({ ...q, _src: '' })))
  }
  const update = (i, q) => setQuestions(questions.map((x, j) => (j === i ? q : x)))
  const remove = (i) => setQuestions(questions.filter((_, j) => j !== i).map((q, j) => ({ ...q, number: j + 1 })))
  const pickFile = (f) => {
    if (!f) return
    if (!/\.(pdf|png|jpe?g)$/i.test(f.name)) { setErr('Choose a PDF, PNG or JPG file.'); return }
    setErr(''); setFile(f)
  }
  const totalMarks = questions.reduce((s, q) => s + (Number(q.max_marks) || 0), 0)
  const ready = file && questions.every((q) => q.question.trim().length >= 3)

  const submit = async () => {
    setBusy(true); setErr('')
    try {
      const form = new FormData()
      form.append('file', file)
      form.append('mode', mode)
      form.append('student_name', student)
      form.append('roll_number', roll)
      form.append('ocr_engine', engine)
      const qs = questions.map(({ _src, ...q }) => ({ ...q, reference_source: q.reference_answer.trim() ? 'teacher' : 'auto' }))
      if (title.trim()) {
        const exam = await api.createExam({ title, subject: '', questions: qs })
        form.append('exam_id', exam.id)
      } else form.append('questions', JSON.stringify(qs))
      const r = await api.evaluate(form)
      go(`/result/${r.id}`)
    } catch (e) { setErr(e.message); setBusy(false) }
  }

  return (
    <div className="wrap">
      <div className="page-head">
        <h1 style={{ fontSize: 'var(--step-4)' }}>Evaluate an answer script</h1>
        <p>Set up the questions once, upload the student's script and choose how strictly to mark.</p>
      </div>
      <div className="eval-layout">
        <div>
          <section className="panel" aria-labelledby="p1">
            <div className="panel-title"><span className="n">1</span><h2 id="p1" style={{ fontSize: 'var(--step-2)' }}>Questions and reference answers</h2></div>
            <p className="panel-sub">Number the questions as students number them in the script (Q1, Q2 …).</p>
            <div className="field">
              <label htmlFor="title">Exam title (optional, saves the paper for reuse)</label>
              <input id="title" className="input" value={title} onChange={(e) => setTitle(e.target.value)} placeholder="e.g. Machine Learning – Internal Assessment II" />
            </div>
            {questions.map((q, i) => (
              <QuestionCard key={i} q={q} onChange={(x) => update(i, x)} onRemove={() => remove(i)} canRemove={questions.length > 1} />
            ))}
            <div className="toolbar">
              <button className="btn btn--small" onClick={() => setQuestions([...questions, blank(questions.length + 1)])}>Add question</button>
              <button className="btn btn--small btn--ghost" onClick={loadSample}>Load the sample exam</button>
            </div>
          </section>

          <section className="panel" aria-labelledby="p2">
            <div className="panel-title"><span className="n">2</span><h2 id="p2" style={{ fontSize: 'var(--step-2)' }}>Answer script</h2></div>
            <p className="panel-sub">A scanned or photographed PDF works best: 200 dpi or more, one side per page.</p>
            <label className={`drop ${over ? 'is-over' : ''}`}
              onDragOver={(e) => { e.preventDefault(); setOver(true) }} onDragLeave={() => setOver(false)}
              onDrop={(e) => { e.preventDefault(); setOver(false); pickFile(e.dataTransfer.files[0]) }}>
              <input type="file" accept=".pdf,.png,.jpg,.jpeg" onChange={(e) => pickFile(e.target.files[0])} aria-label="Upload answer script" />
              <svg width="46" height="46" viewBox="0 0 48 48" fill="none" aria-hidden="true">
                <rect x="9" y="5" width="30" height="38" rx="3" stroke="var(--ink)" strokeWidth="2" fill="#fff" />
                <path d="M15 15h18M15 21h18M15 27h11" stroke="var(--rule)" strokeWidth="2" strokeLinecap="round" />
                <path d="M30 35l3.5 4L41 29" stroke="var(--pen)" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
              {file ? <span className="file-pill">{file.name} ({(file.size / 1024 / 1024).toFixed(1)} MB)</span>
                : <><strong>Drop the script here or click to choose</strong><span className="muted">PDF, PNG or JPG, up to 25 MB)</span></>}
            </label>
            <div className="row" style={{ marginTop: 18 }}>
              <div className="field" style={{ gridColumn: '1 / -1' }}>
                <label htmlFor="engine">Handwriting recognition</label>
                <select id="engine" className="input select" value={engine} onChange={(e) => setEngine(e.target.value)}>
                  <option value="auto">Built-in model (fast, works offline)</option>
                  <option value="trocr">Microsoft TrOCR (best for untidy writing, 1.3 GB download on first use)</option>
                  <option value="tesseract">Tesseract (neat, print-like writing)</option>
                </select>
              </div>
              <div className="field"><label htmlFor="sname">Student name</label><input id="sname" className="input" value={student} onChange={(e) => setStudent(e.target.value)} /></div>
              <div className="field"><label htmlFor="roll">Roll number</label><input id="roll" className="input" value={roll} onChange={(e) => setRoll(e.target.value)} /></div>
            </div>
          </section>

          <section className="panel" aria-labelledby="p3">
            <div className="panel-title"><span className="n">3</span><h2 id="p3" style={{ fontSize: 'var(--step-2)' }}>Evaluation mode</h2></div>
            <p className="panel-sub">You can switch modes on the result page without re-reading the script.</p>
            <div className="mode-options" role="radiogroup" aria-label="Evaluation mode">
              {Object.entries(MODES).map(([id, m], k) => (
                <label className="mode-opt" key={id}>
                  <input type="radio" name="mode" value={id} checked={mode === id} onChange={() => setMode(id)} />
                  <span className="box">
                    <span className="gauge" aria-hidden="true">{[0, 1, 2].map((g) => <i key={g} className={g <= k ? 'on' : ''} />)}</span>
                    <strong>{m.label}</strong>
                    <span>{m.blurb}</span>
                  </span>
                </label>
              ))}
            </div>
          </section>
        </div>

        <aside className="aside">
          <div className="panel">
            <h3>Summary</h3>
            <ul className="summary-list" style={{ marginTop: 16 }}>
              <li><span>Questions</span><b>{questions.length}</b></li>
              <li><span>Total marks</span><b>{totalMarks}</b></li>
              <li><span>References typed</span><b>{questions.filter((q) => q.reference_answer.trim()).length} of {questions.length}</b></li>
              <li><span>Script</span><b>{file ? 'Ready' : 'Not chosen'}</b></li>
              <li><span>Mode</span><b>{MODES[mode].label}</b></li>
            </ul>
            <button className="btn btn--ink" style={{ width: '100%', marginTop: 22 }} disabled={!ready || busy} onClick={submit}>
              {busy && <span className="spin" />}Evaluate script
            </button>
            {!ready && <p className="muted" style={{ marginTop: 12, fontSize: '0.88rem' }}>Add at least one question and choose a script to continue.</p>}
            {err && <p className="error" style={{ marginTop: 12 }}>{err}</p>}
          </div>
        </aside>
      </div>
    </div>
  )
}
