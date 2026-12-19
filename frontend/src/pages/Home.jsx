import { useEffect, useState } from 'react'
import { go } from '../App.jsx'
import { api } from '../api.js'
import AnswerSheet from '../components/AnswerSheet.jsx'
import { MODES, applyMode, fmt, useInView } from '../hooks.js'

const STAGES = [
  ['Upload', 'The teacher uploads a scanned or photographed script as a PDF and picks a grading mode.', 'PyMuPDF'],
  ['Clean the page', 'Pages are denoised, deskewed and binarised; printed ruling is removed.', 'OpenCV'],
  ['Read the handwriting', 'Each line is recognised by a CRNN trained for this project, or TrOCR when available.', 'PyTorch CRNN-CTC'],
  ['Split into answers', 'Spelling is corrected against the exam vocabulary and text is split at Q1, Q2 … markers.', 'Domain spell-check'],
  ['Compare meaning', 'BERT embeddings of the answer and the reference are compared sentence by sentence.', 'MiniLM (Sentence-BERT)'],
  ['Mark and report', 'A trained model predicts the grade; the chosen mode turns it into marks and a PDF report.', 'Ensemble + ReportLab'],
]

const DEMO_ANSWERS = [
  { label: 'Complete answer', rel: 0.93, cov: 0.8,
    text: 'Overfitting is when the model memorises training data with its noise, so accuracy on new data drops. Dropout, regularisation and early stopping reduce it.' },
  { label: 'Partly right', rel: 0.62, cov: 0.4,
    text: 'Overfitting means good training accuracy but bad test accuracy. We can use more data.' },
  { label: 'Off the mark', rel: 0.28, cov: 0.1,
    text: 'Overfitting is when the model is too small to learn the data.' },
]

function Pipeline() {
  const [ref, inView] = useInView({ threshold: 0.3 })
  return (
    <section className="section" id="how">
      <div className="wrap">
        <div className="section-head">
          <h2>From scanned page to marked report</h2>
          <p>Six steps run automatically in about ten seconds per script on an ordinary laptop, with no GPU.</p>
        </div>
        <ol ref={ref} className={`pipeline ${inView ? 'in-view' : ''}`} style={{ listStyle: 'none', padding: 0, margin: 0 }}>
          {STAGES.map(([title, text, tech], i) => (
            <li className="stage" key={title} style={{ '--i': i }}>
              <div className="stage-dot">{i + 1}</div>
              <h3>{title}</h3>
              <p>{text}</p>
              <code>{tech}</code>
            </li>
          ))}
        </ol>
      </div>
    </section>
  )
}

function ModesDemo() {
  const [pick, setPick] = useState(0)
  const a = DEMO_ANSWERS[pick]
  return (
    <section className="section band" id="modes">
      <div className="wrap">
        <div className="section-head">
          <h2>One answer, three examiners</h2>
          <p>The model estimates how close an answer is to the reference. The mode decides how that estimate becomes marks, so the same script can be graded leniently for a class test or rigorously for a final exam.</p>
        </div>
        <div className="modes-layout">
          <div>
            <div className="answer-picker" role="group" aria-label="Choose a sample answer">
              {DEMO_ANSWERS.map((d, i) => (
                <button key={d.label} className="chip" aria-pressed={pick === i} onClick={() => setPick(i)}>{d.label}</button>
              ))}
            </div>
            <div className="mini-sheet sheet">
              <p className="q">Q1. What is overfitting and how can it be reduced? (5 marks)</p>
              <p className="ans" key={pick}>{a.text}</p>
            </div>
            <p className="relevance-readout">Predicted closeness to the reference: <strong>{Math.round(a.rel * 100)}%</strong>, key concepts covered: <strong>{Math.round(a.cov * 100)}%</strong></p>
          </div>
          <div className="examiners">
            {Object.entries(MODES).map(([id, m]) => {
              const marks = applyMode(a.rel, a.cov, 5, id)
              return (
                <div className="examiner" key={id}>
                  <h3>{m.label}</h3>
                  <p>{m.blurb}</p>
                  <div className="marks" aria-label={`${marks} out of 5`}>{fmt(marks)}</div>
                  <div className="bar"><i style={{ transform: `scaleX(${marks / 5})` }} /></div>
                </div>
              )
            })}
          </div>
        </div>
      </div>
    </section>
  )
}

function Metrics() {
  const [m, setM] = useState(null)
  const [ref, inView] = useInView({ threshold: 0.2 })
  useEffect(() => { api.metrics().then(setM).catch(() => setM({})) }, [])
  const s = m?.scoring, o = m?.ocr
  const best = s ? (s.models.ensemble?.clean || s.models[s.best_model].clean) : null
  const pct = (x) => (x == null ? '–' : `${Math.round(x * 100)}%`)
  const rows = s ? Object.entries(s.models)
    .map(([k, v]) => [k, v.clean.pearson])
    .sort((x, y) => y[1] - x[1]) : []
  const names = { ensemble: 'Ensemble (final)', finetuned_minilm: 'Fine-tuned BERT', random_forest: 'Random forest on features',
    hist_gradient_boosting: 'Gradient boosting', mlp: 'Neural network (MLP)', ridge: 'Ridge regression', baseline_cosine_only: 'Plain cosine similarity' }
  return (
    <section className="section" id="accuracy" ref={ref}>
      <div className={`wrap ${inView ? 'in-view' : ''}`}>
        <div className="section-head">
          <h2>How well it agrees with human examiners</h2>
          <p>Measured on 3,088 real graded student answers from two public datasets, always on questions the model never saw during training.</p>
        </div>
        {!m ? <p className="muted">Loading results…</p> : !s ? <p className="muted">Run the training scripts in <code>ml/</code> to see model results here.</p> : (
          <>
            <div className="metrics-grid">
              <div className="metric"><div className="value">{pct(best.within_1_mark_of_5)}</div><div className="label">Within one mark</div><p className="note">of the human grade on a 5-mark question.</p></div>
              <div className="metric"><div className="value">{pct(best.band_accuracy)}</div><div className="label">Same grade band</div><p className="note">Incorrect, partial or correct, as the human decided.</p></div>
              <div className="metric"><div className="value">{best.pearson.toFixed(2)}</div><div className="label">Correlation</div><p className="note">Pearson r between predicted and human scores.</p></div>
              <div className="metric"><div className="value">{o ? pct(1 - o.test_unseen_writers.cer) : '–'}</div><div className="label">Characters read correctly</div><p className="note">by the handwriting model on writing styles it never trained on.</p></div>
            </div>
            <div className="compare">
              <div>
                <h3>Scoring models compared</h3>
                <div className="hbars">
                  {rows.map(([k, v], i) => (
                    <div className={`hbar ${i === 0 ? 'best' : ''}`} key={k}>
                      <span>{names[k] || k}</span>
                      <div className="track"><div className="fill" style={{ '--v': Math.max(0, v) }} /></div>
                      <span className="num">{v.toFixed(2)}</span>
                    </div>
                  ))}
                </div>
                <p className="fine">Pearson correlation with human grades, 5-fold cross-validation grouped by question. Training on pairs with simulated OCR errors keeps scores stable when recognition is imperfect.</p>
              </div>
              <div>
                <h3>Handwriting recognition</h3>
                {o ? (
                  <div className="hbars">
                    {[['Seen writing styles', o.validation_seen_writers], ['Unseen writing styles', o.test_unseen_writers]].map(([lbl, r]) => (
                      <div key={lbl} style={{ display: 'grid', gap: 10 }}>
                        <div className="hbar"><span>{lbl}, characters</span><div className="track"><div className="fill" style={{ '--v': 1 - r.cer }} /></div><span className="num">{pct(1 - r.cer)}</span></div>
                        <div className="hbar"><span>{lbl}, words</span><div className="track"><div className="fill" style={{ '--v': 1 - r.wer }} /></div><span className="num">{pct(1 - r.wer)}</span></div>
                      </div>
                    ))}
                  </div>
                ) : <p className="muted">OCR model results appear after training.</p>}
                <p className="fine">CRNN with CTC decoding, trained on 100,000 synthetic handwritten lines in 50 handwriting styles with scanner-style distortions; tested on 8 styles held out entirely. Microsoft TrOCR can be selected per script for untidy real handwriting.</p>
              </div>
            </div>
          </>
        )}
      </div>
    </section>
  )
}

function Stack() {
  const items = [
    ['Handwriting recognition', 'CRNN-CTC (PyTorch), TrOCR, Tesseract'], ['Language model', 'MiniLM Sentence-BERT, fine-tuned'],
    ['Scoring', 'scikit-learn ensemble, ONNX Runtime'], ['Image processing', 'OpenCV, PyMuPDF, Pillow'],
    ['Reference answers', 'Teacher, Wikipedia API, web scraping'], ['Backend', 'FastAPI, SQLAlchemy, SQLite'],
    ['Reports', 'ReportLab PDF'], ['Website', 'React, Vite, CSS'],
  ]
  return (
    <section className="section" style={{ paddingTop: 0 }}>
      <div className="wrap">
        <div className="section-head"><h2>Built with</h2></div>
        <dl className="stack">
          {items.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}
        </dl>
      </div>
    </section>
  )
}

export default function Home() {
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const demo = async () => {
    setBusy(true); setErr('')
    try { const r = await api.demo('moderate'); go(`/result/${r.id}`) } catch (e) { setErr(e.message); setBusy(false) }
  }
  return (
    <>
      <section className="hero">
        <div className="wrap hero-grid">
          <div>
            <h1>Handwritten answer scripts, marked in seconds.</h1>
            <p className="lede">Upload a scanned script. Scriptwise reads the handwriting, compares each answer's meaning with the reference answer, and returns question-wise marks, feedback and a PDF report.</p>
            <div className="hero-actions">
              <a className="btn btn--ink" href="#/evaluate">Evaluate a script</a>
              <button className="btn" onClick={demo} disabled={busy}>{busy && <span className="spin" />}Mark the sample script</button>
            </div>
            {err && <p className="error" style={{ marginTop: 16 }}>Could not start the sample: {err}. Is the backend running?</p>}
            <p className="hero-note">Scores support the examiner rather than replace them: every mark comes with the recognised text and the reasons behind it.</p>
          </div>
          <AnswerSheet />
        </div>
      </section>
      <Pipeline />
      <ModesDemo />
      <Metrics />
      <Stack />
    </>
  )
}
