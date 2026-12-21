import { useState } from 'react'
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

const RESULT_PARTS = [
  ['Marks for every question', 'Each answer gets its own mark out of the question\'s maximum, plus a total and an overall grade for the script.'],
  ['The text it read', 'The recognised answer is shown with the key concepts it matched highlighted, so the teacher can check what the system saw.'],
  ['Missing concepts', 'Ideas from the reference answer that the student left out are listed, which explains where the marks were lost.'],
  ['Written feedback', 'A short comment for each answer and one for the whole script, ready to share with the student.'],
  ['Reference answers', 'Type your own, or fetch one from Wikipedia or a web search. The source is shown next to every answer.'],
  ['Re-mark instantly', 'Switch between Easy, Moderate and Strict on the result page. The handwriting is not read again, so it takes a moment.'],
  ['PDF report', 'Download a report with question-wise marks, a chart and feedback for the student\'s file.'],
  ['Saved exams and history', 'Save a question paper once and reuse it for the whole class. Every marked script stays in the history.'],
]

function ResultParts() {
  return (
    <section className="section" id="results">
      <div className="wrap">
        <div className="section-head">
          <h2>What the teacher gets for every script</h2>
          <p>Every mark comes with the evidence behind it, so the teacher stays in control of the final grade.</p>
        </div>
        <div className="features">
          {RESULT_PARTS.map(([title, text]) => (
            <div className="feature" key={title}><h3>{title}</h3><p>{text}</p></div>
          ))}
        </div>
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
      <ResultParts />
    </>
  )
}
