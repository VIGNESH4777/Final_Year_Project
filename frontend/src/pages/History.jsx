import { useEffect, useState } from 'react'
import { go } from '../App.jsx'
import { api } from '../api.js'
import { MODES } from '../hooks.js'

export default function History() {
  const [rows, setRows] = useState(null)
  const [stats, setStats] = useState(null)
  const [err, setErr] = useState('')
  useEffect(() => {
    Promise.all([api.evaluations(), api.stats()]).then(([r, s]) => { setRows(r); setStats(s) }).catch((e) => setErr(e.message))
  }, [])
  return (
    <div className="wrap" style={{ paddingBottom: 96 }}>
      <div className="page-head">
        <h1 style={{ fontSize: 'var(--step-4)' }}>Results</h1>
        <p>Every evaluated script, newest first. Open one to review marks, switch modes or download its report.</p>
      </div>
      {err && <p className="error">Could not load results: {err}</p>}
      {stats && (
        <div className="stats-row">
          <div><strong>{stats.evaluations}</strong><span>scripts evaluated</span></div>
          <div><strong>{stats.average_percentage}%</strong><span>average score</span></div>
          <div><strong>{stats.exams}</strong><span>saved exams</span></div>
        </div>
      )}
      {rows && !rows.length && (
        <div className="empty">
          <h3>No scripts evaluated yet</h3>
          <p className="muted">Upload a script, or mark the bundled sample to see a full result.</p>
          <a className="btn btn--ink" href="#/evaluate">Evaluate a script</a>
        </div>
      )}
      {rows && rows.length > 0 && (
        <div className="table-wrap">
          <table className="table">
            <thead><tr><th>Student</th><th>Exam</th><th>Mode</th><th>Score</th><th>Grade</th><th>Status</th><th>Date</th></tr></thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.id} onClick={() => go(`/result/${r.id}`)} tabIndex={0} onKeyDown={(e) => e.key === 'Enter' && go(`/result/${r.id}`)}>
                  <td><b>{r.student_name || 'Unnamed'}</b><div className="muted" style={{ fontSize: '0.85rem' }}>{r.roll_number}</div></td>
                  <td>{r.exam_title || r.filename}</td>
                  <td>{MODES[r.mode]?.label}</td>
                  <td>{r.status === 'done' ? `${r.total_marks} / ${r.max_marks}` : '–'}</td>
                  <td className="hand" style={{ color: 'var(--pen)', fontSize: '1.2rem', fontWeight: 700 }}>{r.grade || ''}</td>
                  <td><span className={`status ${r.status}`}>{r.status === 'done' ? 'Marked' : r.status === 'failed' ? 'Failed' : 'In progress'}</span></td>
                  <td className="muted">{r.created_at ? new Date(r.created_at).toLocaleString() : ''}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}
