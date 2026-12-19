import { useEffect, useState } from 'react'
import Home from './pages/Home.jsx'
import Evaluate from './pages/Evaluate.jsx'
import History from './pages/History.jsx'
import Result from './pages/Result.jsx'
import { api } from './api.js'

// Tiny hash router: #/  #/evaluate  #/history  #/result/<id>
function useRoute() {
  const get = () => window.location.hash.replace(/^#/, '') || '/'
  const [route, setRoute] = useState(get)
  useEffect(() => {
    const on = () => { setRoute(get()); window.scrollTo({ top: 0 }) }
    window.addEventListener('hashchange', on)
    return () => window.removeEventListener('hashchange', on)
  }, [])
  return route
}

export const go = (path) => { window.location.hash = path }

function Nav({ route }) {
  const [scrolled, setScrolled] = useState(false)
  useEffect(() => {
    const on = () => setScrolled(window.scrollY > 12)
    window.addEventListener('scroll', on, { passive: true })
    return () => window.removeEventListener('scroll', on)
  }, [])
  const link = (href, label) => (
    <a href={`#${href}`} className={`nav-link ${route === href || (href !== '/' && route.startsWith(href)) ? 'is-active' : ''}`}>
      {label}
    </a>
  )
  return (
    <header className={`nav ${scrolled ? 'nav--scrolled' : ''}`}>
      <a href="#/" className="brand" aria-label="Scriptwise home">
        <svg viewBox="0 0 32 32" width="30" height="30" aria-hidden="true">
          <rect width="32" height="32" rx="8" fill="var(--ink)" />
          <path d="M7 11h18M7 16h18M7 21h10" stroke="var(--rule)" strokeWidth="1.8" strokeLinecap="round" />
          <path className="brand-tick" d="M18 22l3 3.5 6-9" fill="none" stroke="var(--pen)" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
        <span>Scriptwise</span>
      </a>
      <nav className="nav-links">
        {link('/', 'Overview')}
        {link('/evaluate', 'Evaluate a script')}
        {link('/history', 'Results')}
      </nav>
      <a className="btn btn--ink btn--small nav-cta" href="#/evaluate">Start evaluating</a>
    </header>
  )
}

export default function App() {
  const route = useRoute()
  const [offline, setOffline] = useState(false)
  useEffect(() => { api.health().catch(() => setOffline(true)) }, [])
  let page
  if (route.startsWith('/result/')) page = <Result id={route.split('/')[2]} />
  else if (route === '/evaluate') page = <Evaluate />
  else if (route === '/history') page = <History />
  else page = <Home />
  return (
    <>
      <a className="skip" href="#main">Skip to content</a>
      <Nav route={route} />
      {offline && (
        <p className="offline-note" role="status">
          You are viewing the website without its server. Browsing works; to evaluate scripts, run the backend
          (<code>uvicorn app.main:app</code>) and open this site from it.
        </p>
      )}
      <main id="main" key={route}>{page}</main>
      <footer className="footer">
        <div className="footer-inner">
          <div>
            <strong>Intelligent Handwritten Answer Script Evaluation System</strong>
            <p>Final year project, Department of Computer Science and Engineering, 2026–27.</p>
          </div>
          <div className="footer-team">
            <p>Team Hackstreak: Thilak S, Udaya Kumar G K, Vishaal S, Vignesh D S</p>
            <p>Mentor: Satheesh Leo</p>
          </div>
        </div>
      </footer>
    </>
  )
}
