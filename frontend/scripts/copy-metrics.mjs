// Bundle the latest model metrics into the site so the accuracy section works without the API.
import { readFileSync, writeFileSync, existsSync } from 'node:fs'
const res = new URL('../../ml/results/', import.meta.url)
const out = {}
for (const [k, f] of [['scoring', 'scoring_metrics.json'], ['ocr', 'ocr_metrics.json']]) {
  const p = new URL(f, res)
  if (existsSync(p)) out[k] = JSON.parse(readFileSync(p, 'utf8'))
}
writeFileSync(new URL('../public/metrics.json', import.meta.url), JSON.stringify(out))
console.log('metrics.json:', Object.keys(out).join(', ') || 'none')
