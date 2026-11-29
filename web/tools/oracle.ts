// The oracle of slice 1 (src/analyse/oracle.ts): a reference record (tools/record.py record) in its version 2 form,
// each shot with `why`, the stage that ended it in the run, from the run's own shots.json (its first reason, and the
// moved attempt's refusal where there was one). The cut list must be the run's.
//   node tools/oracle.ts <record.json> <shots.json> <out.json>
import { readFileSync, writeFileSync } from 'node:fs'

import { parse, stringify } from '../src/record/index.ts'

const [recordPath, shotsPath, outPath] = process.argv.slice(2)
if (!recordPath || !shotsPath || !outPath) throw new Error('usage: node tools/oracle.ts <record.json> <shots.json> <out.json>')

type RunShot = { frames: [number, number], mode: string, why: string[] }
const record = parse(readFileSync(recordPath, 'utf8'))
const run = (JSON.parse(readFileSync(shotsPath, 'utf8')) as { shots: RunShot[] }).shots

/** The reference's words for the stage that ended a shot (cli.choose's first reason, episode's for short and long). */
const whyOf = (s: RunShot) => {
  const w = s.why[0] ?? ''
  if (w.includes('passed through')) return 'long'
  if (w.includes('no track is followed over fewer than')) return 'short'
  if (w.startsWith('nothing moves: every pair matches')) return 'still'
  if (w.startsWith('no moving track can carry')) return 'stopped'
  if (w.startsWith('no moving track was found')) return 'none'
  if (w.startsWith('no moving track carries')) return 'under'
  if (w.startsWith('nothing moves faster than')) return 'slow'
  if (w.endsWith('over one moving track')) return 'layers first'
  if (w.endsWith('one moving image')) {
    if (s.mode === 'moved') return 'moved'
    const out = s.why.find((x) => x.startsWith('moved ruled out: '))
    if (!out) throw new Error(`a moved attempt with no reason: ${JSON.stringify(s)}`)
    return `refused: ${out.slice('moved ruled out: '.length)}`
  }
  throw new Error(`no stage for ${JSON.stringify(s.why)}`)
}

if (run.length !== record.shots.length) throw new Error(`${run.length} shots in the run, ${record.shots.length} in the record`)
const shots = record.shots.map((s, i) => {
  const r = run[i]!
  if (r.frames[0] !== s.frames[0] || r.frames[1] !== s.frames[1]) throw new Error(`shot ${i}: ${String(r.frames)} in the run, ${String(s.frames)} in the record`)
  const why = whyOf(r)
  if ((why === 'moved') !== (s.verdict === 'moved')) throw new Error(`shot ${i}: ${why} in the run, ${s.verdict} in the record`)
  return { ...s, why }
})
writeFileSync(outPath, stringify({ ...record, version: 2, shots }))
const counts = new Map<string, number>()
for (const s of shots) counts.set(s.why.split(':')[0]!, (counts.get(s.why.split(':')[0]!) ?? 0) + 1)
console.log(outPath, [...counts].map(([k, v]) => `${k} ${v}`).join(', '))
