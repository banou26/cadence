// The oracle of slice 1 (src/analyse/oracle.ts): a reference record (tools/record.py record) in its version 2 form,
// each shot with `why`, the stage that ended it in the run, from the run's own shots.json (its first reason, and the
// moved attempt's refusal where there was one). The cut list must be the run's.
//   node tools/oracle.ts <record.json> <shots.json> <out.json>
import type { RunShot } from '../src/analyse/oracle.ts'

import { readFileSync, writeFileSync } from 'node:fs'

import { whyOf } from '../src/analyse/oracle.ts'
import { parse, stringify } from '../src/record/index.ts'

const [recordPath, shotsPath, outPath] = process.argv.slice(2)
if (!recordPath || !shotsPath || !outPath) throw new Error('usage: node tools/oracle.ts <record.json> <shots.json> <out.json>')

const record = parse(readFileSync(recordPath, 'utf8'))
const run = (JSON.parse(readFileSync(shotsPath, 'utf8')) as { shots: RunShot[] }).shots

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
