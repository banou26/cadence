// pin1: two folders of records of tools/stages-shots.ts, shot by shot: each side's adapter (read before any result),
// its decoder, the first stage whose SHA-256 differs and how (the path of the first value apart, and for numbers how
// far apart), and each side's decision, share and plan as the library's ordinary messages give them.
//
// usage: node tools/stages-compare.ts <records A> <records B> [--require <stage>,...] [--tsv <file>] [--stages]
// --require: exit 1 when a named stage differs on any shot, is on one side only, a side has no stage at all, a shot
//   is missing on a side or a record failed (the later steps' gate). A stage neither side ran agrees. A name takes
//   every run of that stage (`seeds.fft` also `seeds.fft#2`). `@decision` (converted and reason), `@share` (the
//   independent share) and `@plan` (the outputs and the held ones) are those of the ordinary messages, so a build
//   without the tap can be held to them; a side with no decision for the shot fails them.
// --stages: every stage of every shot, = where both sides agree.
// A DIAGNOSTIC stage (`tracks.asked`: the tracks' calls as the card was asked them, grouped by its measured time, so not
// a function of the shot) is listed with --stages but never the first stage apart, and refused by --require.
import { readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { REF } from '../src/link/chains.ts'

export type Stage = { seq: number, stage: string, hash: string, text: string }
/** What tools/stages-compare.ts reads of a record of tools/stages-shots.ts. */
export type ShotRecord = {
  job: { id: string, [more: string]: unknown }
  adapter?: { asked?: string, info?: Record<string, unknown> } | null
  pageAdapter?: Record<string, unknown> | null
  ready?: { decoder?: string } | null
  decision?: { converted: boolean, reason: string, independentPercent?: number, [more: string]: unknown } | null
  shot?: { outputs: number, held: number, heldOutputs: number[], [more: string]: unknown } | null
  stages?: Stage[]
  error?: string
}

/** The stages that are not a function of the shot (src/stages.ts tapTrackOps): never a gate, never the first apart. */
export const DIAGNOSTIC = new Set(['tracks.asked'])

/** The shot's stages in order, keyed by name and, from its second run on, `name#k`. */
export const stagesOf = (r: ShotRecord) => {
  const seen = new Map<string, number>()
  return [...(r.stages ?? [])].sort((a, b) => a.seq - b.seq).map((s) => {
    const k = (seen.get(s.stage) ?? 0) + 1
    seen.set(s.stage, k)
    return { key: k === 1 ? s.stage : `${s.stage}#${k}`, name: s.stage, hash: s.hash, text: s.text }
  })
}

type Named = ReturnType<typeof stagesOf>[number]
type Follow = { p0: number, k0: number, kept: boolean, chain: { picks: unknown }, steps: { step: number }[] }
/** What a build may measure less of than another, since no verdict reads it: a dropped follow may end sooner each way, but
 * goes the same way until then, and whether a chain too weak to be solved is rigid counts for nothing. */
const LESS: Record<string, (x: never, y: never) => unknown> = {
  chains: (x: { follows: Follow[] }, y: { follows: Follow[] }) => ({ ...x, follows: x.follows.map((f, i) => {
    const other = y.follows[i]
    if (f.kept || !other || other.kept) return f
    const steps = [-1, 1].map((way) => {
      const of = ({ steps }: Follow) => steps.filter((s) => s.step === way)
      return of(f).slice(0, of(other).length)
    })
    return { p0: f.p0, k0: f.k0, picks: f.chain.picks, steps }
  }) }),
  rigid: (x: { support: number }[]) => x.map((c) => (c.support < REF.WEAK ? { support: c.support } : c)),
}
/** Two texts of a stage, as far as both have to say the same. */
const bothOf = (a: Named, b: Named): [string, string] => {
  const of = LESS[a.name]
  if (!of) return [a.text, b.text]
  const x = JSON.parse(a.text) as never, y = JSON.parse(b.text) as never
  return [JSON.stringify(of(x, y)), JSON.stringify(of(y, x))]
}
const agree = (a: Named, b: Named) => {
  if (a.hash === b.hash) return true
  const [x, y] = bothOf(a, b)
  return a.name in LESS && x === y
}

const short = (x: unknown) => {
  const t = JSON.stringify(x)
  return t.length <= 80 ? t : t.slice(0, 77) + '...'
}

/** Where two JSON values part: `path` and `text` of the first value apart (in key order), `apart` how far when both
 * are numbers; `shape` the first place where they part in shape; over all numbers, how many differ and the largest
 * distance. */
export const firstDifference = (a: unknown, b: unknown) => {
  const d = { path: undefined as string | undefined, text: undefined as string | undefined, apart: undefined as number | undefined, shape: undefined as string | undefined, numbers: 0, differ: 0, largest: undefined as { path: string, apart: number } | undefined }
  const walk = (x: unknown, y: unknown, path: string) => {
    if (typeof x === 'number' && typeof y === 'number') {
      d.numbers++
      if (Object.is(x, y)) return
      d.differ++
      const apart = Math.abs(x - y)
      if (d.path === undefined) { d.path = path; d.text = `${path}: ${x} against ${y} (apart ${apart})`; d.apart = apart }
      if (!d.largest || apart > d.largest.apart) d.largest = { path, apart }
      return
    }
    const kind = (v: unknown) => (Array.isArray(v) ? 'array' : v === null ? 'null' : typeof v)
    if (kind(x) !== kind(y)) {
      d.shape ??= `${path || '.'}: ${short(x)} against ${short(y)}`
      if (d.path === undefined) { d.path = path || '.'; d.text = `${path || '.'}: ${short(x)} against ${short(y)}` }
      return
    }
    if (Array.isArray(x)) {
      const z = y as unknown[]
      if (x.length !== z.length) d.shape ??= `${path || '.'}: length ${x.length} against ${z.length}`
      for (let i = 0; i < Math.min(x.length, z.length); i++) walk(x[i], z[i], `${path}[${i}]`)
      if (x.length !== z.length && d.path === undefined) { d.path = path || '.'; d.text = d.shape }
      return
    }
    if (x && typeof x === 'object') {
      const o = x as Record<string, unknown>, p = y as Record<string, unknown>
      const ka = Object.keys(o).sort(), kb = Object.keys(p).sort()
      if (ka.join() !== kb.join()) {
        d.shape ??= `${path || '.'}: keys ${ka.filter((k) => !(k in p)).join(',')} against ${kb.filter((k) => !(k in o)).join(',')}`
      }
      for (const k of ka) if (k in p) walk(o[k], p[k], `${path}.${k}`)
      if (ka.join() !== kb.join() && d.path === undefined) { d.path = path || '.'; d.text = d.shape }
      return
    }
    if (x !== y && d.path === undefined) { d.path = path || '.'; d.text = `${path || '.'}: ${short(x)} against ${short(y)}` }
  }
  walk(a, b, '')
  return d
}

const describe = (ta: string, tb: string) => {
  const d = firstDifference(JSON.parse(ta), JSON.parse(tb))
  const parts = [d.text ?? 'the same values in other text']
  if (d.shape && d.shape !== d.text) parts.push(`shape parts at ${d.shape}`)
  if (d.differ) parts.push(`${d.differ} of ${d.numbers} numbers differ, the largest by ${d.largest!.apart} at ${d.largest!.path}`)
  return parts.join('; ')
}

const adapterLine = (r: ShotRecord) => {
  const i = r.adapter?.info ?? r.pageAdapter ?? undefined
  return i ? `${String(i.vendor)} ${String(i.architecture)}${r.adapter?.asked ? ` (asked ${r.adapter.asked})` : ' (the page\'s)'}` : 'unknown'
}

/** The ordinary messages' values the pseudo-stages name. */
const plain = (r: ShotRecord) => ({
  '@decision': r.decision ? canonicalOf([r.decision.converted, r.decision.reason]) : 'none',
  '@share': r.decision ? canonicalOf(r.decision.independentPercent ?? null) : 'none',
  '@plan': r.shot ? canonicalOf([r.shot.outputs, r.shot.heldOutputs]) : 'none',
})
const canonicalOf = (v: unknown) => JSON.stringify(v, (_k, x) => (typeof x === 'number' && Object.is(x, -0) ? '-0' : x))

export const compareShot = (a: ShotRecord, b: ShotRecord, require: string[] = []) => {
  const sa = stagesOf(a), sb = stagesOf(b)
  const kb = new Map(sb.map((s) => [s.key, s]))
  let first = 'none', how = ''
  if (!sa.length || !sb.length) {
    first = sa.length || sb.length ? 'no stages on a side' : 'no stages'
  } else {
    for (const s of sa) {
      if (DIAGNOSTIC.has(s.name)) continue
      const o = kb.get(s.key)
      if (!o) { first = s.key; how = 'only in A'; break }
      if (!agree(s, o)) { first = s.key; how = describe(...bothOf(s, o)); break }
    }
    if (first === 'none') {
      const extra = sb.find((s) => !DIAGNOSTIC.has(s.name) && !sa.some((x) => x.key === s.key))
      if (extra) { first = extra.key; how = 'only in B' }
    }
  }
  const pa = plain(a), pb = plain(b)
  const failed: string[] = []
  if (a.error) failed.push(`A failed: ${a.error}`)
  if (b.error) failed.push(`B failed: ${b.error}`)
  const gates = a.error || b.error ? [] : require
  if (gates.some((n) => !n.startsWith('@'))) {
    if (!sa.length) failed.push('no stages in A')
    if (!sb.length) failed.push('no stages in B')
  }
  if (gates.some((n) => n.startsWith('@'))) {
    if (!a.decision) failed.push('no decision in A')
    if (!b.decision) failed.push('no decision in B')
  }
  for (const name of gates) {
    if (name.startsWith('@')) {
      if (pa[name as keyof typeof pa] !== pb[name as keyof typeof pb]) failed.push(`${name} differs`)
      continue
    }
    const ra = sa.filter((s) => s.name === name), rb = sb.filter((s) => s.name === name)
    // a stage neither side ran (a still shot runs no seeds) agrees
    if (ra.length && !rb.length) failed.push(`${name} missing in B`)
    if (!ra.length && rb.length) failed.push(`${name} missing in A`)
    for (const s of ra) {
      const o = kb.get(s.key)
      if (o && !agree(s, o)) failed.push(`${s.key} differs`)
    }
    if (ra.length && rb.length && ra.length !== rb.length) failed.push(`${name} runs ${ra.length} times in A, ${rb.length} in B`)
  }
  const row = {
    id: a.job.id, 'adapter A': adapterLine(a), 'adapter B': adapterLine(b),
    'decoder A': a.ready?.decoder ?? '', 'decoder B': b.ready?.decoder ?? '', 'stages A': sa.length, 'stages B': sb.length,
    first, how,
    'converted A': a.decision?.converted ?? '', 'converted B': b.decision?.converted ?? '',
    'share A %': a.decision?.independentPercent ?? '', 'share B %': b.decision?.independentPercent ?? '',
    'decision equal': pa['@decision'] === pb['@decision'], 'share equal': pa['@share'] === pb['@share'], 'plan equal': pa['@plan'] === pb['@plan'],
    'reason A': a.decision?.reason ?? '', 'reason B': b.decision?.reason ?? '', 'error A': a.error ?? '', 'error B': b.error ?? '',
  }
  return { row, failed, sa, sb }
}

/** Every shot of A, then those only in B. `failed`: what breaks the gate `require` (nothing when none is named). */
export const compareFolders = (A: Map<string, ShotRecord>, B: Map<string, ShotRecord>, require: string[] = []) => {
  for (const name of require) if (DIAGNOSTIC.has(name)) throw new Error(`${name} is a diagnostic, not a function of the shot: it cannot be a gate`)
  const rows: ReturnType<typeof compareShot>['row'][] = []
  const shots: ReturnType<typeof compareShot>[] = []
  const failed: string[] = []
  for (const [id, a] of A) {
    const b = B.get(id)
    if (!b) { if (require.length) failed.push(`${id}: missing in B`); continue }
    const c = compareShot(a, b, require)
    rows.push(c.row)
    shots.push(c)
    failed.push(...c.failed.map((f) => `${id}: ${f}`))
  }
  if (require.length) for (const id of B.keys()) if (!A.has(id)) failed.push(`${id}: missing in A`)
  return { rows, shots, failed }
}

/** A folder's records by shot: `<id>.json`, and `<id>.json.failed` where no record succeeded. */
export const load = (dir: string) => {
  const out = new Map<string, ShotRecord>()
  const names = readdirSync(dir).sort()
  for (const name of names.filter((n) => n.endsWith('.json'))) {
    const r = JSON.parse(readFileSync(join(dir, name), 'utf8')) as ShotRecord
    out.set(r.job.id, r)
  }
  for (const name of names.filter((n) => n.endsWith('.json.failed'))) {
    const r = JSON.parse(readFileSync(join(dir, name), 'utf8')) as ShotRecord
    if (!out.has(r.job.id)) out.set(r.job.id, { ...r, error: r.error ?? 'failed' })
  }
  return out
}

if (import.meta.main) {
  const args = process.argv.slice(2)
  const value = (name: string) => {
    const i = args.indexOf(name)
    return i >= 0 ? args.splice(i, 2)[1] : undefined
  }
  const tsv = value('--tsv')
  const require = (value('--require') ?? '').split(',').filter(Boolean)
  const all = args.includes('--stages')
  const [a, b] = args.filter((x) => !x.startsWith('--'))
  if (!a || !b) {
    console.error('usage: node tools/stages-compare.ts <records A> <records B> [--require <stage>,...] [--tsv <file>] [--stages]')
    process.exit(2)
  }
  const bad = require.filter((n) => DIAGNOSTIC.has(n))
  if (bad.length) {
    console.error(`${bad.join(',')}: a diagnostic, not a function of the shot: it cannot be a gate`)
    process.exit(2)
  }
  const { rows, shots, failed } = compareFolders(load(a), load(b), require)
  for (const { row, sa, sb } of shots) {
    console.log(`${row.id}  A: ${row['adapter A']}, ${row['decoder A']}  B: ${row['adapter B']}, ${row['decoder B']}`)
    console.log(`   first differing stage: ${row.first}${row.how ? ` (${row.how})` : ''}`)
    console.log(`   A: ${row['converted A']} ${row['share A %']} ${row['reason A']}${row['error A'] ? ` FAILED ${row['error A']}` : ''}`)
    console.log(`   B: ${row['converted B']} ${row['share B %']} ${row['reason B']}${row['error B'] ? ` FAILED ${row['error B']}` : ''}`)
    if (all) {
      const kb = new Map(sb.map((s) => [s.key, s]))
      for (const s of sa) {
        const o = kb.get(s.key)
        console.log(`     ${s.key.padEnd(20)} ${s.hash.slice(0, 16)} ${o ? agree(s, o) ? '=' : o.hash.slice(0, 16) : 'MISSING'}`)
      }
    }
  }
  if (tsv && rows.length) {
    const keys = Object.keys(rows[0]!) as (keyof typeof rows[0])[]
    writeFileSync(tsv, [keys.join('\t'), ...rows.map((r) => keys.map((k) => String(r[k]).replace(/[\t\n]/g, ' ')).join('\t'))].join('\n') + '\n')
  }
  const same = rows.filter((r) => r.first === 'none').length
  console.log(`${rows.length} shots in both; ${same} the same at every stage; ${rows.filter((r) => !r['decision equal']).length} decisions and ${rows.filter((r) => !r['share equal']).length} shares differ; ${rows.filter((r) => !r['plan equal']).length} plans differ`)
  if (require.length) {
    for (const f of failed) console.log(`GATE: ${f}`)
    console.log(failed.length ? `GATE FAILED on ${failed.length}: ${require.join(',')}` : `GATE PASSED: ${require.join(',')}`)
    process.exit(failed.length ? 1 : 0)
  }
}
