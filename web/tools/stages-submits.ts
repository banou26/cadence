// pin1: the per-submit log of the stage tap (src/stages.ts) read back: every submit of the link card and of the
// evidence over a bound (default 100 ms, the hardware tests' bound), with where it came from, its kind and size; then
// each kind's count and longest. It reads the records of tools/stages-shots.ts (their `submits`) and the lists the
// harness writes with CADENCE_TAP=1 (results/submits/*.json, tests/rig.ts).
//
// usage: node tools/stages-submits.ts <folder>... [--over <ms>]
import { readdirSync, readFileSync, statSync } from 'node:fs'
import { join } from 'node:path'

type Submit = { where: string, kind: string, ms: number, clock: string, size: Record<string, number>, [k: string]: unknown }
export type Logged = Submit & { from: string }

/** The submits of one file: a record's (`from` its shot) or a harness list's (`from` the file). */
export const submitsOf = (file: string, value: unknown): Logged[] => {
  if (Array.isArray(value)) return (value as Submit[]).map((s) => ({ from: file, ...s }))
  const r = value as { job?: { id: string }, submits?: Submit[] }
  return (r.submits ?? []).map((s) => ({ from: r.job?.id ?? file, ...s }))
}

/** Every submit over `bound` ms in the order logged, and each kind (by where it ran) with its count and longest. */
export const summary = (all: Logged[], bound: number) => {
  const kinds = new Map<string, { where: string, kind: string, count: number, longest: number, over: number }>()
  for (const s of all) {
    const key = `${s.where} ${s.kind}`
    const k = kinds.get(key) ?? { where: s.where, kind: s.kind, count: 0, longest: 0, over: 0 }
    k.count++
    k.longest = Math.max(k.longest, s.ms)
    if (s.ms > bound) k.over++
    kinds.set(key, k)
  }
  return { over: all.filter((s) => s.ms > bound), kinds: [...kinds.values()].sort((a, b) => b.longest - a.longest) }
}

if (import.meta.main) {
  const args = process.argv.slice(2)
  const i = args.indexOf('--over')
  const bound = i >= 0 ? Number(args.splice(i, 2)[1]) : 100
  if (!args.length || !(bound >= 0)) {
    console.error('usage: node tools/stages-submits.ts <folder>... [--over <ms>]')
    process.exit(2)
  }
  const files = (p: string): string[] => (statSync(p).isDirectory() ? readdirSync(p).sort().flatMap((n) => files(join(p, n))) : p.endsWith('.json') ? [p] : [])
  const all = args.flatMap(files).flatMap((f) => submitsOf(f, JSON.parse(readFileSync(f, 'utf8'))))
  const { over, kinds } = summary(all, bound)
  for (const s of over) console.log(`OVER ${s.ms.toFixed(1)} ms (${s.clock}) ${s.where} ${s.kind} ${JSON.stringify(s.size)} in ${s.from}`)
  console.log(`${all.length} submits, ${over.length} over ${bound} ms`)
  for (const k of kinds.slice(0, 20)) console.log(`  ${k.where} ${k.kind}: ${k.count} submits, longest ${k.longest.toFixed(1)} ms, ${k.over} over`)
}
