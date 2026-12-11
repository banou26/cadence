/// <reference types="node" />
import type { Counts, Row } from '../../src/gate/moved.ts'
import type { Edge, Input, Policy } from '../../src/gate/policy.ts'

import { existsSync, readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'

import { callsOf } from '../../src/gate/drag.ts'
import { DEFAULT } from '../../src/gate/policy.ts'
import { nearest } from '../../src/record/timeline.ts'

// The reference's level-free rows (hold1's measG at the patch GE, copied read only to $CADENCE_POLICY_GOLDEN): per
// attempt rows.json, D the default's pixels ('shown' and 'held' rows as moved, 'edges' per output [[most, count,
// depth], pieces]) and B the end outputs measured with the end hold off; meta.json (first, last, ks, kind, D.made with
// the real run's 'held', 'held why' and 'changes' [m, judged, taken back], D.why); and policies.json, policy.py `derive`
// of 11 policies on every attempt. `caseOf` is policy.py `case_of`, line for line.

export const POLICY_GOLDEN = process.env.CADENCE_POLICY_GOLDEN ?? ''
export const policyCases = (root: string): string[] => root && existsSync(join(root, 'measG'))
  ? readdirSync(join(root, 'measG')).filter((n) => existsSync(join(root, 'measG', n, 'meta.json'))).sort()
  : []

type PyRow = Row & { why?: string }
type PyEdge = [[number, number, number], [number, number, number, number, number | null, number][]]
type PyChange = [number, number, number]
type Made = { 'held'?: number[], 'held why'?: string[], 'changes'?: PyChange[], 'tau'?: number | null }
export type Meta = {
  name: string, first: number, last: number, kind: string, ks: number[],
  D: { mode: 'moved' | 'repeat', why: string[], made: Made | null },
}
type Segment = { instants: number[], shown: PyRow[], held: PyRow[], edges: Record<string, PyEdge>, changes: PyChange[], tau: number | null }
type Rows = { D: { shown: PyRow[], held: PyRow[], edges: Record<string, PyEdge> }, B: Segment[] }

/** One attempt as `derive` reads it: the instants, the frames, a row and an edge per instant, the changes, tau. */
export type Case = { ts: number[], count: number, rows: Map<number, Row>, edges: Map<number, PyEdge>, tau: number, changes: PyChange[], kind: string, meta: Meta }

const near = (t: number, count: number) => nearest(t, count)
/** policy.py `snap`: the instant nearest x (the first on a tie) */
const snap = (ts: number[], x: number) => ts.reduce((b, t) => (Math.abs(t - x) < Math.abs(b - x) ? t : b), ts[0]!)

export const metaOf = (root: string, name: string) => JSON.parse(readFileSync(join(root, 'measG', name, 'meta.json'), 'utf8')) as Meta
/** policy.py `case_of(name, ends)`: with `ends` false, the end outputs and their changes from the run without the hold. */
export const caseOf = (root: string, name: string, ends: boolean): Case => {
  const meta = metaOf(root, name)
  const R = JSON.parse(readFileSync(join(root, 'measG', name, 'rows.json'), 'utf8')) as Rows
  const ts = meta.ks.map((k) => k * 0.4 - meta.first)
  const count = meta.last - meta.first + 1
  const rows = new Map<number, Row>()
  for (const r of [...R.D.shown, ...R.D.held]) rows.set(snap(ts, r.t), r)
  const edges = new Map<number, PyEdge>()
  for (const [t, e] of Object.entries(R.D.edges)) edges.set(snap(ts, Number(t)), e)
  const made = meta.D.made ?? {}
  let changes = (made.changes ?? []).map((c) => [...c] as PyChange)
  let tau = made.tau ?? null
  if (!ends) {
    for (const seg of R.B) {
      const segts = seg.instants.map((t) => snap(ts, t))
      const frames = new Set(segts.map((t) => near(t, count)))
      for (const t of segts) {
        rows.delete(t)
        edges.delete(t)
      }
      for (const r of [...seg.shown, ...seg.held]) rows.set(snap(ts, r.t), r)
      for (const [t, e] of Object.entries(seg.edges)) edges.set(snap(ts, Number(t)), e)
      changes = [...changes.filter((c) => !(frames.has(c[0]) && frames.has(c[0] + 1))), ...seg.changes.filter((c) => frames.has(c[0] + 1)).map((c) => [...c] as PyChange)]
      tau = tau || seg.tau
    }
  }
  return { ts, count, rows, edges, tau: tau ?? 0, changes, kind: meta.kind, meta }
}

const COUNTS = ['made up', 'moved', 'repetition', 'blob', 'ghost', 'ghost blob', 'stuck', 'stuck blob', 'torn blob', 'carried blob', 'border blob', 'held back', 'held back twice'] as const satisfies readonly (keyof Counts)[]
export const countsOf = (r: Row) => Object.fromEntries(COUNTS.map((k) => [k, r[k]])) as Counts
export const edgeOf = (e: PyEdge): Edge => ({
  bare: e[0], pieces: e[1].map((q) => ({ side: q[1] as 0 | 1 | 2 | 3, depth: q[3], reading: q[4], mismatch: q[5] })),
})
/** The outputs as the tab hands them: each instant, its counts where it has a row, its edge, and each change's (taken
 * back, judged) at the output its call closes on (the first of frame m + 1 after two of frame m). */
export const inputsOf = (c: Case): Input[] => {
  const ns = c.ts.map((t) => near(t, c.count))
  const at = new Map(callsOf(ns).map((k) => [ns[k - 1]!, k]))
  const drag = new Map<number, [number, number]>()
  for (const [m, j, b] of c.changes) {
    const k = at.get(m)
    if (k === undefined) throw new Error(`no call closes the change from frame ${m}`)
    drag.set(k, [b, j])
  }
  return c.ts.map((t, k) => ({
    t, ...(drag.has(k) && { drag: drag.get(k)! }), ...(c.rows.has(t) && { counts: countsOf(c.rows.get(t)!) }),
    ...(c.edges.has(t) && { edge: edgeOf(c.edges.get(t)!) }),
  }))
}

/** policy.py's 11 policies by their labels in policies.json (TODAY is read on rows1's goldens: `golden`). */
export const POLICIES: Record<string, Policy & { ends: boolean }> = {
  'DEFAULT (edge skip from 8 px, the five checks skip, own fill, ends held)': { ...DEFAULT, heldShare: Infinity, ends: true },
  'DEFAULT with the ends not held (R1 off; b)': { ...DEFAULT, heldShare: Infinity, ends: false },
  'every check skip, the edge from 1 px (the strictest)': { ...DEFAULT, heldShare: Infinity, edgeDeep: 1, ends: true },
  'every check keep (only nothing to gain and the share over the frame)': { ...DEFAULT, edge: 'keep', blob: 'keep', stuck: 'keep', torn: 'keep', carried: 'keep', dragged: 'keep', heldShare: Infinity, ends: true },
  'DEFAULT, the edge kept (no edge hold)': { ...DEFAULT, heldShare: Infinity, edge: 'keep', ends: true },
  'DEFAULT, the edge from 5 px': { ...DEFAULT, heldShare: Infinity, edgeDeep: 5, ends: true },
  'DEFAULT, the edge from 12 px': { ...DEFAULT, heldShare: Infinity, edgeDeep: 12, ends: true },
  'DEFAULT, the edge from 1 px (as reported for GP)': { ...DEFAULT, heldShare: Infinity, edgeDeep: 1, ends: true },
  'DEFAULT, the five checks shot (the edge from 8 px skip)': { ...DEFAULT, heldShare: Infinity, blob: 'shot', stuck: 'shot', torn: 'shot', carried: 'shot', dragged: 'shot', ends: true },
  'DEFAULT, changes read alone in every shot (drag_everywhere)': { ...DEFAULT, heldShare: Infinity, dragEverywhere: true, ends: true },
}
export type Derived = { mode: 'moved' | 'repeat', why: string, held: Record<string, string>, run?: number, kind: string }
export const derivedOf = (root: string) => JSON.parse(readFileSync(join(root, 'policies.json'), 'utf8')) as Record<string, Record<string, Derived>>
