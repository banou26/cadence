/// <reference types="node" />
import type { Counts } from '../../src/gate/moved.ts'
import type { Edge, Input } from '../../src/gate/policy.ts'

import { existsSync, readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'

import { callsOf } from '../../src/gate/drag.ts'
import { nearest } from '../../src/record/timeline.ts'
import { countsOf } from './policy-golden.ts'

// The LANDED converter's real run of a moved attempt under a policy: tools/analysis.py `policy` (cli.choose unchanged,
// `levels` on), one file per attempt, $CADENCE_POLICY_GOLDEN/real/<attempt>/policy-<name>.json. Read only.

/** made_up's row as moved (shown or held; a held one with its `why`), floats also as float.hex under `hex`. */
type RealRow = Counts & { 't': number, 'torn twice': number, 'carried lasting': number, 'why'?: string }
/** seam.Seam.pieces' [m, side, start, depth, reading, mismatch] by name. */
type RealPiece = { m: number, side: 0 | 1 | 2 | 3, start: number, depth: number, reading: number | null, mismatch: number }
/** cli._bare's (most, count, depth: the block's own, 44701b4) and the deepest bare pixel of the whole output. */
type RealEdge = { t: number, bare: { most: number, count: number, depth: number, deepest: number }, pieces: RealPiece[] }
export type RealHeld = { t: number, whole: boolean, why: string }
export type Real = {
  commit: string, run: string, shot: number, frames: [number, number], count: number,
  policy: { name: string, edge: string, blob: string, stuck: string, torn: string, carried: string, dragged: string, edge_deep: number, fill: string, ends: boolean, held_share: number, held_run: number, drag_everywhere: boolean },
  instants: number[],
  'level-free': { tau: number | null, rows: RealRow[], edges: RealEdge[], changes: [number, number, number][] | null },
  decision: {
    'mode': 'moved' | 'repeat', 'why': string[], 'held': RealHeld[], 'local': boolean, 'fell back': boolean,
    'fallback': string | null, 'attempts': [string, number][],
  },
}

export const REAL_GOLDEN = process.env.CADENCE_POLICY_GOLDEN ? join(process.env.CADENCE_POLICY_GOLDEN, 'real') : ''
/** The attempts with a real run under the policy `name`, sorted. */
export const realCases = (root: string, name = 'default'): string[] => root && existsSync(root)
  ? readdirSync(root).filter((n) => existsSync(join(root, n, `policy-${name}.json`))).sort()
  : []
export const realOf = (root: string, name: string, policy = 'default') =>
  JSON.parse(readFileSync(join(root, name, `policy-${policy}.json`), 'utf8')) as Real

/** The edge reading in the tab's form: the bare block's most, count and ITS OWN depth (what cli.edge compares with the
 * depth), not the deepest bare pixel of the output. */
export const realEdge = (e: RealEdge): Edge => ({
  bare: [e.bare.most, e.bare.count, e.bare.depth],
  pieces: e.pieces.map((q) => ({ side: q.side, depth: q.depth, reading: q.reading, mismatch: q.mismatch })),
})

/** The real run's outputs as `decide` takes them, in order: each instant; between source frames its row's counts
 * (made_up's per output numbers, not its running values); its edge reading; and where a change of source frame closes
 * (the first output of frame m + 1 after two of frame m: made_up reads `dragged` on those three, whole instants too)
 * the change's (taken back, judged). made_up lists only the changes with something judged (`here[1]`), so a closing
 * output with nothing judged has no pair, as a pair of (0, 0) would read. `tau`: the seam's noise in codes, 0 where no
 * piece was read (cli: `reader.tau or 0.0`). */
export const realInputs = (r: Real): { count: number, tau: number, inputs: Input[] } => {
  const lf = r['level-free'], ts = r.instants
  const rows = new Map(lf.rows.map((x) => [x.t, x]))
  const edges = new Map(lf.edges.map((e) => [e.t, e]))
  if (rows.size !== lf.rows.length || edges.size !== lf.edges.length) throw new Error(`${r.run}: an instant read twice`)
  const ns = ts.map((t) => nearest(t, r.count))
  const at = new Map(callsOf(ns).map((k) => [ns[k - 1]!, k]))
  const drag = new Map<number, [number, number]>()
  for (const [m, judged, taken] of lf.changes ?? []) {
    const k = at.get(m)
    if (k === undefined || drag.has(k)) throw new Error(`${r.run}-${r.shot}: no call closes the change from frame ${m} (or two do)`)
    drag.set(k, [taken, judged])
  }
  const inputs = ts.map((t, k): Input => {
    const row = rows.get(t), e = edges.get(t)
    if ((row === undefined) !== (t === Math.floor(t))) throw new Error(`${r.run}-${r.shot}: the row at ${t}`)
    return { t, ...(drag.has(k) && { drag: drag.get(k)! }), ...(row && { counts: countsOf(row) }), ...(e && { edge: realEdge(e) }) }
  })
  if (rows.size + ts.filter((t) => t === Math.floor(t)).length !== ts.length || [...edges.keys()].some((t) => !ts.includes(t))) {
    throw new Error(`${r.run}-${r.shot}: a row or an edge at no instant`)
  }
  return { count: r.count, tau: lf.tau ?? 0, inputs }
}
