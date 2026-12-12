/// <reference types="node" />
import type { Real } from './gate/policy-real.ts'

import { readFileSync } from 'node:fs'
import { join } from 'node:path'

import { BARE, OFF, SEEN } from '../src/gate/policy.ts'
import { instantsOf, outputsOf, stepOf } from '../src/record/timeline.ts'
import { realCases, realOf } from './gate/policy-real.ts'

// The record's readings (flags1 design A2) made from the landed converter's real files, as tools/record.py `record
// --readings` is to make them (F1): one record a run, its attempts at their frames, the shots between them not
// attempted. The tracks are made up (a pan of 1 px a frame): no test of the setting reads them.

/** One attempt's readings by A2's rule: the seven counts a verdict reads (0 at a whole instant), the bare block only
 * when it can flag (most over BARE), the pieces only when they can flag at some depth (reading over OFF, mismatch over
 * SEEN tau), the changes as the file has them. */
export const packed = (r: Real) => {
  const lf = r['level-free'], tau = lf.tau ?? 0
  const rows = new Map(lf.rows.map((x) => [x.t, x]))
  const edges = new Map(lf.edges.map((e) => [e.t, e]))
  const outputs = r.instants.map((t) => {
    const row = rows.get(t), e = edges.get(t)
    const counts = row ? [row['made up'], row.moved, row.blob, row['stuck blob'], row['torn blob'], row['carried blob'], row['border blob']] : 0
    const bare = e && e.bare.most > BARE ? [e.bare.most, e.bare.count, e.bare.depth] : 0
    const pieces = (e?.pieces ?? []).filter((q) => q.reading !== null && q.reading > OFF && q.mismatch > SEEN * tau).map((q) => [q.side, q.depth, q.reading, q.mismatch])
    return bare || pieces.length ? [counts, bare, pieces] : [counts]
  })
  return { tau: lf.tau, outputs, changes: lf.changes ?? [] }
}

const STEP = stepOf([24000, 1001], [60000, 1001])
const trackOf = (n: number) => ({ model: 'translation', support: 1, matrices: Array.from({ length: n }, (_, j) => [1, 0, j, 0, 1, 0, 0, 0, 1]).flat() })

/** The attempts of each run (the file's run folder) as one version 1 record's JSON, under the files' policy, each
 * attempt's verdict and held list the file's decision: a moved one carries `moved.readings`, a refused one `tried`. */
export const recordsOf = (root: string) => {
  const byRun = new Map<string, Real[]>()
  for (const name of realCases(root)) {
    const r = realOf(root, name)
    byRun.set(r.run, [...(byRun.get(r.run) ?? []), r])
  }
  return [...byRun].map(([run, reals]) => {
    reals.sort((a, b) => a.frames[0] - b.frames[0])
    const spans: { frames: [number, number], real?: Real }[] = []
    let next = 0
    for (const real of reals) {
      if (real.frames[0] > next) spans.push({ frames: [next, real.frames[0] - 1] })
      spans.push({ frames: real.frames, real })
      next = real.frames[1] + 1
    }
    const frames = next + 10
    spans.push({ frames: [next, frames - 1] })
    const timeline = outputsOf(spans.map((s) => s.frames), STEP)
    const shots = spans.map(({ frames: f, real }, i) => {
      const base = { frames: f, ...timeline[i]! }
      if (!real) return { ...base, verdict: 'repeat' }
      const attempt = { tau: (real['level-free'].tau ?? 0) / 255, tracks: [trackOf(real.count)], lead: 0 }
      const d = real.decision
      if (d.mode !== 'moved') return { ...base, verdict: 'repeat', tried: { ...attempt, readings: packed(real) } }
      const held = d.held.map((h) => ({ k: real.instants.indexOf(h.t), t: h.t, why: h.why }))
      return { ...base, verdict: 'moved', moved: { ...attempt, held, readings: packed(real) } }
    })
    const { name: _, ...policy } = reals[0]!.policy
    const json = JSON.stringify({
      kind: 'cadence-record', version: 1, made: { by: 'reference', commit: reals[0]!.commit, run },
      media: { name: run, first: 0, frames, size: [1080, 1920] }, policy, attempts: reals.length,
      fpsIn: [24000, 1001], fpsOut: [60000, 1001], shots,
    })
    return { run, json, names: reals.map((r) => `${r.run.split('-')[0]}-${r.shot}`) }
  })
}

/** Run 1905's record (tests/golden/record-tb.json, 3 shots) with readings made by hand, as JSON to change: shot 1 is
 * moved and its readings hold the record's 12 outputs at the edge (11 bare blocks and a seam piece, with the numbers of
 * their words), a
 * pan of 0.3 moved elsewhere and one change of source frame with nothing taken back; shot 0 was tried and is refused
 * (5% made up over every output); shot 2 was not attempted. */
export const handRecord = () => {
  const r = JSON.parse(readFileSync(join(import.meta.dirname, 'golden', 'record-tb.json'), 'utf8')) as Hand
  const [s0, s1] = r.shots as [HandShot, HandShot]
  const ts1 = instantsOf(s1.frames[0], s1.first, s1.outputs, STEP)
  // the edge's words: a bare block's three numbers, or a seam piece at the bottom (side 3) with a mismatch over tau
  const edgeOf = (why: string) => {
    const bare = /^(\d+) pixels .* \((\d+) in all, (\d+) px deep\)/.exec(why)
    if (bare) return [bare.slice(1).map(Number), []]
    const seam = /^a frame filled in at the bottom edge, (\d+) px deep, sits ([\d.]+) px off/.exec(why)!
    return [0, [[3, Number(seam[1]), Number(seam[2]), 5]]]
  }
  const held = new Map(s1.moved!.held!.map((h) => [h.k, edgeOf(h.why)]))
  const between = (t: number) => t !== Math.floor(t)
  s1.moved!.readings = {
    tau: 3,
    outputs: ts1.map((t, k) => {
      const counts = between(t) ? [0, 0.3, 0, 0, 0, 0, 0] : 0
      return held.has(k) ? [counts, ...held.get(k)!] : [counts]
    }),
    changes: [[10, 12, 0]],
  }
  const ts0 = instantsOf(s0.frames[0], s0.first, s0.outputs, STEP)
  s0.tried = {
    tau: 0.01, tracks: [trackOf(s0.frames[1] - s0.frames[0] + 1)], lead: 0,
    readings: { tau: null, outputs: ts0.map((t) => [between(t) ? [0.05, 0.3, 0, 0, 0, 0, 0] : 0]), changes: [] },
  }
  r.attempts = 2
  return r
}
type HandShot = { frames: [number, number], first: number, outputs: number, verdict: string, moved?: { held?: { k: number, t: number, why: string }[], readings?: unknown, [k: string]: unknown }, tried?: unknown, [k: string]: unknown }
export type Hand = { shots: HandShot[], policy?: { [k: string]: unknown }, attempts?: number, [k: string]: unknown }
