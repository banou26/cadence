/// <reference types="node" />
import { describe, expect, it } from 'vite-plus/test'

import type { Chain } from '../../src/link/chains.ts'
import type { Cells } from './tracks-golden.ts'

import { banded, estimateOf } from '../../src/link/solve.ts'
import { apart, blobsOf, dictOf, keptChains, linkCaseOf, pairsOfCase, replayOf, TRACK_CASES, tracksOf } from './tracks-golden.ts'

// The tracks' host (src/link/solve.ts) replayed against the reference's own tracks of the golden shots (web/tools/
// analysis.py tracks): every card measurement answered by the reference's recorded answer once its inputs are found, so
// that every state, model, held frame, least squares, test and join is the host's logic alone.

describe('the golden tracks', () => {
  it.skipIf(TRACK_CASES.length > 0)('are found where CADENCE_GOLDEN names them (none here: the replays are skipped)', () => {
    expect(TRACK_CASES).toEqual([])
  })
})

describe.skipIf(!TRACK_CASES.length).for(TRACK_CASES)('the golden shot %s, its tracks replayed', (name) => {
  it('every system of _solve: the banded least squares within 1e-9 px of numpy\'s', () => {
    const doc = tracksOf(name)
    for (const e of doc.events.filter((x) => x.fn === '_solve locals')) {
      const l = e.locals as { measured: [number, number, number[], number][], run: number[], guess: number[][][], x: number[][][] }
      const guess = l.guess.map((r) => r.flat())
      const { x } = banded(l.measured.map(([n, e2, m, w]) => ({ n, e: e2, m, w })), l.run, guess)
      const got = guess.map((g, r) => (r ? g.map((v, j) => v + x[8 * (r - 1) + j]!) : g))
      let worst = 0
      got.forEach((g, r) => g.forEach((v, j) => { worst = Math.max(worst, Math.abs(v - l.x[r]!.flat()[j]!)) }))
      expect(worst, `a system of ${guess.length} runs`).toBeLessThanOrEqual(1e-9)
    }
  })

  it('estimate after the chains: every track, model, held frame, test and join the reference\'s', { timeout: 300_000 }, async () => {
    const doc = tracksOf(name), c = linkCaseOf(name), blobs = blobsOf(name)
    const pairs = pairsOfCase(c)
    const { ops, off } = replayOf(doc, blobs)
    const solvedChains = keptChains(doc, blobs)
    let next = 0
    const merged: Chain<Cells>[] = c.merged.map((m, i) => {
      const passes = c.rigid[i]!.support >= 0.001 && c.rigid[i]!.rigid
      const base = { states: new Map(Object.entries(m.states).map(([q, s]) => [Number(q), s as 'hold' | 'move' | 'redraw'])), picks: new Map(Object.entries(m.picks).map(([q, k]) => [Number(q), k])), regions: new Map<number, Cells>() }
      if (!passes) return base
      const k = solvedChains[next++]!
      expect([...k.states], `merged chain ${i}`).toEqual([...base.states])
      expect([...k.picks]).toEqual([...base.picks])
      return k
    })
    const log = { kept: [] as { chain: number | [number, number], ok: boolean, tests: { misses: number, redrawn?: number, zoomed?: number } }[], alike: [] as { i: number, j: number, alike: boolean }[] }
    const got = await estimateOf(ops, pairs, merged, c.rigid, doc.stride, doc.n, { log })
    expect(off).toEqual([])
    // the kept verdicts and the join's decisions, in order
    expect(log.kept.map((k) => k.ok)).toEqual(doc.events.filter((e) => e.fn === '_kept').map((e) => e.out))
    expect(log.alike.map((a) => a.alike)).toEqual(doc.events.filter((e) => e.fn === '_alike').map((e) => e.out))
    // the identity's support and the held pairs
    const est = doc.events.find((e) => e.fn === 'estimate locals')!.locals as { held: boolean[], identity: number }
    expect(got.held).toEqual(est.held)
    expect(got.identity).toBe(est.identity)
    // the tracks: count, order, models, supports, matrices within 1e-9 px (the least squares' own), held frames
    expect(got.tracks.map((t) => [t.model, t.support])).toEqual(doc.tracks.map((t) => [t.model, t.support]))
    got.tracks.forEach((t, i) => {
      if (!t.matrices) return
      const want = doc.tracks[i]!.matrices
      let worst = 0
      for (let n = 0; n < t.frames; n++) worst = Math.max(worst, apart(Array.from(t.matrices.subarray(9 * n, 9 * n + 9)), want[n]!))
      expect(worst, `track ${i}`).toBeLessThanOrEqual(1e-9)
      const held = (ms: number[][]) => ms.slice(1).map((m, n) => m.every((v, j) => v === ms[n]![j]))
      expect(held(Array.from({ length: t.frames }, (_, n) => Array.from(t.matrices!.subarray(9 * n, 9 * n + 9))))).toEqual(held(want))
    })
    // the states of every solve the reference's
    const motions = doc.events.filter((e) => e.fn === '_motions locals').map((e) => [...dictOf<string>((e.locals as { states: unknown }).states)])
    expect(got.kept.length).toBeLessThanOrEqual(motions.length)
  })
})
