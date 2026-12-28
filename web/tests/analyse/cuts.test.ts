/// <reference types="node" />
import type { Pair, Shift, State } from '../../src/analyse/cuts.ts'

import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vite-plus/test'

import { aloneOf, blank, BLOCKS, goes, gridOf, judgeOf, offerOf, overlayOf, REF, setOrder, start, step, WEIGHTS } from '../../src/analyse/cuts.ts'
import { callsOf, f32File, framesOf, have, hexOf, maskOf, pairsOf, RANGES, rangeOf, replay, stepOf } from './cuts-golden.ts'

// The cut finder's host rules (src/analyse/cuts.ts) against the reference at the golden cases' commit: its constants,
// CPython's set order that `_overlay` walks, `_judge` from the reference's own block scores, and the whole state carried
// frame to frame replayed against every answer the reference's measurements gave, over the six golden ranges.

const constants = JSON.parse(readFileSync(join(import.meta.dirname, '..', 'golden', 'cuts-constants.json'), 'utf8')) as {
  commit: string, values: Record<string, unknown>, sets: { items: number[][], order: number[][] }[], flat2: number, match: number
  weights: number[], grids: Record<string, { rows: number[], cols: number[] }>
}

describe('the constants of episode.cuts', () => {
  it('every one by its name, as the reference has them', () => {
    expect(Object.keys(REF).sort()).toEqual(Object.keys(constants.values).sort())
    for (const [k, v] of Object.entries(constants.values)) expect(REF[k as keyof typeof REF], k).toEqual(v)
  })
})

describe('the arrays the reference takes from torch on the card', () => {
  it('the luma weights, MATCH and FLAT squared in float32', () => {
    expect([...WEIGHTS]).toEqual(constants.weights)
    expect(Math.fround(REF.MATCH)).toBe(constants.match)
    expect(Math.fround(REF.FLAT ** 2)).toBe(constants.flat2)
  })
  it('_zoomed\'s grids at the four zooms, every point', () => {
    for (const z of REF.ZOOMS) {
      const g = gridOf(z)
      expect([...g.cols], `cols ${z}`).toEqual(constants.grids[String(z)]!.cols)
      expect([...g.rows], `rows ${z}`).toEqual(constants.grids[String(z)]!.rows)
    }
  })
})

describe('CPython\'s set order', () => {
  it('the order of 400 sets of shifts as CPython iterates them', () => {
    for (const s of constants.sets) expect(setOrder(s.items), JSON.stringify(s.items)).toEqual(s.order)
  })
})

it('combines every offered shift without changing masks, even at unaligned offsets', () => {
  const own = new Uint8Array(BLOCKS).fill(1)
  const backing = new Uint8Array(9 * (BLOCKS + 1)).fill(255)
  const ok = Array.from({ length: 9 }, (_, i) => {
    const at = i * (BLOCKS + 1)
    const mask = backing.subarray(at, at + BLOCKS).fill(0)
    mask[i] = 1
    mask[BLOCKS - 1] = 1
    return mask
  })
  const original = backing.slice()
  expect(aloneOf(own, [])).toBe(1)
  expect(aloneOf(own, ok)).toBe((BLOCKS - 10) / BLOCKS)
  expect(backing).toEqual(original)
  expect(own).toEqual(new Uint8Array(BLOCKS).fill(1))
})

describe.for(RANGES)('the golden range %s', (range) => {
  it.skipIf(!have(range))('_judge from the reference\'s block scores gives every consecutive pair\'s numbers and step', { timeout: 120_000 }, () => {
    const pairs = pairsOf(range)
    const frames = framesOf(range)
    const scores = f32File(range, 'scores.f32')
    const judged = new Map(callsOf(range).filter((c) => c.fn === 'judge' && c.b === c.a! + 1 && c.back === 1).map((c) => [c.b!, c]))
    let checked = 0
    for (const p of pairs) {
      if (p.offered === undefined) continue
      const n = p.n
      const ok = p.offered.map((_, s) => {
        const m = new Uint8Array(480)
        for (let i = 0; i < 480; i++) m[i] = scores[p.offset! + s * 480 + i]! >= constants.match ? 1 : 0
        return m
      })
      const b = maskOf(frames[n]!.own)
      const tells = maskOf(frames[n - 1]!.own).map((v, i) => v & b[i]!)
      const c = judged.get(n)!
      const peaks = p.peaks!, tops = p.tops!
      expect(offerOf(peaks, tops), `pair ${n}`).toEqual(p.offered)
      const { pair, step: s } = judgeOf({ peaks, tops, offered: p.offered, ok, tells }, 1)
      expect(pair, `pair ${n}`).toEqual(c.pair)
      const want = stepOf(c.step!)
      expect([s.shift, s.moved && hexOf(s.moved), hexOf(s.tells), hexOf(s.missed)], `step ${n}`).toEqual([want.shift, want.moved && hexOf(want.moved), hexOf(want.tells), hexOf(want.missed)])
      checked++
    }
    expect(checked).toBe(pairs.length)
  })

  it.skipIf(!have(range))('the state replayed: every pair, every cut, every call the reference made and no other', { timeout: 120_000 }, async () => {
    const { ops, used, book, calls } = replay(range)
    const pairs = pairsOf(range)
    const meta = rangeOf(range)
    const overlays = new Map(calls.filter((c) => c.fn === 'overlay').map((c) => [c.n, c]))
    let state: State = start()
    const cuts: number[] = []
    for (let n = 0; n < meta.count; n++) {
      const o = overlays.get(n)
      if (state.trail.length >= REF.STEADY) {
        expect(o, `overlay at ${n}`).toBeDefined()
        expect(state.trail.map((s) => s.shift), `trail at ${n}`).toEqual(o!.shifts)
        expect(setOrder(state.trail.filter((s) => s.shift).map((s) => s.shift!)), `order at ${n}`).toEqual(o!.order)
        const mask = overlayOf(state.trail)
        expect(mask && hexOf(mask), `overlay at ${n}`).toEqual(o!.mask)
      } else expect(o, `overlay at ${n}`).toBeUndefined()
      const r = await step(state, ops)
      state = r.state
      if (r.cut) cuts.push(n)
      if (n) expect(r.pair, `pair ${n}`).toEqual(strip(pairs[n - 1]!))
    }
    expect(cuts).toEqual(meta.cuts)
    expect([...book.keys()].filter((k) => !used.has(k))).toEqual([])
  })
})

describe('_goes', () => {
  // `if a - j - 1 not in held: break`: no golden range reaches it (wire1's mutation stayed green), so it is held here
  const asked: [number, number][] = []
  const ops = {
    motion: async () => ({ x: 0.5, motion: [0, 1, 1] as [number, number, number] }),
    share: async (c: number, d: number) => { asked.push([c, d]); return 0.9 },
    layout: async () => 1,
  } as unknown as Parameters<typeof goes>[3]
  const called = { ...blank(), tells: 0.5, unexplained: 0.9, cut: true, back: 3 }
  it('stops at a frame before the pair that is not held: no share asked, the cut stands', async () => {
    asked.length = 0
    const p = await goes(called, 20, new Set([17, 18, 19]), ops)
    expect(asked).toEqual([])
    expect([p.cut, p.before, p.at]).toEqual([true, null, null])
  })
  it('asks the nearest pair before that is held, and mends', async () => {
    asked.length = 0
    const p = await goes(called, 20, new Set([16, 17, 18, 19]), ops)
    expect(asked).toEqual([[16, 17]])
    expect([p.cut, p.before, p.at]).toEqual([false, 0.9, 1])
  })
})

/** A logged pair without the tool's index fields. */
const strip = (p: Pair & { n?: number, offered?: Shift[], offset?: number, peaks?: Shift[], tops?: Shift[] }): Pair => {
  const { n: _n, offered: _o, offset: _a, peaks: _p, tops: _t, ...rest } = p
  return rest
}
