/// <reference types="node" />
import type { Pair, Shift, State } from '../../src/analyse/cuts.ts'

import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it, vi } from 'vite-plus/test'

import { aloneOf, blank, BLOCKS, goes, gridOf, judgeOf, motionOf, offerOf, overlayOf, peeled, REF, round, setOrder, shareOf, start, step, WEIGHTS } from '../../src/analyse/cuts.ts'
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

const packed = (masks: Uint8Array[]) => {
  const flags = new Uint32Array(masks.length * BLOCKS / 32)
  masks.forEach((mask, s) => {
    for (let i = 0; i < BLOCKS; i++) flags[s * (BLOCKS / 32) + (i >> 5)]! |= mask[i]! << (i & 31)
  })
  return flags
}

it('combines every offered shift without changing a slice of packed words', () => {
  const own = new Uint8Array(BLOCKS).fill(1)
  const backing = new Uint8Array(9 * (BLOCKS + 1)).fill(255)
  const ok = Array.from({ length: 9 }, (_, i) => {
    const at = i * (BLOCKS + 1)
    const mask = backing.subarray(at, at + BLOCKS).fill(0)
    mask[i] = 1
    mask[BLOCKS - 1] = 1
    return mask
  })
  const bits = new Uint32Array(9 * BLOCKS / 32 + 2).fill(0xffffffff)
  bits.set(packed(ok), 1)
  const original = bits.slice()
  expect(aloneOf(own, new Uint32Array())).toBe(1)
  expect(aloneOf(own, bits.subarray(1, -1))).toBe((BLOCKS - 10) / BLOCKS)
  expect(bits).toEqual(original)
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
      const { pair, step: s } = judgeOf({ peaks, tops, offered: p.offered, ok: packed(ok), tells }, 1)
      expect(pair, `pair ${n}`).toEqual(c.pair)
      const want = stepOf(c.step!)
      expect([s.shift, s.moved && hexOf(s.moved), hexOf(s.tells), hexOf(s.missed)], `step ${n}`).toEqual([want.shift, want.moved && hexOf(want.moved), hexOf(want.tells), hexOf(want.missed)])
      checked++
    }
    expect(checked).toBe(pairs.length)
  })

  it.skipIf(!have(range))('keeps every cut and leading shift when omitting unused measurements', async () => {
    const { ops, frames } = replay(range)
    const pairs = pairsOf(range)
    const full = replay(range).ops
    ops.decisionsOnly = true
    let state = start(), original = start()
    for (const { n } of frames) {
      const result = await step(state, ops)
      state = result.state
      original = (await step(original, full)).state
      expect([state.held, state.behind, state.last, state.stage?.n, state.calm]).toEqual([original.held, original.behind, original.last, original.stage?.n, original.calm])
      if (!n) continue
      const pair = pairs[n - 1]!
      expect([result.cut, result.pair!.lead, result.pair!.led, result.pair!.lost], `pair ${n}`)
        .toEqual([pair.cut, pair.lead, pair.led, pair.lost])
    }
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
  it('checks a camera continuation at exactly the layout threshold, and keeps detailed measurements below it', async () => {
    const held = new Set([16, 17, 18, 19])
    let layout = REF.LAID - 1 / 48, calls = 0
    const measured = { ...ops, layout: async () => layout, motion: async () => {
      calls++
      return ops.motion(17, 20)
    } }
    const live = { ...measured, decisionsOnly: true }
    expect((await goes(called, 20, held, live)).cut).toBe(true)
    expect(calls).toBe(0)
    expect((await goes(called, 20, held, measured)).motion).toEqual([0, 1, 1])
    layout = REF.LAID
    expect((await goes(called, 20, held, live)).cut).toBe(false)
    expect(calls).toBe(2)
  })

  it('counts lost detail even when a colour check cannot change the verdict', async () => {
    let calls = 0
    const mask = new Uint8Array(BLOCKS).fill(1)
    const step = { tells: mask, missed: mask, shift: null, moved: null }
    const measurements = { ...ops, decisionsOnly: true, cells: async (n: number) => {
      calls++
      return { colours: new Float32Array(144).fill(n * 40), weights: mask.slice(0, 48) }
    } }
    const check = (pair: Pair) => peeled(pair, 20, mask, { n: 19 }, step, REF.CALM, measurements)
    expect(await check(called)).toMatchObject({ cut: true, lost: 1 })
    expect(await check({ ...called, cut: false, x: 0.2 })).toMatchObject({ cut: false, lost: 1 })
    expect(calls).toBe(0)
    expect(await check({ ...called, cut: false })).toMatchObject({ cut: true, lost: 1, kept: 0 })
    expect(calls).toBe(2)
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

describe('packed cut evidence', () => {
  it('expands only the two trail masks, keeping flat tops out of the peak vote and the first tied zoom', async () => {
    const layer = (peak: Shift, hits: number[], flat: number[] = [], rest: number[] = []) => {
      const tops: Shift[] = [[20, 20]]
      const offered = offerOf([peak], tops)
      const ok = new Uint32Array(offered.length * BLOCKS / 32)
      for (const [row, blocks] of [[0, hits], [9, flat], [offered.length - 1, rest]] as const) {
        for (const bit of blocks) ok[row * BLOCKS / 32 + (bit >> 5)]! |= 1 << (bit & 31)
      }
      return { offered, ok, peaks: [peak], tops }
    }
    const tells = new Uint8Array(BLOCKS + 2).fill(1).subarray(1, -1)
    const first = { ...layer([2, 4], [0, 31], [], [31]), tells }
    const zooms = [first, layer([5, -4], [32], [17, 64]), layer([8, 9], [0, 479, 17]), layer([8, 10], [32, 63]), layer([2, 4], [])]
    const two = new Uint8Array(BLOCKS)
    for (const bit of [0, 31, 32, 63, 64, 479]) two[bit] = 1
    const before = zooms.map(z => z.ok.slice())
    let expanded = 0
    vi.stubGlobal('Uint8Array', new Proxy(Uint8Array, { construct(target, args) {
      const array = Reflect.construct(target, args) as Uint8Array
      if (array.length === BLOCKS) expanded++
      return array
    } }))
    try {
      const { pair, step } = judgeOf(first)
      const motion = motionOf(tells, two, zooms)
      const alone = aloneOf(tells, first.ok)
      const shared = await shareOf(first, [0, 2, 4], async () => { throw new Error('shift was already measured') })
      expect(expanded).toBe(2)
      expect([pair.led, alone, shared]).toEqual([2 / BLOCKS, (BLOCKS - 2) / BLOCKS, 1 / (BLOCKS - 1)])
      expect(step.moved?.[0]).toBe(1)
      expect(step.moved?.[31]).toBe(0)
      expect(motion).toEqual({ x: 3 / (BLOCKS - 1), motion: [REF.ZOOMS[1], 8, 9] })
    } finally { vi.unstubAllGlobals() }
    expect(zooms.map(z => z.ok)).toEqual(before)
    expect(tells.every(v => v === 1)).toBe(true)
  })

  it('refuses a missing shift even when all candidate scores are zero', () => {
    const peaks: Shift[] = [[4, -3]]
    const offered = offerOf(peaks, [])
    for (const lost of offered) {
      const m = { peaks, tops: [], offered: offered.filter(x => x !== lost), tells: new Uint8Array(BLOCKS), ok: new Uint32Array(offered.length * BLOCKS / 32) }
      expect(() => judgeOf(m)).toThrow('Missing cut measurement')
    }
  })

  it('keeps the first peak, the other peaks and extra shifts distinct across word boundaries', () => {
    const peaks: Shift[] = [[0, 0], [1, 1], [1, 2]]
    const tops: Shift[] = [[3, 4]]
    const offered = offerOf(peaks, tops)
    const ok = new Uint32Array(offered.length * BLOCKS / 32)
    const set = (y: number, x: number, block: number) => {
      const id = offered.findIndex(([i, j]) => i === y && j === x)
      expect(id).toBeGreaterThanOrEqual(0)
      ok[id * BLOCKS / 32 + (block >> 5)]! |= 1 << (block & 31)
    }
    set(0, 0, 31)
    set(0, 1, 32)
    set(2, 3, 63)
    set(1, 1, 31)
    set(4, 5, BLOCKS - 1)
    const tells = new Uint8Array(BLOCKS).fill(1)
    tells[9] = 0
    const copy = ok.slice()
    const r = judgeOf({ peaks, tops, offered, ok, tells })
    expect(r.pair.led).toBe(2 / (BLOCKS - 1))
    expect(r.pair.unexplained).toBe((BLOCKS - 5) / (BLOCKS - 1))
    expect(r.step.shift).toEqual([1, 2])
    expect(r.step.moved).toEqual(tells.map((_, i) => Number(i === 32 || i === 63)))
    expect(r.step.missed).toEqual(tells.map((v, i) => [31, 32, 63, BLOCKS - 1].includes(i) ? 0 : v))
    expect(ok).toEqual(copy)
  })
})

describe('the steady overlay of a trail', () => {
  const make = (shift: Shift | null, first: number, end: number) => ({
    shift, moved: shift && new Uint8Array(BLOCKS).fill(1, first, end),
    tells: new Uint8Array(BLOCKS), missed: new Uint8Array(BLOCKS),
  })
  it('uses the reference order for two tied shifts, including their duplicate votes', () => {
    const early: Shift = [2, 3], late: Shift = [-5, 8]
    const [winner, other] = setOrder([early, late]) as Shift[]
    const a = make(other!, 0, 30), b = make(winner!, BLOCKS - 30, BLOCKS)
    const trail = Array.from({ length: 12 }, (_, i) => i < 6 ? a : b)
    expect(overlayOf(trail)).toEqual(new Uint8Array(BLOCKS).fill(1, BLOCKS - 60))
    expect(overlayOf(trail.slice(0, 11))).toEqual(new Uint8Array(BLOCKS).fill(1, 0, 60))
    expect(overlayOf(trail.slice(1, 11))).toBeNull()
  })
  it('keeps the rounded coverage test and clips dilation at all four edges', () => {
    const row = (end: number) => Array.from({ length: 6 }, () => make([3, -4], 0, end))
    expect(overlayOf(row(11 * 30))).toBeNull()
    expect(overlayOf(row(11 * 30 - 2))).toEqual(new Uint8Array(BLOCKS).fill(1, 0, 359))
    expect(overlayOf(row(23))).toEqual(new Uint8Array(BLOCKS).fill(1, 0, 24).fill(1, 30, 54))
    expect(overlayOf(row(22))).toBeNull()
    expect(overlayOf(Array.from({ length: 12 }, () => make(null, 0, BLOCKS)))).toBeNull()
  })

  it.for([0, 1, 2, 3])('keeps the last column separate from the next row on masks at byte offset %i', offset => {
    const backing = new Uint8Array(BLOCKS + 6).fill(255)
    const moved = backing.subarray(offset, offset + BLOCKS).fill(0)
    for (let y = 0; y < 16; y++) moved[30 * y + 29] = 1
    moved.fill(1, 60, 79)
    const original = backing.slice()
    const trail = Array.from({ length: REF.TRAIL }, () => ({ ...make([1, 4], 0, 0), moved }))
    const expected = new Uint8Array(BLOCKS)
    for (let y = 0; y < 16; y++) expected.fill(1, 30 * y + 28, 30 * y + 30)
    for (let y = 1; y < 4; y++) expected.fill(1, 30 * y, 30 * y + 20)
    expect(overlayOf(trail)).toEqual(expected)
    expect(backing).toEqual(original)
  })

  it('leaves a refused overlay packed and expands all fifteen word boundaries without row wrap', () => {
    const trail = Array.from({ length: REF.TRAIL }, (_, k) => make([2, 3], 0, k ? 0 : BLOCKS))
    for (let i = 1; i < trail.length; i++) {
      const offset = i % 4
      trail[i]!.moved = new Uint8Array(BLOCKS + offset).subarray(offset)
    }
    let masks = 0
    vi.stubGlobal('Uint8Array', new Proxy(Uint8Array, { construct(target, args) {
      const result = Reflect.construct(target, args) as Uint8Array
      if (result.length === BLOCKS) masks++
      return result
    } }))
    try {
      expect(overlayOf(trail)).toBeNull()
      expect(masks).toBe(1)
    } finally { vi.unstubAllGlobals() }
    const expected = new Uint8Array(BLOCKS)
    for (let i = 0; i < BLOCKS; i++) {
      if (i % 32 !== 31 && i % 32 !== 0) continue
      const y = Math.floor(i / 30), x = i % 30
      trail[1 + (y % (REF.TRAIL - 1))]!.moved![i] = 1
      for (let r = Math.max(0, y - 1); r <= Math.min(15, y + 1); r++) {
        expected.fill(1, r * 30 + Math.max(0, x - 1), r * 30 + Math.min(30, x + 2))
      }
    }
    expect(overlayOf(trail)).toEqual(expected)
  })
})

it('reuses all nine shifts only for the same scale, with at least forty moving blocks', async () => {
  const offered = offerOf([[2, 3]], [])
  const sets = offered.map(() => new Uint8Array(BLOCKS))
  sets[0]!.fill(1, 0, 7)
  sets[8]!.fill(1, 7, 15)
  sets.at(-1)![0] = 1
  const pair = { peaks: [], tops: [], offered, ok: packed(sets), tells: new Uint8Array(BLOCKS).fill(1, 0, 40) }
  const requests: Shift[][] = []
  const measure = async (shifts: Shift[]) => {
    requests.push(shifts)
    return packed([new Uint8Array(BLOCKS).fill(1, 6, 10)])
  }
  expect(await shareOf(pair, [0.05, 2, 3], measure)).toBeNull()
  pair.tells[40] = 1
  expect(await shareOf(pair, [0, 2, 3], measure)).toBe(14 / 40)
  expect(requests).toEqual([])
  expect(await shareOf(pair, [0.05, 2, 3], measure)).toBe(4 / 40)
  expect(await shareOf(pair, [0, 2, 4], measure)).toBe(4 / 40)
  expect(requests).toEqual([round([2, 3]), round([2, 4])])
})
