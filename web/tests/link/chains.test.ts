/// <reference types="node" />
import { readFileSync } from 'node:fs'
import { join as joinPath } from 'node:path'
import { describe, expect, it, vi } from 'vite-plus/test'

import type { Ask, Odds, Ops, State } from '../../src/link/chains.ts'

import { agree, chains, finer, fit, follow, fsum, inverse, join, merge, motionOf, mul, polyfit, REF, rigidOf, seedsOf, shareOf, solve, supportOf } from '../../src/link/chains.ts'
import * as seed from '../../src/seeds/host.ts'
import { arraysOf, asG, caseOf, CASES, pairsOf, replayOf } from './golden.ts'

// The chains' host (src/link/chains.ts) replayed against the reference's own chains of the golden shots (web/tools/
// analysis.py link): every measurement answered by the reference's recorded answer once its inputs are held to the
// reference's, so that every state, pick, region, follow, merge and _rigid verdict is the host's logic alone.

describe('the host\'s numbers', () => {
  it('rejects a singular motion before division even when a pivot is missing only at the last step', () => {
    expect(() => inverse([1, 0, 0, 0, 1, 0, 1, 1, 0])).toThrow(/matrix/)
    expect(() => motionOf([0, 0, -1919, 0, 0, -1079, -1919, -1079])).toThrow(/matrix/)
    for (const bad of [Infinity, NaN]) {
      expect(() => motionOf([bad, 0, 0, 0, 0, 0, 0, 0])).toThrow(/matrix/)
      expect(() => motionOf([0, bad, 0, 0, 0, 0, 0, 0])).toThrow(/matrix/)
    }
    expect(inverse([0, 1, 0, 1, 0, 0, 0, 0, 1])).toEqual([0, 1, 0, 1, 0, 0, 0, 0, 1])
  })

  it('the constants are the reference\'s, by name (tools/analysis.py link, from the snapshot)', () => {
    const c = JSON.parse(readFileSync(joinPath(import.meta.dirname, '..', 'golden', 'link-constants.json'), 'utf8')) as Record<string, number>
    expect([REF.CELL, REF.SEED, REF.CHAIN, REF.SUPPORT, REF.GAP, REF.STILL, REF.AGREE_GAP, REF.RATIO]).toEqual([c.CELL, c.SEED, c.CHAIN, c.SUPPORT, c.GAP, c.STILL, c.AGREE_GAP, c.RATIO])
    expect([c.FIT_MOST, c.MOVES]).toEqual([2, REF.CHAIN])
  })
  it('fsum is exact where a plain sum is not', () => {
    expect(fsum([1e16, 1, -1e16])).toBe(1)
    expect(fsum([0.1, 0.2, 0.3])).toBe(0.6)
    expect(fsum([])).toBe(0)
  })
  it('a 3 x 3 inverse and the finer grid of _carry', () => {
    const m = [1.01, 0.02, 3.5, -0.03, 0.99, -7.25, 1e-7, -2e-7, 1]
    const p = inverse(m)
    const e = [0, 1, 2].flatMap((r) => [0, 1, 2].map((c) => m[3 * r]! * p[c]! + m[3 * r + 1]! * p[3 + c]! + m[3 * r + 2]! * p[6 + c]!))
    e.forEach((v, i) => expect(Math.abs(v - (i % 4 === 0 ? 1 : 0))).toBeLessThan(1e-14))
    // _finer(I, 1/8) is the identity exactly: S S^-1 with S^-1 [[8, 0, 3.5], [0, 8, 3.5], [0, 0, 1]]
    expect(finer([1, 0, 0, 0, 1, 0, 0, 0, 1], 0.125)).toEqual([1, 0, 0, 0, 1, 0, 0, 0, 1])
  })
  it('changes motion grids without solving the fixed inverse and keeps every rounded term', () => {
    const m = [
      [1, 0, -0, -0, 1, -0, 0, -0, 1],
      [1, 0, 2 ** -56, 0, 1, -1 / 3, 0, 0, 1],
      [1.002, 0.015, 4.012, -0.3, 1.0001, 0.12, 1e-20, -1e-7, 1],
    ]
    for (const f of [0.125, 0.5, 2]) {
      const t = (f - 1) / 2, s = [f, 0, t, 0, f, t, 0, 0, 1]
      const expected = m.map(x => mul(mul(s, x), inverse(s)))
      using pivots = vi.spyOn(Math, 'abs')
      const actual = m.map(x => finer(x, f))
      expect(pivots).not.toHaveBeenCalled()
      expect(actual).toEqual(expected)
    }
    expect(() => finer(seed.IDENTITY_MATRIX, 0)).toThrow(/matrix/)
  })

  it('inverts a finite translation without pivoting and keeps zero offsets positive', () => {
    using comparisons = vi.spyOn(Math, 'abs')
    const still = inverse([1, -0, 0, 0, 1, -0, -0, 0, 1])
    const move = inverse([1, 0, 1 / 7, -0, 1, -1e-310, 0, -0, 1])
    expect(comparisons).not.toHaveBeenCalled()
    expect(still).toEqual([1, 0, 0, 0, 1, 0, 0, 0, 1])
    expect(move).toEqual([1, 0, -1 / 7, 0, 1, 1e-310, 0, 0, 1])
    expect(inverse([1, 0, 0, 0, 1, 0, 1e-19, 0, 1])[6]).toBe(-1e-19)
    expect(() => inverse([1, 0, Infinity, 0, 1, 0, 0, 0, 1])).toThrow(/matrix/)
  })

  it('fits the rectangle without assembling rows, including rounded translations and pivot ties', () => {
    const corners = [[0, 0], [1919, 0], [0, 1079], [1919, 1079]] as const
    for (const offsets of [
      [1.25, -3, -2.5, 1, 0, 11, 14, 7],
      [-0, 0, -1919, 1919, -1079, -1079, -2998, 840],
      [3, 1 / 7, 3, 1 / 7, 3, 1 / 7, 3, 1 / 7],
      [0, 1078, 0, 1077, 0, -1, 2, 0],
      [-5.4, -9.2, 1 / 17, 4.3, 1 / 3, 7.8, 1.1, -2 / 3],
    ]) {
      const rows: number[][] = [], rhs: number[] = []
      corners.forEach(([u, v], i) => {
        const x = u + offsets[2 * i]!, y = v + offsets[2 * i + 1]!
        rows.push([u, v, 1, 0, 0, 0, -x * u, -x * v], [0, 0, 0, u, v, 1, -y * u, -y * v])
        rhs.push(x, y)
      })
      const expected = [...solve(rows, rhs), 1]
      using comparisons = vi.spyOn(Math, 'abs')
      using walks = vi.spyOn(Array.prototype, 'forEach')
      const got = motionOf(offsets)
      const visited = walks.mock.contexts.some((a) => Array.isArray(a) && a.length === 4 && a[3]?.[0] === 1919)
      expect(visited).toBe(false)
      expect(comparisons.mock.calls.length).toBeLessThanOrEqual(2)
      expect(got).toEqual(expected)
    }
  })

  it('_motion of a shift moves the corners by it', () => {
    const s = [3, -2, 3.5, -2.2, 2.9, -1.8, 3.4, -2.1]
    seed.shift(motionOf(s)).forEach((v, i) => expect(Math.abs(v - s[i]!)).toBeLessThan(1e-9))
  })
  it('polyfit: an exact line and parabola, and a least squares through four points', () => {
    const line = polyfit([3, 5], [[1, 2], [5, 6]], 1)
    expect(line.map((r) => r.map((v) => Math.round(v * 1e12) / 1e12))).toEqual([[2, 2], [-5, -4]])
    const four = polyfit([0, 1, 2, 3], [[0], [1], [4], [9.5]], 2)
    // numpy.polyfit([0, 1, 2, 3], [0, 1, 4, 9.5], 2)
    ;[1.125000000000001, -0.22500000000000475, 0.025000000000003655].forEach((v, i) => expect(Math.abs(four[i]![0]! - v)).toBeLessThan(1e-12))
  })
  it('fits all eight coordinates in place on private rows, scaling only after the solve', () => {
    const times = [1, 2, 5, 7, 13, 22]
    const rows = times.map((t) => Array.from({ length: 8 }, (_, j) => ((t * 71 + j * 19) % 47 - 21) / 7))
    const expected = rows[0]!.map((_, c) => polyfit(times, rows.map((r) => [r[c]!]), 2))
    const before = rows.map((r) => [...r])
    using allocation = vi.spyOn(globalThis, 'Float64Array')
    const all = polyfit(times, rows, 2)
    expect(allocation).not.toHaveBeenCalled()
    expect(all).toEqual([0, 1, 2].map((j) => expected.map((r) => r[j]![0])))
    expect(rows).toEqual(before)
  })

  it('matches the scaled QR line at every corner without rebuilding the constant column', () => {
    const a = [-0, 0, -3.7, 7.25, -1 / 13, 1e-310, 1e19, -8]
    const b = [0, -0, 2.9, -4.125, 1 / 11, -1e-310, 1e19 + 2048, -8]
    for (const [x, y] of [[0, 1], [3, 7], [357, 358]] as const) {
      const [slope, intercept] = polyfit([x, y], [a, b], 1)
      const moves = new Map([[y, b], [x, a]])
      const states = new Map<number, State>()
      for (let i = x + 1; i < y; i++) states.set(i, 'redraw')
      for (const q of [-0, x - 1, (x + y) / 2, y + 1]) {
        if (q === x) continue
        const expected = intercept!.map((v, i) => 0 + v + slope![i]! * q)
        using roots = vi.spyOn(Math, 'sqrt')
        const result = fit(moves, q, states)
        expect(roots.mock.calls.length).toBeLessThanOrEqual(3)
        expect(result).toEqual({ expected, ones: true })
      }
    }
  })

  it('_fit on ones, between redraws and off them', () => {
    const v = (x: number) => [x, 0, x, 0, x, 0, x, 0]
    const moves = new Map([[2, v(2)], [3, v(3)]])
    expect(fit(moves, 4).ones).toBe(true)
    expect(fit(moves, 4).expected[0]).toBeCloseTo(4, 12)
    const gap = new Map([[2, v(2)], [5, v(5)]])
    expect(fit(gap, 7)).toEqual({ expected: v(5), ones: false })
    expect(fit(gap, 7, new Map([[3, 'redraw'], [4, 'redraw']])).ones).toBe(true)
  })
  it.for([2, 4])('fits only the nearest %i moves on each side in time order, excluding the target itself', (most) => {
    const order = [5, 14, 1, 9, 2, 13, 4, 3, 11, 8, 12, 10, 6, 0, 7]
    const moves = new Map(order.map((p) => [p, seed.shift([1, 0, (p * p * p + 1) / 7, 0, 1, p / 3, 0, 0, 1])]))
    for (const q of [-1, 2.5, 7, 11.75, 13, 15]) {
      const keys = [...order].sort((a, b) => a - b)
      const near = [...keys.filter((p) => p < q).slice(-most), ...keys.filter((p) => p > q).slice(0, most)]
      const picked = new Map(near.map((p) => [p, moves.get(p)!]))
      expect(fit(moves, q, undefined, most)).toEqual(fit(picked, q, undefined, most))
    }
  })
  it('the seeds: by support, then the later pair, then the later candidate; under SEED none', () => {
    const p = (s: number[]) => ({ matrices: s.map(() => [1, 0, 0, 0, 1, 0, 0, 0, 1]), supports: s })
    expect(seedsOf([p([1, 0.01, 0.02]), p([1, 0.02, 0.003]), p([1, 0.01])])).toEqual([[0.02, 1, 1], [0.02, 0, 2], [0.01, 2, 1], [0.01, 0, 1]])
    expect(REF.SEED).toBe(0.004)
  })
  it('a support from its count as torch\'s mean makes it, and a chain\'s support', () => {
    expect(shareOf(518400)).toBe(Math.fround(518400 * Math.fround(1 / 518400)))
    const pairs = [{ matrices: [], supports: [0, 0.25] }, { matrices: [], supports: [0, 0.5] }]
    expect(supportOf(pairs, new Map([[0, 1], [1, 1]]))).toBe(0.375)
  })
  it('_join and _merge: a\'s states first, the pairs between redraws', () => {
    const ch = (s: [number, State][], p: [number, number][]) => ({ states: new Map(s), picks: new Map(p), regions: new Map<number, number>() })
    const j = join(ch([[0, 'move'], [1, 'hold']], [[0, 1]]), ch([[1, 'move'], [4, 'move']], [[1, 2], [4, 1]]))
    expect([...j.states]).toEqual([[0, 'move'], [1, 'hold'], [2, 'redraw'], [3, 'redraw'], [4, 'move']])
    expect([...j.picks]).toEqual([[0, 1], [4, 1]])
    expect(typeof agree).toBe('function')
    expect(merge([], [])).toEqual([])
  })
})

// A follow over made-up pairs whose card answers are scripted: the rules no golden step comes near (link1's mutations
// that stayed green on the 24 shots: the first of equal candidates, _speeds' third, the sliver's tenth, _agree's 0.8)
const T = (x: number) => [1, 0, x, 0, 1, 0, 0, 0, 1]
const scripted = (sum: number, answer: (q: number, asks: Ask<number>[]) => number[][][]): Ops<number> => ({
  decisive: () => 0, decisiveSum: () => 100, carry: () => 0, keep: () => 0, settle: async () => undefined, owned: async () => [],
  ask: async (q, _r, asks) => ({ sum, answers: answer(q, asks) }),
})
const MOVES = [0, 0.9, 0.2, 0.5]
describe('a follow\'s rules on made-up pairs', () => {
  it.for([false, true])('retries a nearly tied seed only outward at a broken end (reverse %s)', async (reverse) => {
    const pairs = Array.from({ length: 10 }, (_, q) => ({
      matrices: [T(0), T(q === 3 ? 4.8 : 4)],
      supports: [0, q === 0 ? 0.0541 : q === 3 ? 0.0538 : 0.003],
    }))
    if (reverse) pairs.reverse()
    const ops = scripted(50, (_q, asks) => asks.map((a) => a.ms.map(() => MOVES)))
    const run = (band?: number) => chains(ops, pairs, false, REF.CHAIN, band)
    expect((await run()).merged[0]!.picks.size).toBe(4)
    expect((await run(0.0002)).merged[0]!.picks.size).toBe(4)
    const result = await run(0.001)
    expect(result.kept).toHaveLength(1)
    expect(result.merged[0]!.picks.size).toBe(pairs.length)
    expect(result.follows).toHaveLength(2)
    const second = result.follows[1]!
    expect(second.p0).toBe(reverse ? 6 : 3)
    expect(second.steps.map((s) => s.q)).toEqual(reverse ? [5, 4, 3, 2, 1, 0] : [4, 5, 6, 7, 8, 9])
  })

  it('cannot extend a track with only one new move or retry every point of a full track', async () => {
    const pairs = Array.from({ length: 10 }, (_, q) => ({
      matrices: [T(0), T(q === 3 ? 4.8 : 4)], supports: [0, 0.05 - q * 0.0001],
    }))
    const yes = scripted(50, (_q, asks) => asks.map((a) => a.ms.map(() => MOVES)))
    const ops = scripted(50, (q, asks) => asks.map((a) => a.ms.map(() => q < 5 ? MOVES : [0, 0, 0, 0])))
    const clipped = await chains(ops, pairs, false, REF.CHAIN, 0.001)
    expect(clipped.follows.some((f) => f.p0 === 3 && !f.kept)).toBe(true)
    expect(clipped.kept[0]!.picks.size).toBe(4)
    const sliver = await chains({ ...yes, ask: async (...args) => ({
      ...await yes.ask(...args), sum: args[0] < 5 ? 50 : 0,
    }) }, pairs, false, REF.CHAIN, 0.001)
    expect(sliver.follows.some((f) => f.p0 === 3)).toBe(false)
    for (const p of pairs) p.matrices[1] = T(4)
    const full = await chains(yes, pairs, false, REF.CHAIN, 0.001)
    expect(full.follows).toHaveLength(1)
  })

  it('fits the same span of unpicked pairs once without projecting uninterrupted moves', async () => {
    const pairs = Array.from({ length: 12 }, (_, q) => ({ matrices: [T(0), T(3 + q / 19), T(8)], supports: [0, 0.1, 0.1] }))
    const qs = pairs.map((_, i) => i), picked = [0, 1, 10, 11]
    const moves = new Map(picked.map((q) => [q, seed.shift(pairs[q]!.matrices[1]!)]))
    const a = {
      picks: new Map(picked.map((q) => [q, 1])), regions: new Map<number, number>(),
      states: new Map(qs.map((q): [number, State] => [q, moves.has(q) ? 'move' : 'hold'])),
    }
    const b = {
      picks: new Map(qs.map((q) => [q, 2])), regions: new Map<number, number>(),
      states: new Map(qs.map((q): [number, State] => [q, 'move'])),
    }
    const expected = qs.slice(2, 10).map((q) => motionOf(fit(moves, q).expected))
    const ops = scripted(0, () => [])
    const seen: number[][] = []
    ops.owned = async (asks) => {
      for (const job of asks) if (job.hold) seen.push(job.own)
      return asks.map(() => [10, 10])
    }
    using projections = vi.spyOn(seed, 'shift')
    using fits = vi.spyOn(Math, 'sqrt')
    await rigidOf(ops, pairs, [a, b])
    const cost = [projections.mock.calls.length, fits.mock.calls.length]
    expect(seen).toEqual(expected)
    expect(cost).toEqual([4, 6])
  })

  it('indexes competing motions once by pair, including weak chains in their original order', async () => {
    const pairs = Array.from({ length: 6 }, () => ({ matrices: [T(0), T(5), T(6), T(7), T(8)], supports: [0, 0.1, 0, 0.1, 0] }))
    const group = (k: number, qs: number[]) => ({
      picks: new Map(qs.map((q) => [q, k])), states: new Map(qs.map((q): [number, State] => [q, 'move'])), regions: new Map<number, number>(),
    })
    const a = group(1, [0, 1, 3, 4, 5]), weak = group(2, [0, 1, 2]), b = group(3, [1, 2, 3]), last = group(4, [1, 2])
    a.states.set(2, 'hold')
    const merged = [weak, a, b, last]
    const jobs: number[][] = []
    const ops = scripted(0, () => [])
    ops.owned = async (asks) => {
      for (const { q, others } of asks) jobs.push([q, ...others.map((m) => m[2]!)])
      return asks.map(() => [8, 10])
    }
    using scanned = vi.spyOn(weak.picks, 'has')
    const measured = await rigidOf(ops, pairs, merged)
    expect(scanned).not.toHaveBeenCalled()
    expect(measured.map((r) => r.rigid)).toEqual([false, true, true, false])
    expect(jobs).toEqual([[0, 6], [1, 6, 7, 8], [3, 7], [4], [5], [2, 6, 7, 8], [1, 6, 5, 8], [2, 6, 8], [3, 5]])
    const checked: number[] = []
    jobs.length = 0
    await rigidOf(ops, pairs, merged, (m) => checked.push(m[2]!))
    expect(checked).toEqual([7, 6, 5, 8, 7, 6, 8, 7, 5])
    expect(jobs).toHaveLength(6)
  })

  it('projects a candidate once per chain search and forgets its shift before the next search', async () => {
    const pairs = Array.from({ length: 5 }, (_, q) => ({
      matrices: [T(0), T(5), T(-7)], supports: [0, q === 0 ? 0.02 : 0.002, 0],
    }))
    const ops = scripted(50, (_q, asks) => asks.map((a) => a.ms.map(() => MOVES)))
    const other = pairs[1]!.matrices[2]!
    using reads = vi.spyOn(seed, 'shift')
    for (const x of [-7, -9]) {
      reads.mockClear()
      other[2] = x
      const { follows } = await chains(ops, pairs, false)
      expect(follows[0]!.steps[0]!.off.get(2)).toBe(5 - x)
      expect(reads.mock.calls.filter(([m]) => m === other)).toHaveLength(1)
      expect(reads.mock.calls.filter(([m]) => m === pairs[1]!.matrices[1])).toHaveLength(1)
    }
  })

  it.for([false, true])('retains the chains and every read without a distance or merge log, strict %s', async (strict) => {
    const pairs = Array.from({ length: 13 }, (_, q) => ({
      matrices: [T(0), T(q === 3 ? 4.8 : 4), T(-6), T(q === 3 ? 4.8 : 10)],
      supports: [0, 0.1 - q * 0.0001, 0.07, 0],
    }))
    const run = async (details: boolean) => {
      const reads: number[][] = []
      const ops = scripted(50, (q, asks) => asks.map(a => a.ms.map(m => {
        reads.push([q, ...m])
        return MOVES
      })))
      const result = await chains(ops, pairs, strict, REF.CHAIN, 0.001, details)
      return { reads, ...result }
    }
    const full = await run(true)
    expect(full.kept.length).toBeGreaterThan(1)
    expect(full.agrees.length).toBeGreaterThan(0)
    expect(full.follows.some(f => f.steps.some(s => s.off.size))).toBe(true)
    expect(await run(false)).toEqual({ ...full, follows: [], agrees: [] })
  })

  it.for([true, false])('keeps the exact nearer candidate after a late corner or an exact tie, details %s', async (details) => {
    const first = T(3), second = T(3 + 2 * Number.EPSILON)
    first[0] = 1 + Number.EPSILON
    const pairs = [2, 3, 4].map((x, q) => ({
      matrices: q === 1 ? [T(0), first, second] : [T(0), T(x)],
      supports: q === 1 ? [0, 0.001, 0.001] : [0, q ? 0.001 : 0.1],
    }))
    const ops = scripted(50, (_q, asks) => asks.map(a => a.ms.map(() => MOVES)))
    const read = async () => (await chains(ops, pairs, true, REF.CHAIN, 0, details)).kept[0]!.picks.get(1)
    expect(await read()).toBe(2)
    pairs[1]!.matrices = [T(0), second, first]
    expect(await read()).toBe(1)
    first[0] = 1
    first[2] = second[2]!
    expect(await read()).toBe(1)
  })

  it('uses the current ownership set directly for serial follows', async () => {
    const pairs = Array.from({ length: 8 }, (_, i) => ({ matrices: [T(0), T(4)], supports: [0, 0.1 - i / 1000] }))
    const ops = scripted(0, () => [])
    using iterations = vi.spyOn(Set.prototype, Symbol.iterator)
    const got = await chains(ops, pairs, false)
    const copies = iterations.mock.contexts.filter((s) => s instanceof Set && s.has('0 1')).length
    expect(got.follows).toHaveLength(8)
    expect(copies).toBe(0)
  })

  it.for([false, true])('retains a redraw-only tail but trims a tail containing a hold (reverse %s)', async (reverse) => {
    const labels = ['redraw', 'redraw', 'move', 'move', 'hold', 'redraw', 'redraw']
    if (reverse) labels.reverse()
    const pairs = labels.map(() => ({ matrices: [T(0), T(5)], supports: [1, 0.05] }))
    const ops = scripted(50, (q, asks) => asks.map((a) => a.ms.map(() =>
      labels[q] === 'move' ? MOVES : labels[q] === 'hold' ? [1, 0, 1, 1] : [0, 0, 0, 0])))
    using sort = vi.spyOn(Array.prototype, 'sort')
    const got = await follow(ops, pairs, 3, 1, new Set(), false)
    expect(sort).not.toHaveBeenCalled()
    expect([...got.chain.states.keys()]).toEqual(reverse ? [3, 4, 5, 6] : [0, 1, 2, 3])
  })

  it('separates the two previous states and all three candidate cases in numeric odds keys', async () => {
    const odds: Odds = new Map()
    const answers = [MOVES, [1, 0, 1, 1], [0, 0, 0, 0]]
    for (const first of answers) for (const second of answers) for (const last of [4, 9, undefined]) {
      const pairs = [4, 4, 4, last].map((x) => ({
        matrices: x === undefined ? [T(0)] : [T(0), T(x)], supports: x === undefined ? [1] : [1, 0.05],
      }))
      const ops = scripted(50, (q, asks) => asks.map((a) => a.ms.map(() => q === 1 ? first : q === 2 ? second : MOVES)))
      const got = await follow(ops, pairs, 0, 1, new Set(), true, undefined, 0, odds)
      expect(got.steps).toHaveLength(3)
    }
    // Three cases for each of nine histories, and the first question with no older state.
    expect(odds.size).toBe(28)
    expect([...odds.keys()].every(Number.isInteger)).toBe(true)
    expect([...odds.values()].reduce((n, x) => n + x.hold + x.move + x.redraw - 3, 0)).toBe(81)
  })

  it('of two candidates equally near the trend, the first is picked', async () => {
    const pairs = [0, 1].map(() => ({ matrices: [T(0), T(5), T(5)], supports: [1, 0.01, 0.01] }))
    const f = await follow(scripted(50, (_q, asks) => asks.map((a) => a.ms.map(() => MOVES))), pairs, 0, 1, new Set(), false)
    expect(f.chain.picks.get(1)).toBe(1)
  })
  it('strict: a candidate off the trend is taken only when _speeds\' vote puts the trend closer on under a third', async () => {
    const pairs = [0, 1].map(() => ({ matrices: [T(0), T(5), T(10)], supports: [1, 0.01, 0.01] }))
    const run = (closer: number) => follow(scripted(50, (_q, asks) => asks.map((a, i) => a.ms.map(() => (i === 1 ? [0, 0, closer, 0.2] : MOVES)))), pairs, 0, 1, new Set(['1 1']), true)
    expect((await run(0.34)).chain.picks.get(1)).toBeUndefined()
    expect((await run(0.33)).chain.picks.get(1)).toBe(2)
  })
  it('a pass ends where the region\'s sum is down to a tenth of the seed\'s decisive sum', async () => {
    const pairs = [0, 1].map(() => ({ matrices: [T(0), T(5)], supports: [1, 0.01] }))
    expect((await follow(scripted(10.5, (_q, asks) => asks.map((a) => a.ms.map(() => MOVES))), pairs, 0, 1, new Set(), false)).steps.length).toBe(1)
    expect((await follow(scripted(10, (_q, asks) => asks.map((a) => a.ms.map(() => MOVES))), pairs, 0, 1, new Set(), false)).steps.length).toBe(0)
  })
  it('_rigid: a median of steps exactly 0.8 of the holds\' is rigid (link2: no golden median lies on it)', async () => {
    // 0.8 * 0.625 is 0.5 in doubles: the holds' share 5 / 8, the steps' 1 / 2
    const pairs = [0, 1].map(() => ({ matrices: [T(0), T(5)], supports: [1, 0.01] }))
    const chain = { states: new Map<number, State>([[0, 'hold'], [1, 'move']]), picks: new Map([[1, 1]]), regions: new Map<number, number>() }
    const ops = (counts: [number, number][]): Ops<number> => ({ ...scripted(50, () => []), owned: async () => counts })
    expect((await rigidOf(ops([[5, 8], [1, 2]]), pairs, [chain]))[0]!.rigid).toBe(true)
    expect((await rigidOf(ops([[5, 8], [49, 100]]), pairs, [chain]))[0]!.rigid).toBe(false)
  })
  it('_rigid asks all chains together and assigns the readings in each chain’s state order', async () => {
    const pairs = [0, 1, 2].map(() => ({ matrices: [T(0), T(5), T(9)], supports: [1, 0.01, 0.02] }))
    const a = { states: new Map<number, State>([[1, 'move'], [0, 'hold']]), picks: new Map([[1, 1]]), regions: new Map<number, number>() }
    const b = { states: new Map<number, State>([[1, 'move'], [2, 'move'], [0, 'hold']]), picks: new Map([[1, 2], [2, 2]]), regions: new Map<number, number>() }
    const calls: number[][] = []
    const ops: Ops<number> = {
      ...scripted(50, () => []),
      owned: async (asks) => {
        calls.push(asks.map((x) => x.q))
        return asks.map((x) => [x.hold ? 8 : x.others[0]?.[2] === 9 ? 6 : 7, 10])
      },
    }
    expect(await rigidOf(ops, pairs, [])).toEqual([])
    const result = await rigidOf(ops, pairs, [a, b])
    expect(calls).toEqual([[1, 0, 1, 2, 0]])
    expect(result.map((x) => x.rigid)).toEqual([false, true])
    expect(result.map((x) => x.owned.map((o) => o.counts[0]))).toEqual([[6, 8], [7, 7, 8]])
  })
  it('checks every matrix without counting ownership on continuous chains, even between stepped ones', async () => {
    const pairs = [0, 1, 2].map(() => ({ matrices: [T(0), T(5), T(9)], supports: [1, 0.01, 0.02] }))
    const chain = (middle: State, k: number) => ({
      states: new Map<number, State>([[0, 'move'], [1, middle], [2, 'move']]),
      picks: new Map([[0, k], [2, k]]),
      regions: new Map<number, number>(),
    })
    const all = [chain('hold', 1), chain('redraw', 2), chain('hold', 1)]
    const asked: number[] = []
    const ops: Ops<number> = {
      ...scripted(50, () => []),
      owned: async (items) => items.map(({ q, hold }) => {
        asked.push(q)
        return [hold ? 4 : asked.length <= 3 ? 1 : 4, 5]
      }),
    }
    const checked: number[][] = []
    const result = await rigidOf(ops, pairs, all, (m) => checked.push(m))
    expect(asked).toEqual([0, 2, 1, 0, 2, 1])
    expect(result.map((r) => [r.rigid, r.owned.length])).toEqual([[false, 3], [true, 0], [true, 3]])
    expect(checked.map((m) => Math.round(m[2]!))).toEqual([9, 5, 5, 9, 9, 5, 5])
    expect((await rigidOf(ops, pairs, all))[1]!.owned).toHaveLength(3)
    await expect(rigidOf(ops, pairs, all, () => { throw new Error('invalid') })).rejects.toThrow('invalid')
  })
  it.for([false, true])('counts redraws and requires strictly more than half the steps before omitting ownership (majority %s)', async (majority) => {
    const pairs = Array.from({ length: 6 }, () => ({ matrices: [T(0), T(5), T(9)], supports: [1, 0.01, 0.0001] }))
    const states: State[] = ['move', 'hold', 'move', 'redraw', 'move', 'hold']
    const chain = {
      states: new Map(states.entries()), picks: new Map([[0, 1], [2, 1], [4, 1]]), regions: new Map<number, number>(),
    }
    const other = { states: new Map<number, State>([[4, 'move']]), picks: new Map([[4, 2]]), regions: chain.regions }
    const asked: number[] = []
    const ops: Ops<number> = {
      ...scripted(50, () => []),
      owned: async (items, skip) => {
        const answers: [number, number][] = []
        for (let i = 0; i < items.length;) {
          const { q, hold } = items[i++]!
          asked.push(q)
          answers.push([hold ? 5 : q === 0 || q === 2 || (majority && q === 3) ? 4 : 0, 5])
          i += skip?.(i, answers) ?? 0
        }
        return answers
      },
    }
    const checked: number[][] = []
    const live = await rigidOf(ops, pairs, [chain, other], (m) => checked.push(m))
    expect(asked).toEqual(majority ? [0, 2, 3] : [0, 2, 3, 4, 1, 5])
    expect(live[0]!.owned.map((o) => o.q)).toEqual(asked)
    expect(checked).toHaveLength(majority ? 4 : 0)
    expect(live[0]!.rigid).toBe(majority)
    expect(live[1]!.rigid).toBe(false)
    asked.length = 0
    const full = await rigidOf(ops, pairs, [chain, other])
    expect(asked).toEqual([0, 1, 2, 3, 4, 5])
    expect(full[0]!.rigid).toBe(majority)
    if (majority) {
      await expect(rigidOf(ops, pairs, [chain, other], (m) => {
        if (m === pairs[4]!.matrices[2]) throw new Error('invalid competitor')
      })).rejects.toThrow('invalid competitor')
    }
  })

  it('_rigid asks nothing of a chain too weak to be solved', async () => {
    const pairs = [0, 1].map(() => ({ matrices: [T(0), T(5), T(9)], supports: [1, 0.0002, 0.01] }))
    const chain = (k: number) => ({ states: new Map<number, State>([[0, 'move'], [1, 'move']]), picks: new Map([[0, k], [1, k]]), regions: new Map<number, number>() })
    const calls: number[] = []
    const ops: Ops<number> = { ...scripted(50, () => []), owned: async (asks) => { calls.push(asks.length); return asks.map(() => [3, 4]) } }
    const got = await rigidOf(ops, pairs, [chain(1), chain(2)])
    expect(calls).toEqual([2])
    expect(got.map((x) => [x.rigid, x.owned.length])).toEqual([[false, 0], [true, 2]])
  })
  it('skips identity-only pairs while checking whether another move can be reached', async () => {
    const pairs = Array.from({ length: 9 }, (_, q) => q === 0
      ? { matrices: [T(0), T(5)], supports: [1, 0.05] }
      : { matrices: [T(0)], supports: [1] })
    using reads = vi.spyOn(seed, 'shift')
    const result = await follow(scripted(50, () => []), pairs, 0, 1, new Set(), false, undefined, 3)
    expect(result.ends.forward).toBe('short')
    expect(result.steps).toEqual([])
    expect(reads.mock.calls.every(([m]) => pairs[0]!.matrices.includes(m))).toBe(true)
  })

  it('bounds overlap in both directions with the original tolerance even when scanning the shorter chain', () => {
    const pairs = Array.from({ length: 11 }, () => ({ matrices: [T(0), T(40), T(37.1)], supports: [0, 0.5, 0.5] }))
    const group = (n: number, k: number) => ({
      picks: new Map(Array.from({ length: n }, (_, q): [number, number] => [q, k])),
      states: new Map<number, State>(), regions: new Map<number, number>(),
    })
    const a = group(11, 1), b = group(10, 2)
    using reads = vi.spyOn(seed, 'shift')
    expect(agree(a, b, pairs)).toBe(true)
    expect(reads).toHaveBeenCalledTimes(16)
    reads.mockClear()
    expect(agree(b, a, pairs)).toBe(false)
    expect(reads).toHaveBeenCalledTimes(6)
    expect(agree(group(11, 2), group(10, 1), pairs)).toBe(false)
  })

  it('projects only shared moves and ignores disjoint chains beyond the join limit', () => {
    const pairs = Array.from({ length: 30 }, () => ({ matrices: [T(0), T(4)], supports: [0, 0.05] }))
    const group = (...indices: number[]) => ({
      picks: new Map(indices.map((q) => [q, 1])), states: new Map<number, State>(), regions: new Map<number, number>(),
    })
    using reads = vi.spyOn(seed, 'shift')
    expect(agree(group(0, 1, 2), group(20, 21, 22), pairs)).toBe(false)
    expect(reads).not.toHaveBeenCalled()
    expect(agree(group(0, 1, 2), group(2, 3, 4), pairs)).toBe(true)
    expect(reads).toHaveBeenCalledTimes(2)
  })

  it('joins a ten-pair gap in either order and tightens the limit for consecutive moves', () => {
    const pairs = Array.from({ length: 20 }, () => ({ matrices: [T(0), T(10), T(14)], supports: [0, 0.05, 0.05] }))
    const moves = (k: number, ...indices: number[]) => ({
      picks: new Map(indices.map((q) => [q, k])), states: new Map<number, State>(), regions: new Map<number, number>(),
    })
    const first = moves(1, 0, 2, 4)
    for (const [later, expected] of [
      [moves(1, 14, 15), true], [moves(1, 15, 16), false],
      [moves(2, 14, 16), true], [moves(2, 14, 15), false],
    ] as const) {
      expect(agree(first, later, pairs)).toBe(expected)
      expect(agree(later, first, pairs)).toBe(expected)
    }
    const steady = moves(1, 2, 3, 4)
    const spaced = moves(2, 14, 16, 18)
    expect(agree(steady, spaced, pairs)).toBe(false)
    expect(agree(spaced, steady, pairs)).toBe(false)
  })

  it('_agree: chains that move together on 80% of their common pairs follow one track, on 75% not', () => {
    const pairs = Array.from({ length: 5 }, () => ({ matrices: [T(0), T(5), T(9)], supports: [1, 0.01, 0.01] }))
    const ch = (ks: number[]) => ({ states: new Map(ks.map((_, q): [number, State] => [q, 'move'])), picks: new Map(ks.map((k, q): [number, number] => [q, k])), regions: new Map<number, number>() })
    expect(agree(ch([1, 1, 1, 1, 1]), ch([1, 1, 1, 1, 2]), pairs)).toBe(true)
    expect(agree(ch([1, 1, 1, 1]), ch([1, 1, 1, 2]), pairs.slice(0, 4))).toBe(false)
  })
})

describe('a follow that cannot come to three moves', () => {
  const HOLDS = [1, 0, 1, 1]
  /** the readings asked for a seed at pair 12 of 30 whose own motion is a candidate at the pairs `at` alone, on holds */
  const asked = async (at: number[]) => {
    const pairs = Array.from({ length: 30 }, (_, q) => ({ matrices: [T(0), T(q === 12 || at.includes(q) ? 4 : 400)], supports: [1, q === 12 ? 0.05 : 0.001] }))
    let n = 0
    const got = await chains(scripted(50, (_q, asks) => { n++; return asks.map((a) => a.ms.map(() => HOLDS)) }), pairs, false)
    expect(got.follows.map((f) => f.kept)).toEqual([false])
    return n
  }
  it('uses each lookahead once across holds and starts a fresh prediction after a move', async () => {
    const pairs = [4, 400, 400, 400, 400, 400, 400, 400, 6, 400, 7].map((x) => ({
      matrices: [T(0), T(x)], supports: [1, 0.05],
    }))
    const used = { has: vi.fn(() => false) }
    const ops = scripted(50, (q, asks) => asks.map((a) => a.ms.map(() => q === 8 || q === 10 ? MOVES : HOLDS)))
    const { steps, chain } = await follow(ops, pairs, 0, 1, used, false, undefined, REF.CHAIN)
    expect([...chain.picks.keys()]).toEqual([0, 8, 10])
    expect(steps[8]!.expected[0]).toBe(6)
    expect.soft(used.has).toHaveBeenCalledTimes(10)
    expect(new Set(steps.slice(0, 7).map((s) => s.m)).size).toBe(1)
  })

  it.for([0, 2])('reuses only the predicted regions on the measured path from seed %i', async (seed) => {
    const pairs = [4, 5, 4].map((dx) => ({ matrices: [T(0), T(dx)], supports: [1, 0.05] }))
    for (const vote of [MOVES, HOLDS, [0, 0, 0, 0]]) {
      const run = async (reuse: boolean) => {
        const ops = scripted(50, (_q, asks) => asks.map((a) => a.ms.map(() => vote)))
        let carries = 0, keeps = 0
        const taken = new Set<number>(), discard = vi.fn()
        ops.carry = (r, m) => { carries++; return r * 13 + m[2]! }
        ops.keep = (r, q) => { keeps++; return r * 23 + q + 100 }
        ops.ahead = {
          room: () => 32,
          ask: (now, predict, retain) => {
            if (reuse) expect(retain).toBe(true)
            return Promise.all([now, ...predict()].map(({ q, region, asks }) => ops.ask(q, region, asks)))
          },
          adopt: reuse ? (r) => taken.add(r) : undefined, discard,
        }
        const result = await follow(ops, pairs, seed, 1, new Set(), false)
        expect(discard).toHaveBeenCalledTimes(2)
        return { result, carries, keeps, taken }
      }
      const full = await run(false), live = await run(true)
      expect(live.result).toEqual(full.result)
      expect(live.taken.has(live.result.chain.regions.get(1)!)).toBe(true)
      expect(live.carries).toBeLessThan(full.carries)
      expect(live.keeps).toBe(full.keeps - Number(vote === MOVES))
    }
  })

  it('uses a backward vote region again only for a redraw without predictions', async () => {
    const pairs = [5, 4].map((dx) => ({ matrices: [T(0), T(dx)], supports: [1, 0.05] }))
    for (const vote of [MOVES, HOLDS, [0, 0, 0, 0]]) {
      const ops = scripted(50, (_q, asks) => asks.map((a) => a.ms.map(() => vote)))
      const carry = vi.fn((_r: number, m: number[]) => m[2]!)
      ops.carry = carry
      ops.ahead = { room: () => 0, ask: async () => [], adopt: () => {} }
      const { chain } = await follow(ops, pairs, 1, 1, new Set(), false, -1)
      const state = vote === MOVES ? 'move' : vote === HOLDS ? 'hold' : 'redraw'
      expect(carry).toHaveBeenCalledTimes(state === 'redraw' ? 1 : 2)
      if (state !== 'move') expect(chain.regions.get(0)).toBeCloseTo(state === 'redraw' ? -4 : 0)
    }
  })

  it('shares a predicted plan across a hold and redraw, preserving tied order and distinct regions', async () => {
    const pairs = [4, 5, 400].map((x) => ({ matrices: [T(0), T(x)], supports: [1, 0.05] }))
    const ops = scripted(50, (_q, asks) => asks.map((a) => a.ms.map(() => HOLDS)))
    ops.carry = (r, m) => r + m[2]!
    ops.keep = (r) => r + 1000
    const used = { has: vi.fn((_key: string) => false) }
    const predicted: number[][] = []
    ops.ahead = { room: () => 32, ask: async (now, predict) => {
      const later = predict()
      for (const x of later) predicted.push([x.region, x.asks[0]!.ms[0]![2]!])
      return Promise.all([now, ...later].map(({ q, region, asks }) => ops.ask(q, region, asks)))
    } }
    const { steps } = await follow(ops, pairs, 0, 1, used, false)
    expect(predicted.map(([region]) => region)).toEqual([4, 8, 1009])
    expect(predicted.slice(0, 2)).toEqual([[4, 4], [8, 4]])
    expect(predicted[2]![1]).toBeCloseTo(6, 10)
    expect(used.has.mock.calls.map(([key]) => key)).toEqual(['1 1', '2 1', '2 1'])
    expect(steps.map((s) => s.state)).toEqual(['hold', 'hold'])
  })

  it('predicts from the previous states without copying a whole map for each branch', async () => {
    const pairs = Array.from({ length: 16 }, () => ({ matrices: [T(0), T(4)], supports: [1, 0.05] }))
    const ops = scripted(50, (_q, asks) => asks.map((a) => a.ms.map(() => MOVES)))
    const plain = await follow(ops, pairs, 0, 1, new Set(), false)
    let predicted = 0
    ops.ahead = { room: () => 32, ask: async (now, predict) => {
      const later = predict()
      predicted += later.length
      return Promise.all([now, ...later].map(({ q, region, asks }) => ops.ask(q, region, asks)))
    } }
    using iteration = vi.spyOn(Map.prototype, Symbol.iterator)
    const packed = await follow(ops, pairs, 0, 1, new Set(), false)
    const copies = iteration.mock.contexts.filter((m) => m instanceof Map && (m.get(0) === 'move' || Array.isArray(m.get(0)))).length
    expect(packed).toEqual(plain)
    expect(predicted).toBeGreaterThan(10)
    expect(copies).toBe(0)
  })

  it.for(['hold', 'redraw'] as const)('predicts the return from the seed after a %s without scanning all moves', async (gap) => {
    const pairs = Array.from({ length: 37 }, (_, q) => ({
      matrices: [T(0), T(4 + q * q / 1024)], supports: [1, 0.05],
    }))
    const ops = scripted(50, (q, asks) => asks.map((a) => a.ms.map(() => {
      if (q === 19) return gap === 'hold' ? HOLDS : [0, 0, 0, 0]
      return q % 13 === 0 ? HOLDS : q % 7 === 0 ? [0, 0, 0, 0] : MOVES
    })))
    using keys = vi.spyOn(Map.prototype, 'keys')
    const { steps } = await follow(ops, pairs, 18, 1, new Set(), true)
    const scans = keys.mock.contexts.filter((m) => m instanceof Map && Array.isArray(m.get(18)))
    expect(scans).toHaveLength(0)
    expect(steps).toHaveLength(36)
    expect(steps.find((s) => s.q === 17)!.ones).toBe(gap === 'redraw')
    const moves = new Map([[18, seed.shift(pairs[18]!.matrices[1]!)]])
    const states = new Map<number, State>([[18, 'move']])
    for (const { q, state, expected, ones } of steps) {
      expect(fit(moves, q, states)).toEqual({ expected, ones })
      if (state === 'snap back') throw new Error('unexpected reversal')
      if (state === 'move') moves.set(q, seed.shift(pairs[q]!.matrices[1]!))
      states.set(q, state)
    }
  })

  it('predicts past the last two moves in either direction across holds and redraws', async () => {
    const pairs = Array.from({ length: 37 }, (_, q) => ({ matrices: [T(0), T(4 + q * q / 512)], supports: [1, 0.05] }))
    const answer = (q: number) => q % 11 === 1 ? HOLDS : q % 11 === 4 ? [0, 0, 0, 0] : MOVES
    const ops = scripted(50, (q, asks) => asks.map((a) => a.ms.map(() => answer(q))))
    const plain = await follow(ops, pairs, 18, 1, new Set(), true)
    const predicted = new Set<number>()
    ops.ahead = { room: () => 32, ask: async (now, predict) => {
      const later = predict()
      for (const p of later) predicted.add(p.q)
      return Promise.all([now, ...later].map(({ q, region, asks }) => ops.ask(q, region, asks)))
    } }
    const ahead = await follow(ops, pairs, 18, 1, new Set(), true)
    expect(ahead).toEqual(plain)
    expect(ahead.steps).toHaveLength(36)
    expect(predicted.has(0) && predicted.has(36)).toBe(true)
    expect(ahead.steps.find((s) => s.q === 17)!.ones).toBe(true)
  })

  it('asks nothing where no pair in reach has a candidate to move with', async () => {
    expect(await asked([])).toBe(0)
    expect(await asked([12 + REF.STILL + 1, 12 - REF.STILL - 1])).toBe(0)
  })
  it('goes on while one pair in reach has a candidate, of this pass or the one to come', async () => {
    expect(await asked([12 + REF.STILL])).toBe(REF.STILL)
    expect(await asked([12 - REF.STILL])).toBe(2 * REF.STILL)
    expect(await asked([13])).toBe(1)
  })
  it.for([false, true])('is dropped when followed to its end too, and no other follow ends early (strict %s)', async (strict) => {
    const roll = (...of: number[]) => of.reduce((h, x) => Math.imul(h ^ Math.round(x * 64), 0x9e3779b1) ^ (h >>> 15), 0x811c9dc5) >>> 0
    const chance = (...of: number[]) => (roll(...of, 7) >>> 8) / 2 ** 24
    let whole = 0, read = 0, kept = 0
    for (let shot = 0; shot < 60; shot++) {
      const pairs = Array.from({ length: 24 }, (_, q) => {
        const trend = 6 + shot % 5 * 0.2 * q, xs = [trend + chance(shot, q, 1) - 0.5, 24 * chance(shot, q, 2) - 12, 24 * chance(shot, q, 3) - 12]
        const list = xs.filter((_, k) => chance(shot, q, 4, k) < 0.5)
        return { matrices: [T(0), ...list.map(T)], supports: [1, ...list.map((_, k) => 0.02 * chance(shot, q, 5, k))] }
      })
      const ops = scripted(50, (q, asks) => asks.map((a, i) => a.ms.map((m) => {
        const x = chance(shot, q, m[2]!, i)
        return x < 0.3 ? HOLDS : x < 0.8 ? MOVES : [0, 0, 1, 1]
      })))
      const used = new Set<string>()
      for (const [, p, k] of seedsOf(pairs)) {
        if (used.has(`${p} ${k}`)) continue
        const all = await follow(ops, pairs, p, k, used, strict), got = await follow(ops, pairs, p, k, used, strict, undefined, REF.CHAIN)
        const chain = all.chain.picks.size >= REF.CHAIN
        if (chain) expect(got).toEqual(all)
        expect(got.steps).toEqual(all.steps.slice(0, got.steps.length))
        expect(got.chain.picks).toEqual(all.chain.picks)
        whole += all.steps.length
        read += got.steps.length
        kept += Number(chain)
        used.add(`${p} ${k}`)
        if (chain) for (const [q, c] of all.chain.picks) used.add(`${q} ${c}`)
      }
    }
    expect(kept).toBeGreaterThan(50)
    expect(read).toBeLessThan(0.9 * whole)
  })
})

describe.skipIf(!CASES.length).for(CASES)('the golden shot %s, replayed', (name) => {
  it('every follow, state, pick and region, the merge and _rigid: the reference\'s', { timeout: 300_000 }, async () => {
    const c = caseOf(name)
    const arrays = arraysOf(name)
    const pairs = pairsOf(c)
    expect(seedsOf(pairs).map(([s, p, k]) => [p, k, s])).toEqual(c.seeds)
    const { ops, off } = replayOf(c, arrays)
    const got = await chains(ops, pairs, c.strict)
    expect(off).toEqual([])
    const want = c.follows.filter((f) => f.steps)
    expect(got.follows.map((f) => [f.p0, f.k0, f.kept])).toEqual(want.map((f) => [f.p0, f.k0, f.kept]))
    got.follows.forEach((f, i) => {
      const w = want[i]!
      if (f.kept) {
        expect(asG(f.chain), `follow ${i}`).toEqual(w.chain)
        expect([f.ends.forward, f.ends.backward], `follow ${i} ends`).toEqual([w.ends!.forward!.why, w.ends!.backward!.why])
      } else expect(asG(f.chain).picks, `follow ${i}`).toEqual(w.chain!.picks)
      // one that is dropped may end before the reference's
      expect(f.steps.map((s) => [s.q, s.state, s.cands]), `follow ${i} steps`).toEqual(w.steps!.slice(0, f.kept ? undefined : f.steps.length).map((s) => [s.q, s.state, s.cands]))
      f.steps.forEach((s, k) => {
        const r = w.steps![k]!
        expect(s.ones).toBe(r.ones)
        s.expected.forEach((v, j) => expect(Math.abs(v - r.expected[j]!), `follow ${i} step ${k}`).toBeLessThanOrEqual(1e-9 * Math.max(1, Math.abs(r.expected[j]!))))
        // (wire3: 1877-894's tol, 1 + 0.05 x its largest expected shift, lay 1.09e-12 off its record at the gate of 13a529e)
        // tol follows `expected`, which the line above holds within 1e-9 of its size: so tol within 0.05 x that
        expect(Math.abs(s.tol - r.tol)).toBeLessThanOrEqual(0.05e-9 * Math.max(1, ...r.expected.map(Math.abs)))
        expect([...s.off.keys()].map(String)).toEqual(Object.keys(r.off))
      })
    })
    expect(got.kept.map(asG)).toEqual(c.kept)
    expect(got.merged.map(asG)).toEqual(c.merged)
    expect(got.agrees).toEqual(c.agrees)
    const rigid = await rigidOf(ops, pairs, got.merged)
    expect(off).toEqual([])
    rigid.forEach((r, i) => {
      const w = c.rigid[i]!, weak = w.support < REF.WEAK
      expect(Math.abs(r.support - w.support)).toBeLessThanOrEqual(1e-15)
      expect(r.rigid).toBe(!weak && w.rigid)
      expect(r.owned.map((o) => o.value)).toEqual(weak ? [] : w.owned.map((o) => o.value))
    })
  })
})
