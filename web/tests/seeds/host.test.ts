/// <reference types="node" />
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it, vi } from 'vite-plus/test'

import type { Matrix, Slot } from '../../src/seeds/host.ts'

import { f32, POINTS } from '../../src/host.ts'
import { cover, dedupe, hann, matrixOf, moves, quantile, rank, rankInt, reachOf, SCALES, seedsOf, shift, sixOf, SLOTS, sumToF32, translation, weakest, WINDOWS, zoomStart } from '../../src/seeds/host.ts'

// The host's numbers of the seeds against the reference's own (tests/golden/constants.json, tools/golden.py constants).

type Constants = {
  scales: string[], hann: Record<string, number[]>, windows: number[][], tracks: Record<string, unknown>
  quantiles: { n: number, lo: number, hi: number, vlo: number, vhi: number, q: number }[]
  dedupe: { shot: number, pair: number, found: number[][], zoom: number[], seeds: [string, number[]][] }[]
}
const constants = JSON.parse(readFileSync(join(import.meta.dirname, '..', 'golden', 'constants.json'), 'utf8')) as Constants
const bits = (x: number) => new Uint32Array(new Float32Array([x]).buffer)[0]!
const fromBits = (b: number) => new Float32Array(new Uint32Array([b]).buffer)[0]!

describe('the scale search and the windows are the reference\'s', () => {
  it('the 41 scales are Python\'s doubles', () => {
    expect(SCALES.map((k) => String(k))).toEqual(constants.scales.map((k) => String(Number(k))))
  })

  it('the 24 windows: rows, columns, peaks kept and least height', () => {
    expect(WINDOWS.map((w) => [w.r0, w.r0 + w.h, w.c0, w.c0 + w.w, w.count, w.least])).toEqual(constants.windows)
    expect(SLOTS).toBe(64)
  })

  // the card's cosine is not the host's: CUDA's cosf is within 2 units in its last place of the cosine (times 0.5,
  // at most 2^-24 off), which near the window's ends, where 0.5 - 0.5 cos cancels, is several units of the value
  it('the Hann windows are the card\'s but for one unit of the cosine, on at most 110 entries a length', () => {
    for (const [n, want] of Object.entries(constants.hann)) {
      const have = hann(Number(n))
      let off = 0
      for (let k = 0; k < have.length; k++) {
        expect(Math.abs(have[k]! - fromBits(want[k]!))).toBeLessThanOrEqual(2 ** -24)
        if (bits(have[k]!) !== want[k]) off++
      }
      expect(off).toBeGreaterThan(0)
      expect(off).toBeLessThanOrEqual(110)
    }
  })
})

describe('the threshold\'s quantile is torch\'s', () => {
  it('the rank in 32 bit integers equals the rank in doubles for every count up to POINTS', () => {
    for (let n = 1; n <= POINTS; n++) {
      const a = rank(n), b = rankInt(n)
      if (a.lo !== b.lo || a.hi !== b.hi) throw new Error(`n ${n}: ${JSON.stringify(a)} against ${JSON.stringify(b)}`)
    }
  })

  it('a float32 product for the rank gives another order statistic at n = 131802', () => {
    const n = 131802
    expect(Math.floor(f32(f32(0.995) * (n - 1)))).not.toBe(rank(n).lo)
  })

  it('the fused lerp of the two order statistics gives torch.quantile(x, 0.995) on the card, every list', () => {
    for (const q of constants.quantiles) {
      expect(rank(q.n)).toMatchObject({ lo: q.lo, hi: q.hi })
      expect(bits(quantile(q.n, fromBits(q.vlo), fromBits(q.vhi)))).toBe(q.q)
    }
  })

  it('a sum rounded once to float32 sees the side of a tie that a second rounding loses', () => {
    const tie = 1 + 2 ** -24
    expect(sumToF32(tie, 2 ** -60)).toBe(1 + 2 ** -23)
    expect(sumToF32(tie, -(2 ** -60))).toBe(1)
    expect(sumToF32(tie, 0)).toBe(1)
  })
})

describe('the seeds of a pair are the reference\'s', () => {
  it('from the slots that pass their least and the zoom: the same models and matrices, in the same order', () => {
    expect(constants.dedupe.length).toBe(100)
    const mismatched: string[] = []
    for (const c of constants.dedupe) {
      const slots: Slot[] = Array.from({ length: 64 }, (): Slot => [0, 0, -1])
      for (const [i, dx, dy, v] of c.found) slots[i!] = [f32(dx!), f32(dy!), f32(v!)]
      const have = seedsOf(slots, c.zoom)
      const want = c.seeds.map(([model, matrix]) => ({ model, matrix }))
      if (JSON.stringify(have) !== JSON.stringify(want)) mismatched.push(`${c.shot}:${c.pair}`)
    }
    expect(mismatched).toEqual([])
    expect(constants.dedupe.filter((c) => c.seeds.at(-1)![0] === 'similarity').length).toBeGreaterThan(10)
    expect(constants.dedupe.filter((c) => c.seeds.at(-1)![0] !== 'similarity').length).toBeGreaterThan(10)
  })

  it('of two within 0.6 px the higher is kept; 0.6 px apart both are; equal heights in slot order', () => {
    const z = [1.5, 0, 0, 0, 1.5, 0, 0, 0, 1]
    const slots = (list: [number, number, number][]): Slot[] => Array.from({ length: 64 }, (_, i): Slot => list[i] ?? [0, 0, -1])
    expect(seedsOf(slots([[5, 0, 0.5], [5.25, 0, 0.6]]), z).map((s) => s.matrix[2])).toEqual([0, 10.5, 0])
    expect(seedsOf(slots([[5, 0, 0.5], [f32(5.3), 0, 0.6]]), z).map((s) => s.matrix[2])).toEqual([0, 2 * f32(5.3), 10, 0])
    expect(seedsOf(slots([[5, 0, 0.5], [5.25, 0, 0.5]]), z).map((s) => s.matrix[2])).toEqual([0, 10, 0])
  })

  it('stops reading positions once the surviving translations fill the list', () => {
    const slots = Array.from({ length: 64 }, (_, i): Slot => [i + 1, 0, 0.5])
    const read = vi.fn(() => 12)
    Object.defineProperty(slots[11]!, 0, { get: read })
    const got = seedsOf(slots, translation(22, 0))
    expect(got.map((s) => s.matrix[2])).toEqual([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22])
    expect(read).not.toHaveBeenCalled()
  })

  it('keeps the rounding at both ends of a translated axis', () => {
    const slots: Slot[] = [[-8.2, 0, 0.5], [-7.9, 0, 0.5]]
    expect(Math.abs(-16.4 + 15.8)).toBeLessThan(0.6)
    expect(Math.abs((1919 - 16.4) - (1919 - 15.8))).toBeGreaterThan(0.6)
    expect(seedsOf(slots, translation(0, 0)).map((s) => s.matrix[2])).toEqual([0, -16.4, -15.8])
    expect(shift(translation(-0, -0))).toEqual(Array(8).fill(0))
    const tiny = 2 ** -45
    expect(shift(translation(tiny, -tiny))).toEqual([tiny, -tiny, 0, -tiny, tiny, 0, 0, 0])
  })

  it('limits the translations before testing the zoom, breaking score ties in slot order', () => {
    const slots: Slot[] = Array.from({ length: 64 }, (_, i): Slot => [i + 1, 0, i === 13 ? 1 : 0.5])
    const zoom = translation(22, 0)
    const got = seedsOf(slots, zoom)
    expect(got.map((s) => s.matrix[2])).toEqual([0, 28, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22])
    expect(got.at(-1)!.model).toBe('similarity')
    expect(seedsOf(slots, zoom, 0)).toEqual([{ model: 'similarity', matrix: zoom }])
    expect(seedsOf(slots, translation(20, 0)).at(-1)!.model).toBe('translation')
  })

  it('a zoom within 0.6 px of the identity is dropped', () => {
    const slots: Slot[] = Array.from({ length: 64 }, (): Slot => [0, 0, -1])
    expect(seedsOf(slots, [1.0003, 0, -0.2, 0, 1.0003, -0.1, 0, 0, 1]).map((s) => s.model)).toEqual(['identity'])
    expect(seedsOf(slots, [1.001, 0, -0.2, 0, 1.001, -0.1, 0, 0, 1]).map((s) => s.model)).toEqual(['identity', 'similarity'])
  })

  it('two seeds exactly 0.6 px apart at a corner are both kept: within means under 0.6', () => {
    expect(dedupe([translation(0, 0), translation(0.6, 0)], [Infinity, 1])).toEqual([0, 1])
    expect(dedupe([translation(0, 0), translation(0.59, 0)], [Infinity, 1])).toEqual([0])
  })

  it('dedupe keeps the identity first whatever its score', () => {
    expect(dedupe([translation(0, 0), translation(0.1, 0), translation(3, 0)], [-5, 1, 2])).toEqual([0, 2])
  })
})

describe('six numbers about the centre', () => {
  it('give back a full resolution matrix, and a translation of 2 dx is (1, 0, dx / 480, 0, 1, dy / 480)', () => {
    const m: Matrix = [1.01, -0.002, 3.5, 0.002, 1.01, -7.25, 0, 0, 1]
    const back = matrixOf(sixOf(m))
    for (let i = 0; i < 9; i++) expect(Math.abs(back[i]! - m[i]!)).toBeLessThan(2e-4)
    expect(sixOf(translation(2 * 3.75, 2 * -1.5))).toEqual([1, 0, f32(3.75 / 480), 0, 1, f32(-1.5 / 480)])
  })

  it('a zoom\'s start moves the centre by the shift of its surface, scaled', () => {
    const six = zoomStart(1.1, 2, -3)
    const m = matrixOf(six)
    // the quarter frame's centre (239.5, 134.5) is the full frame's (959.5, 539.5)
    expect(Math.abs(m[0]! * 959.5 + m[2]! - (959.5 + 4 * 1.1 * 2))).toBeLessThan(1e-3)
    expect(Math.abs(m[4]! * 539.5 + m[5]! - (539.5 + 4 * 1.1 * -3))).toBeLessThan(1e-3)
  })
})

describe('the cover, the pruning and the reach on counts', () => {
  // points of each pattern of c_k, against the greedy cover made point by point as tracks._cover makes it
  const brute = (points: number[], k: number) => {
    let covered = points.map((p) => (p & 1) !== 0)
    const steps: [number, number][] = []
    for (let s = 0; s < k - 1; s++) {
      const gains = Array.from({ length: k }, (_, j) => points.filter((p, i) => (p >> j) & 1 && !covered[i]).length)
      const b = gains.indexOf(Math.max(...gains))
      steps.push([b, gains[b]!])
      covered = covered.map((c, i) => c || ((points[i]! >> b) & 1) !== 0)
    }
    return steps
  }

  it('the steps on a table of patterns equal the steps point by point', () => {
    let seed = 7
    const random = () => (seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff
    for (let trial = 0; trial < 40; trial++) {
      const k = 2 + (trial % 6)
      const points = Array.from({ length: 3000 }, () => Math.floor(random() * (1 << k)) & Math.floor(random() * (1 << k)))
      const table = Array.from({ length: 1 << k }, () => 0)
      for (const p of points) table[p]!++
      expect(cover(table, k, 0).steps).toEqual(brute(points, k))
    }
  })

  it('visits only uncovered patterns and preserves all twelve diagnostic steps', () => {
    const points = [1, 1 | 4096, 2 | 4, 4, 8, 16, 16 | 4096, 4096]
    let reads = 0
    const table = new Proxy(Array.from({ length: 1 << 13 }, () => 0), {
      get: (t, p) => {
        if (p !== 'length') reads++
        return Reflect.get(t, p)
      },
    })
    for (const p of points) table[p]!++
    reads = 0
    expect(cover(table, 13).steps).toEqual(brute(points, 13))
    expect(reads).toBeLessThan(1 << 13)
  })

  it('a candidate gaining 1037 points is taken, 1036 ends the cover; taken ones come back ascending', () => {
    const table = Array.from({ length: 8 }, () => 0)
    table[0b100] = 5000
    table[0b010] = 1037
    expect(cover(table, 3).keep).toEqual([0, 1, 2])
    table[0b010] = 1036
    expect(cover(table, 3)).toEqual({ steps: [[2, 5000], [1, 1036]], keep: [0, 2] })
  })

  it('the weakest is the first of least support after the identity, dropped under 1037 points', () => {
    expect(weakest([10, 5000, 900, 900])).toBe(2)
    expect(weakest([10, 5000, 1037])).toBeUndefined()
    expect(weakest([10, 1036, 5000])).toBe(1)
    expect(weakest([10])).toBeUndefined()
  })

  it('a pick moves at 5185 points of gain, not at 5184', () => {
    expect(moves(5185)).toBe(true)
    expect(moves(5184)).toBe(false)
  })

  it('the reach is the mean over every linked pair of its strongest moving share', () => {
    expect(reachOf([undefined, 5184, undefined, 2592])).toBe((f32(5184 / POINTS) + f32(2592 / POINTS)) / 4)
  })
})
