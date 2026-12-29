import { describe, expect, it } from 'vite-plus/test'

import type { Matrix } from '../../src/record/track.ts'

import { H, W } from '../../src/host.ts'
import { edgeOf } from '../../src/gate/policy.ts'
import { areasOf, bandsOf, filledPieces, foreseen, gaussian, matchOf, pairAt, REACH_WORDS, readBands, startsOf } from '../../src/gate/seam.ts'
import { packReadings } from '../../src/record/readings.ts'
import { moveOf } from '../../src/render/host.ts'
import { translation } from '../render/plans.ts'

describe('the pieces of frame n that a fill reaches', () => {
  it('the last two pieces overlap for eight rows on a vertical side', () => {
    expect(startsOf(0)).toEqual([...Array.from({ length: 16 }, (_, k) => 64 * k), H - 64])
    expect(startsOf(1)).toEqual(startsOf(0))
    expect(startsOf(2)).toEqual(Array.from({ length: 30 }, (_, k) => 64 * k))
    expect(startsOf(3)).toEqual(startsOf(2))
    expect(startsOf(2).at(-1)).toBe(W - 64)
  })

  it('each side of every frame fits in its own 30 words, including both ends of the range', () => {
    const slots = new Set<number>()
    for (let d = -12; d <= 12; d++) for (const side of [0, 1, 2, 3] as const) {
      const at = pairAt(28, 28 + d, side)
      for (let k = 0; k < 30; k++) slots.add(at + k)
    }
    expect(slots.size).toBe(REACH_WORDS)
    expect([Math.min(...slots), Math.max(...slots)]).toEqual([0, REACH_WORDS - 1])
  })

  it('reads side by side in the order of the fill, retaining both pieces in the overlap', () => {
    const p = translation(6)
    const words = new Uint32Array(REACH_WORDS)
    words[pairAt(6, 5, 1) + 15] = 7
    words[pairAt(6, 5, 1) + 16] = 9
    words[pairAt(6, 7, 1)] = 3
    words[pairAt(6, 7, 2) + 29] = 18
    expect(filledPieces(p, words, 4)).toEqual([
      { m: 7, side: 1, start: 0, depth: 3 },
      { m: 5, side: 1, start: 960, depth: 7 },
      { m: 5, side: 1, start: 1016, depth: 9 },
      { m: 7, side: 2, start: 1856, depth: 18 },
    ])
    expect(() => filledPieces(p, words, 3)).toThrow('4 pieces')
    words[pairAt(6, 3, 3)] = 5
    expect(() => filledPieces(p, words, 5)).toThrow('4 pieces')
    expect(() => filledPieces(p, words.subarray(1), 4)).toThrow('reach')
  })

  it('reads each pair once per frame, reuses the previous batch and drops it after the frame changes', () => {
    const a = translation(6), b = translation(8)
    const one = { m: 7, side: 1 as const, start: 0, depth: 3 }
    const two = { ...one, start: 64 }
    const other = { ...one, side: 3 as const }
    const batch = bandsOf([a, a, b], [[one, two], [two, other], [one]])
    expect(batch.map(({ n, m, side }) => [n, m, side])).toEqual([[6, 7, 1], [6, 7, 3], [8, 7, 1]])
    expect(bandsOf([a, a], [[one, two], [other]], batch.slice(0, 1))).toEqual(batch.slice(1, 2))
    expect(bandsOf([b], [[one]], batch.slice(0, 2))).toEqual(batch.slice(2))
    expect(bandsOf([a], [[]])).toEqual([])
  })
})

describe('the bands that a plan will need', () => {
  const by = (dx: number, dy: number): Matrix => [1, 0, dx, 0, 1, dy, 0, 0, 1]
  /** The [frame, side] pairs foreseen for a lead read through `a` and the frames around it, in their order. */
  const pairs = (a: Matrix, others: [m: number, a: Matrix][], own = 0) => {
    const plan = { ...translation(6), own, lead: moveOf(a), candidates: others.map(([m, b]) => ({ m, move: moveOf(b), judge: moveOf(b) })) }
    return bandsOf([plan], [foreseen(plan)]).map(({ m, side }) => [m, side]).toSorted(([m, side], [n, other]) => side! - other! || m! - n!)
  }

  it('skips projecting the lead when only history remains to check', () => {
    const plan = translation(6)
    const lead = { ...plan.lead, get r(): Matrix { throw new Error('projected an empty fill') } }
    expect(foreseen({ ...plan, lead, candidates: [], borderHistory: plan.candidates })).toEqual([])
  })

  it('takes frame after frame while each shows more of a side, up to one that shows it all', () => {
    for (const [side, move] of [(d: number) => by(-d, 0), (d: number) => by(d, 0), (d: number) => by(0, -d), (d: number) => by(0, d)].entries()) {
      expect(pairs(move(20), [[7, move(12)], [5, move(28)], [8, move(12)], [9, move(4)], [10, move(-4)], [11, move(-12)]])).toEqual([[7, side], [9, side], [10, side]])
    }
    expect(pairs(by(3.25, -2.5), [[7, by(1.5, 0)], [5, by(-4, -2)]])).toEqual([[5, 1], [7, 1], [7, 2]])
  })

  it('needs none where the picture covers the output, give or take its rounding, or the side keeps its own edge', () => {
    expect(pairs(by(0, 0), [[7, by(-3, 0)]])).toEqual([])
    expect(pairs(by(1e-9, -1e-9), [[7, by(0, 0)]])).toEqual([])
    expect(pairs(by(20, -8), [[7, by(0, 0)]])).toEqual([[7, 1], [7, 2]])
    expect(pairs(by(20, -8), [[7, by(0, 0)]], 1 << 1)).toEqual([[7, 2]])
  })

  it('follows the corners of a turned picture, each to a frame that has that place', () => {
    const lean = 0.02, turned: Matrix = [1, lean, -lean * H / 2, 0, 1, 0, 0, 0, 1]
    // the lower right corner lies below frame 7
    expect(pairs(turned, [[7, by(0, 3)], [8, by(0, 0)]])).toEqual([[7, 0], [8, 1]])
  })

  it('finds a frame that shows only the middle of a side', () => {
    const near: Matrix = [1.01, 0, -0.01 * (W - 1), 0, 1.01, -0.01 * (H - 1) / 2, 0, 0, 1]
    expect(pairs(by(30, 0), [[7, near], [8, by(0, 0)]])).toEqual([[7, 1], [8, 1]])
  })
})

describe('the side of m placed against n', () => {
  it('blur covers the band, its bilinear neighbours and the outer sample of the last step, before a perspective turn', () => {
    const a = [1.06, 0.09, 24, 0.02, 0.96, 7, 0.00001, 0.00002, 1]
    for (const side of [0, 1, 2, 3] as const) for (const search of [false, true]) {
      const { own, other } = areasOf(side, a, search)
      const r = search ? 18 : 0
      expect(own[2] * own[3]).toBe((search ? 17 : 16) * (side < 2 ? H : W))
      for (let l = 0; l < (side < 2 ? H : W); l += 17) for (const d of [0, 15]) {
        for (const dx of [-r, r]) for (const dy of [-r, r]) {
          const x = [d, W - 1 - d, l, l][side]! + dx, y = [l, l, d, H - 1 - d][side]! + dy
          const z = a[6]! * x + a[7]! * y + a[8]!
          const u = (a[0]! * x + a[1]! * y + a[2]!) / z, v = (a[3]! * x + a[4]! * y + a[5]!) / z
          if (u >= 0 && u <= W - 1 && v >= 0 && v <= H - 1) {
            expect(Math.floor(u) >= other[0] && Math.ceil(u) < other[0] + other[2]).toBe(true)
            expect(Math.floor(v) >= other[1] && Math.ceil(v) < other[1] + other[3]).toBe(true)
          }
        }
      }
    }
    expect(areasOf(0, [1, 0, 0, 0, 1, 0, 0, -0.01, 1], true).other).toEqual([0, 0, W, H])
  })

  it('the blur is symmetric, cuts off at three sigma and preserves a constant', () => {
    for (const [sigma, radius] of [[0.7, 3], [1.5, 5], [3, 9]] as const) {
      const g = gaussian(sigma)
      expect(g.length).toBe(radius + 1)
      expect(g[0]! + 2 * g.slice(1).reduce((a, b) => a + b, 0)).toBeCloseTo(1, 6)
      expect(g[1]! / g[0]!).toBeCloseTo(Math.exp(-1 / (2 * sigma ** 2)), 6)
    }
  })

  it('a full search must finish every piece and can only return a shift with half the piece covered', () => {
    const p = [{ n: 4, m: 3, side: 1 as const }]
    const words = new Float32Array(60 * 4)
    for (let j = 0; j < 17; j++) words.set([3.7894, 1.07896, 512, j + 1], 4 * j)
    expect(readBands(p, words, true)[0]!.pieces[0]).toEqual({ reading: 1.079, mismatch: 3.789, searched: true })
    expect(() => readBands(p, words, false)).toThrow('reading')
    words[2] = 511
    expect(() => readBands(p, words, true)).toThrow('reading')
    words[1] = -1
    expect(readBands(p, words, true)[0]!.pieces[0]!.reading).toBeNull()
    words[4 * 16 + 3] = -17
    expect(() => readBands(p, words, true)).toThrow('piece 16 unwritten')
    // a band that nothing asks for is not read, and does not move the others
    const other = { ...p[0]!, m: 5 }
    for (let j = 30; j < 47; j++) words.set([2.5, -1, 1024, j + 1], 4 * j)
    expect(readBands([...p, other], words, true, 0, [other]).map(({ m, pieces }) => [m, pieces.length, pieces[0]!.mismatch])).toEqual([[5, 17, 2.5]])
  })

  it('omits only shifts below the noise margin in a live search, at every edge depth', () => {
    const pair = { n: 4, m: 3, side: 1 as const }, tau = 3.26327
    const words = new Float32Array(30 * 4)
    for (let j = 0; j < 17; j++) words.set([3.2621, 7, 1024, j + 1], 4 * j)
    words.set([3.2636, 1.7, 512, 2], 4)
    const piecesOf = (live: boolean) => {
      const bands = readBands([pair], words, true, live ? tau : undefined)
      return [0, 1].map((j) => matchOf(bands, pair.n, { ...pair, depth: j ? 8 : 12, start: j * 64 }))
    }
    const full = piecesOf(false)
    words[1] = -2
    const live = piecesOf(true)
    expect(live[0]).toEqual({ ...full[0], reading: null })
    expect(live[1]).toEqual(full[1])
    const edge = (pieces: typeof full) => ({ bare: [0, 0, 0] as const, pieces })
    const pack = (pieces: typeof full) => packReadings(5, tau, [{ t: 4, edge: edge(pieces) }])
    expect(pack(live)).toEqual(pack(full))
    expect(pack(live).outputs[0]![2]).toEqual([[1, 8, 1.7, 3.264]])
    for (const depth of [1, 5, 8, 9, 12, 16]) {
      expect(edgeOf(edge(live), tau, depth)).toEqual(edgeOf(edge(full), tau, depth))
    }
    expect(() => piecesOf(false)).toThrow('reading')
    expect(() => readBands([pair], words, false, tau)).toThrow('reading')
    words[3] = -1
    expect(() => piecesOf(true)).toThrow('unwritten')
    words[3] = 1
    words[2] = 1025
    expect(() => piecesOf(true)).toThrow('cover')
    words[2] = 1024
    for (const miss of [3.2629, 3.2636, 9]) {
      words[0] = miss
      expect(() => piecesOf(true)).toThrow('reading')
    }
    // Rounding can lift a raw mismatch of 3.2636 above a limit of 3.2637.
    words[0] = 3.2636
    expect(() => readBands([pair], words, true, 3.2637)).toThrow('reading')
  })

  it('takes out a change in tone even under half cover, counting only sample centres inside', () => {
    const mismatch = (d: number[], n: number) => {
      const mean = d.slice(0, n).reduce((a, b) => a + b, 0) / Math.max(1, n)
      return d.slice(0, n).reduce((s, v) => s + Math.abs(v - mean), 0) / Math.max(1, n)
    }
    expect(mismatch([8, 8, 8, 8], 4)).toBe(0)
    expect(mismatch([5, -3, 100, 100, 100], 2)).toBe(4)
    expect(mismatch([8, 8], 0)).toBe(0)
    const pairs = [{ n: 2, m: 3, side: 1 as const }, { n: 2, m: 3, side: 2 as const }]
    const words = new Float32Array(2 * 30 * 4)
    for (let j = 0; j < 60; j++) words.set([4.1234, -1, j, j + 1], j * 4)
    const readings = readBands(pairs, words, false)
    const p = { m: 3, side: 1 as const, depth: 8, start: 1016 }
    expect(matchOf(readings, 2, p)).toEqual({ ...p, reading: null, mismatch: 4.123, searched: false })
    expect(() => matchOf(readings, 1, p)).toThrow('seam')
    expect(() => matchOf(readings, 2, { ...p, start: 1024 })).toThrow('seam')
    words[3] = 0
    expect(() => readBands(pairs, words, false)).toThrow('unwritten')
    words[3] = 1
    words[0] = NaN
    expect(() => readBands(pairs, words, false)).toThrow('mismatch')
  })
})
