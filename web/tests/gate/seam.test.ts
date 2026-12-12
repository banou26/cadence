import { describe, expect, it } from 'vite-plus/test'

import { H, W } from '../../src/host.ts'
import { bandsOf, filledPieces, pairAt, REACH_WORDS, startsOf } from '../../src/gate/seam.ts'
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
