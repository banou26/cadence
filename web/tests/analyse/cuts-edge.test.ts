import type { PeaksOff } from './cuts-edge.ts'

import { describe, expect, it } from 'vite-plus/test'

import { EDGE, onEdge } from './cuts-edge.ts'

// The cut finder's named pair (tests/analyse/cuts-edge.ts) on plain data: the filter of tests/analyse/cuts.gpu.test.ts
// lets through the study's recorded loss of lh-8600 610 and nothing else.

const recorded: PeaksOff = { n: 610, mine: [[0, 0], [20, 31]], ref: [[0, 0], [20, 31], [-27, 27]], tops: [[[0, 0], [20, 31]], [[0, 0], [20, 31], [-27, 27]]] }
const kept = (range: string, off: PeaksOff[]) => off.filter((p) => !onEdge(range, p))

describe('the cut finder\'s one named pair', () => {
  it('names one pair of one range', () => {
    expect(Object.keys(EDGE)).toEqual(['lh-8600'])
    expect(EDGE['lh-8600']!.map((e) => e.n)).toEqual([610])
  })

  it('lets through the study\'s recorded result of lh-8600 (pair 610, its third peak lost)', () => {
    expect(kept('lh-8600', [recorded])).toEqual([])
  })

  it('refuses a second pair that parts, in the same range or another', () => {
    const second: PeaksOff = { ...recorded, n: 611 }
    expect(kept('lh-8600', [recorded, second])).toEqual([second])
    expect(kept('lh-25000', [recorded])).toEqual([recorded])
    const other: PeaksOff = { n: 1680, mine: [[0, 0]], ref: [[0, 0], [3, 4]], tops: [[[0, 0]], [[0, 0], [3, 4]]] }
    expect(kept('lh-8600', [other])).toEqual([other])
  })

  it('refuses this pair parting another way', () => {
    const ways: PeaksOff[] = [
      // another third peak in the reference's, or a third offered by the card
      { ...recorded, ref: [[0, 0], [20, 31], [-19, -60]], tops: [recorded.tops[0], [[0, 0], [20, 31], [-19, -60]]] },
      { ...recorded, mine: [[0, 0], [20, 31], [-19, -60]], tops: [[[0, 0], [20, 31], [-19, -60]], recorded.tops[1]] },
      // the second peak lost too, or the order changed
      { ...recorded, mine: [[0, 0]], tops: [[[0, 0]], recorded.tops[1]] },
      { ...recorded, mine: [[20, 31], [0, 0]], tops: [[[20, 31], [0, 0]], recorded.tops[1]] },
      // the same peaks, but other tops on either side
      { ...recorded, tops: [[[0, 0], [20, 31], [1, 0]], recorded.tops[1]] },
      { ...recorded, tops: [recorded.tops[0], [[0, 0], [20, 31]]] },
    ]
    for (const p of ways) expect(kept('lh-8600', [p])).toEqual([p])
  })
})
