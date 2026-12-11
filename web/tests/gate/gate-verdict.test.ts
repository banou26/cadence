import { describe, expect, it } from 'vite-plus/test'

import type { GateCase } from './gate-golden.ts'
import type { CardRead, CardStored } from './gate-verdict.ts'

import { meanOf } from '../../src/gate/order.ts'
import { caseOf as goldenOf, GATE_CASES } from './gate-golden.ts'
import { BOUND, verdictOf } from './gate-verdict.ts'

// (slice 6, step 4; the review of 89b8971, 1) The rule tests/gate/gate.gpu.test.ts holds the card's rows to, on a
// made-up case: bad, ghost and their blobs exact on every lead (the artifact rows: a bound there would let a refused
// shot through), apart within BOUND only on a lead that is not a translation.

const PIXELS = 1920 * 1080
// Python's float.hex of a double, as the golden case writes its shares
const hexOf = (v: number) => {
  if (v === 0) return '0x0.0p+0'
  const d = new DataView(new ArrayBuffer(8))
  d.setFloat64(0, v)
  const b = d.getBigUint64(0)
  return `0x1.${(b & ((1n << 52n) - 1n)).toString(16).padStart(13, '0')}p${(Number(b >> 52n) & 0x7ff) - 1023 >= 0 ? '+' : ''}${(Number(b >> 52n) & 0x7ff) - 1023}`
}

// three outputs: one at a source frame, two between; the third's masks stored
type Out = { t: number, bad: number, ghost: number, apart: number, blob: number, ghostBlob: number }
const OUTS: Out[] = [
  { t: 4, bad: 0, ghost: 0, apart: 0, blob: 0, ghostBlob: 0 },
  { t: 4.4, bad: 120, ghost: 30, apart: 5000, blob: 61, ghostBlob: 12 },
  { t: 4.8, bad: 0, ghost: 0, apart: 4000, blob: 0, ghostBlob: 0 },
]
const caseOf = (model: string) => ({
  tracks: [{ model, support: 1, moves: true, brief: {} }], lead: 0,
  outputs: OUTS.map((o) => ({
    t: o.t, masks: { bad: [o.bad, ''], ghost: [o.ghost, ''], apart: [o.apart, ''] },
    shares: [meanOf(o.bad, PIXELS), meanOf(o.apart, PIXELS), 0, meanOf(o.ghost, PIXELS)].map(hexOf),
    patches: [0, 0, o.blob, o.ghostBlob], drag: [0, 0],
  })),
  rows: OUTS.filter((o) => o.t !== Math.floor(o.t)).map((o) => ({
    't': o.t, 'made up': meanOf(o.bad, PIXELS), 'moved': meanOf(o.apart, PIXELS), 'blob': o.blob, 'ghost': meanOf(o.ghost, PIXELS), 'ghost blob': o.ghostBlob, 'hex': {},
  })),
  unstopped: null,
  masks: { outputs: [2], order: ['bad', 'ghost', 'apart'], bytes: PIXELS / 8 },
}) as unknown as GateCase
// the card that gives the reference's own rows, then one thing changed
const reads = (change: (r: CardRead[]) => void = () => {}) => {
  const r = OUTS.map((o, k) => ({ k, t: o.t, bad: o.bad, ghost: o.ghost, apart: o.apart, badMost: o.blob, ghostMost: o.ghostBlob }))
  change(r)
  return r
}
const stored = (differ: Partial<CardStored['differ']> = {}): CardStored[] =>
  [{ k: 2, differ: { bad: 0, ghost: 0, apart: 0, ...differ }, windows: { bad: [0, 0], ghost: [0, 0] } }]

describe('the card\'s rows against the reference\'s', () => {
  it('the reference\'s own rows pass on both leads', () => {
    for (const model of ['translation', 'similarity']) {
      const v = verdictOf(caseOf(model), reads(), stored())
      expect([model, v.exact, v.loose, v.over]).toEqual([model, [], [], []])
    }
  })

  it('on a similarity, one bad pixel more is refused: its count, `made up`, and the blob it raises', () => {
    const v = verdictOf(caseOf('similarity'), reads((r) => { r[1]!.bad++; r[1]!.badMost++ }), stored())
    expect(v.exact).toEqual([
      `bad count of output 1 (t 4.4): 121 against 120`,
      `made up share of output 1 (t 4.4): ${meanOf(121, PIXELS)} against ${meanOf(120, PIXELS)}`,
      'blob of output 1 (t 4.4): 62 against 61',
      `made up of row 0: ${meanOf(121, PIXELS)} against ${meanOf(120, PIXELS)}`,
      'blob of row 0: 62 against 61',
    ])
  })

  it('on a similarity, a ghost pixel, a ghost blob, a stored bad or ghost pixel, or a window unlike the masks\' is refused', () => {
    const c = caseOf('similarity')
    expect(verdictOf(c, reads((r) => { r[2]!.ghost = 1 }), stored()).exact).toHaveLength(3)
    expect(verdictOf(c, reads((r) => { r[1]!.ghostMost = 13 }), stored()).exact).toEqual(['ghost blob of output 1 (t 4.4): 13 against 12', 'ghost blob of row 0: 13 against 12'])
    expect(verdictOf(c, reads(), stored({ bad: 1 })).exact).toEqual(['bad mask of output 2 (t 4.8): 1 pixels differ'])
    expect(verdictOf(c, reads(), stored({ ghost: 1 })).exact).toEqual(['ghost mask of output 2 (t 4.8): 1 pixels differ'])
    const w = stored()
    w[0]!.windows.bad = [3, 2]
    expect(verdictOf(c, reads(), w).exact).toEqual(['bad window most of output 2 (t 4.8): the card\'s 2, its masks\' 3'])
  })

  it('at a source frame the bad count is held too', () => {
    expect(verdictOf(caseOf('similarity'), reads((r) => { r[0]!.bad = 1 }), stored()).exact).toHaveLength(2)
  })

  it('on a similarity, apart within BOUND is printed, past it refused', () => {
    const c = caseOf('similarity')
    const near = verdictOf(c, reads((r) => { r[1]!.apart += BOUND }), stored({ apart: BOUND }))
    expect([near.exact, near.over, near.loose.map((x) => x.pixels)]).toEqual([[], [], [BOUND, BOUND, BOUND, BOUND]])
    const far = verdictOf(c, reads((r) => { r[2]!.apart -= BOUND + 1 }), stored({ apart: BOUND + 1 }))
    expect([far.exact, far.over.length]).toEqual([[], 4])
  })

  it('on a translation, one apart pixel is refused', () => {
    const v = verdictOf(caseOf('translation'), reads((r) => { r[1]!.apart++ }), stored({ apart: 1 }))
    expect([v.exact.length, v.loose]).toEqual([4, []])
  })

  it('an output missing, or a stored output not compared, is refused', () => {
    const c = caseOf('translation')
    expect(verdictOf(c, reads().slice(0, 2), stored()).exact).toContain('2 outputs read of 3')
    expect(verdictOf(c, reads(), []).exact).toEqual(['stored outputs compared  against 2'])
  })
})

// every golden case (CADENCE_GOLDEN), read by a card that gives the reference's own counts and maxima: nothing off, so
// the rule asks of the card nothing the reference itself does not meet
describe.skipIf(!GATE_CASES.length)('the golden cases', () => {
  it('the reference\'s own counts pass the rule on every case', () => {
    const off = GATE_CASES.flatMap((name) => {
      const c = goldenOf(name)
      if (c.lead === null) return []
      const r = c.outputs.map((o, k) => ({ k, t: o.t, bad: o.masks.bad![0], ghost: o.masks.ghost?.[0] ?? 0, apart: o.masks.apart?.[0] ?? 0, badMost: o.patches[2]!, ghostMost: o.patches[3]! }))
      const s = (c.masks?.outputs ?? []).map((k) => ({ k, differ: { bad: 0, ghost: 0, apart: 0 }, windows: { bad: [0, 0] as [number, number], ghost: [0, 0] as [number, number] } }))
      const v = verdictOf(c, r, s)
      return [...v.exact, ...v.loose.map((x) => x.line)].map((x) => `${name}: ${x}`)
    })
    expect(off).toEqual([])
  })
})
