import { describe, expect, it } from 'vite-plus/test'

import type { GateCase } from './gate-golden.ts'
import type { CardFollows, CardRead, CardStored } from './gate-verdict.ts'

import { meanOf } from '../../src/gate/order.ts'
import { caseOf as goldenOf, GATE_CASES } from './gate-golden.ts'
import { BOUND, FOLLOWS, LONE, verdictOf } from './gate-verdict.ts'

// (slice 6, steps 4 and 5; the review of 89b8971, 1) The rule tests/gate/gate.gpu.test.ts holds the card's rows to, on
// a made-up case: bad, ghost and their blobs exact on every lead (the artifact rows: a bound there would let a refused
// shot through), apart within BOUND only on a lead that is not a translation; stuck, torn and the follows exact where
// their tracks are translations, within BOUND and FOLLOWS else.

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
type Out = { t: number, bad: number, ghost: number, apart: number, blob: number, ghostBlob: number, stuck: number, torn: number, stuckBlob: number, tornBlob: number }
const OUTS: Out[] = [
  { t: 4, bad: 0, ghost: 0, apart: 0, blob: 0, ghostBlob: 0, stuck: 0, torn: 0, stuckBlob: 0, tornBlob: 0 },
  { t: 4.4, bad: 120, ghost: 30, apart: 5000, blob: 61, ghostBlob: 12, stuck: 300, torn: 0, stuckBlob: 90, tornBlob: 0 },
  { t: 4.8, bad: 0, ghost: 0, apart: 4000, blob: 0, ghostBlob: 0, stuck: 0, torn: 0, stuckBlob: 0, tornBlob: 0 },
]
// a lead of `model`, and with `other` a second moving track of that model
const caseOf = (model: string, other?: string) => ({
  tracks: [{ model, support: 1, moves: true, brief: {} }, ...(other ? [{ model: other, support: 0.1, moves: true, brief: {} }] : [])], lead: 0,
  outputs: OUTS.map((o) => ({
    t: o.t, masks: { bad: [o.bad, ''], ghost: [o.ghost, ''], apart: [o.apart, ''], stuck: [o.stuck, ''], torn: [o.torn, ''] },
    shares: [meanOf(o.bad, PIXELS), meanOf(o.apart, PIXELS), 0, meanOf(o.ghost, PIXELS), meanOf(o.stuck, PIXELS)].map(hexOf),
    patches: [0, o.tornBlob, o.blob, o.ghostBlob, o.stuckBlob, 0], drag: [0, 0],
  })),
  rows: OUTS.filter((o) => o.t !== Math.floor(o.t)).map((o) => ({
    't': o.t, 'made up': meanOf(o.bad, PIXELS), 'moved': meanOf(o.apart, PIXELS), 'blob': o.blob, 'ghost': meanOf(o.ghost, PIXELS), 'ghost blob': o.ghostBlob,
    'stuck': meanOf(o.stuck, PIXELS), 'stuck blob': o.stuckBlob, 'torn blob': o.tornBlob, 'hex': {},
  })),
  unstopped: null,
  masks: { outputs: [2], order: ['bad', 'ghost', 'apart', 'stuck', 'torn'], bytes: PIXELS / 8 },
  // frame 4, the shot's first, and frame 5: track 0's and track 1's masks
  follows: [
    { n: 4, tracks: { 0: { lone: [10, 'a'] }, ...(other && { 1: { lone: [0, 'z'] } }) } },
    { n: 5, tracks: { 0: { strict: [5, 'b'], may: [6, 'c'], lone: [7, 'd'] }, ...(other && { 1: { strict: [1, 'e'], may: [2, 'f'], lone: [3, 'g'] } }) } },
  ],
}) as unknown as GateCase
// the card that gives the reference's own rows, then one thing changed
const reads = (change: (r: CardRead[]) => void = () => {}) => {
  const r = OUTS.map((o, k) => ({ k, t: o.t, bad: o.bad, ghost: o.ghost, apart: o.apart, stuck: o.stuck, torn: o.torn, badMost: o.blob, ghostMost: o.ghostBlob, stuckMost: o.stuckBlob, tornMost: o.tornBlob }))
  change(r)
  return r
}
const stored = (differ: Partial<CardStored['differ']> = {}): CardStored[] =>
  [{ k: 2, differ: { bad: 0, ghost: 0, apart: 0, stuck: 0, torn: 0, ...differ }, windows: { bad: [0, 0], ghost: [0, 0], stuck: [0, 0], torn: [0, 0] } }]
// the card's follows as the case's (empty strict and may at the first frame), then one thing changed
const follows = (c: GateCase, change: (f: CardFollows[]) => void = () => {}) => {
  const empty = 'the hash of an empty mask'
  const f = c.follows.map((x) => ({ n: x.n, tracks: Object.fromEntries(Object.entries(x.tracks).map(([i, t]) => [i, { strict: t.strict ?? [0, empty], may: t.may ?? [0, empty], lone: t.lone }])) })) as CardFollows[]
  change(f)
  return f
}

describe('the card\'s rows against the reference\'s', () => {
  it('the reference\'s own rows pass on both leads', () => {
    for (const model of ['translation', 'similarity']) {
      const c = caseOf(model, 'translation')
      const v = verdictOf(c, reads(), stored(), follows(c))
      expect([model, v.exact, v.loose, v.over]).toEqual([model, [], [], []])
    }
  })

  it('(the review of step 5, 2) an attempt\'s batches, no mask read: the rows are judged all the same, an empty list of masks is not none', () => {
    const c = caseOf('translation')
    expect(verdictOf(c, reads()).exact).toEqual([])
    expect(verdictOf(c, reads((r) => { r[1]!.stuckMost = 3 })).exact).toEqual(['stuck blob of output 1 (t 4.4): 3 against 90', 'stuck blob of row 0: 3 against 90'])
    expect(verdictOf(c, reads(), []).exact).toEqual(['stored outputs compared  against 2'])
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

  it('stuck and torn on translations only: one pixel more of a count, a blob or a stored mask is refused', () => {
    const c = caseOf('translation', 'translation')
    expect(verdictOf(c, reads((r) => { r[1]!.torn++ }), stored()).exact).toEqual(['torn count of output 1 (t 4.4): 1 against 0'])
    expect(verdictOf(c, reads((r) => { r[1]!.stuckMost++ }), stored()).exact).toEqual(['stuck blob of output 1 (t 4.4): 91 against 90', 'stuck blob of row 0: 91 against 90'])
    expect(verdictOf(c, reads((r) => { r[1]!.stuck++ }), stored()).exact).toHaveLength(3)
    expect(verdictOf(c, reads(), stored({ torn: 1 })).exact).toEqual(['torn mask of output 2 (t 4.8): 1 pixels differ'])
    const w = stored()
    w[0]!.windows.torn = [4, 3]
    expect(verdictOf(c, reads(), w).exact).toEqual(['torn window most of output 2 (t 4.8): the card\'s 3, its masks\' 4'])
  })

  it('stuck and torn with a moving track that is not a translation: within BOUND, past it refused; the card\'s windows still its masks\'', () => {
    const c = caseOf('translation', 'similarity')
    const near = verdictOf(c, reads((r) => { r[1]!.stuck += BOUND; r[1]!.stuckMost += BOUND }), stored({ stuck: BOUND }))
    expect([near.exact, near.over, near.loose.length]).toEqual([[], [], 6])
    const far = verdictOf(c, reads((r) => { r[1]!.tornMost = BOUND + 1 }), stored())
    expect(far.over).toEqual([`torn blob of output 1 (t 4.4): ${BOUND + 1} against 0`, `torn blob of row 0: ${BOUND + 1} against 0`])
    const w = stored()
    w[0]!.windows.stuck = [4, 3]
    expect(verdictOf(c, reads(), w).exact).toHaveLength(1)
  })

  it('the follows: a translation\'s mask by count and hash; another\'s count within FOLLOWS; every frame read', () => {
    const c = caseOf('translation', 'similarity')
    expect(verdictOf(c, reads(), stored(), follows(c, (f) => { f[1]!.tracks[0]!.lone = [7, 'x'] })).exact).toEqual(['lone of frame 5 track 0: 7 pixels against 7, another mask'])
    expect(verdictOf(c, reads(), stored(), follows(c, (f) => { f[1]!.tracks[0]!.strict = [6, 'b'] })).exact).toEqual(['strict of frame 5 track 0: 6 pixels against 5'])
    // at the shot's first frame the reference has no strict mask: the card's must be empty
    expect(verdictOf(c, reads(), stored(), follows(c, (f) => { f[0]!.tracks[0]!.strict = [1, 'y'] })).exact).toEqual(['strict of frame 4 track 0: 1 pixels against 0'])
    const near = verdictOf(c, reads(), stored(), follows(c, (f) => { f[1]!.tracks[1]!.may = [2 + FOLLOWS, 'q'] }))
    expect([near.exact, near.over, near.loose.map((x) => x.pixels)]).toEqual([[], [], [FOLLOWS]])
    expect(verdictOf(c, reads(), stored(), follows(c, (f) => { f[1]!.tracks[1]!.may = [3 + FOLLOWS, 'q'] })).over).toHaveLength(1)
    // lone: a flipped held pixel moves up to 13 x 13 of it
    expect(verdictOf(c, reads(), stored(), follows(c, (f) => { f[1]!.tracks[1]!.lone = [3 + LONE, 'q'] })).over).toEqual([])
    expect(verdictOf(c, reads(), stored(), follows(c, (f) => { f[1]!.tracks[1]!.lone = [4 + LONE, 'q'] })).over).toHaveLength(1)
    expect(verdictOf(c, reads(), stored(), follows(c, (f) => { f.pop() })).exact).toEqual(['frame 5: no follows read'])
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
      const r = c.outputs.map((o, k) => ({
        k, t: o.t, bad: o.masks.bad![0], ghost: o.masks.ghost?.[0] ?? 0, apart: o.masks.apart?.[0] ?? 0, stuck: o.masks.stuck?.[0] ?? 0, torn: o.masks.torn?.[0] ?? 0,
        badMost: o.patches[2]!, ghostMost: o.patches[3]!, stuckMost: o.patches[4] ?? 0, tornMost: o.patches[1] ?? 0,
      }))
      const z = [0, 0] as [number, number]
      const s = (c.masks?.outputs ?? []).map((k) => ({ k, differ: { bad: 0, ghost: 0, apart: 0, stuck: 0, torn: 0 }, windows: { bad: z, ghost: z, stuck: z, torn: z } }))
      const v = verdictOf(c, r, s, follows(c))
      return [...v.exact, ...v.loose.map((x) => x.line)].map((x) => `${name}: ${x}`)
    })
    expect(off).toEqual([])
  })
})
