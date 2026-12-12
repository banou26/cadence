import { describe, expect, it } from 'vite-plus/test'

import type { GateCase } from './gate-golden.ts'
import type { CardFollows, CardHolds, CardRead, CardStored } from './gate-verdict.ts'

import { meanOf } from '../../src/gate/order.ts'
import { caseOf as goldenOf, GATE_CASES } from './gate-golden.ts'
import { BOUND, carriedAlone, decisionOf, dragsOf, FOLLOWS, HOLDS, LONE, verdictOf } from './gate-verdict.ts'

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
type Out = { t: number, bad: number, ghost: number, apart: number, blob: number, ghostBlob: number, stuck: number, torn: number, stuckBlob: number, tornBlob: number, carried: number, carriedBlob: number }
const OUTS: Out[] = [
  { t: 4, bad: 0, ghost: 0, apart: 0, blob: 0, ghostBlob: 0, stuck: 0, torn: 0, stuckBlob: 0, tornBlob: 0, carried: 0, carriedBlob: 0 },
  { t: 4.4, bad: 120, ghost: 30, apart: 5000, blob: 61, ghostBlob: 12, stuck: 300, torn: 0, stuckBlob: 90, tornBlob: 0, carried: 40, carriedBlob: 21 },
  { t: 4.8, bad: 0, ghost: 0, apart: 4000, blob: 0, ghostBlob: 0, stuck: 0, torn: 0, stuckBlob: 0, tornBlob: 0, carried: 0, carriedBlob: 0 },
]
// a lead of `model`, and with `other` a second moving track of that model
const caseOf = (model: string, other?: string) => ({
  count: 10, drags: [],
  tracks: [{ model, support: 1, moves: true, brief: {} }, ...(other ? [{ model: other, support: 0.1, moves: true, brief: {} }] : [])], lead: 0,
  outputs: OUTS.map((o) => ({
    t: o.t, masks: { bad: [o.bad, ''], ghost: [o.ghost, ''], apart: [o.apart, ''], stuck: [o.stuck, ''], torn: [o.torn, ''], carried: [o.carried, ''] },
    shares: [meanOf(o.bad, PIXELS), meanOf(o.apart, PIXELS), 0, meanOf(o.ghost, PIXELS), meanOf(o.stuck, PIXELS)].map(hexOf),
    patches: [o.carriedBlob, o.tornBlob, o.blob, o.ghostBlob, o.stuckBlob, 0], drag: [0, 0],
  })),
  rows: OUTS.filter((o) => o.t !== Math.floor(o.t)).map((o) => ({
    't': o.t, 'made up': meanOf(o.bad, PIXELS), 'moved': meanOf(o.apart, PIXELS), 'blob': o.blob, 'ghost': meanOf(o.ghost, PIXELS), 'ghost blob': o.ghostBlob,
    'stuck': meanOf(o.stuck, PIXELS), 'stuck blob': o.stuckBlob, 'torn blob': o.tornBlob, 'carried blob': o.carriedBlob, 'hex': {},
  })),
  unstopped: null,
  masks: { outputs: [2], order: ['bad', 'ghost', 'apart', 'stuck', 'torn', 'carried'], bytes: PIXELS / 8 },
  // frame 4's proof (the shot's first frame, one neighbour)
  holds: [{ n: 4, others: other ? 1 : 0, mask: [500, 'h'] }],
  // frame 4, the shot's first, and frame 5: track 0's and track 1's masks
  follows: [
    { n: 4, tracks: { 0: { lone: [10, 'a'] }, ...(other && { 1: { lone: [0, 'z'] } }) } },
    { n: 5, tracks: { 0: { strict: [5, 'b'], may: [6, 'c'], lone: [7, 'd'] }, ...(other && { 1: { strict: [1, 'e'], may: [2, 'f'], lone: [3, 'g'] } }) } },
  ],
}) as unknown as GateCase
// the card that gives the reference's own rows, then one thing changed
const reads = (change: (r: CardRead[]) => void = () => {}) => {
  const r = OUTS.map((o, k) => ({ k, t: o.t, bad: o.bad, ghost: o.ghost, apart: o.apart, stuck: o.stuck, torn: o.torn, carried: o.carried, badMost: o.blob, ghostMost: o.ghostBlob, stuckMost: o.stuckBlob, tornMost: o.tornBlob, carriedMost: o.carriedBlob, bare: [0, 0, 0] as const }))
  change(r)
  return r
}
const stored = (differ: Partial<CardStored['differ']> = {}): CardStored[] =>
  [{ k: 2, differ: { bad: 0, ghost: 0, apart: 0, stuck: 0, torn: 0, carried: 0, ...differ }, windows: { bad: [0, 0], ghost: [0, 0], stuck: [0, 0], torn: [0, 0], carried: [0, 0] } }]
// the card's proofs as the case's, then one thing changed
const holds = (c: GateCase, change: (h: CardHolds[]) => void = () => {}) => {
  const h = c.holds.map((x) => ({ n: x.n, mask: [...x.mask] as [number, string] }))
  change(h)
  return h
}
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
      const v = verdictOf(c, reads(), stored(), follows(c), holds(c))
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

  it('(step 6) carried on translations only: one pixel more of a count, a blob or a stored mask is refused; else within BOUND', () => {
    const c = caseOf('translation', 'translation')
    expect(verdictOf(c, reads((r) => { r[1]!.carried-- }), stored()).exact).toEqual(['carried count of output 1 (t 4.4): 39 against 40'])
    expect(verdictOf(c, reads((r) => { r[1]!.carriedMost++ }), stored()).exact).toEqual(['carried blob of output 1 (t 4.4): 22 against 21', 'carried blob of row 0: 22 against 21'])
    // a carried pixel at the instant the reference reads none (t 4.8)
    expect(verdictOf(c, reads((r) => { r[2]!.carried = 1 }), stored()).exact).toEqual(['carried count of output 2 (t 4.8): 1 against 0'])
    expect(verdictOf(c, reads(), stored({ carried: 1 })).exact).toEqual(['carried mask of output 2 (t 4.8): 1 pixels differ'])
    const w = stored()
    w[0]!.windows.carried = [5, 4]
    expect(verdictOf(c, reads(), w).exact).toEqual(['carried window most of output 2 (t 4.8): the card\'s 4, its masks\' 5'])
    const s = caseOf('similarity')
    const near = verdictOf(s, reads((r) => { r[1]!.carried += BOUND; r[1]!.carriedMost += BOUND }), stored())
    expect([near.exact, near.over, near.loose.length]).toEqual([[], [], 3])
    expect(verdictOf(s, reads((r) => { r[1]!.carriedMost -= BOUND + 1 }), stored()).over).toHaveLength(2)
  })

  it('(step 6) the proofs: a translation\'s by count and hash, every one the reference made and none it did not; another\'s count within HOLDS', () => {
    const c = caseOf('translation', 'translation')
    expect(verdictOf(c, reads(), stored(), follows(c), holds(c, (h) => { h[0]!.mask = [500, 'x'] })).exact).toEqual(['holds of frame 4: 500 pixels, another mask'])
    expect(verdictOf(c, reads(), stored(), follows(c), holds(c, (h) => { h[0]!.mask = [499, 'h'] })).exact).toEqual(['holds of frame 4: 499 pixels against 500'])
    expect(verdictOf(c, reads(), stored(), follows(c), holds(c, (h) => { h.pop() })).exact).toEqual(['frame 4: no holds proof made'])
    expect(verdictOf(c, reads(), stored(), follows(c), holds(c, (h) => { h.push({ n: 5, mask: [0, 'z'] }) })).exact).toEqual(['frame 5: a holds proof the reference did not make'])
    const s = caseOf('similarity')
    const near = verdictOf(s, reads(), stored(), follows(s), holds(s, (h) => { h[0]!.mask = [500 + HOLDS, 'q'] }))
    expect([near.exact, near.over, near.loose.map((x) => x.pixels)]).toEqual([[], [], [HOLDS]])
    expect(verdictOf(s, reads(), stored(), follows(s), holds(s, (h) => { h[0]!.mask = [501 + HOLDS, 'q'] })).over).toHaveLength(1)
    // a proof the reference did not make, on a lead whose CARRY test is not exact: printed
    expect(verdictOf(s, reads(), stored(), follows(s), holds(s, (h) => { h.push({ n: 5, mask: [3, 'z'] }) })).exact).toEqual([])
    // a translation lead with a second track that is not one: the proof by count, another frame still refused
    const m = caseOf('translation', 'similarity')
    expect(verdictOf(m, reads(), stored(), follows(m), holds(m, (h) => { h[0]!.mask = [510, 'q'] })).exact).toEqual([])
    expect(verdictOf(m, reads(), stored(), follows(m), holds(m, (h) => { h.push({ n: 5, mask: [3, 'z'] }) })).exact).toEqual(['frame 5: a holds proof the reference did not make'])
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
      const r = goldenReads(c)
      const z = [0, 0] as [number, number]
      const s = (c.masks?.outputs ?? []).map((k) => ({ k, differ: { bad: 0, ghost: 0, apart: 0, stuck: 0, torn: 0, carried: 0 }, windows: { bad: z, ghost: z, stuck: z, torn: z, carried: z } }))
      const v = verdictOf(c, r, s, follows(c), holds(c))
      return [...v.exact, ...v.loose.map((x) => x.line)].map((x) => `${name}: ${x}`)
    })
    expect(off).toEqual([])
  })

  // (step 6) the decision from the rows the card gives: the reference's own counts through decisionOf give its stop,
  // running values, scores, verdict and words, stopped and unstopped, on every case
  it('the reference\'s own counts decide as the reference did, on every case', () => {
    const off = GATE_CASES.flatMap((name) => {
      const c = goldenOf(name)
      if (c.lead === null) return []
      const d = decisionOf(c, goldenReads(c))
      return [...d.exact, ...d.loose].map((x) => `${name}: ${x}`)
    })
    expect(off).toEqual([])
  })

  // (the review of step 6, 3) the 8 cases the reference refused by carried: their own counts with no dragged pair refuse
  // each at the same stop in the same words, and with carried emptied (an empty proof) convert 7 of them (1899-692 stays
  // refused by a made-up blob of 225); the two of the subset among them, which the card runs (tests/gate/gate.gpu.test.ts
  // asks the same of its own rows)
  it('the cases refused by carried: refused by carried alone, converted by an empty carried', () => {
    const cases = GATE_CASES.flatMap((name) => {
      const c = goldenOf(name)
      const a = c.lead === null ? undefined : carriedAlone(c, goldenReads(c))
      return a ? [{ name, c, a }] : []
    })
    expect(cases.map((x) => x.name).sort()).toEqual(['1899-528', '1899-672', '1899-692', '1900-156', '1900-567', '1900-61', '1902-68', '1903-812'])
    for (const { name, c, a } of cases) expect([name, a.carried.verdict, a.carried.stop, a.carried.why]).toEqual([name, 'repeat', c.stop, `refused: ${c.reason!.replace(/^moved ruled out: /, '')}`])
    expect(cases.filter((x) => x.a.empty.verdict === 'moved').map((x) => x.name).sort()).toEqual(['1899-528', '1899-672', '1900-156', '1900-567', '1900-61', '1902-68', '1903-812'])
    expect(cases.find((x) => x.name === '1899-692')!.a.empty.why).toBe('refused: a patch of 225 made up pixels in a 15 px window, over 100')
    expect(cases.filter((x) => x.c.masks).map((x) => x.name).sort()).toEqual(['1899-672', '1903-812'])
  })

  // (step 7) a card that gives the reference's own counts and its own pairs: the verdict from the card alone is the
  // reference's on every case, and its calls pass dragsOf
  it('(step 7) the reference\'s own counts and pairs, as a card\'s own: every case decides as the reference did', () => {
    const off = GATE_CASES.flatMap((name) => {
      const c = goldenOf(name)
      if (c.lead === null) return []
      const pairs = new Map(c.drags.map((d) => [d.output, [d.dragged, d.judged] as const]))
      const r = goldenReads(c).map((x) => ({ ...x, ...(pairs.has(x.k) && { drag: pairs.get(x.k)! }) }))
      const d = decisionOf(c, r, true), g = dragsOf(c, r)
      return [...d.exact, ...d.loose, ...g.exact, ...g.off.map((x) => `output ${x.k} (${x.card.join(', ')}) against (${x.golden.join(', ')})`)].map((x) => `${name}: ${x}`)
    })
    expect(off).toEqual([])
  })
})

/** The reads of a card that gives the reference's own counts and maxima. */
const goldenReads = (c: GateCase): CardRead[] => c.outputs.map((o, k) => ({
  k, t: o.t, bad: o.masks.bad![0], ghost: o.masks.ghost?.[0] ?? 0, apart: o.masks.apart?.[0] ?? 0, stuck: o.masks.stuck?.[0] ?? 0, torn: o.masks.torn?.[0] ?? 0, carried: o.masks.carried?.[0] ?? 0,
  badMost: o.patches[2]!, ghostMost: o.patches[3]!, stuckMost: o.patches[4] ?? 0, tornMost: o.patches[1] ?? 0, carriedMost: o.patches[0] ?? 0, bare: [0, 0, 0] as const,
}))

describe('the decision from the card\'s rows (decisionOf, made-up)', () => {
  it('the case\'s own rows give its verdict; a carried blob over the bound in two frame pairs refuses it, in the reference\'s words', () => {
    const c = caseOf('translation')
    c.why = ['one moving image']
    c.reason = null
    c.mode = 'moved'
    c.stop = null
    c.drags = []
    // (over IDENTITY: something to gain)
    const wide = (x: CardRead[]) => { x[1]!.apart = 200000; x[2]!.apart = 200000 }
    c.scores = { 'made up': (meanOf(120, PIXELS) + 0) / 2, 'moved': meanOf(200000, PIXELS), 'dragged': 0, 'judged': 0, 'blob': 61, 'stuck blob': 90, 'torn blob': 0, 'torn twice': 0, 'carried blob': 21, 'carried lasting': 0, 'border blob': 0, 'hex': {} } as unknown as GateCase['scores']
    c.rows = c.rows.map((r) => ({ ...r, 'torn twice': 0, 'carried lasting': 0 }))
    const d = decisionOf(c, reads(wide))
    expect([d.exact, d.verdict]).toEqual([[], 'moved'])
    // the same verdict and words from other rows: a score and a row's running value that are not the reference's
    const blob = decisionOf(c, reads((x) => { wide(x); x[1]!.stuckMost = 91 }))
    expect([blob.verdict, blob.exact]).toEqual(['moved', ['stopped: stuck blob 91 against 90']])
    const two = reads(wide)
    two.push({ ...two[1]!, k: 3, t: 6.4 })
    const c2 = { ...c, outputs: [...c.outputs, { ...c.outputs[1]!, t: 6.4 }], rows: [...c.rows, { ...c.rows[0]!, t: 6.4 }] }
    const lasting = decisionOf(c2, two)
    expect(lasting.verdict).toBe('moved')
    expect(lasting.exact.some((x) => x.startsWith('stopped: rows (t, torn twice, carried lasting) 3 against 3, first unlike: 6.4 0 21 against 6.4 0 0'))).toBe(true)
    // carried 51 at t 4.4 and again two frames on: the row's running value and the verdict move
    const r = reads((x) => { wide(x); x[1]!.carriedMost = 51 })
    r.push({ ...r[2]!, k: 3, t: 6.4, carriedMost: 51 })
    c.outputs.push({ ...c.outputs[2]!, t: 6.4 })
    const refused = decisionOf(c, r)
    expect(refused.verdict).toBe('repeat')
    expect(refused.why).toBe('refused: a drawing of 51 pixels moved though the frames show it holding still, in a 15 px window, over 50 in two frame pairs or more')
    expect(refused.exact.length).toBeGreaterThan(0)
  })
})

describe('(step 7) the card\'s own dragged pairs (dragsOf; decisionOf from the card alone)', () => {
  // a converted case at the bound: one call of 5 dragged of 50 judged (10%, not over), at output 2
  const atBound = () => {
    const c = caseOf('translation')
    c.why = ['one moving image']
    c.reason = null
    c.mode = 'moved'
    c.stop = null
    c.drags = [{ output: 2, dragged: 5, judged: 50, tiles: 98, offset: 0 }]
    c.scores = { 'made up': (meanOf(120, PIXELS) + 0) / 2, 'moved': meanOf(200000, PIXELS), 'dragged': 0.1, 'judged': 50, 'blob': 61, 'stuck blob': 90, 'torn blob': 0, 'torn twice': 0, 'carried blob': 21, 'carried lasting': 0, 'border blob': 0, 'hex': {} } as unknown as GateCase['scores']
    c.rows = c.rows.map((r) => ({ ...r, 'torn twice': 0, 'carried lasting': 0 }))
    return c
  }
  const own = (pair?: readonly [number, number], at = 2) => reads((x) => {
    x[1]!.apart = 200000
    x[2]!.apart = 200000
    if (pair) x[at]!.drag = pair
  })
  it('a call where the reference makes one and nowhere else; a pair that differs at all listed (no bound of 2 a call)', () => {
    const c = atBound()
    expect(dragsOf(c, own([5, 50]))).toEqual({ exact: [], calls: [{ k: 2, card: [5, 50], golden: [5, 50] }], off: [] })
    // (the review of step 7, 1) tiles 127 px apart gave 20 where the reference has 21, and passed under a bound of 2
    for (const pair of [[6, 50], [4, 50], [5, 51], [5, 49], [7, 48]] as const) expect(dragsOf(c, own(pair)).off).toEqual([{ k: 2, card: pair, golden: [5, 50] }])
    expect(dragsOf(c, own()).exact).toEqual(['output 2: no call where the reference makes one (5, 50)'])
    expect(dragsOf(c, own([5, 50], 1)).exact).toEqual(['output 1: a call the reference does not make (5, 50)', 'output 2: no call where the reference makes one (5, 50)'])
  })

  it('the verdict from the card alone: its own pairs; one dragged motion more turns a shot at the bound, and that is the finding', () => {
    const c = atBound()
    const same = decisionOf(c, own([5, 50]), true)
    expect([same.verdict, same.exact, same.loose, same.dragged, same.judged]).toEqual(['moved', [], [], 0.1, 50])
    // with the reference's pairs (own false) the card's pair is not read
    expect(decisionOf(c, own([9, 50])).exact).toEqual([])
    // a pair within the bound that keeps the verdict: the scores listed, nothing exact
    const near = decisionOf(c, own([5, 51]), true)
    expect([near.verdict, near.exact, near.loose]).toEqual(['moved', [], ['stopped: dragged 0.09803921568627451 against 0.1', 'stopped: judged 51 against 50']])
    // one more dragged: 12% of 50, refused in its own words; the verdict and the words are exact differences
    const turned = decisionOf(c, own([6, 50]), true)
    expect([turned.verdict, turned.why]).toEqual(['repeat', 'refused: 12.0% of the motions are taken back by the next frame, over 10%'])
    expect(turned.exact).toEqual(['stopped: lines ["moved ruled out: 12.0% of the motions are taken back by the next frame, over 10%"] against []', 'stopped: refused: 12.0% of the motions are taken back by the next frame, over 10% against moved', 'verdict repeat against moved'])
    // a call the card did not make is no pair: the card alone would judge nothing there
    expect(decisionOf(c, own(), true).judged).toBe(0)
  })
})
