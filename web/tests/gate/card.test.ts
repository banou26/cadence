import { describe, expect, it } from 'vite-plus/test'

import type { Costs, Unit } from '../../src/gate/card.ts'
import type { Shot } from '../../src/gate/follows.ts'
import type { Plan } from '../../src/render/host.ts'

import { batchOf, BOXED, callWordsAt, COUNT, countsOf, DETAIL, DONE, gateOn, HOLD_WORDS, holdWordsAt, keyOf, learn, MASK, MOST, MOST_HOLDS, MOST_OUTPUTS, nextSubmit, ownOf, packs, PASSES, PIECES, RECENT, RESULT_WORDS, RESULTS, spanOf, TAGGED, UNLAYERED, unitsOf, windowMost } from '../../src/gate/card.ts'
import { wordsOf } from '../../src/gate/follows.ts'
import { meanOf } from '../../src/gate/order.ts'
import { CELLS } from '../../src/gate/holds.ts'
import { CALL_WORDS, MOST_CALLS } from '../../src/gate/drag.ts'
import { AIM, CAP, FIRST } from '../../src/gate/submits.ts'
import { H, W } from '../../src/host.ts'
import { STEP } from '../../src/pace.ts'
import { matrixOf } from '../../src/record/track.ts'
import { engine } from '../../src/render/index.ts'
import { still, translation, zoom } from '../render/plans.ts'
import { recorder } from '../render/recorder.ts'

// (slice 6, step 4) The gate's border and whole-frame rows on the card (src/gate/card.ts, src/wgsl/gate.wgsl), what the
// Mac can hold: evaluate._patch's window maxima on made-up masks, the mask word's packing as gate.wgsl sums it, the batch
// planner, and the card's calls on a made-up card. What the card computes is held by tests/gate/gate.gpu.test.ts.

const maskOf = (w: number, h: number, on: (x: number, y: number) => boolean) => Uint8Array.from({ length: w * h }, (_, i) => (on(i % w, Math.floor(i / w)) ? 1 : 0))
const block = (x0: number, y0: number, bw: number, bh: number) => (x: number, y: number) => x >= x0 && x < x0 + bw && y >= y0 && y < y0 + bh

// evaluate._patch at its most direct: every window centred on a pixel, its pixels inside the frame counted
const direct = (m: Uint8Array, w: number, h: number) => {
  let most = 0
  for (let cy = 0; cy < h; cy++) {
    for (let cx = 0; cx < w; cx++) {
      let s = 0
      for (let y = cy - 7; y <= cy + 7; y++) for (let x = cx - 7; x <= cx + 7; x++) if (x >= 0 && x < w && y >= 0 && y < h) s += m[y * w + x]!
      most = Math.max(most, s)
    }
  }
  return most
}

describe('evaluate._patch: the most pixels of a mask in any 15 x 15 window, zero padding', () => {
  const w = 60, h = 40
  it.for([
    ['an empty mask', 0, () => false],
    ['one pixel at a corner', 1, block(0, 0, 1, 1)],
    ['an 8 x 8 block at a corner: no window holds more than its own 8 x 8', 64, block(0, 0, 8, 8)],
    ['a 15 x 15 block at the corner: the window centred 7 px in holds it whole', 225, block(0, 0, 15, 15)],
    ['a full 15 x 15 block inside', 225, block(20, 10, 15, 15)],
    ['a 20 x 20 block: 225 at most', 225, block(20, 10, 20, 20)],
    ['3 rows along the top edge, the frame\'s width', 45, block(0, 0, w, 3)],
    ['a column of 2 along the right edge', 30, block(w - 2, 0, 2, h)],
    ['two blocks apart (10 x 10 and 12 x 12): the larger', 144, (x: number, y: number) => block(2, 2, 10, 10)(x, y) || block(40, 20, 12, 12)(x, y)],
    ['two 5 x 5 blocks 3 px apart: one window holds both', 50, (x: number, y: number) => block(10, 10, 5, 5)(x, y) || block(18, 10, 5, 5)(x, y)],
  ] as const)('%s: %i', ([, want, on]) => {
    const m = maskOf(w, h, on)
    expect(windowMost(m, w, h)).toBe(want)
    expect(direct(m, w, h)).toBe(want)
  })

  it('a frame of 10 x 10 all set: 100, the window\'s part past the frame counts 0 (an edge repeated would give 225)', () => {
    expect(windowMost(new Uint8Array(100).fill(1), 10, 10)).toBe(100)
  })

  it('made-up masks of every density: as every window counted one by one', () => {
    let seed = 7
    const random = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 2 ** 32)
    for (const p of [0.002, 0.02, 0.2, 0.6, 0.97]) {
      const m = maskOf(w, h, () => random() < p)
      expect(windowMost(m, w, h)).toBe(direct(m, w, h))
    }
  })
})

// gate.wgsl's row sums and windows, line by line: each pixel's 15 columns of the BOXED bits in bits 4k to 4k + 3, then
// each column's 15 row sums in two lanes of 8 bits (even and odd bits)
const spread = (m: number) => {
  let s = 0
  for (let k = 0; k < 8; k++) s |= ((m >>> k) & 1) << (4 * k)
  return s >>> 0
}
const cardMost = (words: Uint32Array, w: number, h: number, boxed = BOXED) => {
  const sums = new Uint32Array(w * h)
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let s = 0
      for (let dx = -7; dx <= 7; dx++) if (x + dx >= 0 && x + dx < w) s = (s + spread(words[y * w + x + dx]! & boxed)) >>> 0
      sums[y * w + x] = s
    }
  }
  const most = Array.from({ length: 8 }, () => 0)
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let even = 0, odd = 0
      for (let dy = -7; dy <= 7; dy++) {
        if (y + dy < 0 || y + dy >= h) continue
        const s = sums[(y + dy) * w + x]!
        even = (even + (s & 0x0f0f0f0f)) >>> 0
        odd = (odd + ((s >>> 4) & 0x0f0f0f0f)) >>> 0
      }
      for (let k = 0; k < 8; k++) if ((boxed >>> k) & 1) most[k] = Math.max(most[k]!, ((k & 1 ? odd : even) >>> (8 * (k >> 1))) & 255)
    }
  }
  return most
}

describe('the mask word and its sums', () => {
  it('bad, ghost, apart, stuck, torn, carried: six bits of their own; bad, ghost, stuck, torn and carried boxed', () => {
    expect(Object.values(MASK)).toEqual([0, 1, 2, 3, 4, 5])
    expect(BOXED).toBe(59)
  })

  it('the results: counts, maxima, the rows each pass covered, the plane\'s tag check and the detail\'s rows do not overlap; the proofs\' words after every output\'s, the calls\' after them', () => {
    expect(COUNT + 8).toBeLessThanOrEqual(MOST)
    expect(MOST + 8).toBeLessThanOrEqual(DONE)
    expect(DONE + PASSES.length).toBeLessThanOrEqual(TAGGED)
    expect([TAGGED + 1, DETAIL + 1]).toEqual([DETAIL, RESULT_WORDS - 7])
    expect(holdWordsAt(0)).toBe(MOST_OUTPUTS * RESULT_WORDS)
    expect(holdWordsAt(1) - holdWordsAt(0)).toBe(HOLD_WORDS)
    expect(callWordsAt(0)).toBe(holdWordsAt(MOST_HOLDS))
    expect([callWordsAt(1) - callWordsAt(0), RESULTS]).toEqual([CALL_WORDS, callWordsAt(MOST_CALLS)])
  })

  it('a row of 15 and a block of 15 x 15 of every bit: 15 fills its 4 bits and 225 its lane, nothing carries', () => {
    const w = 30, h = 20
    const words = Uint32Array.from(maskOf(w, h, block(5, 3, 15, 15)), (v) => v * 0xff)
    expect(cardMost(words, w, h, 0xff)).toEqual(Array.from({ length: 8 }, () => 225))
    const row = Uint32Array.from(maskOf(w, h, block(5, 3, 15, 1)), (v) => v * 0xff)
    expect(cardMost(row, w, h, 0xff)).toEqual(Array.from({ length: 8 }, () => 15))
  })

  it('made-up words: each boxed bit\'s most is its mask\'s _patch; the bits not boxed add nothing', () => {
    const w = 50, h = 34
    let seed = 3
    const random = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 2 ** 32)
    for (const p of [0.01, 0.1, 0.5]) {
      const boxed = [MASK.bad, MASK.ghost, MASK.stuck, MASK.torn, MASK.carried]
      const words = Uint32Array.from({ length: w * h }, () => boxed.reduce<number>((v, k) => v | (random() < p ? 1 << k : 0), 0) | 0xc4)
      const most = cardMost(words, w, h)
      for (const k of boxed) expect(most[k]).toBe(windowMost(Uint8Array.from(words, (v) => (v >>> k) & 1), w, h))
      expect([most[2], most[6], most[7]]).toEqual([0, 0, 0])
    }
  })
})

describe('the rows: shares by meanOf, and a row a later step must complete', () => {
  const read = { bad: 1234, ghost: 5, apart: 227057, stuck: 77, torn: 3, carried: 12, badMost: 101, ghostMost: 3, stuckMost: 40, tornMost: 2, carriedMost: 7 }
  it('a share is the count\'s float32 mean; the blobs the window maxima', () => {
    expect(ownOf(read)).toEqual({
      'made up': meanOf(1234, W * H), 'moved': meanOf(227057, W * H), 'blob': 101, 'ghost': meanOf(5, W * H), 'ghost blob': 3,
      'stuck': meanOf(77, W * H), 'stuck blob': 40, 'torn blob': 2, 'carried blob': 7,
    })
  })

  it('(the review of step 4, b; step 6) the card\'s rows, carried blob among them, make a row; the rows a moved attempt has as 0 by construction are 0, repetition absent', () => {
    const own = ownOf({ ...read, apart: 9 })
    const c = countsOf(own)
    expect(c.moved).toBe(meanOf(9, W * H))
    expect([c['carried blob'], c['border blob'], c['held back'], c['held back twice']]).toEqual([7, 0, 0, 0])
    expect(UNLAYERED).toEqual({ 'border blob': 0, 'held back': 0, 'held back twice': 0 })
    expect('repetition' in c).toBe(false)
    // a row the card did not measure is never a zero
    expect(() => countsOf({ ...own, 'carried blob': Number.NaN })).toThrow('the row has no carried blob')
    for (const k of ['stuck', 'stuck blob', 'torn blob', 'carried blob'] as const) {
      const { [k]: _, ...less } = own
      expect(() => countsOf(less as typeof own)).toThrow(`the row has no ${k}`)
    }
  })
})

const room = { aim: AIM, slots: 32, cap: CAP }
const kinds = (n: number, prepare = (k: number) => k % 3 === 0) => unitsOf(Array.from({ length: n }, (_, k) => ({ kind: 'pan' as const, prepare: prepare(k) })))
// a 5090-like card: a pan 0.9 ms, a prepare 0.1, each gate pass under a step a whole frame
const fast = (): Costs => ({
  prepare: { rows: 1, ms: 0.1 }, pan: { rows: 1, ms: 0.9 }, zoom: { rows: 1, ms: 1.5 }, still: { rows: 1, ms: 0.3 }, masks: { rows: H, ms: 0 },
  'stuck 1+0': { rows: H, ms: 0 }, rows: { rows: H, ms: 0 }, windows: { rows: H, ms: 0 }, 'follows 1+0': { rows: H, ms: 0 }, heldRows: { rows: H, ms: 0 }, heldColumns: { rows: H, ms: 0 },
})
// the integrated GPU's kind: a whole masks pass of 3 ms
const slow = (): Costs => ({
  prepare: { rows: 1, ms: 2 }, pan: { rows: 1, ms: 12 }, masks: { rows: H, ms: 3 }, 'stuck 1+0': { rows: H, ms: 4 }, rows: { rows: H, ms: 1.5 }, windows: { rows: H, ms: 1.5 },
  'follows 1+0': { rows: H, ms: 25 }, heldRows: { rows: H, ms: 2 }, heldColumns: { rows: H, ms: 2 },
})
const FRAME = ['follows', 'heldRows', 'heldColumns'], OUTPUT = ['masks', 'stuck', 'rows', 'windows']
/** the index of output k's unit of `kind` */
const unitAt = (units: Unit[], k: number, kind: string) => units.findIndex((u) => u.output === k && u.kind === kind)

describe('the batch planner', () => {
  it('an output\'s units: its frame prepared when it changes, its engine job, then its frame\'s passes (when it changes) and its own, H rows each', () => {
    expect(kinds(2).map((u: Unit) => [u.kind, u.output, u.rows, u.job])).toEqual([
      ['prepare', 0, 1, true], ['pan', 0, 1, true], ['follows', 0, H, false], ['heldRows', 0, H, false], ['heldColumns', 0, H, false],
      ['masks', 0, H, false], ['stuck', 0, H, false], ['rows', 0, H, false], ['windows', 0, H, false],
      ['pan', 1, 1, true], ['masks', 1, H, false], ['stuck', 1, H, false], ['rows', 1, H, false], ['windows', 1, H, false],
    ])
  })

  it('nothing measured: one output a batch, every piece alone, a pass\'s first band FIRST rows', () => {
    const units = kinds(5)
    expect(batchOf(units, {}, room)).toBe(1)
    const s = nextSubmit(units, { unit: 2, y0: 0 }, {}, room)
    expect(s.pieces).toEqual([{ unit: 2, y0: 0, rows: FIRST, est: Infinity }])
    expect(s.next).toEqual({ unit: 2, y0: FIRST })
  })

  it('the first band read: the rest of the pass in bands its reading fits in the aim', () => {
    const costs: Costs = { masks: { rows: FIRST, ms: 0 } }
    const units = kinds(1)
    expect(spanOf(units[unitAt(units, 0, 'masks')]!, FIRST, costs, AIM)).toBe(H - FIRST)
    learn(costs, 'masks', H - FIRST, 0.066)
    expect([costs.masks!.rows, costs.masks!.ms]).toEqual([H - FIRST, 0.066])
  })

  it('a fast card: whole outputs in one submit up to the aim, one read', () => {
    const units = kinds(60)
    // a prepared frame adds its prepare and its three passes; every output its job and four passes, each a step at most
    const per = (k: number) => (k % 3 === 0 ? 0.1 + STEP + 3 * STEP : 0) + 0.9 + STEP + 4 * STEP
    let sum = 0, want = 0
    while (sum + per(want) <= AIM) sum += per(want++)
    expect(packs(fast())).toBe(true)
    // (slots past the jobs: the aim alone bounds it)
    const wide = { ...room, slots: 1000 }
    const n = batchOf(units, fast(), wide)
    expect(n).toBe(want)
    const mine = units.filter((u) => u.output < n)
    const s = nextSubmit(mine, { unit: 0, y0: 0 }, fast(), wide)
    expect(s.next.unit).toBe(mine.length)
    expect(s.pieces.every((p) => p.y0 === 0 && p.rows === mine[p.unit]!.rows)).toBe(true)
  })

  it('the engine\'s slots bound a submit\'s jobs: 8 slots, a prepare every output, 4 outputs', () => {
    const units = kinds(20, () => true)
    expect(batchOf(units, fast(), { ...room, slots: 8 })).toBe(4)
    const s = nextSubmit(units, { unit: 0, y0: 0 }, fast(), { ...room, slots: 8 })
    expect(s.pieces.filter((p) => units[p.unit]!.job)).toHaveLength(8)
  })

  it('the cap of pieces a submit, and of outputs a batch', () => {
    const units = kinds(200, () => false)
    const tiny: Costs = { ...fast(), pan: { rows: 1, ms: 0 } }
    // five pieces an output: its job and its four passes
    expect(batchOf(units, tiny, { ...room, cap: 20 })).toBe(4)
    expect(batchOf(units, tiny, { aim: 1000, slots: 1000, cap: 1000 })).toBe(MOST_OUTPUTS)
  })

  it('a card that does not pack (a whole masks pass over PACK_UNIT): one output a batch, one piece a submit', () => {
    const units = kinds(4)
    expect(packs(slow())).toBe(false)
    expect(batchOf(units, slow(), room)).toBe(1)
    let at = { unit: 0, y0: 0 }, submits = 0
    while (at.unit < 9) {
      const s = nextSubmit(units, at, slow(), room)
      expect(s.pieces).toHaveLength(1)
      at = s.next
      submits++
    }
    expect(submits).toBe(9)
  })

  it('a pass over the aim is cut in bands that each fit it: an output\'s, and a frame\'s', () => {
    const costs: Costs = { ...slow(), masks: { rows: H, ms: 70 }, 'follows 1+0': { rows: H, ms: 140 } }
    const units = kinds(1)
    for (const [kind, ms] of [['masks', 70], ['follows', 140]] as const) {
      const s = nextSubmit(units, { unit: unitAt(units, 0, kind), y0: 0 }, costs, room)
      expect(s.pieces[0]!.rows).toBe(Math.floor(AIM / ((ms + STEP) / H)))
      expect(s.pieces[0]!.est).toBeLessThanOrEqual(AIM)
    }
  })

  it('an engine job over the aim goes alone, even on a card that packs', () => {
    const costs: Costs = { ...fast(), zoom: { rows: 1, ms: 45 } }
    const units = unitsOf([{ kind: 'pan', prepare: true }, { kind: 'zoom', prepare: false }, { kind: 'pan', prepare: false }])
    expect(batchOf(units, costs, room)).toBe(1)
    const s = nextSubmit(units, { unit: unitAt(units, 1, 'zoom'), y0: 0 }, costs, room)
    expect(s.pieces.map((p) => units[p.unit]!.kind)).toEqual(['zoom'])
  })

  it('a card packs by its fastest recent masks pass: one stalled reading does not stop it', () => {
    const c: Costs = {}
    learn(c, 'masks', H, 0.03)
    learn(c, 'masks', H, 4)
    expect(packs(c)).toBe(true)
    const amd: Costs = {}
    for (const ms of [4.2, 3.9, 5.1]) learn(amd, 'masks', H, ms)
    expect(packs(amd)).toBe(false)
  })

  it('the reading kept: the larger piece, the slowest of the last RECENT of one size, a smaller piece not when slower', () => {
    const c: Costs = {}
    learn(c, 'rows', 64, 0.2)
    learn(c, 'rows', 64, 0.1)
    expect([c.rows!.rows, c.rows!.ms]).toEqual([64, 0.2])
    learn(c, 'rows', H, 0.1)
    expect([c.rows!.rows, c.rows!.ms]).toEqual([H, 0.1])
    learn(c, 'rows', 64, 5)
    expect([c.rows!.rows, c.rows!.ms]).toEqual([H, 0.1])
  })

  it('(the review of 89b8971, 2) a band bound: every pass in bands of at most that many rows, measured or not', () => {
    const units = kinds(1)
    const banded = { ...room, band: 13 }
    expect(spanOf(units[2]!, 0, {}, AIM, 13)).toBe(13)
    // 1,080 rows: 83 bands of 13 and one of 1, each of the 7 passes; CAP pieces a submit, the rest in the next
    const band = Array.from({ length: 84 }, (_, i) => [i * 13, i < 83 ? 13 : 1])
    const pieces = []
    for (let at = { unit: 0, y0: 0 }; at.unit < units.length;) {
      const s = nextSubmit(units, at, fast(), banded)
      expect(s.pieces.length).toBeLessThanOrEqual(CAP)
      pieces.push(...s.pieces)
      at = s.next
    }
    for (const kind of [...FRAME, ...OUTPUT]) expect(pieces.filter((p) => p.unit === unitAt(units, 0, kind)).map((p) => [p.y0, p.rows])).toEqual(band)
    expect(pieces).toHaveLength(2 + 7 * 84)
    // without the bound the measured passes run whole
    expect(nextSubmit(units, { unit: 0, y0: 0 }, fast(), room).pieces.map((p) => p.rows)).toEqual([1, 1, H, H, H, H, H, H, H])
  })

  it('(the review of step 5, 5) a stall in one kind\'s recent readings costs a batch that stall once, not in every piece', () => {
    const units = kinds(60)
    const costs = fast()
    for (let i = 0; i < RECENT - 1; i++) learn(costs, 'follows 1+0', H, 1)
    learn(costs, 'follows 1+0', H, 16.5)
    // every piece at its typical reading (a follows 1 ms), and the one stall over it, 15.5 ms, once
    const per = (k: number) => (k % 3 === 0 ? 0.1 + STEP + (1 + STEP) + 2 * STEP : 0) + 0.9 + STEP + 4 * STEP
    let sum = 15.5, want = 0
    while (sum + per(want) <= AIM) sum += per(want++)
    const wide = { ...room, slots: 1000 }
    expect(batchOf(units, costs, wide)).toBe(want)
    // the slowest of every kind summed (each fresh output's follows at 16.5) took 3 outputs where this takes 8
    expect(want).toBe(8)
    const mine = units.filter((u) => u.output < want)
    expect(nextSubmit(mine, { unit: 0, y0: 0 }, costs, wide).next.unit).toBe(mine.length)
    // a piece over the aim at its slowest still goes alone
    learn(costs, 'follows 1+0', H, 31)
    expect(batchOf(units, costs, wide)).toBe(1)
  })

  it('(the review of step 5, 6) follows and stuck are measured by the shot\'s moving tracks: a shot of more, or of others, starts unmeasured, FIRST rows a track', () => {
    const one = unitsOf([{ kind: 'pan', prepare: true }])
    const two = unitsOf([{ kind: 'pan', prepare: true }], [1, 1])
    const eight = unitsOf([{ kind: 'pan', prepare: true }], [8, 0])
    const at = (units: Unit[], kind: string) => units[unitAt(units, 0, kind)]!
    expect([keyOf(at(two, 'follows')), keyOf(at(two, 'stuck')), keyOf(at(two, 'masks')), keyOf(at(two, 'heldRows'))]).toEqual(['follows 1+1', 'stuck 1+1', 'masks', 'heldRows'])
    const costs = slow()
    // the integrated GPU's one translation: 156 ms a frame of follows, cut by the aim
    learn(costs, 'follows 1+0', H, 156)
    expect(spanOf(at(one, 'follows'), 0, costs, AIM)).toBe(Math.floor(AIM / ((156 + STEP) / H)))
    // a similarity beside it, or eight translations: not planned by it
    expect(spanOf(at(two, 'follows'), 0, costs, AIM)).toBe(FIRST / 2)
    expect(spanOf(at(eight, 'stuck'), 0, costs, AIM)).toBe(FIRST / 8)
    expect(nextSubmit(two, { unit: unitAt(two, 0, 'follows'), y0: 0 }, costs, room).pieces[0]!.est).toBe(Infinity)
    learn(costs, 'follows 1+1', FIRST / 2, 10)
    expect(spanOf(at(two, 'follows'), FIRST / 2, costs, AIM)).toBe(Math.floor(AIM / ((10 + STEP) / (FIRST / 2))))
    // and the simpler shot's cost is its own still
    expect(costs['follows 1+0']!.ms).toBe(156)
  })

  it('a cold first reading stands for RECENT readings, then ages out', () => {
    const c: Costs = {}
    learn(c, 'pan', 1, 49)
    for (let i = 1; i < RECENT; i++) learn(c, 'pan', 1, 0.2)
    expect(c.pan!.ms).toBe(49)
    learn(c, 'pan', 1, 0.2)
    expect(c.pan!.ms).toBe(0.2)
    learn(c, 'pan', 1, 0.7)
    expect(c.pan!.ms).toBe(0.7)
  })

  // (the review of step 8a, 2) a stalled whole masks reading cut the pass in two; a smaller piece was never kept, so the
  // stall stood for good: no packing when it came first, the pass in two bands for good either way
  const masks = { kind: 'masks', output: 0, rows: H, job: false } as Unit
  const pieces = (costs: Costs, n: number) => {
    for (let i = 0; i < n; i++) {
      const rows = spanOf(masks, 0, costs, AIM)
      learn(costs, 'masks', rows, 0.4 * rows / H)
    }
  }
  it('(the review of step 8a, 2) one stalled whole reading is forgotten after RECENT fast pieces of a smaller size', () => {
    const costs: Costs = {}
    learn(costs, 'masks', H, 0.4)
    learn(costs, 'masks', H, 60)
    // the stall cuts the pass in two bands while it is recent
    expect(spanOf(masks, 0, costs, AIM)).toBe(Math.floor(AIM / ((60 + STEP) / H)))
    pieces(costs, RECENT - 1)
    expect(costs.masks!.ms).toBe(60)
    pieces(costs, 1)
    expect(costs.masks!.ms).toBeLessThan(1)
    expect([spanOf(masks, 0, costs, AIM), packs(costs)]).toEqual([H, true])
    // whole again: its readings as before
    pieces(costs, RECENT)
    expect([costs.masks!.rows, costs.masks!.ms, spanOf(masks, 0, costs, AIM), packs(costs)]).toEqual([H, 0.4, H, true])
  })
  it('(the review of step 8a, 2) a first whole reading stalled: packing as soon as a smaller piece reads fast, whole after RECENT', () => {
    const costs: Costs = {}
    learn(costs, 'masks', H, 60)
    expect(packs(costs)).toBe(false)
    pieces(costs, 1)
    expect(packs(costs)).toBe(true)
    pieces(costs, RECENT - 1)
    expect([spanOf(masks, 0, costs, AIM), packs(costs)]).toEqual([H, true])
  })
  it('(the review of step 8a, 2) a smaller piece only lowers a cost: priced whole by its reading a row, it joins when under the slowest', () => {
    const c: Costs = {}
    learn(c, 'rows', H, 2)
    // 64 rows at 1 ms is (1 + STEP) / 64 a row: 18 ms a whole pass, over 2: not kept
    learn(c, 'rows', 64, 1)
    expect(c.rows!.seen).toEqual([2])
    // 540 rows at 0.5 ms: a whole pass at (0.5 + STEP) x 2 - STEP = 1.066, under 2: kept as that
    learn(c, 'rows', 540, 0.5)
    expect(c.rows!.seen!.length).toBe(2)
    expect(c.rows!.seen![1]).toBeCloseTo((0.5 + STEP) * 2 - STEP, 12)
    expect([c.rows!.rows, c.rows!.ms]).toEqual([H, 2])
  })
})

// a made-up card whose clock runs 1 ns a workgroup, the reference's frames in the store, the gate's results made up; its
// shot: one track moving 2 px a frame over 12 frames (the made-up plans' lead)
const SHOT: Shot = {
  tracks: [{ model: 'translation', support: 0.5, size: [H, W], frames: 12, matrices: Float64Array.from({ length: 108 }, (_, i) => (i % 9 === 2 ? 2 * Math.floor(i / 9) : [0, 4, 8].includes(i % 9) ? 1 : 0)) }],
  count: 12,
}
// (step 6) the lead's reading the identity: no pixel carried, no proof (the made-up plans' own moves stay the engine's)
const job = (plan: Plan) => ({ plan: { ...plan, samples: [matrixOf(SHOT.tracks[0]!, plan.n), ...plan.samples.slice(1)] }, tau: 0.01, shot: SHOT })
/** every pass of each output covered, its frame's on the outputs marked fresh (the first of a frame in its batch) */
const fill = (words: Uint32Array, fresh: boolean[]) => fresh.forEach((f, k) => words.set([H, H, H, H, ...(f ? [H, H, H] : [0, 0, 0])], k * RESULT_WORDS + DONE))
const card = async (slots = 32, band?: number, costs?: Costs, drags = false) => {
  const r = recorder({ timestamps: true, rate: () => 1 })
  const buffers: { size: number, getMappedRange: () => ArrayBuffer }[] = []
  const create = r.device.createBuffer
  ;(r.device as unknown as { createBuffer: (d: GPUBufferDescriptor) => unknown }).createBuffer = (d) => {
    const b = create(d)
    buffers.push(b as unknown as typeof buffers[number])
    return b
  }
  const e = await engine(r.g, 'reference', new Float32Array(65536), slots)
  for (let n = 0; n < 12; n++) e.put(n, new Uint16Array(32))
  const before = buffers.length
  // (step 7) the cards of steps 4 to 6 make no `dragged` call; drag.test.ts holds those
  const c = await gateOn(r.g, e, { band, ...(costs && { costs }), drags })
  const results = buffers.slice(before).find((b) => b.size === RESULTS * 4)!
  const words = new Uint32Array(results.getMappedRange())
  return { ...r, e, c, words }
}

describe('the card on a made-up device', () => {
  it('one layout for the gate\'s passes: 8 storage buffers, WebGPU\'s limit; (step 7) the detail\'s its own, 5', async () => {
    const { calls } = await card()
    const layouts = calls.filter((c) => c.startsWith('createBindGroupLayout')).map((c) => JSON.parse(c.replace(/^createBindGroupLayout #\d+ /, '')) as { binding: number, buffer?: { type: string } }[])
    const storage = (l: typeof layouts[number]) => l.filter((x) => x.buffer && x.buffer.type !== 'uniform')
    const gate = layouts.find((l) => l.some((x) => x.binding === 15))!, detail = layouts.find((l) => l.some((x) => x.binding === 16))!
    expect([storage(gate).length, storage(detail).map((x) => x.binding)]).toEqual([8, [3, 7, 8, 12, 16]])
  })

  it('results that no pass wrote are refused, never read as zeros', async () => {
    const { c } = await card()
    await expect(c.batch([job(translation(5))])).rejects.toThrow('the masks of output 0 of the batch covered 0 rows of 1080')
  })

  it('a pass that covered part of the frame is refused', async () => {
    const { c, words } = await card()
    fill(words, [true])
    words[DONE + 2] = H - 16
    await expect(c.batch([job(translation(5))])).rejects.toThrow('the windows of output 0 of the batch covered 1064 rows')
    // a frame's pass not run on its first output, or run on another
    fill(words, [true])
    words[DONE + 5] = 0
    await expect(c.batch([job(translation(5))])).rejects.toThrow('the heldRows of output 0 of the batch covered 0 rows of 1080')
    fill(words, [true])
    await c.batch([job(translation(5))])
    fill(words, [false])
    words[DONE + 4] = H
    await expect(c.batch([job(translation(5))])).rejects.toThrow('the follows of output 0 of the batch covered 1080 rows of 0')
  })

  it('cold, an output goes piece by piece, each awaited; measured, a batch of whole outputs is one submit and one read', async () => {
    const { c, words, calls } = await card()
    fill(words, [true])
    words.set([1234, 5, 9, 77, 3], COUNT)
    words.set([101, 3, 0, 40, 2], MOST)
    const maps = () => calls.filter((x) => x.startsWith('mapAsync')).length
    const first = await c.batch([job(translation(5)), job(zoom(5))])
    expect(first).toEqual([{ bad: 1234, ghost: 5, apart: 9, stuck: 77, torn: 3, carried: 0, badMost: 101, ghostMost: 3, stuckMost: 40, tornMost: 2, carriedMost: 0 }])
    // the prepare, the pan, then each of the 7 passes' first band of 64 rows and the rest of it
    expect(c.stats.submits).toBe(2 + 7 * 2)
    expect(maps()).toBe(16)
    const plans = [translation(5), zoom(5), still(6), translation(6), translation(5)]
    // the zoom and the still lead have no reading yet: each alone in a batch of its own
    fill(words, [false])
    expect(await c.batch(plans.map(job))).toHaveLength(1)
    await c.batch([job(zoom(5))])
    fill(words, [true])
    await c.batch([job(still(6))])
    const before = c.stats.submits, mapped = maps()
    fill(words, [true, false, true, false, true])
    expect(await c.batch(plans.map(job))).toHaveLength(5)
    expect(c.stats.submits - before).toBe(1)
    expect(maps() - mapped).toBe(1)
  })

  it('an engine of 8 slots: a batch writes 8 jobs at most before its submit', async () => {
    const { c, words } = await card(8)
    fill(words, [true])
    await c.batch([job(translation(5))])
    const many = Array.from({ length: 12 }, (_, k) => job(translation(k % 2 ? 5 : 6)))
    fill(words, [true, true, true, true])
    expect(await c.batch(many)).toHaveLength(4)
  })

  it('(the review of 89b8971, 2) a card of bands of 13 rows: each pass in 84 dispatches, every row covered once', async () => {
    const { c, words, calls } = await card(32, 13)
    fill(words, [true])
    const at = calls.length
    await c.batch([job(translation(5))])
    expect(calls.slice(at).filter((x) => x.startsWith('  dispatchWorkgroups 120 1')).length).toBe(7 * 84)
    expect([...FRAME, ...OUTPUT].map((k) => c.stats.encoded[k as keyof typeof c.stats.encoded])).toEqual([84, 84, 84, 84, 84, 84, 84])
    await expect(card(32, 0)).rejects.toThrow('a band of 0 rows')
  })

  it('destroy frees the card\'s buffers, and a batch after it throws', async () => {
    const { c, made } = await card()
    const n = made.filter((m) => !m.destroyed).length
    c.destroy()
    expect(made.filter((m) => !m.destroyed).length).toBe(n - 5)
    await expect(c.batch([job(translation(5))])).rejects.toThrow('destroyed')
    expect(c.bytes).toBe(2 * W * H * 4 + RESULTS * 4 + 2 * PIECES * 256 + 16 * PIECES)
  })

  it('the follows\' buffer: made at the first batch for its shot\'s moving tracks, made again larger for more, freed with the card', async () => {
    const { c, words, made } = await card()
    const fixed = c.bytes
    fill(words, [true])
    await c.batch([job(translation(5))])
    expect(c.bytes - fixed).toBe(wordsOf(1) * 4)
    // a shot of two moving tracks (the made-up translation plan's second reading is a zoom): a larger buffer, and its
    // first output prepares its frame again, since the follows word went with the old one
    const two: Shot = { tracks: [SHOT.tracks[0]!, { ...SHOT.tracks[0]!, model: 'similarity', matrices: Float64Array.from({ length: 108 }, (_, i) => [1 + 0.01 * Math.floor(i / 9), 0, -3, 0, 1 + 0.01 * Math.floor(i / 9), -1, 0, 0, 1][i % 9]!) }], count: 12 }
    const prepares = c.stats.encoded.prepare
    fill(words, [true])
    await c.batch([{ ...job(translation(5)), shot: two }])
    expect(c.bytes - fixed).toBe(wordsOf(2) * 4)
    expect(c.stats.encoded.prepare).toBe(prepares! + 1)
    const live = made.filter((m) => !m.destroyed).length
    c.destroy()
    expect(made.filter((m) => !m.destroyed).length).toBe(live - 6)
  })

  it('(the review of step 5, 1) a batch of another shot over the frame the last ended on makes that frame\'s follows again', async () => {
    const { c, words } = await card(32, undefined, fast())
    fill(words, [true])
    await c.batch([job(translation(5))])
    const before = { ...c.stats.encoded }
    // the same frame 5, another shot (other tracks, other length): its follows word is not the last shot's
    const other: Shot = { tracks: [{ ...SHOT.tracks[0]!, matrices: Float64Array.from(SHOT.tracks[0]!.matrices!, (v, i) => (i % 9 === 2 ? 2 * v : v)) }], count: 6 }
    fill(words, [true])
    await c.batch([{ ...job(translation(5)), shot: other }])
    expect([c.stats.encoded.follows! - before.follows!, c.stats.encoded.heldRows! - before.heldRows!, c.stats.encoded.heldColumns! - before.heldColumns!]).toEqual([1, 1, 1])
    // and the same shot again over that frame: nothing made again
    const after = { ...c.stats.encoded }
    fill(words, [false])
    await c.batch([{ ...job(translation(5)), shot: other }])
    expect([c.stats.encoded.follows, c.stats.encoded.prepare]).toEqual([after.follows, after.prepare])
  })

  it('a batch is of one shot, with MOST_MOVING moving tracks at most', async () => {
    const { c } = await card()
    await expect(c.batch([job(translation(5)), { ...job(translation(5)), shot: { ...SHOT } }])).rejects.toThrow('one shot')
    const nine: Shot = { tracks: Array.from({ length: 9 }, () => SHOT.tracks[0]!), count: 12 }
    await expect(c.batch([{ ...job(translation(5)), shot: nine }])).rejects.toThrow('9 moving tracks, over 8')
  })

  it('(the review of step 4, a) a batch that throws while it is encoded leaves no frame known: the next prepares it again', async () => {
    const { c, words } = await card(32, undefined, fast())
    fill(words, [true])
    await c.batch([job(translation(5))])
    const prepares = c.stats.encoded.prepare!
    // frame 6 prepared in the same submit as an output that reads a frame not in the store: its encoding throws, the
    // submit is never made, and P still holds frame 5
    const bad = translation(6)
    bad.candidates = [{ ...bad.candidates[0]!, m: 40 }]
    await expect(c.batch([job(translation(6)), job(bad)])).rejects.toThrow('frame 40 is not in the store')
    expect(c.stats.encoded.prepare).toBe(prepares + 1)
    fill(words, [true])
    await c.batch([job(translation(6))])
    expect(c.stats.encoded.prepare).toBe(prepares + 2)
    // (the failed batch's follows was encoded too, never run)
    expect(c.stats.encoded.follows).toBe(3)
  })

  it('(the review of step 4, a) a batch that throws after its prepare ran (a card that does not pack): the next prepares its frame again', async () => {
    const { c, words } = await card(32, undefined, slow())
    fill(words, [true])
    await c.batch([job(translation(5))])
    const prepares = c.stats.encoded.prepare!
    // frame 6's prepare goes alone and runs (P now holds frame 6), then its output's encoding throws
    const bad = translation(6)
    bad.candidates = [{ ...bad.candidates[0]!, m: 40 }]
    await expect(c.batch([job(bad)])).rejects.toThrow('frame 40 is not in the store')
    expect(c.stats.submits).toBeGreaterThan(0)
    fill(words, [true])
    await c.batch([job(translation(5))])
    expect(c.stats.encoded.prepare).toBe(prepares + 2)
  })
})

// (step 6) The proof of a frame and carried on the made-up device: SHOT's lead moves 2 px a frame and an output's sample
// lies 4 px behind its frame, so the lead carries every pixel 4 px (CARRY 3): each output reads its frame's proof.
const carrying = (n: number, plan = translation(n)) => ({ plan: { ...plan, samples: [[1, 0, 2 * n - 4, 0, 1, 0, 0, 0, 1], ...plan.samples.slice(1)] }, tau: 0.01, shot: SHOT })
/** proof j of the batch run whole on sides 0 and 1 (no pixel lit, so the cells count none) */
const fillHold = (words: Uint32Array, j: number) => {
  const at = holdWordsAt(j)
  words.fill(0, at, at + HOLD_WORDS)
  words.set([H, 0, H, 0, H, H, H, 0, 0, 0, 0, 3, 0, 0, 0, 3], at)
}
const HOLD_KINDS = ['holdsFrame', 'warpRows', 'warpColumns', 'holdsLight', 'cellMedians', 'holdsGrid', 'pairBits', 'holdsTold', 'holdsBits'] as const
// a 5090-like card that has read every proof's kind
const measured = (): Costs => ({
  ...fast(), ...Object.fromEntries(HOLD_KINDS.map((k) => [k === 'holdsGrid' ? k : `${k} 1+0`, { rows: k === 'holdsFrame' || k === 'holdsGrid' ? 1 : k === 'cellMedians' ? 27 : H, ms: 0 }])),
})
/** each pipeline's id by its label, from the calls */
const ids = (calls: string[]) => new Map(calls.flatMap((c) => {
  const m = /^createComputePipelineAsync #(\d+) (.+?) layout/.exec(c)
  return m ? [[m[2]!, m[1]!] as const] : []
}))
/** the calls cut at each submit: which pipelines each submit's passes set, and its copies */
const submitsOf = (calls: string[], from: number) => {
  const out: string[][] = [[]]
  for (const c of calls.slice(from)) {
    out.at(-1)!.push(c)
    if (c.startsWith('submit')) out.push([])
  }
  return out.filter((s) => s.some((c) => c.startsWith('submit')))
}

describe('(step 6) the proof on a made-up device', () => {
  it('the units: per side the frames, the warp, the lighting, its cells and grid, the bits and the told test; the plane; then the outputs that read it', () => {
    const h = { n: 5, hold: 0, sides: [0, 1], plain: [true, false] }
    const units = unitsOf([{ kind: 'pan', prepare: true, holds: [h] }, { kind: 'pan', prepare: false }])
    expect(units.slice(0, 19).map((u) => [u.kind, u.side ?? '-', u.hold])).toEqual([
      ['holdsFrame', 0, 0], ['warpRows', 0, 0], ['warpColumns', 0, 0], ['holdsLight', 0, 0], ['cellMedians', 0, 0], ['holdsGrid', 0, 0], ['pairBits', 0, 0], ['holdsTold', 0, 0],
      ['holdsFrame', 1, 0], ['warpRows', 1, 0], ['holdsLight', 1, 0], ['cellMedians', 1, 0], ['holdsGrid', 1, 0], ['pairBits', 1, 0], ['holdsTold', 1, 0],
      ['holdsBits', '-', 0], ['prepare', '-', undefined], ['pan', '-', undefined], ['follows', '-', undefined],
    ])
    // the grid's cost is not the tracks': it reads the cells alone
    expect([keyOf(units[5]!), keyOf(units[6]!)]).toEqual(['holdsGrid', 'pairBits 1+0'])
    // measured, the proof and both outputs in one submit
    expect(nextSubmit(units, { unit: 0, y0: 0 }, measured(), room).next.unit).toBe(units.length)
    // the cells: 4 cell rows while unmeasured
    expect(spanOf(units[4]!, 0, {}, AIM)).toBe(4)
  })

  it('cold: the proof, its grid made on the card from its cells (nothing of them read back), then the output reading it (its tag the proof\'s), one submit', async () => {
    const { c, words, calls, device } = await card(32, undefined, measured())
    const params: Uint32Array[] = []
    const write = device.queue.writeBuffer
    ;(device.queue as unknown as { writeBuffer: (...x: unknown[]) => void }).writeBuffer = (b, at, data, offset, size) => {
      if ((b as { size: number }).size === 2 * PIECES * 256 && at === 0) params.push(new Uint32Array((data as Uint32Array).slice(0, (size as number) ?? undefined)))
      write(b as GPUBuffer, at as number, data as BufferSource, offset as number, size as number)
    }
    fill(words, [true])
    fillHold(words, 0)
    const at = calls.length
    const [read] = await c.batch([carrying(5)])
    expect(read!.carried).toBe(0)
    const pipes = ids(calls)
    const subs = submitsOf(calls, at)
    expect(subs).toHaveLength(1)
    const set = subs[0]!.filter((x) => x.startsWith('  setPipeline'))
    const all = (label: string) => set.flatMap((x, i) => (x === `  setPipeline #${pipes.get(label)}` ? [i] : []))
    // each side's cells, then its grid, then its bits; the plane, then the output's stuck pass
    const [cells, grid, bits] = [all('holds cellMedians'), all('holds holdsGrid'), all('holds pairBits')]
    expect([cells.length, grid.length, bits.length]).toEqual([2, 2, 2])
    for (const s of [0, 1]) expect(cells[s]! < grid[s]! && grid[s]! < bits[s]!).toBe(true)
    expect(all('holds holdsBits')[0]!).toBeLessThan(all('gateStuck')[0]!)
    // the cells stay on the card: no copy from their buffer, no grid written by the host
    const of = (size: number) => calls.find((x) => x.startsWith('createBuffer #') && x.split(' ')[2] === String(size))!.split(' ')[1]
    expect(calls.slice(at).filter((x) => x.startsWith(`copyBufferToBuffer ${of(MOST_HOLDS * 2 * CELLS * 4)} `) || x.startsWith(`writeBuffer ${of(MOST_HOLDS * 2 * 3 * 27 * 48 * 4)} `))).toEqual([])
    expect(c.stats.proofs).toBe(1)
    // the tag holdsBits writes is the one the output's stuck pass reads
    const entries = params.at(-1)!
    const tags = Array.from({ length: entries.length / 64 }, (_, k) => entries.subarray(64 * k, 64 * k + 16))
    const stuck = tags.find((x) => x[10] !== 0 && x[10] !== 0xffffffff && x[0] === 0 && x[1] === H && x[5] === 1)!
    // a proof's entry (evidence.wgsl U): five floats, then y0, rows, slot, back, front, side, at (holdsBits: the tag)
    const plane = tags.filter((x) => x[6] === H && x[10] === 3 && x[11] === stuck[10])
    expect(stuck[10]).toBeGreaterThan(0)
    expect(plane.length).toBeGreaterThan(0)
    expect(c.plane).toEqual({ n: 5, tag: stuck[10] })
  })

  it('(the review of step 6, 1) a measured card makes the proofs of three frames in one batch in one awaited submit', async () => {
    const { c, words } = await card(32, undefined, measured())
    fill(words, [true, true, true])
    for (let j = 0; j < 3; j++) fillHold(words, j)
    const before = c.stats.submits
    expect(await c.batch([carrying(5), carrying(6), carrying(7)])).toHaveLength(3)
    expect([c.stats.submits - before, c.stats.proofs]).toEqual([1, 3])
  })

  it('another output of the frame reads the proof made before; the next frame\'s proof is made in its own batch, one submit', async () => {
    const { c, words } = await card(2, undefined, measured())
    fill(words, [true])
    fillHold(words, 0)
    // two jobs a batch (2 slots): one output
    expect(await c.batch([carrying(5), carrying(6)])).toHaveLength(1)
    expect(c.stats.proofs).toBe(1)
    // frame 5 again: nothing made
    fill(words, [false])
    const before = c.stats.submits
    await c.batch([carrying(5, translation(5, 3.5))])
    expect([c.stats.proofs, c.stats.submits - before]).toEqual([1, 1])
    fill(words, [true])
    fillHold(words, 0)
    await c.batch([carrying(6)])
    expect([c.stats.proofs, c.stats.submits - before, c.plane?.n]).toEqual([2, 2, 6])
  })

  it('a pass of the proof that did not run whole, cells that do not count the lighting, a word read unwritten, a plane of another making: the batch fails', async () => {
    const cases: [string, (w: Uint32Array) => void][] = [
      ['frame 5\'s proof: the lighting of side 1 covered 1000 rows of 1080', (w) => { w[holdWordsAt(0) + 2] = 1000 }],
      ['frame 5\'s proof: side 0: the cells count 0 pixels of the lighting\'s 7 in channel 0', (w) => { w[holdWordsAt(0) + 1] = 7 }],
      ['frame 5\'s proof: side 1: the cells count 6 pixels of the lighting\'s 0 in channel 2', (w) => { w[holdWordsAt(0) + 14] = 6 }],
      ['frame 5\'s proof: the grid of side 0 made 2 channels of 3', (w) => { w[holdWordsAt(0) + 11] = 2 }],
      ['frame 5\'s proof: the told test of side 0 covered 0 rows of 1080', (w) => { w[holdWordsAt(0) + 4] = 0 }],
      ['frame 5\'s proof: the plane covered 13 rows of 1080', (w) => { w[holdWordsAt(0) + 6] = 13 }],
      ['frame 5\'s proof: 3 words read before their pass wrote them', (w) => { w[holdWordsAt(0) + 7] = 3 }],
      ['output 0 of the batch read a holds plane of another making in 1 bands', (w) => { w[TAGGED] = 1 }],
    ]
    for (const [error, change] of cases) {
      const { c, words } = await card(32, undefined, measured())
      fill(words, [true])
      fillHold(words, 0)
      change(words)
      await expect(c.batch([carrying(5)])).rejects.toThrow(error)
    }
  })

  it('a batch whose proof failed leaves nothing known: the next makes the proof again, writes every side\'s word SENT again, reads no old plane', async () => {
    const { c, words, calls } = await card(32, undefined, measured())
    fill(words, [true])
    fillHold(words, 0)
    words[holdWordsAt(0) + 6] = 0
    await expect(c.batch([carrying(5)])).rejects.toThrow('the plane covered 0 rows')
    expect(c.plane).toBeUndefined()
    const sent = () => calls.filter((x) => / \d+ 16588800 /.test(x) && x.startsWith('writeBuffer')).length
    const was = { light: c.stats.encoded.holdsLight!, sent: sent() }
    fillHold(words, 0)
    await c.batch([carrying(5)])
    expect([c.stats.encoded.holdsLight! - was.light, sent() - was.sent]).toEqual([2, 1])
    expect(c.plane?.n).toBe(5)
    // the next batch of the frame: no word written again
    fill(words, [false])
    await c.batch([carrying(5)])
    expect(sent() - was.sent).toBe(1)
  })

  it('a throw while a proof is encoded (its frame\'s neighbour not in the store): the plane unknown, the next makes it again', async () => {
    const { c, words, e } = await card(32, undefined, measured())
    fill(words, [true])
    fillHold(words, 0)
    await c.batch([carrying(5)])
    expect(c.plane?.n).toBe(5)
    e.forget()
    for (let n = 0; n < 12; n++) if (n !== 7) e.put(n, new Uint16Array(32))
    fill(words, [true])
    await expect(c.batch([carrying(6)])).rejects.toThrow('frame 7 is not in the store')
    expect(c.plane).toBeUndefined()
    e.put(7, new Uint16Array(32))
    fillHold(words, 0)
    const made = c.stats.proofs
    await c.batch([carrying(5)])
    expect([c.stats.proofs - made, c.plane?.n]).toEqual([1, 5])
  })

  it('the proof\'s buffers: made at the first proof, by name, freed with the card', async () => {
    const { c, words, made } = await card(32, undefined, measured())
    const fixed = c.bytes
    fill(words, [true])
    await c.batch([job(translation(5))])
    expect(c.proofBytes).toEqual({})
    fill(words, [true])
    fillHold(words, 0)
    await c.batch([carrying(6)])
    const p = c.proofBytes as Record<string, number>
    // the reference's frames two words a pixel; two sides' masks; the cells, grids and records of MOST_HOLDS proofs
    expect([p.a, p.c, p.masks, p.cells, p.grid]).toEqual([2 * W * H * 4, 2 * W * H * 4, 2 * W * H * 4, MOST_HOLDS * 2 * 2 * 3 * 27 * 48 * 4, MOST_HOLDS * 2 * 3 * 27 * 48 * 4])
    expect(c.bytes - fixed - wordsOf(1) * 4).toBe(Object.values(p).reduce((s, x) => s + x, 0))
    const live = made.filter((m) => !m.destroyed).length
    c.destroy()
    expect(made.filter((m) => !m.destroyed).length).toBe(live - 6 - 6)
  })
})
