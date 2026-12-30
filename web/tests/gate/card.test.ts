import { describe, expect, it, vi } from 'vite-plus/test'

import type { Costs, Unit } from '../../src/gate/card.ts'
import type { Shot } from '../../src/gate/follows.ts'
import type { Plan } from '../../src/render/host.ts'

import { bandsSize, batchOf, BLOCK_DEPTH, BLOCK_DONE, BOXED, callWordsAt, cardBytes, COUNT, countsOf, DETAIL, DONE, estOf, gateOn, HOLD_WORDS, holdWordsAt, keyOf, learn, MASK, MOST, MOST_HOLDS, LONE_OUTPUTS, MOST_OUTPUTS, nextSubmit, ownOf, packs, PASSES, PIECES, pricedAt, RECENT, RESULT_WORDS, RESULTS, resultsSize, SEAM_REACH, spanOf, TAGGED, UNLAYERED, unitsOf } from '../../src/gate/card.ts'
import { windowMost } from '../../harness/windows.ts'
import { carryAt, frameAt, FRAME_RECORD, frameWords, IDENT, identityWords, outputAt, OUTPUT_RECORD, outputWords, wordsOf } from '../../src/gate/follows.ts'
import { pairAt, REACH_WORDS } from '../../src/gate/seam.ts'
import { meanOf } from '../../src/gate/order.ts'
import { AUTO_CARRY, carryWords, CELLS, jobAt, jobWords, leadReading } from '../../src/gate/holds.ts'
import { CALL_PASSES, CALL_RAN, CALL_WORDS, DRAGGED_AT, JUDGED_AT, MOST_CALLS, TEXTURE_AT, TILES } from '../../src/gate/drag.ts'
import { AIM, CAP, FIRST } from '../../src/gate/submits.ts'
import { H, W } from '../../src/host.ts'
import { PACK_UNIT, SERIES } from '../../src/link/measure.ts'
import { STEP } from '../../src/pace.ts'
import { curveOf, matrixOf } from '../../src/record/track.ts'
import { planOf } from '../../src/render/host.ts'
import { engine } from '../../src/render/index.ts'
import { units16 } from '../../src/source/host.ts'
import { still, translation, zoom } from '../render/plans.ts'
import { recorder } from '../render/recorder.ts'
import { DETAIL_ROWS } from '../../src/gate/drag.ts'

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
const cardMost = (words: Uint32Array, w: number, h: number, boxed = BOXED, centres?: Uint8Array) => {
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
      if (centres && (even >>> 24) > 15) centres[y * w + x] = 1
      for (let k = 0; k < 8; k++) if ((boxed >>> k) & 1) most[k] = Math.max(most[k]!, ((k & 1 ? odd : even) >>> (8 * (k >> 1))) & 255)
    }
  }
  return most
}

describe('the depth of the bare block', () => {
  const w = 64, h = 43
  const depth = (x: number, y: number) => Math.min(x + 1, w - x, y + 1, h - y)
  const window = (x: number, y: number, visit: (u: number, v: number) => void) => {
    for (let v = Math.max(0, y - 7); v <= Math.min(h - 1, y + 7); v++) {
      for (let u = Math.max(0, x - 7); u <= Math.min(w - 1, x + 7); u++) visit(u, v)
    }
  }
  // cli._bare: pool the depths at every window centre with over 15 bare pixels.
  const reference = (mask: Uint8Array) => {
    let deep = 0
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let count = 0, here = 0
      window(x, y, (u, v) => {
        if (mask[v * w + u]) {
          count++
          here = Math.max(here, depth(u, v))
        }
      })
      if (count > 15) deep = Math.max(deep, here)
    }
    return deep
  }
  // gateBlockDepth visits the centres from the bare pixels instead.
  const onCard = (mask: Uint8Array) => {
    const centres = new Uint8Array(w * h)
    const most = cardMost(Uint32Array.from(mask, (b) => b << MASK.bare), w, h, BOXED, centres)
    let count = 0, deep = 0
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (mask[y * w + x]) {
      count++
      window(x, y, (u, v) => {
        if (centres[v * w + u]) deep = Math.max(deep, depth(x, y))
      })
    }
    return [most[MASK.bare], count, deep]
  }

  it('a block three pixels deep and a sliver twelve deep still give three', () => {
    const mask = maskOf(w, h, (x, y) => (x < 3 && y < 20) || (x === 38 && y < 12))
    expect(onCard(mask)).toEqual([45, 72, 3])
    expect(reference(mask)).toBe(3)
  })

  it('exactly 15 in the square never count as a block, including at the last pixel', () => {
    expect(onCard(maskOf(w, h, block(w - 15, h - 1, 15, 1)))).toEqual([15, 15, 0])
    expect(onCard(maskOf(w, h, block(w - 8, h - 2, 8, 2)))).toEqual([16, 16, 2])
  })

  it('sparse and dense masks match the reference including partially padded windows', () => {
    let seed = 102
    for (const p of [0, 0.015, 0.045, 0.06, 0.07, 0.2, 1]) {
      const mask = maskOf(w, h, () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32 < p)
      expect(onCard(mask)).toEqual([direct(mask, w, h), mask.reduce((a, b) => a + b, 0), reference(mask)])
    }
  })
})

describe('the mask word and its sums', () => {
  it('seven masks, all boxed except apart', () => {
    expect(Object.values(MASK)).toEqual([0, 1, 2, 3, 4, 5, 6])
    expect(BOXED).toBe(123)
  })

  it('the results: counts, maxima, the rows each pass covered, the plane\'s tag check and the detail\'s rows do not overlap; the proofs\' words after every output\'s, the calls\' after them', () => {
    expect(COUNT + 8).toBeLessThanOrEqual(MOST)
    expect(MOST + 8).toBeLessThanOrEqual(DONE)
    expect(DONE + PASSES.length).toBeLessThanOrEqual(TAGGED)
    expect([TAGGED + 1, DETAIL + 1, BLOCK_DEPTH + 1, BLOCK_DONE + 1, SEAM_REACH + 1]).toEqual([DETAIL, BLOCK_DEPTH, BLOCK_DONE, SEAM_REACH, RESULT_WORDS - 4])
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
      const boxed = [MASK.bad, MASK.ghost, MASK.stuck, MASK.torn, MASK.carried, MASK.bare]
      const words = Uint32Array.from({ length: w * h }, () => boxed.reduce<number>((v, k) => v | (random() < p ? 1 << k : 0), 0) | 0x84)
      const most = cardMost(words, w, h)
      for (const k of boxed) expect(most[k]).toBe(windowMost(Uint8Array.from(words, (v) => (v >>> k) & 1), w, h))
      expect([most[2], most[7]]).toEqual([0, 0])
    }
  })
})

describe('the rows: shares by meanOf, and a row a later step must complete', () => {
  const read = { bad: 1234, ghost: 5, apart: 227057, stuck: 77, torn: 3, carried: 12, badMost: 101, ghostMost: 3, stuckMost: 40, tornMost: 2, carriedMost: 7, bare: [0, 0, 0] as const }
  it('a share is the count\'s float32 mean; the blobs the window maxima', () => {
    expect(ownOf(read)).toEqual({
      'made up': meanOf(1234, W * H), 'moved': meanOf(227057, W * H), 'blob': 101, 'ghost': meanOf(5, W * H), 'ghost blob': 3,
      'stuck': meanOf(77, W * H), 'stuck blob': 40, 'torn blob': 2, 'carried blob': 7, 'border blob': 0,
    })
    // with a graphic to keep in place: the pixels that no other frame shows behind it
    expect(ownOf({ ...read, doubtMost: 18 })['border blob']).toBe(18)
  })

  it('(the review of step 4, b; step 6) the card\'s rows, carried blob among them, make a row; the rows a moved attempt has as 0 by construction are 0, repetition absent', () => {
    const own = ownOf({ ...read, apart: 9 })
    const c = countsOf(own)
    expect(c.moved).toBe(meanOf(9, W * H))
    expect([c['carried blob'], c['border blob'], c['held back'], c['held back twice']]).toEqual([7, 0, 0, 0])
    expect(UNLAYERED).toEqual({ 'held back': 0, 'held back twice': 0 })
    expect('repetition' in c).toBe(false)
    // a row the card did not measure is never a zero
    expect(() => countsOf({ ...own, 'carried blob': Number.NaN })).toThrow('the row has no carried blob')
    for (const k of ['stuck', 'stuck blob', 'torn blob', 'carried blob', 'border blob'] as const) {
      const { [k]: _, ...less } = own
      expect(() => countsOf(less as typeof own)).toThrow(`the row has no ${k}`)
    }
  })
})

const room = { aim: AIM, slots: 32, cap: CAP }
const kinds = (n: number, prepare = (k: number) => k % 3 === 0) => unitsOf(Array.from({ length: n }, (_, k) => ({ kind: 'pan' as const, prepare: prepare(k) })))
// a 5090-like card: a pan 0.9 ms, a prepare 0.1, each gate pass under a step a whole frame
const fast = (): Costs => ({
  patches: { rows: H, ms: 0 },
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

  it('stops issuing passes at the first output outside the batch budget', () => {
    const inputs = Array.from({ length: MOST_OUTPUTS }, (_, n) => ({ kind: 'pan' as const, prepare: n === 0 }))
    const all = unitsOf(inputs)
    for (const costs of [fast(), slow(), {}]) {
      const tight = { ...room, slots: 3 }
      const count = batchOf(all, costs, tight)
      const visited: number[] = []
      const offered = inputs.map((o, k) => ({ ...o, get kind() { visited.push(k); return o.kind } }))
      const prefix = unitsOf(offered, [1, 0], false, { costs, room: tight })
      expect(prefix).toEqual(all.filter((u) => u.output < count))
      expect(visited).toEqual(Array.from({ length: Math.min(count + 1, MOST_OUTPUTS) }, (_, k) => k))
    }
  })

  it('prices a split pass once per submit and reads the next price afresh', () => {
    const u: Unit = { kind: 'rows', rows: H, output: 0, job: false }
    const price = { rows: H, ms: 0.25, seen: [0.2, 0.25] }
    let reads = 0
    const costs: Costs = { ...fast(), get rows() { reads++; return price } }
    const at = { unit: 0, y0: 0 }
    const first = nextSubmit([u], at, costs, { ...room, band: 13 })
    expect(first.pieces).toHaveLength(Math.ceil(H / 13))
    expect(reads).toBe(1)
    price.ms = 48
    price.seen = [48]
    expect(nextSubmit([u], at, costs, room).pieces[0]!.rows).toBe(Math.floor(AIM / ((48 + STEP) / H)))
    expect(reads).toBe(2)
  })

  it('does not price the next pass when submits must go alone', () => {
    let reads = 0
    const costs: Costs = { ...slow(), get pan() { reads++; return { rows: 1, ms: 8 } } }
    const planned = nextSubmit(kinds(3), { unit: 0, y0: 0 }, costs, room)
    expect(planned.next).toEqual({ unit: 1, y0: 0 })
    expect(reads).toBe(0)
  })

  it('visits a priced output once in a wide offer and preserves the upper median of each history', () => {
    const raw = kinds(48, () => false)
    let visits = 0
    const units = raw.map((u) => ({ ...u, get output() { visits++; return u.output } }))
    const wide = { aim: 1000, slots: 64, cap: 512 }
    expect(batchOf(units, fast(), wide)).toBe(48)
    expect(visits).toBeLessThan(3 * raw.length)
    for (let n = 1; n <= 2 * RECENT; n++) {
      const seen = Array.from({ length: n }, (_, i) => (17 * i + 3) % 13)
      const before = seen.slice()
      const price = estOf(units[0]!, 1, { pan: { rows: 1, ms: 12, seen } })
      expect(price.typical).toBe(before.toSorted((a, b) => a - b)[n >> 1]! + STEP)
      expect(seen).toEqual(before)
    }
  })

  it('keeps both neighbours of each proof in order and charges one proof slot per drawing', () => {
    const units = unitsOf(Array.from({ length: MOST_HOLDS + 1 }, (_, n) => ({
      kind: 'pan', prepare: true, follows: false, passes: 'empty',
      holds: [{ n, hold: n, sides: [0, 1], plain: [true, false] }],
    })), [2, 1], true)
    expect(units.filter((u) => u.output === 0).map((u) => u.kind)).toEqual([
      'holdsShift', 'cellMedians', 'holdsGrid', 'pairBits',
      'warpRows', 'holdsLight', 'cellMedians', 'holdsGrid', 'pairBits', 'holdsBits',
      'prepare', 'pan',
    ])
    const costs = fast()
    for (const u of units) costs[keyOf(u)] = { rows: u.rows, ms: 0 }
    expect(batchOf(units, costs, { aim: 1000, slots: 64, cap: 512 })).toBe(MOST_HOLDS)
  })

  it('reprices partial rows in order and leaves every previously published window unchanged', () => {
    const costs: Costs = {}
    const seen: NonNullable<Costs[string]>[] = []
    const snapshots: typeof seen = []
    for (let i = 0; i <= 2 * RECENT; i++) {
      learn(costs, 'rows', i % 3 ? 64 : 144, i / 10)
      const now = costs.rows!
      seen.push(now)
      snapshots.push(structuredClone(now))
      expect(now.told).toHaveLength(Math.min(i + 1, RECENT))
      expect(now.seen).toEqual(now.told!.map(([rows, ms]) => pricedAt('rows', rows, ms, 144)))
    }
    expect(seen).toEqual(snapshots)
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
    // an edge band takes as many of the uniform's entries as a piece
    const bands: Unit = { kind: 'seam', output: 0, job: false, rows: 100, first: 1, most: 8 }
    expect(nextSubmit([...units.slice(0, 5), bands], { unit: 0, y0: 0 }, { ...tiny, seam: { rows: 8, ms: 0 } }, { ...room, cap: 29 }).next).toEqual({ unit: 5, y0: 24 })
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

  it('a card that does not pack takes a few outputs a batch, as many as 48 ms of measured work', () => {
    const each = (ms: number): Costs => Object.fromEntries(Object.entries(slow()).map(([kind, c]) => [kind, { ...c!, ms }]))
    // the first output has nine pieces, the two after it on the same frame five, the fourth nine again, each a step of the
    // clock over its reading
    for (const [ms, taken] of [[1.2, 4], [1.6, 4], [1.7, 3], [2.4, 3], [2.5, 2], [3.3, 2], [3.4, 1], [20, 1]] as const) {
      expect(packs(each(ms))).toBe(false)
      expect(batchOf(kinds(8), each(ms), room), `${ms} ms a piece`).toBe(taken)
    }
    expect(batchOf(kinds(3), each(1.2), room)).toBe(3)
    // a kind never measured could take any time: its output goes alone, or waits for the next batch
    const unknown = each(1.2)
    delete unknown.pan
    expect(batchOf(kinds(8), unknown, room)).toBe(1)
    const late = unitsOf([{ kind: 'pan', prepare: true }, { kind: 'zoom', prepare: false }, { kind: 'pan', prepare: false }])
    expect(batchOf(late, each(1.2), room)).toBe(1)
    // the usual reading counts, not one stall among it
    const stalled = Object.fromEntries(Object.entries(each(9)).map(([kind, c]) => [kind, { ...c!, seen: [1.2, 1.2, 1.2, 9] }]))
    expect(packs(stalled)).toBe(false)
    expect(batchOf(kinds(8), stalled, room)).toBe(4)
    // the first output writes two of the engine's plans, the next ones one each, and none may be written over
    for (const [slots, taken] of [[1, 1], [2, 1], [3, 2], [4, 3], [5, 3], [6, 4]] as const) {
      expect(batchOf(kinds(8), each(1.2), { ...room, slots }), `${slots} slots`).toBe(taken)
    }
    expect(batchOf(kinds(8), each(1.2), { ...room, lone: 1 })).toBe(1)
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

  it('the reading kept: the larger piece, the slowest of the last RECENT of one size, a piece of a few rows not', () => {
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
    // on a card that does not pack (here no masks cost yet) f9e6436's cost ages the same at its own size
    expect(estOf({ kind: 'pan', output: 0, rows: 1, job: true }, 1, c).most).toBe(0.2 + STEP)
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
  // (the verification of costs1's repair, 2: the word by the median of seen, so one fast piece after one stall is not
  // yet a yes, two are)
  it('(the review of step 8a, 2) a first whole reading stalled: packing as soon as two smaller pieces read fast, whole after RECENT', () => {
    const costs: Costs = {}
    learn(costs, 'masks', H, 60)
    expect(packs(costs)).toBe(false)
    pieces(costs, 1)
    expect(packs(costs)).toBe(false)
    pieces(costs, 1)
    expect(packs(costs)).toBe(true)
    pieces(costs, RECENT - 2)
    expect([spanOf(masks, 0, costs, AIM), packs(costs)]).toEqual([H, true])
  })
  // (the second review of step 8a, 1 and 2: 5d56d17 kept a smaller piece only when faster, priced by its rows)
  it('(the review of step 8a, 2) a smaller piece of half the rows of work or more joins whichever way it reads, priced whole by its rows of work; a few rows do not', () => {
    const c: Costs = {}
    learn(c, 'rows', H, 2)
    // 64 rows, under half: not in seen, however it reads
    learn(c, 'rows', 64, 1)
    expect(c.rows!.seen).toEqual([2])
    // 540 rows at 0.5 ms: a whole pass, 1,088 rows of work, at (0.5 + STEP) x 1088 / 540 - STEP = 1.074
    learn(c, 'rows', 540, 0.5)
    expect(c.rows!.seen!.length).toBe(2)
    expect(c.rows!.seen![1]).toBeCloseTo((0.5 + STEP) * 1088 / 540 - STEP, 12)
    expect([c.rows!.rows, c.rows!.ms]).toEqual([H, 2])
    // and slower: it raises the cost
    learn(c, 'rows', 540, 1.5)
    expect([c.rows!.rows, c.rows!.ms]).toEqual([H, (1.5 + STEP) * 1088 / 540 - STEP])
  })
})

// (the second review of step 8a) The costs of a pass the aim cuts in bands, as the integrated GPU's follows (156 ms a
// frame): each piece its own submit, sized by spanOf from the costs, its reading told to them as card.ts batch does.
// f9e6436's learn and 5d56d17's, written out, beside card.ts's.
const learnOld = (costs: Costs, key: string, rows: number, ms: number) => {
  const c = costs[key]
  if (!c || rows > c.rows) costs[key] = { rows, ms, seen: [ms] }
  else if (rows === c.rows) {
    c.seen = [...(c.seen ?? [c.ms]), ms].slice(-RECENT)
    c.ms = Math.max(...c.seen)
  }
}
const learn5d56d17 = (costs: Costs, key: string, rows: number, ms: number) => {
  const c = costs[key]
  if (!c || rows > c.rows) {
    costs[key] = { rows, ms, seen: [ms] }
    return
  }
  const whole = rows === c.rows ? ms : (ms + STEP) * c.rows / rows - STEP
  if (rows < c.rows && !(whole < c.ms)) return
  c.seen = [...(c.seen ?? [c.ms]), whole].slice(-RECENT)
  c.ms = Math.max(...c.seen)
}
type Learn = typeof learn
/** A fixed sequence in [0, 1): the C library's linear congruential generator from `seed`. */
const sequence = (seed: number) => () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648)
/** A piece's time over the card's own, from the sequence `r`, its frame, its rows from y0 and its index among the
 * readings. */
type Noise = (r: () => number, frame: number, y0: number, rows: number, i: number) => number
/** The rows of [y0, y0 + rows) in [from, from + n), the frame's rows wrapping. */
const within = (y0: number, rows: number, from: number, n: number) => [from, from - H].reduce((s, a) => s + Math.max(0, Math.min(y0 + rows, a + n) - Math.max(y0, a)), 0)
const NOISES: [string, Noise][] = [
  ['10%', (r) => 0.9 + 0.2 * r()],
  ['30%', (r) => 0.7 + 0.6 * r()],
  ['50%', (r) => 0.5 + r()],
  // a card other work shares: the cost a floor, a reading up to 30 or 60% over it, and 1 in 20 a stall of 2 to 3 times
  ['a shared card, +30%', (r) => (r() < 0.05 ? 2 + r() : 1 + 0.3 * r())],
  ['a shared card, +60%', (r) => (r() < 0.05 ? 2 + r() : 1 + 0.6 * r())],
  // a load that comes and stays: twice as slow from frame 100, 50%
  ['twice as slow from frame 100, 50%', (r, f) => (f < 100 ? 1 : 2) * (0.5 + r())],
  // (the verification of costs1's repair, its notes) a window of RECENT readings is about one frame of bands here: a
  // costly strip that moves can leave it as the bands reach it again; a run of 0 ms readings (equal stamps). Held on
  // the longest only (PLAIN): on a card that does not pack no band is longer than f9e6436's from the same readings
  // (`floor`), but the two make other bands, so other readings, and one seed's p99 of the 5 times strip with idle rows
  // as work read 37.70 against 37.68
  ['a strip of 100 rows 5 times the cost, moving 7 rows a frame, 10%', (r, f, y0, rows) => (1 + 4 * within(y0, rows, (7 * f) % H, 100) / rows) * (0.9 + 0.2 * r())],
  ['a strip of 100 rows 3 times the cost, moving 7 rows a frame, 10%', (r, f, y0, rows) => (1 + 2 * within(y0, rows, (7 * f) % H, 100) / rows) * (0.9 + 0.2 * r())],
  ['the lower half 3 times the cost, 10%', (r, _, y0, rows) => (1 + 2 * within(y0, rows, H / 2, H / 2) / rows) * (0.9 + 0.2 * r())],
  ['a ramp of 1 to 3 times over the frames, 30%', (r, f) => (1 + f / 200) * (0.7 + 0.6 * r())],
  ['30 readings of 0, then the card, 10%', (r, _f, _y, _r, i) => (i < 30 ? 0 : 0.9 + 0.2 * r())],
  ['a reading of 0 in 40, 10%', (r) => (r() < 1 / 40 ? 0 : 0.9 + 0.2 * r())],
]
/** The noises held on each seed's p99 too. */
const PLAIN = 6
const SEEDS = [1, 2, 3, 4, 5, 6, 7, 8]
const follows = { kind: 'follows', output: 0, rows: H, job: false, moving: [1, 0] } as Unit
const up16 = (rows: number) => 16 * Math.ceil(rows / 16)
/** `frames` frames of follows: a piece of r rows takes (0.2 + 156 / H x r) ms times the noise, or with the 16-row
 * workgroups' idle rows counted as work (`grain` 16); `each` sees the costs after every reading. */
const bands = (l: Learn, noise: Noise, seed: number, grain = 1, frames = 400, each?: (costs: Costs, rows: number, ms: number) => void) => {
  const costs: Costs = {}
  const r = sequence(seed)
  const times: number[] = []
  for (let f = 0; f < frames; f++) {
    for (let y0 = 0; y0 < H;) {
      const rows = spanOf(follows, y0, costs, AIM)
      const ms = (0.2 + 156 / H * (grain === 16 ? up16(rows) : rows)) * noise(r, f, y0, rows, times.length)
      times.push(ms)
      l(costs, 'follows 1+0', rows, ms)
      each?.(costs, rows, ms)
      y0 += rows
    }
  }
  times.sort((p, q) => p - q)
  return { longest: times.at(-1)!, p99: times[Math.floor(0.99 * times.length)]!, pieces: times.length / frames }
}

describe('(the second review of step 8a) the costs of a pass cut in bands', () => {
  it('bands one row under the cost\'s piece read 25 and 35 ms in turn: the cost prices every recent one at or over its reading', () => {
    const run = (l: Learn) => {
      const c: Costs = {}
      l(c, 'follows 1+0', 207, 30)
      const told: [number, number][] = []
      for (let i = 0; i < 2 * RECENT; i++) {
        const ms = ((i % 2 ? 35 : 25) + STEP) * 206 / 207 - STEP
        l(c, 'follows 1+0', 206, ms)
        told.push([206, ms])
      }
      const next = spanOf(follows, 0, c, AIM)
      return { c, told: told.slice(-RECENT), next, slower: (35 + STEP) * next / 207 - STEP }
    }
    const old = run(learnOld), mine = run(learn)
    console.log(`after ${RECENT} pairs of bands read 25 and 35 ms: f9e6436 the next band ${old.next} rows, ${old.slower.toFixed(1)} ms at the slower; card.ts ${mine.next} rows, ${mine.slower.toFixed(1)} ms (cost ${mine.c['follows 1+0']!.ms.toFixed(2)} ms at ${mine.c['follows 1+0']!.rows} rows)`)
    for (const [rows, ms] of mine.told) expect(estOf(follows, rows, mine.c).most).toBeGreaterThanOrEqual(ms + STEP - 1e-9)
    expect(mine.slower).toBeLessThanOrEqual(old.slower)
  })

  it('on a shared card, after every reading, the cost prices each of the last RECENT readings of at least half the largest\'s rows at or over it', () => {
    for (const seed of SEEDS.slice(0, 3)) {
      const told: [number, number][] = []
      let under = 0
      bands(learn, NOISES[4]![1], seed, 1, 100, (costs, rows, ms) => {
        told.push([rows, ms])
        const recent = told.slice(-RECENT), most = Math.max(...recent.map(([r]) => r))
        for (const [r, m] of recent) if (2 * r >= most && estOf(follows, r, costs).most < m + STEP - 1e-9) under++
      })
      expect(under).toBe(0)
    }
  })

  it('a whole reading still raises a cost at once, after smaller pieces brought it down', () => {
    const c: Costs = {}
    learn(c, 'masks', H, 0.4)
    learn(c, 'masks', H, 60)
    for (let i = 0; i < RECENT; i++) learn(c, 'masks', 539, 0.2)
    expect(c.masks!.ms).toBeLessThan(1)
    learn(c, 'masks', H, 5)
    expect([c.masks!.rows, c.masks!.ms]).toEqual([H, 5])
    expect(spanOf({ kind: 'masks', output: 0, rows: H, job: false }, 0, c, AIM)).toBe(H)
  })

  it('a tail of a few rows neither raises a cost nor lowers it, slow or 0 ms', () => {
    const c: Costs = {}
    learn(c, 'follows 1+0', 205, 29.8)
    for (const [rows, ms] of [[55, 8], [1, 0.3], [16, 0], [55, 0], [64, 40]] as const) learn(c, 'follows 1+0', rows, ms)
    expect(c['follows 1+0']!.seen).toEqual([29.8])
    expect([c['follows 1+0']!.rows, c['follows 1+0']!.ms]).toEqual([205, 29.8])
  })

  // (the card run gate1 of costs1: a pass in bands of 13 rows took 231 and 296 s where it took 38 and 46, its 1-row
  // tail, one workgroup as a band is, priced 16 times up)
  it('in bands of 13 rows, the tail of 1 row is not priced at a band', () => {
    const c: Costs = {}
    for (let i = 0; i < 83; i++) learn(c, 'masks', 13, 0.01)
    learn(c, 'masks', 1, 0.01)
    expect([c.masks!.rows, c.masks!.ms, c.masks!.seen!.length]).toEqual([13, 0.01, RECENT - 1])
  })

  // (the card run gate3 of costs1: the passes in bands of 13 on the 5090 went every piece alone, 597 awaited submits an
  // output, their 13-row masks pieces read 0 ms, 5.5 ms priced whole)
  it('pieces too small to tell keep the word on packing: the 5090\'s yes, the integrated GPU\'s no', () => {
    const masks = { kind: 'masks', output: 0, rows: H, job: false } as Unit
    const units = kinds(4)
    for (const [whole, piece, word] of [[0.03, 0, true], [4.4, 0.05, false]] as const) {
      const c: Costs = {}
      for (let i = 0; i < 4; i++) learn(c, 'masks', H, whole)
      expect(packs(c)).toBe(word)
      for (let i = 0; i < 3 * RECENT; i++) {
        for (let y0 = 0; y0 < H; y0 += spanOf(masks, y0, c, AIM, 13)) learn(c, 'masks', spanOf(masks, y0, c, AIM, 13), piece)
        expect([c.masks!.rows, packs(c)]).toEqual([13, word])
      }
      const s = nextSubmit(units, { unit: unitAt(units, 0, 'masks'), y0: 0 }, { ...fast(), masks: c.masks }, { ...room, band: 13 })
      expect(s.pieces.length > 1).toBe(word)
    }
    // and a piece's own reading over PACK_UNIT ends the yes
    const c: Costs = {}
    learn(c, 'masks', H, 0.03)
    for (let i = 0; i < RECENT; i++) learn(c, 'masks', 13, 1.5)
    expect(packs(c)).toBe(false)
    // whole passes over it, a tail of 0 ms between them: the tail says nothing
    const d: Costs = {}
    learn(d, 'masks', H, 0.03)
    for (let i = 0; i < RECENT; i++) {
      learn(d, 'masks', H, 1.5)
      learn(d, 'masks', 72, 0)
    }
    expect(packs(d)).toBe(false)
  })

  // gate.wgsl's passes run ceil(rows / 16) workgroups of 16 rows: 193 rows dispatch 208, 176 rows 176
  it('a smaller piece priced whole is over what the cost\'s piece takes, the idle rows of a workgroup counted or not', () => {
    for (const idle of [1, 0]) {
      const card = (r: number) => 0.05 + 0.15 * (r + idle * (up16(r) - r))
      const c: Costs = {}
      learn(c, 'follows 1+0', 193, card(193) * 1.5)
      learn(c, 'follows 1+0', 176, card(176))
      const priced = c['follows 1+0']!.seen!.at(-1)!
      console.log(`idle rows ${idle ? 'counted' : 'free'}: 176 rows read ${card(176).toFixed(2)} ms, priced at 193 rows ${priced.toFixed(2)} ms; 193 rows take ${card(193).toFixed(2)} ms`)
      expect(priced + STEP).toBeGreaterThanOrEqual(card(193))
    }
    // a dragged call's tiles and a proof's cells grow one by one: priced by their rows
    const c: Costs = {}
    learn(c, 'drag', 14, 10)
    learn(c, 'drag', 10, 5)
    expect(c.drag!.seen!.at(-1)).toBe((5 + STEP) * 14 / 10 - STEP)
    learn(c, 'cellMedians', 4, 3)
    learn(c, 'cellMedians', 3, 2)
    expect(c.cellMedians!.seen!.at(-1)).toBe((2 + STEP) * 4 / 3 - STEP)
  })

  // (the verification of costs1's repair: on a card that does not pack the stall stands, as in f9e6436, `floor`)
  it('the integrated GPU never packs: not on a 0 ms reading of a 72-row masks piece, nor on a pass cut by a stall', () => {
    const c: Costs = {}
    for (const ms of [60, 4.6, 4.4]) learn(c, 'masks', H, ms)
    expect(packs(c)).toBe(false)
    learn(c, 'masks', 72, 0)
    expect(packs(c)).toBe(false)
    // a stall of 70 ms: the pass in pieces, each reading 4.4 ms a whole pass, and after each pass a 72-row piece of 0 ms
    const amd: Costs = {}
    learn(amd, 'masks', H, 4.4)
    learn(amd, 'masks', H, 70)
    const masks = { kind: 'masks', output: 0, rows: H, job: false } as Unit
    for (let i = 0; i < 3 * RECENT; i++) {
      for (let y0 = 0; y0 < H;) {
        const rows = spanOf(masks, y0, amd, AIM)
        learn(amd, 'masks', rows, 4.4 * rows / H)
        expect(packs(amd)).toBe(false)
        y0 += rows
      }
      learn(amd, 'masks', 72, 0)
      expect(packs(amd)).toBe(false)
    }
    expect(spanOf(masks, 0, amd, AIM)).toBe(Math.floor(AIM / ((70 + STEP) / H)))
  })

  it('a piece is estimated at its kind\'s typical reading, the median of seen, not the fastest', () => {
    const c: Costs = {}
    for (const ms of [1, 9, 5]) learn(c, 'pan', 1, ms)
    const pan = { kind: 'pan', output: 0, rows: 1, job: true } as Unit
    expect(estOf(pan, 1, c)).toEqual({ most: 9 + STEP, typical: 5 + STEP })
  })

  for (const grain of [1, 16]) {
    for (const [n, [name, noise]] of NOISES.entries()) {
      it(`${name}${grain === 16 ? ', idle rows of a workgroup counted as work' : ''}: the longest band of 8 seeds at or under f9e6436's${n < PLAIN ? ', and each seed\'s p99' : ''}`, () => {
        const of = (l: Learn) => SEEDS.map((s) => bands(l, noise, s, grain))
        const [old, step, mine] = [of(learnOld), of(learn5d56d17), of(learn)]
        const line = (who: string, runs: ReturnType<typeof bands>[]) => `${who.padEnd(8)} longest ${Math.max(...runs.map((x) => x.longest)).toFixed(1)} (${runs.map((x) => x.longest.toFixed(1)).join(' ')}) p99 ${runs.map((x) => x.p99.toFixed(1)).join(' ')}; pieces a frame ${runs.map((x) => x.pieces.toFixed(1)).join(' ')}`
        console.log(`${name}${grain === 16 ? ' (idle rows work)' : ''}\n${line('f9e6436', old)}\n${line('5d56d17', step)}\n${line('card.ts', mine)}`)
        expect(Math.max(...mine.map((x) => x.longest))).toBeLessThanOrEqual(Math.max(...old.map((x) => x.longest)))
        if (n < PLAIN) mine.forEach((x, i) => expect(x.p99).toBeLessThanOrEqual(old[i]!.p99))
      })
    }
  }
})

// (the verification of costs1's repair) a cost whose window holds only pieces of a few rows; the word on packing at its
// edges and on a 0 ms reading; and, the rule above the others, on a card that does not pack no band longer than
// f9e6436's learn makes from the same readings
describe('(the verification of the second repair of step 8a) the costs', () => {
  const masks = { kind: 'masks', output: 0, rows: H, job: false } as Unit
  const sound = (c: NonNullable<Costs[string]>) => Number.isFinite(c.ms) && c.seen!.length > 0 && c.seen!.every(Number.isFinite)
  /** `frames` frames of unit `u`'s pass cut by spanOf on `costs`, each piece read `ms(rows, y0, frame)` and told to
   * card.ts's learn and to f9e6436's: the bands card.ts made longer than f9e6436's from the same readings (each cost
   * sound after each reading). */
  const walk = (u: Unit, costs: Costs, frames: number, ms: (rows: number, y0: number, f: number) => number) => {
    const key = keyOf(u), old: Costs = {}
    let over = 0
    for (let f = 0; f < frames; f++) {
      for (let y0 = 0; y0 < H;) {
        const rows = spanOf(u, y0, costs, AIM)
        if (rows > spanOf(u, y0, old, AIM)) over++
        const m = ms(rows, y0, f)
        learn(costs, key, rows, m)
        learnOld(old, key, rows, m)
        expect(sound(costs[key]!), `${key}: ${rows} rows read ${m} ms gave ${JSON.stringify(costs[key])}`).toBe(true)
        y0 += rows
      }
    }
    return over
  }

  it('a shot of 5 to 8 moving tracks, its first piece read cold at 36 or 49 ms: a cost of a number, whole again on a card that packs, no band over f9e6436\'s on one that does not', () => {
    for (const tracks of [5, 6, 7, 8]) {
      for (const cold of [36, 49]) {
        const u = { ...follows, moving: [tracks, 0] } as Unit
        // the 5090's follows 2 ms a frame a track, the integrated GPU's 156
        for (const [masks, frame, frames] of [[fast().masks, 2, 40], [slow().masks, 156, 3]] as const) {
          const costs: Costs = { masks }
          const over = walk(u, costs, frames, (rows, y0, f) => (f === 0 && y0 === 0 ? cold : 0.05 + frame * tracks * rows / H))
          expect(frame === 2 ? spanOf(u, 0, costs, AIM) : over).toBe(frame === 2 ? H : 0)
        }
      }
    }
  })

  it('such a cost kept on a card that packs: the next attempt of 8 tracks goes in batches of several outputs', () => {
    const u = { ...follows, moving: [8, 0] } as Unit
    const { 'follows 1+0': _, ...costs }: Costs = { ...fast(), 'stuck 8+0': { rows: H, ms: 0 } }
    walk(u, costs, 40, (rows, y0, f) => (f === 0 && y0 === 0 ? 36 : 0.05 + 16 * rows / H))
    const units = unitsOf(Array.from({ length: 30 }, (_, k) => ({ kind: 'pan' as const, prepare: k % 3 === 0 })), [8, 0])
    expect(batchOf(units, costs, room)).toBeGreaterThan(1)
  })

  it('a stall that cuts the bands to 7 rows or fewer ages out on a card that packs: follows after a 64-row reading of 300 ms, masks after a whole one of 5000 ms, packing all along', () => {
    const { 'follows 1+0': _, ...costs } = fast()
    walk(follows, costs, 30, (rows, y0, f) => (f === 0 && y0 === 0 ? 300 : 0.05 + 2 * rows / H))
    expect(spanOf(follows, 0, costs, AIM)).toBe(H)
    const c: Costs = {}
    for (let i = 0; i < 4; i++) learn(c, 'masks', H, 0.03)
    learn(c, 'masks', H, 5000)
    expect(spanOf(masks, 0, c, AIM)).toBe(6)
    let unpacked = 0
    for (let pass = 0; pass < 60; pass++) {
      for (let y0 = 0; y0 < H;) {
        const rows = spanOf(masks, y0, c, AIM)
        learn(c, 'masks', rows, 0.03 * rows / H)
        expect(sound(c.masks!)).toBe(true)
        if (!packs(c)) unpacked++
        y0 += rows
      }
    }
    expect([unpacked, spanOf(masks, 0, c, AIM)]).toEqual([0, H])
  })

  it('the integrated GPU does not pack on a 0 ms reading: of a 539-row masks piece after a stall, of a whole pass after two, nor 1 in 40 of every piece', () => {
    const c: Costs = {}
    for (const ms of [4.6, 4.4, 60]) learn(c, 'masks', H, ms)
    learn(c, 'masks', 539, 0)
    expect(packs(c)).toBe(false)
    for (let i = 0; i < 20; i++) {
      learn(c, 'masks', H, 4.4)
      expect(packs(c)).toBe(false)
    }
    const d: Costs = {}
    for (const ms of [4.6, 4.4, 0]) learn(d, 'masks', H, ms)
    expect(packs(d)).toBe(false)
    for (const seed of [1, 2, 3, 4]) {
      const r = sequence(seed), f: Costs = {}
      let packed = 0
      for (let pass = 0; pass < 400; pass++) {
        for (let y0 = 0; y0 < H;) {
          const rows = spanOf(masks, y0, f, AIM)
          learn(f, 'masks', rows, r() < 1 / 40 ? 0 : (0.2 + 4.2 * rows / H) * (0.9 + 0.2 * r()))
          if (packs(f)) packed++
          y0 += rows
        }
      }
      expect(packed).toBe(0)
    }
  })

  it('a fresh cost: the integrated GPU\'s first masks pieces (64 rows of 0.3 ms, the rest of 4.2) do not turn packing on; its submits hold one piece each', () => {
    const units = kinds(4)
    const c: Costs = { ...slow() }
    delete c.masks
    learn(c, 'masks', FIRST, 0.3)
    expect(packs(c)).toBe(false)
    expect(nextSubmit(units, { unit: 0, y0: 0 }, c, room).pieces).toHaveLength(1)
    learn(c, 'masks', H - FIRST, 4.2)
    expect(packs(c)).toBe(false)
    expect(batchOf(units, c, room)).toBe(1)
  })

  it('the word on packing at its edges: yes at a typical whole pass of PACK_UNIT less a step, not over it; no once two pieces or more read over PACK_UNIT as read, every one, not at it, not as priced', () => {
    for (const [ms, word] of [[PACK_UNIT - STEP, true], [PACK_UNIT - STEP + 0.001, false]] as const) {
      const c: Costs = {}
      learn(c, 'masks', H, ms)
      learn(c, 'masks', H, ms)
      expect(packs(c)).toBe(word)
    }
    // at PACK_UNIT the yes is kept
    const c: Costs = {}
    for (let i = 0; i < 2; i++) learn(c, 'masks', H, 0.03)
    for (let i = 0; i < RECENT; i++) learn(c, 'masks', H, PACK_UNIT)
    expect(packs(c)).toBe(true)
    learn(c, 'masks', H, PACK_UNIT + 0.01)
    for (let i = 0; i < RECENT; i++) learn(c, 'masks', H, PACK_UNIT + 0.01)
    expect(packs(c)).toBe(false)
    // pieces of 600 rows read 0.9 ms, 1.69 priced whole: as read they are under PACK_UNIT, so the yes is kept
    const d: Costs = {}
    for (let i = 0; i < 2; i++) learn(d, 'masks', H, 0.03)
    learn(d, 'masks', H, 1.5)
    for (let i = 0; i < RECENT - 1; i++) learn(d, 'masks', 600, 0.9)
    expect([d.masks!.rows, packs(d)]).toEqual([H, true])
    learn(d, 'masks', 600, 0.9)
    expect([d.masks!.rows, packs(d)]).toEqual([600, true])
    // pieces of 6 rows (a stall of 5000 ms cut the pass so) that each read 1.5 ms: the pass takes longer, no
    const e: Costs = {}
    for (let i = 0; i < 2; i++) learn(e, 'masks', H, 0.03)
    for (let i = 0; i < RECENT; i++) learn(e, 'masks', 6, 1.5)
    expect([e.masks!.rows, packs(e)]).toEqual([6, false])
  })

  it('CLOSE at its edge: a 64-row piece of a 144-row cost counts (2.25 times its rows of work), a 50-row one (2.88) does not', () => {
    const c: Costs = {}
    learn(c, 'rows', 144, 10)
    learn(c, 'rows', 64, 10)
    expect(c.rows!.ms).toBeCloseTo((10 + STEP) * 144 / 64 - STEP, 12)
    const d: Costs = {}
    learn(d, 'rows', 144, 10)
    learn(d, 'rows', 50, 10)
    expect([d.rows!.ms, d.rows!.seen]).toEqual([10, [10]])
  })

  it('a cost made by hand: its seen stands for its readings, in card.ts\'s cost and in f9e6436\'s (`floor`)', () => {
    const pan = { kind: 'pan', output: 0, rows: 1, job: true } as Unit
    const c: Costs = { pan: { rows: 1, ms: 9, seen: [1, 9, 5] } }
    learn(c, 'pan', 1, 2)
    expect([c.pan!.ms, c.pan!.seen, c.pan!.floor]).toEqual([9, [1, 9, 5, 2], { rows: 1, seen: [1, 9, 5, 2] }])
    expect(estOf(pan, 1, c).typical).toBe(5 + STEP)
    for (let i = 1; i < 15; i++) learn(c, 'pan', 1, 2)
    expect([c.pan!.ms, estOf(pan, 1, c).most, c.pan!.floor!.seen]).toEqual([5, 5 + STEP, c.pan!.seen])
  })

  it('each kind priced by its rows of work: the gate\'s passes, the detail and the proof\'s passes over rows by 16 rows; cells, tiles and jobs by their rows', () => {
    const by16 = ['follows 1+0', 'heldRows', 'heldColumns', 'masks', 'stuck 1+0', 'rows', 'windows', 'detail', 'warpRows 1+0', 'holdsLight 1+0', 'holdsShift 1+0', 'pairBits 1+0', 'holdsBits 1+0']
    for (const key of by16) expect(pricedAt(key, 176, 26, 193)).toBeCloseTo((26 + STEP) * 208 / 176 - STEP, 12)
    for (const key of ['cellMedians 1+0', 'drag', 'pan', 'holdsGrid']) expect(pricedAt(key, 176, 26, 193)).toBeCloseTo((26 + STEP) * 193 / 176 - STEP, 12)
  })

  // the rule above the others: a card that does not pack (the integrated GPU) never gets a band longer than f9e6436's
  // learn makes from the same readings, whatever they are
  it('on a card that does not pack, no band over f9e6436\'s from the same readings: stalls, zeros, steps, a strip that moves, on follows, masks and rows', () => {
    const models: [string, (r: () => number) => (rows: number, y0: number, f: number) => number][] = [
      ['stalls 1 in 20 of 2 to 10 times', (r) => (rows) => (0.2 + 156 * rows / H) * (r() < 0.05 ? 2 + 8 * r() : 0.9 + 0.2 * r())],
      ['zeros 1 in 10', (r) => (rows) => (r() < 0.1 ? 0 : (0.2 + 156 * rows / H) * (0.7 + 0.6 * r()))],
      ['a cold first piece, then 3 times slower from frame 4', (r) => (rows, y0, f) => (f + y0 === 0 ? 300 : (0.2 + 156 * rows / H) * (f < 4 ? 1 : 3) * (0.9 + 0.2 * r()))],
      ['a strip 5 times the cost moving', (r) => (rows, y0, f) => (0.2 + 156 * (rows + 4 * within(y0, rows, (7 * f) % H, 100)) / H) * (0.9 + 0.2 * r())],
    ]
    for (const [name, model] of models) {
      for (const seed of [1, 2, 3, 4]) {
        for (const u of [follows, masks, { ...masks, kind: 'rows' } as Unit]) {
          const costs: Costs = u.kind === 'masks' ? {} : { masks: slow().masks }
          const over = walk(u, costs, 12, model(sequence(seed)))
          expect(over, `${name}, seed ${seed}, ${u.kind}`).toBe(0)
          expect(packs(costs)).toBe(false)
        }
      }
    }
  })
})

// (the verification of costs2's repair) f9e6436's word on packing beside card.ts's, from the same readings; the floor
// as f9e6436's cost after every reading
describe('(the verification of the third repair of step 8a) the word on packing and the floor', () => {
  const packsOld = (costs: Costs) => {
    const c = costs.masks
    return c !== undefined && (Math.min(...(c.seen ?? [c.ms])) + STEP) / c.rows * H <= PACK_UNIT
  }
  const masks = { kind: 'masks', output: 0, rows: H, job: false } as Unit
  const units = kinds(6)
  const unmasked = (costs: Costs) => {
    delete costs.masks
    return costs
  }

  it('the integrated GPU\'s first masks pieces 64 rows of 0.3 ms then 1,016 of 0 ms: card.ts packs no reading longer than f9e6436, which says no again at the next whole pass', () => {
    const mine = unmasked(slow()), old = unmasked(slow())
    const readings: [number, number][] = [[FIRST, 0.3], [H - FIRST, 0], ...Array.from({ length: RECENT + 2 }, () => [H, 4.4] as [number, number])]
    const words: string[] = []
    let onlyMine = 0
    for (const [r, ms] of readings) {
      learn(mine, 'masks', r, ms)
      learnOld(old, 'masks', r, ms)
      words.push(`${r}:${ms} ${packs(mine) ? 'Y' : 'n'}${packsOld(old) ? 'Y' : 'n'}`)
      if (packs(mine) && !packsOld(old)) onlyMine++
    }
    console.log(`card.ts then f9e6436 on packing: ${words.join(' ')}`)
    expect(onlyMine).toBe(0)
    expect(nextSubmit(units, { unit: 0, y0: 0 }, mine, room).pieces).toHaveLength(1)
  })

  it('so the floor stays on: a follows stall that cut the pass to 539 rows keeps it so after those masks readings, one piece a submit', () => {
    const mine = unmasked(slow()), old = unmasked(slow())
    const tell = (key: string, r: number, ms: number) => {
      learn(mine, key, r, ms)
      learnOld(old, key, r, ms)
    }
    tell('follows 1+0', H, 60)
    for (let i = 0; i < RECENT; i++) {
      for (let y0 = 0; y0 < H;) {
        const r = spanOf(follows, y0, mine, AIM)
        tell('follows 1+0', r, 0.2 + 25 * r / H)
        y0 += r
      }
    }
    expect([spanOf(follows, 0, mine, AIM), spanOf(follows, 0, old, AIM), packs(mine), packsOld(old)]).toEqual([539, 539, false, false])
    for (const [r, ms] of [[FIRST, 0.3], [H - FIRST, 0], [H, 4.4]] as const) tell('masks', r, ms)
    let most = 0
    for (let at = { unit: 0, y0: 0 }; at.unit < units.length;) {
      const s = nextSubmit(units, at, mine, room)
      most = Math.max(most, s.pieces.length)
      at = s.next
    }
    expect([spanOf(follows, 0, mine, AIM), spanOf(follows, 0, old, AIM), packs(mine), packsOld(old), most]).toEqual([539, 539, false, false, 1])
  })

  it('the same through spanOf: a stall of 60 ms cut the masks pass, its first band read 0 ms, then passes as they read: no band over f9e6436\'s, no yes it has not', () => {
    const mine: Costs = {}, old: Costs = {}
    for (const ms of [4.4, 60]) {
      learn(mine, 'masks', H, ms)
      learnOld(old, 'masks', H, ms)
    }
    let onlyMine = 0
    for (let pass = 0; pass < 3 * RECENT; pass++) {
      for (let y0 = 0; y0 < H;) {
        const r = spanOf(masks, y0, mine, AIM)
        expect(r).toBeLessThanOrEqual(spanOf(masks, y0, old, AIM))
        const ms = pass === 0 && y0 === 0 ? 0 : 0.2 + 4.2 * r / H
        learn(mine, 'masks', r, ms)
        learnOld(old, 'masks', r, ms)
        if (packs(mine) && !packsOld(old)) onlyMine++
        y0 += r
      }
    }
    expect(onlyMine).toBe(0)
  })

  // KEPT FROM f9e6436, not repaired: on a fresh 5090 a first masks piece (FIRST rows) of about 30 ms or more holds the
  // bands under FIRST rows, where even a 0 ms reading priced whole is over PACK_UNIT: no yes, one piece a submit, as in
  // f9e6436 (the floor of FIRST rows is the cost f9e6436 plans by). The cold first output read up to 27.7 ms there.
  for (const cold of [20, 27, 36, 49]) {
    it(`a fresh 5090 whose first masks piece reads ${cold} ms: ${cold < 30 ? 'packing comes back, whole bands' : 'as f9e6436, its bands and no packing'}`, () => {
      const mine = unmasked(fast()), old = unmasked(fast())
      let readings = 0
      for (let pass = 0; pass < 100; pass++) {
        for (let y0 = 0; y0 < H;) {
          const r = spanOf(masks, y0, mine, AIM)
          const ms = readings === 0 ? cold : readings % 2 ? STEP : 0
          learn(mine, 'masks', r, ms)
          learnOld(old, 'masks', r, ms)
          readings++
          y0 += r
        }
      }
      console.log(`a first masks piece of ${cold} ms: after 100 passes card.ts bands ${spanOf(masks, 0, mine, AIM)} rows, packs ${packs(mine)}; f9e6436 ${spanOf(masks, 0, old, AIM)}, ${packsOld(old)}`)
      if (cold < 30) expect([packs(mine), spanOf(masks, 0, mine, AIM)]).toEqual([true, H])
      else expect([packs(mine), spanOf(masks, 0, mine, AIM)]).toEqual([packsOld(old), spanOf(masks, 0, old, AIM)])
    })
  }

  it('the floor is f9e6436\'s cost after every reading (larger, equal and smaller pieces, 0 ms, stalls of 5000 ms), from nothing and from costs made by hand; no band over its on a card that does not pack; every number sound', () => {
    const r1 = (u: Unit) => Math.max(1, u.rows >> 2)
    const UNITS: [string, Unit][] = [
      ['follows 1+0', follows],
      ['follows 5+3', { ...follows, moving: [5, 3] } as Unit],
      ['rows', { kind: 'rows', output: 0, rows: H, job: false }],
      ['drag', { kind: 'drag', output: 0, rows: 14, job: false, most: 4, first: 2 }],
      ['cellMedians 1+0', { kind: 'cellMedians', output: 0, rows: 27, job: false, moving: [1, 0], first: 4 }],
      ['pan', { kind: 'pan', output: 0, rows: 1, job: true }],
    ]
    const STARTS: ((u: Unit) => Costs[string] | undefined)[] = [
      () => undefined,
      (u) => ({ rows: u.rows, ms: 3 }),
      (u) => ({ rows: u.rows, ms: 9, seen: [1, 9, 5] }),
      (u) => ({ rows: r1(u), ms: 2 }),
    ]
    let readings = 0, over = 0, unsound = 0
    for (const [key, u] of UNITS) {
      for (const make of STARTS) {
        for (const seed of [1, 2, 3, 4, 5]) {
          const r = sequence(seed)
          const amd = (): Costs => ({ masks: { rows: H, ms: 4.4, seen: [4.4, 4.6], packs: false } })
          const mine = amd(), old = amd()
          const c0 = make(u)
          if (c0) {
            mine[key] = structuredClone(c0)
            old[key] = structuredClone(c0)
          }
          for (let i = 0; i < 200; i++) {
            const rows = u.rows === 1 ? 1 : Math.max(1, Math.min(u.rows, r() < 0.1 ? u.rows : Math.floor(u.rows * r())))
            const y = r()
            const ms = y < 0.05 ? 0 : y < 0.07 ? 5000 : (0.2 + 25 * rows / u.rows) * (0.5 + r())
            learn(mine, key, rows, ms)
            learnOld(old, key, rows, ms)
            readings++
            const c = mine[key]!, o = old[key]!
            expect(c.floor, `${key} ${seed} #${i}`).toEqual({ rows: o.rows, seen: o.seen ?? [o.ms] })
            for (let y0 = 0; y0 < u.rows; y0 += Math.max(1, u.rows >> 3)) {
              const a = spanOf(u, y0, mine, AIM), e = estOf(u, a, mine)
              if (a > spanOf(u, y0, old, AIM)) over++
              if (!(Number.isInteger(a) && a >= 1 && Number.isFinite(e.most) && e.most >= 0 && Number.isFinite(e.typical) && e.typical >= 0)) unsound++
            }
            if (!(Number.isFinite(c.ms) && c.ms >= 0 && c.seen!.length > 0 && c.seen!.every((m) => Number.isFinite(m) && m >= 0) && c.floor!.seen.length > 0 && c.floor!.rows >= 1)) unsound++
          }
        }
      }
    }
    expect([readings, over, unsound]).toEqual([24000, 0, 0])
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
const fill = (words: Uint32Array, fresh: boolean[]) => fresh.forEach((f, k) => {
  words.set([H, H, H, H, ...(f ? [H, H, H] : [0, 0, 0])], k * RESULT_WORDS + DONE)
  words[k * RESULT_WORDS + BLOCK_DONE] = H
})
const card = async (slots = 32, band?: number, costs?: Costs, drags = false, seam = false, readingsOnly = false, native = false, fields = false) => {
  const r = recorder({ timestamps: true, rate: () => 1 })
  const buffers: { size: number, getMappedRange: () => ArrayBuffer }[] = []
  const create = r.device.createBuffer
  ;(r.device as unknown as { createBuffer: (d: GPUBufferDescriptor) => unknown }).createBuffer = (d) => {
    const b = create(d)
    buffers.push(b as unknown as typeof buffers[number])
    return b
  }
  const e = await engine(r.g, 'reference', native ? units16() : new Float32Array(65536), slots)
  for (let n = 0; n < 12; n++) e.put(n, new Uint16Array(32))
  const before = buffers.length
  // (step 7) the cards of steps 4 to 6 make no `dragged` call; drag.test.ts holds those
  const lighting = fields ? r.g.device.createBuffer({ size: e.sides.n.size * 2, usage: GPUBufferUsage.COPY_DST }) : undefined
  const c = await gateOn(r.g, e, { band, ...(costs && { costs }), drags, seam: seam ? 'unsearched' : undefined, readingsOnly, lighting })
  const results = buffers.slice(before).find((b) => b.size === resultsSize(seam))!
  const words = new Uint32Array(results.getMappedRange())
  const bands = new Float32Array(buffers.slice(before).find((b) => b.size === bandsSize)?.getMappedRange() ?? new ArrayBuffer(0))
  return { ...r, e, c, words, bands }
}

describe('the card on a made-up device', () => {
  const pan = (speeds: number[], lead = 0) => {
    const tracks = speeds.map((speed) => {
      const track = SHOT.tracks[0]!
      return { ...track, matrices: track.matrices!.map((v, i) => i % 9 === 2 ? speed * Math.floor(i / 9) : v) }
    })
    const shot = { ...SHOT, tracks }
    const moved = { ...shot, lead, tau: 0.01, curves: tracks.map(curveOf) }
    return (t: number) => ({ shot, tau: moved.tau, plan: planOf(moved, t) })
  }
  const report = (words: Uint32Array, k: number, windows: boolean, stuck: boolean, follows: boolean) => {
    const at = k * RESULT_WORDS
    const f = follows ? H : 0, w = windows ? H : 0
    words.set([H, w, w, stuck ? H : 0, f, 0, 0], at + DONE)
    words[at + BLOCK_DONE] = w
  }

  it.for(['translation', 'similarity'] as const)('selects neighbours per live output with a single %s track and checks coverage', async (model) => {
    const key = model === 'translation' ? '1+0' : '0+1'
    const costs = { ...fast(), [`follows ${key} selected`]: { rows: H, ms: 0 }, [`stuck ${key} selected`]: { rows: H, ms: 0 } }
    const { c, words, calls } = await card(32, undefined, costs, false, false, true)
    const names = new Map([...ids(calls)].map(([name, id]) => [`  setPipeline #${id}`, name]))
    const base = SHOT.tracks[0]!
    const matrices = base.matrices!.map((v, i) => {
      const j = i % 9, n = Math.floor(i / 9)
      return j === 2 ? 6 * n : model === 'similarity' && (j === 0 || j === 4) ? 1 + n / 100000 : v
    })
    const track = { ...base, model, matrices }
    const shot = { ...SHOT, tracks: [track] }
    const moved = { ...shot, lead: 0, tau: 0.01, curves: [curveOf(track)] }
    const move = (t: number) => ({ shot, tau: moved.tau, plan: planOf(moved, t) })
    for (const t of [4.6, 5.4]) {
      const at = calls.length
      report(words, 0, true, true, false)
      words[DONE + 4] = H
      await expect(c.batch([move(t)])).resolves.toHaveLength(1)
      const passes = calls.slice(at).map((line) => names.get(line)).filter((name) => name?.startsWith('gate'))
      expect(passes).toEqual(['gateMasks', 'gateFollowsSelected', 'gateStuck', 'gatePatches'])
    }
    words[DONE + 4] = H - 1
    await expect(c.batch([move(5.4)])).rejects.toThrow('follows')
    words[DONE + 4] = H
    words[DONE + 5] = H
    await expect(c.batch([move(5.4)])).rejects.toThrow('heldRows')
  })

  it.for(['allocation', 'upload'] as const)('rebuilds the drawing and proof after interrupted motion buffer growth during %s', async fault => {
    const { c, e, g, words, made, stale } = await card(2, undefined, measured(), false, false, true)
    const original = pan([9, 1])(5.4)
    const larger = pan([9, 1, 0.25])(5.4)
    const submit = (input: typeof original) => {
      report(words, 0, true, true, true)
      fillHold(words, 0)
      return c.batch([input])
    }
    try {
      await submit(original)
      expect(c.plane?.n).toBe(5)
      expect(c.stats.proofs).toBe(1)
      const before = made.length
      const failure = new Error('interrupted growth')
      using allocate = vi.spyOn(g.device, 'createBuffer')
      using write = vi.spyOn(g.device.queue, 'writeBuffer')
      if (fault === 'allocation') allocate.mockImplementationOnce(d => {
        expect(d.size).toBe(4 * wordsOf(3))
        throw failure
      })
      else write.mockImplementationOnce((b, at) => {
        expect(b.size).toBe(4 * wordsOf(3))
        expect(at).toBe(4 * IDENT)
        throw failure
      })
      await expect(submit(larger)).rejects.toBe(failure)
      expect(c.plane).toBeUndefined()
      expect(c.follow).toBeUndefined()
      expect(made.slice(before)).toHaveLength(fault === 'upload' ? 1 : 0)
      expect(made.slice(before).every(b => b.destroyed)).toBe(true)
      write.mockClear()
      await submit(original)
      expect(c.stats.proofs).toBe(2)
      expect(c.follow!.size).toBe(4 * wordsOf(2))
      expect(write.mock.calls.find(([b, at]) => b === c.follow && at === 4 * IDENT)?.[2]).toEqual(identityWords())
      expect(write.mock.calls.filter(([b, at]) => b === c.follow && at === 4 * frameAt(0, 2))).toHaveLength(1)
      await submit(larger)
      expect(c.follow!.size).toBe(4 * wordsOf(3))
      expect(c.stats.proofs).toBe(3)
      expect(stale).toEqual([])
    } finally { c.destroy(); e.destroy() }
    expect(made.filter(b => !b.destroyed)).toEqual([])
  })

  it('keeps neighbour records across a rest and protects the retained slot in the next batch', async () => {
    const costs = { ...fast(), ['follows 1+0 selected']: { rows: H, ms: 0 }, ['stuck 1+0 selected']: { rows: H, ms: 0 } }
    const { c, e, g, words } = await card(32, undefined, costs, false, false, true)
    const base = SHOT.tracks[0]!
    const track = { ...base, matrices: base.matrices!.map((v, i) => {
      const n = Math.floor(i / 9)
      return i % 9 === 2 ? 6 * n + n * n / 32 : v
    }) }
    const shot = { ...SHOT, tracks: [track] }
    const moved = { ...shot, lead: 0, tau: 0.01, curves: [curveOf(track)] }
    const move = (t: number) => ({ shot, tau: moved.tau, plan: planOf(moved, t) })
    const writes: number[] = [], used: number[] = []
    const snapshots: Uint32Array[] = []
    const upload = g.device.queue.writeBuffer.bind(g.device.queue)
    using calls = vi.spyOn(g.device.queue, 'writeBuffer').mockImplementation((...args) => {
      const [b, at, data, , size] = args
      if (b === c.follow && at >= frameAt(0, 1) * 4 && at < outputAt(0, 1) * 4 && data instanceof Uint32Array) {
        writes.push(at / 4)
        snapshots.push(data.slice())
      }
      if (!at && b.size === 2 * PIECES * 256 && data instanceof Uint32Array) {
        for (let i = 0; i < size!; i += 64) {
          const p = data[i + 6]!
          if (p >= frameAt(0, 1) && p < outputAt(0, 1)) used.push(p)
        }
      }
      return upload(...args)
    })
    const invoke = async (ts: number[], fail = false) => {
      for (const [i, t] of ts.entries()) report(words, i, !Number.isInteger(t), !Number.isInteger(t), !Number.isInteger(t))
      if (fail) words[DONE + 4] = H - 1
      const pending = c.batch(ts.map(t => move(t)))
      if (fail) await expect(pending).rejects.toThrow('follows')
      else await expect(pending).resolves.toHaveLength(ts.length)
    }
    try {
      await invoke([4.6, 5, 5.4])
      await invoke([5.4, 5.6])
      expect(writes).toEqual([frameAt(0, 1), frameAt(1, 1)])
      expect(used).toEqual([frameAt(0, 1), frameAt(0, 1), frameAt(0, 1), frameAt(1, 1)])
      // Drawing 6 still needs slot one when drawing 7 queues its write.
      await invoke([6.4, 6.6])
      expect(writes).toEqual([frameAt(0, 1), frameAt(1, 1), frameAt(0, 1)])
      expect(used.slice(-2)).toEqual([frameAt(1, 1), frameAt(0, 1)])
      expect(snapshots[1]).toEqual(frameWords(shot, [0], 6, frameAt(1, 1)).words)
      expect(snapshots[2]).toEqual(frameWords(shot, [0], 7, frameAt(0, 1)).words)
      await invoke([6.6], true)
      expect(writes).toHaveLength(3)
      await invoke([6.6])
      expect(writes).toHaveLength(4)
      c.forget()
      await invoke([6.6])
      expect(writes).toHaveLength(5)
      expect(calls).toHaveBeenCalled()
    } finally { c.destroy(); e.destroy() }
  })

  it('shares one displacement table across translated outputs and keeps mixed ranks at a threshold', async () => {
    const { c, e, g, words } = await card(32, 123, measured(), false, false, true)
    const move = pan([10.25])
    const record = IDENT + W + H, ranks = record + 4
    const uploaded: number[] = [], joined: number[][] = []
    let shared: Uint32Array | undefined
    const upload = g.device.queue.writeBuffer.bind(g.device.queue)
    using writes = vi.spyOn(g.device.queue, 'writeBuffer').mockImplementation((...args) => {
      const [buffer, at, data, offset = 0, size] = args
      if (at === 4 * IDENT && data instanceof Float32Array) {
        shared = new Uint32Array(data.buffer, data.byteOffset, data.length).slice(offset, size === undefined ? undefined : offset + size)
      }
      if (buffer === c.follow && at >= 4 * outputAt(0, 1)) uploaded.push(at / 4)
      if (!at && buffer.size === 2 * PIECES * 256 && data instanceof Uint32Array) {
        const end = size === undefined ? data.length : offset + size
        for (let i = offset; i + 64 <= end; i += 64) if (data[i + 13] === 2 && data[i + 5] === 1) joined.push([data[i + 6]!, data[i + 11]!])
      }
      return upload(...args)
    })
    try {
      for (const t of [4.6, 5.4]) {
        report(words, 0, true, true, false)
        if (t === 4.6) fillHold(words, 0)
        await expect(c.batch([move(t)])).resolves.toHaveLength(1)
      }
      expect(uploaded).toEqual([])
      expect(shared).toHaveLength(2 * (W + H) + 4)
      expect(shared?.slice(W + H, W + H + 4)).toEqual(Uint32Array.of(1, 1, ranks, ranks + W))
      expect(shared?.slice(W + H + 4)).toEqual(new Uint32Array(W + H))
      expect(ranks + W + H).toBe(frameAt(0, 1))
      expect(joined).toHaveLength(2 * Math.ceil(H / 123))
      expect(joined.every(([a, b]) => a === record && b === ranks)).toBe(true)
      for (const dx of [2, 3]) {
        const tie = move(5.1)
        tie.plan.samples[0] = [1, 0, 51.25 - dx, 0, 1, 0, 0, 0, 1]
        await expect(c.batch([tie])).resolves.toHaveLength(1)
        expect(uploaded).toEqual([])
        expect(joined.at(-1)).toEqual([record, dx === 3 ? ranks : 0xffffffff])
      }
      const edge = move(5.2)
      edge.plan.samples[0] = [1, 0, 51.25 - Math.SQRT2, 0, 1, -Math.SQRT2, 0, 0, 1]
      await expect(c.batch([edge])).resolves.toHaveLength(1)
      expect(uploaded).toEqual([outputAt(0, 1)])
      expect(joined.at(-1)).toEqual([outputAt(0, 1), 0xffffffff])
      edge.plan = move(5.3).plan
      edge.plan.samples[0] = [1, 0, 51.25 - 1.8, 0, 1, -2.4, 0, 0, 1]
      await expect(c.batch([edge])).resolves.toHaveLength(1)
      expect(uploaded).toEqual([outputAt(0, 1), carryAt(0, 1)])
      expect(joined.at(-1)).toEqual([record, carryAt(0, 1)])
      expect(c.stats.proofs).toBe(1)
      expect(writes).toHaveBeenCalled()
    } finally { c.destroy(); e.destroy() }
  })

  it.for([false, true])('checks both adjusted pictures from one complete lighting proof, diagnostics %s', async (fields) => {
    const { c, e, g, words } = await card(32, 123, measured(), false, false, true, false, fields)
    using writes = vi.spyOn(g.device.queue, 'writeBuffer')
    const move = pan([10.25])
    try {
      for (const t of [4.6, 5.4]) {
        report(words, 0, true, true, fields)
        if (t === 4.6) fillHold(words, 0)
        await expect(c.batch([move(t)])).resolves.toHaveLength(1)
      }
      expect(c.stats.proofs).toBe(1)
      expect(c.stats.encoded.holdsShift).toBeGreaterThan(0)
      expect(!!c.stats.encoded.follows).toBe(fields)
      expect(!!c.stats.encoded.stuck).toBe(fields)
      expect(writes.mock.calls.filter(([b, at]) => b === c.follow && at === 4 * outputAt(0, 1))).toHaveLength(fields ? 2 : 0)
      words[DONE + 3] = H - 1
      await expect(c.batch([move(5.4)])).rejects.toThrow('stuck')
    } finally { c.destroy(); e.destroy() }
  })

  it('can budget a shorter preparation from a full copy but never a full copy from the shorter one', () => {
    const full: Unit = { kind: 'prepare', output: 0, rows: 1, job: true }
    const copied = { ...full, copied: true }
    const costs: Costs = {}
    learn(costs, keyOf(copied), 1, 0.1)
    expect(estOf(full, 1, costs).most).toBe(Infinity)
    const small = estOf(copied, 1, costs)
    learn(costs, keyOf(full), 1, 2)
    expect(estOf(copied, 1, costs)).toEqual(small)
    expect(estOf(full, 1, costs).most).toBeGreaterThan(2)
    expect(estOf(copied, 1, { prepare: costs.prepare })).toEqual(estOf(full, 1, costs))
  })

  it.for([false, true])('copies a fresh drawing once during translated lighting, with graphic %s', async (graphic) => {
    const costs = measured()
    const { c, e, calls, words } = await card(32, 123, costs, false, false, true, true)
    const move = pan([10.25])
    const input = move(4.6)
    if (graphic) {
      const model = { ...input.shot, lead: 0, tau: input.tau, curves: input.shot.tracks.map(curveOf), zone: new Uint32Array(256).fill(1) }
      input.plan = planOf(model, 4.6)
      expect(input.plan.kept).toBeDefined()
    }
    const names = new Map([...ids(calls)].map(([name, id]) => [`  setPipeline #${id}`, name]))
    const run = async (reused = false) => {
      const from = calls.length
      report(words, 0, true, true, reused)
      fillHold(words, 0)
      expect(await c.batch([input])).toHaveLength(1)
      return calls.slice(from).flatMap((line) => names.get(line) ?? [])
    }
    try {
      const full = costs.prepare
      const passes = await run()
      expect(costs['prepare copied']?.told ?? []).toHaveLength(graphic ? 1 : 0)
      expect(costs.prepare).toBe(full)
      expect(passes.filter((p) => p === 'holds holdsShift').length).toBeGreaterThanOrEqual(2 * Math.ceil(H / 123))
      expect(passes).not.toContain('prepare')
      expect(passes.filter((p) => ['clearTally', 'compare', 'label'].includes(p)))
        .toEqual(graphic ? ['clearTally', 'compare', 'label'] : [])
      const tally = (e.sides.tally as GPUBuffer & { id: number }).id
      expect(calls.filter(line => line === `clearBuffer #${tally} 0 -`)).toHaveLength(graphic ? 0 : 1)
      c.forget()
      // The proof is still present, but its lighting does not run again.
      const next = await run(true)
      expect(costs['prepare copied']?.told ?? []).toHaveLength(graphic ? 1 : 0)
      expect(costs.prepare?.told).toBeDefined()
      expect(next).toContain('prepare')
      expect(next).not.toContain('holds holdsShift')
    } finally { c.destroy(); e.destroy() }
  })

  it('clears the border tally once per new proof drawing in a packed batch', async () => {
    const { c, e, calls, words } = await card(32, undefined, measured(), false, false, true, true)
    const move = pan([10.25])
    const tally = (e.sides.tally as GPUBuffer & { id: number }).id
    const names = ids(calls)
    const from = calls.length
    try {
      for (let i = 0; i < 4; i++) report(words, i, true, true, false)
      fillHold(words, 0)
      fillHold(words, 1)
      expect(await c.batch([move(4.6), move(5.4), move(5.6), move(6.4)])).toHaveLength(4)
      expect(c.stats.proofs).toBe(2)
      expect(c.stats.encoded.prepare).toBeUndefined()
      const events = calls.slice(from).flatMap(line => {
        if (line === `clearBuffer #${tally} 0 -`) return ['clear']
        if (line === `  setPipeline #${names.get('holds holdsShift')}`) return ['copy']
        if (line === `  setPipeline #${names.get('borderA')}`) return ['edge']
        return []
      })
      expect(events).toEqual(['copy', 'copy', 'clear', 'edge', 'edge', 'copy', 'copy', 'clear', 'edge', 'edge'])
    } finally { c.destroy(); e.destroy() }
  })

  it.for([false, true])('copies from the second proof side only for a new drawing, prepared %s', async (prepared) => {
    const { c, e, words, device, calls } = await card(32, undefined, measured(), false, false, true, true)
    const move = pan([10.25])
    const input = move(5.4)
    // The first neighbour needs a scale. Only the second is a translation.
    input.shot.tracks[0]!.matrices![4 * 9] = 1.01
    const flags: number[] = []
    const write = device.queue.writeBuffer
    device.queue.writeBuffer = (b, at, data, from, size) => {
      if ((b as GPUBuffer).size === 2 * PIECES * 256 && data instanceof Uint32Array) {
        for (let i = 0; i < (size ?? data.length); i += 64) {
          if (data[i + 8] && data[i + 7] === 6 && data[i + 11] === (5 | (6 << 8))) flags.push(data[i + 13]!)
        }
      }
      write(b, at, data, from, size)
    }
    try {
      if (prepared) {
        report(words, 0, true, false, false)
        await c.batch([move(5.1)])
        expect(c.stats.proofs).toBe(0)
      }
      report(words, 0, true, true, true)
      fillHold(words, 0)
      await c.batch([input])
      expect(c.stats.proofs).toBe(1)
      expect(c.stats.encoded.prepare ?? 0).toBe(prepared ? 1 : 0)
      const tally = (e.sides.tally as GPUBuffer & { id: number }).id
      expect(calls.filter(line => line === `clearBuffer #${tally} 0 -`)).toHaveLength(prepared ? 0 : 1)
      expect(c.stats.encoded.holdsLight).toBeGreaterThan(0)
      expect(c.stats.encoded.holdsShift).toBeGreaterThan(0)
      expect(flags[0]).toBe(prepared ? 0 : 1)
    } finally { c.destroy(); e.destroy() }
  })

  it('keeps the separate pass when the earlier proof did not measure motion', async () => {
    const { c, e, words } = await card(32, undefined, measured(), false, false, true)
    const move = pan([10.25])
    const input = move(5.1)
    const shot = { ...input.shot, carry: AUTO_CARRY }
    try {
      report(words, 0, true, false, false)
      fillHold(words, 0)
      await c.batch([{ ...input, shot }])
      report(words, 0, true, true, true)
      await c.batch([{ ...move(5.4), shot }])
      expect(c.stats.proofs).toBe(1)
      expect(c.stats.encoded.follows).toBeGreaterThan(0)
      expect(c.stats.encoded.stuck).toBeGreaterThan(0)
    } finally { c.destroy(); e.destroy() }
  })

  it.for(['plan', 'cells', 'grid', 'growth'] as const)('drops unfinished proof buffers and retries after failure at %s', async fault => {
    const { c, e, g, words, made, stale } = await card(2, undefined, measured(), false, false, true)
    const two = pan([9, 1]), three = pan([9, 1, 0.25])
    const submit = (input: ReturnType<typeof two>) => {
      report(words, 0, true, true, true)
      fillHold(words, 0)
      return c.batch([input])
    }
    try {
      report(words, 0, false, false, false)
      await c.batch([three(5)])
      if (fault === 'growth') await submit(two(5.4))
      const before = made.length, saved = c.proofBytes
      const reason = new Error('proof interrupted')
      const create = g.device.createBuffer.bind(g.device)
      using allocate = vi.spyOn(g.device, 'createBuffer')
      using write = vi.spyOn(g.device.queue, 'writeBuffer')
      if (fault === 'growth' || fault === 'plan') write.mockImplementationOnce(() => { throw reason })
      else allocate.mockImplementation(d => {
        if (made.length === before + (fault === 'cells' ? 1 : 2)) throw reason
        return create(d)
      })
      await expect(submit(three(5.4))).rejects.toBe(reason)
      expect(made.slice(before).length).toBeGreaterThan(0)
      expect(made.slice(before).every(b => b.destroyed)).toBe(true)
      expect(c.proofBytes).toEqual(saved)
      expect(c.plane).toBeUndefined()
      allocate.mockRestore()
      if (fault === 'growth') {
        await submit(two(5.4))
        expect(c.proofBytes).toEqual(saved)
        expect(c.plane?.n).toBe(5)
        expect(stale).toEqual([])
      }
      await submit(three(5.4))
      expect(c.plane?.n).toBe(5)
      expect(stale).toEqual([])
    } finally { c.destroy(); e.destroy() }
    expect(made.filter(b => !b.destroyed)).toEqual([])
  })

  it.for([false, true])('reuses live bindings as slots wrap, growing only the proof buffer: %s', async (proofOnly) => {
    const { c, calls, words, stale } = await card(2, undefined, measured(), true, false, true)
    const run = async (tracks: number, n: number) => {
      const move = pan(Array.from({ length: tracks }, (_, i) => 8 + i))
      const at = calls.length
      report(words, 0, true, true, true)
      fillHold(words, 0)
      words[DETAIL] = DETAIL_ROWS
      await expect(c.batch([{ ...move(n + 0.4), k: 0 }])).resolves.toHaveLength(1)
      return calls.slice(at).filter(x => x.startsWith('createBindGroup ')).length
    }
    if (proofOnly) {
      const ahead = pan([8, 9, 10, 11, 12, 13, 14, 15])
      report(words, 0, false, false, false)
      words[DETAIL] = DETAIL_ROWS
      await expect(c.batch([{ ...ahead(5), k: 0 }])).resolves.toHaveLength(1)
      expect(c.stats.proofs).toBe(0)
    }
    for (const tracks of [2, 4, 8]) {
      expect(await run(tracks, 4)).toBeGreaterThan(0)
      for (let n = 5; n < 8; n++) await run(tracks, n)
      expect(await run(tracks, 8)).toBe(0)
      expect(stale).toEqual([])
    }
    expect(c.stats.proofs).toBe(15)
  })

  it('waits until the first output reaching two pixels and reuses all tracks across a batch split', async () => {
    const costs = { ...fast(), 'follows 2+0': { rows: H, ms: 0 }, 'stuck 2+0': { rows: H, ms: 0 } }
    const { c, words } = await card(32, undefined, costs, false, false, true)
    const move = pan([6, 5.5])
    report(words, 0, false, false, false)
    report(words, 1, true, false, false)
    await expect(c.batch([move(5), move(5.2)])).resolves.toHaveLength(2)
    expect(c.stats.encoded.follows).toBeUndefined()
    expect(c.stats.encoded.stuck).toBeUndefined()
    expect(c.stats.encoded.patches).toBe(1)
    expect(c.stats.encoded.windows).toBeUndefined()
    expect(c.stats.encoded.rows).toBeUndefined()
    expect(c.stats.encoded.masks).toBe(2)
    report(words, 0, true, true, true)
    await expect(c.batch([move(5.4)])).resolves.toHaveLength(1)
    expect(c.stats.encoded.follows).toBe(1)
    report(words, 0, true, false, false)
    report(words, 1, true, true, false)
    await expect(c.batch([move(5.2), move(5.4)])).resolves.toHaveLength(2)
    expect(c.stats.encoded.follows).toBe(1)
    c.forget()
    report(words, 0, true, true, false)
    await expect(c.batch([move(5.4)])).rejects.toThrow('follows')
    report(words, 0, true, true, true)
    await expect(c.batch([move(5.4)])).resolves.toHaveLength(1)
    await expect(c.batch([pan([6, 5.5])(5.4)])).resolves.toHaveLength(1)
  })

  it('shares the live mask read with the reversal detail even across partial bands', async () => {
    const { c, words } = await card(32, 53, measured(), true, false, true, true)
    const move = pan([2])
    words[DETAIL] = DETAIL_ROWS
    await expect(c.batch([{ ...move(5), k: 0 }])).resolves.toHaveLength(1)
    expect(c.stats.encoded.masks).toBeUndefined()
    const separate = c.stats.encoded.detail
    expect(separate).toBeGreaterThan(1)
    report(words, 0, true, false, false)
    words[DETAIL] = DETAIL_ROWS
    await expect(c.batch([{ ...move(5.2), k: 1 }])).resolves.toHaveLength(1)
    expect(c.stats.encoded.masks).toBeGreaterThan(1)
    expect(c.stats.encoded.detail).toBe(separate)
    expect(c.bytes).toBe(cardBytes({ timestamps: true, moving: 1, readingsOnly: true }))
    words[DETAIL] = DETAIL_ROWS - 1
    await expect(c.batch([{ ...move(5.2), k: 2 }])).rejects.toThrow('covered 1023 rows of 1024')
  })

  it('skips a numerically empty border and mask while checking detail and the full frame history', async () => {
    const { c, e, calls, words } = await card(32, undefined, measured(), true, false, true, true)
    const { shot, tau } = pan([0])(5)
    const curves = shot.tracks.map(curveOf)
    shot.tracks[0]!.matrices![5 * 9 + 1] = 1e-15
    const plan = planOf({ ...shot, tau, curves, lead: 0, readingsOnly: true, measureEdge: true }, 5, false, 5)
    const input = { plan, shot, tau, k: 0 }
    const names = new Map([...ids(calls)].map(([name, id]) => [`  setPipeline #${id}`, name]))
    try {
      words[DETAIL] = DETAIL_ROWS
      const start = calls.length
      await expect(c.batch([input])).resolves.toHaveLength(1)
      const passes = calls.slice(start).flatMap(s => names.get(s) ?? [])
      expect(passes).toContain('gateDetail')
      for (const name of ['borderA', 'judge', 'gateMasks', 'gatePatches']) expect(passes).not.toContain(name)
      words[DETAIL] = DETAIL_ROWS - 1
      await expect(c.batch([input])).rejects.toThrow('detail of output 0')
      e.put(32, new Uint16Array(32))
      await expect(c.batch([input])).rejects.toThrow('frame 0 is not in the store')
    } finally { c.destroy(); e.destroy() }
  })

  it('keeps the zoom and masks inside the frame, and all layers even when no edge needs filling', async () => {
    const { c, e, calls, words } = await card(32, undefined, fast(), false, false, true, true)
    const names = new Map([...ids(calls)].map(([name, id]) => [`  setPipeline #${id}`, name]))
    const input = (x: number, graphic = false) => {
      const { shot, tau } = pan([0])(5)
      const curves = shot.tracks.map(curveOf)
      const scale = x < 0 ? 0.9996 : 0.999
      shot.tracks[0]!.matrices!.set([scale, 1e-6, x, 0, scale, 0.3, 0, 0, 1], 5 * 9)
      const zone = graphic ? new Uint32Array(256).fill(1) : undefined
      const plan = planOf({ ...shot, tau, curves, lead: 0, readingsOnly: true, measureEdge: true, fill: 'own', zone }, 5.2, false, 5)
      return { plan, shot, tau }
    }
    const run = async (item: ReturnType<typeof input>, window: boolean) => {
      c.forget()
      report(words, 0, window, false, false)
      const start = calls.length
      await expect(c.batch([item])).resolves.toHaveLength(1)
      return calls.slice(start).flatMap(s => names.get(s) ?? [])
    }
    try {
      const inward = input(0.8), narrow = input(-0.6), graphic = input(0.8, true)
      expect(inward.plan.rect).toEqual([0, W, 0, H])
      expect(narrow.plan.projectedSides).toBe(1)
      const inside = await run(inward, false)
      expect(inside).toEqual(expect.arrayContaining(['zoom', 'gateMasks']))
      for (const pass of ['borderA', 'judge', 'gatePatches']) expect(inside).not.toContain(pass)
      const edge = await run(narrow, true)
      expect(edge).toEqual(expect.arrayContaining(['zoom', 'borderA', 'gateMasks', 'gatePatches']))
      expect(edge).not.toContain('judge')
      expect(await run(graphic, true)).toEqual(expect.arrayContaining(['zoom', 'keep', 'gateMasks', 'gatePatches']))
      e.put(32, new Uint16Array(32))
      for (const item of [inward, narrow]) await expect(c.batch([item])).rejects.toThrow('frame 0 is not in the store')
    } finally { c.destroy(); e.destroy() }
  })

  it('clears a live native mask only for an unchanged, fully visible bracketing drawing', async () => {
    const { c, words, calls } = await card(32, undefined, fast(), false, false, true, true)
    const move = pan([2])
    const still = move(5)
    const id = (c.mask as unknown as { id: number }).id
    const cleared = () => calls.filter((line) => line === `clearBuffer #${id} 0 -`).length
    const before = cleared()
    expect((await c.batch([still]))[0]!.apart).toBe(0)
    expect(c.stats.encoded.masks).toBeUndefined()
    expect(cleared()).toBe(before + 1)
    words[DONE] = H
    await expect(c.batch([still])).rejects.toThrow('masks')
    words.fill(0)
    await expect(c.batch([move(5.2)])).rejects.toThrow('masks')
    const other = { ...still.plan, readings: still.plan.readings.map((r) => ({ ...r, frame: 6 })) }
    await expect(c.batch([{ ...still, plan: other }])).rejects.toThrow('masks')
    const { shot, tau } = still
    const kept = planOf({ ...shot, lead: 0, tau, curves: shot.tracks.map(curveOf), zone: new Uint32Array(256).fill(1) }, 5)
    await expect(c.batch([{ shot, tau, plan: kept }])).rejects.toThrow('masks')
    const custom = await card(32, undefined, fast(), false, false, true)
    await expect(custom.c.batch([still])).rejects.toThrow('masks')
    const diagnostic = await card(32, undefined, fast(), false, false, false, true)
    await expect(diagnostic.c.batch([still])).rejects.toThrow('masks')
  })

  it('checks a small carry without testing for stuck or torn pixels below two pixels of motion', async () => {
    const { c, words } = await card(32, undefined, measured(), false, false, true)
    const move = pan([5, 5])
    const shot = { ...move(5).shot, carry: AUTO_CARRY }
    const at = (t: number) => ({ ...move(t), shot })
    fillHold(words, 0)
    report(words, 0, true, false, false)
    words[MOST + MASK.carried] = 17
    expect((await c.batch([at(5.2)]))[0]!.carriedMost).toBe(51)
    expect(c.stats.proofs).toBe(1)
    expect(c.stats.encoded.follows).toBeUndefined()
    expect(c.stats.encoded.stuck).toBeUndefined()
    expect(c.stats.encoded.patches).toBe(1)
    report(words, 0, true, true, true)
    await expect(c.batch([at(5.4)])).resolves.toHaveLength(1)
    expect(c.stats.proofs).toBe(1)
    expect(c.stats.encoded.follows).toBeDefined()
    report(words, 0, true, false, false)
    words[TAGGED] = 1
    await expect(c.batch([at(5.2)])).rejects.toThrow('holds plane')
    words[TAGGED] = 0
    words[holdWordsAt(0) + 6] = H - 1
    await expect(c.batch([at(5.2)])).rejects.toThrow('plane covered')
  })

  it.for([0, 1])('selects strict pixels only for a sole long move by lead %i and reuses a complete comparison', async (lead) => {
    const costs = { ...fast(), 'follows 2+0 selected': { rows: H, ms: 0 }, 'stuck 2+0 selected': { rows: H, ms: 0 } }
    const { c, words, calls } = await card(32, undefined, costs, false, false, true)
    const names = new Map([...ids(calls)].map(([name, id]) => [`  setPipeline #${id}`, name]))
    const move = pan(lead ? [6, 11] : [11, 6], lead)
    for (const t of [4.8, 5.2]) {
      const at = calls.length
      report(words, 0, true, true, false)
      words[DONE + 4] = H
      await expect(c.batch([move(t)])).resolves.toHaveLength(1)
      const passes = calls.slice(at).map(line => names.get(line)).filter(name => name?.startsWith('gate'))
      expect(passes).toEqual(['gateMasks', 'gateFollowsSelected', 'gateStuck', 'gatePatches'])
    }
    fillHold(words, 0)
    report(words, 0, true, true, true)
    await expect(c.batch([move(5.4)])).resolves.toHaveLength(1)
    const count = c.stats.encoded.follows
    report(words, 0, true, true, false)
    await expect(c.batch([move(5.2)])).resolves.toHaveLength(1)
    expect(c.stats.encoded.follows).toBe(count)
  })

  it('keeps all strict candidates when another track can reach the bound', async () => {
    const { c, words, calls } = await card(32, undefined, fast(), false, false, true)
    const names = new Map([...ids(calls)].map(([name, id]) => [`  setPipeline #${id}`, name]))
    for (const move of [pan([1, 11]), pan([11, 1, 12]), pan([11, 1, 10])]) {
      const at = calls.length
      report(words, 0, true, true, false)
      words[DONE + 4] = H
      await expect(c.batch([move(5.2)])).resolves.toHaveLength(1)
      const passes = calls.slice(at).map(line => names.get(line))
      expect(passes).toContain('gateFollows')
      expect(passes).not.toContain('gateFollowsSelected')
    }
  })

  it('keeps the per-track dilation when the caller inspects the lighting fields', async () => {
    const { c, words } = await card(32, 123, measured(), false, false, true, false, true)
    fill(words, [true])
    await expect(c.batch([pan([6, 5.5])(5.4)])).resolves.toHaveLength(1)
    expect(c.stats.encoded.heldRows).toBeGreaterThan(1)
    expect(c.stats.encoded.heldColumns).toBeGreaterThan(1)
  })

  it('shares strict matches until every track can reach two pixels, then keeps the complete comparison', async () => {
    const { c, words } = await card(32, undefined, fast(), false, false, true)
    const move = pan([6, 11])
    report(words, 0, true, true, false)
    words[DONE + 4] = H
    await expect(c.batch([move(5.2)])).resolves.toHaveLength(1)
    expect(c.stats.encoded.heldRows).toBeUndefined()
    expect(c.stats.encoded.heldColumns).toBeUndefined()
    report(words, 0, true, true, false)
    await expect(c.batch([move(4.8)])).resolves.toHaveLength(1)
    const initial = c.stats.encoded.follows!
    report(words, 0, true, true, true)
    await expect(c.batch([move(5.4)])).resolves.toHaveLength(1)
    expect(c.stats.encoded.heldRows).toBeUndefined()
    expect(c.stats.encoded.heldColumns).toBeUndefined()
    expect(c.stats.encoded.follows).toBeGreaterThan(initial)
    const count = c.stats.encoded.follows
    report(words, 0, true, true, false)
    for (const t of [4.8, 5.2, 5.4]) await expect(c.batch([move(t)])).resolves.toHaveLength(1)
    expect(c.stats.encoded.follows).toBe(count)
    await expect(c.batch([move(6.2)])).rejects.toThrow('follows')
  })

  it('checks a fast secondary track and never treats a missed pass as a zero measurement', async () => {
    const { c, words } = await card(32, undefined, fast(), false, false, true)
    const move = pan([1, 6])
    report(words, 0, true, true, false)
    words[DONE + 4] = H
    await expect(c.batch([move(5.4)])).resolves.toHaveLength(1)
    report(words, 0, true, false, false)
    await expect(c.batch([move(5.4)])).rejects.toThrow('stuck')
    report(words, 0, false, false, false)
    await expect(c.batch([move(5.2)])).rejects.toThrow('row sums')
    words.fill(0)
    await expect(c.batch([move(5)])).rejects.toThrow('masks')
  })
  it('reads the windows of a picture that fills the frame and hardly moves only where a graphic is kept, which can leave doubt in them', async () => {
    const { c, words } = await card(32, undefined, fast(), false, false, true)
    const { shot, tau, plan } = pan([1])(5)
    const kept = { shot, tau, plan: planOf({ ...shot, lead: 0, tau, curves: shot.tracks.map(curveOf), zone: new Uint32Array(256).fill(1) }, 5) }
    expect(kept.plan.kept).toBeDefined()
    report(words, 0, false, false, false)
    expect((await c.batch([{ shot, tau, plan }]))[0]).not.toHaveProperty('doubtMost')
    await expect(c.batch([kept])).rejects.toThrow('row sums')
    report(words, 0, true, false, false)
    words[MOST + MASK.ghost] = 17
    expect((await c.batch([kept]))[0]!.doubtMost).toBe(17)
  })
  it.for(['adjacent', 'earlier', 'horizontal'])('reuses only adjacent lighting in the tiled motion check (%s)', async (mode) => {
    const prior = mode === 'earlier', reuse = mode === 'adjacent'
    const { c, e, g, words } = await card(32, 123, measured(), false, false, true)
    const shifts = mode === 'horizontal' ? [[8, 0], [9, 0]] : [[6.875, -2.125], [-7.5, 2.5]]
    const tracks = shifts.map(([dx, dy]) => {
      const t = SHOT.tracks[0]!
      return { ...t, matrices: t.matrices!.map((v, i) => {
        const n = Math.floor(i / 9)
        return i % 9 === 2 ? n * dx! : i % 9 === 5 ? n * dy! : v
      }) }
    })
    const shot = { ...SHOT, tracks, carry: AUTO_CARRY }
    const moved = { ...shot, lead: 1, tau: 0.01, curves: tracks.map(curveOf) }
    const job = (t: number) => ({ shot, plan: planOf(moved, t), tau: moved.tau })
    const lights: number[] = [], leads: number[] = []
    const upload = g.device.queue.writeBuffer.bind(g.device.queue)
    using writes = vi.spyOn(g.device.queue, 'writeBuffer').mockImplementation((...args) => {
      const [b, at, data, , size] = args
      if (!at && b.size === 2 * PIECES * 256 && data instanceof Uint32Array) {
        for (let i = 0; i < size!; i += 64) {
          // The proof records share the two layer indices with the pair pass.
          // Only the lighting pass has no list of competing moves.
          if (data[i + 7]! >= 4 && data[i + 8]! > 0 && data[i + 9] === 0 && data[i + 12] === 0 &&
              (data[i + 11] === (5 | (4 << 8)) || data[i + 11] === (5 | (6 << 8)))) lights.push(data[i + 14]!)
          if (data[i + 5] === 2 && data[i + 6] === frameAt(0, 2)) leads.push(data[i + 11]!)
        }
      }
      return upload(...args)
    })
    try {
      if (prior) {
        report(words, 0, true, false, false)
        fillHold(words, 0)
        await c.batch([job(5.1)])
      }
      report(words, 0, true, true, true)
      if (!prior) fillHold(words, 0)
      await c.batch([job(5.4)])
      expect(writes.mock.calls.filter(([b, at]) => b === c.follow && at === frameAt(0, 2) * 4)).toHaveLength(1)
      expect(lights.length).toBeGreaterThanOrEqual(2 * Math.ceil(H / 123))
      expect(leads.length).toBeGreaterThanOrEqual(Math.ceil(H / 123))
      expect([...new Set(lights)]).toEqual([reuse ? 1 : 0])
      expect([...new Set(leads)]).toEqual([reuse ? 1 : 0xffffffff])
    } finally {
      c.destroy()
      e.destroy()
    }
  })

  it.for([false, true])('shares fractional translations across eight tracks only in live checks (live %s)', async (live) => {
    const { c, words, calls } = await card(32, 123, measured(), false, false, live)
    const names = new Map([...ids(calls)].map(([name, id]) => [`  setPipeline #${id}`, name]))
    const base = SHOT.tracks[0]!
    const tracks = Array.from({ length: 8 }, (_, k) => ({
      ...base,
      matrices: base.matrices!.map((v, i) => {
        const n = Math.floor(i / 9)
        return i % 9 === 2 ? n * (6.125 + k) : i % 9 === 5 ? n * -1.25 : v
      }),
    }))
    const shot = { ...SHOT, tracks }
    const plan = planOf({ ...shot, lead: 0, tau: 0.01, curves: tracks.map(curveOf) }, 5.4)
    if (live) report(words, 0, true, true, true)
    else fill(words, [true])
    const at = calls.length
    await expect(c.batch([{ plan, shot, tau: 0.01 }])).resolves.toHaveLength(1)
    const passes = calls.slice(at).map((line) => names.get(line)).filter((name) => name?.startsWith('gateFollows'))
    expect(passes.length).toBeGreaterThan(1)
    expect([...new Set(passes)]).toEqual([live ? 'gateFollowsShift' : 'gateFollows'])
    expect(!!c.stats.encoded.heldRows).toBe(!live)
    expect(!!c.stats.encoded.heldColumns).toBe(!live)
  })

  it('shares vertical sums only for one two-axis fractional translation to both neighbours', async () => {
    const { c, words, calls } = await card(32, 13, measured())
    const names = new Map([...ids(calls)].map(([name, id]) => [`  setPipeline #${id}`, name]))
    const check = async (dx: number, dy: number, n = 5, stop = false) => {
      const track = SHOT.tracks[0]!
      const matrices = track.matrices!.map((v, i) => {
        const frame = Math.floor(i / 9)
        const j = stop && frame > n ? n : frame
        return i % 9 === 2 ? dx * j : i % 9 === 5 ? dy * j : v
      })
      const lead = { ...track, matrices }
      const shot = { ...SHOT, tracks: [lead] }
      const plan = planOf({ ...shot, lead: 0, tau: 0.01, curves: [curveOf(lead)] }, n)
      c.forget()
      fill(words, [true])
      const at = calls.length
      await c.batch([{ plan, shot, tau: 0.01 }])
      const passes = calls.slice(at).map((line) => names.get(line)).filter((name) => name?.startsWith('gateFollows'))
      expect(passes.length).toBeGreaterThan(1)
      return [...new Set(passes)]
    }
    expect(await check(2.125, -1.25)).toEqual(['gateFollowsShift'])
    expect(await check(2.125, -1.25, 0)).toEqual(['gateFollows'])
    expect(await check(2.125, -1.25, 11)).toEqual(['gateFollows'])
    expect(await check(2.125, -1.25, 5, true)).toEqual(['gateFollows'])
    expect(await check(2.125, -1)).toEqual(['gateFollows'])
    expect(await check(2, -1.25)).toEqual(['gateFollows'])
  })

  it('plans no output past the few a card that cannot pack may take', async () => {
    const { c, e, words } = await card(32, undefined, slow())
    const first = job(translation(5)), others = Array.from({ length: LONE_OUTPUTS - 1 }, () => job(translation(5))), next = job(translation(6))
    const movedOf = e.movedOf
    const planned = new Set<Plan>()
    e.movedOf = (plan) => { planned.add(plan); return movedOf(plan) }
    fill(words, [true])
    const offered = [first, ...others, ...Array.from({ length: MOST_OUTPUTS - LONE_OUTPUTS }, () => next)]
    // (53 ms of measured work: this output goes alone)
    expect(await c.batch(offered)).toHaveLength(1)
    expect(planned.has(first.plan)).toBe(true)
    expect(planned.has(next.plan)).toBe(false)
    expect(await c.batch([next])).toHaveLength(1)
    expect(planned.has(next.plan)).toBe(true)
  })

  it('reuses geometry for a deferred plan, but checks it again for another shot', async () => {
    const { c, words } = await card(2, undefined, fast(), false, false, true)
    const move = pan([1])
    const first = move(4.2), next = move(5.2)
    const samples = next.plan.samples
    let reads = 0
    Object.defineProperty(next.plan, 'samples', { get: () => { reads++; return samples } })
    report(words, 0, true, false, false)
    expect(await c.batch([first, next])).toHaveLength(1)
    const checked = reads
    expect(checked).toBeGreaterThan(0)
    expect(await c.batch([next])).toHaveLength(1)
    expect(reads).toBe(checked)
    expect(await c.batch([{ ...next, shot: { ...next.shot } }])).toHaveLength(1)
    expect(reads).toBeGreaterThan(checked)
  })

  it('reuses immutable drawing work on a repeated offer and recomputes it for another shot', async () => {
    const { c, e, words } = await card(1, undefined, measured(), false, false, true)
    const first = job(translation(4)), next = carrying(6)
    const original = next.shot.tracks[0]!
    const matrices = original.matrices!.slice()
    const track = { ...original, matrices }
    const shot = { ...SHOT, tracks: [track] }
    const offer = (s: Shot) => [{ ...first, shot: s }, { ...next, shot: s }]
    using rows = vi.spyOn(matrices, 'subarray')
    using kinds = vi.spyOn(e, 'movedOf')
    report(words, 0, true, false, false)
    expect(await c.batch(offer(shot))).toHaveLength(1)
    const before = rows.mock.calls.length
    expect(before).toBeGreaterThan(0)
    expect(await c.batch(offer(shot))).toHaveLength(1)
    expect(rows.mock.calls.length).toBe(before)
    expect(kinds).toHaveBeenCalledTimes(2)
    expect(await c.batch(offer({ ...shot }))).toHaveLength(1)
    expect(rows.mock.calls.length).toBeGreaterThan(before)
    expect(kinds).toHaveBeenCalledTimes(4)
    c.destroy()
  })

  it('validates the history and geometry of repeated plans on a full batch', async () => {
    const { c } = await card(2, undefined, fast(), true, true, true)
    const jobs = Array.from({ length: MOST_OUTPUTS }, (_, k) => ({ ...job(translation(5)), k }))
    const tail = jobs.at(-1)!
    const offer = (change: Partial<typeof tail>) => [...jobs.slice(0, -1), { ...tail, ...change }]
    await expect(c.batch(offer({ tau: 1 }))).rejects.toThrow('one lead, base and noise level')
    await expect(c.batch(offer({ k: 80 }))).rejects.toThrow('their places in a row')
    const bad = { ...tail.plan, t: 5, samples: [Array(9).fill(0)] }
    await expect(c.batch(offer({ plan: bad }))).rejects.toThrow('singular matrix')
    await expect(c.batch(jobs.slice(1))).rejects.toThrow('need output 0')
    expect(c.stats.submits).toBe(0)
    c.destroy()
  })

  it('validates the entire offered prefix even when packing is off', async () => {
    const { c } = await card(32, undefined, slow(), true, true)
    const first = { ...job(translation(5)), k: 0 }
    const next = { ...job(translation(6)), k: 1 }
    await expect(c.batch([first, { ...next, shot: { ...SHOT } }])).rejects.toThrow('one shot')
    await expect(c.batch([first, { ...next, tau: 0.02 }])).rejects.toThrow('one lead, base and noise level')
    await expect(c.batch([first, { ...next, k: 3 }])).rejects.toThrow('their places in a row')
    const singular = { ...next.plan, samples: [Array(9).fill(0)] }
    await expect(c.batch([first, { ...next, plan: singular }])).rejects.toThrow('singular matrix')
    // Only the second output in this offer needs the missing history at 0.
    await expect(c.batch([next, { ...next, k: 2 }])).rejects.toThrow('need output 0')
    expect(c.stats.submits).toBe(0)
  })

  it('judges the moved pixels and edge flags without finishing a display image', async () => {
    const { c, words, calls } = await card(32, undefined, measured())
    const names = new Map([...ids(calls)].map(([name, id]) => [`  setPipeline #${id}`, name]))
    const render = async (plan: Plan) => {
      c.forget()
      fill(words, [true])
      const at = calls.length
      await c.batch([job(plan)])
      const passes = calls.slice(at).flatMap((line) => names.get(line) ?? [])
      expect(passes).toContain('gateMasks')
      expect(passes).not.toContain('borderB')
      expect(passes).not.toContain('codes')
      return passes.slice(passes.indexOf('clearTally') + 1, passes.indexOf('gateFollows'))
    }
    const edge = ['need', 'judge', 'fill', 'borderA']
    expect(await render(translation(5, 3.5, 0))).toEqual(['columns', ...edge])
    expect(await render(translation(5, 0, 4.5))).toEqual(['rows', ...edge])
    expect(await render(translation(5))).toEqual(['gateDiagonal', ...edge])
    expect(await render(translation(5, -3, 0.125))).toEqual(['rows', 'columns', ...edge])
    expect(await render(zoom(5))).toEqual(['zoom', ...edge])
    expect(await render({ ...translation(5), candidates: [] })).toEqual(['gateDiagonal', 'borderA'])
    expect(await render(still(5))).toEqual([])
  })

  it('packs compact live counters and reads only the reach tables with possible suppliers', async () => {
    const { c, words, bands, calls, made } = await card(32, undefined, { ...measured(), seam: { rows: 8, ms: 0.5 } }, false, true, true)
    const out = made.find((x) => x.bytes === resultsSize(true))!
    const copies = () => calls.filter((line) => line.startsWith(`copyBufferToBuffer #${out.id} `))
    const plain = job({ ...translation(5), candidates: [], borderHistory: [{ m: 6 }] })
    const filled = job(translation(5))
    const at = 2 * RESULT_WORDS
    report(words, 0, true, false, false)
    report(words, 1, true, false, false)
    words[COUNT] = 41
    words[RESULT_WORDS + SEAM_REACH] = 1
    words[at + pairAt(5, 4, 0) + 16] = 9
    for (let i = 0; i < 60; i++) bands.set([5.125, -1, 1024, i + 1], 4 * i)
    const read = await c.batch([plain, filled])
    expect(read[0]).toMatchObject({ bad: 41, pieces: [] })
    expect(read[1]!.pieces).toEqual([{ m: 4, side: 0, start: 1016, depth: 9, reading: null, mismatch: 5.125, searched: false }])
    expect(c.stats.submits).toBe(2)
    expect(copies().map((line) => Number(line.split(' ').at(-1)))).toEqual([4 * (at + REACH_WORDS)])
    words.fill(0)
    report(words, 0, true, false, false)
    await c.batch([plain])
    expect(copies().at(-1)).toMatch(new RegExp(` ${4 * RESULT_WORDS}$`))
    words[SEAM_REACH] = 1
    await expect(c.batch([plain])).rejects.toThrow('0 pieces of 1')
    expect(c.bytes).toBe(cardBytes({ timestamps: true, moving: 1, seam: true, readingsOnly: true, drags: false }))
    c.destroy()
  })

  it('checks the last compact live proof and reversal before the aligned reach table', async () => {
    const costs = { ...measured(), drag: { rows: 14, ms: 0 }, seam: { rows: 8, ms: 0 } }
    const { c, words, bands } = await card(32, undefined, costs, true, true, true)
    const shot = { ...SHOT, carry: AUTO_CARRY }
    const jobs = [5, 5, 6].map((n, k) => {
      const plan = { ...translation(n), samples: [[1, 0, 2 * n - 1, 0, 1, 0, 0, 0, 1]] }
      report(words, k, true, false, false)
      words[k * RESULT_WORDS + DETAIL] = DETAIL_ROWS
      return { plan, tau: 0.01, shot, k }
    })
    const proof = jobs.length * RESULT_WORDS, reversal = proof + 2 * HOLD_WORDS
    const reach = 4 * Math.ceil((reversal + CALL_WORDS) / 4)
    for (let j = 0; j < 2; j++) words.set([H, 0, H, 0, H, H, H, 0, 0, 0, 0, 3, 0, 0, 0, 3], proof + j * HOLD_WORDS)
    CALL_PASSES.forEach((pass, i) => { words[reversal + i] = CALL_RAN[pass] })
    words[reversal + TEXTURE_AT] = TILES
    words[reversal + DRAGGED_AT] = 7
    words[reversal + JUDGED_AT] = 103
    words[2 * RESULT_WORDS + SEAM_REACH] = 1
    words[reach + 2 * REACH_WORDS + pairAt(6, 7, 1) + 16] = 11
    for (let i = 0; i < 120; i++) bands.set([5, -1, 1024, i + 1], 4 * i)
    expect((await c.batch(jobs))[2]).toMatchObject({ drag: [7, 103], pieces: [{ m: 7, side: 1, start: 1016, depth: 11 }] })
    words[reversal + TEXTURE_AT] = TILES - 1
    await expect(c.batch(jobs)).rejects.toThrow('texture ran')
    words[reversal + TEXTURE_AT] = TILES
    words[proof + HOLD_WORDS + 7] = 1
    await expect(c.batch(jobs)).rejects.toThrow('1 words read before their pass')
    c.destroy()
  })

  it('keeps live border bindings as outputs with and without suppliers alternate', async () => {
    const { c, calls, words } = await card(2, undefined, { ...measured(), seam: { rows: 8, ms: 0 } }, false, true, true)
    const fill = job(translation(5)), own = job({ ...translation(5), candidates: [] })
    report(words, 0, true, false, false)
    const alternate = async () => {
      for (const o of [fill, fill, own, own]) await c.batch([o])
    }
    await alternate()
    await alternate()
    const at = calls.length
    await alternate()
    expect(calls.slice(at).filter((s) => s.startsWith('createBindGroup '))).toEqual([])
    c.destroy()
  })

  it('reuses live final mappings and falls back for a large batch without losing the slot', async () => {
    const costs = { ...measured(), seam: { rows: 8, ms: 0 } }
    const { c, calls, words, made } = await card(32, undefined, costs, false, true, true)
    const maps = () => calls.filter((s) => s.startsWith('mapAsync ')).map((s) => s.split(' ')[1]!)
    const read = async (count: number) => {
      words.fill(0)
      for (let i = 0; i < count; i++) report(words, i, true, false, false)
      expect(await c.batch(Array.from({ length: count }, () => job(translation(5))))).toHaveLength(count)
      return maps().at(-1)!
    }
    const first = await read(1)
    expect(await read(2)).toBe(first)
    const big = await read(8)
    expect(big).not.toBe(first)
    expect(calls).toContain(`destroy ${big}`)
    expect(await read(1)).toBe(first)
    expect(calls.filter((s) => s === 'unmap ' + first)).toHaveLength(3)
    c.destroy()
    expect(made.find((x) => '#' + x.id === first)!.destroyed).toBe(true)
  })

  it('reuses the uniform table and keeps no mapped timestamps or reach tables after a batch', async () => {
    const { c, device, words } = await card(32, undefined, measured(), false, true)
    const tables = new Set<ArrayBufferLike>()
    const write = device.queue.writeBuffer
    device.queue.writeBuffer = (b, at, data, offset, size) => {
      if (data instanceof Uint32Array && data.byteLength === 2 * PIECES * 256) tables.add(data.buffer)
      write(b, at, data, offset, size)
    }
    const create = device.createBuffer
    let maps = 0, copied = 0
    device.createBuffer = (d) => {
      const b = create(d)
      if (!(d.usage & GPUBufferUsage.MAP_READ)) return b
      const range = b.getMappedRange
      b.getMappedRange = () => {
        const data = range() as ArrayBuffer
        maps++
        data.slice = (start, end) => {
          const result = ArrayBuffer.prototype.slice.call(data, start, end)
          copied += result.byteLength
          return result
        }
        const destroy = b.destroy
        b.destroy = () => { structuredClone(data, { transfer: [data] }); destroy() }
        return data
      }
      return b
    }
    for (const n of [4, 5, 6]) {
      fill(words, [true])
      words[COUNT + MASK.bad] = n
      const [read] = await c.batch([job(translation(n))])
      expect(read!.bad).toBe(n)
    }
    expect(maps).toBeGreaterThanOrEqual(3)
    expect(copied).toBeLessThanOrEqual(3 * RESULTS * 4)
    expect(tables.size).toBe(1)
  })

  /** A card that measures edges, and the bands it was asked for so far. Every reading a submit brings back is `miss`. */
  const edged = async () => {
    const r = await card(32, undefined, { ...measured(), seam: { rows: 8, ms: 0.5 } }, false, true)
    const label = `  setPipeline #${ids(r.calls).get('seamMismatch')}`
    const answer = (miss: number) => { for (let i = 0; i < 8 * 30; i++) r.bands.set([miss, -1, 1024, i + 1], 4 * i) }
    answer(5.125)
    const [, own] = r.calls.find((x) => x.startsWith('createBuffer ') && x.split(' ')[2] === String(bandsSize))!.split(' ')
    return {
      ...r, answer, asked: () => r.calls.filter((x) => x === label).length,
      /** The bytes cleared for each unit of bands. */
      cleared: () => r.calls.filter((x) => x.startsWith(`clearBuffer ${own} 0 `)).map((x) => Number(x.split(' ')[3])),
      /** The pairs the outputs of frame 5 were filled from, each at its side's piece 16. */
      set: (fresh: boolean[], pairs: [m: number, side: 0 | 1 | 2 | 3][]) => {
        r.words.fill(0)
        fill(r.words, fresh)
        fresh.forEach((_, i) => {
          r.words[SEAM_REACH + i * RESULT_WORDS] = pairs.length
          for (const [m, side] of pairs) r.words[RESULTS + i * REACH_WORDS + pairAt(5, m, side) + 16] = 8 + i
        })
      },
    }
  }
  const want = { m: 6, side: 1, start: 1016, depth: 8, reading: null, mismatch: 5.125, searched: false }

  it('measures the bands that a move will need in the outputs\' own submit, once for all batches of a frame', async () => {
    const { c, set, asked } = await edged()
    const first = job(translation(5)), both: [number, 1 | 2][] = [[6, 1], [6, 2]]
    set([true, false], both)
    const pieces = (depth: number) => [{ ...want, depth }, { ...want, side: 2, start: 1024, depth }]
    expect((await c.batch([first, first])).map((o) => o.pieces)).toEqual([pieces(8), pieces(9)])
    expect([asked(), c.stats.submits, c.stats.seams]).toEqual([2, 1, 2])
    set([false], both)
    expect((await c.batch([first]))[0]!.pieces).toEqual(pieces(8))
    expect([asked(), c.stats.submits, c.stats.seams]).toEqual([2, 2, 2])
    c.forget()
    set([true], both)
    await c.batch([first])
    expect(asked()).toBe(4)
    set([true], both)
    await c.batch([{ ...first, shot: { ...first.shot } }])
    expect(asked()).toBe(6)
    set([true], both)
    await c.batch([first])
    // The source is unchanged but the noise threshold used to compute follows has changed.
    const prepared = c.stats.encoded.prepare
    const followed = c.stats.encoded.follows!
    set([true], both)
    await c.batch([{ ...first, tau: 0.02 }])
    expect(c.stats.encoded.prepare).toBe(prepared)
    expect(c.stats.encoded.follows).toBeGreaterThan(followed)
    expect([asked(), c.stats.submits]).toEqual([10, 6])
    await expect(c.batch([first, { ...first, tau: 0.02 }])).rejects.toThrow('one lead, base and noise level')
    expect(c.bytes).toBe(cardBytes({ timestamps: true, moving: 1, drags: false, seam: true }))
    expect(resultsSize(true) + bandsSize).toBeLessThan(4 * 1024 * 1024)
  })

  it('asks after the outputs for a band that was not foreseen, and keeps both', async () => {
    const { c, device, set, asked, answer, cleared } = await edged()
    const submit = device.queue.submit.bind(device.queue)
    device.queue.submit = (commands) => {
      submit(commands)
      answer(6.25)
    }
    const other = { ...want, m: 4, side: 0, mismatch: 6.25 }
    set([true], [[6, 1], [4, 0]])
    expect((await c.batch([job(translation(5))]))[0]!.pieces).toEqual([other, want])
    expect([asked(), c.stats.submits, c.stats.seams]).toEqual([3, 2, 3])
    // only the band above the picture is still unread
    set([false], [[6, 1], [4, 0]])
    expect((await c.batch([job(translation(5))]))[0]!.pieces).toEqual([other, want])
    expect([asked(), c.stats.submits]).toEqual([4, 3])
    expect(cleared()).toEqual([960, 480, 480])
  })

  it('clears the words of a batch\'s bands once, however many pieces measure them', async () => {
    const { c, words, asked, cleared } = await edged()
    fill(words, [true, true, true, true, true])
    await c.batch([2, 3, 4, 5, 6].map((n) => job(translation(n))))
    expect([asked(), c.stats.encoded.seam, cleared()]).toEqual([10, 2, [4800]])
  })

  it('takes no word of a foreseen band that no output was filled from', async () => {
    const { c, set, answer, bands } = await edged()
    // the band above the picture, the first of the two
    const spoil = () => bands.fill(NaN, 0, 4 * 30)
    spoil()
    set([true], [[6, 1]])
    expect((await c.batch([job(translation(5))]))[0]!.pieces).toEqual([want])
    set([false], [[6, 1], [6, 2]])
    answer(5.125)
    expect((await c.batch([job(translation(5))]))[0]!.pieces).toHaveLength(2)
    c.forget()
    spoil()
    set([true], [])
    expect((await c.batch([job(translation(5))]))[0]!.pieces).toEqual([])
    c.forget()
    set([true], [[6, 1], [6, 2]])
    await expect(c.batch([job(translation(5))])).rejects.toThrow('unwritten')
  })

  it('refuses a missing reach or seam result, including the last piece of a side', async () => {
    const { c, words } = await card(32, undefined, measured(), false, true)
    fill(words, [true])
    words[SEAM_REACH] = 1
    await expect(c.batch([job(translation(5))])).rejects.toThrow('0 pieces of 1')
    words[RESULTS + pairAt(5, 6, 0) + 16] = 1
    await expect(c.batch([job(translation(5))])).rejects.toThrow('unwritten')
  })

  it('reads (most, count, depth) and rejects a partial depth pass', async () => {
    const { c, words } = await card()
    fill(words, [true])
    words[6] = 157
    words[14] = 75
    words[25] = 8
    words[26] = H - 1
    await expect(c.batch([job(translation(5))])).rejects.toThrow('the block depth of output 0 of the batch covered 1079 rows')
    words[26] = H
    const [read] = await c.batch([job(translation(5))])
    expect(read!.bare).toEqual([75, 157, 8])
  })

  it('only the last piece of windows dispatches depth, over the entire output in the same pass', async () => {
    const { c, words, calls } = await card(32, 255, measured())
    fill(words, [true])
    const at = calls.length
    await c.batch([job(translation(5))])
    const pipes = ids(calls)
    const sets = (name: string) => calls.flatMap((c, i) => c === `  setPipeline #${pipes.get(name)}` ? [i] : [])
    const windows = sets('gateWindows'), blocks = sets('gateBlockDepth')
    expect(windows).toHaveLength(Math.ceil(H / 255))
    expect(blocks).toEqual([windows.at(-1)! + 3])
    expect(calls.slice(blocks[0]! + 1, blocks[0]! + 3)).toEqual([`  dispatchWorkgroups ${Math.ceil(W / 16)} ${Math.ceil(H / 16)}`, '  end'])
    expect(submitsOf(calls, at)).toHaveLength(1)
    expect(unitsOf([{ kind: 'pan', prepare: true }])).toHaveLength(9)
  })

  it('shares the gate layout with the detail pass within eight storage bindings', async () => {
    const { calls } = await card(32, undefined, measured(), true)
    const layouts = calls.filter((c) => c.startsWith('createBindGroupLayout')).map((c) => JSON.parse(c.replace(/^createBindGroupLayout #\d+ /, '')) as { binding: number, buffer?: { type: string } }[])
    const gate = layouts.filter((l) => l.some((x) => x.binding === 15 || x.binding === 16))
    expect(gate).toHaveLength(1)
    const storage = gate[0]!.filter((x) => x.buffer && x.buffer.type !== 'uniform')
    expect(storage.map((x) => x.binding)).toEqual([1, 3, 7, 8, 11, 12, 13, 15])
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
    expect(first).toEqual([{ bad: 1234, ghost: 5, apart: 9, stuck: 77, torn: 3, carried: 0, badMost: 101, ghostMost: 3, stuckMost: 40, tornMost: 2, carriedMost: 0, bare: [0, 0, 0] }])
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

  // The integrated GPU's kind: a whole masks pass over PACK_UNIT, so every piece is a submit of its own.
  const alone = (ms: number): Costs => Object.fromEntries(Object.entries({ ...fast(), rows: { rows: H, ms: 0 } })
    .map(([kind, c]) => [kind, { ...c, ms }]))
  /** A card whose answers come only when asked for, oldest first; `sent`: its submits so far. */
  const patient = async (costs: Costs, o: { ms?: number, timestamps?: boolean, pace?: () => undefined, submitMs?: number, live?: boolean, band?: number, gap?: number } = {}) => {
    const r = recorder({ timestamps: o.timestamps ?? true, gap: o.gap, rate: (label, groups) => label.includes('Masks') ? (o.ms ?? 0) * 1e6 / groups : 1 })
    const answers: (() => void)[] = []
    const buffers: { size: number, getMappedRange: () => ArrayBuffer }[] = []
    const create = r.device.createBuffer
    let holding = false
    ;(r.device as unknown as { createBuffer: (d: GPUBufferDescriptor) => unknown }).createBuffer = (d) => {
      const b = create(d)
      buffers.push(b as unknown as typeof buffers[number])
      const map = b.mapAsync
      b.mapAsync = async (mode) => {
        await map(mode)
        if (holding) await new Promise<void>((go) => { answers.push(go) })
      }
      return b
    }
    const e = await engine(r.g, 'reference', new Float32Array(65536), 32)
    for (let n = 0; n < 12; n++) e.put(n, new Uint16Array(32))
    const before = buffers.length
    const c = await gateOn(r.g, e, { costs, drags: false, pace: o.pace, submitMs: o.submitMs, readingsOnly: o.live, band: o.band })
    const words = new Uint32Array(buffers.slice(before).find((b) => b.size === resultsSize(false))!.getMappedRange())
    holding = true
    const rest = () => new Promise((go) => setTimeout(go, 0))
    /** The submits that have left once everything settled, before and after each answer; `tick` runs before an answer. */
    const watch = async (done: Promise<unknown>, tick?: () => void) => {
      const left = []
      let ended = false
      const stop = () => { ended = true }
      void done.then(stop, stop)
      for (let i = 0; i <= 32; i++) {
        await rest()
        left.push(c.stats.submits)
        if (!answers.length) break
        tick?.()
        answers.shift()!()
      }
      expect(ended).toBe(true)
      return left
    }
    return { ...r, c, words, answers, watch, rest }
  }

  it.for([
    // Nine pieces of an output. 12 ms hold four of 2.5 ms, all nine of 1.2 ms, none of 13 ms beside another.
    { ms: 2.5, left: [4, 5, 6, 7, 8, 9, 9, 9, 9, 9] },
    { ms: 1.2, left: [9, 9, 9, 9, 9, 9, 9, 9, 9, 9] },
    { ms: 13, left: [1, 2, 3, 4, 5, 6, 7, 8, 9, 9] },
  ])('a card that takes each piece alone keeps 12 ms of work on its way, and each answer lets the next piece leave: %o', async ({ ms, left }) => {
    const { c, words, watch } = await patient(alone(ms), { ms })
    fill(words, [true])
    const done = c.batch([job(translation(5))])
    expect(await watch(done)).toEqual(left)
    await expect(done).resolves.toHaveLength(1)
    expect(c.stats.submits).toBe(9)
  })

  it('checks a few outputs in one batch there, with one read of the counts', async () => {
    const { c, words, watch, calls } = await patient(alone(1.2), { ms: 1.2 })
    fill(words, [true, false, false, false])
    words[2 * RESULT_WORDS + COUNT] = 77
    const from = calls.length
    const done = c.batch(Array.from({ length: 6 }, () => job(translation(5))))
    const left = await watch(done)
    const reads = await done
    expect(reads.map((r) => r.bad)).toEqual([0, 0, 77, 0])
    // nine pieces and three times five, nine of them on their way at most
    expect([left[0], left.at(-1)]).toEqual([9, 24])
    left.slice(1).forEach((n, k) => expect(n - left[k]!).toBeLessThanOrEqual(1))
    expect(calls.slice(from).filter((x) => x.startsWith('copyBufferToBuffer') && x.endsWith(` ${4 * RESULTS}`))).toHaveLength(1)
  })

  it('keeps sixteen submits on their way at most, however short they are', async () => {
    // the masks alone keep this card from packing
    const costs: Costs = { ...alone(0.05), masks: { rows: H, ms: 1.2 } }
    const { c, words, watch } = await patient(costs, { ms: 1.2 })
    fill(words, [true, false, false, false])
    const done = c.batch(Array.from({ length: 4 }, () => job(translation(5))))
    const left = await watch(done)
    await expect(done).resolves.toHaveLength(4)
    expect([left[0], left.at(-1)]).toEqual([SERIES, 24])
  })

  const liveJobs = (words: Uint32Array) => Array.from({ length: 4 }, (_, i) => {
    report(words, i, true, false, false)
    words[i * RESULT_WORDS + COUNT] = i + 3
    return job(translation(i + 3))
  })

  it('uses the price already checked for an accepted pass until the next timing read', async () => {
    const costs = alone(1.2)
    let price = costs.pan, reads = 0
    Object.defineProperty(costs, 'pan', { get: () => { reads++; return price }, set: next => { price = next } })
    const { c, words, watch } = await patient(costs, { live: true, ms: 1.2 })
    try {
      const done = c.batch(liveJobs(words).slice(0, 1))
      let first: number | undefined
      expect(await watch(done, () => { first ??= reads })).toEqual([4, 4])
      expect(first).toBe(2)
      expect((await done).map(r => r.bad)).toEqual([3])
    } finally { c.destroy() }
  })

  it('reprices the next timing group when the first read reports a slower mask', async () => {
    const { c, words, watch } = await patient(alone(1.2), { ms: 8, live: true })
    try {
      const done = c.batch(liveJobs(words))
      expect((await watch(done)).slice(0, 2)).toEqual([9, 10])
      expect((await done).map(r => r.bad)).toEqual([3, 4, 5, 6])
      expect(c.stats.ms.masks).toBeCloseTo(32, 6)
    } finally { c.destroy() }
  })

  it('shares live timestamp reads within 12 ms and prices each pass without the gaps between submits', async () => {
    const pace = vi.fn(() => undefined)
    const { c, words, calls, watch } = await patient(alone(1.2), { ms: 1.2, gap: 20e6, live: true, pace })
    const from = calls.length
    const done = c.batch(liveJobs(words))
    expect(await watch(done)).toEqual([9, 13, 16, 16, 16, 16])
    expect((await done).map((r) => r.bad)).toEqual([3, 4, 5, 6])
    expect(c.stats.submits).toBe(16)
    expect(c.stats.ms.masks).toBeCloseTo(4.8, 6)
    expect(c.stats.longestGpu).toBeCloseTo(1.2, 6)
    const work = calls.slice(from)
    expect(work.filter((x) => x.startsWith('resolveQuerySet')).map((x) => Number(x.split(' ')[3]))).toEqual([8, 8, 2, 8, 6])
    expect(work.filter((x) => x.startsWith('mapAsync'))).toHaveLength(5)
    expect(pace).toHaveBeenCalledTimes(16 + 5)
  })

  it('shares an upload with only the first live readback, then restores the full queue', async () => {
    const costs: Costs = { ...alone(0.05), masks: { rows: H, ms: 1.2 } }
    const { c, words, watch } = await patient(costs, { ms: 1.2, live: true, band: H / 2 })
    try {
      const done = c.batch(liveJobs(words), true)
      const sent = await watch(done)
      expect(sent.slice(0, 2)).toEqual([4, 4 + SERIES])
      expect(sent.at(-1)).toBe(24)
      expect((await done).map(r => r.bad)).toEqual([3, 4, 5, 6])
    } finally { c.destroy() }
  })

  it('counts all sixteen live submissions in flight and reuses only completed timestamp reads', async () => {
    const costs = { ...alone(0.05), masks: { rows: H, ms: 1.2 } }
    const { c, words, calls, made, watch } = await patient(costs, { ms: 1.2, live: true, band: H / 2 })
    const from = calls.length
    const done = c.batch(liveJobs(words))
    const left = await watch(done)
    expect([left[0], left.at(-1)]).toEqual([SERIES, 24])
    expect(await done).toHaveLength(4)
    const work = calls.slice(from)
    const maps = work.filter((x) => x.startsWith('mapAsync')).map((x) => x.split(' ')[1]!)
    expect(new Set(maps.slice(0, 4)).size).toBe(4)
    expect(maps[4]).toBe(maps[0])
    const released = work.indexOf('unmap ' + maps[0])
    expect(released).toBeGreaterThan(0)
    expect(released).toBeLessThan(work.lastIndexOf('mapAsync ' + maps[0] + ' ' + GPUMapMode.READ))
    expect(work.filter((x) => x.startsWith('unmap '))).toHaveLength(maps.length)
    expect(c.bytes).toBe(cardBytes({ timestamps: true, moving: 1, drags: false, readingsOnly: true }))
    expect(c.bytes - cardBytes({ timestamps: true, moving: 1, drags: false })).toBe(256 + 4 * RESULTS + 16 * PIECES)
    c.destroy()
    for (const id of maps) expect(made.find((x) => '#' + x.id === id)?.destroyed).toBe(true)
  })

  it('reuses the large live slot for a full timestamp block before the last submit', async () => {
    const { c, words, calls, watch } = await patient(fast(), { live: true, band: 2 })
    try {
      const from = calls.length
      const done = c.batch(liveJobs(words).slice(0, 1))
      await watch(done)
      expect((await done)[0]?.bad).toBe(3)
      const ops = calls.slice(from)
      const maps = ops.filter(x => x.startsWith('mapAsync ')).map(x => x.split(' ')[1]!)
      const queries = ops.filter(x => x.startsWith('resolveQuerySet ')).map(x => Number(x.split(' ')[3]))
      expect(queries[0]).toBe(2 * PIECES)
      expect(maps.length).toBeGreaterThan(1)
      expect(new Set(maps).size).toBe(1)
      expect(ops.filter(x => x === 'unmap ' + maps[0])).toHaveLength(maps.length)
    } finally { c.destroy() }
  })

  it.for([true, false])('retires a cancelled live final read with timestamps %s', async (timestamps) => {
    let cancelled = false
    const { c, words, calls, watch, made } = await patient(fast(), {
      timestamps, live: true, pace: () => { if (cancelled) throw new Error('closed') },
    })
    const one = () => c.batch(liveJobs(words).slice(0, 1))
    const mapped = () => calls.filter((line) => line.startsWith('mapAsync ')).at(-1)!
    const first = one()
    await watch(first)
    await first
    const slot = mapped()
    const interrupted = one()
    await watch(interrupted, () => { if (mapped() === slot) cancelled = true })
    await expect(interrupted).rejects.toThrow('closed')
    cancelled = false
    const after = one()
    await watch(after)
    await after
    expect(calls.filter((s) => s === slot)).toHaveLength(2)
    expect(mapped()).not.toBe(slot)
    c.destroy()
    expect(made.find((x) => x.id === Number(slot.split('#')[1]!.split(' ')[0]))!.destroyed).toBe(true)
  })

  it('a late live read can cancel the oldest one without reusing a pending mapping', async () => {
    let stop = false
    const { c, words, rest, answers, calls, watch } = await patient(alone(1.2), {
      ms: 1.2, live: true, pace: () => { if (stop) throw new Error('paused') },
    })
    const from = calls.length
    const first = c.batch(liveJobs(words))
    let failure: unknown
    void first.catch((err) => { failure = err })
    await rest()
    expect(answers).toHaveLength(3)
    const old = calls.slice(from).filter((x) => x.startsWith('mapAsync '))
    stop = true
    answers.splice(1, 1)[0]!()
    await rest()
    expect(failure).toEqual(new Error('paused'))
    for (const line of old) expect(calls).toContain('unmap ' + line.split(' ')[1])
    for (const release of answers.splice(0)) release()
    await rest()
    stop = false
    const again = calls.length
    const next = c.batch(liveJobs(words))
    await watch(next)
    expect(await next).toHaveLength(4)
    for (const line of old) expect(calls.slice(again)).not.toContain(line)
    c.destroy()
  })

  it.for([true, false])('keeps unpriced live work alone with timestamps %s', async (timestamps) => {
    const costs = alone(1.2)
    delete costs.pan
    const { c, words, watch } = await patient(costs, { timestamps, live: true })
    const done = c.batch(liveJobs(words).slice(0, 1))
    expect(await watch(done)).toEqual(timestamps ? [1, 2, 4, 4] : [1, 2, 3, 4, 4])
    await expect(done).resolves.toHaveLength(1)
    expect(c.bytes).toBe(cardBytes({ timestamps, moving: 1, drags: false, readingsOnly: true }))
    c.destroy()
  })

  it('stops before a third live submit and drops the unfinished timing group', async () => {
    let asked = 0
    const { c, words, calls } = await patient(alone(1.2), {
      live: true, pace: () => { if (++asked === 3) throw new Error('cancelled') },
    })
    const from = calls.length
    await expect(c.batch(liveJobs(words))).rejects.toThrow('cancelled')
    expect(c.stats.submits).toBe(2)
    expect(calls.slice(from).some((x) => x.startsWith('mapAsync'))).toBe(false)
    c.destroy()
  })

  it('a card that packs still has one submit on its way at a time', async () => {
    // an output of two submits, short enough that both would fit the queue of a card that does not pack
    const costs: Costs = { ...fast(), pan: { rows: 1, ms: 4 }, 'follows 1+0': { rows: H, ms: 4 } }
    const { c, words, watch } = await patient(costs, { submitMs: 6 })
    fill(words, [true])
    const done = c.batch([job(translation(5))])
    expect(await watch(done)).toEqual([1, 2, 2])
    await done
  })

  it('counts a submit\'s wall from the answer before it, not from when it was sent', async () => {
    let clock = 0
    using _clock = vi.spyOn(performance, 'now').mockImplementation(() => clock)
    const { c, words, watch } = await patient(alone(1.2), { ms: 1.2 })
    fill(words, [true])
    const done = c.batch([job(translation(5))])
    // nine submits leave at once, and an answer comes every 10 ms
    await watch(done, () => { clock += 10 })
    await done
    expect([c.stats.longestWall, c.stats.waitMs]).toEqual([10, 90])
  })

  it('counts overlapping waits once when a later mapping finishes first', async () => {
    let clock = 0
    using _clock = vi.spyOn(performance, 'now').mockImplementation(() => clock)
    const { c, words, answers, rest, watch } = await patient(alone(1.2), { ms: 1.2, live: true })
    const done = c.batch(liveJobs(words))
    await rest()
    expect(answers).toHaveLength(3)
    clock = 5
    answers.splice(1, 1)[0]!()
    await rest()
    clock = 10
    answers.shift()!()
    await rest()
    clock = 20
    await watch(done)
    await done
    expect([c.stats.longestWall, c.stats.waitMs]).toEqual([10, 20])
    c.destroy()
  })

  it('sends an unmeasured piece only to an idle card, and nothing behind it', async () => {
    const costs = alone(1.2)
    delete costs.pan
    const { c, words, watch } = await patient(costs, { ms: 1.2 })
    fill(words, [true])
    const done = c.batch([job(translation(5))])
    // the prepare alone, the pan alone, then the seven passes
    expect(await watch(done)).toEqual([1, 2, 9, 9, 9, 9, 9, 9, 9, 9])
    await done
    for (const kind of ['prepare', 'masks', 'windows', 'heldRows']) expect(costs[kind]!.told, kind).toHaveLength(2)
  })

  it('sends one piece at a time on a card without timestamps, one output a batch', async () => {
    const { c, words, watch } = await patient(alone(1.2), { timestamps: false })
    fill(words, [true])
    const done = c.batch(Array.from({ length: 6 }, () => job(translation(5))))
    expect(await watch(done)).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9, 9])
    await expect(done).resolves.toHaveLength(1)
  })

  it('ends at once when a later answer brings the stop while the oldest still waits', async () => {
    let stop = false
    const { c, calls, answers, rest, words } = await patient(alone(1.2), { ms: 1.2, pace: () => { if (stop) throw new Error('film stopped'); return undefined } })
    fill(words, [true])
    const from = calls.length
    const done = c.batch([job(translation(5))])
    let ended = false
    done.catch(() => { ended = true })
    await rest()
    expect([answers.length, ended]).toEqual([9, false])
    stop = true
    answers[4]!()
    await rest()
    expect(ended).toBe(true)
    await expect(done).rejects.toThrow('film stopped')
    const usage = GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
    const waiting = calls.slice(from).flatMap((x) => { const m = /^createBuffer #(\d+) \d+ (\d+)$/.exec(x); return m && Number(m[2]) === usage ? [m[1]!] : [] })
    expect(waiting).toHaveLength(9)
    for (const id of waiting) expect(calls).toContain(`destroy #${id}`)
  })

  it.for([
    // the word comes before the fourth submit, or with an answer while others are on their way
    { what: 'a submit', after: 3 }, { what: 'an answer', after: 9 },
  ])('stops at $what when the film wants no more, and releases every buffer', async ({ after }) => {
    let left = after
    const { c, calls, watch, words } = await patient(alone(1.2), { ms: 1.2, pace: () => { if (left-- <= 0) throw new Error('film stopped'); return undefined } })
    fill(words, [true])
    const from = calls.length
    const done = c.batch([job(translation(5))])
    await watch(done)
    await expect(done).rejects.toThrow('film stopped')
    expect(c.stats.submits).toBe(Math.min(after, 9))
    const usage = GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
    const read = calls.slice(from).flatMap((x) => /^createBuffer #(\d+) \d+ (\d+)$/.exec(x)?.slice(1) ?? [])
    const waiting = read.filter((id, i) => i % 2 === 0 && Number(read[i + 1]) === usage)
    expect(waiting).toHaveLength(Math.min(after, 9))
    for (const id of waiting) expect(calls).toContain(`destroy #${id}`)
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
const HOLD_KINDS = ['warpRows', 'holdsLight', 'holdsShift', 'cellMedians', 'holdsGrid', 'pairBits', 'holdsBits'] as const
// a 5090-like card that has read every proof's kind
const measured = (): Costs => ({
  ...fast(), ...Object.fromEntries(HOLD_KINDS.map((k) => [k === 'holdsGrid' ? k : `${k} 1+0`, { rows: k === 'holdsGrid' ? 1 : k === 'cellMedians' ? 27 : H, ms: 0 }])),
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
  it('reuses one host record buffer per card for frames, outputs and carry ranks', async () => {
    const cards = [await card(32, undefined, measured()), await card(32, undefined, measured())] as const
    using first = vi.spyOn(cards[0].g.device.queue, 'writeBuffer')
    using second = vi.spyOn(cards[1].g.device.queue, 'writeBuffer')
    try {
      for (const n of [5, 6, 7]) for (const { c, words } of cards) {
        fill(words, [true])
        fillHold(words, 0)
        await c.batch([carrying(n)])
      }
      const starts = [outputAt(0, 1), frameAt(0, 1), carryAt(0, 1)]
      const sources = [first, second].map((writes) => {
        const records = writes.mock.calls.flatMap(([, at, data]) => data instanceof Uint32Array && starts.includes(at / 4) ? [data] : [])
        expect(records.map((r) => r.length)).toEqual(Array(3).fill([OUTPUT_RECORD, 2 * FRAME_RECORD, W + H]).flat())
        expect(new Set(records.map((r) => r.buffer)).size).toBe(1)
        return records[0]!.buffer
      })
      expect(sources[0]).not.toBe(sources[1])
    } finally {
      for (const { c, e } of cards) {
        c.destroy()
        e.destroy()
      }
    }
  })

  it('uploads fresh motion records when a card grows to eight tracks and returns to one', async () => {
    const { c, words, g, e } = await card(32, undefined, measured())
    const upload = g.device.queue.writeBuffer.bind(g.device.queue)
    const snapshots = new Map<number, Uint32Array>()
    using writes = vi.spyOn(g.device.queue, 'writeBuffer').mockImplementation((...args) => {
      const [buffer, offset, data] = args
      if (buffer === c.follow && data instanceof Uint32Array) snapshots.set(offset / 4, data.slice())
      return upload(...args)
    })
    try {
      for (const [count, n] of [[1, 4], [8, 5], [1, 0]] as const) {
        const base = SHOT.tracks[0]!
        const tracks = Array.from({ length: count }, (_, k) => ({
          ...base, model: k === 0 ? base.model : 'homography' as const,
          matrices: base.matrices!.map((v, i) => {
            const frame = Math.floor(i / 9)
            if (i % 9 === 2) return (10 + k) * frame
            return i % 9 === 1 ? 0.001 * k * frame : v
          }),
        }))
        const shot = { ...SHOT, tracks }
        const moving = tracks.map((_, i) => i)
        const plan = planOf({ ...shot, lead: 0, tau: 0.01, curves: tracks.map(curveOf) }, n + 0.4)
        writes.mockClear()
        snapshots.clear()
        fill(words, [true])
        fillHold(words, 0)
        await c.batch([{ shot, plan, tau: 0.01 }])
        const fa = frameAt(0, count), oa = outputAt(0, count)
        expect(snapshots.get(fa)).toEqual(frameWords(shot, moving, n, fa).words)
        expect(snapshots.get(oa)).toEqual(outputWords(shot, moving, plan, oa))
        expect(snapshots.get(carryAt(0, count))).toEqual(carryWords(leadReading(shot, plan)))
      }
    } finally { c.destroy(); e.destroy() }
  })

  it('writes only the borrowed prefix, clearing unused fields and missing neighbours', () => {
    const count = 2 * FRAME_RECORD
    const storage = new Uint32Array(count + 8).fill(1234)
    const spare = storage.subarray(3)
    const { shot, plan } = carrying(5)
    const a = frameWords(shot, [0], 0, 123, spare)
    expect(a.words.buffer).toBe(storage.buffer)
    expect(a).toEqual(frameWords(shot, [0], 0, 123))
    const b = outputWords(shot, [0], plan, 456, spare)
    expect(b.buffer).toBe(storage.buffer)
    expect(b).toEqual(outputWords(shot, [0], plan, 456))
    const m = leadReading(shot, plan)
    const ranks = carryWords(m, 0.5, spare)!
    expect(ranks.buffer).toBe(storage.buffer)
    expect(ranks).toEqual(carryWords(m, 0.5))
    expect([...storage.slice(0, 3), ...storage.slice(3 + count)]).toEqual(Array(8).fill(1234))
    expect(() => frameWords(shot, [0], 0, 123, spare.subarray(0, count - 1))).toThrow('record storage')
    expect(() => carryWords(m, 0.5, spare.subarray(0, W + H - 1))).toThrow('carry storage')
  })

  it('reuses the host position storage after writing each proof', async () => {
    const { c, g, words } = await card(32, undefined, measured())
    using writes = vi.spyOn(g.device.queue, 'writeBuffer')
    try {
      for (const n of [5, 6, 7]) {
        fill(words, [true])
        fillHold(words, 0)
        await c.batch([carrying(n)])
      }
      const sources = writes.mock.calls.flatMap(([, at, data]) =>
        at === 4 * jobAt(0, 0) && data instanceof Float32Array && data.length === jobWords(0) ? [data.buffer] : [])
      expect(sources).toHaveLength(3)
      expect(new Set(sources).size).toBe(1)
    } finally { c.destroy() }
  })

  it('measures the carry distance again only for a nonzero patch', async () => {
    using weight = vi.spyOn(await import('../../src/gate/holds.ts'), 'weightAt')
    const { c, e, words } = await card(32, undefined, measured())
    const shot = { ...SHOT, carry: AUTO_CARRY }
    const at = (n: number) => ({
      ...carrying(n), shot, plan: { ...translation(n), samples: [[1, 0, 2 * n - 1, 0, 1, 0, 0, 0, 1]] },
    })
    try {
      fill(words, [true, true])
      fillHold(words, 0)
      fillHold(words, 1)
      words[RESULT_WORDS + MOST + MASK.carried] = 17
      const reads = await c.batch([at(5), at(6)])
      expect(reads.map(r => r.carriedMost)).toEqual([0, 51])
      expect(c.stats.proofs).toBe(2)
      expect(weight).toHaveBeenCalledOnce()
    } finally { c.destroy(); e.destroy() }
  })

  it('weighs the most of a carried drawing by how far the lead carries the picture', async () => {
    const most = async (px: number, shot: Shot) => {
      const { c, words } = await card(32, undefined, measured())
      fill(words, [true])
      fillHold(words, 0)
      words[MOST + MASK.carried] = 17
      const [read] = await c.batch([{ ...carrying(5), plan: { ...translation(5), samples: [[1, 0, 10 - px, 0, 1, 0, 0, 0, 1]] }, shot }])
      return read!.carriedMost
    }
    const live = { ...SHOT, carry: AUTO_CARRY }
    expect([await most(4, SHOT), await most(4, live), await most(1, live)]).toEqual([17, 17, 51])
  })

  it('the units: per side the warp, the lighting, its cells and grid, the bits and the told test; the plane; then the outputs that read it', () => {
    const h = { n: 5, hold: 0, sides: [0, 1], plain: [true, false] }
    const units = unitsOf([{ kind: 'pan', prepare: true, holds: [h] }, { kind: 'pan', prepare: false }])
    expect(units.slice(0, 14).map((u) => [u.kind, u.side ?? '-', u.hold])).toEqual([
      ['warpRows', 0, 0], ['holdsLight', 0, 0], ['cellMedians', 0, 0], ['holdsGrid', 0, 0], ['pairBits', 0, 0],
      ['warpRows', 1, 0], ['holdsLight', 1, 0], ['cellMedians', 1, 0], ['holdsGrid', 1, 0], ['pairBits', 1, 0],
      ['holdsBits', '-', 0], ['prepare', '-', undefined], ['pan', '-', undefined], ['follows', '-', undefined],
    ])
    // the grid's cost is not the tracks': it reads the cells alone
    expect([keyOf(units[3]!), keyOf(units[4]!)]).toEqual(['holdsGrid', 'pairBits 1+0'])
    // measured, the proof and both outputs in one submit
    expect(nextSubmit(units, { unit: 0, y0: 0 }, measured(), room).next.unit).toBe(units.length)
    // the cells: 4 cell rows while unmeasured
    expect(spanOf(units[2]!, 0, {}, AIM)).toBe(4)
  })

  it('runs a separate warp only for nontranslations during live lighting', () => {
    const h = { n: 5, hold: 0, sides: [0, 1], plain: [true, false] }
    const work = unitsOf([{ kind: 'pan', prepare: true, holds: [h] }], [1, 0], true)
    expect(work.filter((u) => u.hold === 0).map((u) => [u.kind, u.side])).toEqual([
      ['holdsShift', 0], ['cellMedians', 0], ['holdsGrid', 0], ['pairBits', 0],
      ['warpRows', 1], ['holdsLight', 1], ['cellMedians', 1], ['holdsGrid', 1], ['pairBits', 1],
      ['holdsBits', undefined],
    ])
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
    // each side's cells, then its grid, then its bits; the plane, then the output's mask pass
    const [cells, grid, bits] = [all('holds cellMedians'), all('holds holdsGrid'), all('holds pairBits')]
    expect([cells.length, grid.length, bits.length]).toEqual([2, 2, 2])
    for (const s of [0, 1]) expect(cells[s]! < grid[s]! && grid[s]! < bits[s]!).toBe(true)
    // The lead comparison lives in the lighting scratch buffer until the pair mask consumes it.
    const differences = (label: string) => {
      const layout = calls.find((x) => x.startsWith('getBindGroupLayout ') && x.endsWith(` of #${pipes.get(label)} 0`))!.split(' ')[1]
      return calls.slice(at).filter((x) => x.startsWith('createBindGroup ') && x.includes(` layout ${layout} `))
        .map((x) => / 7:buffer #([0-9]+)/.exec(x)?.[1])
    }
    const light = differences('holds holdsLight')
    expect(light).toEqual([expect.any(String), expect.any(String)])
    expect(differences('holds pairBits')).toEqual(light)
    expect(all('holds holdsBits')[0]!).toBeLessThan(all('gateMasks')[0]!)
    const packing = subs[0]!.indexOf(`  setPipeline #${pipes.get('holds holdsBits')}`)
    expect(subs[0]!.slice(packing).find((s) => s.startsWith('  dispatchWorkgroups'))).toBe(`  dispatchWorkgroups ${W / 32} ${Math.ceil(H / 16)}`)
    // the cells stay on the card: no copy from their buffer, no grid written by the host
    const of = (size: number) => calls.find((x) => x.startsWith('createBuffer #') && x.split(' ')[2] === String(size))!.split(' ')[1]
    expect(calls.slice(at).filter((x) => x.startsWith(`copyBufferToBuffer ${of(MOST_HOLDS * 2 * CELLS * 4)} `) || x.startsWith(`writeBuffer ${of(MOST_HOLDS * 2 * 3 * 27 * 48 * 4)} `))).toEqual([])
    expect(c.stats.proofs).toBe(1)
    // the tag holdsBits writes is the one the output's mask pass reads
    const entries = params.at(-1)!
    const tags = Array.from({ length: entries.length / 64 }, (_, k) => entries.subarray(64 * k, 64 * k + 16))
    const stuck = tags.find((x) => x[10] !== 0 && x[10] !== 0xffffffff && x[0] === 0 && x[1] === H && x[5] === 1)!
    // a proof's entry (evidence.wgsl U): five floats, then y0, rows, slot, back, front, side, at (holdsBits: the tag)
    const plane = tags.filter((x) => x[6] === H && x[10] === 3 && x[11] === stuck[10])
    expect(stuck[10]).toBeGreaterThan(0)
    expect(plane.length).toBeGreaterThan(0)
    for (const side of [0, 1]) {
      const marked = tags.filter((x) => x[6] === H && x[8]! > 0 && x[10] === side && x[7] === 4 * stuck[10]! + 2 * side)
      expect(marked).toHaveLength(2)
      const neighbour = side === 0 ? 4 : 6
      expect(marked.map((w) => w[11])).toEqual([5 | (neighbour << 8), 5 | (neighbour << 8)])
    }
    expect(c.plane).toEqual({ n: 5, tag: stuck[10] })
  })

  it.for(['noise', 'base', 'lead'])('rebuilds the stationary pixel mask after a change of %s', async (change) => {
    const { c, words } = await card(32, undefined, measured())
    const shot = { ...SHOT, tracks: [SHOT.tracks[0]!, SHOT.tracks[0]!] }
    const job = carrying(5)
    const plan = { ...job.plan, samples: [job.plan.samples[0]!, job.plan.samples[0]!] }
    const first = { ...job, plan, shot }
    const next = { ...first, tau: change === 'noise' ? 0.02 : first.tau, base: change === 'base' ? 1 : 0,
      plan: { ...plan, leadTrack: change === 'lead' ? 1 : 0 } }
    for (const input of [first, next]) {
      fill(words, [input === first || change !== 'lead'])
      fillHold(words, 0)
      await c.batch([input])
    }
    expect(c.stats.proofs).toBe(2)
    await expect(c.batch([first, next])).rejects.toThrow('one lead, base and noise level')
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
    const id = '#' + (c.mask as unknown as { id: number }).id
    const sent = () => calls.filter((x) => x === `clearBuffer ${id} 0 -`).length
    expect(sent()).toBe(1)
    expect(calls.some((x) => x.startsWith(`writeBuffer ${id} `))).toBe(false)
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
    // The proof samples the texture directly. The output mask holds both neighbours.
    expect(Object.keys(p).sort()).toEqual(['cells', 'grid', 'plan'])
    expect([p.cells, p.grid]).toEqual([MOST_HOLDS * 2 * 2 * 3 * 27 * 48 * 4, MOST_HOLDS * 2 * 3 * 27 * 48 * 4])
    expect(c.bytes - fixed - wordsOf(1) * 4).toBe(Object.values(p).reduce((s, x) => s + x, 0))
    const live = made.filter((m) => !m.destroyed).length
    c.destroy()
    expect(made.filter((m) => !m.destroyed).length).toBe(live - 6 - 3)
  })
})

// (slice 6, step 8b) the card's bytes from the sizes alone, before anything is made (src/gate/attempt.ts
// `attemptBytes` asks the analyst for room with them): equal to what the card holds once it has made each buffer
describe('(step 8b) the card\'s bytes from the sizes alone', () => {
  it('with no batch yet: every buffer but the follows\'; after a batch of one moving track and of two', async () => {
    const { c, words } = await card()
    expect(c.bytes).toBe(cardBytes({ timestamps: true, moving: 1, drags: false }) - wordsOf(1) * 4)
    fill(words, [true])
    await c.batch([job(translation(5))])
    expect(c.bytes).toBe(cardBytes({ timestamps: true, moving: 1, drags: false }))
    // (a still lead moves nothing: one word set still)
    expect(cardBytes({ timestamps: true, moving: 0, drags: false })).toBe(c.bytes)
    const two: Shot = { tracks: [SHOT.tracks[0]!, { ...SHOT.tracks[0]!, model: 'similarity', matrices: Float64Array.from({ length: 108 }, (_, i) => [1 + 0.01 * Math.floor(i / 9), 0, -3, 0, 1 + 0.01 * Math.floor(i / 9), -1, 0, 0, 1][i % 9]!) }], count: 12 }
    fill(words, [true])
    await c.batch([{ ...job(translation(5)), shot: two }])
    expect(c.bytes).toBe(cardBytes({ timestamps: true, moving: 2, drags: false }))
  })

  it('the drags\' buffers (an attempt\'s card), and a device with no timestamps', async () => {
    const { c } = await card(32, undefined, undefined, true)
    expect(c.bytes).toBe(cardBytes({ timestamps: true, moving: 1 }) - wordsOf(1) * 4)
    const r = recorder({ timestamps: false })
    const e = await engine(r.g, 'reference', new Float32Array(65536))
    const plain = await gateOn(r.g, e)
    expect(plain.bytes).toBe(cardBytes({ timestamps: false, moving: 1 }) - wordsOf(1) * 4)
  })

  it('with a proof: the reference\'s frames, then a tab engine\'s (its own table)', async () => {
    const { c, words } = await card(32, undefined, measured())
    fill(words, [true])
    fillHold(words, 0)
    await c.batch([carrying(5)])
    expect(c.bytes).toBe(cardBytes({ timestamps: true, moving: 1, proof: { tab: false, others: 0 }, drags: false }))
    const r = recorder({ timestamps: true, rate: () => 1 })
    const buffers: { size: number, getMappedRange: () => ArrayBuffer }[] = []
    const create = r.device.createBuffer
    ;(r.device as unknown as { createBuffer: (d: GPUBufferDescriptor) => unknown }).createBuffer = (d) => {
      const b = create(d)
      buffers.push(b as unknown as typeof buffers[number])
      return b
    }
    const e = await engine(r.g, 'tab')
    for (let n = 0; n < 12; n++) e.put(n, new Uint8Array(32))
    const before = buffers.length
    const t = await gateOn(r.g, e, { costs: measured(), drags: false, repair: { row: [0.299, 0.587, 0.114], offsets: [0, 0, 0] } })
    const tw = new Uint32Array(buffers.slice(before).find((b) => b.size === RESULTS * 4)!.getMappedRange())
    fill(tw, [true])
    fillHold(tw, 0)
    await t.batch([carrying(5)])
    expect(t.stats.proofs).toBe(1)
    expect(Object.keys(t.proofBytes).sort()).toEqual(['cells', 'grid', 'plan', 'table'])
    expect(t.bytes).toBe(cardBytes({ timestamps: true, moving: 1, proof: { tab: true, others: 0 }, drags: false }))
    // a proof's records grow with the other moving tracks
    expect(cardBytes({ timestamps: true, moving: 3, proof: { tab: true, others: 2 } }) - cardBytes({ timestamps: true, moving: 3, proof: { tab: true, others: 0 } })).toBeGreaterThan(0)
  })
})
