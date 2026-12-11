import { describe, expect, it } from 'vite-plus/test'

import type { Costs, Unit } from '../../src/gate/card.ts'

import { batchOf, BOXED, COUNT, countsOf, DONE, gateOn, learn, MASK, MOST, MOST_OUTPUTS, nextSubmit, ownOf, packs, RECENT, RESULT_WORDS, spanOf, unitsOf, windowMost } from '../../src/gate/card.ts'
import { meanOf } from '../../src/gate/order.ts'
import { AIM, CAP, FIRST } from '../../src/gate/submits.ts'
import { H, W } from '../../src/host.ts'
import { STEP } from '../../src/pace.ts'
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
  it('bad, ghost, apart, stuck, torn, carried: six bits of their own; bad and ghost boxed', () => {
    expect(Object.values(MASK)).toEqual([0, 1, 2, 3, 4, 5])
    expect(BOXED).toBe(3)
  })

  it('the results: counts, maxima and the rows each pass covered do not overlap', () => {
    expect(COUNT + 8).toBeLessThanOrEqual(MOST)
    expect(MOST + 8).toBeLessThanOrEqual(DONE)
    expect(DONE + 3).toBeLessThanOrEqual(RESULT_WORDS)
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
      const words = Uint32Array.from({ length: w * h }, () => (random() < p ? 1 : 0) | (random() < p ? 2 : 0) | 0xfc)
      const most = cardMost(words, w, h)
      expect(most[MASK.bad]).toBe(windowMost(Uint8Array.from(words, (v) => v & 1), w, h))
      expect(most[MASK.ghost]).toBe(windowMost(Uint8Array.from(words, (v) => (v >>> 1) & 1), w, h))
      expect(most.slice(2)).toEqual([0, 0, 0, 0, 0, 0])
    }
  })
})

describe('the rows: shares by meanOf, and a row a later step must complete', () => {
  it('a share is the count\'s float32 mean; the blobs the window maxima', () => {
    const own = ownOf({ bad: 1234, ghost: 5, apart: 227057, badMost: 101, ghostMost: 3 })
    expect(own).toEqual({ 'made up': meanOf(1234, W * H), 'moved': meanOf(227057, W * H), 'blob': 101, 'ghost': meanOf(5, W * H), 'ghost blob': 3 })
  })

  it('this step\'s rows alone are not a row: every later row must be given, as a number', () => {
    const own = ownOf({ bad: 0, ghost: 0, apart: 9, badMost: 0, ghostMost: 0 })
    const later = { 'repetition': 0, 'stuck': 0, 'stuck blob': 0, 'torn blob': 0, 'carried blob': 0, 'border blob': 0, 'held back': 0, 'held back twice': 0 }
    expect(countsOf(own, later).moved).toBe(meanOf(9, W * H))
    expect(() => countsOf(own, {} as typeof later)).toThrow('the row has no repetition')
    expect(() => countsOf(own, { ...later, 'stuck blob': Number.NaN })).toThrow('no stuck blob')
  })
})

const room = { aim: AIM, slots: 32, cap: CAP }
const kinds = (n: number, prepare = (k: number) => k % 3 === 0) => unitsOf(Array.from({ length: n }, (_, k) => ({ kind: 'pan' as const, prepare: prepare(k) })))
// a 5090-like card: a pan 0.9 ms, a prepare 0.1, each gate pass under a step a whole frame
const fast = (): Costs => ({ prepare: { rows: 1, ms: 0.1 }, pan: { rows: 1, ms: 0.9 }, zoom: { rows: 1, ms: 1.5 }, still: { rows: 1, ms: 0.3 }, masks: { rows: H, ms: 0 }, rows: { rows: H, ms: 0 }, windows: { rows: H, ms: 0 } })
// the integrated GPU's kind: a whole masks pass of 3 ms
const slow = (): Costs => ({ prepare: { rows: 1, ms: 2 }, pan: { rows: 1, ms: 12 }, masks: { rows: H, ms: 3 }, rows: { rows: H, ms: 1.5 }, windows: { rows: H, ms: 1.5 } })

describe('the batch planner', () => {
  it('an output\'s units: its frame prepared when it changes, its engine job, the three passes of H rows', () => {
    expect(kinds(2).map((u: Unit) => [u.kind, u.output, u.rows, u.job])).toEqual([
      ['prepare', 0, 1, true], ['pan', 0, 1, true], ['masks', 0, H, false], ['rows', 0, H, false], ['windows', 0, H, false],
      ['pan', 1, 1, true], ['masks', 1, H, false], ['rows', 1, H, false], ['windows', 1, H, false],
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
    expect(spanOf(kinds(1)[2]!, FIRST, costs, AIM)).toBe(H - FIRST)
    learn(costs, 'masks', H - FIRST, 0.066)
    expect([costs.masks!.rows, costs.masks!.ms]).toEqual([H - FIRST, 0.066])
  })

  it('a fast card: whole outputs in one submit up to the aim, one read', () => {
    const units = kinds(60)
    const per = (k: number) => (k % 3 === 0 ? 0.1 + STEP : 0) + 0.9 + STEP + 3 * STEP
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
    expect(batchOf(units, tiny, { ...room, cap: 20 })).toBe(5)
    expect(batchOf(units, tiny, { aim: 1000, slots: 1000, cap: 1000 })).toBe(MOST_OUTPUTS)
  })

  it('a card that does not pack (a whole masks pass over PACK_UNIT): one output a batch, one piece a submit', () => {
    const units = kinds(4)
    expect(packs(slow())).toBe(false)
    expect(batchOf(units, slow(), room)).toBe(1)
    let at = { unit: 0, y0: 0 }, submits = 0
    while (at.unit < 5) {
      const s = nextSubmit(units, at, slow(), room)
      expect(s.pieces).toHaveLength(1)
      at = s.next
      submits++
    }
    expect(submits).toBe(5)
  })

  it('a pass over the aim is cut in bands that each fit it', () => {
    const costs: Costs = { ...slow(), masks: { rows: H, ms: 70 } }
    const per = (70 + STEP) / H
    const s = nextSubmit(kinds(1), { unit: 2, y0: 0 }, costs, room)
    expect(s.pieces[0]!.rows).toBe(Math.floor(AIM / per))
    expect(s.pieces[0]!.est).toBeLessThanOrEqual(AIM)
  })

  it('an engine job over the aim goes alone, even on a card that packs', () => {
    const costs: Costs = { ...fast(), zoom: { rows: 1, ms: 45 } }
    const units = unitsOf([{ kind: 'pan', prepare: true }, { kind: 'zoom', prepare: false }, { kind: 'pan', prepare: false }])
    expect(batchOf(units, costs, room)).toBe(1)
    const s = nextSubmit(units, { unit: 5, y0: 0 }, costs, room)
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

  it('the reading kept: the larger piece, the slowest of the last RECENT of one size, a smaller piece not', () => {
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
    const s = nextSubmit(units, { unit: 0, y0: 0 }, fast(), banded)
    // 1,080 rows: 83 bands of 13 and one of 1, each pass; with the prepare and the pan 254 pieces, within CAP
    const band = Array.from({ length: 84 }, (_, i) => [i * 13, i < 83 ? 13 : 1])
    for (const unit of [2, 3, 4]) expect(s.pieces.filter((p) => p.unit === unit).map((p) => [p.y0, p.rows])).toEqual(band)
    expect([s.pieces.length, s.next]).toEqual([254, { unit: 5, y0: 0 }])
    // without the bound the measured passes run whole
    expect(nextSubmit(units, { unit: 0, y0: 0 }, fast(), room).pieces.map((p) => p.rows)).toEqual([1, 1, H, H, H])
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
})

// a made-up card whose clock runs 1 ns a workgroup, the reference's frames in the store, the gate's results made up
const card = async (slots = 32, band?: number) => {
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
  const c = await gateOn(r.g, e, { band })
  const results = buffers.slice(before).find((b) => b.size === MOST_OUTPUTS * RESULT_WORDS * 4)!
  const words = new Uint32Array(results.getMappedRange())
  return { ...r, e, c, words }
}

describe('the card on a made-up device', () => {
  it('one layout for the gate\'s passes: 7 storage buffers, under WebGPU\'s 8', async () => {
    const { calls } = await card()
    const layouts = calls.filter((c) => c.startsWith('createBindGroupLayout'))
    const gate = JSON.parse(layouts.at(-1)!.replace(/^createBindGroupLayout #\d+ /, '')) as { buffer?: { type: string } }[]
    expect(gate.filter((x) => x.buffer && x.buffer.type !== 'uniform')).toHaveLength(7)
  })

  it('results that no pass wrote are refused, never read as zeros', async () => {
    const { c } = await card()
    await expect(c.batch([{ plan: translation(5), tau: 0.01 }])).rejects.toThrow('the masks of output 0 of the batch covered 0 rows of 1080')
  })

  it('a pass that covered part of the frame is refused', async () => {
    const { c, words } = await card()
    words.set([H, H, H - 16], DONE)
    await expect(c.batch([{ plan: translation(5), tau: 0.01 }])).rejects.toThrow('the windows of output 0 of the batch covered 1064 rows')
  })

  it('cold, an output goes piece by piece, each awaited; measured, a batch of whole outputs is one submit and one read', async () => {
    const { c, words, calls } = await card()
    for (let k = 0; k < MOST_OUTPUTS; k++) words.set([H, H, H], k * RESULT_WORDS + DONE)
    words.set([1234, 5, 9], COUNT)
    words.set([101, 3], MOST)
    const maps = () => calls.filter((x) => x.startsWith('mapAsync')).length
    const first = await c.batch([{ plan: translation(5), tau: 0.01 }, { plan: zoom(5), tau: 0.01 }])
    expect(first).toEqual([{ bad: 1234, ghost: 5, apart: 9, badMost: 101, ghostMost: 3 }])
    // the prepare, the pan, then each pass's first band of 64 rows and the rest of it
    expect(c.stats.submits).toBe(2 + 3 * 2)
    expect(maps()).toBe(8)
    const plans = [translation(5), zoom(5), still(6), translation(6), translation(5)]
    // the zoom and the still lead have no reading yet: each alone in a batch of its own
    expect(await c.batch(plans.map((plan) => ({ plan, tau: 0.01 })))).toHaveLength(1)
    await c.batch([{ plan: zoom(5), tau: 0.01 }])
    await c.batch([{ plan: still(6), tau: 0.01 }])
    const before = c.stats.submits, mapped = maps()
    expect(await c.batch(plans.map((plan) => ({ plan, tau: 0.01 })))).toHaveLength(5)
    expect(c.stats.submits - before).toBe(1)
    expect(maps() - mapped).toBe(1)
  })

  it('an engine of 8 slots: a batch writes 8 jobs at most before its submit', async () => {
    const { c, words } = await card(8)
    for (let k = 0; k < MOST_OUTPUTS; k++) words.set([H, H, H], k * RESULT_WORDS + DONE)
    await c.batch([{ plan: translation(5), tau: 0.01 }])
    const many = Array.from({ length: 12 }, (_, k) => ({ plan: translation(k % 2 ? 5 : 6), tau: 0.01 }))
    expect(await c.batch(many)).toHaveLength(4)
  })

  it('(the review of 89b8971, 2) a card of bands of 13 rows: each pass in 84 dispatches, every row covered once', async () => {
    const { c, words, calls } = await card(32, 13)
    for (let k = 0; k < MOST_OUTPUTS; k++) words.set([H, H, H], k * RESULT_WORDS + DONE)
    const at = calls.length
    await c.batch([{ plan: translation(5), tau: 0.01 }])
    expect(calls.slice(at).filter((x) => x.startsWith('  dispatchWorkgroups 120 1')).length).toBe(3 * 84)
    expect([c.stats.encoded.masks, c.stats.encoded.rows, c.stats.encoded.windows]).toEqual([84, 84, 84])
    await expect(card(32, 0)).rejects.toThrow('a band of 0 rows')
  })

  it('destroy frees the card\'s buffers, and a batch after it throws', async () => {
    const { c, made } = await card()
    const n = made.filter((m) => !m.destroyed).length
    c.destroy()
    expect(made.filter((m) => !m.destroyed).length).toBe(n - 5)
    await expect(c.batch([{ plan: translation(5), tau: 0.01 }])).rejects.toThrow('destroyed')
    expect(c.bytes).toBe(2 * W * H * 4 + MOST_OUTPUTS * RESULT_WORDS * 4 + CAP * 256 + 16 * CAP)
  })
})
