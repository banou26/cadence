import type { Counts, Output, Scores } from '../../src/gate/moved.ts'
import type { Order } from '../../src/gate/order.ts'

import { describe, expect, it } from 'vite-plus/test'

import { EXTRA_BAR, ORDER_BANDS } from '../../src/analyse/shadow.ts'
import { banded, extraAttempt, orderBanded } from '../../src/gate/bands.ts'
import { DRAGGED, gateOf, JUDGED, REFERENCE, WHOLE } from '../../src/gate/moved.ts'
import { IDENTITY } from '../../src/host.ts'
import { SLOW } from '../../src/gate/order.ts'

// The bands of the tab's own frames (src/gate/bands.ts): 0 is the reference to the bit; each band at its edge, with the
// reference's operator kept (a strict bound refuses past `bound - band`, an inclusive one at it); the tab's own words.

/** The doubles next to x */
const next = (x: number, by: 1 | -1) => {
  const v = new DataView(new ArrayBuffer(8))
  v.setFloat64(0, x)
  v.setBigInt64(0, v.getBigInt64(0) + BigInt(by))
  return v.getFloat64(0)
}
const zero: Counts = {
  'made up': 0, 'moved': 0.3, 'repetition': 0, 'blob': 0, 'ghost': 0, 'ghost blob': 0, 'stuck': 0, 'stuck blob': 0,
  'torn blob': 0, 'carried blob': 0, 'border blob': 0, 'held back': 0, 'held back twice': 0,
}
const out = (t: number, c: Partial<Counts> = {}, drag?: [number, number]): Output => ({ t, drag, counts: { ...zero, ...c } })
const decide = (outputs: Output[], rules = banded({})) => {
  const g = gateOf(100, rules)
  g.feed(outputs)
  return g.end()
}
const scores: Scores = {
  'made up': 0, 'moved': 0.3, 'dragged': 0, 'judged': 0, 'blob': 0, 'stuck blob': 0, 'torn blob': 0, 'torn twice': 0,
  'carried blob': 0, 'carried lasting': 0, 'border blob': 0,
}

describe('the gate with bands', () => {
  it('bands of 0 are the reference: the same stop, verdict and words', () => {
    const cases: Output[][] = [
      [out(0.4, { blob: 100 })], [out(0.4, { blob: 101 }), out(0.8, { 'stuck blob': 300 })],
      [out(0.5, { 'torn blob': 30 }), out(1.5, { 'torn blob': 17 })], [out(0.4, { 'carried blob': 60 }), out(1.6, { 'carried blob': 51 })],
      [out(0.4, {}, [5, 50])], [out(0.4, {}, [6, 50])], [out(0.4, { 'made up': 0.01 })], [out(0.4, { 'made up': 0.0100001 })],
      [out(0.4, { moved: 0.005 })], [out(0.4, { moved: 0.0049999 })], [out(0.4, { 'border blob': 17 })],
    ]
    for (const c of cases) {
      const a = decide(c, REFERENCE), b = decide(c, banded({ blob: 0, dragged: 0 }))
      expect([b.stop, b.verdict, b.lines]).toEqual([a.stop, a.verdict, a.lines])
    }
  })
  it('a patch band: past `bound - band` stops and refuses in the tab\'s words, the bound itself in the reference\'s', () => {
    const bands = { 'blob': 2, 'stuck blob': 3, 'torn blob': 4, 'torn twice': 2, 'carried lasting': 5, 'border blob': 1 }
    const at = (c: Partial<Counts>) => decide([out(0.4, c)], banded(bands))
    expect(at({ blob: 98 }).verdict).toBe('moved')
    expect(at({ blob: 99 })).toMatchObject({ stop: 0, why: 'refused: within 2 of 100: a patch of 99 made up pixels in a 15 px window, over 100' })
    expect(at({ blob: 101 }).why).toBe('refused: a patch of 101 made up pixels in a 15 px window, over 100')
    expect(at({ 'stuck blob': 97 }).verdict).toBe('moved')
    expect(at({ 'stuck blob': 98 }).why).toMatch(/^refused: within 3 of 100: a patch of 98 pixels held/)
    expect(at({ 'torn blob': 60 }).verdict).toBe('moved')
    expect(at({ 'torn blob': 61 }).why).toMatch(/^refused: within 4 of 64: a tear of 61 .* of one output, over 64$/)
    expect(at({ 'border blob': 15 }).verdict).toBe('moved')
    expect(at({ 'border blob': 16 }).why).toMatch(/^refused: within 1 of 16: a moving picture torn/)
    const twice = (v: number) => decide([out(0.5, { 'torn blob': 30 }), out(1.5, { 'torn blob': v })], banded(bands))
    expect(twice(14).verdict).toBe('moved')
    expect(twice(15)).toMatchObject({ stop: 1, why: expect.stringMatching(/^refused: within 2 of 16: a tear of 15 .* two outputs/) })
    const lasting = (v: number) => decide([out(0.4, { 'carried blob': 60 }), out(1.6, { 'carried blob': v })], banded(bands))
    expect(lasting(45).verdict).toBe('moved')
    expect(lasting(46).why).toMatch(/^refused: within 5 of 50: a drawing of 46 pixels/)
  })
  it("a stop only a band made refuses in the band's words, never the reference's of the rows it cut short", () => {
    // the reference keeps all eleven rows and converts (made up 0.18%, dragged 10 of 550); the tab stops at the first,
    // whose made up share and dragged motions alone cross WHOLE and DRAGGED
    const rest = Array.from({ length: 10 }, (_, i) => out(0.8 + 0.4 * i, {}, [0, 50]))
    const made = [out(0.4, { 'stuck blob': 97, 'made up': 0.02 }), ...rest]
    const dragged = [out(0.4, { 'stuck blob': 97 }, [10, 50]), ...rest]
    const stuck = 'refused: within 5 of 100: a patch of 97 pixels held in place though the frames show them moving, in a 15 px window, over 100'
    for (const c of [made, dragged]) {
      expect(decide(c, REFERENCE).verdict).toBe('moved')
      expect(decide(c, banded({ 'stuck blob': 5 }))).toMatchObject({ stop: 0, why: stuck })
    }
  })
  it('dragged: judged at `JUDGED - band` refuses (>=), dragged at `DRAGGED - band` does not (>)', () => {
    const end = banded({ dragged: 0.01, judged: 2 }).end
    const s = (dragged: number, judged: number) => end({ ...scores, dragged, judged }, 10)
    expect(s(0.2, JUDGED - 2)).toBe('within 1% of 10% (judged within 2 of 50): 20.0% of the motions are taken back by the next frame, over 10%')
    expect(s(0.2, JUDGED - 3)).toBeUndefined()
    expect(s(DRAGGED - 0.01, JUDGED)).toBeUndefined()
    expect(s(next(DRAGGED - 0.01, 1), JUDGED)).toMatch(/^within 1% of 10%/)
    // the reference passes 10 of 100 (0.1 is not over 0.1); a band of 0.01 refuses it
    expect(decide([out(0.4, {}, [10, 100])], REFERENCE).verdict).toBe('moved')
    expect(decide([out(0.4, {}, [10, 100])], banded({ dragged: 0.01 })).why).toBe('refused: within 1% of 10% (judged within 0 of 50): 10.0% of the motions are taken back by the next frame, over 10%')
  })
  it('WHOLE: `made up` at `WHOLE - band` passes (>), past it refuses', () => {
    const end = banded({ 'made up': 0.002 }).end
    expect(end({ ...scores, 'made up': WHOLE - 0.002 }, 10)).toBeUndefined()
    expect(end({ ...scores, 'made up': next(WHOLE - 0.002, 1) }, 10)).toBe('within 0.2% of 1.0%: made up 0.80% of the frame, over 1.0%')
  })
  it('nothing to gain: `moved` at `IDENTITY + band` passes (<), under it refuses', () => {
    const end = banded({ moved: 0.001 }).end
    expect(end({ ...scores, moved: IDENTITY + 0.001 }, 1)).toBeUndefined()
    expect(end({ ...scores, moved: next(IDENTITY + 0.001, -1) }, 1)).toBe('within 0.1% of 0.5%: it changes 0.60% of the picture, under 0.5%: nothing to gain')
    expect(end({ ...scores, moved: 0 }, 0)).toBeUndefined()
  })
  it("the reference's words come first, then the bands in the reference's order", () => {
    const end = banded({ 'blob': 5, 'made up': 0.005 }).end
    // the tab's dragged crosses the bound itself: the reference's words, the blob outside its band
    expect(end({ ...scores, blob: 95, dragged: 0.5, judged: 50 }, 1)).toMatch(/^50\.0% of the motions/)
    // a blob inside its band stopped the rows there: their dragged share is not the attempt's, the band's words
    expect(end({ ...scores, blob: 99, dragged: 0.5, judged: 50 }, 1)).toMatch(/^within 5 of 100: a patch of 99/)
    expect(end({ ...scores, 'blob': 99, 'made up': 0.006 }, 1)).toMatch(/^within 5 of 100: a patch of 99/)
    expect(end({ ...scores, 'made up': 0.006 }, 1)).toMatch(/^within 0.5% of 1.0%: made up 0.60%/)
  })
})

describe("the order's bands", () => {
  const moved: Order = { order: ['moved', 'repeat'], reason: '0.30% of the frame holds still, under 0.5%: one moving image' }
  const fine = { fastest: 2, support: 0.2, share: 0.003 }
  it('only an explicit motion limit admits extra checks and never waives the other margins', () => {
    const b = { share: 0.002, slow: 0.1, support: 0.001 }
    expect(extraAttempt(fine, b)).toBe(false)
    expect(extraAttempt(fine, b, 0.003)).toBe(true)
    expect(extraAttempt({ ...fine, share: 0.002 }, b, 0.03)).toBe(false)
    expect(extraAttempt({ ...fine, share: 0.0218 }, b, 0.03)).toBe(true)
    expect(extraAttempt({ ...fine, share: 0.03 }, b, 0.03)).toBe(true)
    expect(extraAttempt({ ...fine, share: 0.030001 }, b, 0.03)).toBe(false)
    expect(extraAttempt({ ...fine, fastest: 0.59 }, b, 1)).toBe(false)
    expect(extraAttempt({ ...fine, support: 0.0059 }, b, 1)).toBe(false)
  })
  it('bands of 0 keep the order of the reference at its bounds; only a moved order is touched', () => {
    expect(orderBanded(moved, { fastest: SLOW, support: IDENTITY, share: next(IDENTITY, -1) })).toBe(moved)
    const off: Order = { order: ['repeat'], reason: 'no moving track was found' }
    expect(orderBanded(off, { fastest: 0, support: 0, share: 1 }, { share: 0.002, slow: 0.1, support: 0.001 })).toBe(off)
  })
  it('the share: at `IDENTITY - band` refuses (the reference moves under IDENTITY only)', () => {
    const b = { share: 0.002 }
    expect(orderBanded(moved, { ...fine, share: IDENTITY - 0.002 }, b)).toEqual({ order: ['repeat'], reason: 'within 0.2% of 0.5%: 0.30% of the frame holds still, under 0.5%: one moving image' })
    expect(orderBanded(moved, { ...fine, share: next(IDENTITY - 0.002, -1) }, b)).toBe(moved)
  })
  it("the share against live Auto's own limit", () => {
    expect(orderBanded(moved, { ...fine, share: next(0.03, -1) }, {}, 0.03)).toBe(moved)
    expect(orderBanded(moved, { ...fine, share: 0.029 }, { share: 0.002 }, 0.03).reason).toMatch(/^within 0.2% of 3.0%: /)
  })
  it('the fastest track: at `SLOW + band` goes on (<), under it refuses', () => {
    const b = { slow: 0.1 }
    expect(orderBanded(moved, { ...fine, fastest: SLOW + 0.1 }, b)).toBe(moved)
    expect(orderBanded(moved, { ...fine, fastest: next(SLOW + 0.1, -1) }, b).reason).toBe('within 0.1 px a frame of 0.5: nothing moves faster than 0.60 px a frame, under 0.5: nothing to gain (under a quarter of a pixel between two outputs)')
  })
  it("the lead's support: at `IDENTITY + band` goes on (<), under it refuses", () => {
    const b = { support: 0.001 }
    expect(orderBanded(moved, { ...fine, support: IDENTITY + 0.001 }, b)).toBe(moved)
    expect(orderBanded(moved, { ...fine, support: next(IDENTITY + 0.001, -1) }, b).reason).toBe('within 0.1% of 0.5%: no moving track carries 0.5% of the frame (at most 0.60%)')
  })
  // (bands1, 19 Dec 2026) Auto's margins (src/analyse/shadow.ts ORDER_BANDS) are 0: at the bounds themselves and just
  // inside the old margins, no order changes. The bar of an extra attempt (EXTRA_BAR) keeps the numbers of 12 Dec.
  it('Auto\'s margins are 0: no order changes, at the bounds or inside the old margins', () => {
    expect(ORDER_BANDS).toEqual({ share: 0, slow: 0, support: 0 })
    for (const v of [
      { fastest: SLOW, support: IDENTITY, share: next(IDENTITY, -1) },
      { ...fine, share: 0.0031 }, { ...fine, share: 0.0049 }, { ...fine, fastest: 0.51 }, { ...fine, support: 0.0052 },
    ]) expect(orderBanded(moved, v, ORDER_BANDS)).toBe(moved)
  })
  it('the bar of an extra attempt: fastest 0.6 px a frame, support 0.6%, share 0.3%', () => {
    expect(EXTRA_BAR).toEqual({ share: 0.002, slow: 0.1, support: 0.001 })
    const lead = { fastest: SLOW + 0.1, support: IDENTITY + 0.001, share: 0.0096 }
    expect(extraAttempt(lead, EXTRA_BAR, 1)).toBe(true)
    expect(extraAttempt({ ...lead, fastest: 0.55 }, EXTRA_BAR, 1)).toBe(false)
    expect(extraAttempt({ ...lead, support: 0.0055 }, EXTRA_BAR, 1)).toBe(false)
    expect(extraAttempt({ ...lead, share: IDENTITY - 0.002 }, EXTRA_BAR, 1)).toBe(true)
    expect(extraAttempt({ ...lead, share: next(IDENTITY - 0.002, -1) }, EXTRA_BAR, 1)).toBe(false)
  })
  it("in cli._order's order: speed, support, share", () => {
    const all = { fastest: SLOW, support: IDENTITY, share: IDENTITY - 0.001 }
    const b = { share: 0.002, slow: 0.1, support: 0.001 }
    expect(orderBanded(moved, all, b).reason).toMatch(/^within 0.1 px a frame of 0.5: nothing moves/)
    expect(orderBanded(moved, { ...all, fastest: 1 }, b).reason).toMatch(/^within 0.1% of 0.5%: no moving track/)
    expect(orderBanded(moved, { ...all, fastest: 1, support: 0.1 }, b).reason).toMatch(/^within 0.2% of 0.5%: 0.30% of the frame/)
  })
})
