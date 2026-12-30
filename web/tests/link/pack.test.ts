import { describe, expect, it } from 'vite-plus/test'

import { flightOf, fullQuarter, packerOf, packOf } from '../../src/link/measure.ts'
import { STEP } from '../../src/pace.ts'

describe('the submits that share a wait', () => {
  const unit = (sum: number) => ({ n: 1, sum }), pack = (sum: number) => ({ n: 3, sum })
  it('prices each candidate once, including the first one refused', () => {
    const reads: number[] = []
    const cost = (i: number) => { reads.push(i); return [9, 0.25, 0.5, 0.5, 0.1][i]! }
    expect(packOf(cost, 1, 5, 1)).toEqual({ n: 2, sum: 0.75 })
    expect(reads.splice(0)).toEqual([1, 2, 3])
    expect(packOf(cost, 0, 5, 10)).toEqual({ n: 1, sum: 9 })
    expect(reads).toEqual([0])
    expect(packOf((i) => i ? NaN : 0.5, 0, 2, 1)).toEqual({ n: 1, sum: 0.5 })
  })

  it('adds the next estimate first when rounding can change the wait boundary', () => {
    const f = flightOf()
    const tiny = unit(2 ** -50)
    expect(f.fits([tiny, tiny], unit(12))).toBe(true)
    expect(f.fits([unit(12), tiny], tiny)).toBe(true)
    expect(f.fits([tiny, unit(12)], tiny)).toBe(false)
    f.landed([pack(4)], [0])
    const small = pack(2 ** -48)
    expect(f.fits([small, small], pack(48))).toBe(true)
    expect(f.fits([small, pack(48)], small)).toBe(false)
  })

  it('keeps the two prices separate as a mixed series lands', () => {
    const f = flightOf()
    f.landed([pack(2), unit(1), pack(Infinity), unit(Infinity)], [8 - STEP, 2 - STEP, 99, 99])
    expect(f.fits([unit(4)], pack(1))).toBe(true)
    expect(f.fits([unit(4)], pack(1.01))).toBe(false)
    f.landed([pack(2), unit(Infinity)], [0.1, 0])
    expect(f.fits([unit(5)], pack(1))).toBe(true)
    expect(f.fits([unit(5.01)], pack(1))).toBe(false)
  })

  it('lets the first pack and a submit without an estimate go alone', () => {
    const flight = flightOf()
    expect(flight.fits([], pack(0.1))).toBe(false)
    // what single units take says nothing of packs
    flight.landed([unit(4), unit(Infinity)], [1, 1])
    expect(flight.fits([unit(1)], pack(1))).toBe(false)
    flight.landed([pack(1), pack(Infinity)], [1, 1])
    expect(flight.fits([pack(1)], pack(1))).toBe(true)
    expect(flight.fits([pack(1)], unit(1))).toBe(true)
    expect(flight.fits([pack(1)], unit(Infinity))).toBe(false)
    expect(flight.fits([unit(Infinity)], pack(1))).toBe(false)
  })
  it('counts a single unit at its estimate from the first one on, and at more where the last ones took more', () => {
    const flight = flightOf()
    const fit = (ms: number) => flight.fits([unit(ms / 2)], unit(ms / 2))
    expect([fit(12), fit(12.1)]).toEqual([true, false])
    // short ones do not make room for another kind's long ones
    flight.landed([unit(5), unit(5)], [0.1, 0.1])
    expect([fit(12), fit(12.1)]).toEqual([true, false])
    flight.landed([unit(5), unit(5)], [10 - STEP, 0.1])
    expect([fit(6), fit(6.1)]).toEqual([true, false])
  })
  it('prices a submit at the worst of the last ones, or half of the price before, within 12 ms and 16 of them', () => {
    const flight = flightOf(Infinity)
    const most = () => [0.1, 0.2, 0.4, 0.8].find((price) => flight.fits([pack(5 / price)], pack(6.9 / price)) && !flight.fits([pack(5 / price)], pack(7.1 / price)))
    flight.landed([pack(10), pack(10), pack(10)], [1, 8 - STEP, 2])
    expect(most()).toBe(0.8)
    flight.landed([pack(10)], [1])
    expect(most()).toBe(0.4)
    flight.landed([pack(10)], [2 - STEP])
    expect(most()).toBe(0.2)
    // a step of the clock is part of what a submit took
    flight.landed([pack(1)], [0.8 - STEP])
    expect(most()).toBe(0.8)
    expect(flight.fits(Array(15).fill(pack(0.1)), pack(0.1))).toBe(true)
    expect(flight.fits(Array(16).fill(pack(0.1)), pack(0.1))).toBe(false)
  })
  it('holds packs to 48 ms by their estimates, however little the last ones took of theirs', () => {
    const flight = flightOf(), reads = flightOf(Infinity)
    for (const x of [flight, reads]) x.landed([pack(100)], [0.1])
    expect(flight.fits([pack(12), pack(12), pack(12)], pack(12))).toBe(true)
    expect(flight.fits([pack(12), pack(12), pack(12)], pack(12.1))).toBe(false)
    expect(flight.fits([], pack(48.1))).toBe(false)
    // another measure of their work has no such limit
    expect(reads.fits([pack(30), pack(30), pack(30)], pack(30))).toBe(true)
  })
})

// (wire3, the review of 5c6c457, 4) how much a submit of alignments packs
describe('the alignments\' packs', () => {
  it('uses only a full first quarter to predict another chunk and keeps the slowest, allowing a clock step', () => {
    expect(fullQuarter(undefined, 0, 0)).toBeUndefined()
    expect(fullQuarter(undefined, 32767, 0.1)).toBeUndefined()
    const fast = fullQuarter(undefined, 32768, 0)
    expect(fast).toBe(STEP)
    const slow = fullQuarter(fast, 74058, 5)
    expect(slow).toBe(5 + STEP)
    expect(fullQuarter(slow, 131071, 0.2)).toBe(slow)
    expect(fullQuarter(slow, 4096, 7)).toBe(slow)
    expect(packOf(() => slow!, 0, 8, 40).n).toBe(1)
  })
  const fast = (p: ReturnType<typeof packerOf>) => { for (let k = 0; k < 3; k++) p.seen(1, 0.2, true) }
  it('uses the current quarter and refreshes the middle price as lone readings wrap', () => {
    const p = packerOf()
    for (let i = 0; i < 64; i++) p.seen(1, i < 32 ? 0.75 : 0.125, true)
    expect(p.room()).toBe(1.5)
    expect(p.room(1)).toBe(2)
    expect(p.room()).toBe(1.5)
    p.seen(1, 0.125, true)
    expect(p.room()).toBe(0.25)
  })

  it('shares a wait only for individually submitted quarters within the time budget', () => {
    const p = packerOf()
    expect(p.canShareWait(0.2)).toBe(false)
    expect(p.canShareWait(1)).toBe(false)
    expect(p.canShareWait(1.01)).toBe(true)
    expect(p.canShareWait(3)).toBe(true)
    expect(p.canShareWait(3.01)).toBe(false)
    expect(p.canShareWait(Infinity)).toBe(false)
    expect(p.alone()).toBe(false)
    fast(p)
    expect(p.canShareWait(0.2)).toBe(false)
    expect(p.alone()).toBe(false)
    p.seen(1, 2, true)
    p.seen(1, 2, true)
    expect(p.canShareWait(0.2)).toBe(true)
    expect(p.alone()).toBe(true)
    p.seen(1, 81, false)
    expect(p.canShareWait(2)).toBe(false)
    expect(p.alone()).toBe(true)
    p.nextShot()
    expect(p.canShareWait(2)).toBe(true)
  })

  it('packs once three lone quarters are timed, and one slow lone quarter does not unpack the shot', () => {
    const p = packerOf(40, 1)
    p.seen(1, 0.2, true)
    p.seen(1, 0.2, true)
    expect(p.packs()).toBe(false)
    p.seen(1, 0.2, true)
    expect(p.packs()).toBe(true)
    p.seen(1, 5, true)
    expect(p.packs()).toBe(true)
    expect(p.room()).toBeGreaterThan(0)
  })
  it('a card two of whose lone quarters, and a quarter of them, read over 1 ms packs no more', () => {
    const p = packerOf(40, 1)
    for (const ms of [0.5, 0.4, 0.6, 5]) p.seen(1, ms, true)
    expect(p.packs()).toBe(true)
    p.seen(1, 7, true)
    expect(p.packs()).toBe(false)
    // two slow among many fast: it packs
    const q = packerOf(40, 1)
    for (let k = 0; k < 10; k++) q.seen(1, 0.2, true)
    q.seen(1, 5, true)
    q.seen(1, 6, true)
    expect(q.packs()).toBe(true)
  })
  it('quarters read as 0 ms (under the clock\'s step) pack all the same', () => {
    const p = packerOf(40, 1)
    for (let k = 0; k < 3; k++) p.seen(1, 0, true)
    expect(p.room()).toBe(2 * STEP)
    expect(packOf(() => 2 * STEP, 0, 4, p.room(2 * STEP)).n).toBe(2)
    expect(p.room(1.1)).toBe(2 * STEP)
    expect(p.room(Infinity)).toBe(2 * STEP)
  })
  it('a pack over its estimate does not grow the next one: a pack is at most twice the estimate of one that kept to it', () => {
    const p = packerOf(40, 1)
    fast(p)
    p.seen(2, 9.4, false, 1.3)
    expect(p.packs()).toBe(true)
    expect(p.room()).toBeCloseTo(0.4, 12)
  })
  it('a pack grows from packs that kept to their estimates: twice the median lone quarter, then twice each, to the aim', () => {
    const p = packerOf(40, 1)
    fast(p)
    expect(p.room()).toBeCloseTo(0.4, 12)
    p.seen(2, 0.9, false, 0.4)
    expect(p.room()).toBeCloseTo(0.8, 12)
    // over 1.5 times its estimate and 1 ms: not grown from
    p.seen(4, 2.5, false, 0.8)
    expect(p.room()).toBeCloseTo(0.8, 12)
    p.seen(4, 30, false, 30)
    expect(p.room()).toBe(40)
  })
  it('a submit over twice the aim ends packing', () => {
    const p = packerOf(40, 1)
    fast(p)
    p.seen(2, 81, false)
    expect(p.packs()).toBe(false)
    expect(p.room()).toBe(0)
    p.nextShot()
    expect(p.packs()).toBe(true)
    expect(p.room()).toBeCloseTo(0.4, 12)
  })
  it('keeps the slow readings across many shots and restarts growth after a stall', () => {
    const p = packerOf()
    fast(p)
    p.seen(2, 9, false, 10)
    expect(p.room()).toBe(20)
    p.seen(3, 81, false, 16)
    p.nextShot()
    expect(p.room()).toBeCloseTo(0.4, 12)
    for (let k = 0; k < 100; k++) {
      for (const ms of [5, 7, 9, 0.2]) p.seen(1, ms, true)
      p.nextShot()
      expect(p.room()).toBe(0)
    }
    for (let k = 0; k < 100; k++) p.seen(1, 0.1, true)
    expect(p.packs()).toBe(false)
  })
  it('4,104 units of 0.2 ms, one slow reading among the first: a few dozen submits, none over the aim', () => {
    const p = packerOf(40, 1)
    let u0 = 0, submits = 0, longest = 0
    while (u0 < 4104) {
      const { n, sum } = packOf(() => 0.2, u0, 4104, p.room())
      const ms = submits === 1 ? 5 : sum
      p.seen(n, ms, n === 1, sum)
      longest = Math.max(longest, sum)
      u0 += n
      submits++
    }
    expect(submits).toBeLessThan(60)
    expect(longest).toBeLessThanOrEqual(40)
  })
  it('a unit estimated over 1 ms goes alone, and none joins a pack (the integrated GPU\'s quarters of 5 to 9 ms)', () => {
    expect(packOf(() => 7, 0, 5, 40)).toEqual({ n: 1, sum: 7 })
    expect(packOf((u) => [0.5, 7, 0.5][u]!, 0, 3, 40)).toEqual({ n: 1, sum: 0.5 })
    expect(packOf((u) => [0.5, 0.5, 7][u]!, 0, 3, 40)).toEqual({ n: 2, sum: 1 })
  })
  it('a unit estimated over the room goes alone; units not yet measured go alone', () => {
    expect(packOf((u) => [50, 1][u]!, 0, 2, 40)).toEqual({ n: 1, sum: 50 })
    expect(packOf(() => Infinity, 0, 3, 40)).toEqual({ n: 1, sum: Infinity })
    expect(packOf(() => 0.9, 0, 50, 4)).toEqual({ n: 4, sum: 3.6 })
  })
})
