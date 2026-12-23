/// <reference types="node" />
import type { Browser, Page } from 'playwright'
import type { cellMedians, colourStrips, frontCounts, lighting, motionContrast, nativeChannels, noiseRanks, shiftedLight, stillGraphic } from '../../harness/order.ts'

import { existsSync } from 'node:fs'
import { join } from 'node:path'
import { chromium } from 'playwright'
import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'

import { rig, writeResult } from '../rig.ts'
import { caseOf, GOLDEN, ORDER_CASES } from './order-golden.ts'

// The order of the modes on the card (src/gate/evidence.ts, src/wgsl/evidence.wgsl, src/gate/order.ts) against the
// reference's golden shots (web/tools/analysis.py order), on both adapters, at the equality of slice 5 (analysis1 spec
// 2.4, 2.5), fed the reference's frames and tracks: tau to the bit where its track's steps are translations; every
// sampled frame's front count within 200 pixels (0.01% of the frame); the share's side of 0.5% and the order with its
// reason the reference's, but on a shot whose share lies within 200 pixels' mean of the bound (named in the title, not
// held to a side). On the integrated GPU every submit is awaited and under 100 ms of its clock, and (speed-ev) none packs:
// every band its own submit and each call's reads one more, as before src/gate/submits.ts.
// (wire2) The naming width is what the counts' bound allows a share to move: each sampled frame's mean within 200 / N,
// so their median too. The case's `near` (the spec's 0.05%, 1,037 pixels) named 24 of the 40 golden shots, while the
// card's shares lie within 4 pixels' mean (1.9e-6) of the reference's on every case: this width names 5.

const nearOf = (share: number, size: [number, number]) => Math.abs(share - 0.005) <= 200 / (size[0] * size[1])
const titled = ORDER_CASES.map((name) => {
  const c = caseOf(name)
  return [name, nearOf(c.share, c.size) ? `NEAR the bound (share ${(100 * c.share).toFixed(4)}%): not held to a side` : `share ${(100 * c.share).toFixed(4)}%, held to its side`] as const
})

// (slice 5, 3) the golden shots that are also golden shots of the tracks (link3's, $CADENCE_GOLDEN/link/<name>): the
// order again with the tab's own tracks of the reference's luma (link1's chains, link3's tracks on the card): the same
// order but on a shot named near the bound
const OWN = titled.filter(([name]) => existsSync(join(GOLDEN, 'link', name, 'luma.f32')))

// (the lead's budget of 2026-12-06) every case on the 5090 (41: 51 s); on the integrated GPU a named subset (63 s; all
// with CADENCE_ORDER_ALL=1): two held shots nearest the bound (1881-25646, 1878-359), tau over its floor on
// translations (1881-25359, 1880-19455, 1882-1445), a moving other track (1881-16231, 1879-6085: 24 sampled frames),
// similarity steps (1879-1927, 1878-21991) and shot 492 (1877-30038); the tab's own tracks on 1877-27404 only
const ALL = process.env.CADENCE_ORDER_ALL === '1'
const SLOW = ['1881-25646', '1878-359', '1881-25359', '1880-19455', '1882-1445', '1881-16231', '1879-6085', '1879-1927', '1878-21991', '1877-30038']
const SLOW_OWN = ['1877-27404']
const on = (power: string, cases: readonly (readonly [string, string])[], slow: string[]) => (ALL || power === 'default' ? cases : cases.filter(([n]) => slow.includes(n)))

let browser: Browser, page: Page
beforeAll(async () => {
  const { cdp, url } = rig()
  browser = await chromium.connectOverCDP(cdp, { timeout: 20_000 })
  page = await (browser.contexts()[0] ?? await browser.newContext()).newPage()
  await page.goto(`${url}/harness/order.html`, { timeout: 30_000 })
  await page.waitForFunction(() => 'order' in window, undefined, { timeout: 30_000 })
})
afterAll(async () => { await page?.close(); await browser?.close() })

it.for(['default', 'low-power'] as const)('native RGB channels match the full table on %s', async (power) => {
  const result = await page.evaluate((p) => (window.order.nativeChannels as typeof nativeChannels)(p), power)
  expect(result).toEqual({ errors: [0, 0], uncaptured: [] })
})

it.for(['default', 'low-power'] as const)('all 16 front counts stay independent through 256 and a partial group on %s', async (power) => {
  const r = await page.evaluate((p) => (window.order.frontCounts as typeof frontCounts)(p), power)
  expect(r.uncaptured).toEqual([])
  expect(r.counts).toEqual([
    192, 96, 96, 48, 32, 64, 32, 64, ...Array(8).fill(128),
    ...Array(12).fill(256), 0, 0, 256, 256,
    272, 0, 0, 0, ...Array(12).fill(272),
  ])
})

it.for(['default', 'low-power'] as const)('counts inside and off even when the centre colours cannot decide on %s', async (power) => {
  const r = await page.evaluate((p) => (window.order.motionContrast as typeof motionContrast)(p), power)
  expect(r.uncaptured).toEqual([])
  const undecided = { inside: (1920 - 16) * 1080, proven: 0, follows: 0, off: 0 }
  expect(r.result).toEqual([
    undecided,
    { ...undecided, proven: 16 * 1080 },
    { ...undecided, off: 960 * 1080 },
  ])
})

// the marked pixels on both sides of a bar's edge between two blocks, and the blocks near it
const BAR = 2 * 67 * 16, BESIDE = 4 * 68
it.for(['default', 'low-power'] as const)('counts what keeps its place over a moving picture at two samples on %s', async (power) => {
  // In-between pictures lie up to 0.4 of a step away, so 2.4 px a frame carry nothing by a whole pixel, and the three
  // samples are too few for half a one.
  const r = await page.evaluate((p) => (window.order.stillGraphic as typeof stillGraphic)(p, [16, 2.4, 2.6]), power)
  expect(r.uncaptured).toEqual([])
  expect(r.results.slice(0, 2)).toEqual([[0, 24 * 28 + BAR, 24 * 9 + BESIDE], [0, 0, 0]])
  expect(r.results[2]![1]).toBeGreaterThan(0)
})

it.for(['default', 'low-power'] as const)('counts it at the only sample of a shot too short for two on %s', async (power) => {
  const r = await page.evaluate((p) => (window.order.stillGraphic as typeof stillGraphic)(p, [16], [[2, 3, 4]]), power)
  expect(r).toEqual({ results: [[0, 25 * 28 + BAR, 25 * 9 + BESIDE]], row: [20], uncaptured: [] })
})

it.for(['default', 'low-power'] as const)('keeps nothing in place that stands still at less than half of the samples, or at one, on %s', async (power) => {
  // Everything is gone after frame 13, so four of the six samples find nothing.
  const [few, one] = await page.evaluate(async (p) => {
    const run = window.order.stillGraphic as typeof stillGraphic
    return [await run(p, [16], [[2, 6, 14, 18, 22, 26]]), await run(p, [16], [[6]])] as const
  }, power)
  expect(few).toEqual({ results: [[0, 22 * 28 + BAR, 0]], row: [0], uncaptured: [] })
  expect(one).toEqual({ results: [[0, 25 * 28 + BAR, 0]], row: [0], uncaptured: [] })
})

it.for(['default', 'low-power'] as const)('counts two samples closer than three frames only for a fast camera on %s', async (power) => {
  // Nothing is left at frame 20. It makes a second sample, so one alone does not decide.
  const r = await page.evaluate((p) => (window.order.stillGraphic as typeof stillGraphic)(p, [7.4, 7.6], [[10, 12, 20]]), power)
  expect(r.uncaptured).toEqual([])
  expect(r.results[0]).toEqual([0, 0, 0])
  expect(r.results[1]![1]).toBeGreaterThan(0)
})

it.for(['default', 'low-power'] as const)('counts what is carried by half a pixel at four samples, not at three, on %s', async (power) => {
  const [four, three] = await page.evaluate(async (p) => {
    const run = window.order.stillGraphic as typeof stillGraphic
    return [await run(p, [1.2, 1.3], [[2, 5, 8, 11]]), await run(p, [1.3], [[2, 5, 8]])] as const
  }, power)
  expect([...four.uncaptured, ...three.uncaptured]).toEqual([])
  expect(four.results[0]).toEqual([0, 0, 0])
  expect(four.results[1]![1]).toBeGreaterThan(0)
  expect(three.results).toEqual([[0, 0, 0]])
})

it.for(['default', 'low-power'] as const)('keeps the whole of a graphic under a zoom, which carries one side of it by less than half a pixel, on %s', async (power) => {
  // The camera's step is 1.25 px at the column 567, left of which 8 of the row's 20 squares lie. The second zoom reaches
  // that nowhere, and finds no graphic.
  const [zoom, slow] = await page.evaluate(async (p) => {
    const run = window.order.stillGraphic as typeof stillGraphic
    return [await run(p, [0.4], [[2, 5, 8, 11]], 0.0015), await run(p, [0.4], [[2, 5, 8, 11]], 0.0004)] as const
  }, power)
  expect(zoom.row).toEqual([20])
  expect(slow).toEqual({ results: [[0, 0, 0]], row: [0], uncaptured: zoom.uncaptured })
  expect(zoom.uncaptured).toEqual([])
})

it.for(['default', 'low-power'] as const)('the stationary RGB test counts each changed pixel once on %s', async (power) => {
  const r = await page.evaluate((p) => (window.order.colourStrips as typeof colourStrips)(p), power)
  expect(r).toEqual({ low: [3240, 0], high: [2160, 0], uncaptured: [] })
})

it.for(['default', 'low-power'] as const)('exact cell medians, signed zeros, counts and stale pixel rejection on %s', async (power) => {
  const r = await page.evaluate((p) => (window.order.cellMedians as typeof cellMedians)(p), power)
  expect(r).toEqual({ errors: [], uncaptured: [] })
})

it.for(['default', 'low-power'] as const)('reads whole shifts and shares a fractional lead across three fronts on %s', async (power) => {
  const r = await page.evaluate((p) => (window.order.shiftedLight as typeof shiftedLight)(p), power)
  expect(r).toEqual({ errors: 0, sharedErrors: 0, length: 2 * 48 * 27 * 3, uncaptured: [] })
})

it.for(['default', 'low-power'] as const)('exact lighting grids with empty, 320-, 321- and 1600-pixel cells on %s', async (power) => {
  const r = await page.evaluate((p) => (window.order.lighting as typeof lighting)(p), power)
  expect(r.uncaptured).toEqual([])
  expect(r.host).toMatchObject({ errors: 0, reads: 2 })
  expect(r.device).toEqual({ errors: 0, reads: 1, counts: r.host.counts })
})

it.for(['default', 'low-power'] as const)('exact RGB noise ranks at crop, stride and percentile boundaries on %s', async (power) => {
  const r = await page.evaluate((p) => (window.order.noiseRanks as typeof noiseRanks)(p), power)
  expect(r.uncaptured).toEqual([])
  expect(r.host.lows).toEqual(r.expected)
  expect(r.device.lows).toEqual(r.expected)
  expect(r.device.tau).toBe(r.host.tau)
  expect(r.host.bytes).toBe(9_626_272)
  expect(r.device.bytes).toBe(128)
  expect(r.host.refused && r.device.refused).toBe(true)
})

const evaluate = async (power: string, name: string, own: boolean, stamps = true) => await page.evaluate(([p, n, o, t]) => (window as unknown as { order: { orderCase: (p: string, n: string, o: boolean, t: boolean) => Promise<unknown> } }).order.orderCase(p, n, o, t), [power, name, own, stamps] as const)

type Low = { inside: number, count: number, k: number, low: number, ref: { inside: number, count: number, k: number, low: number } }
type Result = {
  lead: [number | null, number | null], noise?: { pairs: [number[], number[]], lows: Low[], tau: [number, number], translation: boolean, steps: number[] },
  others: { counts: [number, number | null][], picks: [number[], number[]], apart: boolean, share: [number, number], sides: { exact: boolean, gridOff: number, gridLargest: number, inside: [number, number], proven: [number, number], follows: [number, number], off: [number, number] }[] }[],
  order: { mine: { order: string[], reason: string }, ref: { order: string[], reason: string }, share: number },
  cost: { longestGpu: number, reads: number, submits: number, timed: number, bands: number }, uncaptured: string[],
}

// (wire2, T6) the integrated GPU's subset names golden shots only: a name misspelt or gone would run nothing there
describe.skipIf(!ORDER_CASES.includes('1877-30038'))('the integrated GPU\'s subset', () => {
  it('names golden shots only', () => {
    expect(SLOW.filter((n) => !ORDER_CASES.includes(n))).toEqual([])
    if (OWN.length) expect(SLOW_OWN.filter((n) => !OWN.some(([o]) => o === n))).toEqual([])
  })
})

describe.skipIf(!ORDER_CASES.length).for(['default', 'low-power'] as const)('the order on %s', (power) => {
  it.for(on(power, titled, SLOW))('%s: %s', { timeout: 1_800_000 }, async ([name]) => {
    const r = await evaluate(power, name, false) as Result
    writeResult(`order-${name}-${power}.json`, r)
    expect(r.uncaptured).toEqual([])
    expect(r.lead[0]).toBe(r.lead[1])
    if (r.noise) {
      expect(r.noise.pairs[0]).toEqual(r.noise.pairs[1])
      // a translation's pixels inside, rank and percentile to the bit; another step's places are float32 (class 2): a
      // pixel at the edge may count or not
      for (const l of r.noise.lows) {
        if (r.noise.translation) {
          expect(l.inside).toBe(l.ref.inside)
          expect(l.k).toBe(l.ref.k)
          expect(l.low).toBe(l.ref.low)
        } else {
          expect(Math.abs(l.inside - l.ref.inside)).toBeLessThanOrEqual(200)
          // (wire2, T2) over the same pixels a percentile moves no more than the values it ranks: a class 2 warp moves a
          // value (at most 1) by a few float32 roundings, under 1e-6 (measured: 9.5e-8 at most on both adapters)
          if (l.inside === l.ref.inside) expect(Math.abs(l.low - l.ref.low)).toBeLessThanOrEqual(1e-6)
        }
      }
      if (r.noise.translation) expect(r.noise.tau[0]).toBe(r.noise.tau[1])
      // the median of the eight moves no more, 3.6 times that, the clip no more again
      else if (r.noise.lows.every((l) => l.inside === l.ref.inside)) expect(Math.abs(r.noise.tau[0] - r.noise.tau[1])).toBeLessThanOrEqual(3.6e-6)
    }
    for (const o of r.others) {
      expect(o.apart).toBe(true)
      expect(o.picks[0]).toEqual(o.picks[1])
      for (const [mine, ref] of o.counts) expect(Math.abs(mine - ref!)).toBeLessThanOrEqual(200)
      // each neighbour's pixels inside, proven, following the back and over OFF (the redrawn shares' input) within 200
      // of the tool's, and the lighting's grid the reference's cells exactly where both steps are translations
      for (const s of o.sides) {
        for (const k of ['inside', 'proven', 'follows', 'off'] as const) expect(Math.abs(s[k][0] - s[k][1])).toBeLessThanOrEqual(200)
        if (s.exact) expect(s.gridOff).toBe(0)
      }
    }
    // the order (and so the share's side) held, the fronts counted with the card's own tau (wire2, T2: the chain the
    // analyst runs); the reason's two decimals of a percent are reported, not held
    if (!nearOf(r.order.share, caseOf(name).size)) expect(r.order.mine.order).toEqual(r.order.ref.order)
    if (power === 'low-power') {
      expect(r.cost.longestGpu).toBeLessThan(100)
      // the reads ride in a measured submit
      expect(r.cost.timed).toBe(r.cost.submits)
      expect(r.cost.bands).toBe(r.cost.timed)
    }
  })

  // (wire2, H4) every band sized by its measured time on any card: without timestamp-query by the wall of its awaited
  // submit; the counts the same
  it.skipIf(!ORDER_CASES.includes('1878-21991'))('1878-21991 timed by the wall (no timestamps): every band measured, the same counts', { timeout: 600_000 }, async () => {
    const r = await evaluate(power, '1878-21991', false, false) as Result
    writeResult(`order-wall-1878-21991-${power}.json`, r)
    expect(r.uncaptured).toEqual([])
    expect(r.cost.timed).toBeGreaterThan(0)
    expect(r.cost.timed).toBe(r.cost.submits - r.cost.reads)
    for (const o of r.others) for (const [mine, ref] of o.counts) expect(Math.abs(mine - ref!)).toBeLessThanOrEqual(200)
    expect(r.order.mine.order).toEqual(r.order.ref.order)
    if (power === 'low-power') expect(r.cost.longestGpu).toBeLessThan(100)
  })

  it.for(on(power, OWN, SLOW_OWN))('%s, the tab\'s own tracks: %s', { timeout: 1_800_000 }, async ([name]) => {
    const r = await evaluate(power, name, true) as Result & { others: { missing?: number[] }[] }
    writeResult(`order-own-${name}-${power}.json`, r)
    expect(r.uncaptured).toEqual([])
    for (const o of r.others) expect(o.missing).toBeUndefined()
    // (wire2, T4) named by the same 200 pixels' mean as the reference's tracks: the order held on every other shot
    if (!nearOf(r.order.share, caseOf(name).size)) expect(r.order.mine.order).toEqual(r.order.ref.order)
  })
})
