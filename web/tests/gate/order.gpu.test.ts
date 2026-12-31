/// <reference types="node" />
import type { Browser, Page } from 'playwright'
import type { cellMedians, colourRange, colourStrips, frontCounts, gridMedians, lighting, motionContrast, nativeChannels, noiseMotion, noiseRanks, shiftedLight, stillGraphic } from '../../harness/order.ts'

import { existsSync } from 'node:fs'
import { join } from 'node:path'
import { chromium } from 'playwright'
import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'

import { onBoth, POWERS, rig, writeResult } from '../rig.ts'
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

it.for(POWERS)('native RGB channels match the full table on %s', async (power) => {
  const result = await page.evaluate((p) => (window.order.nativeChannels as typeof nativeChannels)(p), power)
  expect(result).toEqual({ errors: [0, 0], uncaptured: [] })
})

it.for(POWERS)('all 16 front counts stay independent through 256 and a partial group on %s', async (power) => {
  const r = await page.evaluate((p) => (window.order.frontCounts as typeof frontCounts)(p), power)
  expect(r.uncaptured).toEqual([])
  expect(r.counts).toEqual([
    192, 96, 96, 48, 32, 64, 32, 64, ...Array(8).fill(128),
    ...Array(12).fill(256), 0, 0, 256, 256,
    272, 0, 0, 0, ...Array(12).fill(272),
  ])
})

it.for(POWERS)('omits the eight offsets only strictly inside the colour bound on %s', async power => {
  const r = await page.evaluate(p => (window.order.colourRange as typeof colourRange)(p), power)
  expect(r).toEqual({ result: [1, 0, 1, 8, 0, 8, 0, 8], uncaptured: [] })
})

it.for(POWERS)('counts inside and off even when the centre colours cannot decide on %s', async (power) => {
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
// the ground above the line at the bottom that a step of 20 px brings behind the bar, and the bar's edge there
const HIDDEN = 18
// the 20 lines of one pixel: 16 of their 28 lie in one block, and 12 are too few for another
const LINES = 20 * 16
const still = (power: 'default' | 'low-power', ...runs: Parameters<typeof stillGraphic>[1]) =>
  page.evaluate(([p, r]) => (window.order.stillGraphic as typeof stillGraphic)(p, r), [power, runs] as const)

it.for(POWERS)('finds what keeps its place over a moving picture at two looks in a row on %s', async (power) => {
  // 20 squares that always stand, 20 faint ones, 20 red ones and 20 under a faint pattern, 4 for the first two looks, 6 that fade, 20
  // small ones and 20 lines of one pixel. Carried by 2 px a look, a square shows its two sides beyond the camera's step, 16 pixels, and
  // beside them 12 of the ground, 4 where it fades. A small one shows too little then, and by 1 px none shows anything.
  expect(await still(power, { step: 5 }, { step: 0.5 }, { step: 0.25 })).toEqual({ results: [
    { pixels: 90 * 28 + 20 * 14 + LINES + BAR + HIDDEN, lasting: 90 * 28 + 20 * 14 + LINES + BAR + HIDDEN, blocks: 130 * 9 + BESIDE, row: 20, batches: [3], early: 0 },
    { pixels: 84 * 28 + 6 * 20 + LINES + BAR, lasting: 84 * 28 + 6 * 20 + LINES + BAR, blocks: 110 * 9 + BESIDE, row: 20, batches: [3], early: 0 },
    { pixels: 0, lasting: 0, blocks: 0, row: 0, batches: [3], early: 0 },
  ], uncaptured: [] })
})

it.for(POWERS)('takes any mark at the only look of a short shot, and nothing without a look, on %s', async (power) => {
  // The line that the camera carries would be marked here if the step were taken the wrong way.
  expect(await still(power, { step: 5, looks: 1 }, { step: 5, looks: 0 })).toEqual({ results: [
    { pixels: 93 * 28 + 20 * 14 + LINES + BAR + HIDDEN, lasting: 93 * 28 + 20 * 14 + LINES + BAR + HIDDEN, blocks: 133 * 9 + BESIDE, row: 20, batches: [1], early: 0 },
    { pixels: 0, lasting: 0, blocks: 0, row: 0, batches: [], early: 0 },
  ], uncaptured: [] })
})

it.for(POWERS)('finds what stands for half a second, at the looks of two batches too, on %s', async (power) => {
  // Ten looks, 10 frames apart: also the 7 squares at three looks in a row, the 3 at four, and the 5 at the last of one batch and the
  // first of the next. 5 frames apart two looks cover 9 frames, which are too few but for the 2 squares at the start. Three cover 14, so
  // the 2 squares at the start last and the 7 later on do not, and four cover 19.
  expect(await still(power, { step: 5, looks: 10 }, { step: 5, looks: 10, every: 5 })).toEqual({ results: [
    { pixels: 105 * 28 + 20 * 14 + LINES + BAR + HIDDEN, lasting: 105 * 28 + 20 * 14 + LINES + BAR + HIDDEN, blocks: 145 * 9 + BESIDE, row: 20, batches: [8, 2], early: 0 },
    { pixels: 100 * 28 + 20 * 14 + LINES + BAR + HIDDEN, lasting: 91 * 28 + 20 * 14 + LINES + BAR + HIDDEN, blocks: 140 * 9 + BESIDE, row: 20, batches: [8, 2], early: 0 },
  ], uncaptured: [] })
})

it.for(POWERS)('finds under a zoom what it carries by over a pixel a look on %s', async (power) => {
  // 4 frames of 0.001 a pixel make 1.2 px at the column 300, left of which 4 of the row's 20 squares lie.
  const { results, uncaptured } = await still(power, { step: 0, zoom: 0.001 })
  expect(results[0]!.row).toBe(16)
  expect(uncaptured).toEqual([])
})

it.for(POWERS)('the stationary RGB test counts each changed pixel once on %s', async (power) => {
  const r = await page.evaluate((p) => (window.order.colourStrips as typeof colourStrips)(p), power)
  expect(r).toEqual({
    low: [3240, 0], high: [2160, 0], uncaptured: [],
    proofs: [{ motion: false, complete: [2074] }, { motion: true, complete: [2074] }, { motion: false, complete: [0] }],
  })
})

it.for(POWERS)('stable grid medians with signed zeros, mixed coverage and invalid cells on %s', async (power) => {
  const r = await page.evaluate((p) => (window.order.gridMedians as typeof gridMedians)(p), power)
  expect(r.errors).toEqual([])
  expect(r.uncaptured).toEqual([])
  expect(r.selections).toBeGreaterThan(0)
  expect(r.reads).toBe(r.selections)
})

it.for(POWERS)('exact cell medians, signed zeros, counts and stale pixel rejection on %s', async (power) => {
  const r = await page.evaluate((p) => (window.order.cellMedians as typeof cellMedians)(p), power)
  expect(r).toEqual({ errors: [], rounds: 16, uncaptured: [] })
})

it.for(POWERS)('reads whole shifts and shares a fractional lead across three fronts on %s', async (power) => {
  const r = await page.evaluate((p) => (window.order.shiftedLight as typeof shiftedLight)(p), power)
  expect(r).toEqual({ errors: 0, sharedErrors: 0, length: 2 * 48 * 27 * 3, uncaptured: [] })
})

it.for(POWERS)('exact lighting grids with empty, 320-, 321- and 1600-pixel cells on %s', async (power) => {
  const r = await page.evaluate((p) => (window.order.lighting as typeof lighting)(p), power)
  expect(r.uncaptured).toEqual([])
  expect(r.host).toMatchObject({ errors: 0, reads: 2 })
  expect(r.device).toEqual({ errors: 0, reads: 1, counts: r.host.counts })
})

it.for(POWERS)('exact RGB noise ranks at crop, stride and percentile boundaries on %s', async (power) => {
  const r = await page.evaluate((p) => (window.order.noiseRanks as typeof noiseRanks)(p), power)
  expect(r.uncaptured).toEqual([])
  expect(r.host.lows).toEqual(r.expected)
  expect(r.device.lows).toEqual(r.expected)
  expect(r.device.tau).toBe(r.host.tau)
  expect(r.host.bytes).toBe(9_626_272)
  expect(r.device.bytes).toBe(128)
  expect(r.host.refused && r.device.refused).toBe(true)
})

it.for(POWERS)('samples the exact colour noise across fractional bands and the fallback on %s', async (power) => {
  const { live, full, uncaptured } = await page.evaluate(p => (window.order.noiseMotion as typeof noiseMotion)(p), power)
  expect(uncaptured).toEqual([])
  expect(full.sampled).toBe(false)
  expect(full.scanned).toBe(true)
  expect(live.sampled).toBe(true)
  expect(live.scanned).toBe(true)
  expect(live.result.lows).toHaveLength(8)
  expect(live.result).toEqual(full.result)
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

onBoth('the order', (power) => {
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

  it.for(on(power, OWN, SLOW_OWN))('%s, the tab\'s own tracks: %s', { timeout: 1_800_000 }, async ([name]) => {
    const r = await evaluate(power, name, true) as Result & { others: { missing?: number[] }[] }
    writeResult(`order-own-${name}-${power}.json`, r)
    expect(r.uncaptured).toEqual([])
    for (const o of r.others) expect(o.missing).toBeUndefined()
    // (wire2, T4) named by the same 200 pixels' mean as the reference's tracks: the order held on every other shot
    if (!nearOf(r.order.share, caseOf(name).size)) expect(r.order.mine.order).toEqual(r.order.ref.order)
  })
})

// (wire2, H4) every band sized by its measured time on any card: without timestamp-query by the wall of its awaited
// submit; the counts the same. One card after the other: the other's work in the page would count into that wall.
describe.skipIf(!ORDER_CASES.includes('1878-21991'))('the order timed by the wall (no timestamps)', () => {
  it.for(POWERS)('1878-21991 on %s: every band measured, the same counts', { timeout: 600_000 }, async (power) => {
    const r = await evaluate(power, '1878-21991', false, false) as Result
    writeResult(`order-wall-1878-21991-${power}.json`, r)
    expect(r.uncaptured).toEqual([])
    expect(r.cost.timed).toBeGreaterThan(0)
    expect(r.cost.timed).toBe(r.cost.submits - r.cost.reads)
    for (const o of r.others) for (const [mine, ref] of o.counts) expect(Math.abs(mine - ref!)).toBeLessThanOrEqual(200)
    expect(r.order.mine.order).toEqual(r.order.ref.order)
    if (power === 'low-power') expect(r.cost.longestGpu).toBeLessThan(100)
  })
})
