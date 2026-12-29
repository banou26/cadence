/// <reference types="node" />
import type { Browser, Page } from 'playwright'
import type { Shift } from '../../src/analyse/cuts.ts'
import type { PeaksOff } from './cuts-edge.ts'

import { existsSync } from 'node:fs'
import { join } from 'node:path'
import { chromium } from 'playwright'
import { afterAll, beforeAll, expect, it } from 'vite-plus/test'

import { onBoth, rig, writeResult } from '../rig.ts'
import { offerOf } from '../../src/analyse/cuts.ts'
import { onEdge } from './cuts-edge.ts'
import { GOLDEN, have, RANGES } from './cuts-golden.ts'

// The cut finder on the card (src/analyse/cuts-gpu.ts, src/wgsl/small.wgsl) against the reference's golden ranges
// (web/tools/analysis.py cuts and scan), on both adapters, at the equality of analysis1 spec 2.1: fed the reference's
// small frames, the luma and the textured blocks to the bit, the surface within the transform's bound, the peaks the
// reference's, every pair's numbers within one block's share, every pair's cut the reference's.

const haveScan = (run: string) => GOLDEN !== '' && existsSync(join(GOLDEN, 'cuts', `scan-${run}`, 'rejudged.json'))

let browser: Browser, page: Page
beforeAll(async () => {
  const { cdp, url } = rig()
  browser = await chromium.connectOverCDP(cdp, { timeout: 20_000 })
  page = await (browser.contexts()[0] ?? await browser.newContext()).newPage()
  await page.goto(`${url}/harness/cuts.html`, { timeout: 30_000 })
  await page.waitForFunction(() => 'cuts' in window, undefined, { timeout: 30_000 })
})
afterAll(async () => { await page?.close(); await browser?.close() })

type Entries = { cutsArith: (...a: unknown[]) => unknown, cutsOffer: (...a: unknown[]) => unknown, cutsBeside: (...a: unknown[]) => unknown, cutsGolden: (...a: unknown[]) => unknown, cutsUnits: (...a: unknown[]) => unknown, cutsStored: (...a: unknown[]) => unknown }
const call = async <T>(name: keyof Entries, ...args: unknown[]) =>
  (await page.evaluate(([n, a]) => ((window as unknown as { cuts: Entries }).cuts[n as keyof Entries])(...(a as unknown[])), [name, args] as const)) as T

type Golden = {
  frames: number, lumaDiffering: number, ownDiffering: number, surfaceLargest: number, peaksOff: PeaksOff[], scoresLargest: number,
  okDiffering: number, pairsExact: number, pairsOff: unknown[], largest: Record<string, number>, cutsOff: unknown[], cuts: number, shotsOff: unknown[],
  stats: { longestSubmit: number, longestGpu: number, gpu: Record<string, number> }, uncaptured: string[]
}

it.for(['early idle', 'late idle', 'complete'] as const)('observes every pending cut read with %s', async (when) => {
  const errors: string[] = []
  const report = (error: Error) => { errors.push(error.message) }
  page.on('pageerror', report)
  try {
    const result = await page.evaluate(mode => window.cuts.cutsClose(mode), when)
    expect(errors).toEqual([])
    expect(result.waiting).toBe(0)
    expect(result.errors).toEqual([])
    expect(result.submits).toBeGreaterThanOrEqual(5)
    expect(result.frames).toEqual(when === 'complete' ? [12, 13, 14, 15, 16] : Array(5).fill(null))
  } finally {
    page.off('pageerror', report)
  }
})

onBoth('the cut finder', (power) => {
  it('sums the three channels of each pixel before pooling its luma', async () => {
    const result = await page.evaluate((adapter) => window.cuts.cutsLuma(adapter), power)
    expect(result).toEqual({ different: 0, values: 135 * 240, uncaptured: [] })
  })

  it('makes each small code the rounded mean of 16 codes of its channel', async () => {
    const { ties, ...result } = await page.evaluate((adapter) => window.cuts.cutsSmall(adapter), power)
    expect(result).toEqual({ different: 0, values: 3 * 270 * 480, uncaptured: [] })
    expect(ties).toBeGreaterThan(20_000)
  })

  it('rounds every possible thumbnail sum as the three float32 divisions do', async () => {
    const result = await page.evaluate((adapter) => window.cuts.cutsThumb(adapter), power)
    expect(result).toEqual({ different: 0, values: 25 * 65535 + 1, uncaptured: [] })
  })

  it('keeps both divisions of each possible layout sum and its 12-code decision', async () => {
    const result = await page.evaluate((adapter) => window.cuts.cutsLayout(adapter), power)
    expect(result).toEqual({ values: 108 * 255 + 1, different: 0, decisions: 0, uncaptured: [] })
  })

  it('finds the three highest peaks of drawn surfaces, at the edges and among equal heights too', async () => {
    const result = await page.evaluate(([adapter, seeds]) => window.cuts.cutsDrawn(adapter, seeds), [power, Array.from({ length: 24 }, (_, i) => i + 1)] as const)
    expect(result.uncaptured).toEqual([])
    expect(result.different).toEqual([])
    // some lie past FAR
    expect(result.found).toBeGreaterThan(48)
    expect(result.found).toBeLessThan(72)
    expect(result.edges).toBeGreaterThan(2)
    expect(result.equal).toBeGreaterThan(2)
  })

  it('pinSqrt and div correctly rounded on 20,000 values (the AMD part\'s compiler splits fma)', async () => {
    const r = await call<{ off: { sqrt: number, div: number, div9: number }, uncaptured: string[] }>('cutsArith', power)
    writeResult(`cuts-arith-${power}.json`, r)
    expect(r.uncaptured).toEqual([])
    expect([r.off.sqrt, r.off.div, r.off.div9]).toEqual([0, 0, 0])
  })

  // (follow2) `_peaks` and `_offer` of 41e39a5 on surfaces made up for them: three lone peaks apart whose 5 x 5 windows all
  // reach TOP (the 148 shifts MOST bounds); an all-zero surface (equal heights, windows overlapping: each shift once);
  // the highest peak beyond FAR (dropped with its tops) and a kept one at row 0 whose window wraps to the last rows (the
  // max pool does not wrap: the point there is a peak of its own)
  it('the peaks kernel on made-up surfaces: MOST reached, a wrapped window, a dropped peak, the order offered', async () => {
    const lone = (y: number, x: number, v: number): [number, number, number][] =>
      [-2, -1, 0, 1, 2].flatMap((u) => [-2, -1, 0, 1, 2].map((w): [number, number, number] => [(y + u + 135) % 135, (x + w + 240) % 240, u || w ? 0.46 : v]))
    const windows = (peaks: Shift[]) => peaks.flatMap(([y, x]) => [-2, -1, 0, 1, 2].flatMap((u) => [-2, -1, 0, 1, 2].map((w): Shift => [y + u, x + w])))
    const surfaces = [
      { fill: 0, points: [...lone(10, 10, 0.5), ...lone(125, 230, 0.49), ...lone(10, 230, 0.48)] },
      { fill: 0, points: [] },
      { fill: 0, points: [[60, 0, 0.9], [61, 0, 0.85], [0, 0, 0.8], [134, 1, 0.76]] },
    ]
    const peaks: Shift[][] = [[[10, 10], [-10, -10], [10, -10]], [[0, 2], [0, 1], [0, 0]], [[0, 0], [-1, 1]]]
    const tops: Shift[][] = [windows(peaks[0]!), windows(peaks[1]!), [[-1, 1], [0, 0], [-1, 1], [0, 0]]]
    const r = await call<{ out: { peaks: Shift[], tops: Shift[], offered: Shift[] }[], uncaptured: string[] }>('cutsOffer', power, surfaces)
    expect(r.uncaptured).toEqual([])
    expect(r.out).toEqual(peaks.map((p, k) => ({ peaks: p, tops: tops[k], offered: offerOf(p, tops[k]!) })))
    expect(r.out.map((o) => o.offered.length)).toEqual([148, 63, 14])
  })

  it.for(RANGES)('the golden range %s: every pair\'s numbers and cut the reference\'s', { timeout: 1_200_000 }, async (range, ctx) => {
    if (!have(range)) ctx.skip()
    const r = await call<Golden>('cutsGolden', range, power)
    writeResult(`cuts-golden-${range}-${power}.json`, r)
    expect(r.uncaptured).toEqual([])
    expect(r.frames).toBe(2000)
    // class 1: the luma and the textured blocks to the bit
    expect(r.lumaDiffering).toBe(0)
    expect(r.ownDiffering).toBe(0)
    // class 2: the surface within the transform's bound, the peaks the reference's (but the one named pair's named loss:
    // tests/analyse/cuts-edge.ts), every share within one block's
    expect(r.surfaceLargest).toBeLessThan(1e-5)
    expect(r.peaksOff.filter((p) => !onEdge(range, p))).toEqual([])
    for (const [field, d] of Object.entries(r.largest)) expect(d, field).toBeLessThanOrEqual(1 / 480)
    // class V: every pair's cut the reference's; and each shot a cut closes (wire1: `finished`, whole but the first)
    expect(r.cutsOff).toEqual([])
    expect(r.shotsOff).toEqual([])
    // the AMD part also draws the desktop: no submit near 100 ms of its GPU time (the page's clock holds the page's own
    // waits between frames, here the golden files' reads: it is reported, not held)
    if (power === 'low-power') expect(r.stats.longestGpu).toBeLessThan(100)
  })

  it.for(RANGES)('_small of whole frames, _two and _zoomed to the bit on %s', { timeout: 300_000 }, async (range, ctx) => {
    if (!have(range)) ctx.skip()
    const r = await call<{ smalls: { d: number }[], units: { two: { d: number }, zoomed: { d: number }[] }[], uncaptured: string[] }>('cutsUnits', range, power)
    writeResult(`cuts-units-${range}-${power}.json`, r)
    expect(r.uncaptured).toEqual([])
    expect(r.smalls.length).toBeGreaterThan(0)
    expect(r.units.length).toBeGreaterThan(0)
    expect(r.smalls.map((s) => s.d)).toEqual(r.smalls.map(() => 0))
    expect(r.units.map((u) => u.two.d)).toEqual(r.units.map(() => 0))
    expect(r.units.flatMap((u) => u.zoomed.map((z) => z.d))).toEqual(r.units.flatMap(() => [0, 0, 0, 0]))
  })

  // (follow1: the whole runs at 2d1ec49, the cut rule of 41e39a5: 1877 the reference episode, 1878 Log Horizon)
  it.for(['1877', '1878'])('run %s: every called pair judged again from its stored lumas as the reference judges them', { timeout: 1_200_000 }, async (run, ctx) => {
    if (!haveScan(run)) ctx.skip()
    const r = await call<{ judged: number, exact: number, off: unknown[], uncaptured: string[] }>('cutsStored', run, power)
    writeResult(`cuts-stored-${run}-${power}.json`, r)
    expect(r.uncaptured).toEqual([])
    expect(r.judged).toBeGreaterThan(500)
    // the reference's own _judge and _motion on the same half precision lumas: every number
    expect(r.off).toEqual([])
    expect(r.exact).toBe(r.judged)
  })

  // wire1: frame n + 1 submitted before frame n's answer is read back (up to AHEAD frames), each frame pushed as the
  // source hands it on: every verdict and pair the one-at-a-time scan's, on the tab's own frames of the episode's
  // opening credits (mended pairs, a steady overlay) and a moved shot
  it('frames pushed ahead of their answers: every verdict the scan\'s a frame at a time', { timeout: 600_000 }, async (ctx) => {
    if (!GOLDEN || !existsSync(join(GOLDEN, 'ep.mkv'))) ctx.skip()
    type Beside = { runs: { way: string, sameAsSerial: boolean | null, cuts: number, verdicts: number }[], uncaptured: string[] }
    const r = await call<Beside>('cutsBeside', { file: 'ep.mkv', power, from: 22800, to: 23399, reps: 1, ways: ['serial', 'ahead'] })
    writeResult(`cuts-beside-${power}.json`, r)
    expect(r.uncaptured).toEqual([])
    expect(r.runs.map((x) => [x.way, x.verdicts])).toEqual([['serial', 600], ['ahead', 600]])
    const ahead = r.runs[1]!
    expect(ahead.sameAsSerial).toBe(true)
    expect(ahead.cuts).toBeGreaterThan(5)
  })
})
