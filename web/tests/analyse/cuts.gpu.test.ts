/// <reference types="node" />
import type { Browser, Page } from 'playwright'

import { existsSync } from 'node:fs'
import { join } from 'node:path'
import { chromium } from 'playwright'
import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'

import { rig, writeResult } from '../rig.ts'
import { RANGES } from './cuts-golden.ts'

// The cut finder on the card (src/analyse/cuts-gpu.ts, src/wgsl/small.wgsl) against the reference's golden ranges
// (web/tools/analysis.py cuts and scan), on both adapters, at the equality of analysis1 spec 2.1: fed the reference's
// small frames, the luma and the textured blocks to the bit, the surface within the transform's bound, the peaks the
// reference's, every pair's numbers within one block's share, every pair's cut the reference's.

const GOLDEN = process.env.CADENCE_GOLDEN ?? ''
const have = (range: string) => GOLDEN !== '' && existsSync(join(GOLDEN, 'cuts', range, 'range.json'))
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

type Entries = { cutsArith: (...a: unknown[]) => unknown, cutsBeside: (...a: unknown[]) => unknown, cutsGolden: (...a: unknown[]) => unknown, cutsUnits: (...a: unknown[]) => unknown, cutsStored: (...a: unknown[]) => unknown }
const call = async <T>(name: keyof Entries, ...args: unknown[]) =>
  (await page.evaluate(([n, a]) => ((window as unknown as { cuts: Entries }).cuts[n as keyof Entries])(...(a as unknown[])), [name, args] as const)) as T

type Golden = {
  frames: number, lumaDiffering: number, ownDiffering: number, surfaceLargest: number, peaksOff: unknown[], scoresLargest: number,
  okDiffering: number, pairsExact: number, pairsOff: unknown[], largest: Record<string, number>, cutsOff: unknown[], cuts: number, shotsOff: unknown[],
  stats: { longestSubmit: number, longestGpu: number, gpu: Record<string, number> }, uncaptured: string[]
}

describe.for(['default', 'low-power'] as const)('the cut finder on %s', (power) => {
  it('sqrtRn and div correctly rounded on 20,000 values (the AMD part\'s compiler splits fma)', async () => {
    const r = await call<{ off: { sqrt: number, div: number, div9: number }, uncaptured: string[] }>('cutsArith', power)
    writeResult(`cuts-arith-${power}.json`, r)
    expect(r.uncaptured).toEqual([])
    expect([r.off.sqrt, r.off.div, r.off.div9]).toEqual([0, 0, 0])
  })

  it.for(RANGES)('the golden range %s: every pair\'s numbers and cut the reference\'s', { timeout: 1_200_000 }, async (range) => {
    if (!have(range)) return
    const r = await call<Golden>('cutsGolden', range, power)
    writeResult(`cuts-golden-${range}-${power}.json`, r)
    expect(r.uncaptured).toEqual([])
    expect(r.frames).toBe(2000)
    // class 1: the luma and the textured blocks to the bit
    expect(r.lumaDiffering).toBe(0)
    expect(r.ownDiffering).toBe(0)
    // class 2: the surface within the transform's bound, the peaks the reference's, every share within one block's
    expect(r.surfaceLargest).toBeLessThan(1e-5)
    expect(r.peaksOff).toEqual([])
    for (const [field, d] of Object.entries(r.largest)) expect(d, field).toBeLessThanOrEqual(1 / 480)
    // class V: every pair's cut the reference's; and each shot a cut closes (wire1: `finished`, whole but the first)
    expect(r.cutsOff).toEqual([])
    expect(r.shotsOff).toEqual([])
    // the AMD part also draws the desktop: no submit near 100 ms of its GPU time (the page's clock holds the page's own
    // waits between frames, here the golden files' reads: it is reported, not held)
    if (power === 'low-power') expect(r.stats.longestGpu).toBeLessThan(100)
  })

  it('_small of whole frames, _two and _zoomed to the bit', { timeout: 300_000 }, async () => {
    for (const range of RANGES.filter(have)) {
      const r = await call<{ smalls: { d: number }[], units: { two: { d: number }, zoomed: { d: number }[] }[], uncaptured: string[] }>('cutsUnits', range, power)
      writeResult(`cuts-units-${range}-${power}.json`, r)
      expect(r.uncaptured).toEqual([])
      expect(r.smalls.map((s) => s.d)).toEqual(r.smalls.map(() => 0))
      expect(r.units.map((u) => u.two.d)).toEqual(r.units.map(() => 0))
      expect(r.units.flatMap((u) => u.zoomed.map((z) => z.d))).toEqual(r.units.flatMap(() => [0, 0, 0, 0]))
    }
  })

  it.for(['1869', '1870'])('run %s: every called pair judged again from its stored lumas as the reference judges them', { timeout: 1_200_000 }, async (run) => {
    if (!haveScan(run)) return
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
  it('frames pushed ahead of their answers: every verdict the scan\'s a frame at a time', { timeout: 600_000 }, async () => {
    if (!GOLDEN || !existsSync(join(GOLDEN, 'ep.mkv'))) return
    type Beside = { runs: { way: string, sameAsSerial: boolean | null, cuts: number, wallMs: number, readerMs: number, scanGpuMs: number }[], uncaptured: string[] }
    const r = await call<Beside>('cutsBeside', { file: 'ep.mkv', power, from: 22800, to: 23399, reps: 1, ways: ['serial', 'ahead'] })
    writeResult(`cuts-beside-${power}.json`, r)
    expect(r.uncaptured).toEqual([])
    const ahead = r.runs.find((x) => x.way === 'ahead')!
    expect(ahead.sameAsSerial).toBe(true)
    expect(ahead.cuts).toBeGreaterThan(5)
  })
})
