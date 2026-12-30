/// <reference types="node" />
import type { Browser, Page } from 'playwright'

import { chromium } from 'playwright'
import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'

import { POWERS, rig, writeResult } from '../rig.ts'
import { CASES } from './golden.ts'

// (link2, Part A) The card under the chains, on both adapters: its arithmetic check of the analyst's start
// (src/link/exact.ts) exact as made and catching the double-float with its XOR barrier taken out; and _vote's texture
// test on a made-up point that lies EXACTLY on it (no golden point does: link1's `>` against `>=` stayed green).

let browser: Browser, page: Page
beforeAll(async () => {
  const { cdp, url } = rig()
  browser = await chromium.connectOverCDP(cdp, { timeout: 20_000 })
  page = await (browser.contexts()[0] ?? await browser.newContext()).newPage()
  await page.goto(`${url}/harness/link.html`, { timeout: 30_000 })
  await page.waitForFunction(() => 'link' in window, undefined, { timeout: 30_000 })
})
afterAll(async () => { await page?.close(); await browser?.close() })

type Entries = Record<'linkExact' | 'linkTie' | 'linkPrediction' | 'linkAxes' | 'linkSamples' | 'linkStripe' | 'linkSparse' | 'linkBatch' | 'linkResident' | 'linkOwnedBatch', (...a: unknown[]) => unknown>
const call = async <T>(name: keyof Entries, ...args: unknown[]) =>
  (await page.evaluate(([n, a]) => ((window as unknown as { link: Entries }).link[n as keyof Entries])(...(a as unknown[])), [name, args] as const)) as T

type Exact = { exact: boolean, ran: boolean, why?: string, off: string[], ms: number, uncaptured: string[] }

describe('the card\'s arithmetic', () => {
  it('exact on both adapters as made; with the XOR barrier taken out, caught on at least one', { timeout: 120_000 }, async () => {
    const got: Record<string, Exact> = {}
    for (const power of ['default', 'low-power']) {
      for (const plain of [false, true]) got[`${power}${plain ? ' plain' : ''}`] = await call<Exact>('linkExact', power, plain)
    }
    writeResult('link-exact.json', got)
    for (const r of Object.values(got)) expect(r.uncaptured).toEqual([])
    expect(got['default']!.off).toEqual([])
    expect(got['low-power']!.off).toEqual([])
    expect([got['default plain']!.exact, got['low-power plain']!.exact]).toContain(false)
  })

  // (wire2, H7) an error of the card during the check is a check that could not run, never one that failed
  it.for(POWERS)('an error of the card during the check on %s: could not run, its words kept', { timeout: 60_000 }, async (power) => {
    const r = await call<Exact>('linkExact', power, 'fault')
    writeResult(`link-exact-fault-${power}.json`, r)
    expect(r.ran).toBe(false)
    expect(r.exact).toBe(false)
    expect(r.off).toEqual([])
    // the card's error alone
    expect(r.why).toMatch(/^a card error: .+$/)
    expect(r.uncaptured.length).toBeGreaterThan(0)
  })
})

describe.for(POWERS)('_vote on %s', (power) => {
  it.for([false, true])('rejects a singular move only when the stripe votes for it, full luma %s', async (full) => {
    const steps = Array.from({ length: 3 }, () => ['hold', 1, 1, 1, 1])
    const r = await call('linkPrediction', power, full)
    expect(r).toEqual({ single: { steps, reads: 3 }, grouped: { steps, reads: 2 }, selected: null, uncaptured: [] })
  })

  it('shares only separable axes and preserves projection and inside flags across mixed batches', async () => {
    const r = await call('linkAxes', power)
    expect(r).toEqual({ counts: [960 * 34, 0, 0, 0xffffffc1], uncaptured: [] })
  })

  it.for([false, true])('preserves every range, mean and identity position, full luma %s', async (full) => {
    const r = await call('linkSamples', power, full)
    expect(r).toEqual({ counts: [960 * 32, 0, 0, 0], uncaptured: [] })
  })

  it.for([false, true])('keeps both stationary votes at the stripe boundary, full luma %s', async (full) => {
    type Result = { counts: { expected: number, implicit: number, explicit: number }[], uncaptured: string[] }
    const r = await call<Result>('linkStripe', power, full)
    expect(r.uncaptured).toEqual([])
    expect(r.counts).toHaveLength(2)
    for (const { expected, implicit, explicit } of r.counts) {
      expect(expected).toBeGreaterThan(0)
      expect(explicit).toBe(expected)
      expect(implicit).toBe(expected)
    }
  })

  it.for([false, true])('clears every partial when a sparse vote reuses dense slots, full luma %s', { timeout: 60_000 }, async (full) => {
    type Read = { sum: number, parts: { sums: number[], counts: number[] }[] }
    const r = await call<{ dense: Read, sparse: Read, empty: Read, tiny: Read, uncaptured: string[] }>('linkSparse', power, full)
    expect(r.uncaptured).toEqual([])
    expect(r).toMatchObject({ checked: 112, wrong: 0 })
    expect(r.dense.sum).toBe(32400)
    expect(r.dense.parts.map((p) => p.sums[6])).toEqual([518400, 518400])
    expect(r.sparse).toEqual({
      sum: 15 / 16,
      parts: [
        { sums: [15, 5, 10, 5, 15, 15, 15], counts: [64, 32, 32, 32, 64, 64, 64] },
        { sums: [0, 0, 0, 0, 0, 15, 15], counts: [0, 0, 0, 0, 0, 64, 64] },
      ],
    })
    const zero = [0, 0, 0, 0, 0, 0, 0]
    expect(r.empty).toEqual({ sum: 0, parts: [{ sums: zero, counts: zero }, { sums: zero, counts: zero }] })
    expect(r.tiny.sum).toBe(2 ** -88)
    expect(r.tiny.parts.map((p) => p.sums[6])).toEqual([2 ** -84, 2 ** -84])
    expect(r.tiny.parts.map((p) => p.counts[6])).toEqual([16, 16])
  })

  it('matches uploaded weights for all thirteen candidates, transferring only two overflow grids via the host', { timeout: 60_000 }, async () => {
    const r = await call<{ compared: number, off: number, sumsOff: number, reads: number, readBytes: number, timed: number, uncaptured: string[] }>('linkResident', power)
    expect(r).toMatchObject({ compared: 27 * 32400, off: 0, sumsOff: 0, reads: 1, uncaptured: [] })
    expect(r.readBytes).toBe(2 * 32400 * 4 + 16 * r.timed)
  })

  it('each vote and total alone and inside a batch, down to the seven sums and counts', { timeout: 60_000 }, async () => {
    const r = await call<{
      alone: { sum: number }[], forward: unknown[], backward: unknown[], protectedUntilSubmit: boolean, reused: boolean,
      submits: number, stats: { longestGpu: number }, uncaptured: string[],
    }>('linkBatch', power)
    writeResult(`link-batch-${power}.json`, r)
    expect(r.uncaptured).toEqual([])
    expect(r.protectedUntilSubmit).toBe(true)
    expect(r.reused).toBe(true)
    expect(r.submits).toBe(2)
    expect(r.alone.map((a) => a.sum)).toEqual([2025, 4050, 6075])
    expect(r.forward).toEqual(r.alone)
    expect(r.backward).toEqual(r.alone)
    expect(r.stats.longestGpu).toBeLessThan(100)
  })

  it.for([false, true])('only a range over 2 tau shows texture, rounded to f16 on read %s', { timeout: 60_000 }, async (full) => {
    const r = await call<{ vote: number[], shows: number, showsCount: number, area: number, uncaptured: string[] }>('linkTie', power, full)
    writeResult(`link-tie-${power}${full ? '-full' : ''}.json`, r)
    expect(r.uncaptured).toEqual([])
    expect([r.shows, r.showsCount, r.area]).toEqual([1, 1, 32])
    expect(r.vote[3]).toBe(1 / 32)
  })
})

// link2: _owned's states a submit follow the card's measured time (link1's batch of 32 took 439 ms of the AMD part's
// clock on 1877-22872, 16 took 226): on the shots of the most states and other chains, every submit under 100 ms there,
// every count the reference's
describe('_owned on the integrated GPU', () => {
  const heavy = ['1877-22872', '1881-3745', '1877-32630', '1877-27320'].filter((n) => CASES.includes(n))
  it.skipIf(!heavy.length)('every submit under 100 ms, every count the reference\'s', { timeout: 600_000 }, async () => {
    const r = await call<{ rows: { name: string, ownedLongest: number, off: number }[], uncaptured: string[] }>('linkOwnedBatch', 'low-power', heavy, 32)
    writeResult('link-owned-low-power.json', r)
    expect(r.uncaptured).toEqual([])
    for (const x of r.rows) {
      expect(x.off, x.name).toBe(0)
      expect(x.ownedLongest, x.name).toBeLessThan(100)
    }
  })
})
