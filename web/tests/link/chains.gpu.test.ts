/// <reference types="node" />
import type { Browser, Page } from 'playwright'

import { chromium } from 'playwright'
import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'

import { rig, writeResult } from '../rig.ts'
import { caseOf, CASES } from './golden.ts'

// The chains on the card (src/link/card.ts, src/wgsl/vote.wgsl) against the reference's golden shots (web/tools/
// analysis.py link), on both adapters, at the equality of slice 3: fed the reference's inputs every vote within 1e-4
// and its counts of points the reference's, every _carry's region and every _owned's counts the reference's; fed the
// reference's candidates and luma, every follow's states and picks, the chains after the merge with their regions, every
// _agree and _rigid the reference's.

let browser: Browser, page: Page
beforeAll(async () => {
  const { cdp, url } = rig()
  browser = await chromium.connectOverCDP(cdp, { timeout: 20_000 })
  page = await (browser.contexts()[0] ?? await browser.newContext()).newPage()
  await page.goto(`${url}/harness/link.html`, { timeout: 30_000 })
  await page.waitForFunction(() => 'link' in window, undefined, { timeout: 30_000 })
})
afterAll(async () => { await page?.close(); await browser?.close() })

type Entries = Record<'linkParts' | 'linkChains' | 'linkPlaces', (...a: unknown[]) => unknown>
const call = async <T>(name: keyof Entries, ...args: unknown[]) =>
  (await page.evaluate(([n, a]) => ((window as unknown as { link: Entries }).link[n as keyof Entries])(...(a as unknown[])), [name, args] as const)) as T

type Parts = { votes: number, voteLargest: number, votesOver: unknown[], countsEqual: number, countsSubnormal: number, countsOff: unknown[], explains: number, explainsLargest: number, carries: number, carriesOff: number, carryCellsOff: number, carryLargest: number, owned: number, ownedOff: unknown[], uncaptured: string[] }
type Chains = { followsOff: unknown[], follows: number[], kept: boolean, merged: boolean, agrees: boolean, regionsOff: { compared: number, cellsOff: number, largest: number }, rigid: { rigid: boolean[], support: number[], ownedOff: number }[], cost: { readsPair: number }, uncaptured: string[] }

describe.for(['default', 'low-power'] as const)('the chains on %s', (power) => {
  it('the places of the golden matrices: every f32 position and inside the host\'s exact doubles give', { timeout: 300_000 }, async () => {
    const ms = CASES.slice(0, 6).flatMap((name) => caseOf(name).carries.slice(0, 4).map((x) => x.m))
    const votes = CASES.slice(0, 6).flatMap((name) => caseOf(name).follows.flatMap((f) => (f.steps ?? []).slice(0, 2).map((s) => s.v.m)))
    if (!ms.length) return
    const cells = await call<{ out: { ix: number, iy: number, inside: number, points: number }[], uncaptured: string[] }>('linkPlaces', power, ms, true)
    const full = await call<{ out: { ix: number, iy: number, inside: number, points: number }[], uncaptured: string[] }>('linkPlaces', power, [[1, 0, 0, 0, 1, 0, 0, 0, 1], ...votes], false)
    writeResult(`link-places-${power}.json`, { cells, full })
    expect([...cells.uncaptured, ...full.uncaptured]).toEqual([])
    expect([...cells.out, ...full.out].map((o) => o.ix + o.iy + o.inside)).toEqual([...cells.out, ...full.out].map(() => 0))
  })

  it.for(CASES)('%s: every measurement fed the reference\'s inputs', { timeout: 1_800_000 }, async (name) => {
    const r = await call<Parts>('linkParts', power, name)
    writeResult(`link-parts-${name}-${power}.json`, r)
    expect(r.uncaptured).toEqual([])
    expect(r.votesOver).toEqual([])
    expect(r.voteLargest).toBeLessThanOrEqual(1e-4)
    // every vote's counts the reference's, but by the points of cells whose weight is a subnormal f32 (flushed to 0)
    expect(r.countsOff).toEqual([])
    expect(r.countsEqual + r.countsSubnormal).toBe(r.votes)
    expect(r.explainsLargest).toBeLessThanOrEqual(1e-4)
    // every carried cell the reference's, but a cell whose grid value lies within a double's rounding of the middle of
    // two f32 values (the reference rounds through a double, the card from double-float's 48 bits: shot 42's carry 15
    // cell 7256, 2.98e-8 from both): an ulp, at most one cell in 100,000 (subnormal flushes are counted apart)
    expect(r.carryLargest).toBeLessThanOrEqual(1.2e-7)
    expect(r.carryCellsOff).toBeLessThanOrEqual(r.carries * 32400 * 1e-5)
    expect(r.ownedOff).toEqual([])
  })

  it.for(CASES)('%s: the chains fed the reference\'s candidates and luma', { timeout: 1_800_000 }, async (name) => {
    const r = await call<Chains>('linkChains', power, name)
    writeResult(`link-chains-${name}-${power}.json`, r)
    expect(r.uncaptured).toEqual([])
    expect(r.followsOff).toEqual([])
    expect(r.follows[0]).toBe(r.follows[1])
    expect([r.kept, r.merged, r.agrees]).toEqual([true, true, true])
    // the regions after the merge: the reference's but where such a cell's ulp travels on (shot 42: 138 cells, 6e-8)
    expect(r.regionsOff.largest).toBeLessThanOrEqual(1e-6)
    for (const x of r.rigid) {
      expect(x.rigid[0]).toBe(x.rigid[1])
      expect(x.ownedOff).toBe(0)
      expect(Math.abs(x.support[0]! - x.support[1]!)).toBeLessThanOrEqual(1e-15)
    }
    expect(r.cost.readsPair).toBeLessThanOrEqual(1.5)
  })
})
