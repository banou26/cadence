/// <reference types="node" />
import type { Browser, Page } from 'playwright'

import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { chromium } from 'playwright'
import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'

import { rig, writeResult } from '../rig.ts'
import { GOLDEN, TRACK_CASES } from './tracks-golden.ts'

// The tracks on the card (src/link/tracks.ts, measure.ts, src/wgsl/measure.wgsl, tracks.wgsl) against the reference's
// golden shots (web/tools/analysis.py tracks), on both adapters, at the equality of slice 4 (analysis1 spec 2.3): fed
// the reference's inputs every pair motion of _motions within 0.02 px at the corners, every vote within 1e-4; fed the
// reference's chains, candidates and luma, every track's model, held frames and verdicts the reference's, its matrices
// within 0.05 px, _misses within 0.01 px, _redrawn and _zoomed within 0.002, the join's decisions the reference's.
// (link3, the lead's decision of 2026-12-05 on link2's stop mark) A shot whose reference's own tracks move by more than
// 0.01 px when only the chunking of _measure's jobs changes (its chosen points are a chunk's union: web/tools/
// analysis.py spread, `spread.json` beside the case) holds its matrices within ITS SPREAD PLUS 0.05 px; nothing else is
// loosened. The shots that take the wider bound are named in the test's title with their spread. The same of (b)'s
// steps (the lead's decision of 2026-12-06): 0.25 px, or the shot's STEP spread (the same, of a frame's step) plus 0.25
// where that step spread is over 0.01, whatever its matrices' spread.

/** A shot's bounds (px at the corners): on its tracks' matrices 0.05, or its spread plus 0.05 where the spread is over
 * 0.01; on its steps 0.25, or its step spread plus 0.25 where the step spread is over 0.01. A shot with no spread
 * recorded, or whose chunkings differ in more than the matrices, takes 0.05 and 0.25. */
const boundOf = (name: string) => {
  const f = join(GOLDEN, 'link', name, 'spread.json')
  const { spread, 'step spread': steps } = existsSync(f) ? JSON.parse(readFileSync(f, 'utf8')) as { spread: number | null, 'step spread': number | null } : { spread: null, 'step spread': null }
  return {
    bound: spread !== null && spread > 0.01 ? spread + 0.05 : 0.05, spread,
    stepBound: steps !== null && steps > 0.01 ? steps + 0.25 : 0.25, steps,
  }
}
const WHOLE = TRACK_CASES.map((name) => ({ name, ...boundOf(name) }))
const titled = WHOLE.map((w) => [w.name, w.bound > 0.05 ? `within ${w.bound.toFixed(3)} px (its spread ${w.spread!.toFixed(3)} plus 0.05)` : 'within 0.05 px'] as const)

// (order1, the lead's budget of 2026-12-06: the file took 48 minutes of a gate, 2,830 s of them on the integrated GPU)
// All 24 shots on the 5090 (306 s). On the integrated GPU a named subset (about 600 s), all of it with
// CADENCE_TRACKS_ALL=1 for a deliberate run: estimate fed the reference's chains on 1881-3745 (the heaviest: the
// longest shot, 356 frames, three tracks solved, and the card's heaviest submit, 76 ms of the 100 allowed), 1877-27404
// (the zoom, the one shot that takes the wider bounds) and 1877-29984 (the only golden shot whose tracks join: _alike
// true, solved again); every measurement and the tab's own chains on 27404 (its steps, the one shot over 0.25 px).
const ALL = process.env.CADENCE_TRACKS_ALL === '1'
const SLOW = { parts: ['1877-27404'], whole: ['1881-3745', '1877-27404', '1877-29984'], own: ['1877-27404'] }
const on = <T extends string | readonly [string, string]>(power: string, kind: keyof typeof SLOW, cases: readonly T[]) =>
  ALL || power === 'default' ? cases : cases.filter((c) => SLOW[kind].includes(typeof c === 'string' ? c : c[0]))

let browser: Browser, page: Page
beforeAll(async () => {
  const { cdp, url } = rig()
  browser = await chromium.connectOverCDP(cdp, { timeout: 20_000 })
  page = await (browser.contexts()[0] ?? await browser.newContext()).newPage()
  await page.goto(`${url}/harness/tracks.html`, { timeout: 30_000 })
  await page.waitForFunction(() => 'tracks' in window, undefined, { timeout: 30_000 })
})
afterAll(async () => { await page?.close(); await browser?.close() })

type Entries = Record<'tracksParts' | 'tracksWhole' | 'tracksOwn' | 'measureEdge' | 'searchWide' | 'alignStale', (...a: unknown[]) => unknown>
const call = async <T>(name: keyof Entries, ...args: unknown[]) =>
  (await page.evaluate(([n, a]) => ((window as unknown as { tracks: Entries }).tracks[n as keyof Entries])(...(a as unknown[])), [name, args] as const)) as T

type Parts = { measures: number, measureLargest: number, refinedLargest: number, holdsRel: number, voteLargest: number, searches: number, searchesSame: number, searchLargest: number, freeOff: number, leastOff: number, heldOff: number, carryLargest: number, uncaptured: string[] }
type Cost = { align: { longestGpu: number }, card: { longestGpu: number, submits: number, awaited: number }, chains?: { longestGpu: number } }
type Whole = {
  count: [number, number], tracks: { model: [string, string], support: [number, number], matrices?: number, steps?: number, heldSame?: boolean }[],
  kept: [boolean[], boolean[]], alike: [boolean[], boolean[]], tests: Record<'misses' | 'redrawn' | 'zoomed', [number[], number[]]>, identity: [number, number], cost: Cost, uncaptured: string[]
}

// (wire2, T6) the integrated GPU's subset names golden shots only: a name misspelt or gone would run nothing there
describe.skipIf(!TRACK_CASES.length)('the integrated GPU\'s subset', () => {
  it('names golden shots only', () => {
    for (const names of Object.values(SLOW)) expect(names.filter((n) => !TRACK_CASES.includes(n))).toEqual([])
  })
})

describe.skipIf(!TRACK_CASES.length).for(['default', 'low-power'] as const)('the tracks on %s', (power) => {
  it.for(on(power, 'parts', TRACK_CASES))('%s: every measurement fed the reference\'s inputs', { timeout: 1_800_000 }, async (name) => {
    const r = await call<Parts>('tracksParts', power, name)
    writeResult(`tracks-parts-${name}-${power}.json`, r)
    expect(r.uncaptured).toEqual([])
    expect(r.measureLargest).toBeLessThanOrEqual(0.02)
    expect(r.refinedLargest).toBeLessThanOrEqual(0.02)
    expect(r.voteLargest).toBeLessThanOrEqual(1e-4)
    expect(r.heldOff).toBe(0)
    expect(r.carryLargest).toBeLessThanOrEqual(1.2e-7)
    expect(r.searchesSame).toBe(r.searches)
    expect(r.searchLargest).toBeLessThanOrEqual(0.02)
    // (order1) each search's free points the reference's, and the ones under `least` stopped there
    expect(r.freeOff).toBe(0)
    expect(r.leastOff).toBe(0)
  })

  // (order1) the chosen points at their edge (no golden weight is ever exactly f32(0.05)): a weight of 0.05 is not
  // chosen, one ulp over it is
  it('the chosen points: a weight of exactly 0.05 is left out, one ulp over it is in', { timeout: 120_000 }, async () => {
    const r = await call<{ at005: number[], at0: number[], above: number[], uncaptured: string[] }>('measureEdge', power)
    expect(r.uncaptured).toEqual([])
    expect(r.at005).toEqual(r.at0)
    expect(r.above).not.toEqual(r.at0)
  })

  // (wire2, H1) _search's cost table in two dimensions, a band of rows a submit by its measured time: a window of 303
  // shifts a row (over the 65,535 workgroups one dimension holds) gives the same table as the recorded one, moved
  it.skipIf(!TRACK_CASES.includes('1879-6907'))('_search\'s cost table over a window wider than one dimension: the same least, 150 quarter pixels over', { timeout: 300_000 }, async () => {
    const r = await call<{ plain: { reach: number, best: number[] }, wide: { reach: number, best: number[] }, costLongest: number, card: { longestGpu: number }, uncaptured: string[] }>('searchWide', power, '1879-6907', 19)
    writeResult(`tracks-search-wide-${power}.json`, r)
    expect(r.uncaptured).toEqual([])
    expect(2 * r.wide.reach + 1).toBeGreaterThan(256)
    expect(r.wide.best).toEqual([r.plain.best[0]! - 150, r.plain.best[1]])
    if (power === 'low-power') expect(r.card.longestGpu).toBeLessThan(100)
  })

  // (wire2, H3) every submit of the alignments awaited and timed, each chunk's sums packed by its own measured time: a
  // whole frame's sums after a small region's alignment stay within the aim on the integrated GPU (851 ms when packed by
  // the small one's)
  it('the alignments: every submit awaited and timed, a chunk\'s sums packed by its own measured time', { timeout: 300_000 }, async () => {
    type S = { submits: number, timed: number, reads: number, corrected: number, longestGpu: number }
    const r = await call<{ before: S, after: S, samePipeline: boolean, uncaptured: string[] }>('alignStale', power)
    writeResult(`tracks-align-stale-${power}.json`, r)
    expect(r.uncaptured).toEqual([])
    // (wire2, H5) a pipeline made once a device
    expect(r.samePipeline).toBe(true)
    // every submit timed but the read-back's (before, the 16 chunks went untimed in the read-back's own submit)
    expect(r.after.timed - r.before.timed).toBeGreaterThan(0)
    expect(r.after.timed - r.before.timed).toBe(r.after.submits - r.before.submits - (r.after.reads - r.before.reads))
    if (power === 'low-power') expect(r.after.longestGpu).toBeLessThan(100)
  })

  it.for(on(power, 'whole', titled))('%s: estimate after the chains fed the reference\'s chains, candidates and luma, its matrices %s', { timeout: 1_800_000 }, async ([name]) => {
    const { bound } = WHOLE.find((w) => w.name === name)!
    const r = await call<Whole>('tracksWhole', power, name)
    writeResult(`tracks-whole-${name}-${power}.json`, r)
    expect(r.uncaptured).toEqual([])
    expect(r.count[0]).toBe(r.count[1])
    expect(r.kept[0]).toEqual(r.kept[1])
    expect(r.alike[0]).toEqual(r.alike[1])
    for (const t of r.tracks) {
      expect(t.model[0]).toBe(t.model[1])
      expect(t.support[0]).toBe(t.support[1])
      if (t.matrices === undefined) continue
      expect(t.heldSame).toBe(true)
      expect(t.matrices).toBeLessThanOrEqual(bound)
    }
    // (wire2, H6) every submit of the card awaited, its queued work's too
    expect(r.cost.card.awaited).toBe(r.cost.card.submits)
    // the integrated GPU: every submit awaited, on its clock under 100 ms (the alignments' and the card's)
    if (power === 'low-power') {
      expect(r.cost.align.longestGpu).toBeLessThan(100)
      expect(r.cost.card.longestGpu).toBeLessThan(100)
    }
    const [mine, ref] = [r.tests.misses[0], r.tests.misses[1]]
    expect(mine.length).toBe(ref.length)
    mine.forEach((v, i) => expect(Math.abs(v - ref[i]!)).toBeLessThanOrEqual(0.01))
    for (const k of ['redrawn', 'zoomed'] as const) {
      expect(r.tests[k][0].length).toBe(r.tests[k][1].length)
      r.tests[k][0].forEach((v, i) => expect(Math.abs(v - r.tests[k][1][i]!)).toBeLessThanOrEqual(0.002))
    }
  })

  // (link3, slice 4 (b)) fed the tab's own chains (link1's, of the reference's candidates and luma): the same tracks
  // found, every step within 0.25 px
  const owned = WHOLE.map((w) => [w.name, w.stepBound > 0.25 ? `within ${w.stepBound.toFixed(3)} px (its step spread ${w.steps!.toFixed(3)} plus 0.25)` : 'within 0.25 px'] as const)
  it.for(on(power, 'own', owned))('%s: estimate after the tab\'s own chains: the same tracks, every step %s', { timeout: 1_800_000 }, async ([name]) => {
    const { stepBound } = WHOLE.find((w) => w.name === name)!
    const r = await call<Whole & { chainsSame: boolean }>('tracksOwn', power, name)
    writeResult(`tracks-own-${name}-${power}.json`, r)
    expect(r.uncaptured).toEqual([])
    expect(r.chainsSame).toBe(true)
    expect(r.count[0]).toBe(r.count[1])
    expect(r.kept[0]).toEqual(r.kept[1])
    expect(r.alike[0]).toEqual(r.alike[1])
    for (const t of r.tracks) {
      expect(t.model[0]).toBe(t.model[1])
      if (t.matrices === undefined) continue
      expect(t.heldSame).toBe(true)
      expect(t.steps).toBeLessThanOrEqual(stepBound)
    }
    if (power === 'low-power') {
      expect(r.cost.align.longestGpu).toBeLessThan(100)
      expect(r.cost.card.longestGpu).toBeLessThan(100)
      expect(r.cost.chains!.longestGpu).toBeLessThan(100)
    }
  })
})
