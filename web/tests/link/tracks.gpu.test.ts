/// <reference types="node" />
import type { Browser, Page } from 'playwright'

import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { chromium } from 'playwright'
import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'

import { onBoth, rig, writeResult } from '../rig.ts'
import { GOLDEN, TRACK_CASES } from './tracks-golden.ts'

// The tracks on the card (src/link/tracks.ts, measure.ts, src/wgsl/measure.wgsl, tracks.wgsl) against the reference's
// golden shots (web/tools/analysis.py tracks), on both adapters, at the equality of slice 4 (analysis1 spec 2.3): fed
// the reference's inputs every pair motion of _motions within 0.02 px at the corners, every vote within 1e-4; fed the
// reference's chains, candidates and luma, every track's model, held frames and verdicts the reference's, its matrices
// within 0.05 px, _misses within 0.01 px, _redrawn and _zoomed within 0.002, the join's decisions the reference's.
// (link3, the lead's decision of 2026-12-05 on link2's stop mark) A shot whose reference's own tracks move by more than
// 0.01 px when only the chunking of _measure's jobs changes (its chosen points are a chunk's union: web/tools/
// analysis.py spread, `spread.json` beside the case) holds its matrices within ITS SPREAD PLUS 0.05 px; nothing else is
// loosened. (wire2, T5: the lead's decision refined) Each FRAME's matrices within 0.05 px plus that frame's own spread
// (`frames apart`), each STEP within 0.25 px plus that step's own spread (`each step apart`, a frame's step the difference
// of two frames' corner shifts): a shot's one largest spread no longer widens every frame of it. A shot whose chunkings
// differ in more than the matrices takes 0.05 and 0.25; a spread.json of the tool before (no spread a frame recorded)
// gives every frame the shot's spread, as link3's rule did. The titles name each shot's widest frame and step bound and
// how many frames and steps are held over 0.5 px.

// ONE SHOT IS NAMED, for the lead: 1877-27404 (the zoom) does not hold its frames' own spreads: 46 of its 192 frames
// on the 5090 (32 on the AMD part, all among the 46) lie up to 0.377 px from the reference's where the reference's own
// chunkings move that frame by at most 0.297 (1.88 times a frame's bound at worst, frames 72 to 125). Those 46 frames
// of its similarity track (track 1) keep the shot's spread (0.666 px) plus 0.05 until the lead decides (its tracks are
// to be made steady in the reference: steady2); every other frame and track of it holds its own, and its steps theirs.
// (wire3, the review of 5c6c457, 10: the exception covered every frame and track of the shot)
const NAMED: Record<string, { track: number, frames: number[] }> = {
  '1877-27404': { track: 1, frames: [...Array.from({ length: 38 }, (_, k) => 72 + k), 112, 119, 120, 121, 122, 123, 124, 125] },
}

type Spread = { spread: number | null, 'step spread': number | null, tracks: { 'frames apart'?: number[] | null, 'each step apart'?: number[] | null }[] }
/** A shot's bounds a frame and a step, a track (empty: 0.05 and 0.25 everywhere). */
const boundsOf = (name: string, frames: number) => {
  const f = join(GOLDEN, 'link', name, 'spread.json')
  if (!existsSync(f)) return []
  const doc = JSON.parse(readFileSync(f, 'utf8')) as Spread
  const shot = (x: number | null, base: number) => (x !== null && x > 0.01 ? x + base : base)
  const named = NAMED[name]
  return doc.tracks.map((t, i) => ({
    frames: t['frames apart'] !== undefined ? t['frames apart']?.map((x, n) => (named?.track === i && named.frames.includes(n) ? shot(doc.spread, 0.05) : 0.05 + x)) : Array.from({ length: frames }, () => shot(doc.spread, 0.05)),
    steps: t['each step apart'] !== undefined ? t['each step apart']?.map((x) => 0.25 + x) : Array.from({ length: frames - 1 }, () => shot(doc['step spread'], 0.25)),
  }))
}
const WHOLE = TRACK_CASES.map((name) => {
  const tracks = boundsOf(name, (JSON.parse(readFileSync(join(GOLDEN, 'link', name, 'case.json'), 'utf8')) as { n: number }).n)
  const frames = tracks.flatMap((t) => t.frames ?? []), steps = tracks.flatMap((t) => t.steps ?? [])
  const over = (xs: number[]) => xs.filter((x) => x > 0.5).length
  return {
    name, tracks,
    wide: `each frame within 0.05 px plus its own spread (widest ${Math.max(0.05, ...frames).toFixed(3)}, ${over(frames)} frames over 0.5)`,
    wideStep: `within 0.25 px plus its own spread (widest ${Math.max(0.25, ...steps).toFixed(3)}, ${over(steps)} steps over 0.5)`,
  }
})

// (order1, the lead's budget of 2026-12-06: the file took 48 minutes of a gate, 2,830 s of them on the integrated GPU)
// All 24 shots on the 5090 (306 s). On the integrated GPU a named subset (about 600 s), all of it with
// CADENCE_TRACKS_ALL=1 for a deliberate run: estimate fed the reference's chains on 1881-3745 (the heaviest: the
// longest shot, 356 frames, three tracks solved, and the card's heaviest submit, 76 ms of the 100 allowed), 1877-27404
// (the zoom, the one shot that takes the wider bounds) and 1877-29984 (the only golden shot whose tracks join: _alike
// true, solved again); every measurement and the tab's own chains on 27404 (its steps, the one shot over 0.25 px).
const ALL = process.env.CADENCE_TRACKS_ALL === '1'
const SLOW = { parts: ['1877-27404'], whole: ['1881-3745', '1877-27404', '1877-29984'], own: ['1877-27404'] }

let browser: Browser, page: Page
beforeAll(async () => {
  const { cdp, url } = rig()
  browser = await chromium.connectOverCDP(cdp, { timeout: 20_000 })
  page = await (browser.contexts()[0] ?? await browser.newContext()).newPage()
  await page.goto(`${url}/harness/tracks.html`, { timeout: 30_000 })
  await page.waitForFunction(() => 'tracks' in window, undefined, { timeout: 30_000 })
})
afterAll(async () => { await page?.close(); await browser?.close() })

type Entries = Record<'strictFields' | 'heldCells' | 'alignCells' | 'alignPairs' | 'tracksParts' | 'tracksWhole' | 'tracksOwn' | 'measureEdge' | 'searchWide' | 'searchMask' | 'searchPartitions' | 'alignStale', (...a: unknown[]) => unknown>
const call = async <T>(name: keyof Entries, ...args: unknown[]) =>
  (await page.evaluate(([n, a]) => ((window as unknown as { tracks: Entries }).tracks[n as keyof Entries])(...(a as unknown[])), [name, args] as const)) as T

type Parts = { measures: number, measureLargest: number, refinedLargest: number, holds: number, holdsRel: number, voteLargest: number, searches: number, searchesSame: number, searchLargest: number, freeOff: number, leastOff: number, heldOff: number, carryLargest: number, uncaptured: string[] }
type Cost = { align: { longestGpu: number }, card: { longestGpu: number, submits: number, awaited: number }, chains?: { longestGpu: number } }
type Whole = {
  count: [number, number], tracks: { model: [string, string], support: [number, number], matrices?: number, steps?: number, frames?: number[], stepsEach?: number[], heldSame?: boolean }[],
  kept: [boolean[], boolean[]], alike: [boolean[], boolean[]], tests: Record<'misses' | 'redrawn' | 'zoomed', [number[], number[]]>, identity: [number, number], cost: Cost, uncaptured: string[]
}

onBoth('stationary cells', (power) => {
  it.for([false, true])('reads only the needed strict weights after a dense grid, full luma %s', { timeout: 60_000 }, async (full) => {
    const r = await call('strictFields', power, full)
    expect(r).toEqual({ held: [1, 0, 0, 1], share: [0.2, 0, 0, 0.2], uncaptured: [] })
  })

  it.for([false, true])('keeps point votes separate from the 12-point rule with full luma %s', { timeout: 60_000 }, async (full) => {
    const r = await call('heldCells', power, full)
    expect(r).toEqual({ values: [1, 0, 0.5, 0, 1, 0, 1, 1, 15 / 16], uncaptured: [] })
  })
})

onBoth('the packed search mask', (power) => {
  it('chooses the same points from expanded, compressed and mixed weights', { timeout: 120_000 }, async () => {
    const r = await call<{ full: number[], results: number[][], uncaptured: string[] }>('alignCells', power)
    expect(r.uncaptured).toEqual([])
    expect(r.full).toHaveLength(18)
    expect(r.full.every(Number.isFinite)).toBe(true)
    expect(r.full[2]).toBeGreaterThan(0.4)
    expect(r.results).toEqual([r.full, r.full, r.full, r.full])
  })

  it('refines and measures distinct pairs as it does each one alone', { timeout: 120_000 }, async () => {
    const r = await call<{ together: number[][], separate: number[][], uncaptured: string[] }>('alignPairs', power)
    expect(r.uncaptured).toEqual([])
    expect(r.together).toHaveLength(8)
    expect(r.together.flat().every(Number.isFinite)).toBe(true)
    expect(r.together.map((m) => Math.sign(m[2]!))).toEqual([1, 1, -1, 1, 1, -1, -1, 1])
    expect(r.together).toEqual(r.separate)
  })

  it('writes every alignment weight and cell share on both axes and ties', { timeout: 120_000 }, async () => {
    const result = await call('searchPartitions', power)
    expect(result).toEqual({ free: [2008, 2016, 2048], off: 0, uncaptured: [] })
  })
  it.for([false, true])('matches every point and clears old words with full luma %s', { timeout: 60_000 }, async (full) => {
    const result = await call('searchMask', power, full)
    expect(result).toEqual({ points: 320, free: [320, 0, 320], off: 0, reads: 3, uncaptured: [] })
  })
})

// (wire2, T6) the integrated GPU's subset names golden shots only: a name misspelt or gone would run nothing there
describe.skipIf(!TRACK_CASES.length)('the integrated GPU\'s subset', () => {
  it('names golden shots only', () => {
    for (const names of [...Object.values(SLOW), Object.keys(NAMED)]) expect(names.filter((n) => !TRACK_CASES.includes(n))).toEqual([])
  })
})

onBoth('the tracks', (power) => {
  // shot by shot, so that the page reads its files once (harness/golden.ts)
  for (const { name, tracks: bounds, wide, wideStep } of WHOLE) {
    const runs = (kind: keyof typeof SLOW) => ALL || power === 'default' || SLOW[kind].includes(name)
    if (runs('parts')) it(`${name}: every measurement fed the reference's inputs`, { timeout: 1_800_000 }, async () => {
      const r = await call<Parts>('tracksParts', power, name)
      writeResult(`tracks-parts-${name}-${power}.json`, r)
      expect(r.uncaptured).toEqual([])
      expect(r.measureLargest).toBeLessThanOrEqual(0.02)
      expect(r.refinedLargest).toBeLessThanOrEqual(0.02)
      expect(r.voteLargest).toBeLessThanOrEqual(1e-4)
      expect(r.heldOff).toBe(0)
      // (wire2, T1) every _holds the tool recorded (holds.json: no shot of link3's 24 calls it; 1877-894 and 1877-3294 do,
      // 2 and 18 times) the reference's within 1e-6 of itself: a float32 sum of 8,100 parts in another order (measured:
      // 1.0e-7 at most)
      expect(r.holdsRel).toBeLessThanOrEqual(1e-6)
      // (wire3, the review of 5c6c457, 10) as many _holds as the tool recorded, and the two shots added for them have some
      const recorded = existsSync(join(GOLDEN, 'link', name, 'holds.json')) ? (JSON.parse(readFileSync(join(GOLDEN, 'link', name, 'holds.json'), 'utf8')) as { holds: unknown[] }).holds.length : 0
      expect(r.holds).toBe(recorded)
      if (name === '1877-894' || name === '1877-3294') expect(r.holds).toBeGreaterThan(0)
      expect(r.carryLargest).toBeLessThanOrEqual(1.2e-7)
      expect(r.searchesSame).toBe(r.searches)
      expect(r.searchLargest).toBeLessThanOrEqual(0.02)
      // (order1) each search's free points the reference's, and the ones under `least` stopped there
      expect(r.freeOff).toBe(0)
      expect(r.leastOff).toBe(0)
    })

    if (runs('whole')) it(`${name}: estimate after the chains fed the reference's chains, candidates and luma, its matrices ${wide}`, { timeout: 1_800_000 }, async () => {
      const r = await call<Whole>('tracksWhole', power, name)
      writeResult(`tracks-whole-${name}-${power}.json`, r)
      expect(r.uncaptured).toEqual([])
      expect(r.count[0]).toBe(r.count[1])
      expect(r.kept[0]).toEqual(r.kept[1])
      expect(r.alike[0]).toEqual(r.alike[1])
      r.tracks.forEach((t, i) => {
        expect(t.model[0]).toBe(t.model[1])
        expect(t.support[0]).toBe(t.support[1])
        if (t.frames === undefined) return
        expect(t.heldSame).toBe(true)
        t.frames.forEach((d, n) => expect(d).toBeLessThanOrEqual(bounds[i]?.frames?.[n] ?? 0.05))
      })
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

    // fed the tab's own chains (link1's, of the reference's candidates and luma): the same tracks found, every step
    // within 0.25 px
    if (runs('own')) it(`${name}: estimate after the tab's own chains: the same tracks, every step ${wideStep}`, { timeout: 1_800_000 }, async () => {
      const r = await call<Whole & { chainsSame: boolean }>('tracksOwn', power, name)
      writeResult(`tracks-own-${name}-${power}.json`, r)
      expect(r.uncaptured).toEqual([])
      expect(r.chainsSame).toBe(true)
      expect(r.count[0]).toBe(r.count[1])
      expect(r.kept[0]).toEqual(r.kept[1])
      expect(r.alike[0]).toEqual(r.alike[1])
      r.tracks.forEach((t, i) => {
        expect(t.model[0]).toBe(t.model[1])
        if (t.stepsEach === undefined) return
        expect(t.heldSame).toBe(true)
        t.stepsEach.forEach((d, k) => expect(d).toBeLessThanOrEqual(bounds[i]?.steps?.[k] ?? 0.25))
      })
      if (power === 'low-power') {
        expect(r.cost.align.longestGpu).toBeLessThan(100)
        expect(r.cost.card.longestGpu).toBeLessThan(100)
        expect(r.cost.chains!.longestGpu).toBeLessThan(100)
      }
    })
  }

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

  // (wire2, H3) every submit of the alignments awaited and timed, only a full quarter can price another chunk: a
  // whole frame's sums after a small region's alignment stay within the aim on the integrated GPU (851 ms when packed by
  // the small one's)
  it('the alignments: every submit awaited and timed, a small region cannot set a full quarter\'s cost', { timeout: 300_000 }, async () => {
    type S = { submits: number, timed: number, reads: number, corrected: number, longestGpu: number, quarter?: number }
    const r = await call<{ before: S, after: S, samePipeline: boolean, uncaptured: string[] }>('alignStale', power)
    writeResult(`tracks-align-stale-${power}.json`, r)
    expect(r.uncaptured).toEqual([])
    // (wire2, H5) a pipeline made once a device
    expect(r.samePipeline).toBe(true)
    expect(r.before.quarter).toBeUndefined()
    expect(r.after.quarter).toBeGreaterThan(0)
    // every submit timed (before, the 16 chunks went untimed in the read-back's own submit); (wire3, cut 1) the read-back
    // copied in a group's last submit: none of its own
    expect(r.after.timed - r.before.timed).toBeGreaterThan(0)
    expect(r.after.timed - r.before.timed).toBe(r.after.submits - r.before.submits)
    expect(r.after.reads - r.before.reads).toBeGreaterThan(0)
    if (power === 'low-power') expect(r.after.longestGpu).toBeLessThan(100)
  })
})
