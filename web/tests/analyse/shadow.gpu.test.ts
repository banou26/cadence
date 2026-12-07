/// <reference types="node" />
import type { Browser, Page } from 'playwright'

import { existsSync } from 'node:fs'
import { join } from 'node:path'
import { chromium } from 'playwright'
import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'

import { rig, writeResult } from '../rig.ts'

// (wire2) The tab's own analysis in shadow (src/analyse/shadow.ts) on a shot of the reference episode's own file
// ($CADENCE_GOLDEN/ep.mkv) read as the analyst reads it, on both adapters (harness/shadow.ts): every frame's float32
// luma rounds to the half precision luma of the same read, bit for bit; the shot's chains, tracks and order end where
// the reference's run 1877 ends it on its own frames. Shot 204 (frames 20782 to 20795: the identity 0.1153 and a
// translation 0.0978 of 12 holds, "0.32% of the frame holds still, under 0.5%: one moving image", a moved attempt; on
// the tab's frames the reference's own analysis gives the same: analysis1 spec 3); on the 5090 also shot 43 (frames
// 5303 to 5350: the identity 0.0266 and a translation 0.0198, "8.51% of the frame holds still over one moving track",
// with layers switched off as at e5e9bb3 "layers are switched off: " before it, the order `repeat`, the stage `layers`).

const GOLDEN = process.env.CADENCE_GOLDEN ?? ''
const have = GOLDEN !== '' && existsSync(join(GOLDEN, 'ep.mkv'))

type Brief = { model: string, support: number, holds: number }
type Result = {
  lumaOff: number, frames: number, verdict?: string, uncaptured: string[], passes: number, wall: number,
  judged: { stage: string, reason: string, tracks: Brief[], tau?: number, shares?: number[], frames: { read2: number, read3: number, kept: number }, longestGpu: number, paced: { submits: number, paced: number } },
}

let browser: Browser, page: Page
beforeAll(async () => {
  if (!have) return
  const { cdp, url } = rig()
  browser = await chromium.connectOverCDP(cdp, { timeout: 20_000 })
  page = await (browser.contexts()[0] ?? await browser.newContext()).newPage()
  await page.goto(`${url}/harness/shadow.html`, { timeout: 30_000 })
  await page.waitForFunction(() => 'shadow' in window, undefined, { timeout: 30_000 })
})
afterAll(async () => { if (have) { await page?.close(); await browser?.close() } })

const shadowTab = async (power: string, a: number, b: number, fault: boolean | 'uncaught' | 'gone' | 'reread' = false) => await page.evaluate(([p, x, y, f]) => (window as unknown as { shadow: { shadowTab: (p: string, file: string, a: number, b: number, f: boolean | 'uncaught' | 'gone' | 'reread') => Promise<unknown> } }).shadow.shadowTab(p, 'ep.mkv', x, y, f), [power, a, b, fault] as const) as Result

// (wire3, the review of 5c6c457, 10: the test of 240 checked only the constant) a shot of 241 frames reaches the
// shadow's judge: it is `long`, not linked, and its scout's kept cells are all let go
describe.skipIf(!have)('the shadow\'s longest shot, through its judge', () => {
  it('241 frames: long, nothing linked, every cell let go', { timeout: 120_000 }, async () => {
    const r = await page.evaluate(() => (window as unknown as { shadow: { shadowLong: (p: string, n: number) => Promise<unknown> } }).shadow.shadowLong('default', 241)) as { judged: { stage: string, reason: string }, cells: number, freed: number, uncaptured: string[] }
    expect(r.judged.stage).toBe('long')
    expect(r.judged.reason).toMatch(/^241 frames, over 240/)
    expect(r.freed).toBe(r.cells)
    expect(r.uncaptured).toEqual([])
  })
})

describe.skipIf(!have).for(['default', 'low-power'] as const)('the shadow on %s', (power) => {
  it('shot 204: the float32 luma, the tracks, tau and the order: on to the moved attempt', { timeout: 600_000 }, async () => {
    const r = await shadowTab(power, 20782, 20795)
    writeResult(`shadow-204-${power}.json`, r)
    expect(r.uncaptured).toEqual([])
    expect(r.frames).toBe(14)
    expect(r.lumaOff).toBe(0)
    const j = r.judged
    expect(j.stage).toBe('moved')
    expect(j.reason).toMatch(/^0\.\d\d% of the frame holds still, under 0\.5%: one moving image$/)
    expect(j.tracks.map((t) => t.model)).toEqual(['identity', 'translation'])
    expect(Math.abs(j.tracks[1]!.support - 0.0978)).toBeLessThanOrEqual(0.002)
    expect(j.tracks[1]!.holds).toBe(12)
    expect(j.tau).toBeGreaterThanOrEqual(3 / 255)
    expect(j.shares![1]).toBe(1)
    expect(j.shares![0]).toBeLessThan(0.005)
    // what each read kept: the shot's luma from the first read (wire3, cut 2: no second read), then only the frames tau
    // and the evidence read (third)
    expect(j.frames.read2).toBe(0)
    expect(j.frames.kept).toBe(14)
    // (wire3, the review of 5c6c457, 7) every submit of the chains, the tracks and the order waited on the player's word
    expect(j.paced.submits).toBeGreaterThan(20)
    expect(j.paced.paced).toBe(j.paced.submits)
    // (the shadow's own passes of the player's word, counted by the harness: the cards' and its reads')
    expect(r.passes).toBeGreaterThan(j.paced.submits)
    if (power === 'low-power') expect(j.longestGpu).toBeLessThan(100)
  })

  // (wire2, H2) an error of the card while a shot is linked ends that shot's linking, its words kept: here a buffer the
  // card copies from is destroyed (a validation error), so its read-back would have been zeros
  it('an error of the card ends the shot\'s linking: "could not run", never a result made of zeros', { timeout: 600_000 }, async () => {
    const r = await shadowTab(power, 20782, 20795, true)
    writeResult(`shadow-fault-${power}.json`, r)
    expect(r.judged.stage).toBe('failed')
    expect(r.judged.reason).toMatch(/^could not run: /)
    expect(r.judged.tracks).toEqual([])
    expect(r.uncaptured.length).toBeGreaterThan(0)
  })

  // (wire3, the review of 5c6c457, 2) an error the device records uncaught while the shot is linked (an internal error
  // outside the scopes, an earlier submit's error delivered late, the device's loss) ends it too
  it.skipIf(power === 'low-power')('an error recorded uncaught meanwhile ends the shot\'s linking: "could not run"', { timeout: 600_000 }, async () => {
    const r = await shadowTab(power, 20782, 20795, 'uncaught')
    writeResult(`shadow-uncaught-${power}.json`, r)
    expect(r.judged.stage).toBe('failed')
    expect(r.judged.reason).toBe('could not run: an error recorded uncaught')
    expect(r.judged.tracks).toEqual([])
  })

  // (wire3, the review of 5c6c457, 9) a shot no longer wanted (the viewer sought away, the analysis stopped) is given up
  // at the shadow's next submit or read, its buffers let go, no card error: here from its 30th pass of the player's word
  it.skipIf(power === 'low-power')('a shot no longer wanted is given up at its next submit: left', { timeout: 600_000 }, async () => {
    const r = await shadowTab(power, 20782, 20795, 'gone')
    writeResult(`shadow-gone-${power}.json`, r)
    expect(r.judged.stage).toBe('left')
    expect(r.judged.reason).toMatch(/^given up: /)
    expect(r.passes).toBe(30)
    expect(r.uncaptured).toEqual([])
  })

  // (wire3, the review of 7af19b1, B7) the shot linked from the first read's kept luma and from a second read of its
  // own (the fallback): the same stage, reason, tracks' briefs (rounded), tau and shares (the harness's first read, not
  // the analyst's onCard)
  it.skipIf(power === 'low-power')('shot 43 from the luma kept by its first read and from a second read: the same stage, reason, tracks\' briefs, tau and shares', { timeout: 600_000 }, async () => {
    const kept = await shadowTab(power, 5303, 5350)
    const again = await shadowTab(power, 5303, 5350, 'reread')
    writeResult(`shadow-reread-${power}.json`, { kept, again })
    expect(kept.judged.frames.read2).toBe(0)
    expect(again.judged.frames.read2).toBe(48)
    for (const k of ['stage', 'reason', 'tracks', 'tau', 'shares'] as const) expect(again.judged[k]).toEqual(kept.judged[k])
  })

  it.skipIf(power === 'low-power')('shot 43: the shares send it over one moving track, layers switched off: its stage layers', { timeout: 600_000 }, async () => {
    const r = await shadowTab(power, 5303, 5350)
    writeResult(`shadow-43-${power}.json`, r)
    expect(r.uncaptured).toEqual([])
    expect(r.lumaOff).toBe(0)
    expect(r.judged.stage).toBe('layers')
    expect(r.judged.reason).toMatch(/^layers are switched off: \d+\.\d\d% of the frame holds still over one moving track$/)
    expect(r.judged.tracks.map((t) => t.model)).toEqual(['identity', 'translation'])
  })
})
