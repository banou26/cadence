/// <reference types="node" />
import type { Browser, Page } from 'playwright'

import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { chromium } from 'playwright'
import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'

import { entryOf } from '../../src/analyse/oracle.ts'
import { parse, stringify } from '../../src/record/index.ts'
import { rig, writeResult } from '../rig.ts'

// The analyst (src/analyse) in the rig: its worker on the reference episode's own file ($CADENCE_GOLDEN/ep.mkv) with
// the oracle of tests/golden/oracle-ep.json, driven by tests/analyse/page, on both adapters.

const GOLDEN = process.env.CADENCE_GOLDEN ?? ''
const oracle = parse(readFileSync(join(import.meta.dirname, '..', 'golden', 'oracle-ep.json'), 'utf8'))
const have = GOLDEN !== '' && existsSync(join(GOLDEN, 'ep.mkv')) && existsSync(join(GOLDEN, 'oracle-ep.json'))

type Run = {
  entries: { i: number, a: number, b: number, verdict: string, posted: number, kept?: boolean }[]
  opened?: { kept: number }
  ended?: { why: string, wall: number }
  playWall: number
  analyst: { stats: { counts: Record<string, number>, frames: Record<string, number>, spent: Record<string, number>, perFrame: Record<string, number>, longestSubmit: number, uncaptured: string[], probed?: string, ended?: string, info: Record<string, unknown> }, stored: number }
  failures: { analyst?: string }
}

let browser: Browser, page: Page
beforeAll(async () => {
  if (!have) return
  const { cdp, url } = rig()
  browser = await chromium.connectOverCDP(cdp, { timeout: 20_000 })
  page = await (browser.contexts()[0] ?? await browser.newContext()).newPage()
  await page.goto(`${url}/tests/analyse/page/index.html`, { timeout: 30_000 })
  await page.waitForFunction(() => 'cadence' in window, undefined, { timeout: 30_000 })
})
afterAll(async () => { if (have) { await page.close(); await browser.close() } })

const run = async (plan: Record<string, unknown>) =>
  (await page.evaluate((p) => (window as unknown as { cadence: { aheadRun: (x: unknown) => Promise<unknown> } }).cadence.aheadRun(p), plan)) as Run
const dump = () => page.evaluate(() => (window as unknown as { cadence: { storeDump: () => Promise<{ key: string, record: string }[]> } }).cadence.storeDump())

// the play head held 208 s in, just before shot 40 (5107, moved), while the analyst reads ahead
const FROM = 208_000

describe.skipIf(!have)('the store, in this Chrome\'s IndexedDB', () => {
  it('another analysis of the file deleted at open, another file kept, entries at once both kept, an overlap refused', async () => {
    const r = await page.evaluate(() => (window as unknown as { cadence: { storeRules: () => Promise<Record<string, unknown>> } }).cadence.storeRules())
    expect(r.key).toMatch(new RegExp(`^${3 << 20}:34092:[0-9a-f]{64}:hev1:hardware:ahead1$`))
    expect(r.before).toBe(2)
    expect(r.opened).toBe(true)
    expect(r.after).toEqual([r.other])
    expect(r.both).toEqual([5107, 5179])
    expect(r.overlap).toMatch(/overlaps/)
    expect(r.kept).toBe(true)
  })
})

describe.skipIf(!have).for(['default', 'low-power'] as const)('the analyst, %s adapter', (power) => {
  it.skipIf(power === 'low-power')('reads ahead of a held play head: entries in order from it, each the oracle\'s, the scout and the waits spent', { timeout: 300_000 }, async () => {
    const r = await run({ power, from: FROM, pause: 30_000, seconds: 0, store: true, clear: true })
    writeResult(`analyst-ahead-${power}.json`, r)
    expect(r.failures.analyst).toBeUndefined()
    const s = r.analyst.stats
    expect(s.uncaptured).toEqual([])
    const first = oracle.shots.findIndex((x) => (x.first * 1001) / 60 >= FROM)
    expect(r.entries.length).toBeGreaterThanOrEqual(3)
    expect(r.entries.map((e) => e.i)).toEqual(r.entries.map((_, k) => first + k))
    expect(r.entries.filter((e) => e.verdict === 'moved').map((e) => e.i)).toEqual([40, 44, 45].filter((i) => i < first + r.entries.length))
    // the scout and its seeds ran for real; each wait is the table's, a source frame
    expect(s.frames.seeded).toBeGreaterThan(0)
    expect(s.perFrame.seedsGpu).toBeGreaterThan(0)
    expect(s.perFrame.cuts).toBeCloseTo(0.3, 5)
    expect(s.perFrame.link).toBeCloseTo(13.5, 5)
    // the moved attempt's shot read a second time: shot 40 (72 frames) at least
    expect(s.perFrame.attempt).toBeCloseTo(10, 5)
    expect(s.frames.again).toBeGreaterThanOrEqual(72)
    expect(s.perFrame.again).toBeGreaterThan(4)
    // the store holds every entry, each the oracle's to the bit
    const stored = await dump()
    expect(stored.length).toBe(1)
    const kept = parse(stored[0]!.record)
    expect(kept.made.by).toBe('tab')
    expect(stringify({ ...kept, shots: kept.shots })).toBe(stringify({ ...kept, shots: r.entries.map((e) => entryOf(oracle.shots[e.i]!)) }))
    // opened again: what the store kept comes first, and is not analysed again
    const again = await run({ power, from: FROM, pause: 8000, seconds: 0, store: true })
    writeResult(`analyst-again-${power}.json`, again)
    expect(again.opened?.kept).toBe(kept.shots.length)
    const keptEntries = again.entries.filter((e) => e.kept)
    expect(keptEntries.map((e) => e.a)).toEqual(kept.shots.map((x) => x.frames[0]))
    const fresh = again.entries.filter((e) => !e.kept)
    expect(fresh.every((e) => e.i >= first + kept.shots.length)).toBe(true)
  })

  it.skipIf(power === 'default')('on the integrated GPU it ends itself by the seeds\' cost within 10 s of Play, every submit under 100 ms', { timeout: 180_000 }, async () => {
    const r = await run({ power, from: 0, pause: 0, seconds: 20 })
    writeResult(`analyst-weak-${power}.json`, r)
    expect(r.failures.analyst).toBeUndefined()
    expect(r.ended?.why).toMatch(/seeds cost/)
    expect(r.ended!.wall - r.playWall).toBeLessThan(10_000)
    expect(r.analyst.stats.longestSubmit).toBeLessThan(100)
    expect(r.analyst.stats.uncaptured).toEqual([])
  })
})
