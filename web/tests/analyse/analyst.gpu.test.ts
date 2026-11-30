/// <reference types="node" />
import type { Browser, Page } from 'playwright'

import { existsSync, readFileSync, statSync } from 'node:fs'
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
const haveYn = GOLDEN !== '' && existsSync(join(GOLDEN, 'yn.mkv')) && existsSync(join(GOLDEN, 'oracle-yn.json'))

type Run = {
  entries: { i: number, a: number, b: number, verdict: string, posted: number, kept?: boolean }[]
  opened?: { kept: number }
  ended?: { why: string, wall: number }
  playWall: number
  analyst: { starts?: { reads: number[], gate: [number, boolean][] }, stats: { counts: Record<string, number>, frames: Record<string, number>, spent: Record<string, number>, perFrame: Record<string, number>, longestSubmit: number, uncaptured: string[], probed?: string, ended?: string, info: Record<string, unknown>, bytes: number }, stored: number }
  failures: { analyst?: string }
  player?: { final: { convertedAt: number[], totals: { late: number, dropped: number } } }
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

  // check-ahead1: on a starved CPU (one core) the analyst's own walk of the whole file made the player late at the
  // start (193 and 277 late outputs, all during that walk); beside a player it takes the player's index
  it.skipIf(power === 'low-power')('beside a player it walks no index of its own: it reads its frames\' bytes, not the file', { timeout: 300_000 }, async () => {
    const size = statSync(join(GOLDEN, 'ep.mkv')).size
    const r = await run({ power, player: 'record-ep.json', from: FROM, pause: 20_000, seconds: 0, canvas: false })
    writeResult(`analyst-index-${power}.json`, r)
    expect(r.failures.analyst).toBeUndefined()
    const first = oracle.shots.findIndex((x) => (x.first * 1001) / 60 >= FROM)
    expect(r.entries.length).toBeGreaterThanOrEqual(2)
    expect(r.entries.map((e) => e.i)).toEqual(r.entries.map((_, k) => first + k))
    // its frames and the store's key: a few hundred MiB at most, where the walk reads the whole 2.9 GB
    expect(r.analyst.stats.bytes).toBeGreaterThan(0)
    expect(r.analyst.stats.bytes).toBeLessThan(size / 4)
    // the control: told to read its own, it walks the whole file
    const own = await run({ power, player: 'record-ep.json', from: FROM, pause: 12_000, seconds: 0, canvas: false, ownIndex: true })
    expect(own.analyst.stats.bytes).toBeGreaterThanOrEqual(size)
  })

  // check-ahead1: opened again, the player gave its first pictures before the store's entries came, and a moved shot in
  // its first second played at source timing; it now waits for the store's answer. Yani Neko's first moved shot (frames
  // 132 to 239) is due 5.5 s in: the store's answer held back 8 s, the player would have passed it
  it.skipIf(power === 'low-power' || !haveYn)('opened again, the player waits for the store: a kept shot in its first seconds converts', { timeout: 420_000 }, async () => {
    const yn = { file: 'yn.mkv', oracle: 'oracle-yn.json' }
    const filled = await run({ ...yn, power, pause: 45_000, seconds: 0, store: true, clear: true })
    expect(filled.failures.analyst).toBeUndefined()
    expect(filled.entries.some((e) => e.a === 132 && e.verdict === 'moved')).toBe(true)
    const held = await run({ ...yn, power, player: 'grow', store: true, seconds: 10, canvas: false, relayDelay: 8000 })
    expect(held.opened?.kept).toBeGreaterThanOrEqual(2)
    expect(held.player!.final.convertedAt).toContain(132)
    // the control: not held, the same late answer finds the shot passed
    const not = await run({ ...yn, power, player: 'grow', store: true, seconds: 10, canvas: false, relayDelay: 8000, noHold: true })
    expect(not.player!.final.convertedAt).not.toContain(132)
  })

  // ahead2: what the analyst takes from the player is the path of a frame's whole reads (a copyTo of a hardware frame,
  // a read-back in Chrome's GPU process): beside the player its reads go where the player's work is not. Each read of
  // the analyst begun inside a period of the player's producer at work (2 ms after it began: the message's way) is
  // counted; told to yield, under 15% of its reads (measured 8.8%: the word comes 3 ms after the work begins at the
  // median, 18 at the 95th percentile, when a read of the analyst's has begun); as before ahead2 (no channel), the
  // control, over 30% (measured 54 and 61%).
  it.skipIf(power === 'low-power')('beside a playing player its reads fall where the player does not work; it holds and goes on', { timeout: 300_000 }, async () => {
    const plan = { power, player: 'record-ep.json', from: FROM, pause: 0, seconds: 25 }
    const inWork = (r: Run) => {
      const work = (r.player as unknown as { settled: { work: [number, number][] } }).settled.work
      const starts = r.analyst.starts?.reads ?? []
      let inside = 0, j = 0
      for (const t of starts) {
        while (j < work.length && work[j]![1] < t) j++
        const w = work[j]
        if (w && w[0] + 2 <= t && t <= w[1]) inside++
      }
      return { inside, reads: starts.length, share: starts.length ? inside / starts.length : 1 }
    }
    const yields = await run(plan)
    writeResult(`analyst-yield-${power}.json`, yields)
    expect(yields.failures.analyst).toBeUndefined()
    const y = inWork(yields)
    expect(y.reads).toBeGreaterThan(200)
    expect(y.share).toBeLessThan(0.15)
    // it held, and it went on: entries posted after its holds
    expect((yields.analyst.stats as unknown as { held: { holds: number } }).held.holds).toBeGreaterThan(10)
    expect(yields.entries.length).toBeGreaterThanOrEqual(2)
    expect(yields.player!.final.totals.late).toBe(0)
    const not = await run({ ...plan, yield: 'none' })
    const n = inWork(not)
    expect(n.reads).toBeGreaterThan(200)
    expect(n.share).toBeGreaterThan(0.3)
    // the bound of its loop: beside the analyst told to yield, at most 1.35 times its loop alone in the same minutes
    // (measured 0.99 to 1.29 on 1 to 16 cores; as before ahead2, 1.15 to 1.62), and under 0.8 of a frame
    const alone = await run({ ...plan, noAnalyst: true })
    const loop = (r: Run) => (r.player as unknown as { final: { loop: number } }).final.loop
    expect(loop(yields)).toBeLessThan(1.35 * loop(alone))
    expect(loop(yields)).toBeLessThan(0.8 * (1001 / 24))
    expect(alone.player!.final.totals.late).toBe(0)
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
