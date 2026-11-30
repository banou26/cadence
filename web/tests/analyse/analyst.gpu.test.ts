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
  // a read-back in Chrome's GPU process), and on a starved CPU the cores. The player tells the analyst to hold while it
  // is short (starts, seeks, its slack under LOW until it has made all it may); in `busy` mode also while it works.
  // Each read of the analyst begun inside such a period (40 ms after it began: the word's way and a read begun, 36 ms
  // at most measured at load 16) is counted. Five seeks in 20 s of play, so that the player is short a fifth of the time.
  it.skipIf(power === 'low-power')('beside a playing player it holds while the player is short, inside a shot, and goes on', { timeout: 420_000 }, async () => {
    const plan = { power, player: 'record-ep.json', from: FROM, pause: 0, seeks: [212_000, 230_000, 215_000, 240_000, 225_000], after: 4000 }
    type Settled = { work: [number, number][], asked: [number, boolean][] }
    const settled = (r: Run) => (r.player as unknown as { settled: Settled }).settled
    // the periods [from, to] of a list of changes, and of work
    const periods = (asked: [number, boolean][]) => {
      const out: [number, number][] = []
      let from: number | undefined
      for (const [t, h] of asked) {
        if (h && from === undefined) from = t
        if (!h && from !== undefined) { out.push([from, t]); from = undefined }
      }
      if (from !== undefined) out.push([from, Infinity])
      return out
    }
    const within = (starts: number[], spans: [number, number][], grace: number) => {
      let inside = 0, j = 0
      for (const t of starts) {
        while (j < spans.length && spans[j]![1] < t) j++
        const w = spans[j]
        if (w && w[0] + grace <= t && t <= w[1]) inside++
      }
      return { inside, reads: starts.length, share: starts.length ? inside / starts.length : 1 }
    }
    const yields = await run(plan)
    writeResult(`analyst-yield-${power}.json`, yields)
    expect(yields.failures.analyst).toBeUndefined()
    const y = within(yields.analyst.starts?.reads ?? [], periods(settled(yields).asked), 40)
    // (a player at the end of its means, always at work, holds it until it has made all it may: under load it reads
    // little)
    expect(y.reads).toBeGreaterThan(50)
    expect(y.share).toBeLessThan(0.03)
    // its probe began only once the player had made its start (on one core the probe beside the player's start made
    // outputs late): 2 s after the player first let go
    const stats = yields.analyst.stats as unknown as { opened: number, marks: Record<string, number> }
    const release = settled(yields).asked.find(([, h]) => !h)![0]
    expect(stats.opened + stats.marks['probe begun']!).toBeGreaterThanOrEqual(release + 1990)
    // it held (inside shots too: a seek lands in one), and it went on: entries posted after
    expect((yields.analyst.stats as unknown as { held: { holds: number } }).held.holds).toBeGreaterThanOrEqual(5)
    expect(yields.entries.length).toBeGreaterThanOrEqual(2)
    // the control, as before ahead2 (no channel): it reads on while the player is short
    const not = await run({ ...plan, yield: 'none' })
    const n = within(not.analyst.starts?.reads ?? [], periods(settled(not).asked), 40)
    expect(n.share).toBeGreaterThan(0.1)
    // `busy`: its reads also fall where the player does not work: under 25% of them begun in its work (measured 8.8% in
    // steady play, 17.4% with these seeks: the word comes 3 ms after the work begins at the median, 18 at the 95th
    // percentile, when a read of the analyst's has begun); the control over 30% (measured 54 and 61%)
    const busy = await run({ ...plan, yield: 'busy' })
    expect(within(busy.analyst.starts?.reads ?? [], settled(busy).work, 2).share).toBeLessThan(0.25)
    expect(within(not.analyst.starts?.reads ?? [], settled(not).work, 2).share).toBeGreaterThan(0.3)
    // late no more than alone; the bound of its loop: under 0.8 of a frame (the rule aims at LOOP, 0.6; measured 19 to
    // 31 ms on 1 to 16 cores, with no rule up to 37), or, where the player alone is over 0.6 of a frame already (a
    // loaded machine, these seeks), under 1.35 times its loop alone
    const alone = await run({ ...plan, noAnalyst: true })
    writeResult(`analyst-yield-alone-${power}.json`, alone)
    const loop = (r: Run) => (r.player as unknown as { final: { loop: number } }).final.loop
    const frame = 1001 / 24
    expect(yields.player!.final.totals.late).toBeLessThanOrEqual(alone.player!.final.totals.late)
    expect(loop(yields)).toBeLessThan(loop(alone) > 0.6 * frame ? 1.35 * loop(alone) : 0.8 * frame)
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
