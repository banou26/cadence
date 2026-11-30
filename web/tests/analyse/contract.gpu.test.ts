/// <reference types="node" />
import type { Browser, Page } from 'playwright'
import type { Record as Rec, Shot } from '../../src/record/index.ts'

import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { chromium } from 'playwright'
import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'

import { entryOf } from '../../src/analyse/oracle.ts'
import { parse, stringify } from '../../src/record/index.ts'
import { rig, writeResult } from '../rig.ts'

// One mode a shot, with the tab's own cuts (band1), through the whole analyst and the whole player in the rig (their
// workers, driven by tests/analyse/page as the owner's page drives them): (a) after twenty seeks over the reference
// episode every entry in the store has both bounds the reference's and is slice 1's entry of that shot to the bit, and
// none is for a stretch that begins at a key frame inside a shot; (b) a shot never changes mode after its first output,
// an entry that comes while its shot plays included, the race driven both ways; (c) where the tab adds or misses a cut
// (Log Horizon), no entry spans that cut, begins at it or ends just before it.

const GOLDEN = process.env.CADENCE_GOLDEN ?? ''
const have = (f: string) => GOLDEN !== '' && existsSync(join(GOLDEN, f))
const ep = parse(readFileSync(join(import.meta.dirname, '..', 'golden', 'oracle-ep.json'), 'utf8'))

type Log = { a: number, b: number, i: number, verdict: string }
type Run = {
  entries: { i: number, a: number, b: number, verdict: string }[]
  stored?: { key: string, record: string }[]
  analyst?: { stats: { cuts: number[], counts: Record<string, number>, uncaptured: string[] }, log: Log[] }
  player?: { final: { totals: { late: number, dropped: number }, converted: unknown[] }, settled: { screens: { first: number[][] } } }
  failures: { analyst?: string, player?: string }
  injected?: { i: number, at: number, media: number }[]
}

let browser: Browser, page: Page
beforeAll(async () => {
  if (!have('ep.mkv')) return
  const { cdp, url } = rig()
  browser = await chromium.connectOverCDP(cdp, { timeout: 20_000 })
  page = await (browser.contexts()[0] ?? await browser.newContext()).newPage()
  await page.goto(`${url}/tests/analyse/page/index.html`, { timeout: 30_000 })
  await page.waitForFunction(() => 'cadence' in window, undefined, { timeout: 30_000 })
})
afterAll(async () => { if (have('ep.mkv')) { await page.close(); await browser.close() } })

const run = async (plan: Record<string, unknown>) =>
  (await page.evaluate((p) => (window as unknown as { cadence: { aheadRun: (x: unknown) => Promise<unknown> } }).cadence.aheadRun(p), plan)) as Run

/** A shot's entry as text, to the bit (its tracks' doubles included). */
const textOf = (r: Rec, s: Shot) => stringify({ ...r, shots: [s] })

/** Every entry: both bounds a shot of the reference's, and that shot's entry of slice 1 to the bit. */
const entriesHold = (oracle: Rec, shots: Shot[]) => {
  const by = new Map(oracle.shots.map((s) => [`${s.frames[0]} ${s.frames[1]}`, s]))
  const wrong = shots.filter((s) => {
    const ref = by.get(`${s.frames[0]} ${s.frames[1]}`)
    return !ref || textOf(oracle, s) !== textOf(oracle, entryOf(ref, s.why === 'unreadable'))
  })
  return wrong.map((s) => s.frames)
}

describe.skipIf(!have('ep.mkv'))('one mode a shot, the tab\'s own cuts, default adapter', () => {
  it('(a) twenty seeks over the episode: every entry in the store the reference\'s shot and slice 1\'s entry; none from a key frame inside a shot', { timeout: 900_000 }, async () => {
    const last = ep.shots.at(-1)!
    const duration = ((last.first + last.outputs) * 1000 * ep.fpsOut[1]) / ep.fpsOut[0]
    const seeks = Array.from({ length: 20 }, (_, k) => Math.round(((k + 0.5) * duration) / 20))
    // after each seek 3 s of play, then 12 s paused: a new place plays at its source's timing for its first seconds by
    // design (the analyst needs its lead), so each place is paused for the analyst to work at it
    const r = await run({ player: 'grow', from: 0, pause: 3000, seeks, after: 3000, pauseFor: 12_000, store: true, clear: true, dump: true, canvas: false })
    writeResult('contract-seeks.json', { ...r, stored: undefined })
    expect(r.failures).toEqual({})
    const stored = r.stored!.flatMap((x) => parse(x.record).shots)
    // the case is exercised: entries posted after the seeks, and stretches begun at a key frame no cut known
    expect(stored.length).toBeGreaterThanOrEqual(20)
    expect(entriesHold(ep, stored)).toEqual([])
    expect(entriesHold(ep, r.entries.map((e) => stored.find((s) => s.frames[0] === e.a && s.frames[1] === e.b) ?? { frames: [e.a, e.b], first: 0, outputs: 0, verdict: 'repeat' }))).toEqual([])
    const log = r.analyst!.log
    const refCut = new Set(ep.shots.map((s) => s.frames[0]))
    const restarts = log.filter((x) => x.verdict === 'restart')
    expect(restarts.length).toBeGreaterThanOrEqual(1)
    // a stretch from a key frame inside a shot: no entry begins there (none can: it is no bound of the reference's)
    const inside = restarts.filter((x) => !refCut.has(x.a))
    for (const x of inside) expect(stored.filter((s) => s.frames[0] === x.a)).toEqual([])
    // (the player's late outputs are other tests' subject: kept in the result, a load of 28 made 67 at one seek)
  })

  // shot 40 (frames 5107 to 5178, moved): its first output due at 213.0 s; the player decides a shot when its producer
  // reaches it, up to its lead (a second) ahead of the play head
  const s40 = ep.shots[40]!
  const due = (s40.first * 1000 * ep.fpsOut[1]) / ep.fpsOut[0]
  /** The pictures shown over shot 40's outputs (its first and last two left out: the bounds' own pictures): converted
   * ones last one output, a source frame two or three. */
  const modesOf = (r: Run) => {
    const rows = r.player!.settled.screens.first.filter((x) => x[2]! >= s40.first + 2 && x[2]! < s40.first + s40.outputs - 2 && x[3]! >= 0)
    return { rows: rows.length, converted: rows.filter((x) => x[4]! - x[3]! === 1).length }
  }
  it('(b) an entry that comes before its shot is reached converts it whole; one that comes later leaves it whole at its source\'s timing', { timeout: 600_000 }, async () => {
    const out: { at: number, media?: number, rows: number, converted: number }[] = []
    for (const lead of [2500, 1800, 1300, 1000, 700, 400, 0, -600]) {
      const r = await run({ player: 'grow', noAnalyst: true, from: due - 5000, pause: 2000, seconds: 9, every: 40, canvas: false, inject: [{ i: 40, at: due - lead }] })
      expect(r.failures).toEqual({})
      const m = modesOf(r)
      out.push({ at: lead, media: r.injected?.[0]?.media, ...m })
      // the shot was played, and in one mode over all its outputs
      expect(m.rows).toBeGreaterThan(60)
      expect([0, m.rows]).toContain(m.converted)
    }
    writeResult('contract-race.json', out)
    // the race went both ways: converted when the entry came early, at its source's timing when it came late
    expect(out[0]!.converted).toBe(out[0]!.rows)
    expect(out.at(-1)!.converted).toBe(0)
    // and after a seek back, the entry kept converts the shot whole
    const back = await run({ player: 'grow', noAnalyst: true, from: due - 5000, pause: 2000, seeks: [due + 1000, due - 4000], after: 8000, every: 40, canvas: false, inject: [{ i: 40, at: due + 500 }] })
    const m = modesOf(back)
    writeResult('contract-back.json', { injected: back.injected, ...m })
    expect(m.rows).toBeGreaterThan(60)
    expect(m.converted).toBe(m.rows)
  })
})

describe.skipIf(!have('lh.mkv') || !have('oracle-lh.json'))('one mode a shot where the tab\'s cuts differ (Log Horizon), default adapter', () => {
  it('(c) no entry spans a cut the tab missed or added, begins at it, or ends just before it', { timeout: 900_000 }, async () => {
    const lh = parse(readFileSync(join(GOLDEN, 'oracle-lh.json'), 'utf8'))
    const refCut = new Set(lh.shots.map((s) => s.frames[0]))
    const ms = (f: number) => (f * 1000 * lh.fpsIn[1]) / lh.fpsIn[0]
    const out: unknown[] = []
    let differing = 0
    // the head held before each stretch of the tab's differing cuts (wire1: missed 395 408 2381 3381 25762 25763 29626
    // 30181; added 2344 2843 25734), the analyst reading ahead of it
    for (const [from, pause] of [[380, 160_000], [25_700, 40_000], [29_600, 60_000]] as const) {
      const r = await run({ file: 'lh.mkv', oracle: 'oracle-lh.json', from: ms(from), pause, seconds: 0, clear: true, store: true, dump: true })
      expect(r.failures).toEqual({})
      const found = new Set(r.analyst!.stats.cuts)
      const log = r.analyst!.log
      const read = log.length ? [Math.min(...log.map((x) => x.a)), Math.max(...log.map((x) => x.b))] : [0, -1]
      // the cuts that differ over the frames the scan judged (each restart's own frame left out: a cut by construction)
      const begins = new Set(log.filter((x) => x.verdict === 'restart').map((x) => x.a))
      const cuts = [...new Set([...refCut, ...found])].filter((c) => c > read[0]! && c <= read[1]! && !begins.has(c) && refCut.has(c) !== found.has(c))
      differing += cuts.length
      const bad = r.entries.filter((e) => cuts.some((c) => (e.a < c && c <= e.b) || e.a === c || e.b === c - 1))
      out.push({ from, read, cuts, entries: r.entries.length, bad, restarts: [...begins] })
      expect(bad).toEqual([])
      const stored = r.stored!.flatMap((x) => parse(x.record).shots)
      expect(stored.length).toBe(r.entries.length)
      expect(entriesHold(lh, stored)).toEqual([])
      for (const e of r.entries) expect([e.a, e.b]).toEqual(lh.shots[e.i]!.frames)
    }
    writeResult('contract-lh.json', out)
    // the case is exercised: the tab's own cuts differ from the reference's in the frames read
    expect(differing).toBeGreaterThanOrEqual(5)
  })
})
