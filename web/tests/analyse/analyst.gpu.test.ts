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
  measured?: string
  entries: { i: number, a: number, b: number, verdict: string, posted: number, kept?: boolean }[]
  opened?: { kept: number }
  ended?: { why: string, wall: number }
  playWall: number
  analyst: { starts?: { reads: number[], gate: [number, boolean][] }, stats: { ready: number, against: { found: number, reference: number, both: number, missed: number, added: number }, counts: Record<string, number>, frames: Record<string, number>, spent: Record<string, number>, perFrame: Record<string, number>, longestGpu: number, uncaptured: string[], probed?: string, ended?: string, info: Record<string, unknown>, bytes: number }, stored: number }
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
// Play once the analysis is at work: it was ready 8 s after its start on a calm machine, 18 beside other jobs' builds
const AT_WORK = { pause: 90_000, untilReady: true }

it.skipIf(!have || !existsSync(join(GOLDEN, 'yn.mkv')))('from the video alone, an entry measured in the tab reaches playback and the next opening', { timeout: 200_000 }, async () => {
  const plan = { file: 'yn.mkv', local: true, player: 'grow', store: true, untilEntry: 132, pause: 60_000, seconds: 10, measured: true }
  const first = await run({ ...plan, clear: true })
  const again = await run(plan)
  writeResult('local-openings.json', { first, again })
  for (const r of [first, again]) {
    expect(r.failures).toEqual({})
    expect(r.analyst.stats).toMatchObject({ local: true, uncaptured: [] })
    expect(r.analyst.stats.ready).toBeLessThan(15_000)
    expect(r.entries.find((s) => s.a === 132)).toMatchObject({ b: 239, verdict: 'moved' })
    expect(r.player!.final).toMatchObject({ native: true, local: true, errors: [], totals: { late: 0, dropped: 0 } })
    expect(r.player!.final.convertedAt).toContain(132)
  }
  const measured = parse(first.measured!).shots.find((s) => s.frames[0] === 132)
  expect(measured?.moved?.readings?.outputs).toHaveLength(measured!.outputs)
  expect(first.opened?.kept).toBe(0)
  expect(again.entries.find((s) => s.a === 132)?.kept).toBe(true)
  const saved = await dump()
  const shot = parse(saved[0]!.record).shots.find((s) => s.frames[0] === 132)
  expect(shot).toEqual(measured)
})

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
  it.skipIf(power === 'low-power')('reads ahead of a held play head: finds the cuts itself, entries in order from it, each the oracle\'s, the scout and the waits spent', { timeout: 300_000 }, async () => {
    const r = await run({ power, from: FROM, pause: 30_000, seconds: 0, store: true, clear: true })
    writeResult(`analyst-ahead-${power}.json`, r)
    expect(r.failures.analyst).toBeUndefined()
    const s = r.analyst.stats
    expect(s.uncaptured).toEqual([])
    // wire1: the shots are the cut scan's. Its first frame is the key frame before the head: the stretch from it to
    // the first cut it finds is a cut only by construction and gets no entry, unless that frame is a cut known already
    const log = (r as unknown as { analyst: { log: { a: number, b: number, i: number, verdict: string }[] } }).analyst.log
    // (the store emptied: no cut is known but the file's first frame; the key frame 4963 is a cut of the reference's,
    // which the tab does not know)
    expect(log[0]).toMatchObject({ a: 4963, verdict: 'restart' })
    expect(log.slice(1).every((x) => x.verdict !== 'restart')).toBe(true)
    // every cut over the frames it read is the reference's here (the one differing cut is at 20768), so every shot after
    // the first gets the oracle's entry, in order
    expect(s.against.missed).toBe(0)
    expect(s.against.added).toBe(0)
    expect(s.against.both).toBeGreaterThanOrEqual(3)
    const i0 = r.entries[0]!.i
    const first = oracle.shots.findIndex((x) => (x.first * 1001) / 60 >= FROM)
    expect(i0 === first || i0 === first - 1).toBe(true)
    expect(r.entries.length).toBeGreaterThanOrEqual(3)
    expect(r.entries.map((e) => e.i)).toEqual(r.entries.map((_, k) => i0 + k))
    expect(r.entries.filter((e) => e.verdict === 'moved').map((e) => e.i)).toEqual([40, 44, 45].filter((i) => i >= i0 && i < i0 + r.entries.length))
    // the scout and its seeds ran for real; the scan on every frame read; each wait the table's, a source frame
    expect(s.frames.seeded).toBeGreaterThan(0)
    expect(s.perFrame.seedsGpu).toBeGreaterThan(0)
    expect(s.perFrame.scanGpu).toBeGreaterThan(0)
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
    // opened again: what the store kept comes first, and is not analysed again; the scan starts at the cut the kept
    // entries end at (known): no stretch without an entry
    // (30 s: its own index walk takes 7, and it reads the stretch before the kept entries and their frames again on the
    // way to the first frame not analysed)
    const again = await run({ power, from: FROM, pause: 30_000, seconds: 0, store: true })
    writeResult(`analyst-again-${power}.json`, again)
    expect(again.opened?.kept).toBe(kept.shots.length)
    const keptEntries = again.entries.filter((e) => e.kept)
    expect(keptEntries.map((e) => e.a)).toEqual(kept.shots.map((x) => x.frames[0]))
    const fresh = again.entries.filter((e) => !e.kept)
    expect(fresh.length).toBeGreaterThan(0)
    expect(fresh.map((e) => e.i)).toEqual(fresh.map((_, k) => i0 + kept.shots.length + k))
    // (the play head's frame lies in the stretch before the first kept entry, which no kept bound starts: that stretch
    // is read again and is again a restart; none after it)
    const againLog = (again as unknown as { analyst: { log: { a: number, b: number, verdict: string }[] } }).analyst.log
    expect(againLog.filter((x) => x.verdict === 'restart').map((x) => [x.a, x.b])).toEqual([[4963, kept.shots[0]!.frames[0] - 1]])
  })

  // wire1: a shot over LONG frames is given up (its luma let go, read through to the next cut, no entry); the luma held
  // never passes BUDGET. Frames 5107 on read as one shot (the scan's cuts inside not taken, one taken after it)
  it.skipIf(power === 'low-power')('a shot over 360 frames is given up, one of 360 is judged; the luma held stays within its budget', { timeout: 300_000 }, async () => {
    const long = await run({ power, from: 200_000, pause: 60_000, seconds: 0, join: [5107, 5107 + 360] })
    const at = await run({ power, from: 200_000, pause: 60_000, seconds: 0, join: [5107, 5107 + 359] })
    writeResult(`analyst-long-${power}.json`, { long, at })
    for (const r of [long, at]) expect(r.failures.analyst).toBeUndefined()
    const logOf = (r: Run) => (r as unknown as { analyst: { log: { a: number, b: number, verdict: string }[] } }).analyst.log
    expect(logOf(long).find((x) => x.a === 5107)).toMatchObject({ b: 5107 + 360, verdict: 'long' })
    expect(long.entries.some((e) => e.a === 5107)).toBe(false)
    expect(logOf(at).find((x) => x.a === 5107)).toMatchObject({ b: 5107 + 359, verdict: 'repeat' })
    expect(at.entries.some((e) => e.a === 5107 && e.b === 5107 + 359)).toBe(true)
    for (const r of [long, at]) {
      const luma = (r.analyst.stats as unknown as { luma: { most: number, budget: number } }).luma
      expect(luma.most).toBeLessThanOrEqual(luma.budget)
      expect(luma.most).toBeGreaterThan(300)
    }
  })

  // wire1: the shots the analyst cannot have in time while the film plays are passed, not judged (its link waits
  // scaled thirty times: it falls behind the play head); and at the file's end, the frames only a flush gives are refused:
  // the last shot (33948 to 34091), found from the cut at 33948, gets the oracle's entry as unreadable
  it.skipIf(power === 'low-power')('behind a playing head it passes the shots due too soon; the last shot, its tail refused, unreadable', { timeout: 300_000 }, async () => {
    type Logged = { a: number, b: number, i: number, verdict: string }
    const logOf = (r: Run) => (r as unknown as { analyst: { log: Logged[] } }).analyst.log
    const behind = await run({ power, from: FROM, ...AT_WORK, seconds: 20, waits: { link: 30 } })
    writeResult(`analyst-behind-${power}.json`, behind)
    expect(behind.failures.analyst).toBeUndefined()
    const lost = logOf(behind).filter((x) => x.verdict === 'lost')
    expect(lost.length).toBeGreaterThan(0)
    expect(behind.entries.filter((e) => lost.some((x) => x.a === e.a))).toEqual([])
    // (the entry ends the wait: on a busy machine getting ready alone took 21 of the 30 s this run once had)
    const end = await run({ power, from: 1_415_000, pause: 90_000, untilEntry: 0, seconds: 0 })
    writeResult(`analyst-end-${power}.json`, end)
    expect(end.failures.analyst).toBeUndefined()
    // (then it goes back to the file's first frame not analysed: the start)
    expect(logOf(end).slice(0, 2).map((x) => [x.a, x.b, x.verdict])).toEqual([[33922, 33947, 'restart'], [33948, 34091, 'repeat']])
    expect(end.analyst.stats.counts.unreadable).toBe(1)
    expect(end.entries[0]).toMatchObject({ i: oracle.shots.length - 1, a: 33948, b: 34091 })
    expect(logOf(end)[2]).toMatchObject({ a: 0 })
  })

  // check-ahead1: on a starved CPU (one core) the analyst's own walk of the whole file made the player late at the
  // start (193 and 277 late outputs, all during that walk); beside a player it takes the player's index
  it.skipIf(power === 'low-power')('beside a player it walks no index of its own: it reads its frames\' bytes, not the file', { timeout: 300_000 }, async () => {
    const size = statSync(join(GOLDEN, 'ep.mkv')).size
    // (until its first entry: the player holds it 8 s at its start, and the stretch from the key frame to the first cut gets none)
    const r = await run({ power, player: 'record-ep.json', from: FROM, pause: 90_000, untilEntry: 5107, seconds: 0, canvas: false })
    writeResult(`analyst-index-${power}.json`, r)
    expect(r.failures.analyst).toBeUndefined()
    expect(r.entries.length).toBeGreaterThanOrEqual(1)
    expect(r.entries.map((e) => e.i)).toEqual(r.entries.map((_, k) => r.entries[0]!.i + k))
    // its frames and the store's key: a few hundred MiB at most, where the walk reads the whole 2.9 GB
    expect(r.analyst.stats.bytes).toBeGreaterThan(0)
    expect(r.analyst.stats.bytes).toBeLessThan(size / 4)
    // the control: told to read its own index, it walks most of the file (the walk alone reads all but the blocks'
    // payloads it skips, 853,911 bytes short at f9d726b: whether it also reads frames within its 12 s depends on the
    // machine's load, so "the whole file" is not what this holds)
    const own = await run({ power, player: 'record-ep.json', from: FROM, pause: 12_000, seconds: 0, canvas: false, ownIndex: true })
    expect(own.analyst.stats.bytes).toBeGreaterThan(size * 0.9)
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
    // (wire1: it follows each seek, its scan started again at the key frame; in 4 s after the last seek, most of them held,
    // it reaches no shot whole: the stretch to the first cut gets no entry, so what it read is held here, not entries)
    const ys = yields.analyst.stats as unknown as { counts: { seeks: number }, frames: { scanned: number } }
    expect(ys.counts.seeks).toBeGreaterThanOrEqual(3)
    expect(ys.frames.scanned).toBeGreaterThan(100)
    // the control, as before ahead2 (no channel): it reads on while the player is short
    const not = await run({ ...plan, yield: 'none' })
    writeResult(`analyst-yield-none-${power}.json`, not)
    const n = within(not.analyst.starts?.reads ?? [], periods(settled(not).asked), 40)
    expect(n.share).toBeGreaterThan(0.1)
    // `busy`: its reads also fall where the player does not work: under 25% of them begun in its work (measured 8.8% in
    // steady play, 17.4% with these seeks: the word comes 3 ms after the work begins at the median, 18 at the 95th
    // percentile, when a read of the analyst's has begun); the control over 30% (measured 54 and 61%)
    const busy = await run({ ...plan, yield: 'busy' })
    writeResult(`analyst-yield-busy-${power}.json`, busy)
    expect(within(busy.analyst.starts?.reads ?? [], settled(busy).work, 2).share).toBeLessThan(0.25)
    expect(within(not.analyst.starts?.reads ?? [], settled(not).work, 2).share).toBeGreaterThan(0.3)
    // late no more than alone; the bound of its loop, within the run (follow1: an absolute bound cried wolf, 38.2 ms
    // against 36.5 under load, and failed once of two before band1 too): its excess over the player alone under 0.75
    // of the excess with no rule (measured at load 2: 3.0 of 7.5 ms and 2.5 of 8.8, the loop 22.9 and 23.3 ms, alone
    // 19.9 and 20.8, no rule 27.4 and 29.6; two arms with no rule are alike within about 0.15 of that excess), and 2 ms
    // at least where no rule costs the player little
    const alone = await run({ ...plan, noAnalyst: true })
    writeResult(`analyst-yield-alone-${power}.json`, alone)
    const loop = (r: Run) => (r.player as unknown as { final: { loop: number } }).final.loop
    expect(yields.player!.final.totals.late).toBeLessThanOrEqual(alone.player!.final.totals.late)
    expect(loop(yields) - loop(alone)).toBeLessThan(Math.max(2, 0.75 * (loop(not) - loop(alone))))
  })

  // follow1: rule 3 (the player late in a window the analyst worked in) pauses it while the film plays and never while it
  // is paused (band1's repair of weak.ts, wired in analyst.ts): the contract test met a late output only by chance (a
  // seek on a loaded machine), so with the wiring taken out it stayed green; here the play head says 5 late after 6 s of
  // play, plays 4 s more (paused there), then stops for 20 s: the analyst goes on in that pause
  it.skipIf(power === 'low-power')('rule 3 pauses it while the film plays, never while the film is paused', { timeout: 180_000 }, async () => {
    const r = await run({ power, from: FROM, ...AT_WORK, seconds: 10, lateAt: 6000, pausedFor: 20_000 })
    writeResult(`analyst-rule3-${power}.json`, r)
    expect(r.failures.analyst).toBeUndefined()
    const at = (r as unknown as { pausedWall: number }).pausedWall
    const samples = (r.analyst as unknown as { samples: { wall: number, paused: boolean, frames: number }[] }).samples
    // paused by rule 3 while the film played
    expect(samples.some((s) => s.wall > r.playWall + 6500 && s.wall < at && s.paused)).toBe(true)
    // and at work again in the film's pause: frames analysed there, not paused at its end
    const inPause = samples.filter((s) => s.wall > at + 1500)
    expect(inPause.at(-1)!.paused).toBe(false)
    expect(inPause.at(-1)!.frames - samples.filter((s) => s.wall <= at).at(-1)!.frames).toBeGreaterThan(48)
  })

  // the card's arithmetic checked after the probe (src/link/exact.ts; link2 put it at the start); with the XOR barrier
  // taken out of its double-float (both adapters then give inexact sums, products and quotients) the check fails.
  // link3: that ends only what needs the arithmetic (the tab's own linking, not wired yet): the analysis goes on, its
  // stats say why
  // (the AMD part ends its analysis by the seeds' cost at its probe, before the check: card.gpu.test catches its plain
  // arithmetic)
  it.skipIf(power === 'low-power')('a card whose arithmetic is not exact keeps its analysis; the check\'s failure is said', { timeout: 180_000 }, async () => {
    const r = await run({ power, from: FROM, ...AT_WORK, seconds: 12, plain: true })
    writeResult(`analyst-plain-${power}.json`, r)
    expect(r.failures.analyst).toBeUndefined()
    expect(r.ended).toBeUndefined()
    const s = r.analyst.stats as unknown as { exact?: { off: number, why?: string }, frames: { scanned: number } }
    expect(s.exact?.off).toBeGreaterThan(0)
    expect(s.exact?.why).toMatch(/the card's arithmetic is not exact/)
    expect(s.frames.scanned).toBeGreaterThan(48)
  })

  // link3 (the review of b9ab7d3): on a card whose arithmetic is exact the check passes in the analyst too (no false
  // failure a viewer would read), and it runs after the probe, behind the player's start (the order f46fd36 set)
  it.skipIf(power === 'low-power')('the check passes on this card, after the scout and the probe', { timeout: 180_000 }, async () => {
    const r = await run({ power, from: FROM, pause: 0, seconds: 8 })
    writeResult(`analyst-exact-${power}.json`, r)
    expect(r.failures.analyst).toBeUndefined()
    const s = r.analyst.stats as unknown as { exact?: { off: number, why?: string, ran?: boolean }, marks: Record<string, number>, shadow: { why: string, shots: number } }
    expect(s.exact).toMatchObject({ off: 0, ran: true })
    // (wire3, the review of 5c6c457, 10) not asked, the shadow is off at run time: none of its shots
    expect(s.shadow).toMatchObject({ why: 'off', shots: 0 })
    expect(s.exact?.why).toBeUndefined()
    const m = s.marks
    // with no player to wait for nothing is awaited between these two marks: on a clock of whole ms they may tie (206
    // and 206 in the gate of 11 Dec); the order is what is held
    expect(m.scout).toBeLessThanOrEqual(m['probe begun']!)
    expect(m['probe begun']).toBeLessThan(m.probe!)
    expect(m.probe).toBeLessThanOrEqual(m.exact!)
  })

  // link3 (the review of b9ab7d3): a check that THROWS (its module does not compile on the driver) is a check that
  // failed: the analysis goes on, the stats keep the compiler's words, and the check is said not to have run
  it.skipIf(power === 'low-power')('a check that cannot run keeps the analysis too; the stats say it did not run', { timeout: 180_000 }, async () => {
    const r = await run({ power, from: FROM, ...AT_WORK, seconds: 12, plain: 'broken' })
    writeResult(`analyst-broken-${power}.json`, r)
    expect(r.failures.analyst).toBeUndefined()
    expect(r.ended).toBeUndefined()
    const s = r.analyst.stats as unknown as { exact?: { off: number, why?: string, ran?: boolean }, frames: { scanned: number } }
    expect(s.exact?.ran).toBe(false)
    expect(s.exact?.why).toMatch(/exact arith|exact places/)
    expect(s.frames.scanned).toBeGreaterThan(48)
  })

  // (wire3, the review of 5c6c457, 1) a shadow that cannot start (here its float32 luma's module does not compile) is
  // off, its words kept: the oracle's analysis goes on and its entries come (it ended the whole analysis before)
  it.skipIf(power === 'low-power')('a shadow that cannot start keeps the analysis; the stats say why it is off', { timeout: 180_000 }, async () => {
    const r = await run({ power, from: FROM, ...AT_WORK, seconds: 12, shadow: 'broken' })
    writeResult(`analyst-shadow-broken-${power}.json`, r)
    expect(r.failures.analyst).toBeUndefined()
    expect(r.ended).toBeUndefined()
    const s = r.analyst.stats as unknown as { shadow: { why: string, shots: number }, frames: { scanned: number } }
    expect(s.shadow.why).toMatch(/^it could not start \(luma32: /)
    expect(s.shadow.shots).toBe(0)
    expect(s.frames.scanned).toBeGreaterThan(48)
    expect(r.entries.length).toBeGreaterThan(0)
  })

  // (wire3, the review of 5c6c457, 8) beside a playing head, a shot whose linking would not end before it is due is
  // not linked (`behind`: the linking's wait stands in for it) and its entry still comes; asked to link every shot
  // (`every`, the measures' question) the shadow gives none up
  it.skipIf(power === 'low-power')('with the shadow on, a shot due before its linking could end is not linked; its entry comes', { timeout: 300_000 }, async () => {
    type Sh = { a: number, b: number, stage?: string, frames?: { read2: number, kept: number }, gate?: { end: string, verdict: string } }
    const r = await run({ power, from: FROM, ...AT_WORK, seconds: 20, shadow: true })
    writeResult(`analyst-shadow-behind-${power}.json`, r)
    expect(r.failures.analyst).toBeUndefined()
    const shadowed = (r.analyst as unknown as { shadowed: Sh[] }).shadowed
    const behind = shadowed.filter((x) => x.stage === 'behind').map((x) => x.a)
    expect(behind.length).toBeGreaterThan(0)
    for (const a of behind) expect(r.entries.some((e) => e.a === a)).toBe(true)
    const every = await run({ power, from: FROM, ...AT_WORK, seconds: 32, shadow: 'every', measured: true })
    writeResult(`analyst-shadow-every-${power}.json`, every)
    // (slice 6, step 8b) the tab's gates in shadow, printed: how each ended, the verdicts beside the record's, the room
    for (const [what, x] of [['on', r], ['every', every]] as const) {
      const st = x.analyst.stats as unknown as { shadow: { stages: unknown, gate: unknown }, perFrame: { gate: number } }
      console.log(`the shadow ${what} on ${power}: stages ${JSON.stringify(st.shadow.stages)}; the gates ${JSON.stringify(st.shadow.gate)}; ${st.perFrame.gate} ms a gated frame`)
    }
    const linked = (every.analyst as unknown as { shadowed: Sh[] }).shadowed
    expect(linked.filter((x) => x.stage === 'behind')).toEqual([])
    expect(r.measured).toBeUndefined()
    const saved = parse(every.measured!)
    const finished = linked.filter((x) => x.gate?.end === 'judged')
    expect(finished.length).toBeGreaterThan(0)
    expect([saved.made.by, saved.policy?.fill, saved.attempts]).toEqual(['tab', 'own', finished.length])
    expect(saved.shots.map((s) => [s.frames[0], s.verdict])).toEqual(finished.map((x) => [x.a, x.gate!.verdict]))
    // (wire3, cut 2) a shot linked from the first read's luma: no second read; (10c9ebb, 8161520) a shot some of whose
    // frames came past the 240 kept float32 ones is read again whole, by design
    const read = linked.filter((x) => x.frames && x.frames.kept > 0)
    expect(read.filter((x) => x.frames!.read2 === 0).length).toBeGreaterThan(0)
    for (const x of read) expect([0, x.b - x.a + 1]).toContain(x.frames!.read2)
  })

  it.skipIf(power === 'default')('on the integrated GPU it ends itself by the seeds\' cost within 10 s of Play, every submit under 100 ms', { timeout: 180_000 }, async () => {
    const r = await run({ power, from: 0, pause: 0, seconds: 20 })
    writeResult(`analyst-weak-${power}.json`, r)
    expect(r.failures.analyst).toBeUndefined()
    expect(r.ended?.why).toMatch(/seeds cost/)
    expect(r.ended!.wall - r.playWall).toBeLessThan(10_000)
    expect(r.analyst.stats.longestGpu).toBeGreaterThan(0)
    expect(r.analyst.stats.longestGpu).toBeLessThan(100)
    expect(r.analyst.stats.uncaptured).toEqual([])
  })
})
