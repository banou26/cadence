import type { In as AIn, Out as AOut } from '../../../src/analyse/worker.ts'
import type { Tune } from '../../../src/analyse/loop.ts'
import type { Stage } from '../../../src/analyse/waits.ts'
import type { Power } from '../../../src/device.ts'
import type { In as PIn, Out as POut } from '../../../src/play/worker.ts'
import type { Tune as QTune } from '../../../src/play/queue.ts'

import { entryOf } from '../../../src/analyse/oracle.ts'
import { H, W } from '../../../src/host.ts'
import { parse, stringify } from '../../../src/record/index.ts'
import { initial, joined } from './record.ts'

// The analyst in the rig (ahead1): its worker (src/analyse/worker-entry.ts) on the viewer's own file served as
// /golden/<file>, beside the player's worker (src/play/worker-entry.ts) or alone with a play head of its own that runs
// in real time; the page passes the play head to the analyst twice a second and each entry to the player, as the
// owner's page does. What it returns: every entry with when it was posted and where the play head was, the analyst's
// and the player's numbers each second, and their last.

type Plan = {
  power?: Power
  /** Give both workers only the video. Fetch no record, including for the test clock. */
  local?: boolean
  native?: boolean
  survey?: boolean
  /** the file and its oracle under /golden/ */
  file?: string
  oracle?: string
  /** the player beside it, from this record under /golden/ (the whole reference record) or `grow` (the record the
   * analyst makes, from nothing); absent: no player, a play head of the page's own */
  player?: string
  /** ms from the file's opening to Play; Play at media `from` ms, for `seconds` of play (to the end when absent) */
  pause?: number
  from?: number
  seconds?: number
  /** seeks of the play head: each to a time, then `after` ms of play */
  seeks?: number[]
  after?: number
  waits?: Partial<Record<Stage, number>>
  tune?: Partial<Tune>
  /** the player's queue tuned (its lead: what bounds how late an entry is taken) */
  ptune?: Partial<QTune>
  /** the analyst not run at all (the player's control) */
  noAnalyst?: boolean
  store?: boolean
  /** frames [a, b] read as one shot: the cuts the scan finds inside not taken, and the oracle's shots joined there (the
   * memory over a shot of 360 frames) */
  join?: [number, number]
  /** the store emptied before the run */
  clear?: boolean
  canvas?: boolean
  /** the player's pictures from media `from` to `to` ms posted as they are made (a label under hash/: their SHA-256),
   * its clock at `rate` of real time */
  capture?: { from: number, to: number, label: string }
  rate?: number
  /** the store's record of the file returned at the end */
  dump?: boolean
  /** beside a player, the analyst reads its own index of the file (as before check-ahead1) rather than the player's */
  ownIndex?: boolean
  /** the player not held for the analyst's store (as before check-ahead1), and the analyst's messages to the player
   * held back this many ms (a store that answers late) */
  noHold?: boolean
  relayDelay?: number
  /** the analyst cut down (src/analyse/analyst.ts `cut`) */
  cut?: 'reads' | 'scout' | 'nocheck'
  /** (link2) the card's arithmetic checked with its XOR barrier taken out (src/link/exact.ts); (link3) `broken`: its
   * module does not compile */
  plain?: boolean | 'broken'
  /** ahead2: the player tells the analyst when to hold, in this mode (src/analyse/yield.ts); `none`: no channel, the
   * analyst never holds for it (as before ahead2) */
  yield?: 'slack' | 'busy' | 'none'
  /** band1: entries of the oracle's shots (`i`) posted to the player by the page itself, each once the player's media time
   * reaches `at` ms (the race of an entry and the shot it is for); the player's stats every `every` ms (500) */
  inject?: { i: number, at: number }[]
  every?: number
  /** band1: after each seek's `after` ms of play, paused this many ms (the analyst works on), then played again */
  pauseFor?: number
  /** follow1, with the page's own play head: the head says 5 outputs late once `lateAt` ms of play are past (rule 3),
   * and after its `seconds` of play it stops there `pausedFor` ms more (the film paused) before the run ends */
  lateAt?: number
  pausedFor?: number
  /** (wire2) the tab's own analysis in shadow (src/analyse/shadow.ts); (wire3) `broken`: it cannot start */
  shadow?: boolean | 'broken' | 'every'
  /** Return the tab's measured record at the end. Playback still uses the reference entries. */
  measured?: boolean
  /** End the wait before Play once every frame is accounted for, including kept entries. */
  untilDone?: boolean
  /** End the wait when an entry for this shot start has arrived. */
  untilEntry?: number
  /** End the wait once the analysis is at work. A loaded machine takes twice as long to get it ready, and the film
   * would play past what the run is about. */
  untilReady?: boolean
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms))
const epoch = () => performance.timeOrigin + performance.now()
const r3 = (x: number) => Math.round(x * 1000) / 1000

export const aheadRun = async (plan: Plan) => {
  const t0 = epoch()
  const file = `/golden/${plan.file ?? 'ep.mkv'}`
  if (plan.local && (plan.join || plan.inject || plan.survey)) throw new Error('a local run takes the video alone')
  let oracle = plan.local ? '' : await (await fetch(`/golden/${plan.oracle ?? 'oracle-ep.json'}`)).text()
  if (plan.join) oracle = joined(oracle, plan.join)
  if (plan.clear) await new Promise((r) => { const q = indexedDB.deleteDatabase('cadence'); q.onsuccess = q.onerror = r })
  const entries: { i: number, a: number, b: number, verdict: string, posted: number, kept?: boolean }[] = []
  const astats: { wall: number, stats: Extract<AOut, { type: 'stats' }>['stats'] }[] = []
  const pstats: { wall: number, media: number, playing: boolean, late: number, dropped: number, head: number, converted: number }[] = []
  let aFailure: string | undefined, pFailure: string | undefined, ended: { why: string, wall: number } | undefined
  let opened: Extract<AOut, { type: 'opened' }> | undefined
  const answers = new Map<number, (m: AOut) => void>()

  // the channel on which the player tells the analyst when to hold
  const channel = plan.player && !plan.noAnalyst && plan.yield !== 'none' ? new MessageChannel() : undefined
  // the player
  let player: Worker | undefined
  let latest: Extract<POut, { type: 'stats' }>['stats'] | undefined
  const pwait = new Map<number, (m: POut) => void>()
  let pid = 0
  let playerOpened = false
  let playerDuration = Infinity
  if (plan.player) {
    player = new Worker(new URL('../../../src/play/worker-entry.ts', import.meta.url), { type: 'module' })
    player.onmessage = (e: MessageEvent<POut>) => {
      const m = e.data
      if (m.type === 'error') pFailure = m.message
      if (m.type === 'opened') {
        playerOpened = true
        playerDuration = m.duration
        if (plan.local && !m.local) pFailure = 'the player did not accept the local decode'
      }
      if (m.type === 'index' && !plan.ownIndex) analyst?.postMessage({ type: 'index', index: m.index } satisfies AIn)
      if (m.type === 'stats') {
        if (m.id !== undefined) { pwait.get(m.id)?.(m); pwait.delete(m.id) }
        latest = m.stats
        pstats.push({ wall: r3(epoch() - t0), media: r3(m.stats.media), playing: m.stats.playing, late: m.stats.totals.late, dropped: m.stats.totals.dropped, head: m.stats.head, converted: m.stats.converted.length })
      }
      if (m.type === 'closed') { pwait.get(m.id)?.(m); pwait.delete(m.id) }
    }
    const psend = (m: PIn, t: Transferable[] = []) => player!.postMessage(m, t)
    const el = document.createElement('canvas')
    el.width = W
    el.height = H
    document.body.append(el)
    const canvas = plan.canvas === false ? undefined : el.transferControlToOffscreen()
    const record = plan.local ? undefined : plan.player === 'grow' ? initial(oracle) : await (await fetch(`/golden/${plan.player}`)).text()
    if (channel) psend({ type: 'yield', port: channel.port1 }, [channel.port1])
    psend({ type: 'open', url: file, record, canvas, power: plan.power, local: plan.local, native: plan.native, every: plan.every ?? 500, capture: plan.capture, rate: plan.rate, tune: plan.ptune, hold: !plan.noAnalyst && !plan.noHold, ...(plan.yield !== 'none' && plan.yield && { yields: plan.yield }) }, canvas ? [canvas] : [])
  }
  const pask = (m: { type: 'stats' | 'close' }) => new Promise<POut>((resolve) => { const n = ++pid; pwait.set(n, resolve); player!.postMessage({ ...m, id: n }) })

  // the analyst, and what it sends the player (held back `relayDelay` ms)
  let analyst: Worker | undefined
  const relay = (m: PIn) => {
    if (plan.relayDelay) setTimeout(() => player?.postMessage(m), plan.relayDelay)
    else player?.postMessage(m)
  }
  let aid = 0
  if (!plan.noAnalyst) {
    analyst = new Worker(new URL('../../../src/analyse/worker-entry.ts', import.meta.url), { type: 'module' })
    if (channel) analyst.postMessage({ type: 'yield', port: channel.port2 } satisfies AIn, [channel.port2])
    analyst.onmessage = (e: MessageEvent<AOut>) => {
      const m = e.data
      if (m.type === 'error') aFailure = m.message
      if (m.type === 'opened') opened = m
      if (m.type === 'opened' || m.type === 'error') relay({ type: 'known' })
      if (m.type === 'ended') ended = { why: m.why, wall: r3(epoch() - t0) }
      if (m.type === 'entry') {
        entries.push({ i: m.i, a: m.shot.frames[0], b: m.shot.frames[1], verdict: m.shot.verdict, posted: r3(epoch() - t0), ...(m.kept && { kept: true }) })
        relay({ type: 'entry', shot: m.shot })
      }
      if (m.type === 'stats') {
        if (m.id !== undefined) { answers.get(m.id)?.(m); answers.delete(m.id) } else astats.push({ wall: r3(epoch() - t0), stats: m.stats })
      }
      if (m.type === 'stopped') { answers.get(m.id)?.(m); answers.delete(m.id) }
    }
    analyst.postMessage({ type: 'open', url: file, oracle: plan.local ? undefined : oracle, power: plan.power, native: plan.native, survey: plan.survey, waits: plan.waits, tune: plan.tune, store: plan.store ?? false, every: 1000, cut: plan.cut, join: plan.join, plain: plan.plain, head: { ms: plan.from ?? 0, playing: false }, index: !!plan.player && !plan.ownIndex, ...(plan.shadow && { shadow: plan.shadow }) } satisfies AIn)
  }
  const aask = (m: { type: 'stats', measured?: boolean } | { type: 'stop' }) => new Promise<AOut>((resolve) => { const n = ++aid; answers.set(n, resolve); analyst!.postMessage({ ...m, id: n } satisfies AIn) })

  // the play head: the player's, or the page's own (real time from Play)
  let playAt: number | undefined
  let from = plan.from ?? 0
  let saidLate = 0
  let pausedWall: number | undefined
  const head = () => {
    if (player) return latest ? { ms: latest.media, playing: latest.playing, late: latest.totals.late + latest.totals.dropped } : { ms: 0, playing: false, late: 0 }
    if (playAt !== undefined && plan.lateAt !== undefined && epoch() - playAt >= plan.lateAt) saidLate = 5
    return playAt === undefined ? { ms: from, playing: false, late: saidLate } : { ms: from + (epoch() - playAt), playing: true, late: saidLate }
  }
  const heads: { wall: number, ms: number, playing: boolean }[] = []
  const feeder = setInterval(() => {
    const h = head()
    analyst?.postMessage({ type: 'head', ...h } satisfies AIn)
    heads.push({ wall: r3(epoch() - t0), ms: r3(h.ms), playing: h.playing })
  }, 500)

  const seekResults: unknown[] = []
  // band1: the entries the page posts itself, when the player's media time reaches theirs
  const injected: { i: number, at: number, media: number, wall: number }[] = []
  const injector = plan.inject && setInterval(() => {
    for (const x of plan.inject!) {
      if (injected.some((y) => y.i === x.i) || !latest?.playing || latest.media < x.at) continue
      const s = parse(oracle).shots[x.i]!
      player?.postMessage({ type: 'entry', shot: entryOf(s) } satisfies PIn)
      injected.push({ ...x, media: r3(latest.media), wall: r3(epoch() - t0) })
    }
  }, 5)
  try {
    if (player) for (let i = 0; i < 1200 && !playerOpened && !pFailure; i++) await sleep(50)
    if (pFailure) throw new Error(`player: ${pFailure}`)
    // the player at its starting place before Play: the head the analyst is told
    if (player && from) player.postMessage({ type: 'seek', ms: from } satisfies PIn)
    const wait = Math.max(0, (plan.pause ?? 0) - (epoch() - t0))
    if (plan.untilEntry !== undefined) {
      const end = epoch() + wait
      while (epoch() < end && !entries.some((e) => e.a === plan.untilEntry) && !aFailure && !ended) await sleep(100)
    } else if (plan.untilReady) {
      // (its first word of itself, a second after it is ready)
      const end = epoch() + wait
      while (epoch() < end && !astats.length && !aFailure && !ended) await sleep(50)
    } else if (plan.untilDone) {
      const end = epoch() + wait
      while (epoch() < end && !astats.at(-1)?.stats.complete && !aFailure && !ended) await sleep(1000)
    } else await sleep(wait)
    const played = epoch()
    if (player) player.postMessage({ type: 'play' } satisfies PIn)
    else playAt = played
    const playWall = r3(played - t0)
    const duration = plan.local ? playerDuration : (() => { const r = parse(oracle); const l = r.shots.at(-1)!; return ((l.first + l.outputs) * 1000 * r.fpsOut[1]) / r.fpsOut[0] })()
    const until = Math.min(duration, from + (plan.seconds ?? Infinity) * 1000)
    if (plan.seeks) {
      for (const to of plan.seeks) {
        const before = latest && { late: latest.totals.late, dropped: latest.totals.dropped }
        if (player) player.postMessage({ type: 'seek', ms: to } satisfies PIn)
        else { from = to; playAt = epoch() }
        await sleep(plan.after ?? 2000)
        if (plan.pauseFor) {
          player?.postMessage({ type: 'pause' } satisfies PIn)
          await sleep(plan.pauseFor)
          player?.postMessage({ type: 'play' } satisfies PIn)
        }
        const s = player ? ((await pask({ type: 'stats' })) as Extract<POut, { type: 'stats' }>).stats : undefined
        seekResults.push({ to, late: s && before && s.totals.late - before.late, dropped: s && before && s.totals.dropped - before.dropped, converted: s?.converted.length, first: s?.seeks.at(-1)?.first, entries: entries.length })
      }
    } else {
      for (;;) {
        await sleep(500)
        if (aFailure) throw new Error(`analyst: ${aFailure}`)
        if (pFailure) throw new Error(`player: ${pFailure}`)
        const h = head()
        if (h.ms >= until - 100 || (player && latest?.ended)) break
      }
      if (plan.pausedFor && !player) {
        from = head().ms
        playAt = undefined
        pausedWall = r3(epoch() - t0)
        await sleep(plan.pausedFor)
      }
    }
    clearInterval(feeder)
    if (injector) clearInterval(injector)
    const pfinal = player ? (await pask({ type: 'stats' })) as Extract<POut, { type: 'stats' }> : undefined
    const afinal = analyst ? (await aask({ type: 'stats', measured: plan.measured })) as Extract<AOut, { type: 'stats' }> : undefined
    if (plan.untilDone && !afinal?.stats.complete) aFailure ??= 'the analysis stopped before every frame was covered'
    if (analyst) await aask({ type: 'stop' })
    if (player) await pask({ type: 'close' })
    const stored = plan.dump ? await storeDump() : undefined
    return {
      stored, measured: afinal?.measured,
      plan, playWall, opened, ended, entries, heads: heads.filter((_, k) => k % 2 === 0),
      analyst: afinal && { stats: afinal.stats, log: afinal.log, starts: afinal.starts, shadowed: afinal.shadowed, stored: afinal.stored, samples: astats.map((s) => ({ wall: s.wall, head: s.stats.head.ms, lead: s.stats.lead, share: s.stats.share, entries: s.stats.counts.entries, frames: s.stats.frames.analysed, paused: s.stats.paused })) },
      player: pfinal && { final: pfinal.stats, settled: pfinal.settled, perShot: pfinal.perShot, samples: pstats.filter((_, k) => k % 2 === 0) },
      seeks: seekResults, failures: { analyst: aFailure, player: pFailure }, injected, pausedWall,
    }
  } finally {
    clearInterval(feeder)
    if (injector) clearInterval(injector)
    analyst?.terminate()
    player?.terminate()
  }
}

/** The store as the analyst left it: its keys, and the record of each (its shots' frames and verdicts, and the moved
 * ones whole) */
export const storeDump = async () => {
  const { storeOf } = await import('../../../src/analyse/store.ts')
  const s = await storeOf()
  const keys = await s.keys()
  const out = []
  for (const k of keys) out.push({ key: k, record: stringify((await s.open(k))!) })
  s.close()
  return out
}

/** The store's rules in this Chrome's IndexedDB, on a database of their own: another analysis version of the same
 * file deleted at open and never read, another file kept, two entries written at once both kept, an overlap refused. */
export const storeRules = async () => {
  const { emptyOf, keyOf, storeOf } = await import('../../../src/analyse/store.ts')
  const name = `cadence-test-${Date.now()}`
  const r = parse(await (await fetch('/golden/oracle-ep.json')).text())
  const empty = emptyOf(r, { codec: 'hev1', hardware: true, repair: 'bt601-cut' })
  const bytes = { size: 3 << 20, read: async (o: number, n: number) => new Uint8Array(n).map((_, i) => (o + i) % 251) }
  const key = await keyOf(bytes, r.media.frames, 'hev1', true)
  const old = await keyOf(bytes, r.media.frames, 'hev1', true, 'older')
  const other = await keyOf({ ...bytes, size: bytes.size + 1 }, r.media.frames, 'hev1', true, 'older')
  const s = await storeOf(indexedDB, name)
  await s.add(old, empty, r.shots[0]!)
  await s.add(other, empty, r.shots[0]!)
  const before = await s.keys()
  const opened = await s.open(key)
  const after = await s.keys()
  await Promise.all([s.add(key, empty, r.shots[40]!), s.add(key, empty, r.shots[41]!)])
  const both = (await s.open(key))!.shots.map((x) => x.frames[0])
  let overlap = ''
  try { await s.add(key, empty, r.shots[40]!) } catch (e) { overlap = String(e) }
  const kept = stringify((await s.open(key))!) === stringify({ ...empty, shots: [r.shots[40]!, r.shots[41]!] })
  s.close()
  await new Promise((x) => { const d = indexedDB.deleteDatabase(name); d.onsuccess = d.onerror = x })
  return { key, before: before.length, opened: opened === undefined, after, both, overlap, kept, old, other }
}

// the rig's driver (tools/cdp.ts) calls window.cadence.<entry>; the harness page's own entries are not here
;(window as unknown as { cadence: unknown }).cadence = { aheadRun, storeDump, storeRules }
