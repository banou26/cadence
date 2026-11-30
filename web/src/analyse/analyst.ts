/** The analyst (analysis1 spec 6.3, slice 1): reads the viewer's file ahead of the play head with a frame source and a
 * GPU device of its own, and posts the record's entries a shot at a time, each the instant its verdict stands. Per
 * shot: the frames read in order (both reads of the source's check), the scout with its seeds run for real; in place
 * of the stages not built yet, the oracle (src/analyse/oracle.ts) gives the verdict and tracks after the analyst has
 * spent the time those stages are estimated to take (src/analyse/waits.ts), and for a shot the reference attempted
 * moved the shot is really read a second time. What to read next is src/analyse/loop.ts's; when to give up,
 * src/analyse/weak.ts's. It runs in a worker: nothing here waits on the page. */

import type { Bytes, Index } from '../play/mkv.ts'
import type { Power } from '../device.ts'
import type { Shot } from '../record/index.ts'
import type { Scouted } from '../scout/index.ts'
import type { Head, Step, Tune } from './loop.ts'
import type { FrameSource } from '../source/index.ts'
import type { Stage } from './waits.ts'
import type { Weak } from './weak.ts'

import { open } from '../device.ts'
import { LONGEST } from '../host.ts'
import { feedOfMkv } from '../play/mkv.ts'
import { parse } from '../record/index.ts'
import { scout } from '../scout/index.ts'
import { stages } from '../source/decode.ts'
import { frameSource } from '../source/index.ts'
import { nextStep, planOf, TUNE } from './loop.ts'
import { PROBE, probeShot } from './probe.ts'
import { entryOf, reached } from './oracle.ts'
import { scaled } from './waits.ts'
import { busy, finished, heldFor, lateNow, may, played, seedsCost, weakOf } from './weak.ts'
import { gateOf, turnOf } from './yield.ts'

export type Options = {
  bytes: Bytes
  /** the file's video index, read by the player (check-ahead1: the analyst then walks no index of its own: under a
   * starved CPU its second walk of the whole file made the player late at the start) */
  index?: Promise<Index>
  /** the reference's record of the file in its version 2 form (tools/oracle.ts): the oracle */
  oracle: string
  power?: Power
  accel?: HardwareAcceleration
  /** the waits' stages scaled (a measure's question: the linking at twice its estimate) */
  waits?: Partial<Record<Stage, number>>
  tune?: Partial<Tune>
  /** entries already in hand (the store's), asked once the file's index is read (the store's key needs its frames and
   * codec): their shots are not analysed again */
  known?: (file: { frames: number, codec: string, hardware: boolean }) => Promise<Shot[]>
  /** each entry the instant its verdict stands, with the shot's index in the cut list */
  entry: (shot: Shot, i: number) => void
  /** the play head when the file is opened */
  head?: Head
  ended?: (why: string) => void
  /** what the player says (src/analyse/yield.ts), from the moment the analyst opens: `to` is called with each word */
  listen?: (to: (hold: boolean, late: number) => void) => void
  /** a measure's analyst cut down (ahead2: what it takes from the player, stage by stage): `reads` its frames read and
   * nothing else, `scout` read and scouted with no wait and no second read, `nocheck` whole but its frames read once */
  cut?: 'reads' | 'scout' | 'nocheck'
}

/** ms the analyst waits, after the player beside it first lets go, before its probe and its first reads. */
const SETTLE = 2000
/** Frames a read through, or a shot not scouted (short, or over LONGEST), takes at a time: their luma is dropped. */
const CHUNK = 96
/** The scout's passes that run before any seed: the rest of its GPU time is the seeds'. */
const SEED_FREE = new Set(['still samples', 'still select', 'picks', 'still counts', 'bound'])

const seedsMs = (r: Scouted) => {
  let s = 0, free = 0
  for (const [k, v] of Object.entries(r.ms.gpu)) {
    if (SEED_FREE.has(k)) free += v
    else s += v
  }
  return { seeds: s, free }
}

const r3 = (x: number) => Math.round(x * 1000) / 1000
const now = () => performance.timeOrigin + performance.now()

export const analyst = async (o: Options) => {
  const oracle = parse(o.oracle)
  const tune = { ...TUNE, ...o.tune }
  const waits = scaled(o.waits)
  const frameMs = (1000 * oracle.fpsIn[1]) / oracle.fpsIn[0]
  const plan = planOf(oracle.shots, oracle.fpsOut)
  const n = oracle.shots.length
  const done = Array.from({ length: n }, () => false)
  let longestSubmit = 0, longestGpu = 0, longestShot = 0
  const opened = now()
  const marks: Record<string, number> = {}
  const mark = (what: string) => { marks[what] = r3(now() - opened) }
  const g = await open(o.power ?? 'default')
  mark('device')
  const accel = o.accel ?? 'prefer-hardware'
  // the bytes of the file read, counted
  let bytesRead = 0
  const bytes: Bytes = { size: o.bytes.size, read: (at, n) => { bytesRead += n; return o.bytes.read(at, n) } }
  // the file's index, the player's or read here, while the GPU's pipelines are made and the probe runs
  const indexed = (o.index ? o.index.then((x) => feedOfMkv(bytes, oracle.fpsIn, accel, undefined, x)) : feedOfMkv(bytes, oracle.fpsIn, accel)).then((f) => { mark('index'); return f })
  // the store read the moment the index is in, beside the probe (check-ahead1: the player waits for it before its first
  // picture, so that a shot kept from before converts from the file's first frame)
  const kept = indexed.then((f) => o.known?.({ frames: f.units.length, codec: f.config.codec, hardware: accel !== 'prefer-software' }) ?? [])
  kept.catch(() => undefined)
  let weak: Weak = weakOf()
  let late = 0
  // ahead2: the analyst holds at its next read of a frame while the player asks it to, or while rule 3 pauses it; it
  // hears the player from the start, so that its probe too waits while the player starts
  const gate = gateOf(undefined, turnOf())
  let playerHolds = false
  const regate = () => gate.set(playerHolds || (!weak.ended && !may(weak)))
  /** What the player says, the moment it changes (src/analyse/yield.ts): hold or go on, and its late and dropped
   * outputs so far (rule 3 at once) */
  const hold = (h: boolean, lateSoFar: number) => {
    late = Math.max(late, lateSoFar)
    weak = lateNow(weak, late)
    playerHolds = h
    regate()
  }
  // with a player to hear, held until its first word: it says hold from its first refresh, and lets go once its start
  // is made
  if (o.listen) { playerHolds = true; regate() }
  o.listen?.(hold)
  const sc = await scout(g)
  mark('scout')
  // rule 1, on the probe: the seeds' cost on this GPU's own clock, a frame (once the player has made its start: on one
  // core the probe's work beside the player's start made outputs late)
  const waited = gate.pass()
  if (waited) await waited
  // and a little after: the player lets go the moment its lead is first made, and the probe (a burst of the GPU's work)
  // and the analyst's decoder right then left it late once (64 late, 0.8 s after it let go, the analyst not yet reading)
  if (o.listen) {
    await new Promise((r) => setTimeout(r, SETTLE))
    const again = gate.pass()
    if (again) await again
  }
  mark('probe begun')
  const shot = probeShot(g.device)
  const p = await sc.run(shot, undefined, { seeds: true })
  for (const b of shot) b.destroy()
  longestSubmit = p.longestSubmit
  longestGpu = p.longestGpu ?? 0
  const probeMs = g.timestamps ? seedsMs(p).seeds : p.ms.wall
  const probed = { verdict: p.verdict, seeded: !!p.pairs, ms: r3(probeMs / PROBE), clock: g.timestamps ? 'gpu' : 'wall', longestSubmit: r3(p.longestSubmit) }
  weak = p.pairs ? seedsCost(weak, probeMs, PROBE, frameMs) : { ...weak, ended: `the probe did not reach the seeds (${p.verdict})` }
  mark('probe')
  let told = false
  if (weak.ended) { told = true; o.ended?.(weak.ended) }
  // a device that cannot keep up reads nothing more
  const feed = weak.ended ? undefined : await indexed
  for (const k of feed ? await kept : []) {
    const i = oracle.shots.findIndex((s) => s.frames[0] === k.frames[0] && s.frames[1] === k.frames[1])
    if (i >= 0) done[i] = true
  }
  // when each whole read of a frame began, on the epoch's clock (the player's too), the first 20,000: a test holds them out
  // of the player's work
  const starts: number[] = []
  const begun = () => { if (starts.length < 20_000) starts.push(r3(now())) }
  const readGate = () => {
    const w = gate.pass()
    if (!w) { begun(); return undefined }
    return w.then(begun)
  }
  const options = { gate: readGate, ...(o.cut === 'nocheck' && { check: 'none' as const }) }
  const src = feed && await frameSource(g, feed, options)
  mark('ready')
  const ready = now()
  const base = oracle.media.first

  let head: Head = o.head ?? { ms: 0, playing: false }
  let stopped = false
  let wake: (() => void) | undefined
  const sleep = (ms?: number) => new Promise<void>((r) => {
    wake = r
    if (ms !== undefined) setTimeout(r, ms)
  })

  // where the time went, ms in all, and the frames each stage ran on
  const ms = stages()
  const spent = { read: 0, through: 0, again: 0, scout: 0, seedFree: 0, seeds: 0, cuts: 0, link: 0, attempt: 0, idle: 0, seeks: 0 }
  const frames = { read: 0, through: 0, again: 0, scouted: 0, seeded: 0, cuts: 0, link: 0, attempt: 0, analysed: 0 }
  const counts = { entries: 0, moved: 0, unreadable: 0, seeks: 0, jumps: 0, steps: 0 }
  const agree = new Map<string, number>()
  const log: { i: number, a: number, b: number, posted: number, head: number, playing: boolean, verdict: string, scout: string, ms: number }[] = []
  let at = -1

  const read = async (a: number, b: number) => {
    const got = await src!.range(base + a, base + b)
    for (const k of ['decode', 'copy', 'check', 'luma', 'wall', 'frames', 'reads'] as const) ms[k] += got.ms[k]
    return got
  }
  /** Frames read and dropped, a chunk at a time (a stretch passed, or a shot the scout does not run on). */
  const through = async (a: number, b: number) => {
    let refused = false
    for (let x = a; x <= b; x += CHUNK) {
      const got = await read(x, Math.min(b, x + CHUNK - 1))
      for (const l of got.luma) l.destroy()
      if (got.verdict === 'refused') refused = true
    }
    return refused
  }
  const wait = async (stage: Stage, count: number) => {
    const w = waits[stage] * count
    frames[stage] += count
    spent[stage] += w
    if (w > 0) await new Promise((r) => setTimeout(r, w))
  }
  const tallied = (r: Scouted) => {
    longestSubmit = Math.max(longestSubmit, r.longestSubmit)
    longestGpu = Math.max(longestGpu, r.longestGpu ?? 0)
  }

  /** A shot's frames as read so far: frames `from` .. `upTo` of the file read (the stretch before the shot read through and
   * dropped; `from` the first frame its cut scan is spent on), the luma of the shot's frames among them, and whether a
   * read of the shot was refused. */
  type Fetched = { step: Step, upTo: number, luma: GPUBuffer[], refused: boolean, ms: number, from: number }
  const scouted = (count: number) => count > 3 && count <= LONGEST
  /** Step's frames read, of its shot's at most `limit` (the rest read by `complete`). */
  const fetch = async (step: Step, limit = Infinity): Promise<Fetched> => {
    const s = oracle.shots[step.shot]!
    const [a, b] = s.frames
    const count = b - a + 1
    const t0 = performance.now()
    if (step.seek) counts.seeks++
    if (step.from < a) {
      await through(step.from, a - 1)
      spent.through += performance.now() - t0
      frames.through += a - step.from
    }
    const f: Fetched = { step, upTo: a - 1, luma: [], refused: false, ms: 0, from: step.from }
    const r0 = performance.now()
    if (!scouted(count)) {
      f.refused = await through(a, b)
      f.upTo = b
    } else {
      const to = Math.min(b, a + Math.max(1, limit) - 1)
      const got = await read(a, to)
      f.luma = got.luma
      f.refused = got.verdict === 'refused'
      f.upTo = to
    }
    spent.read += performance.now() - r0
    f.ms = performance.now() - t0
    return f
  }
  /** The rest of a shot read ahead in part: read on in order. */
  const complete = async (f: Fetched) => {
    const [, b] = oracle.shots[f.step.shot]!.frames
    if (f.upTo >= b) return
    const r0 = performance.now()
    const got = await read(f.upTo + 1, b)
    f.luma.push(...got.luma)
    f.refused ||= got.verdict === 'refused'
    f.upTo = b
    const d = performance.now() - r0
    spent.read += d
    f.ms += d
  }
  const drop = (f: Fetched) => { for (const l of f.luma) l.destroy(); f.luma = [] }
  // the second read of a moved attempt's shot, on a frame source of its own: the first reads on ahead meanwhile
  let againSrc: FrameSource | undefined

  /** Everything after the reads: the scout, the waits, the second read of an attempt, the entry posted. */
  const judge = async (f: Fetched) => {
    const step = f.step
    const i = step.shot
    const s = oracle.shots[i]!
    const [a, b] = s.frames
    const count = b - a + 1
    const t0 = performance.now()
    frames.read += count
    let verdict = 'not scouted'
    const unreadable = f.refused
    if (!scouted(count)) verdict = count <= 3 ? 'short' : 'passed'
    else if (f.refused) {
      drop(f)
      verdict = 'unreadable'
    } else if (o.cut === 'reads') drop(f)
    else {
      const held = gate.pass()
      if (held) await held
      const s0 = performance.now()
      const r = await sc.run(f.luma, undefined, { seeds: true })
      drop(f)
      tallied(r)
      verdict = r.verdict
      const gpu = seedsMs(r)
      spent.scout += performance.now() - s0
      spent.seedFree += gpu.free
      frames.scouted += count
      if (r.pairs) {
        spent.seeds += gpu.seeds
        frames.seeded += count
      }
    }
    const cut = o.cut === 'reads' || o.cut === 'scout'
    if (!cut) await wait('cuts', b + 1 - Math.min(a, f.from))
    const goes = reached(s.why)
    if (!cut && !unreadable && (verdict === 'goes on' || goes.attempt)) await wait('link', count)
    if (!cut && !unreadable && goes.attempt) {
      await wait('attempt', count)
      const g0 = performance.now()
      againSrc ??= await frameSource(g, feed!, options)
      const got = await againSrc.range(base + a, base + b)
      for (const k of ['decode', 'copy', 'check', 'luma', 'wall', 'frames', 'reads'] as const) ms[k] += got.ms[k]
      for (const l of got.luma) l.destroy()
      spent.again += performance.now() - g0
      frames.again += count
    }
    const entry = entryOf(s, unreadable)
    done[i] = true
    counts.entries++
    if (entry.verdict === 'moved') counts.moved++
    if (unreadable) counts.unreadable++
    frames.analysed += count
    weak = finished(weak, count)
    const key = `${s.why ?? '?'} / ${verdict}`
    agree.set(key, (agree.get(key) ?? 0) + 1)
    const took = f.ms + performance.now() - t0
    longestShot = Math.max(longestShot, took)
    log.push({ i, a, b, posted: r3(now()), head: r3(head.ms), playing: head.playing, verdict: entry.verdict, scout: verdict, ms: r3(took) })
    o.entry(entry, i)
  }

  /** Frames of the next shot read while this one is judged (ahead2: the reads beside the scout): as many as keep the
   * luma held at once within a longest shot's and AHEAD frames more. */
  const AHEAD = 48
  // the next step's reads, begun while the step before was judged
  let ahead: { step: Step, fetched: Promise<Fetched> } | undefined
  const forget = async () => {
    if (!ahead) return
    const f = await ahead.fetched
    ahead = undefined
    drop(f)
  }

  const run = async () => {
    while (!stopped && !weak.ended) {
      if (!may(weak)) { await sleep(); continue }
      const speed = weak.speeds.at(-1)
      const step = nextStep(plan, done, at, head, speed, tune)
      weak = busy(weak, !!step)
      if (!step) {
        await forget()
        const w0 = performance.now()
        await sleep()
        spent.idle += performance.now() - w0
        continue
      }
      counts.steps++
      if (step.seek && plan.shots[step.shot]!.due - head.ms >= tune.jump && speed !== undefined && speed < tune.slow) counts.jumps++
      let fetched: Promise<Fetched>
      const a = oracle.shots[step.shot]!.frames[0]
      if (ahead && ahead.step.shot === step.shot && ahead.step.from === step.from) fetched = ahead.fetched
      else if (ahead && ahead.step.from === step.from && ahead.step.shot < step.shot) {
        // the shot read ahead is passed now (its first output came too near): what of it was read counts as read
        // through, and the reads go on from there in order
        const f = await ahead.fetched
        drop(f)
        const passed = oracle.shots[ahead.step.shot]!.frames[0]
        frames.through += f.upTo + 1 - passed
        spent.through += f.ms
        fetched = fetch({ ...step, from: Math.min(a, f.upTo + 1), seek: false }).then((x) => ({ ...x, from: step.from }))
      } else {
        await forget()
        fetched = fetch(step)
      }
      ahead = undefined
      const f = await fetched
      await complete(f)
      const [, b] = oracle.shots[step.shot]!.frames
      at = b + 1
      // the next shot as it stands now, read while this one is judged
      if (!stopped && may(weak)) {
        const will = done.slice()
        will[step.shot] = true
        const next = nextStep(plan, will, at, head, speed, tune)
        if (next) ahead = { step: next, fetched: fetch(next, Math.max(AHEAD, LONGEST - (b + 1 - oracle.shots[step.shot]!.frames[0]))) }
      }
      await judge(f)
    }
    await forget()
    if (weak.ended && !told) o.ended?.(weak.ended)
  }
  const running = run()

  /** Where the play head is now: media ms, whether it plays, and the player's late and dropped outputs so far. */
  let heldBefore = 0
  const tell = (h: Head, lateSoFar = late) => {
    late = Math.max(late, lateSoFar)
    // the time held by the player since the last word of the page: a window held half its play counts no speed
    const heldNow = gate.stats().ms
    weak = heldFor(weak, heldNow - heldBefore)
    heldBefore = heldNow
    if (h.playing && head.playing && h.ms > head.ms && h.ms - head.ms < 5000) weak = played(weak, h.ms - head.ms, late, frameMs)
    head = h
    regate()
    const w = wake
    wake = undefined
    w?.()
  }

  /** The analysed frames ahead of the play head, as media seconds: from the head to the first shot not analysed. */
  const lead = () => {
    let i = plan.shots.findIndex((s) => s.due > head.ms) - 1
    if (i < -1) i = n - 1
    i = Math.max(0, i)
    while (i < n && done[i]) i++
    const to = i < n ? plan.shots[i]!.due : (oracle.shots.at(-1)!.first + oracle.shots.at(-1)!.outputs) * 1000 * oracle.fpsOut[1] / oracle.fpsOut[0]
    return r3(Math.max(0, to - head.ms) / 1000)
  }

  const stats = () => {
    const per = (x: number, f: number) => (f ? r3(x / f) : 0)
    const analysedFrames = oracle.shots.reduce((sum, s, i) => sum + (done[i] ? s.frames[1] - s.frames[0] + 1 : 0), 0)
    return {
      info: g.info, power: g.power, timestamps: g.timestamps, opened: r3(opened), ready: r3(ready - opened), marks, head, lead: lead(),
      share: r3(analysedFrames / oracle.media.frames), ended: weak.ended, paused: !may(weak) && !weak.ended, speeds: weak.speeds.map(r3), probed,
      counts: { ...counts }, frames: { ...frames },
      // ms a source frame of the frames each stage ran on
      perFrame: {
        decode: per(ms.decode, ms.frames), copy: per(ms.copy, ms.reads), check: per(ms.check, ms.frames), luma: per(ms.luma, ms.frames),
        read: per(spent.read, frames.read), through: per(spent.through, frames.through), again: per(spent.again, frames.again),
        scout: per(spent.scout, frames.scouted), seedFreeGpu: per(spent.seedFree, frames.scouted), seedsGpu: per(spent.seeds, frames.seeded),
        cuts: per(spent.cuts, frames.cuts), link: per(spent.link, frames.link), attempt: per(spent.attempt, frames.attempt),
      },
      spent: Object.fromEntries(Object.entries(spent).map(([k, v]) => [k, r3(v)])),
      longestSubmit: r3(longestSubmit), longestGpu: r3(longestGpu), longestShot: r3(longestShot), bytes: bytesRead,
      agree: Object.fromEntries(agree), uncaptured: [...g.uncaptured],
      // held for the player (or rule 3): times, ms in all, the longest, and the ms a read of it waited
      held: Object.fromEntries(Object.entries(gate.stats()).map(([k, v]) => [k, r3(v)])),
    }
  }

  return {
    tell,
    hold,
    stats,
    log: () => [...log],
    starts: () => ({ reads: [...starts], gate: gate.changes() }),
    done: () => [...done],
    stop: async () => {
      stopped = true
      gate.close()
      wake?.()
      await running
      src?.close()
      againSrc?.close()
      g.device.destroy()
    },
    ran: running,
  }
}
export type Analyst = Awaited<ReturnType<typeof analyst>>
