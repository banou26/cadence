/** The player (play1): an episode played from its record in real time, run in a worker. The frame source reads the
 * viewer's own file (src/play/mkv.ts), the engine (src/render) makes each picture the queue (src/play/queue.ts) asks
 * for into a slot of its own, and at each refresh of the worker's canvas the picture of the output due is drawn. The
 * page's main thread only hands over the canvas and the controls: nothing here waits on it. */

import type { Bytes, Index } from './mkv.ts'
import type { Clock } from './clock.ts'
import type { Job, Now, Picture, Queue, Tune } from './queue.ts'
import type { Power } from '../device.ts'
import type { Feed, FrameSource, Kind } from '../source/index.ts'
import type { ReadOptions } from '../source/decode.ts'
import type { Moved } from '../render/host.ts'
import type { Shot } from '../record/index.ts'
import type { SoundClock } from './clock.ts'
import type { SoundOut } from './sound.ts'
import type { Heard } from './speaker.ts'
import type { Mode as YieldMode } from '../analyse/yield.ts'
import type { Values } from './setting.ts'

import { open } from '../device.ts'
import { pacer } from '../pace.ts'
import { parse } from '../record/index.ts'
import { FAR, planOf, shotOf } from '../render/host.ts'
import { drawer, engine } from '../render/index.ts'
import { nativeFeed, stages } from '../source/decode.ts'
import { repairOf, units16 } from '../source/host.ts'
import { frameSource } from '../source/index.ts'
import { displaySize, largePicture, type Size } from '../source/size.ts'
import { submitter, tally } from '../submit.ts'
import { monotonic, soundClock } from './clock.ts'
import { holdOf } from '../analyse/yield.ts'
import { acceptsNative, requiresNative } from '../analyse/measured.ts'
import { cached, feedOfMkv } from './mkv.ts'
import { dueOf, enter, made, next, outputAt, outputs, queueOf, readDone, ready, refresh, seek, since, slackOf, switchTo, timelineOf } from './queue.ts'
import { choicesOf, playOf, settingLine, START } from './setting.ts'
import { soundOut } from './sound.ts'
import { trackOf } from './track.ts'

export type Options = {
  bytes: Bytes
  record: string
  /** Stops opening a player its worker has closed. An open player has its own close. */
  signal?: AbortSignal
  /** the file's index, read already (a file played with no record: its record was made from it) */
  index?: Index
  canvas?: OffscreenCanvas
  power?: Power
  accel?: HardwareAcceleration
  /** Try native I420 and the 16 bit renderer after checking a decoded frame. */
  native?: boolean
  /** The comparison rig checks the decoder's bytes against the gate's before they enter the renderer. */
  observe?: ReadOptions['observe']
  tune?: Partial<Tune>
  /** every picture made from media time `from` to `to` (ms) handed to `capture` with its codes (for looking at; the
   * times are then not the play's) */
  capture?: { from: number, to: number, take: (p: Picture, codes: ArrayBuffer) => Promise<void> }
  progress?: (what: string, done: number) => void
  /** the file's video index the moment it is read (check-ahead1: the page hands it to the analyst, which then reads
   * no index of its own) */
  indexed?: (index: Index) => void
  /** the producer gives no picture before this (check-ahead1: the analyst's store has answered, its kept entries in) */
  before?: Promise<unknown>
  clock?: Clock
  rate?: number
  /** ahead2: whether the analyst beside it is to hold (src/analyse/yield.ts), told the moment it changes, with the late
   * and dropped outputs so far (and again when they grow); `yields` the rule's mode */
  hold?: (hold: boolean, late: number) => void
  yields?: YieldMode
  /** (flags1 F3) the page's values of the setting (START when absent): every attempt of the record decided again under
   * them; a file played with no record (`index` given) has no setting */
  values?: Values
}

const r3 = (x: number) => Math.round(x * 1000) / 1000

/** The index of the video alone: what another reader of the file's pictures needs (its blocks, codec and size). */
export const videoIndex = (x: Index): Index => ({ codec: x.codec, priv: x.priv, width: x.width, height: x.height,
  ...(x.aspect !== undefined && { aspect: x.aspect }), blocks: x.blocks, scale: x.scale, audio: [] })

const prepare = async (o: Options, feed: Feed, native: boolean, base: number, slots: number, size: Size, uploaded: (k: Kind, ms: number) => void) => {
  o.signal?.throwIfAborted()
  const g = await open(o.power ?? 'default')
  const { device } = g
  let d: Awaited<ReturnType<typeof drawer>> | undefined, src: FrameSource | undefined
  let released = false
  const release = () => {
    if (!released) device.destroy()
    released = true
  }
  o.signal?.addEventListener('abort', release, { once: true })
  try {
    o.signal?.throwIfAborted()
    const display = { ...size, compact: native && largePicture(size) }
    const e = native ? await engine(g, display.compact ? 'i420' : 'reference', units16(), undefined, size)
      : await engine(g, 'tab', undefined, undefined, size)
    o.signal?.throwIfAborted()
    if (o.canvas) {
      o.canvas.width = size.width
      o.canvas.height = size.height
      d = await drawer(g, o.canvas, 'srgb', size)
    }
    o.signal?.throwIfAborted()
    const sub = submitter(g, pacer())
    const ring = Array.from({ length: slots }, () => e.buffer(size.width * size.height * 4))
    src = await frameSource(g, feed, native ? {
      native: true, luma: false, observe: o.observe, display,
      onCard: (n, rgb, k) => {
        const u0 = performance.now()
        e.putFromCard(n - base, rgb)
        uploaded(k, performance.now() - u0)
      },
    } : {
      luma: false, observe: o.observe, display,
      into: (n, rgba, _row, k) => {
        const u0 = performance.now()
        e.put(n - base, rgba)
        uploaded(k, performance.now() - u0)
      },
    })
    o.signal?.throwIfAborted()
    return { g, device, e, d, src, sub, ring, native }
  } catch (error) {
    src?.close()
    d?.unconfigure()
    release()
    throw error
  } finally {
    o.signal?.removeEventListener('abort', release)
  }
}

/** Open the file and check its codec before allocating the renderer. The caller closes the returned player. */
export const player = async (o: Options) => {
  o.signal?.throwIfAborted()
  const record = parse(o.record)
  // (flags1 F3) what plays: the record's shots under the page's values; a file with no record has none to choose
  const needsPlanes = requiresNative(record)
  let play = playOf(record, o.values ?? START)
  const t = timelineOf({ ...record, shots: play.shots })
  const feed = await feedOfMkv(o.bytes, record.fpsIn, o.accel ?? 'prefer-hardware', (x) => o.progress?.('index', x), o.index)
  o.signal?.throwIfAborted()
  o.indexed?.(videoIndex(feed.index))
  const base = record.media.first
  const planes = needsPlanes || o.native ? await nativeFeed(feed, base, o.signal) : undefined
  o.signal?.throwIfAborted()
  const check = async () => {
    if (!(await VideoDecoder.isConfigSupported(feed.config).catch(() => undefined))?.supported) throw new Error(`codec: ${feed.config.codec}, which this browser's video decoder refuses`)
  }
  if (!planes) await check()
  o.signal?.throwIfAborted()
  const q: Queue = queueOf(t, o.tune)
  const size = displaySize(feed.config)
  if (largePicture(size)) q.tune.layers = Math.min(q.tune.layers, 2 * FAR + 1)
  const pictureBytes = size.width * size.height * 4
  // a capture's clock runs at `rate` of real time (every picture read back before it is due); the queue's costs are
  // then its media time, so that it decides as in play
  const rate = o.rate ?? 1
  const frameMs = (1000 * record.fpsIn[1]) / record.fpsIn[0]
  // The sound: the file's default audio track, when this browser decodes it; its clock is the player's (the page's
  // until the page has an output for it and hears it), else the page's clock as before
  const track = trackOf(feed.index)
  const decodable = !!track?.config && rate === 1 && !!(await AudioDecoder.isConfigSupported(track.config).catch(() => undefined))?.supported
  const soundInfo = track && {
    codec: track.config?.codec ?? track.codec, rate: track.rate, channels: track.channels, language: track.language, name: track.name,
    why: track.config ? (decodable ? undefined : `this browser does not decode ${track.config.codec}`) : track.why,
    tracks: feed.index.audio.map((a) => ({ number: a.number, codec: a.codec, language: a.language, name: a.name, default: a.default, rate: a.out || a.rate, channels: a.channels })),
  }
  const sc: SoundClock | undefined = !o.clock && decodable ? soundClock({ rate: track!.rate, baseMs: base * frameMs }) : undefined
  const clock = o.clock ?? sc ?? monotonic(rate === 1 ? undefined : () => performance.now() * rate)
  let out: SoundOut | undefined
  let buffering = true
  const now = (): Now => ({ now: clock.now(), playing: clock.running(), buffering })
  let kind: Kind | undefined
  let upload = 0
  const uploaded = (k: Kind, ms: number) => {
    kind = k
    upload += ms
  }
  const { g, device, e, d, src, sub, ring, native } = await prepare(o, planes ?? feed, !!planes, base, q.tune.slots, size, uploaded).catch(async (error: unknown) => {
    if (!planes || o.signal?.aborted) throw error
    await check()
    return prepare(o, feed, false, base, q.tune.slots, size, uploaded)
  })
  const blocked = needsPlanes && !acceptsNative(record, feed.config.codec, native)
  const local = !!o.index && needsPlanes && !blocked
  const plain = blocked || (!!o.index && !local)
  if (blocked) {
    play = playOf(record, { ...START, value: 'none' })
    switchTo(q, play.of, 0)
  }
  // the submits' own times, summed as they come (a tally kept for the whole run would grow with every submit)
  const gpuBy: Record<string, number> = {}
  const submitted = { count: 0, longest: 0, longestGpu: 0, over100: 0, worst: [] as (string | number)[][] }
  const moved = new Map<number, Moved>()
  // by the shot's first frame: a record that grows splits its gaps, and the timeline's indices after them move
  const movedOf = (i: number) => {
    const s = t.shots[i]!
    if (!moved.has(s.a)) moved.set(s.a, shotOf(s.entry!, record.policy?.fill, size))
    return moved.get(s.a)!
  }
  let prepared = -1
  // the outputs due in the plays before the last start or seek, and in this one (from its first counted output)
  let dueBefore = 0
  const dueNow = () => Math.max(0, Math.min(q.seen, outputs(t) - 1) - q.count + 1)
  const warm = new Set<string>()
  const ms = stages()
  // what the producer spends, by job kind, and the media time played
  const busy = { read: 0, make: 0, gpu: 0, wait: 0, reads: 0, makes: 0, longestRead: 0, longestMake: 0 }
  let drawMs = 0, drawn = 0, played = 0, lastNow = 0
  // the refreshes while the clock runs: a gap of over 50 ms (three refreshes) holds a picture on the screen too long;
  // one of over 180 ms is what a long task of 200 ms on the thread that refreshes makes
  const refreshes = { count: 0, gaps: 0, held: 0, longest: 0, last: 0 }
  // the picture against the clock at each refresh while it plays: the clock's time less the due time of the output on
  // the screen (0 to one output when on time; more when a picture is held), in 0.1 ms bins up to 1 s, by minute of
  // media time; and the clock against the page's at the first refresh of each minute of play
  const lags = new Map<number, number[]>()
  let lagWorst = 0
  const pace: number[][] = []
  // ahead2: the slack at each refresh while it plays (src/play/queue.ts slackOf), 10 ms bins from -1 s to 3 s, in the
  // first 20 s of media after a start or a seek and after; and the producer by stage, each second of the page's clock
  const slacks = { start: Array.from({ length: 401 }, () => 0), steady: Array.from({ length: 401 }, () => 0), least: Infinity }
  const seconds: number[][] = []
  // ahead2: what each refresh put on the canvas while it played, the first 1,500 after the start (or the last seek) and
  // the last 1,500: [page ms, media ms, the output due, the picture on the screen after it (k0, k1; -1 none), 1 when
  // it was drawn at this refresh, the media ms its picture was finished at]
  const screens: { first: number[][], last: number[][] } = { first: [], last: [] }
  let second = { at: 0, played: 0, read: 0, copy: 0, check: 0, decode: 0, upload: 0, make: 0, gpu: 0, wait: 0, least: Infinity }
  const seeks: { to: number, at: number, first?: number, ready?: number, picture?: { k0: number, k1: number, frame?: number, shot: number }, moved?: { sound: number, picture: number, after: number, sample?: number } }[] = []
  // The rig can inspect the current seek's first picture. Keeping it in the history would retain 8 MB per seek.
  let peek: { codes?: Promise<ArrayBuffer> } | undefined
  let userPaused = true
  let closed = false
  let ended = false
  let wake: (() => void) | undefined
  const sleep = () => new Promise<void>((r) => { wake = r })
  const stopped = Promise.withResolvers<void>()
  const stopProducer = () => {
    stopped.resolve()
    src.close()
    wake?.()
  }
  const errors: string[] = []
  const slowReads: number[][] = []
  // A lost device (the GPU process gone, or the device destroyed) ends the play: nothing more is made, shown or
  // counted, and `lost` says why (the worker then starts a new player at the same time)
  let lost: string | undefined
  const gone = device.lost.then((x) => {
    if (closed) return undefined
    lost = `${x.reason}: ${x.message}`
    stopProducer()
    return lost
  })

  const doRead = async (job: Extract<Job, { do: 'read' }>) => {
    const r0 = performance.now()
    let got
    try {
      got = await src.range(base + job.from, base + job.to, native ? 'card' : undefined)
    } catch (error) {
      if (closed || lost) return
      errors.push(String(error))
      readDone(q, job, Array.from({ length: job.to - job.from + 1 }, (_, i) => job.from + i))
      return
    }
    if (closed || lost) return
    const took = performance.now() - r0
    for (const key of ['decode', 'copy', 'check', 'wall', 'frames', 'reads'] as const) ms[key] += got.ms[key]
    if (kind && !native) e.setColour(repairOf(kind))
    busy.read += took
    busy.reads += job.to - job.from + 1
    busy.longestRead = Math.max(busy.longestRead, took)
    // a read over 250 ms: its frames, its time and the media time at its end (a stall's cause; at most 50 kept)
    if (took > 250 && slowReads.length < 50) slowReads.push([job.from, job.to, Math.round(took), Math.round(clock.now()), got.passes, got.rejected.length])
    readDone(q, job, got.verdict === 'frames' ? [] : [...new Set([...got.failed, ...got.flushed])].map((n) => n - base), took * rate)
    traced('read', job.from, job.to, r0)
  }
  // the jobs after each start or seek, for a look at where the time went: [what, first, last, ms from the seek to its
  // start and to its end, media time at its end]
  const trace: (string | number)[][] = []
  const traced = (what: string, a: number, b: number, t0: number, more: number[] = []) => {
    const s = seeks.at(-1)!
    // the first 300 jobs after a start or a seek, and the last 300
    if (trace.length >= 600) trace.splice(300, 1)
    trace.push([what, a, b, Math.round(t0 - s.at), Math.round(performance.now() - s.at), Math.round(clock.now()), ...more.map((x) => Math.round(x * 10) / 10)])
  }
  // A make is issued and the producer goes on: the picture is made when the GPU has done its passes (in order), and the
  // cost learned is the producer's own time to issue it plus those passes' time on the GPU's clock (a wait for the GPU
  // would make every output cost the round trip of a submit: 4 ms on the 5090)
  const doMake = async (job: Extract<Job, { do: 'make' }>) => {
    const p = job.picture
    const s = t.shots[p.shot]!
    const target = ring[job.slot]!
    // The first output of a kind on this engine costs several times a later one (check-play1, forty seeks into moved
    // shots: a pan 8.3 ms on the 5090 for 0.7, 15.7 ms on the AMD part for 5), and a trial measured so ruled out its
    // shot and the moved shots after it. It is made once untimed first: the trial measures what the kind costs.
    if (p.kind !== 'source' && !warm.has(p.kind)) {
      warm.add(p.kind)
      const m = movedOf(p.shot)
      await sub.group(p.kind, [e.output(planOf(m, (p.k0 * t.step[0]) / t.step[1] - s.a), m.tau, target, s.a)], tally()).catch(() => undefined)
      await device.queue.onSubmittedWorkDone()
    }
    const m0 = performance.now()
    const tl = tally()
    let ok = true
    try {
      if (p.kind === 'source') {
        const n = p.frame! - s.a
        if (p.frame !== prepared) { await sub.group('prepare', [e.prepare(n, s.a)], tl); prepared = p.frame! }
        await sub.group('repeat', [e.repeated(n, target, false, s.a)], tl)
      } else {
        const m = movedOf(p.shot)
        const plan = planOf(m, (p.k0 * t.step[0]) / t.step[1] - s.a)
        if (plan.n + s.a !== prepared) { await sub.group('prepare', [e.prepare(plan.n, s.a)], tl); prepared = plan.n + s.a }
        await sub.group(p.kind, [e.output(plan, m.tau, target, s.a)], tl)
      }
    } catch (error) {
      ok = false
      errors.push(String(error))
    }
    const issued = performance.now() - m0
    busy.make += issued
    busy.makes++
    const done = device.queue.onSubmittedWorkDone().then(async () => {
      const passes = await Promise.all(tl.gpu)
      for (const x of passes) {
        if (!x) continue
        gpuBy[x.name] = (gpuBy[x.name] ?? 0) + x.ms
        submitted.longestGpu = Math.max(submitted.longestGpu, x.ms)
      }
      for (const w of await Promise.all(tl.submits)) {
        submitted.longest = Math.max(submitted.longest, w.ms)
        // a submit over 100 ms by the page's clock: what it was, when, and its passes' own time on the GPU
        if (w.ms > 100) {
          submitted.over100++
          if (submitted.worst.length < 20) submitted.worst.push([p.kind, p.k0, Math.round(w.ms * 10) / 10, Math.round(clock.now()), Math.round(passes.reduce((a, x) => a + (x?.ms ?? 0), 0) * 100) / 100])
        }
      }
      submitted.count += tl.submits.length
      const gpu = passes.reduce((sum, x) => sum + (x?.ms ?? 0), 0)
      const cost = g.timestamps ? issued + gpu : performance.now() - m0
      busy.gpu += gpu
      busy.longestMake = Math.max(busy.longestMake, cost)
      if (o.capture && job.epoch === q.epoch && dueOf(t, p.k0) >= o.capture.from && dueOf(t, p.k0) < o.capture.to) {
        // read back before the slot can be given again (the device's queue is in order), handed over behind the play;
        // when 6 wait, the picture waits for them (its outputs then count late: the capture's, not the play's)
        const codes = sub.readBack(tally(), [[target, pictureBytes]])
        capturing++
        captured = captured.then(async () => { await o.capture!.take(p, await codes); capturing-- })
        if (capturing > 6) await captured
      }
      if (lost) return
      made(q, job, now(), ok, cost * rate)
      traced(p.kind, p.k0, p.k1, m0, [issued, gpu])
    }).catch((error) => { errors.push(String(error)) })
    inflight = done
    // the first output of a moved shot on trial is what the decision waits for
    if (p.trial) await done
  }
  let inflight: Promise<void> = Promise.resolve()
  let captured: Promise<void> = Promise.resolve()
  let capturing = 0

  // ahead2: what the analyst is told (src/analyse/yield.ts): the producer at work, or waiting with all it may made
  let working = false, full = false, holding = false, toldLate = 0
  // the producer's ms a source frame over the last second of play (undefined while paused or just begun)
  let recent: number | undefined
  // the producer's periods at work, [from, to] on the epoch's clock (performance.timeOrigin + now: the analyst's too),
  // the first 4,000: a test holds the analyst's reads out of them
  const work: number[][] = []
  let workFrom = 0
  const epochNow = () => performance.timeOrigin + performance.now()
  // what it asked, [epoch ms, hold] at each change, the first 4,000, with or without an analyst to tell (a test lays
  // the analyst's reads beside them)
  const asked: [number, boolean][] = []
  const yields = () => {
    const c = now()
    const h = holdOf(holding, { slack: slackOf(q, c), buffering: c.buffering, working, full, loop: recent }, o.yields)
    const l = q.totals.late + q.totals.dropped
    if (h !== holding && asked.length < 4000) asked.push([r3(epochNow()), h])
    if (h !== holding || l > toldLate) {
      holding = h
      toldLate = l
      o.hold?.(h, l)
    }
  }
  const produce = async () => {
    await (o.before && Promise.race([o.before, stopped.promise]))
    while (!closed && !lost) {
      const job = next(q, now())
      const was = working
      working = job.do === 'read' || job.do === 'make'
      full = job.do === 'wait' || job.do === 'end'
      if (working && !was) workFrom = epochNow()
      if (!working && was && work.length < 4000) work.push([r3(workFrom), r3(epochNow())])
      yields()
      if (job.do === 'read') await doRead(job)
      else if (job.do === 'make') await doMake(job)
      else {
        if (job.do === 'end') ended = true
        const w0 = performance.now()
        await sleep()
        busy.wait += performance.now() - w0
        traced(job.do, 0, 0, w0)
      }
    }
  }

  const tick = () => {
    if (closed || lost) return
    const c = now()
    const w = performance.now()
    if (c.playing) {
      played += c.now - lastNow
      if (refreshes.last) {
        const gap = w - refreshes.last
        refreshes.longest = Math.max(refreshes.longest, gap)
        if (gap > 50) refreshes.gaps++
        if (gap > 180) refreshes.held++
      }
      refreshes.count++
      refreshes.last = w
    } else refreshes.last = 0
    const p = refresh(q, c)
    if (c.playing && q.shown && c.now > lastNow) {
      const on = Math.min(outputAt(t, c.now), q.shown.k1 - 1)
      const lag = c.now - dueOf(t, on)
      const minute = Math.floor(c.now / 60_000)
      if (!lags.has(minute)) {
        lags.set(minute, Array.from({ length: 10_001 }, () => 0))
        pace.push([Math.round(performance.now()), r3(c.now)])
      }
      lags.get(minute)![Math.min(10_000, Math.max(0, Math.round(lag * 10)))]!++
      lagWorst = Math.max(lagWorst, lag)
      // the first refresh after a start or seek at which the clock moved: the sound's time and the picture's
      const s = seeks.at(-1)
      if (s && !s.moved && c.now > s.to) s.moved = { sound: r3(c.now), picture: r3(dueOf(t, on)), after: r3(performance.now() - s.at), sample: sc?.stats().span?.sample }
    }
    lastNow = c.now
    if (c.playing) {
      const slack = slackOf(q, c)
      const s0 = seeks.at(-1)
      slacks[s0 && c.now - s0.to < 20_000 ? 'start' : 'steady'][Math.min(400, Math.max(0, Math.round(slack / 10) + 100))]!++
      slacks.least = Math.min(slacks.least, slack)
      second.least = Math.min(second.least, slack)
    }
    if (w - second.at >= 1000) {
      const now = { at: w, played, read: busy.read, copy: ms.copy, check: ms.check, decode: ms.decode, upload, make: busy.make, gpu: busy.gpu, wait: busy.wait, least: Infinity }
      // the loop over the last second of play, what the analyst is told by (src/analyse/yield.ts); none while paused
      const frames = (played - second.played) / frameMs
      recent = second.at && frames > 12 ? (now.read + now.make - second.read - second.make) / frames : undefined
      if (second.at && seconds.length < 3600) {
        const d = (k: keyof typeof now) => r3(now[k] - second[k])
        seconds.push([r3(w), r3(clock.now()), r3((played - second.played) / frameMs), d('read'), d('copy'), d('check'), d('decode'), d('upload'), d('make'), d('gpu'), d('wait'), Number.isFinite(second.least) ? r3(second.least) : -1e9])
      }
      second = now
    }
    if (c.playing) {
      const on = p && p.slot !== undefined ? p : q.shown
      const row = [r3(w), r3(c.now), outputAt(t, Math.max(0, c.now)), on?.k0 ?? -1, on?.k1 ?? -1, p && p.slot !== undefined ? 1 : 0, on?.at !== undefined ? r3(on.at) : -1]
      if (screens.first.length < 1500) screens.first.push(row)
      else {
        screens.last.push(row)
        if (screens.last.length > 1500) screens.last.shift()
      }
    }
    if (p && p.slot !== undefined) {
      if (d) {
        const d0 = performance.now()
        d.show(ring[p.slot]!)
        drawMs += performance.now() - d0
        drawn++
      }
      const s = seeks.at(-1)
      if (s && s.first === undefined) {
        s.first = performance.now() - s.at
        s.picture = { k0: p.k0, k1: p.k1, frame: p.frame, shot: p.shot }
        if (peek) peek.codes = sub.readBack(tally(), [[ring[p.slot]!, pictureBytes]])
      }
    }
    if (buffering && ready(q)) {
      buffering = false
      const s = seeks.at(-1)
      if (s && s.ready === undefined) s.ready = performance.now() - s.at
      if (!userPaused) clock.run()
    }
    yields()
    const wakeUp = wake
    wake = undefined
    wakeUp?.()
    requestAnimationFrame(tick)
  }

  // Hold the sound before deciding a whole episode. The viewer stays at the instant they chose the new setting.
  const seekTo = (to: number, values?: Values, inspect = false) => {
    const at = performance.now()
    peek = inspect ? {} : undefined
    dueBefore = values ? 0 : dueBefore + dueNow()
    clock.hold()
    clock.set(to)
    lastNow = to
    if (values) {
      play = playOf(record, values)
      switchTo(q, play.of, to)
    } else seek(q, to)
    prepared = -1
    buffering = true
    ended = false
    seeks.push({ to, at })
    full = false
    yields()
    trace.length = 0
    screens.first = []
    screens.last = []
    const w = wake
    wake = undefined
    w?.()
  }
  seeks.push({ to: 0, at: performance.now() })
  const producing = produce()
  requestAnimationFrame(tick)

  const stats = () => {
    // a source frame lasts 41.7 ms of media time
    const frames = played / frameMs
    const perFrame = (x: number) => (frames ? r3(x / frames) : 0)
    const counts = since(q)
    return {
      info: g.info, power: g.power, native, local, outputs: outputs(t), media: r3(clock.now()), playing: clock.running(), buffering, ended,
      // the play's counts from the last switch of the setting (all of them before any)
      head: q.head, due: dueBefore + dueNow(), totals: { ...counts.totals, latest: r3(counts.totals.latest) },
      fellBack: counts.decisions.filter((x) => x.wants === 'convert' && x.mode === 'source').map((x) => ({ shot: x.shot, a: x.a, why: x.why, slack: r3(x.slack), need: x.need && r3(x.need) })),
      converted: counts.decisions.filter((x) => x.mode === 'convert' && x.outputs > 0).map((x) => x.shot),
      convertedAt: counts.decisions.filter((x) => x.mode === 'convert' && x.outputs > 0).map((x) => x.a),
      // (flags1 F3) the page's values as played, the setting's words and numbers for the whole record (none with no
      // record), and the epoch of the last switch
      values: play.values, switched: q.switched.epoch,
      // the late and dropped outputs of the whole play, whatever the switches (what the analyst is told: it keeps the most)
      lateAll: q.totals.late + q.totals.dropped,
      setting: plain ? undefined : settingLine(record, play.values, play.numbers),
      // a record that grows: entries taken in their place, and kept for the next seek
      entries: { ...q.entries, pending: q.pending.length },
      // the last decisions, with their epoch and the cost they rested on
      decided: q.decisions.slice(-12).map((x) => ({ ...x, slack: r3(x.slack), need: x.need && r3(x.need), cost: x.cost && r3(x.cost) })),
      costs: Object.fromEntries(Object.entries(q.costs).map(([k, v]) => [k, r3(v!)])),
      // the producer's time a source frame played, and its share of 41.7 ms
      sourceFrames: r3(frames), loop: perFrame(busy.read + busy.make), share: frames ? r3((busy.read + busy.make) / frames / frameMs) : 0,
      stages: {
        reads: busy.reads, makes: busy.makes, longestRead: r3(busy.longestRead), longestMake: r3(busy.longestMake),
        decode: perFrame(ms.decode), copy: perFrame(ms.copy), check: perFrame(ms.check), upload: perFrame(upload),
        read: perFrame(busy.read), make: perFrame(busy.make), draw: drawn ? r3(drawMs / drawn) : 0, drawn,
      },
      slowReads: [...slowReads],
      refresh: { count: refreshes.count, gaps: refreshes.gaps, held: refreshes.held, longest: r3(refreshes.longest), hz: played ? r3(refreshes.count / (played / 1000)) : 0 },
      seeks: seeks.map((s) => ({ to: s.to, first: s.first && r3(s.first), ready: s.ready && r3(s.ready), picture: s.picture })),
      errors: [...errors], uncaptured: [...g.uncaptured], lost,
      sound: soundInfo && { ...soundInfo, clock: sc?.stats(), out: out?.stats() },
      lag: lagOf(),
      wait: perFrame(busy.wait),
      slack: slackStats(),
      seekLags: seeks.map((s) => s.moved),
    }
  }
  const slackStats = () => {
    const at = (h: number[], f: number) => {
      const n = h.reduce((a, x) => a + x, 0)
      let seen = 0
      for (let i = 0; i < h.length; i++) { seen += h[i]!; if (n && seen >= f * n) return (i - 100) * 10 }
      return undefined
    }
    const of = (h: number[]) => ({ refreshes: h.reduce((a, x) => a + x, 0), p01: at(h, 0.001), p1: at(h, 0.01), p5: at(h, 0.05), median: at(h, 0.5) })
    return { start: of(slacks.start), steady: of(slacks.steady), least: Number.isFinite(slacks.least) ? r3(slacks.least) : undefined }
  }
  const lagOf = () => {
    const at = (h: number[], f: number) => {
      const n = h.reduce((a, x) => a + x, 0)
      let seen = 0
      for (let i = 0; i < h.length; i++) { seen += h[i]!; if (seen >= f * n) return i / 10 }
      return 0
    }
    const all = Array.from({ length: 10_001 }, () => 0)
    for (const h of lags.values()) h.forEach((x, i) => { all[i]! += x })
    const minutes = [...lags.keys()].sort((a, b) => a - b)
    const first = lags.get(minutes[0]!), last = lags.get(minutes.at(-1)!)
    return {
      refreshes: all.reduce((a, x) => a + x, 0), median: at(all, 0.5), p99: at(all, 0.99), worst: r3(lagWorst),
      firstMinute: first && { minute: minutes[0], median: at(first, 0.5), p99: at(first, 0.99) },
      lastMinute: last && { minute: minutes.at(-1), median: at(last, 0.5), p99: at(last, 0.99) },
      pace: [...pace],
    }
  }
  const settled = async () => {
    await inflight
    return {
      gpu: Object.fromEntries(Object.entries(gpuBy).map(([k, v]) => [k, r3(v)])), longestSubmit: r3(submitted.longest), longestGpu: r3(submitted.longestGpu),
      submits: submitted.count, over100: submitted.over100, worst: submitted.worst, trace: [...trace],
      // each second: [page ms, media ms, source frames played, ms of read, copy, check, decode wait, upload, make
      // issued, make GPU, producer waiting, least slack]
      seconds: [...seconds],
      work: [...work],
      asked: [...asked],
      screens: { first: [...screens.first], last: [...screens.last] },
    }
  }

  let closing: Promise<void> | undefined
  const close = async () => {
    closed = true
    out?.close()
    if (!lost) stopProducer()
    try {
      await producing
      await inflight
      await captured
    } finally {
      for (const b of ring) b.destroy()
      // the canvas of a lost device's player is the next player's
      if (!lost) d?.unconfigure()
      e.destroy()
      device.destroy()
    }
  }

  return {
    play: () => { userPaused = false; if (!buffering) clock.run() },
    pause: () => { userPaused = true; clock.hold() },
    /** Seek to media time in ms. Only the rig asks to inspect the first picture, via `peek`. */
    seek: (to: number, inspect = false) => seekTo(to, undefined, inspect),
    /** an entry of a record that grows (src/play/queue.ts `enter`) */
    enter: (s: Shot) => {
      if (plain) return 'ignored' as const
      const as = enter(q, s, play.of)
      const w = wake
      wake = undefined
      w?.()
      return as
    },
    /** (flags1 F3) a switch of the setting: every shot decided again under `values`, rebuilt in place, and a seek to the
     * play head (paused stays paused); the counts start again */
    set: (values: Values) => { if (!plain) seekTo(clock.now(), values) },
    /** the values the select offers for the record (none for a file with no record) */
    local, choices: plain ? [] : choicesOf(record),
    values: () => play.values,
    /** each shot of the timeline that is not a gap as it plays now: [first frame, wants, kind, held outputs (global)] */
    plan: () => t.shots.filter((s) => !s.gap).map((s) => [s.a, s.wants, s.kind, [...(s.held ?? [])]] as const),
    stats,
    settled,
    shot: (i: number) => ({ ...t.shots[i]!, count: q.counts.get(i) }),
    /** The first picture of the current seek `i`, only when inspection was requested. */
    peek: async (i: number) => {
      const s = seeks[i]
      return i === seeks.length - 1 && peek?.codes && s?.picture ? { codes: await peek.codes, picture: s.picture } : undefined
    },
    perShot: () => [...q.counts.entries()].map(([i, c]) => ({ shot: i, ...c })),
    /** why the device was lost, once it is (never when closed) */
    lost: gone,
    /** the device lost on purpose (the rig's test of that path) */
    lose: () => device.destroy(),
    /** the sound's output, by the port the page gives (the other end is its worklet's) */
    attachSound: (port: MessagePort) => {
      if (!sc || !track) return
      out?.close()
      const read = cached(o.bytes, 2 << 20)
      out = soundOut(track, read, port)
      sc.attach(out)
    },
    /** the context's time heard at a moment, or undefined while the page hears nothing */
    heard: (h: Heard | undefined) => sc?.heard(h),
    sound: soundInfo,
    close: () => closing ??= close(),
    duration: dueOf(t, outputs(t)),
    timeline: t,
  }
}
export type Player = Awaited<ReturnType<typeof player>>
