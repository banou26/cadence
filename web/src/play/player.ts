/** The player (play1): an episode played from its record in real time, run in a worker. The frame source reads the
 * viewer's own file (src/play/mkv.ts), the engine (src/render) makes each picture the queue (src/play/queue.ts) asks
 * for into a slot of its own, and at each refresh of the worker's canvas the picture of the output due is drawn. The
 * page's main thread only hands over the canvas and the controls: nothing here waits on it. */

import type { Bytes } from './mkv.ts'
import type { Clock } from './clock.ts'
import type { Job, Now, Picture, Queue, Tune } from './queue.ts'
import type { Power } from '../device.ts'
import type { Kind } from '../source/index.ts'
import type { Moved } from '../render/host.ts'

import { open } from '../device.ts'
import { H, W } from '../host.ts'
import { pacer } from '../pace.ts'
import { parse } from '../record/index.ts'
import { planOf, shotOf } from '../render/host.ts'
import { drawer, engine } from '../render/index.ts'
import { stages } from '../source/decode.ts'
import { repairOf } from '../source/host.ts'
import { frameSource } from '../source/index.ts'
import { submitter, tally } from '../submit.ts'
import { monotonic } from './clock.ts'
import { feedOfMkv } from './mkv.ts'
import { dueOf, made, next, outputs, queueOf, readDone, ready, refresh, seek, timelineOf } from './queue.ts'

export type Options = {
  bytes: Bytes
  record: string
  canvas?: OffscreenCanvas
  power?: Power
  accel?: HardwareAcceleration
  tune?: Partial<Tune>
  /** every picture made from media time `from` to `to` (ms) handed to `capture` with its codes (for looking at; the
   * times are then not the play's) */
  capture?: { from: number, to: number, take: (p: Picture, codes: ArrayBuffer) => Promise<void> }
  progress?: (what: string, done: number) => void
  clock?: Clock
}

const r3 = (x: number) => Math.round(x * 1000) / 1000

export const player = async (o: Options) => {
  const record = parse(o.record)
  const t = timelineOf(record)
  const g = await open(o.power ?? 'default')
  const { device } = g
  const e = await engine(g, 'tab')
  const d = o.canvas ? await drawer(g, o.canvas) : undefined
  const feed = await feedOfMkv(o.bytes, record.fpsIn, o.accel ?? 'prefer-hardware', (x) => o.progress?.('index', x))
  const base = record.media.first
  let kind: Kind | undefined
  let upload = 0
  const src = await frameSource(g, feed, {
    luma: false,
    into: (n, rgba, _row, k) => {
      const u0 = performance.now()
      e.put(n - base, rgba)
      upload += performance.now() - u0
      kind = k
    },
  })
  const q: Queue = queueOf(t, o.tune)
  const clock = o.clock ?? monotonic()
  let buffering = true
  const now = (): Now => ({ now: clock.now(), playing: clock.running(), buffering })
  const sub = submitter(g, pacer())
  // the submits' own times, summed as they come (a tally kept for the whole run would grow with every submit)
  const gpuBy: Record<string, number> = {}
  const submitted = { count: 0, longest: 0, longestGpu: 0, over100: 0, worst: [] as (string | number)[][] }
  const ring = Array.from({ length: q.tune.slots }, () => e.buffer(W * H * 4))
  const moved = new Map<number, Moved>()
  const movedOf = (i: number) => {
    if (!moved.has(i)) moved.set(i, shotOf(record.shots[i]!))
    return moved.get(i)!
  }
  let prepared = -1
  const ms = stages()
  // what the producer spends, by job kind, and the media time played
  const busy = { read: 0, make: 0, gpu: 0, wait: 0, reads: 0, makes: 0, longestRead: 0, longestMake: 0 }
  let drawMs = 0, drawn = 0, played = 0, lastNow = 0
  // the refreshes while the clock runs: a gap of over 50 ms (three refreshes) holds a picture on the screen too long;
  // one of over 180 ms is what a long task of 200 ms on the thread that refreshes makes
  const refreshes = { count: 0, gaps: 0, held: 0, longest: 0, last: 0 }
  // per start or seek: the time to its first picture and to the clock let go, and that picture (its codes read back
  // once shown, for a check against the source)
  const seeks: { to: number, at: number, first?: number, ready?: number, picture?: { k0: number, k1: number, frame?: number, shot: number }, codes?: Promise<ArrayBuffer> }[] = []
  let userPaused = true
  let closed = false
  let ended = false
  let wake: (() => void) | undefined
  const sleep = () => new Promise<void>((r) => { wake = r })
  const errors: string[] = []

  const doRead = async (job: Extract<Job, { do: 'read' }>) => {
    const r0 = performance.now()
    let got
    try {
      got = await src.range(base + job.from, base + job.to)
    } catch (error) {
      errors.push(String(error))
      readDone(q, job, Array.from({ length: job.to - job.from + 1 }, (_, i) => job.from + i))
      return
    }
    const took = performance.now() - r0
    for (const key of ['decode', 'copy', 'check', 'wall', 'frames', 'reads'] as const) ms[key] += got.ms[key]
    if (kind) e.setColour(repairOf(kind))
    busy.read += took
    busy.reads += job.to - job.from + 1
    busy.longestRead = Math.max(busy.longestRead, took)
    readDone(q, job, got.verdict === 'frames' ? [] : [...new Set([...got.failed, ...got.flushed])].map((n) => n - base), took)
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
    const m0 = performance.now()
    const p = job.picture
    const s = t.shots[p.shot]!
    const target = ring[job.slot]!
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
        const codes = sub.readBack(tally(), [[target, W * H * 4]])
        capturing++
        captured = captured.then(async () => { await o.capture!.take(p, await codes); capturing-- })
        if (capturing > 6) await captured
      }
      made(q, job, now(), ok, cost)
      traced(p.kind, p.k0, p.k1, m0, [issued, gpu])
    })
    inflight = done
    // the first output of a moved shot on trial is what the decision waits for
    if (p.trial) await done
  }
  let inflight: Promise<void> = Promise.resolve()
  let captured: Promise<void> = Promise.resolve()
  let capturing = 0

  const produce = async () => {
    while (!closed) {
      const job = next(q, now())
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
    if (closed) return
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
    lastNow = c.now
    const p = refresh(q, c)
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
        s.codes = sub.readBack(tally(), [[ring[p.slot]!, W * H * 4]])
      }
    }
    if (buffering && ready(q)) {
      buffering = false
      const s = seeks.at(-1)
      if (s && s.ready === undefined) s.ready = performance.now() - s.at
      if (!userPaused) clock.run()
    }
    const wakeUp = wake
    wake = undefined
    wakeUp?.()
    requestAnimationFrame(tick)
  }

  const seekTo = (to: number) => {
    clock.hold()
    clock.set(to)
    lastNow = to
    seek(q, to)
    prepared = -1
    buffering = true
    seeks.push({ to, at: performance.now() })
    trace.length = 0
  }
  seeks.push({ to: 0, at: performance.now() })
  const producing = produce()
  requestAnimationFrame(tick)

  const stats = () => {
    // a source frame lasts 41.7 ms of media time
    const frameMs = (1000 * record.fpsIn[1]) / record.fpsIn[0]
    const frames = played / frameMs
    const perFrame = (x: number) => (frames ? r3(x / frames) : 0)
    return {
      info: g.info, power: g.power, outputs: outputs(t), media: r3(clock.now()), playing: clock.running(), buffering, ended,
      head: q.head, totals: { ...q.totals, latest: r3(q.totals.latest) },
      fellBack: q.decisions.filter((x) => t.shots[x.shot]!.wants === 'convert' && x.mode === 'source').map((x) => ({ shot: x.shot, why: x.why, slack: r3(x.slack), need: x.need && r3(x.need) })),
      converted: q.decisions.filter((x) => x.mode === 'convert' && t.shots[x.shot]!.outputs > 0).map((x) => x.shot),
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
      refresh: { count: refreshes.count, gaps: refreshes.gaps, held: refreshes.held, longest: r3(refreshes.longest) },
      seeks: seeks.map((s) => ({ to: s.to, first: s.first && r3(s.first), ready: s.ready && r3(s.ready), picture: s.picture })),
      errors: [...errors], uncaptured: [...g.uncaptured],
    }
  }
  const settled = async () => {
    await inflight
    return {
      gpu: Object.fromEntries(Object.entries(gpuBy).map(([k, v]) => [k, r3(v)])), longestSubmit: r3(submitted.longest), longestGpu: r3(submitted.longestGpu),
      submits: submitted.count, over100: submitted.over100, worst: submitted.worst, trace: [...trace],
    }
  }

  return {
    play: () => { userPaused = false; if (!buffering) clock.run() },
    pause: () => { userPaused = true; clock.hold() },
    seek: seekTo,
    stats,
    settled,
    shot: (i: number) => ({ ...t.shots[i]!, count: q.counts.get(i) }),
    /** the first picture shown after start or seek `i`, its codes */
    peek: async (i: number) => {
      const s = seeks[i]
      return s?.codes && s.picture ? { codes: await s.codes, picture: s.picture } : undefined
    },
    perShot: () => [...q.counts.entries()].map(([i, c]) => ({ shot: i, ...c })),
    close: async () => {
      closed = true
      wake?.()
      await producing
      await inflight
      await captured
      src.close()
      for (const b of ring) b.destroy()
      d?.unconfigure()
      e.destroy()
      device.destroy()
    },
    duration: dueOf(t, outputs(t)),
    timeline: t,
  }
}
export type Player = Awaited<ReturnType<typeof player>>
