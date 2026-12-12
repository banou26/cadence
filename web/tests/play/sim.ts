import type { Job, Picture, Queue, QShot, Timeline } from '../../src/play/queue.ts'
import type { Shot } from '../../src/record/index.ts'
import type { Track } from '../../src/record/track.ts'

import { enter, made, next, outputAt, queueOf, readDone, ready, refresh, seek, switchTo } from '../../src/play/queue.ts'
import { outputsOf, stepOf } from '../../src/record/timeline.ts'

// A player simulated in node: a clock of its own (ms), one producer doing the queue's jobs at costs a test gives, a
// display refreshing at its own rate, the viewer's pause, resume and seek at given times, and a store of LAYERS frames
// written by the reads as the engine's is. It records everything the rules are held to.

export const STEP = stepOf([24000, 1001], [60000, 1001])

/** A shot of the simulated timeline, as the record's would be: `wants`, `kind` and `held` as timelineOf takes them. */
export type Plan = { frames: number, wants?: 'convert' | 'source', kind?: 'pan' | 'zoom', held?: number[] }

/** The record's shot a plan is (its tracks made up: only their models are read), at frames `range`. */
export const shotFor = (s: Plan, range: [number, number], first: number, outputs: number): Shot => (s.wants ?? 'source') === 'source'
  ? { frames: range, first, outputs, verdict: 'repeat' }
  : { frames: range, first, outputs, verdict: 'moved', moved: { tau: 0, tracks: [{ model: s.kind === 'zoom' ? 'similarity' : 'translation' } as Track], lead: 0, held: (s.held ?? []).map((k) => ({ k, t: 0, why: 'made up' })) } }

/** A timeline from shots of `frames` frames each, of the given wants and kinds; `held`: the outputs (in the shot, 0 its
 * first) the record holds. Each shot carries its record's shot (`entry`, shotFor). */
export const timelineOf = (shots: Plan[]): Timeline => {
  let a = 0
  const ranges = shots.map((s) => { const r: [number, number] = [a, a + s.frames - 1]; a += s.frames; return r })
  const outs = outputsOf(ranges, STEP)
  const list: QShot[] = shots.map((s, i) => {
    const wants = s.wants ?? 'source'
    return {
      a: ranges[i]![0], b: ranges[i]![1], first: outs[i]!.first, outputs: outs[i]!.outputs, wants,
      ...(wants === 'source' && { why: 'repeat' as const }), kind: wants === 'convert' ? (s.kind ?? 'pan') : 'source',
      ...(s.held?.length && { held: new Set(s.held.map((k) => outs[i]!.first + k)) }),
      entry: shotFor(s, ranges[i]!, outs[i]!.first, outs[i]!.outputs),
    }
  })
  return { shots: list, step: STEP, fpsOut: [60000, 1001] }
}

/** A switch of the setting: the shots of `plans` (one a shot of the timeline, in order) in place of the record's. */
export const restate = (plans: Plan[]) => (s: Shot): Shot => {
  const t = timelineOf(plans)
  return t.shots.find((x) => x.a === s.frames[0])!.entry!
}

/** the viewer's controls, an entry of a record that grows arriving, and a switch of the setting (`of`: each record's
 * shot as the new setting decides it) */
export type Event = { at: number, do: 'pause' | 'play' | 'seek' | 'entry' | 'switch', to?: number, shot?: Shot, of?: (s: Shot) => Shot }

export type SimOptions = {
  /** a job's time in ms, at wall time `now` */
  cost: (job: Job, now: number) => number
  refreshHz?: number
  events?: Event[]
  /** frames the source refuses */
  refuse?: Set<number>
  /** the decoder at the stream's end (the hardware one here): its last `flushed` frames come only by a flush and are
   * refused; a read that stops short of the end within `tail` of it flushes the decoder, so the next read decodes
   * again from the key frame (`again` ms more) */
  end?: { flushed: number, tail: number, again: number }
  until?: number
  tune?: Parameters<typeof queueOf>[1]
  costs?: Parameters<typeof queueOf>[2]
  layers?: number
  /** a make's passes on the GPU: the producer goes on once it has issued them (its `cost`), the picture is made when
   * the GPU has done them, in order behind every pass before */
  gpu?: (job: Job) => number
  /** a make whose passes fail (the engine threw): it comes back not made */
  fail?: (job: Job) => boolean
}

export type Shown = { wall: number, media: number, head: number, picture: Picture, epoch: number }

export const simulate = (t: Timeline, o: SimOptions) => {
  const q = queueOf(t, o.tune, o.costs)
  const layers = o.layers ?? 32
  const store = new Int32Array(layers).fill(-1)
  const refreshMs = 1000 / (o.refreshHz ?? 60)
  const events = [...(o.events ?? [])].sort((x, y) => x.at - y.at)
  const until = o.until ?? Infinity
  // the clock: media = anchor + (wall - since) while running
  let wall = 0, anchor = 0, since = 0, running = false, buffering = true, paused = false
  const media = () => (running ? anchor + (wall - since) : anchor)
  const now = () => ({ now: media(), playing: running, buffering })
  const hold = () => { anchor = media(); running = false }
  const go = () => { since = wall; running = true }
  // the job the producer does, its end and its cost (asked once)
  let busy: { job: Job, end: number, cost: number } | undefined
  // makes issued, on the GPU: each done at its time, in order
  const onGpu: { job: Job, end: number, cost: number }[] = []
  let gpuFree = 0
  let flushedBefore = false
  let inFlight = 0
  let idle = false
  let nextRefresh = 0
  const shown: Shown[] = []
  const screen: { head: number, on?: Picture, epoch: number }[] = []
  const violations: string[] = []
  const makes: { job: Job, head: number, inUse: number, listed: number }[] = []
  const reads: { from: number, to: number, seek: boolean, wall: number }[] = []
  const firstPicture: { seekAt: number, shownAt?: number }[] = [{ seekAt: 0 }]
  let ended = false
  const entered: { at: number, head: number, as: string }[] = []
  const jobs: Job[] = []
  const start = () => {
    const job = next(q, now())
    if (job.do === 'wait') { idle = true; return }
    if (job.do === 'end') { idle = true; ended = true; return }
    idle = false
    jobs.push(job)
    if (job.do === 'read') reads.push({ from: job.from, to: job.to, seek: job.seek, wall })
    if (job.do === 'make') {
      const p = job.picture
      for (let f = p.lo; f <= p.hi; f++) if (!q.unreadable.has(f) && store[f % layers] !== f) violations.push(`picture ${p.k0} made with frame ${f} not in the store`)
      makes.push({ job, head: q.head, inUse: q.tune.slots - q.free.length, listed: q.pictures.length })
    }
    let cost = o.cost(job, wall)
    if (job.do === 'read' && o.end) {
      const last = t.shots.at(-1)!.b
      if (flushedBefore) cost += o.end.again
      flushedBefore = job.to >= last - o.end.tail && job.to < last
    }
    busy = { job, end: wall + cost, cost }
  }
  const finish = () => {
    const { job, cost } = busy!
    busy = undefined
    if (job.do === 'read') {
      const last = t.shots.at(-1)!.b
      const missing: number[] = []
      for (let f = job.from; f <= job.to; f++) {
        if (o.refuse?.has(f) || (o.end !== undefined && f > last - o.end.flushed)) missing.push(f)
        else store[f % layers] = f
      }
      readDone(q, job, missing, cost)
    } else if (job.do === 'make') {
      if (o.gpu) {
        gpuFree = Math.max(gpuFree, wall) + o.gpu(job)
        onGpu.push({ job, end: gpuFree, cost: cost + o.gpu(job) })
        inFlight = Math.max(inFlight, onGpu.length)
      } else made(q, job, now(), !o.fail?.(job), cost)
    }
    start()
  }
  start()
  for (let guard = 0; guard < 5_000_000; guard++) {
    const ev = events[0]
    const tBusy = busy ? busy.end : Infinity
    const tGpu = onGpu.length ? onGpu[0]!.end : Infinity
    const tNext = Math.min(tBusy, nextRefresh, ev ? ev.at : Infinity, tGpu)
    if (tNext > until) break
    wall = tNext
    if (ev && ev.at === wall) {
      events.shift()
      if (ev.do === 'entry') { entered.push({ at: wall, head: outputAt(t, media()), as: enter(q, ev.shot!) }); if (idle && !busy) start() }
      if (ev.do === 'pause') { paused = true; hold() }
      if (ev.do === 'play') { paused = false; if (!buffering) go() }
      if (ev.do === 'seek' || ev.do === 'switch') {
        hold()
        // a switch seeks to the play head
        if (ev.do === 'seek') anchor = ev.to!
        if (ev.do === 'seek') seek(q, ev.to!)
        else switchTo(q, ev.of!, anchor)
        store.fill(-1)
        buffering = true
        firstPicture.push({ seekAt: wall })
        ended = false
        // the job in flight finishes; what it brings is of no account (another epoch)
        if (!busy) start()
      }
      continue
    }
    if (busy && busy.end === wall) { finish(); continue }
    if (onGpu.length && onGpu[0]!.end === wall) {
      const done = onGpu.shift()!
      if (done.job.do === 'make') made(q, done.job, now(), !o.fail?.(done.job), done.cost)
      if (idle && !busy) start()
      continue
    }
    // a refresh
    nextRefresh = wall + refreshMs
    const p = refresh(q, now())
    if (p) {
      shown.push({ wall, media: media(), head: outputAt(t, media()), picture: p, epoch: q.epoch })
      const f = firstPicture.at(-1)!
      if (f.shownAt === undefined) f.shownAt = wall
    }
    // what the screen holds at this refresh: the last picture shown (a refresh that shows none keeps it)
    if (running) screen.push({ head: outputAt(t, media()), on: shown.at(-1)?.epoch === q.epoch ? shown.at(-1)!.picture : undefined, epoch: q.epoch })
    if (buffering && ready(q)) { buffering = false; if (!paused) go() }
    if (idle && !busy) start()
    if (ended && !busy && !onGpu.length && media() >= (t.shots.at(-1)!.first + t.shots.at(-1)!.outputs) * 1001 / 60) break
  }
  return { q, shown, screen, violations, makes, reads, firstPicture, wall, inFlight, entered, jobs }
}

/** The rules a run is held to, whatever its costs: each shown picture is the one of the output due (its window holds
 * the play head), in order within an epoch, one mode a shot. */
export const rulesOf = (r: ReturnType<typeof simulate>) => {
  const out: string[] = [...r.violations]
  let last: Shown | undefined
  for (const s of r.shown) {
    if (!(s.picture.k0 <= s.head && s.head < s.picture.k1)) out.push(`picture ${s.picture.k0}..${s.picture.k1} shown at output ${s.head}`)
    if (last && last.epoch === s.epoch && s.picture.k0 <= last.picture.k0) out.push(`picture ${s.picture.k0} shown after ${last.picture.k0}`)
    last = s
  }
  const modes = new Map<string, string>()
  for (const s of r.shown) {
    const key = `${s.epoch}:${s.picture.shot}`
    const mode = s.picture.kind === 'source' && !s.picture.held ? 'source' : 'convert'
    if (modes.has(key) && modes.get(key) !== mode) out.push(`shot ${s.picture.shot} shown in two modes`)
    modes.set(key, mode)
  }
  return out
}

export const modeShown = (r: ReturnType<typeof simulate>, shot: number) => {
  const kinds = new Set(r.shown.filter((s) => s.picture.shot === shot).map((s) => (s.picture.kind === 'source' && !s.picture.held ? 'source' : 'convert')))
  return [...kinds]
}

export type { Queue }
