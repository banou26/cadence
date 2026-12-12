import type { In, Out } from '../src/play/worker.ts'
import type { Power } from '../src/device.ts'
import type { Tune } from '../src/play/queue.ts'
import type { Shot } from '../src/record/index.ts'
import type { Values } from '../src/play/setting.ts'

import { H, W } from '../src/host.ts'
import { parse, stringify } from '../src/record/index.ts'
import { instantsOf, stepOf } from '../src/record/timeline.ts'
import { BT709 } from '../src/source/host.ts'
import recordEp from '../tests/golden/record-ep.json?raw'
import { serve } from '../src/play/worker.ts'
import { judge, thumbOf, truthOf, verdictOf } from './frames.ts'

// The player in the rig (play1): the episode played by the worker of src/play/worker.ts from the viewer's own file
// (served by the dev server as /golden/<file>, read by ranges as a File is read), its canvas transferred to the worker,
// the page's main thread doing nothing but this script and, when asked, taking 200 ms of every second. What it
// returns: the worker's numbers at each sample, and per seek the first picture's time and whether it is right.

type Stats = Extract<Out, { type: 'stats' }>

/** What the page talks to: the player's worker, or (`main`) the same player served on the page's own thread. */
type Port = { postMessage: (m: In, transfer: Transferable[]) => void, onmessage: ((event: MessageEvent<Out>) => void) | null, terminate: () => void }
const onPage = (): Port => {
  const port: Port = { postMessage: (m) => void handle(m), onmessage: null, terminate: () => undefined }
  const handle = serve((m) => setTimeout(() => port.onmessage?.({ data: m } as MessageEvent<Out>)))
  return port
}

const client = (worker: Port, onLost?: () => void) => {
  let id = 0
  const waiting = new Map<number, (m: Out) => void>()
  const listeners: ((m: Out) => void)[] = []
  let failure: string | undefined
  const lost: Extract<Out, { type: 'lost' }>[] = []
  const log: (string | number)[][] = []
  worker.onmessage = (event: MessageEvent<Out>) => {
    const m = event.data
    if (m.type === 'error') failure = m.message
    if (m.type === 'lost') { lost.push(m); onLost?.() }
    // what the worker said besides its numbers, and when (a restart's steps)
    if (m.type !== 'stats' && (m.type !== 'progress' || m.done === 0 || m.done === 1) && log.length < 200) log.push([Math.round(performance.now()), m.type, m.type === 'progress' ? m.what : m.type === 'error' ? m.message.slice(0, 200) : ''])
    if ((m.type === 'stats' || m.type === 'closed') && m.id !== undefined) {
      waiting.get(m.id)?.(m)
      waiting.delete(m.id)
    }
    for (const l of listeners) l(m)
  }
  const send = (m: In, transfer: Transferable[] = []) => worker.postMessage(m, transfer)
  // an answer the worker does not give in `ms` ends the run with what it measured (a worker blocked on the GPU process)
  const ask = <T extends Out>(m: { type: 'stats' | 'close' }, ms = 30_000) => new Promise<T>((resolve, reject) => {
    const n = ++id
    const timer = setTimeout(() => { waiting.delete(n); reject(new Error(`the worker gave no ${m.type} in ${ms} ms`)) }, ms)
    waiting.set(n, (x) => { clearTimeout(timer); resolve(x as T) })
    send({ ...m, id: n })
  })
  const until = (test: (m: Out) => boolean, ms: number) => new Promise<Out>((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`no answer in ${ms} ms${failure ? `: ${failure}` : ''}`)), ms)
    const l = (m: Out) => {
      if (m.type === 'error') { clearTimeout(timer); reject(new Error(m.message)) }
      if (test(m)) { clearTimeout(timer); listeners.splice(listeners.indexOf(l), 1); resolve(m) }
    }
    listeners.push(l)
  })
  return { send, ask, until, failure: () => failure, lost, log }
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms))

export type PlayPlan = {
  power?: Power
  native?: boolean
  /** the file under /golden/ */
  file?: string
  /** its record, a file under /golden/ (the reference episode's own when absent), and the clip of ffmpeg's decode a seek's
   * picture is judged against */
  record?: string
  truth?: string
  canvas?: boolean
  tune?: Partial<Tune>
  /** play from `from` ms for `seconds` (to the end when absent) */
  from?: number
  seconds?: number
  /** seeks: each to a time, then `after` ms of play */
  seeks?: number[]
  after?: number
  /** the main thread taken `ms` of every `every` ms while it plays */
  block?: { every: number, ms: number }
  /** a sample of the numbers every `sample` ms */
  sample?: number
  capture?: { from: number, to: number, label: string }
  /** the clock at this fraction of real time, the costs in its time (a capture's) */
  rate?: number
  /** where each sample is posted as it is taken (/out/<label>-sample.json) */
  label?: string
  /** the player on the page's own thread, not in a worker: what a long task there does to it */
  main?: boolean
  /** the device lost on purpose `lose` ms after play starts */
  lose?: number
  /** after `after` ms of play a pause of `hold` ms, a seek to `seek` while paused (`hold` ms more), then play again */
  pause?: { after: number, hold: number, seek: number }
  /** the sound played (to no device) and its clock the player's; `suspended`: its context never resumed */
  sound?: { suspended?: boolean }
  /** `times` pauses of `hold` ms, one every `every` ms of play: the clock's time and the sound's sample at each */
  pauses?: { times: number, every: number, hold: number }
  /** the page hidden (another tab in front) from `at` ms of play for `ms` */
  hide?: { at: number, ms: number }
  /** (held1) the record's own text (a record in git, not under /golden/) */
  recordText?: string
  /** (held1) the record changed before it is played: the moved shot whose first frame is `a` holds the outputs `held`
   * (in the shot, 0 its first, at their own instants), or, with `repeat`, is not converted at all */
  edit?: { a: number, held?: number[], repeat?: boolean }
  /** (flags1 F3) the page's values of the setting at the start, and switches of it while it plays: each once the media
   * time reaches `at` (ms; looked at every 100 ms while one waits) */
  values?: Values
  switches?: { at: number, values: Values }[]
}

/** The record with `edit` made (PlayPlan.edit). */
const edited = (text: string, edit: NonNullable<PlayPlan['edit']>) => {
  const r = parse(text)
  const i = r.shots.findIndex((s) => s.frames[0] === edit.a)
  const s = r.shots[i]!
  if (s.verdict !== 'moved') throw new Error(`edit: the shot at ${edit.a} is not moved`)
  const ts = instantsOf(s.frames[0], s.first, s.outputs, stepOf(r.fpsIn, r.fpsOut))
  const shot: Shot = edit.repeat ? { frames: s.frames, first: s.first, outputs: s.outputs, verdict: 'repeat' }
    : { ...s, moved: { ...s.moved!, held: (edit.held ?? []).map((k) => ({ k, t: ts[k]!, why: 'made up (held1)' })) } }
  return stringify({ ...r, shots: r.shots.map((x, j) => (j === i ? shot : x)) })
}

const post = async (name: string, body: string) => {
  const r = await fetch(`/out/${name}`, { method: 'POST', body })
  if (!r.ok) throw new Error(`/out/${name}: ${r.status}`)
}

export const playRun = async (plan: PlayPlan) => {
  const worker: Port = plan.main ? onPage() : new Worker(new URL('../src/play/worker-entry.ts', import.meta.url), { type: 'module' }) as unknown as Port
  // a canvas for the worker, a new one after a lost device (the one before dies with the GPU process)
  const freshCanvas = () => {
    for (const old of document.querySelectorAll('canvas')) old.remove()
    const el = document.createElement('canvas')
    el.width = W
    el.height = H
    el.style.cssText = 'position:fixed;left:0;top:0;width:960px;height:540px'
    document.body.append(el)
    return el.transferControlToOffscreen()
  }
  const c = client(worker, () => {
    if (!(plan.canvas ?? true)) return
    const again = freshCanvas()
    c.send({ type: 'canvas', canvas: again }, [again])
  })
  for (const old of document.querySelectorAll('canvas')) old.remove()
  const canvas = plan.canvas ?? true ? freshCanvas() : undefined
  const opened = c.until((m) => m.type === 'opened', 600_000)
  const given = plan.recordText ?? (plan.record ? await (await fetch(`/golden/${plan.record}`)).text() : recordEp)
  const record = plan.edit ? edited(given, plan.edit) : given
  c.send({ type: 'open', url: `/golden/${plan.file ?? 'ep.mkv'}`, record, canvas, power: plan.power, native: plan.native, tune: plan.tune, capture: plan.capture, every: 1000, rate: plan.rate, ...(plan.values && { values: plan.values }) }, canvas ? [canvas] : [])
  const o0 = performance.now()
  const open = await opened as Extract<Out, { type: 'opened' }>
  const openMs = performance.now() - o0
  const { soundFor } = await import('../src/play/speaker.ts')
  const speaker = plan.sound ? await soundFor(c.send, open.sound, { sink: 'none' }) : undefined
  if (speaker) {
    // the rig's page has the user's activation, so its context runs at once: a suspended one is made so
    await (plan.sound?.suspended ? speaker.ctx.suspend() : speaker.resume())
    speaker.tell()
  }
  // the main thread's long tasks, when asked
  let blocks = 0
  const blocker = plan.block && setInterval(() => {
    const t0 = performance.now()
    while (performance.now() - t0 < plan.block!.ms) { /* the main thread taken */ }
    blocks++
  }, plan.block.every)
  const samples: { wall: number, stats: Stats['stats'] }[] = []
  const t0 = performance.now()
  const sampleEvery = plan.sample ?? 60_000
  let lastSample = 0
  const sample = async () => {
    const s = (await c.ask<Stats>({ type: 'stats' })).stats
    samples.push({ wall: Math.round(performance.now() - t0), stats: s })
    if (plan.label) await post(`${plan.label}/sample-${String(samples.length).padStart(4, '0')}.json`, JSON.stringify(samples.at(-1)))
    return s
  }
  const seekResults: unknown[] = []
  // the switches made: the media time asked and the one it was sent at
  const switches = [...(plan.switches ?? [])]
  const switched: { at: number, media: number }[] = []
  let stuck: string | undefined
  let latest: Stats['stats'] | undefined
  let pauseResult: unknown
  try {
    if (plan.from) c.send({ type: 'seek', ms: plan.from })
    c.send({ type: 'play' })
    if (plan.lose) setTimeout(() => c.send({ type: 'lose' }), plan.lose)
    if (plan.pause) {
      const { after, hold, seek } = plan.pause
      const look = async () => (await c.ask<Stats>({ type: 'stats' })).stats
      await sleep(after)
      c.send({ type: 'pause' })
      await sleep(100)
      const paused = await look()
      await sleep(hold)
      const held = await look()
      c.send({ type: 'seek', ms: seek })
      await sleep(hold)
      const sought = await look()
      c.send({ type: 'play' })
      await sleep(after)
      const resumed = await look()
      const of = (s: Stats['stats']) => ({ media: s.media, playing: s.playing, shown: s.totals.shown, head: s.head, late: s.totals.late, seeks: s.seeks.length, first: s.seeks.at(-1)?.picture })
      pauseResult = { paused: of(paused), held: of(held), sought: of(sought), resumed: of(resumed) }
    } else if (plan.pauses) {
      // each pause: the clock where it stood once the sound stopped, the sample the sound stopped at, and the sample
      // it began again at when played
      type S = Stats['stats']
      const look = async () => (await c.ask<Stats>({ type: 'stats' })).stats
      const span = (s: S) => (s.sound?.clock?.span ?? {}) as { sample?: number, endSample?: number }
      const cycles: unknown[] = []
      // the first pause once the sound plays (the picture's preroll and the sound's start take a second or so)
      await sleep(plan.pauses.every + 1500)
      for (let i = 0; i < plan.pauses.times; i++) {
        c.send({ type: 'pause' })
        await sleep(plan.pauses.hold)
        const held = await look()
        c.send({ type: 'play' })
        await sleep(plan.pauses.every)
        const again = await look()
        const events = (held.sound?.clock as { events?: unknown[] } | undefined)?.events
        cycles.push({ media: held.media, playing: held.playing, stopped: span(held).endSample, resumed: span(again).sample, after: again.media, late: again.totals.late, ...(span(held).endSample === undefined ? { events } : {}) })
      }
      pauseResult = cycles
    } else if (plan.seeks) {
      const truth = await truthOf(plan.truth ?? 'ep-all')
      for (const to of plan.seeks) {
        c.send({ type: 'seek', ms: to, inspect: true })
        const n = (await c.ask<Stats>({ type: 'stats' })).stats.seeks.length
        let s
        for (;;) {
          await sleep(20)
          s = (await c.ask<Stats>({ type: 'stats' })).stats
          if (s.seeks.length >= n && s.seeks[n - 1]!.ready !== undefined && s.seeks[n - 1]!.first !== undefined) break
        }
        const r = s.seeks[n - 1]!
        const shown = await c.ask<Stats>({ type: 'stats' })
        await sleep(plan.after ?? 2000)
        // the picture first shown, read back by the worker at the seek (peek): judged against ffmpeg's own decode
        const peeked = c.until((m) => m.type === 'peeked', 60_000)
        c.send({ type: 'peek', seek: n - 1 })
        const got = await peeked as Extract<Out, { type: 'peeked' }>
        const peek = got.codes && got.picture ? { codes: got.codes, picture: got.picture } : undefined
        let judged: unknown
        if (peek?.picture.frame !== undefined) {
          const thumb = thumbOf(new Uint8Array(peek.codes), BT709, truth.meta)
          const { d, D } = await judge(truth, peek.picture.frame, thumb)
          judged = { frame: peek.picture.frame, ...verdictOf(d, D, 0.35), own: d[8] }
        }
        const after = await c.ask<Stats>({ type: 'stats' })
        const decided = after.stats.decided.filter((d) => d.epoch === n)
        // the jobs since the seek (the player's trace): the first makes of a moved shot, their issue and GPU ms
        const trace = after.settled?.trace ?? []
        const makes = trace.filter((x) => x[0] === 'pan' || x[0] === 'zoom').slice(0, 8)
        const reads = trace.filter((x) => x[0] === 'read').slice(0, 4)
        seekResults.push({ to, first: r.first, ready: r.ready, picture: r.picture, judged, late: shown.stats.totals.late, decided, makes, reads })
      }
    } else {
      for (;;) {
        await sleep(switches.length ? 100 : 500)
        let s
        try {
          s = (await c.ask<Stats>({ type: 'stats' })).stats
          latest = s
          while (switches.length && s.media >= switches[0]!.at) {
            const w = switches.shift()!
            c.send({ type: 'setting', values: w.values })
            switched.push({ at: w.at, media: s.media })
          }
          if (performance.now() - t0 - lastSample >= sampleEvery) { lastSample = performance.now() - t0; await sample() }
        } catch (error) {
          stuck = String(error)
          break
        }
        if (s.ended && s.head >= s.outputs - 1) break
        if (plan.seconds !== undefined && s.media >= (plan.from ?? 0) + plan.seconds * 1000) break
        if (c.failure()) throw new Error(c.failure())
      }
    }
  } finally {
    if (blocker) clearInterval(blocker)
  }
  const soundEnd = speaker && { state: speaker.ctx.state, base: speaker.ctx.baseLatency, output: speaker.ctx.outputLatency, heard: speaker.heard() }
  let last: Stats
  // the shots as they play at the end (flags1 F3)
  let shots: Extract<Out, { type: 'plan' }>['plan'] | undefined
  try {
    if (stuck) throw new Error(stuck)
    const planned = c.until((m) => m.type === 'plan', 30_000)
    c.send({ type: 'plan', id: 1 })
    shots = (await planned as Extract<Out, { type: 'plan' }>).plan
    last = await c.ask<Stats>({ type: 'stats' })
    samples.push({ wall: Math.round(performance.now() - t0), stats: last.stats })
    await c.ask({ type: 'close' })
  } catch (error) {
    stuck = String(error)
    if (!latest) throw error
    last = { type: 'stats', stats: latest }
  }
  worker.terminate()
  await speaker?.close()
  return { soundEnd, plan, stuck, openMs: Math.round(openMs), opened: open, blocks, final: last.stats, settled: last.settled, perShot: last.perShot, samples: samples.map((s) => ({ wall: s.wall, media: s.stats.media, head: s.stats.head, totals: s.stats.totals, share: s.stats.share, stages: s.stats.stages, sound: s.stats.sound?.clock, lag: s.stats.lag && { median: s.stats.lag.median, p99: s.stats.lag.p99, worst: s.stats.lag.worst } })), seeks: seekResults, pause: pauseResult, lost: c.lost, rebuilt: last.rebuilt, log: c.log, switched, shots }
}
