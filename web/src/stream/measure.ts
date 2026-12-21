import type { Gpu } from '../device.ts'
import type { Feed } from '../source/decode.ts'
import type { FrameSource } from '../source/index.ts'
import type { Shot } from '../record/index.ts'
import type { Verdict } from '../analyse/cuts-gpu.ts'
import type { GateAsk, Gated, Linked, SectionBuffers } from '../analyse/shadow.ts'
import type { Clock } from './messages.ts'
import type { Group, Window } from './window.ts'
import type { Claim } from './planes.ts'
import type { Checked } from './selection.ts'

import { AHEAD, cutScan } from '../analyse/cuts-gpu.ts'
import { measuredEntry } from '../analyse/measured.ts'
import { shadowOn, timingFor } from '../analyse/shadow.ts'
import { LONGEST } from '../host.ts'
import { exactOf } from '../link/exact.ts'
import { hostReport } from '../link/host-word.ts'
import { pacer } from '../pace.ts'
import { outputsIn } from '../record/index.ts'
import { instantsOf } from '../record/timeline.ts'
import { scout } from '../scout/index.ts'
import { frameReader } from '../source/decode.ts'
import { frameSource } from '../source/index.ts'
import { i420Layout, sourceSize } from '../source/size.ts'
import { tapForget, tapHashes, tapOn, tapSha, tapStage } from '../stages.ts'
import { planeWindow } from './planes.ts'
import { jointOf, MARGIN, outputSpan, PIECE, pieceAt, type Piece } from './pieces.ts'
import { independentLimit, selectShot } from './selection.ts'
import { displayLead, feedOf, frameOffset, timeAt } from './window.ts'

const SUBMIT_MS = 12

/** Only the shot geometry and colour evidence survive a refusal for independent motion. */
export type Deferred = { span: GateAsk['span'], linked: Linked, share: number, reason: string }
export type Decision = {
  first: number, last: number, reason: string, shot?: Shot, checked?: Checked, independentShare?: number
  /** The decision owns the core, while the tracks and measurements cover both margins as well. */
  piece?: Piece & { shotStart: number }
  deferred?: Deferred
  take?: Claim
  offer?: () => Claim | undefined
}

/** Finish a buffered candidate from its original packets, with a fresh reader and the same output instants.
 * No decoder, borrowed frame or analysis buffer from the earlier scan can be used here. */
export const recheck = async (
  g: Gpu, stream: Window, { span, linked, share, reason }: Deferred,
  wanted: () => boolean, pace: Hooks['yield'],
): Promise<Checked | undefined> => {
  const [a, b] = span.frames
  const source = feedOf(stream, a, b)
  if (!source || !wanted()) return
  const instants = instantsOf(a + frameOffset(stream), span.first, span.outputs, [2, 5])
  const sh = await shadowOn(g, source.feed, pace, { native: true, local: true })
  try {
    if (!wanted()) return
    const gate = await sh.gated(a, b, -source.base, linked, {
      span, instants, submitMs: SUBMIT_MS, inTime: wanted, due: wanted, room: () => () => {},
    }, wanted)
    const entry = measuredEntry(gate, span, stream.track.depth)
    if (entry && wanted()) return { ...entry, independentShare: share, autoRefusal: reason }
  } finally {
    sh.destroy()
  }
}
type Hooks = {
  simd?: boolean,
  active: () => boolean,
  head: () => Pick<Clock, 'time' | 'playing' | 'epoch' | 'mode' | 'rate' | 'pieces'>,
  yield: () => Promise<void> | undefined,
  sample?: (pts: number, bytes: Uint8Array) => void,
  decision: (result: Decision) => void,
}

/** Scan closed decode groups in order. A shot can cross any number of appends. Only the cut detector or
 * the true end of the input can close it. Long shots can read the compressed window again. */
export const measureOn = async (g: Gpu, stream: Window, hooks: Hooks) => {
  const checked = await exactOf(g, false, true, 0, hostReport)
  if (!checked.exact) throw new Error(checked.why ?? 'The motion arithmetic check failed.')
  // Live cut decisions need the data readback only. The scout times its adaptive passes for pacing.
  const find = await cutScan({ ...g, timestamps: false }, false, hooks.yield)
  const sc = await scout(g, pacer(SUBMIT_MS, 'refine', 'zoom Q', 'zoom H'), hooks.yield).catch((error: unknown) => { find.destroy(); throw error })
  const readers = stream.planes ? 2 : 1
  const { bytes } = i420Layout(sourceSize(stream.track.config), stream.track.depth)
  const saved = planeWindow(bytes, readers * 640 * 1024 * 1024, readers * 120)
  const timing = timingFor(SUBMIT_MS)
  let next = -1
  let discardUntilCut = false
  let late: { epoch: number, until: number, elapsed: number, count: number } | undefined
  let frames: GPUBuffer[] = []
  type Long = {
    shot: number, shotStart: number, from: number, done: number, moved: number,
    cost?: { epoch: number, seconds: number }, previous?: Shot,
  }
  let long: Long | undefined
  // Several sections can run back to back in one decode group. Some GPU processes
  // reclaim destroyed targets only seconds later, in the middle of playback.
  const spare: SectionBuffers = { luma: [], colour: [] }
  const clearSpare = () => {
    for (const list of [spare.luma, spare.colour]) {
      for (const buffer of list) buffer.destroy()
      list.length = 0
    }
  }
  // (the stage tap, filled only with it on) each read frame's planes' SHA-256, each judged frame's cut verdict and the
  // shot's gate's held outputs
  const planeHashes = new Map<number, Promise<string>>()
  const verdicts = new Map<number, Verdict>()
  let gateHeld: Gated['held'] | undefined
  const release = () => {
    clearSpare()
    for (const frame of frames) frame.destroy()
    frames = []
    long = undefined
    discardUntilCut = false
  }
  const drop = (part?: Piece) => {
    if (!part || !long) return release()
    const keep = part.final ? part.frames[1] + 1 : part.core[1] + 1 - MARGIN
    for (const f of frames.splice(0, keep - long.from)) f.destroy()
    long.from = keep
  }
  const judge = async ({ frames: [a, b], whole }: NonNullable<Verdict['finished']>, part?: Piece): Promise<Decision> => {
    const original = (reason: string) => ({ first: a, last: b, reason })
    if (!whole) return original('partial shot')
    if (discardUntilCut) return original('long shot')
    const at = part && long ? a - long.from : 0
    const luma = part ? frames.slice(at, at + b - a + 1) : frames
    if (at < 0 || luma.length !== b - a + 1) return original(part ? 'piece frames missing' : 'long shot')
    const start = timeAt(stream, part?.core[0] ?? a)
    const source = feedOf(stream, a, b)
    if (start === undefined || !source) return original('outside the buffer')
    // The last shot can already be on screen when the worker sees the end of the stream.
    const final = part ? part.end : stream.complete && b === stream.next - 1
    const last = timeAt(stream, part?.core[1] ?? b)!
    let deadline = final ? Math.max(start, last - 1) : start
    const wanted = () => {
      const { time, playing, pieces } = hooks.head()
      return hooks.active() && (!part || !!pieces) && (!playing || time < deadline)
    }
    // Only the last stage can run into playback. Keep at least half the pan and a second
    // of video for the handoff, and never spend over two extra seconds before the next shot.
    let checking = false
    const beginGate = () => {
      if (!wanted()) return false
      checking = true
      if (!final) deadline = Math.max(start, Math.min(start + 2, (start + last) / 2, last - 1))
      return true
    }
    if (!wanted()) return original('already playing')
    const began = hooks.head()
    const count = b - a + 1
    const cost = part && long?.cost
    if (cost && cost.epoch === began.epoch && began.playing && (deadline - began.time) / began.rate < cost.seconds) {
      return original('not enough time')
    }
    // An overrun can leave every following check short of time. Spend the measurement
    // once, on the same uninterrupted clock, and never project beyond the observed cost.
    if (late && (began.epoch !== late.epoch || began.time >= late.until)) late = undefined
    if (late && !final && began.playing && count > 3 && start - began.time < late.elapsed * Math.min(1, count / late.count)) {
      late = undefined
      return original('not enough time')
    }
    const overrun = (done: typeof began) => {
      const elapsed = done.time - began.time
      return !final && began.playing && done.playing && began.epoch === done.epoch && done.time >= start && elapsed > 0
        ? { epoch: done.epoch, until: done.time + elapsed, elapsed, count } : undefined
    }
    if (tapOn()) {
      const planes: string[] = []
      for (let n = a; n <= b; n++) planes.push(await (planeHashes.get(n)?.catch((e: unknown) => `unhashed: ${String(e)}`) ?? 'missing'))
      tapStage('planes', { frames: planes })
      tapStage('luma16', { frames: await tapHashes(g.device, luma) })
    }
    const s = await sc.run(luma, undefined, { seeds: true, keep: true, deferStill: true })
    if (tapOn()) {
      tapStage('noise', s.noise ?? null)
      tapStage('candidates', { verdict: s.verdict, stride: s.stride ?? null, allows: s.allows ?? null, pairs: s.pairs ?? null })
    }
    drop(part)
    if (!wanted() || s.verdict !== 'goes on' || !s.pairs || !s.noise || !s.stride) {
      for (const cell of s.cells ?? []) cell?.destroy()
      return original(wanted() ? s.verdict : 'already playing')
    }
    // On a long shot, read only the missing prefix again. All following pictures have
    // already passed the scan decoder’s checks and stay in the window until judgment ends.
    source.feed.planes ??= (feed, options) => frameReader(feed, options, 'i420')
    const feed = saved.source(source.feed, source.base, a, b)
    const sh = await shadowOn(g, feed, hooks.yield, {
      native: true, local: true, timing, spare: part ? spare : undefined,
      independentLimit: () => independentLimit(hooks.head().mode),
    }).catch((error: unknown) => {
      for (const cell of s.cells ?? []) cell?.destroy()
      throw error
    })
    try {
      const step: [number, number] = [2, 5]
      const offset = frameOffset(stream)
      const outputs = part ? outputSpan(part.frames, offset, final) : outputsIn(a + offset, b + offset, stream.next + offset, step)
      const span = { frames: [a, b] as [number, number], ...outputs }
      const instants = instantsOf(a + offset, span.first, span.outputs, step)
      // Only a later section of this shot can reuse the full precision targets.
      const j = await sh.judge(a, b, -source.base, s, wanted, 'float32', {
        span, instants, submitMs: SUBMIT_MS, inTime: beginGate, due: wanted, room: () => () => {},
      })
      if (tapOn()) gateHeld = j.gate?.held
      if (j.stage === 'failed' || j.gate?.end === 'failed') throw new Error(j.gate?.why ?? j.reason)
      const entry = j.gate && measuredEntry(j.gate, span, stream.track.depth)
      if (!wanted()) {
        // A gate that used its full allowance can leave the next shot just as late as an approval.
        if (checking && hooks.active()) late = overrun(hooks.head())
        return original('already playing')
      }
      const m = entry?.moved ?? entry?.tried
      const independentShare = j.order?.share
      if (!entry || !m) {
        // A completed motion check can regain time even when it finds no pan.
        // A refused read or an interrupted search says nothing about the pace.
        if (late && ['none', 'slow', 'under', 'layers', 'band', 'still'].includes(j.stage)) {
          const elapsed = hooks.head().time - began.time
          if (elapsed > 0 && elapsed < last - start) late = undefined
        }
        const reason = j.gate?.verdict === 'moved' ? 'incomplete motion check' : j.gate?.why ?? j.reason
        if (!part && j.deferred && independentShare !== undefined && !j.deferred.tracks.some((t) => t.model === 'homography')) {
          const deferred = { span, linked: j.deferred, share: independentShare, reason }
          return { ...original(reason), independentShare, deferred }
        }
        return { ...original(reason), independentShare }
      }
      if (m.tracks.some((t) => t.model === 'homography')) return original('unsupported transform')
      const checked = { ...entry, independentShare, autoRefusal: j.autoRefusal }
      const shot = selectShot(checked, offset, 'auto')
      const done = hooks.head()
      late = shot ? overrun(done) : undefined
      // WebCodecs has one shared window. Only lend it to the renderer when uploads can
      // start now, so an early approval cannot evict the next shot's analysis frames.
      const immediate = stream.planes || final || (done.playing && start < done.time + displayLead(done.rate, stream.track))
      return {
        first: a, last: b, reason: shot ? 'moved' : j.autoRefusal ?? j.gate?.why ?? j.reason, shot, checked, independentShare,
        take: !part && immediate ? () => saved.take(a, b) : undefined,
        offer: !part && !immediate && !done.playing ? () => saved.offer(a, b) : undefined,
      }
    } finally {
      sh.destroy()
    }
  }
  const finishRange = async (range: NonNullable<Verdict['finished']>, part?: Piece) => {
    if (tapOn()) {
      const [a, b] = range.frames
      tapForget()
      gateHeld = undefined
      tapStage('shot', { a, b, count: b - a + 1, whole: range.whole, start: timeAt(stream, part?.core[0] ?? a) ?? null,
        ...(part && { piece: part }) })
      tapStage('cuts', Array.from({ length: b - a + 2 }, (_, i) => verdicts.get(a + i) ?? null))
    }
    try {
      const wait = hooks.yield()
      if (wait) await wait
      if (!hooks.active()) return
      const epoch = part ? hooks.head().epoch : 0
      const began = part ? performance.now() : 0
      const r = await judge(range, part)
      if (part && long) {
        r.first = part.core[0]
        r.last = part.core[1]
        r.piece = { ...part, shotStart: long.shotStart }
        const seconds = (performance.now() - began) / 1000
        // A hidden tab can suspend a measurement for minutes. Do not charge that wait
        // to every remaining section when playback resumes.
        if (epoch !== hooks.head().epoch) long.cost = undefined
        else if (r.reason !== 'not enough time') {
          const prior = long.cost?.epoch === epoch ? long.cost.seconds : 0
          long.cost = { epoch, seconds: r.reason === 'already playing' ? Math.max(prior, seconds) : seconds }
        }
        long.done++
        if (r.shot) long.moved++
        if (tapOn()) {
          if (part.index) tapStage('joint', jointOf(long.previous, r.shot, r.first, frameOffset(stream), true))
          long.previous = r.shot
          if (part.final) tapStage('long', { first: long.shot, last: r.last, pieces: long.done, moved: long.moved })
        }
      }
      if (tapOn()) {
        tapStage('held', { outputs: r.shot?.outputs ?? null, held: r.shot?.moved?.held ?? null, gate: gateHeld ?? null })
        tapStage('decision', { first: r.first, last: r.last, reason: r.reason, independentShare: r.independentShare ?? null, converted: !!r.shot, held: r.shot?.moved?.held?.length ?? null })
      }
      if (hooks.active()) hooks.decision(r)
    } finally {
      drop(part)
      const keep = part && long ? long.from : range.frames[1] + 1
      if (tapOn()) {
        for (const n of planeHashes.keys()) if (n < keep) planeHashes.delete(n)
        for (const n of verdicts.keys()) if (n < keep) verdicts.delete(n)
      }
      saved.advance(keep)
    }
  }

  // Frame 360 can close two cores at once. Keep their shared luma until the second scout has read it.
  const advance = async (state: Long, through: number, close?: 'cut' | 'end') => {
    while (hooks.active()) {
      if (!hooks.head().pieces || discardUntilCut) {
        clearSpare()
        for (const f of frames.splice(0)) f.destroy()
        discardUntilCut = true
        saved.advance(through + 1)
        saved.trim()
        if (close) {
          const first = state.shot + state.done * PIECE
          hooks.decision({ first, last: through, reason: 'long shot', piece: {
            index: state.done, shot: state.shot, shotStart: state.shotStart, final: true, end: close === 'end',
            frames: [first, through], core: [first, through],
          } })
        }
        return
      }
      const part = pieceAt(state.shot, state.done, through, close)
      if (!part) return
      await finishRange({ frames: part.frames, whole: true }, part)
      if (part.final) return
    }
  }
  const finish = async (range: NonNullable<Verdict['finished']>) => {
    if (!long) return finishRange(range)
    const [a, b] = range.frames
    try {
      if (a !== long.shot || !range.whole) throw new Error('Unexpected long shot boundary.')
      await advance(long, b, stream.complete && b === stream.next - 1 ? 'end' : 'cut')
    } finally {
      release()
    }
  }

  let base = 0
  let pending: Promise<Verdict>[] = []
  let idle: FrameSource | undefined
  let paused = false
  const pause = () => {
    paused = true
    clearSpare()
    idle?.close()
    idle = undefined
    saved.trim()
  }
  const open = (feed: Feed) => frameSource(g, feed, {
    native: true, ordered: true, simd: hooks.simd, gate: hooks.yield,
    into: (n, bytes, _row, _kind, slot) => {
      if (tapOn()) planeHashes.set(n + base, tapSha(bytes))
      saved.put(n + base, bytes, slot)
      const time = timeAt(stream, n + base)
      if (time !== undefined) hooks.sample?.(time, bytes)
    },
    onCard: (n, buffer, kind) => {
      if (n + base !== next || !kind.native || (kind.depth ?? 8) !== (stream.track.depth ?? 8)) {
        throw new Error('The decoder did not supply consecutive native frames of the expected depth.')
      }
      next++
      const verdict = find.push({ kind: 'rgba16', buffer })
      void verdict.catch(() => undefined)
      pending.push(verdict)
    },
  })

  const scan = async (group: Group, prepared?: Feed['planes'], end = group.last) => {
    const rolling = !stream.planes && !prepared
    const source = feedOf(stream, group.first, end, rolling)
    if (!source) return pause()
    if (prepared) source.feed.planes = prepared
    if (idle && (!rolling || next !== group.first)) pause()
    paused = false
    if (next !== group.first) {
      release()
      saved.clear()
      next = group.first
      const whole = next === 0 && stream.fromStart
      find.restart(next, whole)
      discardUntilCut = !whole
      if (tapOn()) { verdicts.clear(); planeHashes.clear() }
    }
    const src = idle ?? await open(source.feed)
    try {
      if (idle) {
        idle = undefined
        src.slide!(source.feed, source.base - base)
      }
      base = source.base
      while (next <= end && hooks.active()) {
        const first = next
        const last = Math.min(end, first + AHEAD - 1)
        pending = []
        const got = await src.range(first - base, last - base)
        if (got.verdict !== 'frames') {
          const settled = await Promise.allSettled(pending)
          await find.idle()
          const end = stream.complete && !!got.flushed?.length
          // At the true end the source can verify the batch's first frame before it refuses a frame only a
          // flush gives. A cut there closes the shot before it, whose frames are all held: judge that shot.
          const head = settled[0]
          if (end && head?.status === 'fulfilled' && head.value.n === first && head.value.finished) {
            if (tapOn()) verdicts.set(head.value.n, head.value)
            await finish(head.value.finished)
          }
          release()
          next = -1
          if (end) return
          throw new Error(`Cannot verify the decoded frames at ${first}..${last}.`)
        }
        let taken = 0
        try {
          const results = await Promise.all(pending)
          if (results.length !== got.luma.length || next !== last + 1) throw new Error('Incomplete cut scan.')
          for (const v of results) {
            if (tapOn()) verdicts.set(v.n, v)
            if (v.finished) await finish(v.finished)
            if (!hooks.active()) return
            const frame = got.luma[taken++]!
            if (frames.length === LONGEST && !long) {
              const shot = v.n - LONGEST
              const shotStart = hooks.head().pieces ? timeAt(stream, shot) : undefined
              if (shotStart !== undefined) long = { shot, shotStart, from: shot, done: 0, moved: 0 }
              else { release(); discardUntilCut = true }
            }
            if (discardUntilCut) {
              saved.advance(v.n + 1)
              saved.trim()
              frame.destroy()
            } else {
              frames.push(frame)
              if (long) await advance(long, v.n)
            }
          }
        } finally {
          for (const f of got.luma.slice(taken)) f.destroy()
        }
      }
      if (stream.complete && next === stream.next && hooks.active()) {
        const final = find.end(next - 1)
        if (final) await finish(final)
      } else if (rolling && !paused && hooks.active()) idle = src
    } finally {
      clearSpare()
      if (src !== idle) src.close()
    }
  }
  const destroy = async () => {
    pause()
    await find.idle()
    release()
    saved.clear()
    find.destroy()
  }
  return { scan, pause, trimSpare: saved.trimSpare, destroy }
}
