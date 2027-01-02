import type { Gpu } from '../device.ts'
import type { Feed, FrameReader } from '../source/decode.ts'
import type { Capture, CutWriter, Scanned } from '../source/i420.ts'
import type { FrameSource } from '../source/index.ts'
import type { Shot } from '../record/index.ts'
import type { Shift } from '../analyse/cuts.ts'
import type { Verdict } from '../analyse/cuts-gpu.ts'
import type { GateAsk, Gated, Linked, SectionBuffers } from '../analyse/shadow.ts'
import type { Scouted } from '../scout/index.ts'
import type { Clock } from './messages.ts'
import type { Group, Window } from './window.ts'
import type { Claim } from './planes.ts'
import type { Checked } from './selection.ts'

import { compileAhead, compileScan, compileTextureScan } from '../analyse/compile.ts'
import { AHEAD, cutScan } from '../analyse/cuts-gpu.ts'
import { shadowOn, timingFor } from '../analyse/shadow.ts'
import { fastOn, fastPipes } from '../fast/index.ts'
import { H, LONGEST, W } from '../host.ts'
import { exactOf } from '../link/exact.ts'
import { pacer } from '../pace.ts'
import { outputsIn } from '../record/index.ts'
import { checkedAt, instantsOf, STEP, stepAt, takesFiner } from '../record/timeline.ts'
import { scout } from '../scout/index.ts'
import { seedPipes } from '../seeds/index.ts'
import { canZeroCopy, extScanSource } from '../source/ext-scan.ts'
import { frameReader, untilAbort } from '../source/decode.ts'
import { frameSource } from '../source/index.ts'
import { i420Layout, sourceSize } from '../source/size.ts'
import { tapForget, tapHashes, tapOn, tapPower, tapSha, tapStage } from '../stages.ts'
import { fastScan } from './engine.ts'
import { planeWindow } from './planes.ts'
import { jointOf, MARGIN, outputSpan, PIECE, pieceAt, type Piece } from './pieces.ts'
import { FINER, prices } from './price.ts'
import { independentLimit, selectShot } from './selection.ts'
import { displayLead, feedOf, frameOffset, rateNow, timeAt } from './window.ts'

const SUBMIT_MS = 12
// Seven seconds. Nine camera moves in ten are shorter.
const LONG_PAN = 168
const LUMA = W * H * 4
const INPUTS = 256 * 1024 * 1024

/** The pairs of pictures that a shot was linked by. */
export type Links = Scouted['pairs']
/** Only the shot geometry and colour evidence survive a refusal for independent motion. */
export type Deferred = { span: GateAsk['span'], linked: Linked, share: number, reason: string }
export type Decision = {
  first: number, last: number, reason: string, shot?: Shot, checked?: Checked, independentShare?: number
  /** The decision owns the core, while the tracks and measurements cover both margins as well. */
  piece?: Piece & { shotStart: number }
  deferred?: Deferred
  pictureRate?: Window['pictureRate']
  /** Left for lack of time alone. While it is still ahead of playback, `again` can judge it after all. */
  late?: true
  /** No camera move was found from picture to picture some way apart. With these pairs `again` looks at each step. */
  closer?: Links
  take?: Claim
  offer?: () => Claim | undefined
}

/** A complete local attempt may supply a decision, including a refusal with measurements for the other settings. */
const measuredEntry = (gate: Gated, span: GateAsk['span'], depth: 8 | 10 = 8) => {
  const { kind, entry } = gate
  if (gate.end !== 'judged' || !entry || !kind.native || kind.format !== 'I420' || kind.matrix !== 'bt709') return
  if ((kind.depth ?? 8) !== depth) return
  const [p, q] = span.step ?? STEP, [actualP, actualQ] = entry.step ?? STEP
  if (p !== actualP || q !== actualQ) return
  if (entry.frames[0] !== span.frames[0] || entry.frames[1] !== span.frames[1] || entry.first !== span.first ||
    entry.outputs !== span.outputs || gate.outputs !== span.outputs || gate.verdict !== entry.verdict) return
  const readings = entry.verdict === 'moved' ? entry.moved?.readings : entry.tried?.readings
  return readings?.outputs.length === span.outputs ? entry : undefined
}

const nativeReader = (simd?: boolean): NonNullable<Feed['planes']> =>
  (feed, options) => frameReader(feed, { ...options, simd, borrow: true }, 'i420')

/** Finish a buffered candidate from its original packets, with a fresh reader and the same output instants.
 * No decoder, borrowed frame or analysis buffer from the earlier scan can be used here. */
export const recheck = async (
  g: Gpu, stream: Window, { span, linked, share, reason }: Deferred,
  wanted: () => boolean, pace: Hooks['yield'], simd = false, playing?: () => boolean, signal?: AbortSignal,
): Promise<Checked | undefined> => {
  const [a, b] = span.frames
  const source = feedOf(stream, a, b)
  if (!source || !wanted()) return
  if (simd) source.feed.planes ??= nativeReader(true)
  const instants = instantsOf(a + frameOffset(stream), span.first, span.outputs, span.step)
  const sh = await shadowOn(g, source.feed, pace, { native: true, local: true, direct: true, playing, signal })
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
  signal?: AbortSignal,
  simd?: boolean,
  /** Replay must recover the cut history but need not judge an earlier decision again. */
  reported?: number,
  unfinished?: { shot: number, pictureRate: Window['pictureRate'] },
  probe?: (group: Group, feed: Feed) => FrameReader | undefined,
  releaseProbe?: () => void,
  active: () => boolean,
  head: () => Pick<Clock, 'time' | 'playing' | 'paused' | 'background' | 'ended' | 'epoch' | 'mode' | 'rate' | 'pieces'>,
  yield: () => Promise<void> | undefined,
  sample?: (pts: number, bytes: Uint8Array) => void,
  decision: (result: Decision) => void,
}

// Fast turns can leave large areas uncovered. Require the leading shift
// to explain a majority of the blocks that any displacement matched.
const phaseHint = ({ pair, cut }: Verdict) => {
  if (cut || pair?.back !== 1 || !pair.lead) return
  const { lead, tells, led, unexplained } = pair
  const distance = Math.max(Math.abs(lead[0]), Math.abs(lead[1]))
  if (distance === 0) return tells >= 0.5 && led >= 0.9 ? lead : undefined
  // Subtracting the unexplained share from one can round a tie into a win.
  if (distance >= 6 && tells >= 0.1 && led >= 0.25 && 2 * led + unexplained > 1) return lead
}

/** Scan closed decode groups in order. A shot can cross any number of appends. Only the cut detector or
 * the true end of the input can close it. Long shots can read the compressed window again. */
export const measureOn = async (g: Gpu, stream: Window, hooks: Hooks) => {
  const size = sourceSize(stream.track.config)
  const probe = fastScan && !tapOn() && tapPower() === tapPower('display')
    ? canZeroCopy(stream.track.config, size, g.adapter?.info.vendor, !stream.planes)
    : undefined
  const support = probe && hooks.signal ? untilAbort(hooks.signal)(probe) : probe
  const [checked, programs, external] = await Promise.allSettled([
    fastScan ? undefined : exactOf(g, false, hooks.simd || !!stream.planes),
    fastScan && support
      ? compileTextureScan(g.device, size, stream.track.depth, support, hooks.signal)
      : compileScan(g.device, size, stream.track.depth, fastScan),
    support,
  ])
  hooks.signal?.throwIfAborted()
  if (checked.status === 'rejected') throw checked.reason
  if (checked.value && !checked.value.exact) throw new Error(checked.value.why ?? 'The motion arithmetic check failed.')
  if (programs.status === 'rejected') throw programs.reason
  const zeroCopyConfig = external.status === 'fulfilled' ? external.value : undefined
  const find = await cutScan({ ...g, timestamps: false }, false, hooks.yield, 'planes', !tapOn())
  const sc = fastScan ? undefined : await scout(g, pacer(SUBMIT_MS, 'refine', 'zoom Q', 'zoom H'), hooks.yield, true)
    .catch((error: unknown) => { find.destroy(); throw error })
  let fast: Awaited<ReturnType<typeof fastOn>> | undefined
  let zeroCopyDisabled = false
  const readers = stream.planes ? 2 : 1
  const { bytes } = i420Layout(size, stream.track.depth)
  const saved = planeWindow(bytes, readers * 640 * 1024 * 1024, readers * 120, stream.planes ? undefined : LONG_PAN + 2 * AHEAD)
  const price = prices(() => performance.now())
  const timing = fastScan ? undefined : timingFor(SUBMIT_MS)
  let warming = false
  let compiling: Promise<void> | undefined
  const visiblePause = () => {
    const { paused, playing, background, ended, mode } = hooks.head()
    return paused && !playing && !background && !ended && mode !== 'original'
  }
  let next = -1
  let discardUntilCut = false
  let frames: GPUBuffer[] = []
  type Long = {
    shot: number, shotStart: number, pictureRate: Window['pictureRate'], from: number, done: number, moved: number, previous?: Shot,
  }
  let long: Long | undefined
  let verified: { first: number, through: number } | undefined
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
  // Key each cut estimate by the second drawing of the pair. A second
  // chance can decode new luma buffers for the same buffered pictures.
  const shifts = fastScan ? new Map<number, Shift>() : undefined
  let gateHeld: Gated['held'] | undefined
  // The scan batch can cross a cut. Key each upload by its own luma,
  // never by a decoder slot that can be filled again before judgment.
  const inputs = new Map<GPUBuffer, GPUBufferBinding>()
  let inputBytes = 0
  const forgetInputs = () => {
    for (const b of inputs.values()) b.buffer.destroy()
    inputs.clear()
    inputBytes = 0
  }
  const capture: Capture | undefined = !fastScan && size.width === W && size.height === H ? {
    extend: () => {
      if (paused || long || discardUntilCut || tapOn()) return false
      const count = frames.length + pending.length
      // The display can hold all but two scan batches. Once the first
      // verified view is gone this shot cannot use the handoff.
      if (!saved.has(next - count)) {
        if (inputs.size) forgetInputs()
        return false
      }
      return count < LONG_PAN
    },
    retain: (frame, keep) => {
      const b = keep(INPUTS - inputBytes)
      if (b) {
        inputs.set(frame, b)
        inputBytes += b.buffer.size
      }
      return b
    },
  } : undefined
  const release = () => {
    forgetInputs()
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
  /** When a shot starts and ends, and until when the last checks of its pictures may run. */
  const limits = (a: number, b: number, part?: Piece) => {
    const start = timeAt(stream, part?.core[0] ?? a), last = timeAt(stream, part?.core[1] ?? b)
    if (start === undefined || last === undefined) return
    const final = part ? part.end : stream.complete && b === stream.next - 1
    // A combined fast pass can join the opening pan on a later drawing.
    // Keep at least half the core and a full second for the handoff.
    const opening = fastScan && stream.fromStart && part?.core[0] === 0 && hooks.head().rate <= 1
    const latest = final ? Math.max(start, last - 1) : Math.max(start, Math.min(start + 2, (start + last) / 2, last - 1))
    const deadline = final || opening ? latest : start
    return { start, last, final, deadline, latest }
  }
  // Work on a pan that playback reaches first is lost, and the pans behind it lose their time too.
  // So begin no shot that could not be finished in time if it were a pan. The finer checks of 120 pictures a second may
  // cost no pan its time that would have it at 60, so a long one has to fit behind this shot as well.
  const fits = (a: number, b: number, part?: Piece, closer?: Links, finer = false) => {
    const at = limits(a, b, part), { time, rate, playing } = hooks.head()
    if (!at || (playing && time >= at.deadline)) return false
    const count = b - a + 1
    const pan = playing && count > 3 ? price.pan(count, closer, finer) : undefined
    if (!pan) return !finer || !playing
    const before = (t: number) => (t - time) / rate * 1000
    return pan.linked <= before(at.deadline) && pan.checked <= before(at.latest) &&
      (!finer || pan.checked + (price.lead(LONG_PAN)?.pan ?? Infinity) <= before(at.last))
  }
  const judge = async ({ frames: [a, b], whole }: NonNullable<Verdict['finished']>, part?: Piece): Promise<Decision> => {
    const original = (reason: string) => ({ first: a, last: b, reason })
    if (!whole || part && timeAt(stream, part.shot) === undefined) return original('partial shot')
    if (discardUntilCut) return original('long shot')
    const at = part && long ? a - long.from : 0
    const luma = part ? frames.slice(at, at + b - a + 1) : frames
    if (at < 0 || luma.length !== b - a + 1) return original(part ? 'piece frames missing' : 'long shot')
    if (part || !capture || paused || tapOn() || !luma.some(f => f.size === LUMA) || !saved.complete(a, b)) {
      return examine(a, b, luma, () => drop(part), part)
    }
    const scanned = new Map<number, Scanned>()
    try {
      return await examine(a, b, luma, base => {
        for (const [i, frame] of luma.entries()) {
          if (frame.size === LUMA && !paused) {
            scanned.set(a + i - base, { frame, raw: inputs.get(frame) })
            inputs.delete(frame)
          } else frame.destroy()
        }
        frames = []
        // A pending picture of the next shot keeps its luma but gives
        // up its upload before linking can spend the input allowance.
        release()
      }, undefined, undefined, scanned)
    } finally {
      for (const { frame, raw } of scanned.values()) { frame.destroy(); raw?.buffer.destroy() }
    }
  }
  /** Search, link and check the shot of these pictures. `free` gives them back once the search has read them. */
  const examine = async (a: number, b: number, luma: GPUBuffer[], free: (base: number) => void, part?: Piece,
    second?: { closer?: Links, revisit: ReturnType<typeof saved.revisit>, hashes?: Map<number, Promise<string>> },
    scanned?: Map<number, Scanned>): Promise<Decision> => {
    const closer = second?.closer
    const original = (reason: string) => ({ first: a, last: b, reason })
    const late = (reason: string) => ({ ...original(reason), late: true as const })
    const at = limits(a, b, part)
    const source = feedOf(stream, a, b)
    if (!at || !source) return original('outside the buffer')
    const { start, final, latest } = at
    let { deadline } = at
    // Once playback has taken the shot back, a pause or a jump while its work still ends changes nothing: it is late.
    let gone = false
    const wanted = () => {
      const { time, playing, pieces, rate } = hooks.head()
      const due = fastScan && !final && rate > 1 ? start : deadline
      gone ||= !hooks.active() || !!part && !pieces || playing && time >= due
      return !gone
    }
    if (!wanted()) return late('already playing')
    if (!fits(a, b, part, closer)) return late('not enough time')
    const pictureRate = part && long ? long.pictureRate : stream.pictureRate
    const asked = stepAt(rateNow(stream, pictureRate)), finer = takesFiner(asked) && fits(a, b, part, closer, true)
    const step = takesFiner(asked) && !finer ? STEP : checkedAt(asked)
    const { epoch } = hooks.head()
    const count = b - a + 1
    // A hidden tab can hold a stage up for minutes. The clock then changes its epoch.
    const took = (...reading: Parameters<typeof price.took>) => {
      if (!second && hooks.head().epoch === epoch) price.took(...reading)
    }
    if (tapOn()) {
      const planes: string[] = []
      const hashes = second ? second.hashes : planeHashes
      for (let n = a; n <= b; n++) planes.push(await (hashes?.get(n)?.catch((e: unknown) => `unhashed: ${String(e)}`) ?? 'missing'))
      tapStage('planes', { frames: planes })
      tapStage('luma16', { frames: await tapHashes(g.device, luma) })
    }
    const offset = frameOffset(stream)
    const outputs = part ? outputSpan(part.frames, offset, final, step) : outputsIn(a + offset, b + offset, stream.next + offset, step)
    const span = { frames: [a, b] as [number, number], ...outputs, step }
    const finishAttempt = (checked: Checked, reason: string): Decision => {
      const shot = selectShot(checked, offset, 'auto')
      const { playing, time, rate } = hooks.head()
      const nearby = start < time + displayLead(rate, stream.track)
      const immediate = stream.planes || final || (playing && nearby)
      const retry = nearby && second?.revisit
      const suffix = !!stream.planes && final && nearby
      const take = retry ? () => retry.take(suffix) : () => saved.take(a, b, suffix && !second)
      return {
        first: a, last: b, pictureRate, reason: shot ? 'moved' : reason, shot, checked, independentShare: checked.independentShare,
        take: !part && immediate ? take : undefined,
        offer: !part && !immediate && !playing ? () => saved.offer(a, b) : undefined,
      }
    }
    if (fastScan) {
      if (luma.length < 2) {
        free(source.base)
        return original('one frame')
      }
      // An open tracker still needs to forget its previous section's overlap.
      if (!fast && count < 5) {
        free(source.base)
        shutdown.signal.throwIfAborted()
        return wanted() ? { ...original('short'), independentShare: undefined } : late('already playing')
      }
      fast ??= await fastOn(g, () => {
        shutdown.signal.throwIfAborted()
        const wait = hooks.yield()
        return wait && untilAbort(shutdown.signal)(wait)
      })
      const beganFast = performance.now()
      const r = await fast.analyze(luma, span, offset, wanted, size.width <= 960 || size.height <= 540, part?.core, shifts)
      const doneFast = performance.now()
      free(source.base)
      shutdown.signal.throwIfAborted()
      // The last flow can finish before the redraw retry is interrupted.
      took('fast', doneFast - beganFast, count, r.pairs === count - 1 && r.why !== 'already playing')
      if (tapOn()) {
        if (r.diag) tapStage('fast-diag', r.diag)
        if (r.track) {
          tapStage('tracks', { tracks: [{ model: r.track.model, support: r.track.support, size: r.track.size, frames: r.track.frames, ...(r.track.matrices && { matrices: Array.from(r.track.matrices) }) }] })
        }
        if (r.diag) tapStage('plan', { lead: 0, frames: span.frames, first: span.first, outputs: span.outputs })
      }
      if (!wanted()) return late('already playing')
      if (!r.shot) {
        return { ...original(r.why), independentShare: r.independentShare, ...(r.why === 'already playing' && { late: true as const }) }
      }
      return finishAttempt({ ...r.shot, independentShare: r.independentShare, autoRefusal: r.autoRefusal }, r.why)
    }

    let checking: number | undefined
    const beginGate = () => {
      if (!wanted()) return false
      checking = performance.now()
      deadline = latest
      return true
    }
    const s = await sc!.run(luma, undefined, { seeds: true, keep: true, deferStill: true, closer })
    took('pair', s.searchMs ?? 0, s.searched ?? 0)
    if (tapOn()) {
      tapStage('noise', s.noise ?? null)
      tapStage('candidates', { verdict: s.verdict, stride: s.stride ?? null, allows: s.allows ?? null, pairs: s.pairs ?? null })
    }
    free(source.base)
    if (!wanted() || s.verdict !== 'goes on' || !s.pairs || !s.noise || !s.stride) {
      for (const cell of s.cells ?? []) cell?.destroy()
      return s.verdict === 'goes on' && !wanted() ? late('already playing') : original(s.verdict)
    }
    compiling ??= compileAhead(g.device)
    // On a long shot, read only the missing prefix again. All following pictures have
    // already passed the scan decoder’s checks and stay in the window until judgment ends.
    const linking = performance.now()
    source.feed.planes ??= nativeReader(hooks.simd)
    const feed = second?.revisit?.source(source.feed, source.base) ?? saved.source(source.feed, source.base, a, b)
    // Reserve the rotation target and all transferred inputs before
    // the first fresh upload, including those beyond a gap in the cache.
    const room = (LONGEST - count - Number(!!scanned?.size)) * LUMA - frames.reduce((sum, f) => sum + f.size, 0)
    let reserved = 0
    if (scanned) for (const { raw } of scanned.values()) reserved += raw?.buffer.size ?? 0
    const sh = await shadowOn(g, feed, hooks.yield, {
      native: true, local: true, direct: true, timing, spare: part ? spare : undefined, signal: shutdown.signal,
      scanned, keepInputBytes: part || tapOn() ? 0 : Math.max(0, Math.min(INPUTS, room) - reserved),
      playing: () => hooks.head().playing,
      independentLimit: () => independentLimit(hooks.head().mode),
    }).catch((error: unknown) => {
      for (const cell of s.cells ?? []) cell?.destroy()
      throw error
    })
    try {
      const instants = instantsOf(a + offset, span.first, span.outputs, step)
      // Only a later section of this shot can reuse the full precision targets.
      const j = await sh.judge(a, b, -source.base, s, wanted, 'float32', {
        span, instants, submitMs: SUBMIT_MS, inTime: beginGate, due: wanted, room: () => () => {},
      })
      // The gate packages a cancelled read as a failed attempt.
      shutdown.signal.throwIfAborted()
      const done = performance.now()
      // A shot whose pictures must all be decoded again, as after a pause, does not show what the next one takes.
      if (feed.holds) {
        // An order reached, or a check begun, had the whole linking. Any other end but playback's came early.
        if (checking !== undefined || j.order || j.stage === 'left') {
          took('linked', (checking ?? done) - linking, count, j.stage !== 'left')
        }
        if (checking !== undefined) took('checked', done - checking, count * (finer ? FINER : 1), j.gate?.verdict === 'moved')
      }
      if (tapOn()) gateHeld = j.gate?.held
      if (j.stage === 'failed' || j.gate?.end === 'failed') throw new Error(j.gate?.why ?? j.reason)
      const entry = j.gate && measuredEntry(j.gate, span, stream.track.depth)
      if (!wanted()) return late('already playing')
      const m = entry?.moved ?? entry?.tried
      const independentShare = j.order?.share
      if (!entry || !m) {
        const reason = j.gate?.verdict === 'moved' ? 'incomplete motion check' : j.gate?.why ?? j.reason
        if (!part && j.deferred && independentShare !== undefined && !j.deferred.tracks.some((t) => t.model === 'homography')) {
          const deferred = { span, linked: j.deferred, share: independentShare, reason }
          return { ...original(reason), independentShare, deferred, pictureRate }
        }
        // A pan that speeds up, eases out or sways changes too much between pictures some way apart to be followed.
        return { ...original(reason), independentShare, ...(j.stage === 'none' && s.stride > 1 && { closer: s.pairs }) }
      }
      if (m.tracks.some((t) => t.model === 'homography')) return original('unsupported transform')
      return finishAttempt({ ...entry, independentShare, autoRefusal: j.autoRefusal }, j.autoRefusal ?? j.gate?.why ?? j.reason)
    } finally {
      sh.destroy()
    }
  }
  const tapShot = ([a, b]: [number, number], whole: boolean, part?: Piece) => {
    if (tapOn()) {
      tapForget()
      gateHeld = undefined
      tapStage('shot', { a, b, count: b - a + 1, whole, start: timeAt(stream, part?.core[0] ?? a) ?? null,
        ...(part && { piece: part }) })
      tapStage('cuts', Array.from({ length: b - a + 2 }, (_, i) => verdicts.get(a + i) ?? null))
    }
  }
  const tapDecision = (r: Decision) => {
    if (tapOn()) {
      tapStage('held', { outputs: r.shot?.outputs ?? null, held: r.shot?.moved?.held ?? null, gate: gateHeld ?? null })
      tapStage('decision', { first: r.first, last: r.last, reason: r.reason, independentShare: r.independentShare ?? null, converted: !!r.shot, held: r.shot?.moved?.held?.length ?? null })
    }
  }
  const finishRange = async (range: NonNullable<Verdict['finished']>, part?: Piece) => {
    const reported = hooks.reported ?? 0
    if (part && long && part.core[1] < reported && !tapOn()) {
      // Keep the overlap for the next core without judging this one again.
      long.done++
      drop(part)
      saved.advance(long.from)
      return
    }
    if (!part && range.frames[0] < reported) {
      // A replay can lose the start of a sectioned shot to eviction
      // or have sections disabled. Preserve the undecided remainder.
      if (range.frames[1] >= reported && hooks.active()) {
        hooks.decision({ first: reported, last: range.frames[1], reason: 'partial shot' })
      }
      release()
      saved.advance(range.frames[1] + 1)
      return
    }
    tapShot(range.frames, range.whole, part)
    let again: number | undefined
    try {
      const wait = hooks.yield()
      if (wait) await wait
      if (!hooks.active()) return
      const r = await judge(range, part)
      if (part && long) {
        r.first = part.core[0]
        r.last = part.core[1]
        r.pictureRate = long.pictureRate
        r.piece = { ...part, shotStart: long.shotStart }
        long.done++
        if (r.shot) long.moved++
        if (tapOn()) {
          if (part.index) tapStage('joint', jointOf(long.previous, r.shot, r.first, frameOffset(stream), true))
          long.previous = r.shot
          if (part.final) tapStage('long', { first: long.shot, last: r.last, pieces: long.done, moved: long.moved })
        }
      }
      tapDecision(r)
      if (hooks.active()) {
        hooks.decision(r)
        if (!part && !paused && (r.late || r.closer)) again = r.first
      }
    } finally {
      drop(part)
      const keep = part && long ? long.from : range.frames[1] + 1
      if (tapOn()) {
        for (const n of planeHashes.keys()) if (n < keep) planeHashes.delete(n)
        for (const n of verdicts.keys()) if (n < keep) verdicts.delete(n)
      }
      saved.advance(keep, again)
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
  let idleExt = false
  let paused = false
  const shutdown = new AbortController()
  const claim = (src: FrameSource) => {
    if (shutdown.signal.aborted) { src.close(); shutdown.signal.throwIfAborted() }
    return src
  }
  // Backgrounding can resume the current range. Disposal must interrupt
  // even the decoder's second copy before the device is destroyed.
  const pause = (reason?: 'dispose') => {
    if (reason) shutdown.abort(new DOMException('Closed', 'AbortError'))
    paused = true
    forgetInputs()
    clearSpare()
    idle?.close()
    idle = undefined
    idleExt = false
    saved.trim()
  }
  const onCut = (n: number, encode: CutWriter, kind: { native?: true, depth?: 8 | 10 }) => {
    if (n + base !== next || !kind.native || (kind.depth ?? 8) !== (stream.track.depth ?? 8)) {
      throw new Error('The decoder did not supply consecutive native frames of the expected depth.')
    }
    next++
    const verdict = find.push({ kind: 'planes', encode })
    void verdict.catch(() => undefined)
    pending.push(verdict)
  }
  const open = (feed: Feed) => frameSource(g, feed, {
    native: true, ordered: true, simd: hooks.simd, gate: hooks.yield, signal: shutdown.signal,
    into: (n, bytes, _row, _kind, slot) => {
      if (tapOn()) planeHashes.set(n + base, tapSha(bytes))
      saved.put(n + base, bytes, slot)
      const time = timeAt(stream, n + base)
      if (time !== undefined) hooks.sample?.(time, bytes)
    },
    capture, groupCuts: tapOn() ? undefined : find.frameGroup,
    onCut,
  })
  const openExt = (feed: Feed, attempt: { clean: boolean }) => extScanSource(g, feed, zeroCopyConfig!, {
    signal: shutdown.signal, ordered: true,
    // Only decoder startup can switch readers. A rejected wait or cut is terminal.
    gate: () => {
      if (!attempt.clean) return hooks.yield()
      attempt.clean = false
      const wait = hooks.yield()
      if (wait) return wait.then(() => { attempt.clean = true })
      attempt.clean = true
    },
    onCut: (n, encode, kind) => {
      const first = attempt.clean
      attempt.clean = false
      onCut(n, encode, kind)
      if (first) hooks.releaseProbe?.()
    },
  })

  type Refusal = { first: number, last: number, cut?: Verdict }
  const refused = async ({ first, last, cut }: Refusal, end: boolean) => {
    if (end && cut?.finished) {
      if (tapOn()) verdicts.set(cut.n, cut)
      await finish(cut.finished)
    }
    release()
    next = -1
    if (!end) throw new Error(`Cannot verify the decoded frames at ${first}..${last}.`)
  }

  // Only the first group can be split. Save active reading time across
  // the input gap, leaving the outer cursor at its original key.
  let prefix: { epoch: number, reading: number, refusal?: Refusal } | undefined
  const scan = async (group: Group, prepared?: Feed['planes'], end = group.last, early = false): Promise<void | 'interrupted'> => {
    shutdown.signal.throwIfAborted()
    const useExt = fastScan && !!zeroCopyConfig && !zeroCopyDisabled && !tapOn() && !prepared && !early
    const rolling = (!stream.planes || useExt) && !prepared
    const resume = group.first === 0 ? prefix : undefined
    if (early && resume?.refusal) return
    prefix = undefined
    if (resume?.refusal) return refused(resume.refusal, stream.complete)
    const source = feedOf(stream, group.first, end, early ? 'prefix' : rolling)
    if (!source) return pause()
    if (prepared) source.feed.planes = prepared
    if (idle && (idleExt !== useExt || !rolling || !resume && next !== group.first)) pause()
    paused = false
    if (!resume && next !== group.first) {
      release()
      saved.clear()
      next = group.first
      const whole = next === 0 && stream.fromStart
      find.restart(next, whole)
      shifts?.clear()
      verified = undefined
      discardUntilCut = !whole
      if (tapOn()) { verdicts.clear(); planeHashes.clear() }
    }
    if (shifts) {
      const first = stream.groups[0]?.first ?? stream.next
      for (const n of shifts.keys()) {
        if (n > first) break
        shifts.delete(n)
      }
    }
    const reader = rolling && !idle && !useExt && hooks.probe?.(group, source.feed)
    if (reader) source.feed.planes = () => reader
    const attempt = { clean: useExt && !idle }
    let src: FrameSource | undefined
    const retry = (error: unknown) => {
      if (!attempt.clean || paused || shutdown.signal.aborted || !hooks.active()) throw error
      const failed = src
      src = undefined
      failed?.close()
      zeroCopyDisabled = true
      // Rebuild the ordinary reader's lookahead. Keep the verified prefix and open shot.
      prefix = resume
      return scan(group, prepared, end, early)
    }
    try {
      src = claim(idle ?? await (useExt ? openExt(source.feed, attempt) : open(source.feed)))
    } catch (error) {
      return retry(error)
    }
    try {
      if (idle) {
        idle = undefined
        idleExt = false
        src.slide!(source.feed, source.base - base)
      }
      const epoch = resume?.epoch ?? hooks.head().epoch
      let reading = resume?.reading ?? 0
      base = source.base
      while (next <= end && hooks.active()) {
        const first = next
        const last = Math.min(end, first + AHEAD - 1)
        if (early && (!visiblePause() || last >= LONGEST || last - first + 1 !== AHEAD || !src.covered?.(first - base, last - base))) break
        pending = []
        const began = performance.now()
        let got
        try {
          got = await src.range(first - base, last - base)
        } catch (error) {
          return retry(error)
        }
        if (got.verdict !== 'frames') {
          forgetInputs()
          const settled = await Promise.allSettled(pending)
          await find.idle()
          const failed = settled.find(v => v.status === 'rejected')
          if (failed) { release(); next = -1; throw failed.reason }
          // Only at the true end may the first verified picture of a
          // refused batch close a preceding shot. Wait for that distinction.
          const head = settled[0]
          const cut = head?.status === 'fulfilled' && head.value.n === first ? head.value : undefined
          const refusal = { first, last, cut }
          if (early && got.flushed?.length) {
            prefix = { epoch, reading, refusal }
            return
          }
          return await refused(refusal, stream.complete && !!got.flushed?.length)
        }
        let taken = 0
        try {
          const results = await Promise.all(pending)
          if (results.length !== got.luma.length || next !== last + 1) throw new Error('Incomplete cut scan.')
          reading += performance.now() - began
          if (fastScan && !warming && !fast && got.luma.length >= 4 && hooks.active() && !tapOn()) {
            warming = true
            void fastPipes(g).catch(() => { /* Retry when the first shot needs the programs. */ })
          }
          for (const v of results) {
            if (tapOn()) verdicts.set(v.n, v)
            if (v.finished) await finish(v.finished)
            if (!hooks.active()) return
            const frame = got.luma[taken++]!
            // A live change can enable sections after the first full window.
            if (!long && (frames.length === LONGEST || fastScan && frames.length >= PIECE + MARGIN && hooks.head().pieces)) {
              const shot = v.n - frames.length
              const shotStart = hooks.head().pieces ? timeAt(stream, shot) : undefined
              if (shotStart !== undefined) {
                const pictureRate = hooks.unfinished?.shot === shot ? hooks.unfinished.pictureRate : stream.pictureRate
                long = { shot, shotStart, pictureRate, from: shot, done: 0, moved: 0 }
              } else { release(); discardUntilCut = true }
            }
            // A section search can suspend this loop. The remaining cut
            // verdicts already prove continuity up to the next boundary.
            if (!verified || v.finished) verified = { first: v.n, through: v.n - 1 }
            if ((long || discardUntilCut) && verified.through < v.n) {
              verified.through = results.find(r => r.n > v.n && r.finished)?.finished?.frames[1] ?? last
            }
            if (discardUntilCut) {
              saved.advance(v.n + 1)
              saved.trim()
              frame.destroy()
            } else {
              frames.push(frame)
              if (shifts) {
                const shift = phaseHint(v)
                if (shift) shifts.set(v.n, shift)
              }
              if (!fastScan && !warming && frames.length >= 4 && v.pair?.led && v.pair.lead?.some(Boolean) && visiblePause()) {
                warming = true
                void seedPipes(g.device).catch(() => { /* A search can retry on demand. */ })
              }
              if (long) await advance(long, v.n)
            }
          }
        } finally {
          for (const f of got.luma.slice(taken)) f.destroy()
        }
      }
      if (early) {
        prefix = { epoch, reading }
        if (!paused && hooks.active()) { idle = src; idleExt = useExt }
        // A later pause can use batches already in this feed. Only
        // wait for more packets if the decoder reached its limit.
        if (!visiblePause()) return 'interrupted' as const
        return
      }
      // Ignore a read spanning a clock change, including a hidden tab.
      if (hooks.head().epoch === epoch) price.took('read', reading, next - group.first)
      if (stream.complete && next === stream.next && hooks.active()) {
        const final = find.end(next - 1)
        if (final) await finish(final)
      } else if (rolling && !paused && hooks.active()) { idle = src; idleExt = useExt }
    } catch (error) {
      forgetInputs()
      throw error
    } finally {
      clearSpare()
      if (src !== idle) src?.close()
      if (!hooks.active()) forgetInputs()
    }
  }
  /** What a picture and a long camera move take, once the shot being read can no longer be ready in time. */
  const lead = () => frames.length && fits(next - frames.length, next - 1) ? undefined : price.lead(LONG_PAN)
  /** Whether a whole shot can be read and judged now. The scan can hold the pictures of a shot that has not ended yet.
   * Together they stay within what one long shot takes. */
  const ready = (a: number, b: number, closer?: Links) => hooks.active() && frames.length + b - a + 1 <= LONGEST && fits(a, b, undefined, closer)
  /** Retry a shot that ran out of time or needs a closer look. Reuse its verified pictures until overwritten.
   * The open shot stays where it was. A synchronous receiver can claim verified
   * pictures before release. Undefined when time or the packets run out. */
  const again = async (a: number, b: number, closer?: Links, receive?: (d: Decision) => void): Promise<Decision | undefined> => {
    const source = ready(a, b, closer) ? feedOf(stream, a, b) : undefined
    if (!source) return
    forgetInputs()
    tapShot([a, b], true)
    const luma: GPUBuffer[] = []
    // A closer look passed the scout once. Avoid copying a partial window
    // before the first search of a shot missed for time alone.
    const revisit = saved.revisit(a, b, !!stream.planes && !!closer)
    const hashes = tapOn() ? new Map<number, Promise<string>>() : undefined
    const free = () => { for (const f of luma.splice(0)) f.destroy() }
    try {
      const feed = revisit?.cached ? revisit.source(source.feed, source.base) : source.feed
      const capture = revisit?.cached ? undefined : revisit
      const src = claim(await frameSource(g, feed, {
        native: true, ordered: true, simd: hooks.simd, gate: hooks.yield, signal: shutdown.signal,
        into: capture || hashes ? (n, bytes, _row, _kind, slot) => {
          const index = n + source.base
          if (tapOn()) hashes?.set(index, tapSha(bytes))
          capture?.put(index, bytes, slot)
        } : undefined,
      }))
      try {
        for (let n = a; n <= b; n += AHEAD) {
          const got = await src.range(n - source.base, Math.min(b, n + AHEAD - 1) - source.base)
          luma.push(...got.luma)
          if (got.verdict !== 'frames' || !ready(a, b, closer)) return
        }
      } finally {
        src.close()
      }
      const r = await examine(a, b, luma, free, undefined, { closer, revisit, hashes })
      tapDecision(r)
      receive?.(r)
      return r
    } finally {
      free()
      revisit?.release()
    }
  }
  const destroy = async () => {
    pause('dispose')
    await find.idle()
    if (sc) await sc.destroy()
    fast?.destroy()
    release()
    saved.clear()
    find.destroy()
  }
  return {
    scan, lead, ready, again, pause, trimSpare: saved.trimSpare, loans: saved, destroy,
    get extActive() { return fastScan && !!zeroCopyConfig && !zeroCopyDisabled && !tapOn() },
    // A replay can extend an earlier section even without its luma or first key.
    get verifiedRange() {
      if (!verified || verified.first > verified.through) return
      const parent = long && { shot: long.shot, shotStart: long.shotStart, pictureRate: long.pictureRate }
      return { ...verified, parent }
    },
  }
}
