import type { Gpu } from '../device.ts'
import type { Shot } from '../record/index.ts'
import type { Clock, DisplayColour, Input, Output, Picture, Swatch } from './messages.ts'
import type { Group, Window } from './window.ts'
import type { Feed, FrameReader } from '../source/decode.ts'
import type { Portable } from './decoder.ts'
import type { Claim, Retained } from './planes.ts'
import type { Checked, PlaybackShot } from './selection.ts'
import type { Decision, Deferred, Links } from './measure.ts'

import { AHEAD } from '../analyse/cuts-gpu.ts'
import { adapterFor, NoAdapter, open } from '../device.ts'
import { checkCompletion } from '../completion.ts'
import { stepsBack } from '../gate/policy.ts'
import { exactOf } from '../link/exact.ts'
import { onDrawing, STEP, stepAt, timeOf, type Fraction, type PictureRate } from '../record/timeline.ts'
import { curveOf } from '../record/track.ts'
import { tapOn, tapPower, tapStage } from '../stages.ts'
import { LEAD, nativeFeed, untilAbort } from '../source/decode.ts'
import { mayUseTextures } from '../source/ext-scan.ts'
import { compileCells } from '../source/i420.ts'
import { displaySize, largePicture, sourceSize } from '../source/size.ts'
import { decodeAhead } from './ahead.ts'
import { decoderFrom, packetReaders } from './decoder.ts'
import { measureOn, recheck } from './measure.ts'
import { videoSamples, videoTrack } from './mp4.ts'
import { paintOn } from './paint.ts'
import { fastScan } from './engine.ts'
import { coreOf, heldAtJoint, jointOf, MARGIN, pendingAt, PIECE, tailOf } from './pieces.ts'
import { displayChoice, independentLimit, playbackShot, selectionOf } from './selection.ts'
import { surfaceGrid, swatchOf } from './swatches.ts'
import { UnverifiedPictures } from './unverified.ts'
import { append, appendEnd, bufferedEnd, connectDisplay, displayLead, feedOf, frameOffset, intervalOf, prefixReady, probeReady, rateNow, ready, scanEnd, timeAt, windowOf } from './window.ts'

type Painter = Awaited<ReturnType<typeof paintOn>>
type Discovery = { signal: AbortSignal, request: Promise<GPUAdapter | null> }
type Plan = {
  first: number, start: number, end: number, standard?: Shot, checked?: Checked,
  piece?: Decision['piece'], core?: Shot, tail?: 'wait' | 'draw' | 'cut', disputedHead?: boolean,
  autoReason: string, reason: string, independentShare?: number, pictureRate: PictureRate,
  selected?: PlaybackShot, revision?: number, pixels?: Retained, claim?: Claim, sent?: number,
  deferred?: Deferred, reducedUntil?: number, selectedEpoch?: number, lateEpoch?: number,
  failedRecheck?: { epoch: number, reason: string },
  /** The last frame of a whole shot that was left for lack of time or wants a closer look, and the epoch of its second
   * chance. */
  missed?: { last: number, closer?: Links, tried?: number },
  /** Where in time this shot goes on after an earlier one that a recheck approved late. */
  partial?: Pick<Current, 'epoch' | 'colour' | 'offeredUntil'> & { from: number },
  /** The epoch in which the display could not verify this shot's pictures. */
  unverified?: number,
}
// All pieces of a pan have one display identity. Eviction and the decoder still use the first frame of each window.
const identityOf = (plan: Plan) => plan.piece?.shot ?? plan.first
const tailStart = (p: Plan, shot: PlaybackShot, s: Window) =>
  shot.pendingTail ?? shot.first + shot.outputs - (p.piece && p.tail !== 'draw' ? tailOf(p.piece, frameOffset(s), shot.step) : 0)
// A pending decision reserves the whole drawing. Once a disagreement is known, only
// in-between pictures need to stay original. A whole instant can be on either side.
const skipTail = (p: Plan, k: number, { step }: Shot) => p.tail === 'wait' || (p.tail === 'cut' && !onDrawing(k, step))
// The outputs from one whole drawing to the next, over two drawings at least: five at 60 pictures a second. They fit in the
// page's six timing slots, leaving one for clock rounding.
const cycleOf = ({ step: [p, q] = STEP }: Shot) => q * Math.ceil(2 / p)
type Current = {
  plan: Plan, epoch: number, k: number, join: boolean, colour?: DisplayColour, colourBy?: number, offeredUntil?: number,
  colourOfferedUntil?: number,
  retryLead?: number,
  /** The seconds left at the last whole drawing, and at how many in a row they were few and fewer than before. */
  lead?: number, falling?: number, reduceAt?: number,
  /** Where its pictures began. A new step for the rest must not start a run of its own for the page. */
  notBefore?: number,
  /** The first output at that step, and where the last one before it ended. A few milliseconds between them would be the end of
   * the pan for the page. */
  resumed?: { k: number, end: number, afterCopy: boolean },
  prepared?: { start: number, picture: Picture }[],
  source: NonNullable<Awaited<ReturnType<Painter['begin']>>>,
}

const release = (plan: Plan) => {
  plan.pixels?.release()
  plan.pixels = undefined
  plan.claim = undefined
}

/** Find the first output whose time has not passed, without replaying a shot from its beginning after a seek. */
export const firstDue = (s: Window, shot: Shot, time: number) => {
  let low = shot.first, high = shot.first + shot.outputs
  while (low < high) {
    const mid = Math.floor((low + high) / 2)
    const x = intervalOf(s, mid, shot.step)
    if (x && x.to > time) high = mid
    else low = mid + 1
  }
  return low
}

// The next output that lands on a source frame. Allow time for the next media-clock tick and the
// transfer to the page after the decoder has caught up.
const firstWhole = (s: Window, shot: Shot, time: number) => {
  const end = shot.first + shot.outputs, [, q] = shot.step ?? STEP
  const held = new Set(shot.moved?.held?.map((h) => h.k))
  for (let k = q * Math.ceil(firstDue(s, shot, time) / q); k < end; k += q) {
    const slot = intervalOf(s, k, shot.step)
    if (slot && slot.from >= time && !held.has(k - shot.first)) return k
  }
  return end
}

// At high rates the next clock and the 80 ms retry can both exceed a small
// queue. A handoff also needs a whole drawing and a cycle of consecutive outputs.
const queueTime = ({ rate, bufferMs = 300, time, joined, recovering }: Clock, plan?: Plan) => {
  let ms = Math.max(bufferMs, Math.min(300, 80 * rate))
  if (plan && time >= plan.start) {
    if (joined !== identityOf(plan)) ms = Math.min(300, Math.max(180, ms))
    else if (recovering) ms = Math.max(180, ms)
  }
  return ms / 1000 * Math.min(1, rate)
}

// When approval and preparation both ran late, the page can enter with barely a
// cycle in hand. Use one extra cycle of the selected reserve to start further ahead.
const preparedWhole = (s: Window, plan: Plan, shot: Shot, clock: Clock, began: number) => {
  const lead = 0.08 * clock.rate
  const first = firstWhole(s, shot, clock.time + lead)
  if (plan.lateEpoch !== clock.epoch || clock.time - began <= lead) return first
  const cycle = cycleOf(shot), next = first + cycle, local = next - shot.first
  if (local + cycle > shot.outputs || shot.moved?.held?.some((h) => h.k >= local && h.k < local + cycle)) return first
  const a = intervalOf(s, first, shot.step), b = intervalOf(s, next, shot.step)
  const joining = queueTime(clock, plan)
  if (!a || !b || b.from > clock.time + joining || b.from - a.from > queueTime(clock) - joining) return first
  return next
}

// Go on without a jump where reading wins the lost time back within this many seconds of film.
const PATIENCE = 6

const rateOf = ({ step: [p, q] = STEP }: Shot) => 24 * q / p as PictureRate
const reportedRate = (shot: Shot | undefined, requested: PictureRate) => {
  const rate = shot && rateOf(shot)
  return rate && (rate !== 60 || requested !== 60) ? { effectivePictureRate: rate } : {}
}

// A change can reuse the exact checked poses of a buffered shot only on a subgrid.
// A checked 120 grid contains 30, 40 and 60. A checked 72 grid contains 36.
const supports = (plan: Plan, rate: PictureRate) => {
  const full = plan.checked ?? plan.standard ?? plan.deferred?.span
  if (!full) return false
  const [p, q] = full.step ?? STEP
  return 24 * q % (p * rate) === 0
}

// Show 60 pictures instead of 120, or 30 instead of 40, for this long after a computer proved too slow. What slowed it down
// can be another program.
const SLOW = 60_000
/** On a computer that is too slow each picture comes later than the one before, until all of them come too late. So look at the
 * whole drawings: is less than half of the queue left, and did it shrink twice in a row? */
const fallsBehind = (active: Current, lead: number, queue: number) => {
  active.falling = lead < queue / 2 && lead < (active.lead ?? -Infinity) ? (active.falling ?? 0) + 1 : 0
  active.lead = lead
  return active.falling > 1
}

// The first slower slot after the last submitted pose. A source copy at 40
// can already cover the entire slot at 30.
const slowerSlot = (s: Window, shot: PlaybackShot, k: number, from: number) => {
  const [p, q] = shot.step ?? STEP, step: Fraction = [p + 1, q]
  const next = Math.floor((k - 1) * p / step[0]) + 1
  const afterCopy = !!shot.sourceHolds?.has(k - shot.first - 1)
  const slot = intervalOf(s, next, step)
  return { afterCopy, slot, next: afterCopy && slot && slot.to <= from ? next + 1 : next }
}

// A 60-grid reversal can require a source copy absent from the fast grid.
// Neither grid alone checks the motion across the change of rate.
const reductionAt = (s: Window, plan: Plan, shot: PlaybackShot, mode: Clock['mode'], k: number) => {
  const track = shot.moved?.tracks[shot.moved.lead]
  if (!track || !plan.core || !plan.checked) return k
  const offset = frameOffset(s), start = shot.frames[0] + offset
  const [p, q] = shot.step ?? STEP
  const slower = displayChoice(plan.core, plan.checked, offset, mode, [p + 1, q]).shot
  if (!slower || !(slower.moved?.held?.length || shot.sourceHolds?.size)) return k
  const held = new Set(slower.moved?.held?.map(h => slower.first + h.k))
  const curve = curveOf(track)
  while (k > shot.first && k < shot.first + shot.outputs) {
    const slot = intervalOf(s, k, shot.step)
    if (!slot) break
    const { next, afterCopy } = slowerSlot(s, shot, k, slot.from)
    if (next >= slower.first + slower.outputs) break
    const copy = held.has(next)
    // A verified copy cannot start early, even when motion would be safe.
    if (copy && (intervalOf(s, next, slower.step)?.from ?? 0) > slot.from) { k++; continue }
    if (afterCopy === copy) break
    const from = timeOf(k - 1, shot.step) - start, to = timeOf(next, slower.step) - start
    if (!stepsBack(track, curve, from, to, afterCopy ? from : to)) break
    k++
  }
  return k
}

const CHECKING = 'checking buffered pictures'
const UNVERIFIED = 'unverified pictures'
const SKIPPED = 'skipped to keep up'

// Cover every residue modulo eight even after the stride increases.
// The fast worker can miss the first callback after a pause.
const SWATCH_STEPS = [2, 3, 1, 3, 2, 1, 3, 1]
const FAST_SWATCH_STEPS = [2, 1, 2, 1, 3, 3, 3, 1]

// Leading pictures of an open group need the previous key, which may have been evicted.
const firstReadable = (s: Window) => s.groups[0]?.samples[0]!.n ?? s.next
const matrixOf = (s: Window) => s.track.config.colorSpace?.matrix === 'smpte170m' ? 'bt601' : 'bt709'

// Restarting the portable decoder can mean reading seconds of video from the last keyframe.
// During a pause or comparison with the original keep just the current pan. Only rejoin where the renderer
// can supply the entire picture within the usual display window.
const resumePan = (s: Window, active: Current, next: Plan | undefined, clock: Clock, base: number): Current | undefined => {
  const { plan, source } = active
  const { time, epoch, rate, background, ended, playing, mode } = clock
  if (!s.planes || background || ended || plan.first < base || time <= plan.start || time >= plan.end) return
  if (!next && (!playing || mode === 'original')) return active
  if (next !== plan || !plan.selected) return
  const first = source.resume(plan.selected)
  if (first === undefined) return
  const ready = timeAt(s, plan.first + first)
  if (ready === undefined || ready > time + queueTime(clock)) return
  const k = firstWhole(s, plan.selected, Math.max(ready, time + 0.08 * rate))
  return { plan, source, k, epoch, join: true }
}

/** Drive one remuxer run. Input, scanning and display advance independently. Neither worker task waits for the
 * host to buffer more video, and a pending GPU operation never blocks a MediaSource append. */
export const session = (post: (m: Output, transfer?: Transferable[]) => void, spawn?: (decoder: Portable) => Worker) => {
  let stream: Window | undefined
  let decoderUrl: string | undefined
  let preferredDecoder: Promise<Portable> | undefined
  let decoder: Portable | undefined
  let startingPortable = false
  const readers = (d: Portable) => packetReaders(d.module, d.description, d.hevc, d.depth)
  let offset = 0, next = 0, closed = false, scanned = false
  let clock: Clock = { type: 'clock', epoch: 0, time: 0, playing: false, rate: 1, mode: 'auto', revision: 0 }
  let clockAt = 0
  let analyst: Awaited<ReturnType<typeof measureOn>> | undefined
  const shutdown = new AbortController()
  const scanPower = tapPower()
  const displayPower = tapPower('display')
  const separate = displayPower !== scanPower
  let scanning: Gpu | undefined
  let display: Gpu | undefined
  let sampleAt = 0, samples = 0
  let earlyColour = true
  // A visible pause can use the next drawing. During playback leave time
  // for the sample to reach the page before presentation.
  const wantsColour = (time: number) => !closed && !clock.colour && clock.sampleColour !== false &&
    time >= sampleAt && time >= clock.time + (clock.paused ? 0.5 / 24 : 0.1)
  const offerColour = (s: Window, time: number, sample?: Swatch) => {
    // Both schedules start at 0 and 2. Keep the late samples in the
    // first display read when the opening lacks colour.
    if (fastScan && samples < 2 && (!sample || sample.neutral)) earlyColour = false
    const frames = (fastScan && earlyColour ? FAST_SWATCH_STEPS[samples % FAST_SWATCH_STEPS.length]!
      : SWATCH_STEPS[samples % SWATCH_STEPS.length]!) + (samples < 48 ? 0 : 8)
    samples++
    sampleAt = time + (frames - 0.5) / 24
    if (sample) post({ ...sample, matrix: matrixOf(s) }, [sample.codes.buffer])
  }
  let ahead: ReturnType<typeof decodeAhead> | undefined
  let triedAt = -1, evictedAt = -1
  let prefixPackets: number | undefined
  let reported = 0, restart = 0
  // Display plans can be evicted before the last section is reported.
  let unfinished: { shot: number, shotStart: number, index?: number, pictureRate: PictureRate, through: number } | undefined
  let interrupting = false
  let opening: { group: Group, controller: AbortController, prefix: boolean } | undefined
  let probed: { group: Group, reader: FrameReader } | undefined
  const dropProbe = () => {
    opening?.controller.abort()
    opening = undefined
    probed?.reader.close()
    probed = undefined
  }
  const takeProbe = (group: Group, feed: Feed) => {
    if (!probed) return
    if (probed.group !== group) { dropProbe(); return }
    try {
      probed.reader.slide!(feed, 0)
      const { reader } = probed
      probed = undefined
      return reader
    } catch (error) {
      dropProbe()
      throw error
    }
  }
  let displayDecoder: (() => Worker) | undefined
  let painter: Painter | undefined, fastPainter = false
  let lastDisplay = 0
  let current: Current | undefined
  let urgent: PromiseWithResolvers<void> | undefined
  let hidden: PromiseWithResolvers<void> | undefined
  const foreground = () => hidden?.promise
  // Returning to the foreground can start a draw in the very same clock update.
  const yieldToDisplay = (): Promise<void> | undefined => {
    if (closed) throw new Error('Closed')
    if (clock.ended || interrupting) return
    return (hidden ?? urgent)?.promise.then(yieldToDisplay)
  }
  const devices = new Set<Gpu>()
  const plans: Plan[] = []
  let changed = false
  let confirmation: 'scan' | 'plans' | undefined
  // Reclaiming several sections' GPU resources can stall the next draw. The clock
  // still runs during that wait. Send finished work only at the selected lead.
  const deliver = (active: Current | undefined, discard = false) => {
    const prepared = active?.prepared
    if (!active || !prepared) return
    while (prepared.length) {
      const { start, picture } = prepared[0]!
      const drop = discard || !clock.playing || clock.epoch !== picture.epoch || picture.until <= clock.time
      if (!drop && start > clock.time + queueTime(clock, active.plan)) break
      prepared.shift()
      if (drop) picture.image.close()
      else post(picture, [picture.image])
    }
  }
  const requested = (p: Plan) => {
    const limit = independentLimit(clock.mode)
    return p.deferred && limit !== undefined && Math.fround(p.deferred.share) <= Math.fround(limit)
  }
  const settleTail = (p: Plan, s: Window, frame: number, disputed: boolean) => {
    p.tail = disputed ? 'cut' : 'draw'
    const old = p.selected
    if (!old || !p.core) return
    if (!disputed) {
      old.pendingTail = undefined
      return
    }
    // The two sections may use different check grids. Number these holds on the outgoing one.
    const held = []
    for (let k = tailStart(p, p.core, s); k < p.core.first + p.core.outputs; k++) {
      if (!onDrawing(k, p.core.step)) held.push(k)
    }
    const offset = frameOffset(s)
    p.core = heldAtJoint(p.core, { frame, held }, offset)
    const choice = displayChoice(p.core, p.checked, offset, clock.mode, old.step ?? STEP, true)
    const next = choice.shot && playbackShot(choice.shot)
    p.selected = next
    if (!next) {
      p.reason = choice.reason ?? 'repeated frame holds'
      return
    }
    if (old.continuation) {
      next.continuation = old.continuation
      next.previousStep = old.previousStep
      if (old.sourceHolds) next.sourceHolds = new Set([...old.sourceHolds, ...next.sourceHolds ?? []])
    }
    if (current?.plan === p && current.epoch === clock.epoch) current.source.resume(next)
  }
  const select = (p: Plan, s: Window, previous?: Plan) => {
    const { mode } = clock
    const offset = frameOffset(s)
    const selected = mode !== 'auto' && p.checked ? selectionOf(p.checked, offset, mode) : undefined
    const shot = mode === 'auto' ? p.standard : selected?.shot
    p.reason = selected?.reason ?? (mode === 'original' ? 'original mode' : p.autoReason)
    const rate = rateNow(s, p.pictureRate), step = stepAt(rate)
    p.reducedUntil = (p.pictureRate === 40 || p.pictureRate === 120) && rate !== p.pictureRate ? s.slowUntil[p.pictureRate] : undefined
    let draw = shot, preceding: PlaybackShot | undefined
    if (p.piece) {
      const piece = p.piece
      p.tail = piece.final ? 'draw' : 'wait'
      p.disputedHead = false
      draw = clock.pieces && shot ? coreOf(shot, piece, offset) : undefined
      if (!clock.pieces) p.reason = 'long-shot analysis off'
      else if (shot && !draw) p.reason = 'incomplete long-shot plan'
    }
    let choice = draw && displayChoice(draw, p.checked, offset, mode, step)
    p.selected = choice?.shot && playbackShot(choice.shot)
    if (p.piece) {
      const piece = p.piece
      if (previous?.piece?.shot === piece.shot && previous.piece.index + 1 === piece.index) {
        // An original section has no placement to dispute on the displayed grid.
        const joint = jointOf(previous.selected && previous.core, p.selected && p.unverified !== clock.epoch ? draw : undefined, piece.core[0], offset)
        settleTail(previous, s, joint.frame, joint.held.length > 0)
        p.disputedHead = joint.held.length > 0
        if (!joint.held.length) preceding = previous.selected
        else if (draw) {
          draw = heldAtJoint(draw, joint, offset)
          choice = displayChoice(draw, p.checked, offset, mode, step, true)
          p.selected = choice.shot && playbackShot(choice.shot)
        }
      }
      if (p.selected && p.tail === 'wait') p.selected = { ...p.selected, pendingTail: pendingAt(p.selected, piece, offset) }
    }
    p.core = draw
    if (draw && !p.selected) p.reason = choice?.reason ?? 'repeated frame holds'
    if (requested(p)) {
      const failed = p.failedRecheck
      p.reason = clock.ended || p.end <= clock.time ? 'already playing' : failed?.epoch === clock.epoch ? failed.reason : CHECKING
    }
    // A shot whose display pictures were refused stays original until the next seek or settings change.
    if (p.unverified === clock.epoch) {
      p.selected = undefined
      p.reason = UNVERIFIED
    } else p.unverified = undefined
    if (preceding && p.selected) connectDisplay(s, preceding, p.selected)
    p.selectedEpoch = clock.epoch
    p.revision = clock.revision
    changed = true
  }
  let displayOffer: { gpu: Gpu, plan: Plan, expires: number, timer: ReturnType<typeof setTimeout> } | undefined
  const releaseOffer = (take?: Plan) => {
    if (!displayOffer) return
    const { gpu, plan, expires, timer } = displayOffer
    displayOffer = undefined
    clearTimeout(timer)
    if (take === plan && performance.now() < expires && !gpu.uncaptured.length) return gpu
    retire(gpu)
  }
  let retiring: { device: GPUDevice, start: number, end: number } | undefined
  const finishRetirement = () => {
    retiring?.device.destroy()
    retiring = undefined
  }
  const dispose = () => {
    closed = true
    dropProbe()
    deliver(current, true)
    hidden?.resolve()
    urgent?.resolve()
    ahead?.close()
    analyst?.pause('dispose')
    shutdown.abort()
    current?.source.close()
    painter?.destroy()
    for (const p of plans) release(p)
    releaseOffer()
    finishRetirement()
    for (const g of devices) g.device.destroy()
    devices.clear()
  }
  const fail = (error: unknown, final?: true) => {
    if (closed) return
    dispose()
    const reason = String(error instanceof Error ? error.message : error).split('\n')[0]!.slice(0, 240)
    post({ type: 'original', reason, ...(final && { final }) })
  }
  const device = async (discovery?: Discovery, power = scanPower) => {
    releaseOffer()
    finishRetirement()
    let adapter: GPUAdapter | null | undefined
    if (discovery) {
      const { signal, request } = discovery
      const wait = untilAbort(signal)
      adapter = await wait(request)
      // Keep the single retry under the same cancellation as the first request.
      if (adapter === null && !signal.aborted) adapter = await wait(adapterFor(power))
      signal.throwIfAborted()
    }
    const g = await (adapter === undefined ? open(power) : open(power, [], adapter))
    if (tapOn()) tapStage('adapter', { asked: power, info: g.info, features: g.features, timestamps: g.timestamps, limits: g.limits })
    if (closed || discovery?.signal.aborted) { g.device.destroy(); throw new Error('Closed') }
    devices.add(g)
    void g.device.lost.then(() => { if (devices.has(g)) fail('The graphics device was lost.') })
    g.device.addEventListener('uncapturederror', ({ error }) => { if (devices.has(g)) fail(`The graphics device reported an error: ${error.message}`) })
    return g
  }
  const retire = (g?: Gpu) => {
    if (g && devices.delete(g)) g.device.destroy()
  }
  // Coalesce ticks and appends while awaiting the GPU. The last wake always gets its own pass.
  const task = (run: (s: Window) => Promise<void>, idle?: () => void) => {
    let pending = false, busy = false
    const work = async () => {
      busy = true
      try {
        while (pending && stream && !closed) {
          pending = false
          await run(stream)
        }
      } catch (error) {
        fail(error)
      } finally {
        busy = false
        idle?.()
      }
    }
    return () => {
      if (closed || !stream) return
      pending = true
      if (!busy) void work()
    }
  }
  // A refused display read leaves only this shot original until the next seek or settings change.
  // The pictures already sent were verified. Every other error still ends the run.
  const verified = async <T>(active: Current, read: Promise<T>) => {
    try {
      return { value: await read }
    } catch (error) {
      if (!(error instanceof UnverifiedPictures)) throw error
      deliver(active, true)
      active.source.close()
      if (current === active) current = undefined
      const { plan } = active
      release(plan)
      plan.partial = undefined
      plan.unverified = active.epoch
      plan.selected = undefined
      plan.reason = UNVERIFIED
      changed = true
      render()
    }
  }
  const priority = (work: () => Promise<void>) => {
    urgent ??= Promise.withResolvers<void>()
    return work()
  }
  // A running reader and every picture already offered to the page keep their grid.
  const choose = (s: Window, slowing?: PictureRate) => {
    const { time, epoch, revision } = clock
    const base = firstReadable(s)
    let previous: Plan | undefined
    for (const p of plans) {
      const refresh = p.deferred && (p.selectedEpoch !== epoch || (p.reason === CHECKING && p.end <= time))
      const retry = p.unverified !== undefined && p.unverified !== epoch
      if (p.first < base) continue
      const fresh = p.selectedEpoch !== epoch
      const offered = p.sent === epoch || p.partial?.epoch === epoch
      const free = !offered && !p.piece && (current?.plan !== p || current.epoch !== epoch)
      const expired = free && clock.playing && p.reducedUntil !== undefined && performance.now() >= p.reducedUntil
      const changeRate = free && p.pictureRate !== s.pictureRate && (p.start > time || fresh) && supports(p, s.pictureRate)
      if (changeRate) p.pictureRate = s.pictureRate
      // Only the active reader can change grid behind its last submitted pose.
      // A saved interruption time can lie inside an already delivered slower slot.
      const reduce = !offered && p.pictureRate === slowing
      if (reduce || changeRate || expired || p.revision !== revision || refresh || retry || (p.piece && fresh)) select(p, s, previous)
      previous = p
    }
  }
  const upcoming = (base: number, lead: number) => plans.find((p) => p.selected && p.sent !== clock.epoch &&
    p.first >= base && p.end > clock.time && p.start < clock.time + lead)
  const presenting = (warming = false) => !closed && (clock.playing || warming && !!clock.paused) &&
    !clock.background && !clock.ended && clock.mode !== 'original' && current?.epoch === clock.epoch
  // An approved join can extend the last picture into the next section.
  // An expired picture must still let that section inherit the reader.
  const drawing = (warming = false) => presenting(warming) && !!current &&
    clock.time < (warming ? current.plan.end : current.plan.selected?.continues ?? current.plan.end)
  // Extract the codes while the slot is valid. Only a verified range may publish
  // them, and a concurrent scan may already have offered the same sample.
  const displaySample = (s: Window) => (n: number, bytes: Uint8Array) => {
    // A portable reader can outlive a pause. Each read belongs to its own epoch.
    if (!current || !drawing(true) || clock.colour) return
    const { epoch } = current
    const time = timeAt(s, n)
    if (time === undefined || !wantsColour(time)) return
    const sample = swatchOf(time, bytes, s.track.depth ?? 8, sourceSize(s.track.config))
    return () => {
      if (current?.epoch !== epoch || !drawing(true) || !wantsColour(time)) return
      offerColour(s, time, sample)
      if (sample) current.colourOfferedUntil = time
    }
  }
  const publish = (s: Window, settled = false) => {
    changed = false
    const active = plans.flatMap((p) => {
      const { start, end, selected, piece } = p
      if (!selected) return []
      const heldOutputs = selected.moved?.held?.map((h) => h.k) ?? []
      if (piece && p.tail !== 'draw') {
        const limit = tailStart(p, selected, s) - selected.first
        for (let k = limit; k < selected.outputs; k++) {
          if (skipTail(p, selected.first + k, selected) && !heldOutputs.includes(k)) heldOutputs.push(k)
        }
        heldOutputs.sort((a, b) => a - b)
      }
      return [{ start, end, outputs: selected.outputs, heldOutputs, ...reportedRate(selected, s.pictureRate), ...(piece && { piece: piece.index }) }]
    })
    const decisions = plans.map(({ start, end, selected, reason, independentShare, piece }) => ({
      start, end, converted: !!selected, reason,
      ...(piece && { piece: piece.index }),
      ...(independentShare !== undefined && { independentPercent: independentShare * 100 }),
    }))
    post({ type: 'plans', revision: clock.revision, plans: active, decisions, ...(settled && { settled: true as const }) })
  }
  const render = task(async (s) => {
    const { time, epoch, rate, mode } = clock
    const base = firstReadable(s)
    choose(s)
    // Reading from the last key frame and filling a cold texture array can take seconds
    // with either decoder. Only the short display queue below can send pictures to the page.
    const lead = displayLead(rate, s.track)
    const away = clock.background || clock.ended
    const large = largePicture(displaySize(s.track.config))
    // The opening can already be approved while the player is still paused.
    // A low-power diagnostic may have no canvas on its selected device.
    const opening = fastScan && displayPower === 'default' && s.fromStart && time === 0
    const prepare = clock.paused && (large || opening)
    const next = (clock.playing || prepare || displayOffer) && !away && mode !== 'original' ? upcoming(base, lead) : undefined
    if (displayOffer && displayOffer.plan !== next) releaseOffer()
    const plan = next && (clock.playing || (prepare && next.start >= time && (large || next.first === 0))) ? next : undefined
    if (current && (current.epoch !== epoch || current.plan !== plan)) {
      const before = current.plan
      const unsent = current.prepared?.[0]?.start ?? (before.selected && intervalOf(s, current.k, before.selected.step)?.from) ?? Infinity
      deliver(current, true)
      const joined = current.epoch === epoch && before.sent === epoch && before.tail === 'draw' &&
        before.piece && plan?.piece && plan.selected && before.piece.shot === plan.piece.shot &&
        before.piece.index + 1 === plan.piece.index && current.source.follow(plan.selected)
      const kept = joined && plan?.selected ? {
        plan, epoch, source: current.source, colour: current.colour, notBefore: plan.selected.continuation && current.notBefore,
        join: clock.joined !== identityOf(plan), k: firstDue(s, plan.selected, time),
      } : resumePan(s, current, plan, clock, base)
      if (!kept) {
        // A recheck can make an earlier pan eligible. The page keeps the
        // pictures we already sent for the later pan while we draw this one.
        if (current.epoch === epoch && plan && plan.first < current.plan.first && current.colour) {
          const { colour, offeredUntil } = current
          current.plan.partial = { epoch, from: unsent, colour, offeredUntil }
        }
        current.source.close()
        release(current.plan)
      }
      current = kept
    }
    // Only the render task can release a shot. An append can evict it while a read is in flight.
    while (plans.length && plans[0]!.first < base) {
      release(plans.shift()!)
      changed = true
    }
    if (changed) publish(s)
    for (const p of plans) if (p.pixels && (away || p.end <= time || (!p.selected && p !== current?.plan))) release(p)
    if (away || (painter && !plan && !current && Math.abs(time - lastDisplay) >= lead)) {
      painter?.destroy()
      painter = undefined
      retire(display)
      display = undefined
    }
    if (!plan?.selected) return
    lastDisplay = time
    const shot = plan.selected
    const pictureRate = rateOf(shot)
    const join = identityOf(plan)
    const tail = plan.piece ? tailStart(plan, shot, s) : shot.first + shot.outputs
    const cycle = cycleOf(shot)
    const until = plan.tail === 'wait' ? tail : shot.first + shot.outputs
    await priority(async () => {
      const fast = plan.pictureRate === 120
      if (painter && !current && fastPainter !== fast) {
        painter.destroy()
        painter = undefined
      }
      if (!painter) {
        display ??= releaseOffer(plan) ?? await device(undefined, displayPower)
        if (closed) return
        const size = displaySize(s.track.config)
        void compileCells(display.device, sourceSize(s.track.config), size, s.track.depth).catch(() => { /* The reader tries again on demand. */ })
        painter = await paintOn(display, size, displayDecoder, !s.planes && !!decoderUrl, fast, shutdown.signal, drawing)
        fastPainter = fast
        if (closed) { painter.destroy(); return }
      }
      if (clock.epoch !== epoch) return
      if (!current) {
        plan.pixels ??= plan.claim?.()
        plan.claim = undefined
        const source = await painter.begin(s, shot, plan.pixels?.pictures, !!plan.piece)
        if (!source) return
        if (closed || clock.epoch !== epoch) { source.close(); return }
        // A seek, resume or settings change exposes the original drawing even if this shot
        // was checked long ago. Prepare the textures before choosing the handoff picture.
        const partial = plan.partial?.epoch === epoch ? plan.partial : undefined
        plan.partial = undefined
        const sample = fastScan && clock.sampleColour && !clock.colour
        const live = sample ? Math.max(time, clock.time) : time
        current = { plan, epoch, source, join: live > plan.start && (!plan.piece || clock.joined !== join), ...partial,
          k: firstDue(s, shot, Math.max(live, partial?.from ?? live)) }
        if (drawing(true) && (sample || plan.start > clock.time || current.join || prepare)) {
          const priming = sample ? source.prime(current.k, displaySample(s)) : source.prime(current.k)
          if (!await verified(current, priming)) return
        }
        if (clock.epoch === epoch && current.join && !partial) {
          current.k = preparedWhole(s, plan, shot, clock, time)
        }
      }
      if (!clock.playing || clock.epoch !== epoch) return
      // A short clip can start inside a checked pan. Give two samples a chance to agree
      // before committing to its colour. At slow speeds, cap the wait in playback time too.
      const sent = current.colourOfferedUntil
      const inFlight = clock.sampleColour && sent !== undefined && sent > clock.time && (clock.sampledThrough === undefined || clock.sampledThrough < sent)
      if (!current.colour && !clock.colour && (clock.measuringColour || inFlight)) {
        current.colourBy ??= time + 0.8 * Math.min(1, rate)
        if (clock.time < current.colourBy) return
      }
      while (current.k < until && presenting()) {
        const k = current.k
        const slot = intervalOf(s, k, shot.step)
        const queue = queueTime(clock, plan), target = clock.time + queue
        const early = slot && slot.from > target
        // A whole claim needs no extra decode. Keep a finished cycle here
        // only after the page has confirmed entry on an ordinary shot.
        const reserve = clock.joined === join
          ? !!plan.piece || large || plan.pixels?.whole
          : large && !plan.piece && !current.join && clock.time <= plan.start
        if (early && (!reserve || clock.recovering ||
          (current.prepared?.length ?? 0) >= cycle || slot.from > target + 2 / 24 * Math.min(1, clock.rate))) break
        // Repricing a finished section would restart its reader at a clean join.
        if (slot && clock.time < plan.end && (pictureRate === 120 || pictureRate === 40) &&
          (current.reduceAt === undefined ? onDrawing(k, shot.step) : k >= current.reduceAt)) {
          const now = performance.now()
          const lead = slot.from - clock.time - (now - clockAt) / 1000 * clock.rate
          if (current.reduceAt !== undefined || fallsBehind(current, lead, queue)) {
            const { slot: slower, afterCopy, next } = slowerSlot(s, shot, k, slot.from)
            // A hold clips the preceding picture to its own slot. Use one more
            // checked pose if the slower grid leaves a gap and a full retry fits.
            if (current.reduceAt === undefined) {
              const extra = k + 1 < until && clock.joined === join && lead >= 0.08 * clock.rate &&
                slower && (afterCopy ? slower.from > slot.from : shot.sourceHolds?.has(k - shot.first) && slower.at > slot.from)
              current.reduceAt = reductionAt(s, plan, shot, mode, extra ? k + 1 : k)
            }
            if (k >= current.reduceAt) {
              s.slowUntil[pictureRate] = now + SLOW
              choose(s, pictureRate)
              // The oldest texture may already have been reused. Continue just after
              // the last submitted pose, preserving its verified overlap.
              if (plan.selected) {
                current.source.resume(plan.selected, true)
                current.k = next
                current.resumed = { k: current.k, end: slot.from, afterCopy }
              }
              return
            }
          }
        }
        if (slot && clock.time > plan.start && clock.joined !== join &&
          (current.offeredUntil === undefined || clock.time >= current.offeredUntil)) {
          // The page still needs a whole picture. A late renderer can spend the rest of
          // the pan on intermediate pictures that it cannot show. If even the whole
          // drawing expired during the read, allow that much time for the next one.
          const tick = clock.time + 0.03 * clock.rate
          if (slot.to <= clock.time || slot.from < tick) {
            const ready = current.offeredUntil === undefined ? tick : clock.time + Math.max(0.08 * clock.rate, current.retryLead ?? 0)
            const next = firstWhole(s, shot, ready)
            if (next > k && next < shot.first + shot.outputs) {
              current.k = next
              continue
            }
          }
        }
        current.k++
        if (!slot || slot.to <= clock.time || (k >= tail && skipTail(plan, k, shot))) continue
        current.colour ??= clock.colour ?? matrixOf(s)
        const began = clock.time
        const disputedTail = (k > tail && skipTail(plan, k - 1, shot)) || (k + 1 >= tail && skipTail(plan, k + 1, shot))
        const disputedHead = plan.disputedHead && slot.frame === plan.piece!.core[0]
        const blur = disputedHead || disputedTail || (clock.compares && (clock.joined !== join || clock.recovering)) ? 'off' : clock.motionBlur ?? 'off'
        const read = await verified(current, current.source.draw(k, current.colour, blur))
        if (!read) return
        const picture = read.value
        if (!picture) continue
        // A repeated media clock must not advance across a disputed hold.
        if (k > tail && skipTail(plan, k - 1, shot)) current.notBefore = picture.from
        if (k + 1 >= tail && skipTail(plan, k + 1, shot)) picture.until = picture.to
        const whole = !picture.sourceOnly && onDrawing(k, shot.step)
        if (whole) {
          current.offeredUntil = picture.until
          current.retryLead = picture.until <= clock.time ? Math.min(clock.time - began, queueTime(clock, plan)) : 0
        }
        if (!drawing() || picture.until <= clock.time) {
          picture.image.close()
          continue
        }
        const resume = current.resumed
        let { from, at, holdEnd } = picture
        if (resume?.afterCopy) {
          holdEnd = Math.max(resume.end, holdEnd ?? 0)
          if (k === resume.k && !picture.sourceOnly) at = from = Math.max(from, holdEnd)
        } else if (resume?.k === k && !picture.sourceOnly) from = Math.min(from, resume.end)
        const output: Picture = {
          type: 'picture', epoch, ...((pictureRate !== 60 || s.pictureRate !== 60) && { pictureRate }), from, to: picture.to, at, until: picture.until,
          notBefore: current.notBefore ??= picture.notBefore, image: picture.image,
          sourceOnly: picture.sourceOnly, holdEnd,
          join: {
            shot: join, pts: whole && !(clock.compares && picture.blurred) ? timeAt(s, slot.frame) ?? null : null,
            ...(whole && picture.blurred && { blurred: true as const }),
            ...(whole && !picture.blurred && picture.unmoved && { unmoved: true as const }),
            ...(!picture.sourceOnly && !current.join && slot.frame === join && { cut: plan.start }),
          },
        }
        if (early && slot.from > clock.time + queueTime(clock, plan)) {
          (current.prepared ??= []).push({ start: slot.from, picture: output })
        } else post(output, [picture.image])
      }
      // The page already has the tail of this shot. Use the same lookahead to prepare the next one.
      if (current.k >= until && !current.prepared?.length && plan.tail !== 'wait' && presenting()) {
        plan.sent = epoch
        render()
      }
    })
  }, () => {
    // A foreground draw can be queued behind a picture from an older epoch.
    // Release the scanner only after the render task drains pending clocks.
    urgent?.resolve()
    urgent = undefined
    // A refused display read can schedule another pass with a different pan.
    if (confirmation === 'plans' && stream && !closed && !hidden && !clock.ended) {
      confirmation = undefined
      publish(stream, true)
    }
  })
  // A scan can own a decoder, queued pictures and a cut history even
  // when no shot has been reported yet.
  const interruptScan = () => {
    if (!analyst || interrupting) return
    const range = analyst.verifiedRange
    if (unfinished && range && range.first >= unfinished.shot && range.first <= unfinished.through) {
      unfinished.through = Math.max(unfinished.through, range.through)
    } else if (range?.parent && range.parent.shot >= reported) {
      // A seek can interrupt even the first section before any report.
      unfinished = { ...range.parent, through: range.through }
    }
    interrupting = true
    analyst.pause('dispose')
    // Wake waits belonging to this scan. A new scan must still yield
    // to any display work that has not finished.
    if (urgent) {
      urgent.resolve()
      urgent = Promise.withResolvers<void>()
    }
    if (hidden) {
      hidden.resolve()
      hidden = Promise.withResolvers<void>()
    }
  }
  const finishScan = async () => {
    const epoch = clock.epoch
    // The decoder may have finished a group without reaching a cut.
    // Only a completed final scan has consumed the open shot as well.
    scanned = next > 0 && !!stream?.complete && next === stream.next
    if (!scanned) next = restart
    prefixPackets = undefined
    ahead?.close()
    ahead = undefined
    await analyst?.destroy()
    interrupting = false
    analyst = undefined
    const gpu = scanning
    scanning = undefined
    if (!closed && gpu && scanned && stream && epoch === clock.epoch && !clock.ended && !clock.background && clock.mode !== 'original') {
      // A display request owns its slot before its await assigns display.
      if (!separate && clock.paused && !display && !urgent && !gpu.uncaptured.length && !largePicture(displaySize(stream.track.config))) {
        const plan = upcoming(firstReadable(stream), displayLead(clock.rate, stream.track))
        if (plan) {
          const ttl = 1000 * displayLead(1, stream.track)
          displayOffer = { gpu, plan, expires: performance.now() + ttl, timer: setTimeout(() => releaseOffer(), ttl) }
        }
      }
      // The page can still be displaying the pan after its last drawing
      // has been queued. Use its media interval, not the worker's cursor.
      if (clock.playing && display) {
        const pan = plans.find(p => !p.piece && p.start <= clock.time && clock.time < p.end &&
          (p.sent === epoch || (p === current?.plan && current.epoch === epoch)))
        if (pan && pan.end - clock.time <= 5 * clock.rate) {
          devices.delete(gpu)
          retiring = { device: gpu.device, start: pan.start, end: pan.end }
        }
      }
    }
    if (gpu && !displayOffer && !retiring) retire(gpu)
    // Drop pooled instances, but keep the verified decoder choice.
    // A retained plan can start drawing before analysis reopens.
    if (!scanned && stream && decoder) stream.planes = readers(decoder)
  }
  // A setting change can make an earlier refusal eligible. Run its remaining checks
  // between scan groups, never alongside another shot's linking or output checks.
  const checkBuffered = async (s: Window) => {
    // Only the reference worker can defer a linked shot. The build can
    // omit its recheck programs entirely from the fast worker.
    if (fastScan) return
    const { epoch } = clock
    const valid = (p: Plan) => !closed && !clock.ended && !hidden && epoch === clock.epoch &&
      p.first >= firstReadable(s) && !!requested(p)
    const pending = plans.filter((p) => p.failedRecheck?.epoch !== epoch && p.end > clock.time && valid(p))
    if (!pending.length) return
    const g = scanning ?? await device()
    try {
      const exact = !!scanning || (await exactOf(g, false, !!decoderUrl)).exact
      for (const p of pending) {
        if (!valid(p)) continue
        const current = () => valid(p) && p.end > clock.time && (!clock.playing || p.start > clock.time || p.end - clock.time >= 1)
        const checked = exact && current()
          ? await recheck(g, s, p.deferred!, current, yieldToDisplay, !s.planes && !!decoderUrl, () => clock.playing, shutdown.signal)
          : undefined
        if (!valid(p)) continue
        if (checked && current()) {
          p.checked = checked
          p.deferred = undefined
          select(p, s)
          // An approval by a recheck during the pan's playback is a first approval, as in the decision hook.
          if (p.selected && clock.playing && clock.time > p.start) p.lateEpoch = clock.epoch
        } else {
          p.reason = current() ? 'incomplete motion check' : 'already playing'
          p.failedRecheck = { epoch, reason: p.reason }
          changed = true
        }
        render()
      }
    } finally {
      if (!scanning) retire(g)
    }
  }
  /** Choose what a decided shot shows, and keep the pictures it brings if the display can use them. */
  const keep = (plan: Plan, s: Window, d: Decision) => {
    // The render task selects a piece together with its predecessor, even if a decision came during a draw.
    if (!plan.piece) select(plan, s)
    if (plan.selected && plan.end > clock.time && !clock.background && !clock.ended) {
      if (clock.playing && clock.time > plan.start) plan.lateEpoch = clock.epoch
      plan.pixels = d.take?.()
      plan.claim = d.offer?.()
    }
  }
  /** The next shot that was left for lack of time, or wants a closer look, and could be ready now. A pause can come in
   * the middle of one. */
  const missed = (s: Window, closer: boolean) => plans.find((p) => p.missed && !!p.missed.closer === closer && p.missed.tried !== clock.epoch &&
    p.end - clock.time >= 1 && p.first >= firstReadable(s) && analyst?.ready(p.first, p.missed.last, p.missed.closer))
  // A pause or a jump back can give such a shot its time after all. The nearest comes first, before the scan goes on.
  // Each gets one chance a pause or jump. The sections of a long shot depend on each other and get none.
  const secondChance = async (s: Window, closer = false) => {
    const p = missed(s, closer)
    if (!p?.missed || !analyst) return false
    p.missed.tried = clock.epoch
    // An idle worker can still hold a loan large enough to force another
    // decode for each check. Return those slots before reserving this shot.
    if (ahead && next === s.next && (clock.paused || s.complete)) {
      ahead.advance(next, analyst.loans)
      ahead.rest(analyst.loans)
    }
    await analyst.again(p.first, p.missed.last, p.missed.closer, (d) => {
      // A closer look that came too late leaves what is known of the shot.
      if (closed || !plans.includes(p) || (closer && d.late)) return
      if (!d.late) p.missed = d.closer && { last: d.last, closer: d.closer }
      Object.assign(p, { pictureRate: d.pictureRate ?? s.pictureRate, standard: d.shot, checked: d.checked, autoReason: d.reason, independentShare: d.independentShare, deferred: d.deferred })
      keep(p, s, d)
      render()
    })
    return true
  }
  /** The next group to read. On a slow computer the scan falls behind playback, and then every camera move is found too
   * late. With too little time left for one, leave pictures out and go on as far ahead as a long one needs. */
  const following = (s: Window) => {
    const group = s.groups.find((g) => g.first >= next)
    const { time, rate, playing } = clock
    // Recover the cut history through earlier decisions before pricing
    // a skip. Part of the first group may still be in the reader.
    if (group && (group.first < reported || prefixPackets !== undefined && group.first === 0)) return group
    const lead = group && playing ? analyst?.lead() : undefined
    if (!group || !lead) return group
    const start = group.times[0]!, needed = lead.pan / 1000 * rate, missing = time + needed - start
    // Reading spends this much of each second of film, and wins the rest.
    const pace = lead.read / 1000 / s.steps[0]! * rate
    // Reading on after a jump uses some of its lead up. A fifth less must not cause the next one.
    if (missing <= needed / 5 || missing * pace <= PATIENCE * (1 - pace)) return group
    const later = s.groups.filter((g) => g.first > group.first && ready(s, g))
    const landing = later.find((g) => g.times[0]! >= time + needed) ?? later.at(-1)
    // The first shot after a jump is partial. So near the end of the video it would only lose what is left.
    if (!landing || (s.complete && s.groups.at(-1)!.times.at(-1)! - landing.times[0]! < needed)) return group
    plans.push({ pictureRate: s.pictureRate, first: group.first, start: plans.at(-1)?.end ?? s.groups[0]!.times[0]!, end: landing.times[0]!, autoReason: SKIPPED, reason: SKIPPED })
    render()
    next = landing.first
    reported = next
    unfinished = undefined
    // A skip resets the cut detector. Replaying across it would join
    // the next partial shot to pictures left out of the first scan.
    restart = next
    return landing
  }
  const firstGroup = (s: Window) => {
    const initial = s.groups.find((g, i) => g.first >= next && (i > 0 || g.samples[0]!.n === g.first))
    if (!initial && s.complete) throw new Error('No complete video group was available.')
    return initial
  }
  const discover = (signal: AbortSignal): Discovery => {
    const request = adapterFor(scanPower)
    // Even a failed discovery belongs to the scan, after the decoder choice.
    void request.catch(() => {})
    return { signal, request }
  }
  const advanceScan = async (s: Window) => {
    if (interrupting) await finishScan()
    if (closed || hidden) return
    if (clock.ended) {
      // Playback can end before the first probe finishes, even with every
      // packet buffered. A replay can still start that scan.
      if (analyst) await finishScan()
      return
    }
    // A completed scan may have left shots for lack of time. Reopen
    // just the analysis device on replay and retain the decoder choice.
    const waiting = () => plans.some((p) => p.missed && p.first >= firstReadable(s))
    if (!analyst && scanned && !waiting()) return checkBuffered(s)
    let discovery: Discovery | undefined
    if (!analyst && !scanned && !decoder) {
      const initial = firstGroup(s)
      const { config, depth } = s.track
      const large = largePicture(sourceSize(config))
      const canTryNative = typeof VideoDecoder === 'function' && config.codec.startsWith('avc1.')
      const preferred = canTryNative && large ? decoderUrl : undefined
      // Download alongside the first group once its key is in hand. Wait
      // for the group to close before using the module or reporting failure.
      if (!initial) {
        if (!preferredDecoder && decoderUrl && s.pending.length && (large || !canTryNative)) {
          preferredDecoder = decoderFrom(decoderUrl, config, depth)
          void preferredDecoder.catch(() => {})
        }
        return
      }
      const prefix = canTryNative && !preferred && !probeReady(s, initial)
      if (prefix && (large || s.next + s.pending.length === evictedAt || triedAt === initial.first || !prefixReady(s, initial))) return
      // An interrupted probe says nothing about support. The next foreground
      // pass tries again on the group that is still in the window.
      const checkNative = async () => {
        if (prefix) triedAt = initial.first
        const { feed, base } = feedOf(s, initial.first, initial.last, prefix ? 'prefix' : !large)!
        const controller = new AbortController()
        const { signal } = controller
        opening = { group: initial, controller, prefix }
        try {
          const checked = await nativeFeed(feed, initial.first - base, signal, large ? undefined : {
            prefix, simd: !!decoderUrl, gate: yieldToDisplay,
            configured: () => {
              if (prefix || reported || initial.samples[0]!.open || signal.aborted || hidden || closed || clock.ended ||
                tapOn() || !navigator.gpu) return
              discovery = discover(signal)
            },
            keep: (reader) => {
              if (signal.aborted || closed || hidden || clock.ended || !s.groups.includes(initial)) reader.close()
              else probed = { group: initial, reader }
            },
          })
          if (!signal.aborted && (checked || !prefix)) return !!checked
        } catch (error) {
          if (!signal.aborted && !prefix) throw error
        } finally { if (!discovery) opening = undefined }
      }
      let portable: Portable | undefined
      // Large H.264 reads through WebCodecs can slow the video's audio clock
      // even with a full MediaSource buffer. Prefer independent decoding there.
      if (preferred) {
        try {
          // A failed load must not be repeated for every fragment while
          // WebCodecs waits for enough packets beyond the first group.
          portable = await (preferredDecoder ??= decoderFrom(preferred, config, depth))
        } catch (error) {
          await foreground()
          // An append may have evicted the initial group during the download.
          // The append also scheduled another pass on the current window.
          if (closed || hidden || clock.ended || !s.groups.includes(initial) || !probeReady(s, initial)) return
          const native = await checkNative()
          if (native === undefined) return
          if (!native) throw error
        }
      } else {
        const native = canTryNative && await checkNative()
        if (native === undefined) return
        if (!native) {
          await foreground()
          if (closed || clock.ended) return
          if (!decoderUrl) throw new Error('The original colour planes are unavailable. This video needs the optional decoder.')
          portable = await (preferredDecoder ??= decoderFrom(decoderUrl, config, depth))
        }
      }
      await foreground()
      if (closed || clock.ended) return
      if (portable) {
        const d = portable
        decoder = d
        startingPortable = true
        s.planes = readers(d)
        if (large && spawn) displayDecoder = () => spawn(d)
      }
    }
    if (!analyst) {
      // A download can outlive its input group. Keep the decoder choice
      // but bind every first adapter attempt to a current closed group.
      if (startingPortable && !discovery) {
        const group = firstGroup(s)
        if (!group) return
        if (!tapOn() && navigator.gpu) {
          const controller = new AbortController()
          opening = { group, controller, prefix: false }
          discovery = discover(controller.signal)
        }
      }
      // The texture probe can outlive its group even when a short native
      // probe or a replay skipped early adapter discovery.
      if (fastScan && !discovery) {
        const group = probed?.group ?? s.groups.find(g => g.last >= next) ?? s.groups[0]
        if (!group) return
        opening = { group, controller: new AbortController(), prefix: false }
      }
      const signal = discovery?.signal ?? opening?.controller.signal
      if (signal?.aborted) return
      const d = decoder
      if (!fastScan && d && spawn && !scanned) {
        ahead = decodeAhead(s, () => spawn(d), navigator.hardwareConcurrency >= 6 ? 2 : 1)
        ahead.advance(next)
      }
      try {
        scanning = await device(discovery)
      } catch (error) {
        // Starting the original video can briefly leave the browser without
        // an adapter. Only the initial scan has no GPU state to invalidate.
        if (closed) return
        if (signal?.aborted) return finishScan()
        if (discovery || !(error instanceof NoAdapter)) throw error
        await foreground()
        if (closed) return
        if (clock.ended) return finishScan()
        scanning = await device()
      }
      if (closed) return
      if (clock.ended || signal?.aborted) return finishScan()
      // Only the scout sizes its submission queue by the completion probe.
      if (!fastScan) await checkCompletion(scanning.device)
      if (closed) return
      if (clock.ended || signal?.aborted) return finishScan()
      // When texture import is ruled out, let the portable reader fill
      // its own slots during compilation. No scan loans exist yet.
      if (fastScan && d && spawn && !scanned && signal && !tapOn() &&
        !mayUseTextures(s.track.config, sourceSize(s.track.config), scanning.adapter?.info.vendor, false)) {
        ahead = decodeAhead(s, () => spawn(d), navigator.hardwareConcurrency >= 6 ? 2 : 1)
        signal.addEventListener('abort', ahead.close, { once: true })
        ahead.advance(next)
      }
      analyst = await measureOn(scanning, s, {
        signal: fastScan ? signal : undefined,
        // Hosts that supply no WASM decoder can keep a JavaScript-only worker policy.
        simd: !s.planes && !!decoderUrl,
        probe: takeProbe,
        releaseProbe: dropProbe,
        reported,
        unfinished,
        active: () => !closed && !clock.ended && !interrupting,
        head: () => clock,
        yield: yieldToDisplay,
        sample: (time, bytes) => {
          if (wantsColour(time)) offerColour(s, time, swatchOf(time, bytes, s.track.depth ?? 8, sourceSize(s.track.config)))
        },
        decision: (d) => {
          const base = firstReadable(s)
          // The scan can prove continuity across a key that the next append evicted.
          const measured = Math.max(reported, d.first)
          const first = Math.max(measured, base)
          if (interrupting || d.last < first) return
          // Hidden appends can evict the beginning of a shot or a section's
          // left margin. Account for the readable suffix without converting it.
          if (d.first < first || d.piece && d.piece.shot < base) {
            const { last, piece, pictureRate } = d
            d = { first, last, pictureRate, reason: 'partial shot',
              piece: piece && { ...piece, frames: [first, last], core: [first, last] } }
          }
          const start = timeAt(s, d.first), last = timeAt(s, d.last)
          if (closed || start === undefined || last === undefined) return
          // Finish an interrupted long shot with an original section so
          // the previous core can release its pending last drawing.
          if (unfinished && !d.piece && !d.shot && measured >= unfinished.shot &&
            (measured === reported || measured <= unfinished.through)) {
            const { shot, shotStart, pictureRate } = unfinished
            // Without an earlier report use the first retained core. A short
            // right margin still belongs to the final core.
            const index = unfinished.index === undefined
              ? Math.floor(Math.max(0, Math.min(d.first, d.last + 1 - MARGIN) - shot) / PIECE)
              : unfinished.index + 1
            d = { ...d, pictureRate, piece: {
              shot, shotStart, index,
              frames: [d.first, d.last], core: [d.first, d.last], final: true, end: s.complete && d.last === s.next - 1,
            } }
          }
          const end = timeAt(s, d.last + 1) ?? last + s.steps[0]!
          const core = d.piece && d.shot ? coreOf(d.shot, d.piece, frameOffset(s)) : d.shot
          const pictureRate = d.pictureRate ?? s.pictureRate
          const choice = core && displayChoice(core, d.checked, frameOffset(s), 'auto', stepAt(rateNow(s, pictureRate)))
          const shot = choice?.shot
          const heldOutputs = shot?.moved?.held?.map((h) => h.k) ?? []
          post({
            type: 'shot', start, end, converted: !!shot, reason: choice?.reason ?? (d.shot && !shot ? 'incomplete long-shot plan' : d.reason),
            ...reportedRate(shot, s.pictureRate), outputs: shot?.outputs ?? 0, held: heldOutputs.length, heldOutputs,
            ...(d.piece && { piece: { index: d.piece.index, final: d.piece.final, shotStart: d.piece.shotStart } }),
          })
          const plan: Plan = {
            pictureRate, first: d.piece?.frames[0] ?? d.first, piece: d.piece, standard: d.shot, checked: d.checked, start, end,
            autoReason: d.reason, reason: d.reason, independentShare: d.independentShare, deferred: d.deferred,
          }
          if ((d.late || d.closer) && !plan.piece) plan.missed = { last: d.last, closer: d.closer }
          keep(plan, s, d)
          plans.push(plan)
          reported = d.last + 1
          unfinished = d.piece && !d.piece.final
            ? { shot: d.piece.shot, shotStart: d.piece.shotStart, index: d.piece.index, pictureRate, through: d.piece.frames[1] }
            : undefined
          render()
        },
      }).catch((error: unknown) => {
        if (!signal?.aborted || signal.reason !== error) throw error
        return undefined
      })
      if (fastScan && ahead) signal?.removeEventListener('abort', ahead.close)
      opening = undefined
      if (!analyst || !closed && signal?.aborted) return finishScan()
      startingPortable = false
      if (!closed && !clock.ended && !scanned) post({ type: 'ready', decoder: s.planes ? 'wasm' : 'webcodecs' })
    }
    while (!closed && !hidden && !clock.ended && !interrupting) {
      if (independentLimit(clock.mode) !== undefined) {
        await checkBuffered(s)
        if (closed || hidden || clock.ended) break
      }
      if (await secondChance(s)) continue
      if (interrupting) break
      const group = following(s)
      if (!group || !ready(s, group)) {
        // The earliest possible last decode slot of the first batch
        // is AHEAD - 1. The reader checks the actual order before each batch.
        const packets = s.next + s.pending.length
        if (group?.first === 0 && clock.paused && !clock.playing && clock.mode !== 'original' && !tapOn() &&
          s.fromStart && !s.planes && s.groups.length === 1 && !largePicture(sourceSize(s.track.config)) &&
          packets >= Math.max(2 * LEAD - 1, prefixPackets ?? 0) + AHEAD && prefixReady(s, group)) {
          prefixPackets = packets
          if (await analyst.scan(group, undefined, group.last, true) === 'interrupted') prefixPackets = 0
          continue
        }
        // The search from picture to picture costs a few times as much, so it takes only time that nothing else needs.
        if (await secondChance(s, true)) continue
        break
      }
      if (fastScan && !ahead && !analyst.extActive && decoder && spawn && !scanned) {
        const d = decoder
        ahead = decodeAhead(s, () => spawn(d), navigator.hardwareConcurrency >= 6 ? 2 : 1)
      }
      ahead?.advance(next, analyst.loans)
      const end = scanEnd(s, group, !s.planes || analyst.extActive)
      await analyst.scan(group, ahead?.forGroup(group), end)
      if (interrupting) break
      prefixPackets = undefined
      next = end + 1
    }
    // A pause or a jump back can still give a shot its time, for as long as its packets are there.
    const through = s.complete && next === s.next
    if (!closed && (interrupting || clock.ended || (through && !waiting()))) await finishScan()
    else if (!closed && !hidden) {
      ahead?.advance(next, analyst.loans)
      if (clock.paused || through) {
        analyst.trimSpare()
        ahead?.rest(analyst.loans)
      }
    }
  }
  const analyse = task(async (s) => {
    // Seeking during display preparation can make a closer search eligible again.
    if (confirmation === 'plans') confirmation = 'scan'
    try {
      await advanceScan(s)
    } catch (error) {
      if (!interrupting || !(error instanceof Error && error.name === 'AbortError')) throw error
      await finishScan()
    }
  }, () => {
    // A first decision for every shot can still precede a closer search.
    // Let the render task publish the selection after the scan goes idle.
    if (confirmation === 'scan' && !closed && !hidden && !clock.ended && stream?.complete && next === stream.next) {
      confirmation = 'plans'
      render()
    }
  })
  const handle = (message: Input) => {
    if (message.type === 'surface') {
      const { frame, time } = message
      if (closed) { frame.close(); return }
      // A frame from the compositor can lose the device on a different GPU.
      // Until display opens, a missing grid keeps the page's 2D colour sample.
      const owner = separate ? display : scanning ?? display
      void surfaceGrid(owner?.device, frame).then((grid) => {
        if (!closed) post({ type: 'surface', time, grid }, grid ? [grid.buffer] : [])
      })
      return
    }
    if (closed) return
    try {
      if (message.type === 'start') {
        if (stream) throw new Error('A new run needs a new worker.')
        offset = message.pts
        decoderUrl = message.decoderUrl
        stream = windowOf(videoTrack(message.init), message.from, message.zero, message.pictureRate)
      } else if (message.type === 'picture-rate') {
        if (stream && stream.pictureRate !== message.pictureRate) {
          stream.pictureRate = message.pictureRate
          render()
        }
      } else if (message.type === 'give-end') {
        const saved = stream ? bufferedEnd(stream, message) : []
        dispose()
        // Earlier pages put one buffer per packet in the transfer list. Duplicate entries are invalid.
        const samples = message.packed ? saved : saved.map(p => p.data.byteLength === p.data.buffer.byteLength
          ? p : { ...p, data: p.data.slice() })
        post({ type: 'saved-end', samples }, [...new Set(samples.map((x) => x.data.buffer))])
      } else if (message.type === 'clock') {
        const resume = !!hidden || clock.ended || (message.epoch !== clock.epoch &&
          plans.some((p) => p.missed || (p.deferred && independentLimit(message.mode) !== undefined)))
        // The scan may already be waiting for more video, with nothing else to wake it during the pause.
        const pausing = !!analyst && !!message.paused && (!clock.paused || clock.mode === 'original' && message.mode !== 'original')
        if (displayOffer && (message.epoch !== clock.epoch || message.ended || message.background ||
          message.mode === 'original' || (!message.playing && !message.paused))) releaseOffer()
        if (retiring && (message.time < retiring.start || message.time >= retiring.end ||
          message.epoch !== clock.epoch || !message.playing || message.ended || message.background ||
          message.mode === 'original' || message.rate !== clock.rate)) finishRetirement()
        clock = message
        clockAt = performance.now()
        if (clock.background || clock.ended) dropProbe()
        if (clock.ended) interruptScan()
        deliver(current)
        if (clock.background && !clock.ended) {
          if (!hidden) analyst?.pause()
          hidden ??= Promise.withResolvers<void>()
        } else {
          hidden?.resolve()
          hidden = undefined
        }
        render()
        if (resume || pausing || clock.ended) analyse()
      } else if (stream) {
        const starting = stream.origin === undefined
        if (message.type === 'restore-end') {
          const bytes = message.samples.reduce((n, p) => n + p.data.byteLength, 0)
          const restored = appendEnd(stream, message.samples)
          post({ type: 'received', bytes })
          if (!restored) return
        } else {
          const samples = message.type === 'fragment' ? videoSamples(stream.track, message.data, offset, starting) : []
          append(stream, samples, message.type === 'end')
          if (message.type === 'fragment') post({ type: 'received', bytes: message.data.byteLength })
        }
        if (prefixPackets !== undefined && stream.groups[0]?.first !== 0) {
          evictedAt = stream.next + stream.pending.length
          interruptScan()
        }
        const group = opening?.group ?? probed?.group
        // A stalled prefix cannot hold up a full read or choose the fallback.
        if (group && (!stream.groups.includes(group) || opening?.prefix && probeReady(stream, group))) dropProbe()
        if (starting && stream.fromStart && stream.origin !== undefined) post({ type: 'origin', time: stream.origin })
        if (plans.length && plans[0]!.first < firstReadable(stream)) render()
        if (message.type === 'end' && message.confirm) confirmation = 'scan'
        analyse()
      }
    } catch (error) {
      fail(error, true)
    }
  }
  return { handle, fail }
}
