import type { Gpu } from '../device.ts'
import type { Shot } from '../record/index.ts'
import type { Clock, DisplayColour, Input, Output, Picture } from './messages.ts'
import type { Group, Window } from './window.ts'
import type { Feed, FrameReader } from '../source/decode.ts'
import type { Portable } from './decoder.ts'
import type { Claim, Retained } from './planes.ts'
import type { Checked, PlaybackShot } from './selection.ts'
import type { Decision, Deferred, Links } from './measure.ts'

import { NoAdapter, open } from '../device.ts'
import { checkCompletion } from '../completion.ts'
import { exactOf } from '../link/exact.ts'
import { tapOn, tapPower, tapStage } from '../stages.ts'
import { nativeFeed } from '../source/decode.ts'
import { compileCells } from '../source/i420.ts'
import { displaySize, largePicture, sourceSize } from '../source/size.ts'
import { decodeAhead } from './ahead.ts'
import { decoderFrom, packetReaders } from './decoder.ts'
import { measureOn, recheck } from './measure.ts'
import { videoSamples, videoTrack } from './mp4.ts'
import { paintOn } from './paint.ts'
import { coreOf, heldAtJoint, jointOf, tailOf, type Piece } from './pieces.ts'
import { independentLimit, playbackShot, selectionOf } from './selection.ts'
import { surfaceGrid, swatchOf } from './swatches.ts'
import { UnverifiedPictures } from './unverified.ts'
import { append, appendEnd, bufferedEnd, connectDisplay, displayLead, feedOf, frameOffset, intervalOf, probeReady, ready, scanEnd, timeAt, windowOf } from './window.ts'

type Painter = Awaited<ReturnType<typeof paintOn>>
type Plan = {
  first: number, start: number, end: number, standard?: Shot, checked?: Checked,
  piece?: Piece, core?: Shot, tail?: 'wait' | 'draw' | 'cut',
  autoReason: string, reason: string, independentShare?: number,
  selected?: PlaybackShot, revision?: number, pixels?: Retained, claim?: Claim, sent?: number,
  deferred?: Deferred, selectedEpoch?: number, tried?: number, lateEpoch?: number,
  /** The last frame of a whole shot that was left for lack of time or wants a closer look, and the epoch of its second
   * chance. */
  missed?: { last: number, closer?: Links, tried?: number },
  partial?: Pick<Current, 'epoch' | 'k' | 'colour' | 'offeredUntil'>,
  /** The epoch in which the display could not verify this shot's pictures. */
  unverified?: number,
}
// All pieces of a pan have one display identity. Eviction and the decoder still use the first frame of each window.
const identityOf = (plan: Plan) => plan.piece?.shot ?? plan.first
const tailStart = (p: Plan, shot: Shot, offset: number) =>
  shot.first + shot.outputs - (p.piece && p.tail !== 'draw' ? tailOf(p.piece, offset) : 0)
// A pending decision reserves the whole drawing. Once a disagreement is known, only
// in-between pictures need to stay original. A whole instant can be on either side.
const skipTail = (p: Plan, k: number) => p.tail === 'wait' || (p.tail === 'cut' && k % 5 !== 0)
// One cycle of five outputs fits in the six timing slots, leaving one for clock rounding.
const CYCLE = 5
type Current = {
  plan: Plan, epoch: number, k: number, join: boolean, colour?: DisplayColour, colourBy?: number, offeredUntil?: number,
  retryLead?: number,
  prepared?: { k: number, start: number, picture: Picture }[],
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
    const x = intervalOf(s, mid)
    if (x && x.to > time) high = mid
    else low = mid + 1
  }
  return low
}

// With two source frames per five outputs, every fifth instant lands on a source frame. Allow time
// for the next media-clock tick and the transfer to the page after the decoder has caught up.
const firstWhole = (s: Window, shot: Shot, time: number) => {
  const end = shot.first + shot.outputs
  const held = new Set(shot.moved?.held?.map((h) => h.k))
  for (let k = 5 * Math.ceil(firstDue(s, shot, time) / 5); k < end; k += 5) {
    const slot = intervalOf(s, k)
    if (slot && slot.from >= time && !held.has(k - shot.first)) return k
  }
  return end
}

// At high rates the next clock and the 80 ms retry can both exceed a small
// queue. A handoff also needs a whole drawing and five consecutive outputs.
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
  const next = first + 5, local = next - shot.first
  if (local + 5 > shot.outputs || shot.moved?.held?.some((h) => h.k >= local && h.k < local + 5)) return first
  const a = intervalOf(s, first), b = intervalOf(s, next)
  const joining = queueTime(clock, plan)
  if (!a || !b || b.from > clock.time + joining || b.from - a.from > queueTime(clock) - joining) return first
  return next
}

// Go on without a jump where reading wins the lost time back within this many seconds of film.
const PATIENCE = 6

const CHECKING = 'checking buffered pictures'
const UNVERIFIED = 'unverified pictures'
const SKIPPED = 'skipped to keep up'

// The cumulative positions 0, 2, 5, 6, 9, 11, 12, 15 hit every residue
// modulo eight. A fixed even stride can miss every reported drawing.
const SWATCH_STEPS = [2, 3, 1, 3, 2, 1, 3, 1]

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
  let offset = 0, next = 0, closed = false, scanned = false
  let clock: Clock = { type: 'clock', epoch: 0, time: 0, playing: false, rate: 1, mode: 'auto', revision: 0 }
  let analyst: Awaited<ReturnType<typeof measureOn>> | undefined
  let scanning: Gpu | undefined
  let display: Gpu | undefined
  let sampleAt = 0, samples = 0
  let ahead: ReturnType<typeof decodeAhead> | undefined
  let opening: { group: Group, controller: AbortController } | undefined
  let probed: { group: Group, reader: FrameReader } | undefined
  const dropProbe = () => {
    opening?.controller.abort()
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
  let painter: Painter | undefined
  let lastDisplay = 0
  let current: Current | undefined
  let urgent: PromiseWithResolvers<void> | undefined
  let hidden: PromiseWithResolvers<void> | undefined
  const foreground = () => hidden?.promise
  // Returning to the foreground can start a draw in the very same clock update.
  const yieldToDisplay = (): Promise<void> | undefined => {
    if (closed || clock.ended) return
    return (hidden ?? urgent)?.promise.then(yieldToDisplay)
  }
  const devices = new Set<Gpu>()
  const plans: Plan[] = []
  let changed = false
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
  const select = (p: Plan, s: Window, previous?: Plan) => {
    const { mode } = clock
    const selected = mode !== 'auto' && p.checked ? selectionOf(p.checked, frameOffset(s), mode) : undefined
    const shot = mode === 'auto' ? p.standard : selected?.shot
    p.reason = selected?.reason ?? (mode === 'original' ? 'original mode' : p.autoReason)
    let draw = shot, preceding: PlaybackShot | undefined
    if (p.piece) {
      const piece = p.piece, offset = frameOffset(s)
      p.tail = piece.final ? 'draw' : 'wait'
      draw = clock.pieces && shot ? coreOf(shot, piece, offset) : undefined
      if (!clock.pieces) p.reason = 'long-shot analysis off'
      else if (shot && !draw) p.reason = 'incomplete long-shot plan'
      p.core = draw
      if (previous?.piece?.shot === piece.shot && previous.piece.index + 1 === piece.index) {
        const joint = jointOf(previous.core, draw, piece.core[0], offset)
        previous.tail = joint.held.length ? 'cut' : 'draw'
        if (!joint.held.length) preceding = previous.selected
        if (draw) draw = heldAtJoint(draw, joint, offset)
      }
    }
    p.selected = draw && playbackShot(draw)
    if (draw && !p.selected) p.reason = 'repeated frame holds'
    if (requested(p)) p.reason = clock.ended || p.end <= clock.time ? 'already playing' : CHECKING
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
  const dispose = () => {
    closed = true
    dropProbe()
    deliver(current, true)
    hidden?.resolve()
    urgent?.resolve()
    ahead?.close()
    analyst?.pause()
    current?.source.close()
    painter?.destroy()
    for (const g of devices) g.device.destroy()
  }
  const fail = (error: unknown, final?: true) => {
    if (closed) return
    dispose()
    const reason = String(error instanceof Error ? error.message : error).split('\n')[0]!.slice(0, 240)
    post({ type: 'original', reason, ...(final && { final }) })
  }
  const device = async () => {
    const g = await open(tapPower())
    if (tapOn()) tapStage('adapter', { asked: tapPower(), info: g.info, features: g.features, timestamps: g.timestamps, limits: g.limits })
    if (closed) { g.device.destroy(); throw new Error('Closed') }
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
  const render = task(async (s) => {
    const { time, epoch, rate, mode, revision } = clock
    const base = firstReadable(s)
    let previous: Plan | undefined
    for (const p of plans) {
      const refresh = p.deferred && (p.selectedEpoch !== epoch || (p.reason === CHECKING && p.end <= time))
      const retry = p.unverified !== undefined && p.unverified !== epoch
      if (p.first < base) continue
      if (p.revision !== revision || refresh || retry || (p.piece && p.selectedEpoch !== epoch)) select(p, s, previous)
      previous = p
    }
    // Reading from the last key frame and filling a cold texture array can take seconds
    // with either decoder. Only the short display queue below can send pictures to the page.
    const lead = displayLead(rate, s.track)
    const away = clock.background || clock.ended
    const large = largePicture(displaySize(s.track.config))
    const prepare = clock.paused && large
    const next = (clock.playing || prepare) && !away && mode !== 'original'
      ? plans.find((x) => x.selected && x.sent !== epoch && x.first >= base && x.end > time && x.start < time + lead)
      : undefined
    const plan = next && (clock.playing || next.start >= time) ? next : undefined
    if (current && (current.epoch !== epoch || current.plan !== plan)) {
      const unsent = current.prepared?.[0]?.k ?? current.k
      deliver(current, true)
      const before = current.plan
      const joined = current.epoch === epoch && before.sent === epoch && before.tail === 'draw' &&
        before.piece && plan?.piece && plan.selected && before.piece.shot === plan.piece.shot &&
        before.piece.index + 1 === plan.piece.index && current.source.follow(plan.selected)
      const kept = joined && plan?.selected ? {
        plan, epoch, source: current.source, colour: current.colour,
        join: clock.joined !== identityOf(plan), k: firstDue(s, plan.selected, time),
      } : resumePan(s, current, plan, clock, base)
      if (!kept) {
        // A recheck can make an earlier pan eligible. The page keeps the
        // pictures we already sent for the later pan while we draw this one.
        if (current.epoch === epoch && plan && plan.first < current.plan.first && current.colour) {
          const { colour, offeredUntil } = current
          current.plan.partial = { epoch, k: unsent, colour, offeredUntil }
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
    if (changed) {
      changed = false
      const active = plans.flatMap((p) => {
        const { start, end, selected, piece } = p
        if (!selected) return []
        const heldOutputs = selected.moved?.held?.map((h) => h.k) ?? []
        if (piece && p.tail !== 'draw') {
          const limit = tailStart(p, selected, frameOffset(s)) - selected.first
          for (let k = limit; k < selected.outputs; k++) {
            if (skipTail(p, selected.first + k) && !heldOutputs.includes(k)) heldOutputs.push(k)
          }
          heldOutputs.sort((a, b) => a - b)
        }
        return [{ start, end, outputs: selected.outputs, heldOutputs, ...(piece && { piece: piece.index }) }]
      })
      const decisions = plans.map(({ start, end, selected, reason, independentShare, piece }) => ({
        start, end, converted: !!selected, reason,
        ...(piece && { piece: piece.index }),
        ...(independentShare !== undefined && { independentPercent: independentShare * 100 }),
      }))
      post({ type: 'plans', revision, plans: active, decisions })
    }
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
    const join = identityOf(plan)
    const tail = plan.piece ? tailStart(plan, shot, frameOffset(s)) : shot.first + shot.outputs
    const until = plan.tail === 'wait' ? tail : shot.first + shot.outputs
    await priority(async () => {
      if (!painter) {
        display = await device()
        if (closed) return
        const size = displaySize(s.track.config)
        void compileCells(display.device, sourceSize(s.track.config), size, s.track.depth).catch(() => { /* The reader tries again on demand. */ })
        painter = await paintOn(display, size, displayDecoder, !s.planes && !!decoderUrl)
        if (closed) { painter.destroy(); return }
      }
      if (clock.epoch !== epoch) return
      if (!current) {
        plan.pixels ??= plan.claim?.()
        plan.claim = undefined
        const source = await painter.begin(s, shot, plan.pixels?.pictures, !!plan.piece)
        if (!source) return
        if (closed) { source.close(); return }
        // A seek, resume or settings change exposes the original drawing even if this shot
        // was checked long ago. Prepare the textures before choosing the handoff picture.
        const partial = plan.partial?.epoch === epoch ? plan.partial : undefined
        plan.partial = undefined
        current = { plan, epoch, source, join: time > plan.start && (!plan.piece || clock.joined !== join), ...partial,
          k: Math.max(firstDue(s, shot, time), partial?.k ?? 0) }
        if (clock.epoch === epoch && (plan.start > clock.time || current.join || prepare) && !await verified(current, source.prime(current.k))) return
        if (clock.epoch === epoch && current.join && !partial) {
          current.k = preparedWhole(s, plan, shot, clock, time)
        }
      }
      if (!clock.playing || clock.epoch !== epoch) return
      // A short clip can start inside a checked pan. Give two samples a chance to agree
      // before committing to its colour. At slow speeds, cap the wait in playback time too.
      if (!current.colour && !clock.colour && clock.measuringColour) {
        current.colourBy ??= time + 0.8 * Math.min(1, rate)
        if (clock.time < current.colourBy) return
      }
      while (current.k < until && !closed && clock.epoch === epoch) {
        const k = current.k
        const slot = intervalOf(s, k)
        const target = clock.time + queueTime(clock, plan)
        const early = slot && slot.from > target
        // One cycle absorbs a slow upload without increasing the page's buffer.
        // An entry within a pan must still wait for a confirmed drawing.
        const reserve = plan.piece ? clock.joined === join : large && (clock.joined === join || (!current.join && clock.time <= plan.start))
        if (early && (!reserve || clock.recovering ||
          (current.prepared?.length ?? 0) >= CYCLE || slot.from > target + CYCLE / 60 * Math.min(1, clock.rate))) break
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
        if (!slot || slot.to <= clock.time || (k >= tail && skipTail(plan, k))) continue
        current.colour ??= clock.colour ?? matrixOf(s)
        const began = clock.time
        const read = await verified(current, current.source.draw(k, current.colour))
        if (!read) return
        const picture = read.value
        if (!picture) continue
        // The painter does not know about disputed tail holds. Clip both sides so a
        // repeated media clock cannot advance across a hold to a whole instant.
        if (k > tail && skipTail(plan, k - 1)) picture.notBefore = picture.from
        if (k + 1 >= tail && skipTail(plan, k + 1)) picture.until = picture.to
        const whole = !picture.sourceOnly && k % 5 === 0
        if (whole) {
          current.offeredUntil = picture.until
          current.retryLead = picture.until <= clock.time ? Math.min(clock.time - began, queueTime(clock, plan)) : 0
        }
        if (closed || clock.epoch !== epoch || picture.until <= clock.time) {
          picture.image.close()
          continue
        }
        const output: Picture = {
          type: 'picture', epoch, from: picture.from, to: picture.to, at: picture.at, until: picture.until,
          notBefore: picture.notBefore, image: picture.image,
          sourceOnly: picture.sourceOnly, holdEnd: picture.holdEnd,
          join: {
            shot: join, pts: whole ? timeAt(s, slot.frame) ?? null : null,
            ...(whole && picture.unmoved && { unmoved: true as const }),
            ...(!picture.sourceOnly && !current.join && slot.frame === join && { cut: plan.start }),
          },
        }
        if (early && slot.from > clock.time + queueTime(clock, plan)) {
          (current.prepared ??= []).push({ k, start: slot.from, picture: output })
        } else post(output, [picture.image])
      }
      // The page already has the tail of this shot. Use the same lookahead to prepare the next one.
      if (current.k >= until && !current.prepared?.length && plan.tail !== 'wait' && clock.epoch === epoch) {
        plan.sent = epoch
        render()
      }
    })
  }, () => {
    // A foreground draw can be queued behind a picture from an older epoch.
    // Release the scanner only after the render task drains pending clocks.
    urgent?.resolve()
    urgent = undefined
  })
  const finishScan = async () => {
    // Device and pipeline setup may have finished after the video ended.
    // A replay still needs the first group, including the choice of reader.
    scanned = next > 0
    ahead?.close()
    ahead = undefined
    await analyst?.destroy()
    analyst = undefined
    retire(scanning)
    scanning = undefined
    if (!scanned && stream) {
      stream.planes = undefined
      displayDecoder = undefined
    }
  }
  // A setting change can make an earlier refusal eligible. Run its remaining checks
  // between scan groups, never alongside another shot's linking or output checks.
  const checkBuffered = async (s: Window) => {
    const { epoch } = clock
    const valid = (p: Plan) => !closed && !clock.ended && !hidden && epoch === clock.epoch &&
      p.first >= firstReadable(s) && !!requested(p)
    const pending = plans.filter((p) => p.tried !== epoch && p.end > clock.time && valid(p))
    if (!pending.length) return
    const g = scanning ?? await device()
    try {
      const exact = !!scanning || (await exactOf(g)).exact
      for (const p of pending) {
        if (!valid(p)) continue
        p.tried = epoch
        const current = () => valid(p) && p.end > clock.time && (!clock.playing || p.start > clock.time || p.end - clock.time >= 1)
        const checked = exact && current()
          ? await recheck(g, s, p.deferred!, current, yieldToDisplay, !s.planes && !!decoderUrl, () => clock.playing)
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
      Object.assign(p, { standard: d.shot, checked: d.checked, autoReason: d.reason, independentShare: d.independentShare, deferred: d.deferred })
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
    plans.push({ first: group.first, start: plans.at(-1)?.end ?? s.groups[0]!.times[0]!, end: landing.times[0]!, autoReason: SKIPPED, reason: SKIPPED })
    render()
    next = landing.first
    return landing
  }
  const analyse = task(async (s) => {
    if (hidden) return
    if (scanned) return checkBuffered(s)
    if (clock.ended) {
      // Playback can end before the first probe finishes, even with every
      // packet buffered. A replay can still start that scan.
      if (analyst) await finishScan()
      return
    }
    if (!analyst) {
      const initial = s.groups.find((g, i) => i > 0 || g.samples[0]!.n === g.first)
      if (!initial && s.complete) throw new Error('No complete video group was available.')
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
      if (canTryNative && !preferred && !probeReady(s, initial)) return
      // An interrupted probe says nothing about support. The next foreground
      // pass tries again on the group that is still in the window.
      const checkNative = async () => {
        const { feed, base } = feedOf(s, initial.first, initial.last, !large)!
        const controller = new AbortController()
        const { signal } = controller
        opening = { group: initial, controller }
        try {
          const checked = await nativeFeed(feed, initial.first - base, signal, large ? undefined : {
            simd: !!decoderUrl, gate: yieldToDisplay,
            keep: (reader) => {
              if (signal.aborted || closed || hidden || clock.ended || !s.groups.includes(initial)) reader.close()
              else probed = { group: initial, reader }
            },
          })
          if (!signal.aborted) return !!checked
        } catch (error) {
          if (!signal.aborted) throw error
        } finally { opening = undefined }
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
        s.planes = packetReaders(d.module, d.description, d.hevc, d.depth)
        if (spawn) {
          ahead = decodeAhead(s, () => spawn(d), navigator.hardwareConcurrency >= 6 ? 2 : 1)
          if (large) displayDecoder = () => spawn(d)
          ahead.advance(next)
        }
      }
      try {
        scanning = await device()
      } catch (error) {
        // Starting the original video can briefly leave the browser without
        // an adapter. Only the initial scan has no GPU state to invalidate.
        if (!(error instanceof NoAdapter)) throw error
        await foreground()
        if (closed) return
        if (clock.ended) return finishScan()
        scanning = await device()
      }
      if (closed) return
      if (clock.ended) return finishScan()
      // Only the scout sizes its submission queue by the completion probe.
      await checkCompletion(scanning.device)
      if (closed) return
      if (clock.ended) return finishScan()
      analyst = await measureOn(scanning, s, {
        // Hosts that supply no WASM decoder can keep a JavaScript-only worker policy.
        simd: !portable && !!decoderUrl,
        probe: takeProbe,
        active: () => !closed && !clock.ended,
        head: () => clock,
        yield: yieldToDisplay,
        sample: (time, bytes) => {
          if (closed || clock.colour || clock.sampleColour === false || time < sampleAt || time < clock.time + 0.1) return
          // Cover the initial three seconds of preparation and the colour
          // wait. At high speeds the browser can skip several source frames.
          const frames = SWATCH_STEPS[samples % SWATCH_STEPS.length]! + (samples < 48 ? 0 : 8)
          samples++
          sampleAt = time + (frames - 0.5) / 24
          const sample = swatchOf(time, bytes, s.track.depth ?? 8, sourceSize(s.track.config))
          if (sample) post({ ...sample, matrix: matrixOf(s) }, [sample.codes.buffer])
        },
        decision: (d) => {
          const start = timeAt(s, d.first), last = timeAt(s, d.last)
          if (closed || start === undefined || last === undefined) return
          const end = timeAt(s, d.last + 1) ?? last + s.steps[0]!
          const shot = d.piece && d.shot ? coreOf(d.shot, d.piece, frameOffset(s)) : d.shot
          const heldOutputs = shot?.moved?.held?.map((h) => h.k) ?? []
          post({
            type: 'shot', start, end, converted: !!shot, reason: d.shot && !shot ? 'incomplete long-shot plan' : d.reason,
            outputs: shot?.outputs ?? 0, held: heldOutputs.length, heldOutputs,
            ...(d.piece && { piece: { index: d.piece.index, final: d.piece.final, shotStart: d.piece.shotStart } }),
          })
          const plan: Plan = {
            first: d.piece?.frames[0] ?? d.first, piece: d.piece, standard: d.shot, checked: d.checked, start, end,
            autoReason: d.reason, reason: d.reason, independentShare: d.independentShare, deferred: d.deferred,
          }
          if ((d.late || d.closer) && !plan.piece) plan.missed = { last: d.last, closer: d.closer }
          keep(plan, s, d)
          plans.push(plan)
          render()
        },
      })
      if (!closed && !clock.ended) post({ type: 'ready', decoder: s.planes ? 'wasm' : 'webcodecs' })
    }
    while (!closed && !hidden && !clock.ended) {
      if (independentLimit(clock.mode) !== undefined) {
        await checkBuffered(s)
        if (closed || hidden || clock.ended) break
      }
      if (await secondChance(s)) continue
      const group = following(s)
      if (!group || !ready(s, group)) {
        // The search from picture to picture costs a few times as much, so it takes only time that nothing else needs.
        if (await secondChance(s, true)) continue
        break
      }
      ahead?.advance(next, analyst.loans)
      const end = scanEnd(s, group)
      await analyst.scan(group, ahead?.forGroup(group), end)
      next = end + 1
    }
    // A pause or a jump back can still give a shot its time, for as long as its packets are there.
    const waiting = () => plans.some((p) => p.missed && p.first >= firstReadable(s))
    const through = s.complete && next === s.next
    if (!closed && (clock.ended || (through && !waiting()))) await finishScan()
    else if (!closed && !hidden) {
      ahead?.advance(next, analyst.loans)
      if (clock.paused || through) {
        analyst.trimSpare()
        ahead?.rest(analyst.loans)
      }
    }
  })
  const handle = (message: Input) => {
    if (message.type === 'surface') {
      const { frame, time } = message
      if (closed) { frame.close(); return }
      void surfaceGrid(scanning?.device ?? display?.device, frame).then((grid) => {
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
        stream = windowOf(videoTrack(message.init), message.from, message.zero)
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
        const pausing = !!analyst && !!message.paused && !clock.paused
        clock = message
        if (clock.background || clock.ended) dropProbe()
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
        const group = opening?.group ?? probed?.group
        if (group && !stream.groups.includes(group)) dropProbe()
        if (starting && stream.fromStart && stream.origin !== undefined) post({ type: 'origin', time: stream.origin })
        if (plans.length && plans[0]!.first < firstReadable(stream)) render()
        analyse()
      }
    } catch (error) {
      fail(error, true)
    }
  }
  return { handle, fail }
}
