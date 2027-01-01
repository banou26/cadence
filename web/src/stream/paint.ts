import type { Gpu } from '../device.ts'
import type { FrameSource } from '../source/index.ts'
import type { Window } from './window.ts'
import type { Pictures } from './planes.ts'
import type { DisplayColour } from './messages.ts'
import type { PlaybackShot } from './selection.ts'
import type { MotionBlur } from '../render/host.ts'
import type { Smear } from '../render/index.ts'

import { onSubmittedWorkDone } from '@banou/ponyfill/webgpu'
import { largePicture, REFERENCE, type Size } from '../source/size.ts'
import { nearest, onDrawing, STEP, timeOf } from '../record/timeline.ts'
import { BLUR_MODES, FAR, keptOf, planOf, shotOf, smearOf, sourcePlan } from '../render/host.ts'
import { compileSmear, directDrawer, displayEngine } from '../render/index.ts'
import { untilAbort } from '../source/decode.ts'
import { frameSource } from '../source/index.ts'
import { displayReader } from './ahead.ts'
import { UnverifiedPictures } from './unverified.ts'
import { displayInterval, feedOf, frameOffset } from './window.ts'

/** Monotone renderer reads. No future read can evict any of the current output's suppliers. */
export const requiredRange = (n: number, count: number, through: number) => {
  const last = Math.min(count - 1, n + FAR)
  if (through >= last) return
  // Filling every free slot would leave eight frames to upload at the next refill.
  return { first: Math.max(through + 1, n - FAR), last }
}

/** The first source frame whose entire lookback can still be supplied without decoding backwards.
 * After a jump the final contiguous run can be shorter than the texture array. */
export const firstReusable = (store: Int32Array, through: number) => {
  let first = through + 1
  while (first > 0 && store[(first - 1) % store.length] === first - 1) first--
  return first === 0 ? 0 : first + FAR
}

/** Draw checked poses and unmodified source drawings without touching the video's clock or audio. `fast` is for 120 pictures a
 * second: a card shared with other work can take longer to answer than a picture lasts, so the five of a drawing go to it at once. */
export const paintOn = async (g: Gpu, size: Size = REFERENCE, spawn?: () => Worker, simd = false, fast = false,
  signal?: AbortSignal, drawing: (warming?: boolean) => boolean = () => true) => {
  signal?.throwIfAborted()
  const shutdown = new AbortController()
  const large = largePicture(size)
  const surfaces = Array.from({ length: fast ? 5 : large ? 2 : 1 }, () => new OffscreenCanvas(size.width, size.height))
  const check = () => { signal?.throwIfAborted(); shutdown.signal.throwIfAborted() }
  const views = surfaces.map(surface => directDrawer(g, surface, size, check))
  const history = displayEngine(g, size, check)
  const opening = Promise.all([Promise.all(views), history])
  const [drawers, e] = await (signal ? untilAbort(signal)(opening) : opening).catch((error: unknown) => {
    // Release display priority immediately, even if one of the other compilers stalls.
    shutdown.abort()
    for (const part of [...views, history]) void part.then(value => value.destroy(), () => {})
    throw error
  })
  // No other stage of live playback draws from cells, so the first draw is also the first run of these pipelines.
  let cold = true
  let blurPass: Smear['by'] | undefined
  let src: FrameSource | undefined
  const close = () => {
    src?.close()
    src = undefined
  }
  const begin = async (s: Window, shot: PlaybackShot, pixels?: Pictures, pieces = false) => {
    close()
    e.forget()
    const [origin, b] = shot.frames
    const data = feedOf(s, origin, b, pieces)
    if (!data || !shot.moved) return
    const fallback = data.feed.planes
    const decode = (last: number) => spawn && !pieces && fallback ? displayReader(spawn, data.base, data.samples, last, fallback) : fallback
    data.feed.planes = pixels ? pixels(data.base, decode) : decode(b)
    let base = data.base, units = data.feed.units, shift = 0
    const first = origin + frameOffset(s)
    // Private display plans need only the frame numbers of unused border candidates.
    const displayShot = (part: PlaybackShot) => ({ ...shotOf(part, 'own', size), readingsOnly: true })
    let m = displayShot(shot)
    let held = new Set(shot.moved.held?.map((h) => h.k))
    let sourceHolds = shot.sourceHolds
    let sampling: ((n: number, bytes: Uint8Array) => (() => void) | undefined) | undefined
    const offers: (() => void)[] = []
    const read = await frameSource(g, data.feed, {
      native: true, luma: false, simd, signal: shutdown.signal,
      into: (n, bytes) => {
        const offer = sampling?.(n + base, bytes)
        if (offer) offers.push(offer)
      },
      display: {
        ...size,
        put: (n, kind, write) => {
          if (!kind.native || (kind.depth ?? 8) !== (s.track.depth ?? 8)) throw new Error('The renderer did not receive matching native colour.')
          e.putCells(n + base - origin, write)
        },
      },
    })
    src = read
    let through = -1, prepared = -1, previous = -1
    type Rendered = { unmoved: boolean, blurred: boolean } | { error: unknown }
    // The next outputs in order, already with the card, each on a canvas of its own.
    let pending: { k: number, colour: DisplayColour, copy: boolean, blurred: boolean, ready: Promise<Rendered> }[] = []
    // The texture ring keeps its original numbering. Only the track and the compressed
    // window change origin. Adjacent cores share enough verified pictures for the full lookback.
    let firstSlot: number | undefined
    const follow = (next: PlaybackShot) => {
      const [a, end] = next.frames
      if (!pieces || pixels || read !== src || !read.slide || !next.moved || a <= shot.frames[0] || a > origin + through) return false
      const last = Math.floor(timeOf(shot.first + shot.outputs - 1, shot.step) + 0.5)
      if (Math.floor(timeOf(next.first, next.step) + 0.5) !== last + 1) return false
      const more = feedOf(s, a, end, true)
      if (!more) return false
      // Dropping leading HEVC pictures changes the packet order within
      // a group. Only slide at a key in the previous decode order.
      const removed = more.base - base
      if (!units[removed]?.key) return false
      read.slide(more.feed, removed)
      units = more.feed.units
      base = more.base
      shift = a - origin
      shot = next
      m = displayShot(next)
      held = new Set(next.moved.held?.map((h) => h.k))
      sourceHolds = next.sourceHolds
      firstSlot = undefined
      pending = []
      previous = prepared = -1
      return true
    }
    /** Go on from any output. `fewer`: 60 pictures a second follow on 120, so every second one with the card is still due. They
     * have to be used, since the last can have replaced a drawing that the first needs. From 40 to 30 the one there is late. */
    const resume = (selection: PlaybackShot, fewer = false) => {
      if (read !== src || selection.moved?.tracks !== m.tracks) return
      if (!fewer) {
        if (selection.first !== shot.first || selection.outputs !== shot.outputs ||
          timeOf(1, selection.step) !== timeOf(1, shot.step)) return
      }
      // A coarser grid can restart at a smaller global output number.
      firstSlot = undefined
      pending = fewer && fast ? pending.filter(({ k, blurred }) => k % 2 === 0 && !blurred).map((p) => ({ ...p, k: p.k / 2 })) : []
      shot = selection
      held = new Set(selection.moved.held?.map((h) => h.k))
      sourceHolds = selection.sourceHolds
      previous = prepared = -1
      return Math.max(0, firstReusable(e.inStore, through) - shift)
    }
    const supply = async (n: number, drawing: boolean) => {
      const next = requiredRange(n, m.count, through - shift)
      if (!next) return
      const mode = drawing && next.first === next.last ? 'draw' : 'card'
      const start = origin + shift - base
      try {
        const result = await read.range(start + next.first, start + next.last, mode)
        if (result.verdict !== 'frames') throw new UnverifiedPictures('The player could not verify the pictures needed for this shot.')
        through = shift + next.last
        // Let the page measure colour while the renderer prepares its first picture.
        if (read === src) for (const offer of offers) offer()
      } finally { offers.length = 0 }
    }
    // Five outputs in a row have five canvases, and an output of 120 a second has the same one as output of 60.
    const slotOf = (k: number) => (fast ? k * (shot.step ?? STEP)[0] : k - (firstSlot ??= k)) % surfaces.length
    const render = async (plan: ReturnType<typeof planOf>, colour: DisplayColour, slot = 0, smear?: Smear) => {
      const { n } = plan
      const prep = prepared === n ? undefined : e.prepare(n, shift, keptOf(m, n))
      const out = e.outputDirect(plan, m.tau, shift)
      const encoder = g.device.createCommandEncoder()
      if (prep || out.job) {
        const pass = encoder.beginComputePass()
        for (const job of [prep, out.job]) {
          if (job) (typeof job === 'function' ? job : job[0])(pass)
        }
        pass.end()
      }
      prepared = n
      drawers[slot]!.encode(encoder, out, colour, smear)
      g.device.queue.submit([encoder.finish()])
      await onSubmittedWorkDone(g.device.queue)
      cold = false
      if (g.uncaptured.length) throw new Error(g.uncaptured[0])
      // Only the direct path without motion or border passes shows the prepared drawing itself.
      return !out.compute
    }
    const at = (k: number) => timeOf(k, shot.step) - (first + shift)
    // Blur only along movements with at least one checked in-between picture.
    const known = (n: number) => {
      const [p, q] = shot.step ?? STEP
      const start = n + first + shift
      if (shot.previousStep === start || shot.nextStep === start) return true
      const end = Math.min(shot.pendingTail ?? shot.first + shot.outputs, Math.ceil((start + 1) * q / p))
      for (let k = Math.max(shot.first, Math.floor(start * q / p) + 1); k < end; k++) {
        if (!held.has(k - shot.first)) return true
      }
      return false
    }
    // A copy has a smear too where the way is known, or the sharpness would flicker.
    const current = () => read === src && drawing()
    const smearAt = async (k: number, blur: MotionBlur): Promise<Smear | undefined> => {
      const { open } = BLUR_MODES[blur]
      if (!open || (onDrawing(k, shot.step) && held.has(k - shot.first))) return
      const t = at(k), sure = [t - open / 2, t + open / 2].every((end) => known(Math.floor(end)))
      const way = sure ? smearOf(m, t, blur) : undefined
      if (way && !blurPass) {
        const make = await compileSmear(g)
        if (!current()) return
        blurPass ??= make(size, e.prepared)
      }
      return way && blurPass && { ...way, by: blurPass }
    }
    const planAt = (k: number) => {
      const next = k + 1 < shot.first + shot.outputs ? nearest(at(k + 1), m.count) : m.count
      return planOf(m, at(k), false, next)
    }
    const issue = (k: number, n: number, copy: boolean, colour: DisplayColour, smear?: Smear): Promise<Rendered> => {
      const plan = copy ? sourcePlan(n, size) : planAt(k)
      return render(plan, colour, slotOf(k), smear).then((unmoved) => ({ unmoved, blurred: !!smear }), (error: unknown) => ({ error }))
    }
    const prepareNext = async (k: number, colour: DisplayColour, blur: MotionBlur) => {
      // Never delay a ready canvas for the first blur compilation or speculate across an undecided join.
      if (blur !== 'off' && (!blurPass || (pieces && k + 6 >= shot.first + shot.outputs))) return false
      const next = displayInterval(s, k, shot.first, shot.outputs, held, sourceHolds, shot)
      const n = nearest(at(k), m.count)
      if (!next || next.frame !== n + origin + shift) return false
      const input = requiredRange(n, m.count, through - shift)
      if (input) {
        // A large display has no spare layer. A new grid or a sharp entry can need
        // the original pose again while a blurred canvas is still waiting.
        if (large && (blur !== 'off' || pending.some((p) => p.blurred))) return false
        // All reads of the oldest texture are already submitted. Overwrite it on
        // that same queue only if the next drawing needs no wait for decoding.
        if (input.first !== input.last || !read.buffered?.(origin + shift - base + input.first)) return false
        await supply(n, true)
        if (!current()) return false
      }
      const smear = blur === 'off' ? undefined : await smearAt(k, blur)
      if (!current()) return false
      pending.push({ k, colour, copy: next.sourceOnly, blurred: !!smear, ready: issue(k, n, next.sourceOnly, colour, smear) })
      return true
    }
    const prime = async (k: number, sample?: typeof sampling) => {
      if (read !== src || !drawing(true) || k < shot.first || k >= shot.first + shot.outputs) return
      const n = nearest(at(k), m.count)
      sampling = sample
      await supply(n, false)
      if (!cold || read !== src || !drawing(true)) return
      // A whole instant can skip the motion kernels. At the lower rates
      // the next output may already belong to the next drawing.
      const t = at(k)
      const next = k + 1 < shot.first + shot.outputs && nearest(at(k + 1), m.count) === n
      const warm = !Number.isInteger(t) ? planAt(k) : next ? planAt(k + 1) : planOf(m, t + 0.4, false, n + 1)
      await render(warm, 'bt709')
    }
    // A picture drawn ahead keeps the motion blur mode that it was drawn with.
    const draw = async (k: number, colour: DisplayColour = 'bt709', blur: MotionBlur = 'off') => {
      if (!current() || k <= previous || k < shot.first || k >= shot.first + shot.outputs) return
      previous = k
      const interval = displayInterval(s, k, shot.first, shot.outputs, held, sourceHolds, shot)
      const n = nearest(at(k), m.count)
      if (!interval || interval.frame !== n + origin + shift) return
      await supply(n, true)
      if (!current()) return
      // A late output can be left out. What follows it stays of use.
      while (pending[0] && pending[0].k < k) pending.shift()
      if (pending[0]?.k !== k || pending[0].colour !== colour) pending = []
      const offered = pending.shift()
      const cached = offered && offered.copy === interval.sourceOnly &&
        !(offered.blurred && blur === 'off' && onDrawing(k, shot.step)) ? offered : undefined
      const smear = cached || blur === 'off' ? undefined : await smearAt(k, blur)
      if (!current()) return
      const ready = cached?.ready ?? issue(k, n, interval.sourceOnly, colour, smear)
      // Use the other canvases while the first completes. Only a matching draw can transfer them.
      const ahead = fast || (large && !pieces) ? Math.min(shot.first + shot.outputs, k + surfaces.length) : 0
      for (let next = k + 1 + pending.length; next < ahead && await prepareNext(next, colour, blur);) next++
      const result = await ready
      if ('error' in result) throw result.error
      if (!current()) return
      return { ...interval, unmoved: result.unmoved, blurred: result.blurred, image: surfaces[slotOf(k)]!.transferToImageBitmap() }
    }
    return { prime, draw, resume, follow, close: () => { if (read === src) close() } }
  }
  return {
    begin,
    destroy: () => {
      shutdown.abort()
      close()
      for (const d of drawers) d.destroy()
      blurPass?.destroy()
      e.destroy()
    },
  }
}
