import type { Gpu } from '../device.ts'
import type { FrameSource } from '../source/index.ts'
import type { Window } from './window.ts'
import type { Pictures } from './planes.ts'
import type { DisplayColour } from './messages.ts'
import type { PlaybackShot } from './selection.ts'

import { onSubmittedWorkDone } from '@banou/ponyfill/webgpu'
import { largePicture, REFERENCE, type Size } from '../source/size.ts'
import { nearest, timeOf } from '../record/timeline.ts'
import { FAR, keptOf, planOf, shotOf, sourcePlan } from '../render/host.ts'
import { directDrawer, engine } from '../render/index.ts'
import { units16 } from '../source/host.ts'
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

/** Draw checked poses and unmodified source drawings without touching the video's clock or audio. */
export const paintOn = async (g: Gpu, size: Size = REFERENCE, spawn?: () => Worker, simd = false) => {
  const large = largePicture(size)
  const surfaces = Array.from({ length: large ? 2 : 1 }, () => new OffscreenCanvas(size.width, size.height))
  const [drawers, e] = await Promise.all([
    Promise.all(surfaces.map((surface) => directDrawer(g, surface, size))),
    engine(g, 'i420', units16(), 2, size),
  ])
  // No other stage of live playback draws from cells, so the first draw is also the first run of these pipelines.
  let cold = true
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
    let base = data.base, shift = 0
    const first = origin + frameOffset(s)
    // Private display plans need only the frame numbers of unused border candidates.
    const displayShot = (part: PlaybackShot) => ({ ...shotOf(part, 'own', size), readingsOnly: true })
    let m = displayShot(shot)
    let held = new Set(shot.moved.held?.map((h) => h.k))
    let sourceHolds = shot.sourceHolds
    const read = await frameSource(g, data.feed, {
      native: true, luma: false, simd,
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
    type Rendered = { unmoved: boolean } | { error: unknown }
    let pending: { k: number, colour: DisplayColour, slot: number, ready: Promise<Rendered> } | undefined
    // The texture ring keeps its original numbering. Only the track and the compressed
    // window change origin. Adjacent cores share enough verified pictures for the full lookback.
    const follow = (next: PlaybackShot) => {
      const [a, end] = next.frames
      if (!pieces || pixels || read !== src || !read.slide || !next.moved ||
        next.first !== shot.first + shot.outputs || a <= shot.frames[0] || a > origin + through) return false
      const more = feedOf(s, a, end, true)
      if (!more) return false
      read.slide(more.feed, more.base - base)
      base = more.base
      shift = a - origin
      shot = next
      m = displayShot(next)
      held = new Set(next.moved.held?.map((h) => h.k))
      sourceHolds = next.sourceHolds
      prepared = -1
      return true
    }
    const resume = (selection: PlaybackShot) => {
      if (read !== src || selection.moved?.tracks !== m.tracks || selection.first !== shot.first ||
        selection.outputs !== shot.outputs) return
      shot = selection
      pending = undefined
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
      const result = await read.range(start + next.first, start + next.last, mode)
      if (result.verdict !== 'frames') throw new UnverifiedPictures('The player could not verify the pictures needed for this shot.')
      through = shift + next.last
    }
    const render = async (plan: ReturnType<typeof planOf>, colour: DisplayColour, slot = 0) => {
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
      drawers[slot]!.encode(encoder, out, colour)
      g.device.queue.submit([encoder.finish()])
      await onSubmittedWorkDone(g.device.queue)
      cold = false
      if (g.uncaptured.length) throw new Error(g.uncaptured[0])
      // Only the direct path without motion or border passes shows the prepared drawing itself.
      return !out.compute
    }
    const at = (k: number) => timeOf(k, [2, 5]) - (first + shift)
    const planAt = (k: number) => {
      const next = k + 1 < shot.first + shot.outputs ? nearest(at(k + 1), m.count) : m.count
      return planOf(m, at(k), false, next)
    }
    const issue = (k: number, n: number, copy: boolean, colour: DisplayColour, slot: number): Promise<Rendered> => {
      const plan = copy ? sourcePlan(n, size) : planAt(k)
      return render(plan, colour, slot).then((unmoved) => ({ unmoved }), (error: unknown) => ({ error }))
    }
    const prepareNext = async (k: number, colour: DisplayColour, slot: number) => {
      const next = displayInterval(s, k, shot.first, shot.outputs, held, sourceHolds, shot)
      const n = nearest(at(k), m.count)
      if (!next || next.frame !== n + origin + shift) return
      const input = requiredRange(n, m.count, through - shift)
      if (input) {
        // All reads of the oldest texture are already submitted. Overwrite it on
        // that same queue only if the next drawing needs no wait for decoding.
        if (input.first !== input.last || !read.buffered?.(origin + shift - base + input.first)) return
        await supply(n, true)
        if (read !== src) return
      }
      pending = { k, colour, slot, ready: issue(k, n, next.sourceOnly, colour, slot) }
    }
    const prime = async (k: number) => {
      if (read !== src || k < shot.first || k >= shot.first + shot.outputs) return
      const n = nearest(at(k), m.count)
      await supply(n, false)
      if (!cold || read !== src) return
      // A pan can start one output before a whole drawing. The whole instant
      // skips the motion kernels, so warm a fractional pose of this same drawing.
      const warm = Number.isInteger(at(k)) && k + 1 < shot.first + shot.outputs &&
        nearest(at(k + 1), m.count) === n ? k + 1 : k
      await render(planAt(warm), 'bt709')
    }
    const draw = async (k: number, colour: DisplayColour = 'bt709') => {
      if (read !== src || k <= previous || k < shot.first || k >= shot.first + shot.outputs) return
      previous = k
      const interval = displayInterval(s, k, shot.first, shot.outputs, held, sourceHolds, shot)
      const n = nearest(at(k), m.count)
      if (!interval || interval.frame !== n + origin + shift) return
      await supply(n, true)
      if (read !== src) return
      const cached = pending?.k === k && pending.colour === colour ? pending : undefined
      pending = undefined
      const slot = cached?.slot ?? 0
      const ready = cached?.ready ?? issue(k, n, interval.sourceOnly, colour, slot)
      // Use a second canvas while the first completes. Only a matching draw can transfer it.
      if (large && !pieces && k + 1 < shot.first + shot.outputs) await prepareNext(k + 1, colour, 1 - slot)
      const result = await ready
      if ('error' in result) throw result.error
      if (read !== src) return
      return { ...interval, unmoved: result.unmoved, image: surfaces[slot]!.transferToImageBitmap() }
    }
    return { prime, draw, resume, follow, close: () => { if (read === src) close() } }
  }
  return {
    begin,
    destroy: () => {
      close()
      for (const d of drawers) d.destroy()
      e.destroy()
    },
  }
}
