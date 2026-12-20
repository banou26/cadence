import type { Gpu } from '../device.ts'
import type { FrameSource } from '../source/index.ts'
import type { Window } from './window.ts'
import type { Pictures } from './planes.ts'
import type { DisplayColour } from './messages.ts'
import type { PlaybackShot } from './selection.ts'

import { gpuWait } from '../completion.ts'
import { H, W } from '../host.ts'
import { nearest, timeOf } from '../record/timeline.ts'
import { FAR, planOf, shotOf, sourcePlan } from '../render/host.ts'
import { directDrawer, engine, LAYERS } from '../render/index.ts'
import { units16 } from '../source/host.ts'
import { frameSource } from '../source/index.ts'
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
  while (first > 0 && store[(first - 1) % LAYERS] === first - 1) first--
  return first === 0 ? 0 : first + FAR
}

/** Draw checked poses and unmodified source drawings without touching the video's clock or audio. */
export const paintOn = async (g: Gpu) => {
  const surface = new OffscreenCanvas(W, H)
  const [d, e] = await Promise.all([directDrawer(g, surface), engine(g, 'reference', units16(), 2)])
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
    if (pixels) data.feed.planes = pixels(data.base)
    let base = data.base, shift = 0
    const first = origin + frameOffset(s)
    let m = shotOf(shot, 'own')
    let held = new Set(shot.moved.held?.map((h) => h.k))
    let sourceHolds = shot.sourceHolds
    const read = await frameSource(g, data.feed, {
      native: true, luma: false,
      onCard: (n, rgb, kind) => {
        // The decoder's output kind is the same for every shot of a run, so a mismatch ends the run.
        if (!kind.native || (kind.depth ?? 8) !== (s.track.depth ?? 8)) throw new Error('The renderer did not receive matching native colour.')
        e.putFromCard(n + base - origin, rgb)
      },
    })
    src = read
    let through = -1, prepared = -1, previous = -1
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
      m = shotOf(next, 'own')
      held = new Set(next.moved.held?.map((h) => h.k))
      sourceHolds = next.sourceHolds
      prepared = -1
      return true
    }
    const resume = (selection: PlaybackShot) => {
      if (read !== src || selection.moved?.tracks !== m.tracks || selection.first !== shot.first ||
        selection.outputs !== shot.outputs) return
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
      const result = await read.range(start + next.first, start + next.last, mode)
      if (result.verdict !== 'frames') throw new UnverifiedPictures('The player could not verify the pictures needed for this shot.')
      through = shift + next.last
    }
    const prime = async (k: number) => {
      if (read !== src || k < shot.first || k >= shot.first + shot.outputs) return
      await supply(nearest(timeOf(k, [2, 5]) - (first + shift), m.count), false)
    }
    const draw = async (k: number, colour: DisplayColour = 'bt709') => {
      if (read !== src || k <= previous || k < shot.first || k >= shot.first + shot.outputs) return
      previous = k
      const interval = displayInterval(s, k, shot.first, shot.outputs, held, sourceHolds, shot)
      const t = timeOf(k, [2, 5]) - (first + shift)
      const n = nearest(t, m.count)
      if (!interval || interval.frame !== n + origin + shift) return
      await supply(n, true)
      if (read !== src) return
      const plan = interval.sourceOnly ? sourcePlan(n) : planOf(m, t)
      const prep = prepared === n ? undefined : e.prepare(n, shift)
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
      d.encode(encoder, out, colour)
      g.device.queue.submit([encoder.finish()])
      await gpuWait(g.device, g.device.queue.onSubmittedWorkDone())
      if (read !== src) return
      if (g.uncaptured.length) throw new Error(g.uncaptured[0])
      return { ...interval, image: surface.transferToImageBitmap() }
    }
    return { prime, draw, resume, follow, close: () => { if (read === src) close() } }
  }
  return {
    begin,
    destroy: () => {
      close()
      d.destroy()
      e.destroy()
    },
  }
}
