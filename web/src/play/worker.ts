/** The player's worker (play1): the page posts `open` (the viewer's file or a URL of it, the record, the canvas
 * transferred to the worker) and the controls; the worker posts `opened`, `stats` every half second, and `error`. */

import type { Player } from './player.ts'
import type { Picture, Tune } from './queue.ts'
import type { Power } from '../device.ts'

import { fileBytes, urlBytes } from './mkv.ts'
import { player } from './player.ts'

export type In =
  | { type: 'open', file?: File, url?: string, record: string, canvas?: OffscreenCanvas, power?: Power, tune?: Partial<Tune>, capture?: { from: number, to: number, label: string }, every?: number }
  | { type: 'play' } | { type: 'pause' } | { type: 'seek', ms: number } | { type: 'stats', id: number } | { type: 'close', id: number }
  | { type: 'peek', seek: number }

export type Out =
  | { type: 'progress', what: string, done: number }
  | { type: 'opened', duration: number, outputs: number, info: unknown }
  | { type: 'stats', id?: number, stats: ReturnType<Player['stats']>, settled?: Awaited<ReturnType<Player['settled']>>, perShot?: ReturnType<Player['perShot']> }
  | { type: 'closed', id: number }
  | { type: 'peeked', codes?: ArrayBuffer, picture?: { k0: number, k1: number, frame?: number, shot: number } }
  | { type: 'error', message: string }

// a captured picture's codes as they are to the rig's /out/ (driven over plain CDP, the page's posted bodies are not
// kept), one at a time
const capture = (label: string) => async (pic: Picture, codes: ArrayBuffer) => {
  const name = `${label}/${String(pic.k0).padStart(6, '0')}-${String(pic.k1).padStart(6, '0')}-${pic.kind}.rgba`
  const r = await fetch(`/out/${name}`, { method: 'POST', body: codes })
  if (!r.ok) throw new Error(`/out/${name}: ${r.status}`)
}

/** The player behind messages: `handle` takes what the page posts, `post` sends the answers. The worker serves it;
 * the rig can serve it on the page's own thread too (to show what a long task there does to a player that is not in a
 * worker). */
export const serve = (post: (m: Out, transfer?: Transferable[]) => void) => {
  let p: Player | undefined
  let timer: ReturnType<typeof setInterval> | undefined
  return async (m: In) => {
    try {
      if (m.type === 'open') {
        const bytes = m.file ? fileBytes(m.file) : await urlBytes(m.url!)
        p = await player({
          bytes, record: m.record, canvas: m.canvas, power: m.power, tune: m.tune,
          capture: m.capture && { from: m.capture.from, to: m.capture.to, take: capture(m.capture.label) },
          progress: (what, done) => post({ type: 'progress', what, done }),
        })
        post({ type: 'opened', duration: p.duration, outputs: p.timeline.shots.at(-1)!.first + p.timeline.shots.at(-1)!.outputs, info: p.stats().info })
        timer = setInterval(() => post({ type: 'stats', stats: p!.stats() }), m.every ?? 500)
      } else if (m.type === 'play') p?.play()
      else if (m.type === 'pause') p?.pause()
      else if (m.type === 'seek') p?.seek(m.ms)
      else if (m.type === 'stats') post({ type: 'stats', id: m.id, stats: p!.stats(), settled: await p!.settled(), perShot: p!.perShot() })
      else if (m.type === 'peek') {
        const got = await p!.peek(m.seek)
        post({ type: 'peeked', ...got }, got ? [got.codes] : [])
      } else if (m.type === 'close') {
        if (timer) clearInterval(timer)
        await p?.close()
        p = undefined
        post({ type: 'closed', id: m.id })
      }
    } catch (error) {
      post({ type: 'error', message: error instanceof Error ? `${error.message}\n${error.stack}` : String(error) })
    }
  }
}
