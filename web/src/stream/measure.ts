import type { Gpu } from '../device.ts'
import type { Feed } from '../source/decode.ts'
import type { Shot } from '../record/index.ts'
import type { Verdict } from '../analyse/cuts-gpu.ts'
import type { Group, Window } from './window.ts'
import type { Retained } from './planes.ts'

import { AHEAD, cutScan } from '../analyse/cuts-gpu.ts'
import { measuredEntry } from '../analyse/measured.ts'
import { shadowOn, timingFor } from '../analyse/shadow.ts'
import { LONGEST } from '../host.ts'
import { exactOf } from '../link/exact.ts'
import { pacer } from '../pace.ts'
import { outputsIn } from '../record/index.ts'
import { instantsOf } from '../record/timeline.ts'
import { scout } from '../scout/index.ts'
import { I420_BYTES } from '../source/decode.ts'
import { frameSource } from '../source/index.ts'
import { planeWindow } from './planes.ts'
import { selectShot } from './selection.ts'
import { feedOf, frameOffset, timeAt } from './window.ts'

export type Decision = {
  first: number, last: number, reason: string, shot?: Shot, checked?: Shot
  take?: () => Retained | undefined
}
type Hooks = {
  active: () => boolean,
  due: (start: number) => boolean,
  yield: () => Promise<void> | undefined,
  sample?: (pts: number, bytes: Uint8Array) => void,
  decision: (result: Decision) => void,
}

/** Scan closed decode groups in order. A shot can cross any number of appends. Only the cut detector or
 * the true end of the input can close it. Long shots can read the compressed window again. */
export const measureOn = async (g: Gpu, stream: Window, hooks: Hooks) => {
  const checked = await exactOf(g)
  if (!checked.exact) throw new Error(checked.why ?? 'The motion arithmetic check failed.')
  const find = await cutScan(g, false, hooks.yield)
  const sc = await scout(g, pacer(12, 'refine'), hooks.yield).catch((error: unknown) => { find.destroy(); throw error })
  const readers = stream.planes ? 2 : 1
  const saved = planeWindow(I420_BYTES * (stream.track.depth === 10 ? 2 : 1), readers * 640 * 1024 * 1024, readers * 120)
  const timing = timingFor()
  let next = -1
  let tooLong = false
  let frames: GPUBuffer[] = []
  const release = () => {
    for (const frame of frames) frame.destroy()
    frames = []
    tooLong = false
  }
  const judge = async ({ frames: [a, b], whole }: NonNullable<Verdict['finished']>): Promise<Decision> => {
    const original = (reason: string) => ({ first: a, last: b, reason })
    if (!whole) return original('partial shot')
    if (tooLong || frames.length !== b - a + 1) return original('long shot')
    const start = timeAt(stream, a)
    const source = feedOf(stream, a, b)
    if (start === undefined || !source) return original('outside the buffer')
    // A single-pan clip can be playing before the worker sees any frames. After a real end there
    // is no next shot to delay. Only finish the check if at least one second of the pan remains.
    const final = stream.complete && b === stream.next - 1
    const deadline = final ? Math.max(start, timeAt(stream, b)! - 1) : start
    const wanted = () => hooks.active() && hooks.due(deadline)
    if (!wanted()) return original('already playing')
    const s = await sc.run(frames, undefined, { seeds: true, keep: true, deferStill: true })
    release()
    if (!wanted() || s.verdict !== 'goes on' || !s.pairs || !s.noise || !s.stride) {
      for (const cell of s.cells ?? []) cell?.destroy()
      return original(wanted() ? s.verdict : 'already playing')
    }
    const feed = saved.source(source.feed, source.base, a, b)
    const sh = await shadowOn(g, feed, hooks.yield, { native: true, local: true, timing }).catch((error: unknown) => {
      for (const cell of s.cells ?? []) cell?.destroy()
      throw error
    })
    try {
      const step: [number, number] = [2, 5]
      const offset = frameOffset(stream)
      const span = { frames: [a, b] as [number, number], ...outputsIn(a + offset, b + offset, stream.next + offset, step) }
      const instants = instantsOf(a + offset, span.first, span.outputs, step)
      // The scout's frames are gone. At most one shot of float32 luma is alive and it is released before
      // allocating the gate, so the gate never needs to evict another shot to make room.
      const j = await sh.judge(a, b, -source.base, s, wanted, 'float32', {
        span, instants, submitMs: 12, inTime: wanted, due: wanted, room: () => () => {},
      })
      if (j.stage === 'failed' || j.gate?.end === 'failed') throw new Error(j.gate?.why ?? j.reason)
      const entry = j.gate && measuredEntry(j.gate, span, stream.track.depth)
      if (!wanted()) return original('already playing')
      const m = entry?.moved ?? entry?.tried
      if (!entry || !m) return original(j.gate?.verdict === 'moved' ? 'incomplete motion check' : j.gate?.why ?? j.reason)
      if (m.tracks.some((t) => t.model === 'homography')) return original('unsupported transform')
      const shot = selectShot(entry, offset, 'auto')
      return {
        first: a, last: b, reason: shot ? 'moved' : j.gate?.why ?? j.reason, shot, checked: entry,
        take: stream.planes || final ? () => saved.take(a, b) : undefined,
      }
    } finally {
      sh.destroy()
    }
  }
  const finish = async (range: NonNullable<Verdict['finished']>) => {
    try {
      const wait = hooks.yield()
      if (wait) await wait
      if (!hooks.active()) return
      const r = await judge(range)
      if (hooks.active()) hooks.decision(r)
    } finally {
      saved.advance(range.frames[1] + 1)
      release()
    }
  }

  const scan = async (group: Group, prepared?: Feed['planes'], end = group.last) => {
    const source = feedOf(stream, group.first, end)
    if (!source) return
    if (prepared) source.feed.planes = prepared
    if (next !== group.first) {
      release()
      saved.clear()
      next = group.first
      find.restart(next, next === 0 && stream.fromStart)
    }
    let pending: Promise<Verdict>[] = []
    const src = await frameSource(g, source.feed, {
      native: true, gate: hooks.yield,
      into: (n, bytes) => {
        saved.put(n + source.base, bytes)
        const time = timeAt(stream, n + source.base)
        if (time !== undefined) hooks.sample?.(time, bytes)
      },
      onCard: (n, buffer, kind) => {
        if (n + source.base !== next || !kind.native || (kind.depth ?? 8) !== (stream.track.depth ?? 8)) {
          throw new Error('The decoder did not supply consecutive native frames of the expected depth.')
        }
        next++
        const verdict = find.push({ kind: 'rgba16', buffer })
        void verdict.catch(() => undefined)
        pending.push(verdict)
      },
    })
    try {
      while (next <= end && hooks.active()) {
        const first = next
        const last = Math.min(end, first + AHEAD - 1)
        pending = []
        const got = await src.range(first - source.base, last - source.base)
        if (got.verdict !== 'frames') {
          await find.idle()
          release()
          next = -1
          if (stream.complete && got.flushed?.length) return
          throw new Error(`Cannot verify the decoded frames at ${first}..${last}.`)
        }
        let taken = 0
        try {
          const results = await Promise.all(pending)
          if (results.length !== got.luma.length || next !== last + 1) throw new Error('Incomplete cut scan.')
          for (const v of results) {
            if (v.finished) await finish(v.finished)
            if (!hooks.active()) return
            const frame = got.luma[taken++]!
            if (frames.length === LONGEST) {
              release()
              tooLong = true
            }
            if (tooLong) frame.destroy()
            else frames.push(frame)
          }
        } finally {
          for (const f of got.luma.slice(taken)) f.destroy()
        }
      }
      if (stream.complete && next === stream.next && hooks.active()) {
        const final = find.end(next - 1)
        if (final) await finish(final)
      }
    } finally {
      src.close()
    }
  }
  const destroy = async () => {
    await find.idle()
    release()
    saved.clear()
    find.destroy()
  }
  return { scan, destroy }
}
