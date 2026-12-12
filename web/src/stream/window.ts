import type { Feed } from '../source/decode.ts'
import type { Sample, VideoTrack } from './mp4.ts'

/** One closed decode group. Samples remain in decode order, times are in presentation order. */
export type Group = {
  first: number, last: number, bytes: number, times: number[],
  samples: (Sample & { n: number })[],
}

/** A single uninterrupted run of the remuxer, reset at every seek that starts a new run. */
export type Window = {
  track: VideoTrack, groups: Group[], pending: Sample[], bytes: number, next: number,
  origin?: number, steps: number[], complete: boolean, fromStart: boolean,
}

export const MAX_BYTES = 96 * 1024 * 1024
const MAX_GROUP = 24 * 20
const KEEP = 24 * 90
const PERIODS = [1001 / 24000, 1 / 24]

/** Start a new window. A random access point reached by seeking need not start a new shot. */
export const windowOf = (track: VideoTrack, from: number): Window =>
  ({ track, groups: [], pending: [], bytes: 0, next: 0, steps: [...PERIODS], complete: false, fromStart: from === 0 })

const finish = (s: Window) => {
  const block = s.pending
  if (!block.length) return
  const ordered = [...block].sort((a, b) => a.time - b.time)
  if (ordered[0] !== block[0]) throw new Error('Leading pictures at a random access point.')
  const times = ordered.map((x) => x.time)
  const origin = s.origin ?? times[0]!
  const tolerance = 0.0011 + 1 / s.track.timescale
  const steps = s.steps.filter((step) => times.every((t, i) =>
    Number.isFinite(t) && Math.abs(t - origin - (s.next + i) * step) <= tolerance))
  if (!steps.length) throw new Error('The video does not have a continuous 24 fps timeline.')
  const indices = new Map(ordered.map((sample, i) => [sample, s.next + i]))
  const samples = block.map((sample) => ({ ...sample, n: indices.get(sample)! }))
  const bytes = samples.reduce((n, x) => n + x.data.byteLength, 0)
  s.groups.push({ first: s.next, last: s.next + block.length - 1, samples, times, bytes })
  s.origin = origin
  s.next += block.length
  s.steps = steps
  s.pending = []
}

/** Close a group only on the next IDR or a real end. A fragment boundary alone proves neither a full group
 * nor a shot boundary. The window keeps compressed video only and evicts complete groups as a unit. */
export const append = (s: Window, samples: Sample[], end = false) => {
  if (s.complete) throw new Error('No more samples after end of stream.')
  for (const sample of samples) {
    if (sample.key) finish(s)
    else if (!s.pending.length) { s.fromStart = false; continue }
    s.bytes += sample.data.byteLength
    s.pending.push(sample)
    if (s.pending.length > MAX_GROUP) throw new Error('No usable random access point in twenty seconds.')
    while (s.groups.length && (s.bytes > MAX_BYTES || s.next + s.pending.length - s.groups[0]!.first > KEEP)) {
      s.bytes -= s.groups.shift()!.bytes
    }
    if (s.bytes > MAX_BYTES) throw new Error('A single decode group exceeds the compressed video budget.')
  }
  if (end) {
    finish(s)
    s.complete = true
  }
}

/** The closed groups covering a requested interval plus one group of decoder lookahead if available.
 * Returned buffers remain valid while the input window advances. */
export const feedOf = (s: Window, first: number, last: number) => {
  const start = s.groups.findIndex((x) => x.first <= first && first <= x.last)
  const stop = s.groups.findIndex((x) => x.first <= last && last <= x.last)
  if (start < 0 || stop < start || first > last) return
  const base = s.groups[start]!.first
  const groups = s.groups.slice(start, stop + 2)
  const samples = groups.flatMap((g) => g.samples)
  const feed: Feed = {
    config: s.track.config,
    units: samples.map((x) => ({ n: x.n - base, key: x.key })),
    data: async (i) => samples[i]!.data,
  }
  return { feed, base }
}

/** Time in seconds of a submitted source picture on the actual MediaSource timeline. */
export const timeAt = (s: Window, n: number) => {
  const g = s.groups.find((x) => x.first <= n && n <= x.last)
  return g?.times[n - g.first]
}

/** The browser starts frame n at its PTS. Centre the reference's nearest-frame interval on that picture,
 * with boundaries interpolated between actual packet times, including millisecond container rounding. */
export const intervalOf = (s: Window, k: number) => {
  const start = Math.floor((4 * k + 5) / 10)
  const when = (i: number, n: number) => {
    const t = timeAt(s, n)
    if (t === undefined) return
    const end = timeAt(s, n + 1) ?? t + s.steps[0]!
    return t + ((4 * i + 5) - 10 * n) / 10 * (end - t)
  }
  const from = when(k, start)
  const to = when(k + 1, Math.floor((4 * (k + 1) + 5) / 10))
  if (from !== undefined && to !== undefined) return { from, to, frame: start }
}
