import type { Feed } from '../source/decode.ts'
import type { BufferedEnd } from './messages.ts'
import type { Sample, VideoTrack } from './mp4.ts'
import type { PlaybackShot } from './selection.ts'

import { FILM_PERIODS, STEP, timeOf, type Fraction, type PictureRate } from '../record/timeline.ts'
import { LEAD } from '../source/decode.ts'
import { displaySize, largePicture } from '../source/size.ts'

/** One closed decode group. Samples remain in decode order, times are in presentation order. */
export type Group = {
  first: number, last: number, bytes: number, times: number[],
  samples: (Sample & { n: number })[],
}

/** A single uninterrupted run of the remuxer, reset at every seek that starts a new run. */
export type Window = {
  track: VideoTrack, groups: Group[], pending: Sample[], bytes: number, next: number,
  origin?: number, zero?: number, offset?: number, steps: number[], complete: boolean, fromStart: boolean,
  /** The request for new checks. Drawing 120 and drawing 40 have separate one-minute backoffs. */
  pictureRate: PictureRate, slowUntil: Partial<Record<40 | 120, number>>,
  planes?: Feed['planes'],
}

/** How far before a selected shot the renderer can start preparing the source, in media seconds. */
export const displayLead = (rate: number, track: VideoTrack) => Math.max(1, rate) * (largePicture(displaySize(track.config)) ? 5 : 3)

// The player can load a minute ahead. For high bit rates the byte limit
// evicts older groups before the 90-second limit.
export const MAX_BYTES = 256 * 1024 * 1024
const MAX_GROUP = 24 * 20
const KEEP = 24 * 90
const PERIODS = [...FILM_PERIODS, 1 / 24]

/** Start a new window. A random access point reached by seeking need not start a new shot. */
export const windowOf = (track: VideoTrack, from: number, zero?: number, rate: PictureRate = 60): Window =>
  ({ track, zero, groups: [], pending: [], bytes: 0, next: 0, steps: [...PERIODS], complete: false, fromStart: from === 0, pictureRate: rate, slowUntil: {} })

/** Use the lower rate only for the grid whose drawing fell behind. */
export const rateNow = (s: Window, rate = s.pictureRate): PictureRate => {
  const slow = (rate === 40 || rate === 120) && s.slowUntil[rate]
  return slow && performance.now() < slow ? rate === 40 ? 30 : 60 : rate
}

/** Sorted times that all sit on one frame grid from `origin`, each on a later slot than the one before. */
const holed = (times: number[], origin: number, step: number, tolerance: number) => {
  let last = -1
  for (const t of times) {
    const slot = Math.round((t - origin) / step)
    if (!Number.isFinite(t) || slot <= last || Math.abs(t - origin - slot * step) > tolerance) return false
    last = slot
  }
  return true
}

const finish = (s: Window) => {
  let block = s.pending
  if (!block.length) return
  const key = block[0]!
  // On a seek into an open group, leading pictures cannot be verified. Never present them as the start
  // of a shot. In continuous playback the previous group's decoder can reconstruct them.
  if (key.open && s.origin === undefined) {
    block = block.filter((x) => x.time >= key.time)
    if (block.length !== s.pending.length) {
      s.bytes -= s.pending.filter((x) => x.time < key.time).reduce((n, x) => n + x.data.byteLength, 0)
      s.fromStart = false
    }
  }
  const samples = block.map((sample) => ({ ...sample, n: 0 }))
  const ordered = [...samples].sort((a, b) => a.time - b.time)
  if (!key.open && ordered[0] !== samples[0]) throw new Error('Leading pictures at a random access point.')
  const times = ordered.map((x, i) => {
    x.n = s.next + i
    return x.time
  })
  const origin = s.origin ?? times[0]!
  // A layer attached to an existing run can be given its original start event but no earlier fragments.
  if (s.origin === undefined && Math.abs(origin) >= 0.1) s.fromStart = false
  const tolerance = 0.0011 + 1 / s.track.timescale
  const steps = s.steps.filter((step) => times.every((t, i) =>
    Number.isFinite(t) && Math.abs(t - origin - (s.next + i) * step) <= tolerance))
  if (!steps.length) {
    // After a seek into an open group, @banou/media-player 0.10.82 (libav-wasm 0.8.20) can lose a reference picture
    // with the leading ones (BAN-132). Before the run has a verified group, leave such a group with empty slots on
    // the original video and start at the next key. No frame or time comes from it. A fixed player makes this unneeded.
    if (key.open && s.origin === undefined && s.steps.some((step) => holed(times, origin, step, tolerance))) {
      s.bytes -= block.reduce((n, x) => n + x.data.byteLength, 0)
      s.fromStart = false
      s.pending = []
      return
    }
    throw new Error('The video does not have a continuous 24 fps timeline.')
  }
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
    while (s.groups.length && (s.bytes > MAX_BYTES || s.next + s.pending.length - s.groups[0]!.samples[0]!.n > KEEP)) {
      s.bytes -= s.groups.shift()!.bytes
    }
    if (s.bytes > MAX_BYTES) throw new Error('A single decode group exceeds the compressed video budget.')
  }
  if (end) {
    finish(s)
    s.complete = true
  }
  const head = s.groups[0]
  if (head && head.samples[0]!.n > head.first) {
    // Only the leading pictures needed the evicted key. Replace the group
    // so queued jobs cannot supply them. Packed bytes can share a buffer.
    const first = head.samples[0]!.n
    s.groups[0] = { ...head, first, times: head.times.slice(first - head.first), samples: head.samples.filter(p => p.n >= first) }
  }
}

const END_BYTES = 16 * 1024 * 1024
const END_SAMPLES = 24 * 60

/** Detach only complete groups from the very end of the previous run. A muxed range
 * can start an audio frame after the key picture. Open groups need a predecessor. */
export const bufferedEnd = (s: Window, range: BufferedEnd): Sample[] => {
  if (!s.complete) return []
  const first = s.groups.findIndex((g) => Math.abs(g.times[0]! - range.from) <= 0.025)
  if (first < 0) return []
  const groups = s.groups.slice(first)
  if (groups[0]!.samples[0]!.open || s.next - groups[0]!.first > END_SAMPLES) return []
  const last = groups.at(-1)!.times.at(-1)!
  if (!s.steps.some((step) => Math.abs(last + step - range.to) <= 0.025)) return []
  if (groups.reduce((bytes, g) => bytes + g.bytes, 0) > END_BYTES) return []
  return groups.flatMap((g) => g.samples)
}

const samePacket = (a: Sample, b: Sample) => {
  const x = a.data, y = b.data, bytes = x.byteLength
  if (a.time !== b.time || a.key !== b.key || !!a.open !== !!b.open || bytes !== y.byteLength) return false
  if (!bytes) return true
  // A packet can start on any byte of its group's buffer.
  const left = new DataView(x.buffer, x.byteOffset, bytes)
  const right = new DataView(y.buffer, y.byteOffset, bytes)
  let i = 0
  for (; i + 4 <= bytes; i += 4) if (left.getUint32(i) !== right.getUint32(i)) return false
  for (; i < bytes; i++) if (x[i] !== y[i]) return false
  return true
}

/** Only the host can confirm that an earlier run still supplies the end of the video.
 * Check any overlapping packets in decode order and the full timeline in presentation order.
 * Validate on copies of the queues so a gap or duplicate leaves the active run untouched. */
export const appendEnd = (s: Window, samples: Sample[]) => {
  if (s.complete || !s.pending.length || !samples[0]?.key || samples[0].open || samples.length > END_SAMPLES) return false
  if (samples.reduce((bytes, p) => bytes + p.data.byteLength, 0) > END_BYTES) return false
  const last = [...s.groups.flatMap((g) => g.samples), ...s.pending]
  const start = last.findIndex((x) => x.key && x.time === samples[0]!.time)
  const overlap = start < 0 ? 0 : last.length - start
  if (overlap > samples.length) return false
  for (let i = 0; i < overlap; i++) if (!samePacket(last[start + i]!, samples[i]!)) return false
  // A matching overlap includes the entire pending prefix. Keep it with the saved suffix so its bytes count only once.
  const pending = overlap ? samples.slice(overlap - s.pending.length, overlap) : s.pending.slice()
  const next = { ...s, groups: s.groups.slice(), pending }
  try {
    append(next, samples.slice(overlap), true)
  } catch {
    return false
  }
  Object.assign(s, next)
  return true
}

// An AVC IDR closes the preceding group. Its own packets can help WebCodecs reorder that
// group even while their presentation order is unknown. This does not apply to an open GOP.
const pendingAvc = (s: Window) =>
  s.pending[0]?.key && !s.pending[0].open && s.track.config.codec.startsWith('avc1.') ? s.pending.length : 0

const ambiguous = (s: Window) => !s.fromStart && s.steps.length > 1 && s.steps.includes(1 / 24)

/** The portable decoder can drain each closed group. WebCodecs needs a full decoder lead.
 * After a seek, only verified timestamps can distinguish 24 fps from the two film rates. */
export const ready = (s: Window, g: Group) => {
  const later = s.next - 1 - g.last
  if (s.complete || later >= LEAD) return true
  if (ambiguous(s)) return false
  return !!s.planes || later + pendingAvc(s) >= LEAD
}

/** The first native key can need LEAD packets for its first read and at
 * most LEAD more to release its successor. Only the probe may start early. */
export const probeReady = (s: Window, g: Group) => ready(s, g) || (
  !ambiguous(s) && !g.samples[0]!.open && g.samples[0]!.n === g.first && s.next - g.first >= 2 * LEAD
)

/** A short native format check can try real packets across an AVC IDR.
 * It cannot flush, decide against native decoding or advance the scan. */
export const prefixReady = (s: Window, g: Group) => {
  const pending = pendingAvc(s)
  return pending > 0 && (s.fromStart || s.steps.length === 1) && !g.samples[0]!.open &&
    g.samples[0]!.n === g.first && s.next - g.first + pending >= 32
}

const groupAt = (s: Window, n: number) => {
  const { groups } = s
  let lo = 1, hi = groups.length - 1
  if (!groups.length || !(n >= groups[0]!.first && n < s.next)) return -1
  if (n <= groups[0]!.last) return 0
  while (lo <= hi) {
    const mid = (lo + hi) >>> 1, g = groups[mid]!
    if (g.last < n) lo = mid + 1
    else if (g.first > n) hi = mid - 1
    else return mid
  }
  return -1
}

/** Amortise WebCodecs startup over adjacent groups already ready to scan. Never wait for the next group.
 * The portable readers decode independent groups concurrently. */
export const scanEnd = (s: Window, g: Group, batch = !s.planes) => {
  let end = g.last
  if (batch) {
    for (const other of s.groups) {
      if (other.first <= end) continue
      if (other.last - g.first >= 120 || !ready(s, other)) break
      end = other.last
    }
  }
  return end
}

/** The groups covering a requested interval, including open-group dependencies.
 * Also supply lookahead for WebCodecs or a rolling reader. Only a
 * prefix probe accepts a partial lead. Its packets keep their timestamps.
 * Returned buffers remain valid while the input window advances. */
export const feedOf = (s: Window, first: number, last: number, rolling: boolean | 'prefix' = false) => {
  let start = groupAt(s, first)
  if (start < 0 || first > last) return
  const stop = last <= s.groups[start]!.last ? start : groupAt(s, last)
  if (stop < start) return
  if (s.groups[start]!.samples[0]!.n > first) start--
  if (start < 0) return
  const base = s.groups[start]!.first
  let end = stop
  // A fixed portable read drains at a closed boundary. Only a sliding
  // reader can need its queued pictures in a following section.
  if (rolling || !s.planes) {
    while (end + 1 < s.groups.length && s.groups[end]!.last < last + LEAD) end++
  }
  const samples = s.groups[start]!.samples.slice()
  for (let i = start + 1; i <= end; i++) samples.push(...s.groups[i]!.samples)
  // Lookahead has provisional indices in this feed. Do not use them in the next one,
  // even when a decoder carries queued pictures over the boundary.
  const missing = last + LEAD + 1 - s.next
  const pending = missing > 0 && !s.planes ? pendingAvc(s) : 0
  if (pending && (missing <= pending || rolling === 'prefix')) {
    for (const packet of s.pending.slice(0, missing)) samples.push({ ...packet, n: base + samples.length })
  } else if (missing > 0 && s.complete && !s.planes && s.track.config.codec.startsWith('avc1.')) {
    // Only at the true end, repeat a closed key instead. A stale picture released on flush
    // can pass both reads and must still be refused if the decoder needs even more input.
    const key = samples.findLast((x) => x.key && !x.open)
    if (key) {
      const count = Math.min(missing, Math.floor(MAX_BYTES / key.data.byteLength))
      for (let i = 0; i < count; i++) samples.push({ ...key, n: base + samples.length })
    }
  }
  const feed: Feed = {
    config: s.track.config,
    planes: s.planes,
    depth: s.track.depth,
    units: samples.map((x) => ({ n: x.n - base, key: x.key })),
    data: async (i) => samples[i]!.data,
  }
  if (rolling) {
    // A pending AVC packet already has its final presentation time, even when earlier B pictures
    // have yet to arrive. Give only the synthetic drain keys times beyond the movie.
    const stamp = (t: number) => Math.round((t - s.origin!) * 1e6)
    const tail = stamp(s.groups[end]!.times.at(-1)!)
    const count = s.next - base
    feed.stamps = samples.map((x, i) => s.complete && i >= count ? tail + (i - count + 1) : stamp(x.time))
  }
  return { feed, base, samples }
}

/** Time in seconds of a submitted source picture on the actual MediaSource timeline. */
export const timeAt = (s: Window, n: number) => {
  const i = groupAt(s, n)
  if (i < 0) return
  const g = s.groups[i]!
  return g.times[n - g.first]
}

/** The first frame of this run on the video's output grid. Starting a decoder at an odd frame must
 * not swap the two and three picture drawings. Lock the offset once we have a shot to measure. */
export const frameOffset = (s: Window) => {
  if (s.fromStart || s.origin === undefined) return 0
  if (s.offset !== undefined) return s.offset
  const t = s.origin - (s.zero ?? 0)
  let best = Infinity, index = 0
  for (const step of s.steps) {
    const n = Math.round(t / step)
    const error = Math.abs(t - n * step)
    if (error < best) { best = error; index = n }
  }
  if (!Number.isSafeInteger(index * 10)) throw new Error('Invalid source frame position.')
  s.offset = Math.max(0, index)
  return s.offset
}

/** Centre each output on its sample time. When the nearest drawing changes, use the browser's actual
 * presentation timestamp as the boundary so an output never covers another drawing or a cut. `at` and `until` are its
 * even place without that boundary: one picture after the output before it, and until half a picture and a tenth of a drawing
 * after the next one is due. */
export const intervalOf = (s: Window, k: number, [half, middle]: Fraction = STEP) => {
  if (k < 0) return
  // In parts of a drawing, tenths at 60 pictures a second, an output reaches `half` to either side of its instant, and the next
  // one is twice as far.
  const apart = 2 * half, parts = 2 * middle, tenth = middle / 5
  const offset = frameOffset(s)
  const stop = offset + s.next
  if (apart * k >= stop * parts) return
  const nearest = Math.floor((apart * k + middle) / parts)
  const absolute = s.complete ? Math.min(stop - 1, nearest) : nearest
  const frame = absolute - offset
  const i = groupAt(s, frame)
  if (i < 0) return
  const g = s.groups[i]!, index = frame - g.first
  const t = g.times[index]
  if (t === undefined) return
  const end = g.times[index + 1] ?? timeAt(s, frame + 1) ?? t + s.steps[0]!
  // The movie has no preceding half-frame, and all outputs past its last knot use the final drawing.
  // Give each measured output a slot inside that drawing, including any final hold.
  if (absolute === 0 || (s.complete && absolute === stop - 1)) {
    const first = Math.max(0, Math.ceil((parts * absolute - middle) / apart))
    const last = Math.ceil((parts * (absolute + 1) - (s.complete && absolute === stop - 1 ? 0 : middle)) / apart)
    const at = (i: number) => i === last ? end : t + (i - first) / (last - first) * (end - t)
    return { from: at(k), to: at(k + 1), frame, at: at(k), until: at(k + 1) + (half + tenth) / parts * (end - t) }
  }
  const centre = apart * k + middle - parts * absolute
  const beside = (by: number) => t + (centre + by) / parts * (end - t)
  const at = beside(-half)
  return { from: centre < apart ? t : at, to: centre >= parts - apart ? end : beside(half), frame, at, until: beside(apart + tenth) }
}

/** At 60 pictures a second a drawing has two or three. Shown only inside their own drawing, up to every fifth of them found no
 * refresh of a 60 Hz display. So between checked neighbours a picture keeps its even place, also across drawings. Beside a hold,
 * a gap or a cut it keeps to its own interval, and an on-canvas hold gets exactly its source slot. */
export const displayInterval = (s: Window, k: number, first: number, count: number, held: ReadonlySet<number>,
  sourceHolds?: ReadonlySet<number>, links?: Pick<PlaybackShot, 'step' | 'continuation' | 'continues'>) => {
  const i = k - first
  if (i < 0 || i >= count) return
  const sourceOnly = held.has(i)
  if (sourceOnly && !sourceHolds?.has(i)) return
  const intervalAt = (j: number) => intervalOf(s, j, links?.step)
  const slot = intervalAt(k)
  if (!slot) return
  const { from, to, frame } = slot
  const before = !sourceOnly && (i > 0 ? !held.has(i - 1) : !!links?.continuation)
  const after = !sourceOnly && (i + 1 < count ? !held.has(i + 1) : links?.continues !== undefined)
  // A source copy keeps the overlay continuous. Its ending still has to be
  // respected when the media clock repeats or the copy fails to arrive.
  let start = 0, afterHold = 0
  for (const h of held) {
    if (h < start || h >= i) continue
    afterHold = Math.max(afterHold, h + 1)
    if (!sourceHolds?.has(h)) start = h + 1
  }
  const clear = intervalAt(first + start)
  const resume = afterHold === start ? clear : intervalAt(first + afterHold)
  if (!clear || !resume) return
  const prior = start === 0 ? links?.continuation : undefined
  // Only in a film's last drawing, and at 48 pictures a second in its first, are the outputs so short that a late one could
  // outlast the next.
  const until = !after ? to : i + 1 < count ? Math.min(slot.until, intervalAt(k + 1)?.to ?? to) : links!.continues!
  return { from, to, frame, at: before ? slot.at : from, until, notBefore: prior?.notBefore ?? clear.from, sourceOnly,
    holdEnd: afterHold === start ? prior?.holdEnd : resume.from }
}

/** A checked join is an ordinary drawing boundary, so the pictures on both sides keep their even places. The overlay
 * is open there, so it also shows the source copies that the right section begins with. */
export const connectDisplay = (s: Window, left: PlaybackShot, right: PlaybackShot) => {
  left.nextStep = undefined
  right.previousStep = undefined
  const held = new Set(left.moved?.held?.map((h) => h.k))
  if (held.has(left.outputs - 1)) return
  const tail = displayInterval(s, left.first + left.outputs - 1, left.first, left.outputs, held, left.sourceHolds, left)
  const head = intervalOf(s, right.first, right.step)
  if (!tail || tail.to !== head?.from) return
  right.continuation = { notBefore: tail.notBefore, holdEnd: tail.holdEnd }
  // A verified pose on the left still supports a source copy on the right.
  const before = timeOf(left.first + left.outputs - 1, left.step)
  if (!Number.isInteger(before)) right.previousStep = Math.floor(before)
  let copies = 0
  while (right.moved?.held?.[copies]?.k === copies) copies++
  if (copies) right.sourceHolds = new Set([...Array(copies).keys(), ...right.sourceHolds ?? []])
  // At another rate its first picture can be due later than the next one of the left section would be.
  else {
    left.continues = Math.min(intervalOf(s, right.first - 1, right.step)!.until, head.to)
    const after = timeOf(right.first, right.step)
    if (!Number.isInteger(after)) left.nextStep = Math.floor(after)
  }
}
