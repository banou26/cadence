/** The queue ahead of the play head (play1): what the player reads and makes next, how far ahead it stays, what it drops
 * behind, what a refresh shows, and the mode of each shot, decided once before its first output is due. Pure: plain
 * data and functions, the clock handed in as a state (`Now`), no GPU, no I/O. The player (src/play/player.ts) does the
 * jobs this asks for and tells it what came of them.
 *
 * A PICTURE is what a refresh can show: a converted output (one output) or a source frame (every output whose nearest
 * frame it is: two or three). A shot has ONE MODE for its whole length: converted (each output made by the engine) or
 * source (each frame shown at its source's timing). A shot the record does not move, or moves with a homography, is
 * source. A moved shot is converted unless, before its first output is due, what is ready says its outputs cannot all
 * be ready at their times: then the whole shot is source and that is counted with its reason. In a converted shot an
 * output the record HOLDS (held1: the reference's policy found it wrong) is a source picture of that one output: its
 * nearest frame, unmoved, made as a source picture of a shot not converted is (`held`); every other output as before.
 *
 * THE RECORD MAY GROW (analysis1 spec 6.3): frames no shot of it covers are a GAP, not analysed, shown at source
 * timing. A gap is decided as the producer reaches its frames, a frame at a time, only as far as its lead goes; an
 * entry (`enter`) for frames the producer has not reached takes its place there, and is then decided as any shot. An
 * entry for frames the producer has reached or passed changes nothing now: it is kept and placed at the next seek. */

import type { Record as Film, Shot } from '../record/index.ts'
import type { Fraction } from '../record/timeline.ts'

import { FAR } from '../render/host.ts'
import { outputsIn } from '../record/index.ts'
import { stepOf, timeOf } from '../record/timeline.ts'

export type Mode = 'convert' | 'source'
/** Why a shot is shown at source timing: what the record says of it, or why a moved shot fell back. */
export type Why = 'layers' | 'repeat' | 'homography' | 'behind' | 'unreadable' | 'gap'
export type Kind = 'pan' | 'zoom' | 'source'

/** A shot as the queue needs it: frames a .. b of the range (inclusive), its outputs, what it wants; `gap`: frames not
 * analysed; `entry`: the shot as played (its tracks, for the engine); `original`: the analyst's shot before the
 * setting changed it, for the next switch; `held`: the outputs the record holds (their
 * global indices), shown as their source frames when the shot is converted. */
export type QShot = { a: number, b: number, first: number, outputs: number, wants: Mode, why?: Why, kind: Kind, gap?: true, entry?: Shot, original?: Shot, held?: Set<number> }

/** The timeline the queue plays: the shots in order, gaps included, covering the range; source frames an output ([p,
 * q]: 2 / 5), the output rate and the range's frames. */
export type Timeline = { shots: QShot[], step: Fraction, fpsOut: Fraction, frames?: number }

/** What the clock says now: media time in ms of the range (0 at its first frame), whether it runs, and whether it is
 * held for the queue (after a start or a seek, until `ready`). A clock held by the viewer (paused) is `playing` false
 * and `buffering` false. */
export type Now = { now: number, playing: boolean, buffering: boolean }

export type Picture = {
  shot: number
  /** outputs k0 .. k1 - 1 show it */
  k0: number
  k1: number
  /** frames lo .. hi of the range: every frame it reads lies there */
  lo: number
  hi: number
  kind: Kind
  /** source pictures: the frame shown */
  frame?: number
  state: 'todo' | 'making' | 'made' | 'missing' | 'dropped'
  slot?: number
  /** media time it was finished at, and the clock then */
  at?: number
  when?: Now
  /** the first output of a moved shot on trial: made before the shot is committed, kept when it is */
  trial?: boolean
  /** a source picture of one output that the record holds, in a converted shot */
  held?: true
  /** drawn at a refresh, and how many of its outputs were on the screen at a refresh of their own (ahead2) */
  drawn?: boolean
  seen?: number
}

/** Measured costs, ms of the producer: a frame read (decode, copyTo, the check, into the store) and a picture made of
 * each kind; absent until measured. */
export type Costs = Partial<Record<'read' | Kind, number>>

export type Tune = {
  /** at most this many outputs ahead of the one due (1 s; the slots bind first in a converted shot: 26 outputs) */
  lead: number
  /** pictures kept on the card at most: slots of W x H x 4 bytes */
  slots: number
  /** frames the store holds (src/render LAYERS) */
  layers: number
  /** a projection's time is multiplied by MARGIN and GUARD ms added before it is held to a due time */
  margin: number
  guard: number
  /** outputs made ahead of the play head before a held clock is let go after a start or a seek */
  preroll: number
}

export const TUNE: Tune = { lead: 60, slots: 26, layers: 32, margin: 1.25, guard: 35, preroll: 12 }
/** What a projection takes for a cost not measured yet, but for the kind of the shot it decides: that one the trial
 * measures on this device (its first output made) before the shot is committed. */
export const COSTS = { read: 25, pan: 12, zoom: 20, source: 6 }

/** A shot's mode as decided: when (media ms), the least margin of its projection, the time it needed, the epoch (a seek
 * makes a new one) and the cost of an output of its kind then. */
export type Decision = { shot: number, a: number, wants: Mode, outputs: number, mode: Mode, why?: Why, at: number, slack: number, need?: number, epoch: number, cost?: number }

export type ShotCount = { late: number, dropped: number, unreadable: number, shown: number, held: number }

export type Queue = {
  t: Timeline
  tune: Tune
  costs: Costs
  /** the last measures of each cost */
  measures: Partial<Record<keyof Costs, number[]>>
  /** a seek makes a new epoch: what comes back of a job of an older one is dropped */
  epoch: number
  pictures: Picture[]
  /** the next picture to make, and the lowest still kept */
  next: number
  low: number
  /** the next shot to decide; a converted shot on trial: its first output's frames are read before it is committed */
  shot: number
  trial?: { shot: number, pictures: Picture[], at: number }
  /** the next frame to read (-1: none since a seek: the first read starts where the first picture needs) and the
   * lowest frame still in the store */
  read: number
  from: number
  unreadable: Set<number>
  free: number[]
  /** the output due at the last look at the clock, and the first output counted (a start or a seek) */
  head: number
  count: number
  shown?: Picture
  decisions: Decision[]
  /** per shot */
  counts: Map<number, ShotCount>
  /** `shown`: outputs on the screen at a refresh while due; `between`: outputs due between two refreshes whose picture
   * was on the screen then or reached it at the next one; `passed`: outputs due between two refreshes whose picture,
   * made in time, was replaced before any refresh showed it (the display refreshes slower than the outputs come) */
  totals: { late: number, dropped: number, unreadable: number, shown: number, between: number, passed: number, latest: number, made: number, reads: number, held: number }
  /** the outputs seen at a refresh (the display shows them), the last counted */
  seen: number
  /** the gap being decided (q.shot): the next of its outputs to show; and the entries kept for the next seek */
  gapAt?: number
  pending: QShot[]
  /** entries taken in their place, and kept for the next seek */
  entries: { taken: number, kept: number }
  /** (flags1 F3) the last switch of the setting: the epoch its seek made, the totals then, and the latest output late
   * since (a maximum, not a sum); the play's counts are those since it (`since`). Epoch 0: no switch yet. */
  switched: { epoch: number, totals: Queue['totals'], latest: number }
}

export type Job =
  | { do: 'read', from: number, to: number, epoch: number, seek: boolean }
  | { do: 'make', picture: Picture, slot: number, epoch: number }
  | { do: 'wait' }
  | { do: 'end' }

/** When output k is due: ms of media time. */
export const dueOf = (t: Timeline, k: number) => (k * t.fpsOut[1] * 1000) / t.fpsOut[0]

/** The output due at media time `ms`: the last whose due time is not after it. */
export const outputAt = (t: Timeline, ms: number) => {
  let k = Math.max(0, Math.floor((ms * t.fpsOut[0]) / (t.fpsOut[1] * 1000)))
  while (k > 0 && dueOf(t, k) > ms) k--
  while (dueOf(t, k + 1) <= ms) k++
  return k
}

/** A record's shot as the queue's: a moved shot wants converting unless a track of it is a homography (the engine has
 * no such move); every other shot is shown at source timing for its verdict. */
export const qshotOf = (s: Shot): QShot => {
  const base = { a: s.frames[0], b: s.frames[1], first: s.first, outputs: s.outputs, entry: s }
  if (s.verdict !== 'moved') return { ...base, wants: 'source', why: s.verdict, kind: 'source' }
  const m = s.moved!
  if (m.tracks.some((t) => t.model === 'homography')) return { ...base, wants: 'source', why: 'homography', kind: 'source' }
  return { ...base, wants: 'convert', kind: m.tracks[m.lead]!.model === 'translation' ? 'pan' : 'zoom', ...(m.held?.length && { held: new Set(m.held.map((h) => s.first + h.k)) }) }
}

const gapOf = (a: number, b: number, frames: number, step: Fraction): QShot =>
  ({ a, b, ...outputsIn(a, b, frames, step), wants: 'source', why: 'gap', kind: 'source', gap: true })

/** The timeline of a record: its shots, and a gap wherever it holds none (a version 2 record grows). */
export const timelineOf = (r: Film): Timeline => {
  const step = stepOf(r.fpsIn, r.fpsOut)
  const frames = r.media.frames
  const shots: QShot[] = []
  let next = 0
  for (const s of r.shots) {
    if (s.frames[0] > next) shots.push(gapOf(next, s.frames[0] - 1, frames, step))
    shots.push(qshotOf(s))
    next = s.frames[1] + 1
  }
  if (next < frames) shots.push(gapOf(next, frames - 1, frames, step))
  return { step, fpsOut: r.fpsOut, frames, shots }
}

/** The entry in the timeline: the gap that holds its frames split around it, in place (shot i of the timeline is
 * shot i until a gap before it is split). False when no gap holds them all. */
const place = (t: Timeline, e: QShot) => {
  // the shot whose frames hold the entry's first frame
  let j = shotAt(t, Math.max(0, e.first))
  while (j > 0 && t.shots[j]!.a > e.a) j--
  while (j + 1 < t.shots.length && t.shots[j + 1]!.a <= e.a) j++
  const g = t.shots[j]!
  if (!g.gap || g.a > e.a || g.b < e.b) return false
  const frames = t.frames ?? t.shots.at(-1)!.b + 1
  t.shots.splice(j, 1, ...(g.a < e.a ? [gapOf(g.a, e.a - 1, frames, t.step)] : []), e, ...(e.b < g.b ? [gapOf(e.b + 1, g.b, frames, t.step)] : []))
  return true
}

// Shots added after open have no copy in the starting record. A switch to source removes their tracks from the
// playing shot, so the next switch must still be able to read the analyst's original.
const planned = (original: Shot, of?: (s: Shot) => Shot) => {
  const e = qshotOf(of ? of(original) : original)
  if (e.entry !== original) e.original = original
  return e
}

/** An entry of a record that grows, under the current setting (`of`): in its place when the producer has not reached
 * its frames, else kept for the next seek. Returns where it went. */
export const enter = (q: Queue, s: Shot, of?: (s: Shot) => Shot): 'taken' | 'kept' => {
  const e = planned(s, of)
  const g = q.t.shots[q.shot]
  // the gap being decided: only from its first output not yet given a picture
  const reached = g?.gap && q.gapAt !== undefined ? q.gapAt : g ? g.first : Infinity
  if (e.first >= reached && place(q.t, e)) {
    // a split of the gap being decided leaves its part before the entry at its index, what it has given its own
    q.entries.taken++
    return 'taken'
  }
  q.pending.push(e)
  q.entries.kept++
  return 'kept'
}

export const outputs = (t: Timeline) => t.shots.at(-1)!.first + t.shots.at(-1)!.outputs

/** The shot output k belongs to. */
export const shotAt = (t: Timeline, k: number) => {
  let lo = 0, hi = t.shots.length - 1
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1
    if (t.shots[mid]!.first <= k) lo = mid
    else hi = mid - 1
  }
  return lo
}

/** A shot's pictures in a mode, from output `from` on. A converted output reads frames within FAR of its time (the
 * fill's reach; frame n and the brackets lie inside it), one more each side for the doubles; a source picture reads
 * its frame, render.nearest of each output's time, clamped to the shot. Converted, an output the record holds is a
 * source picture of that output alone, `held`. */
export const picturesOf = (t: Timeline, i: number, mode: Mode, from = 0, to = Infinity): Picture[] => {
  const s = t.shots[i]!
  const count = s.b - s.a + 1
  const [p, q] = t.step
  const out: Picture[] = []
  for (let k = Math.max(s.first, from); k < s.first + s.outputs; k++) {
    // up to `to`, and on to the end of the frame shown there
    if (k >= to && (mode === 'convert' || out.at(-1)?.frame !== s.a + Math.min(count - 1, Math.floor((k * p) / q - s.a + 0.5)))) break
    const local = (k * p) / q - s.a
    if (mode === 'convert' && s.held?.has(k)) {
      const n = s.a + Math.min(count - 1, Math.floor(local + 0.5))
      out.push({ shot: i, k0: k, k1: k + 1, lo: n, hi: n, kind: 'source', frame: n, state: 'todo', held: true })
    } else if (mode === 'convert') {
      const lo = s.a + Math.max(0, Math.ceil(local - FAR) - 1), hi = s.a + Math.min(count - 1, Math.floor(local + FAR) + 1)
      out.push({ shot: i, k0: k, k1: k + 1, lo, hi, kind: s.kind, state: 'todo' })
    } else {
      const n = s.a + Math.min(count - 1, Math.floor(local + 0.5))
      const last = out.at(-1)
      if (last && last.frame === n) last.k1 = k + 1
      else out.push({ shot: i, k0: k, k1: k + 1, lo: n, hi: n, kind: 'source', frame: n, state: 'todo' })
    }
  }
  return out
}

const countOf = (q: Queue, shot: number) => {
  if (!q.counts.has(shot)) q.counts.set(shot, { late: 0, dropped: 0, unreadable: 0, shown: 0, held: 0 })
  return q.counts.get(shot)!
}

/** A new queue on a timeline, at media time 0, its clock held until `ready`. */
export const queueOf = (t: Timeline, tune: Partial<Tune> = {}, costs: Costs = {}): Queue => {
  const q: Queue = {
    t, tune: { ...TUNE, ...tune }, costs: { ...costs }, measures: {}, epoch: 0, pictures: [], next: 0, low: 0, shot: 0,
    read: -1, from: 0, unreadable: new Set(), free: [], head: 0, count: 0, decisions: [], counts: new Map(),
    totals: { late: 0, dropped: 0, unreadable: 0, shown: 0, between: 0, passed: 0, latest: 0, made: 0, reads: 0, held: 0 }, seen: -1,
    pending: [], entries: { taken: 0, kept: 0 }, switched: { epoch: 0, totals: { late: 0, dropped: 0, unreadable: 0, shown: 0, between: 0, passed: 0, latest: 0, made: 0, reads: 0, held: 0 }, latest: 0 },
  }
  seek(q, 0)
  return q
}

/** A seek to media time `ms`: everything ahead is dropped (the slots free, the store forgotten, the job in flight of
 * no account), the shot under the play head is decided again, and the pictures start at the one that shows the output
 * due at `ms`. The caller holds the clock until `ready`. */
export const seek = (q: Queue, ms: number) => {
  q.epoch++
  // the entries kept for it: in their places now that nothing is decided
  for (const e of q.pending.splice(0)) place(q.t, e)
  q.gapAt = undefined
  q.head = q.count = outputAt(q.t, Math.max(0, ms))
  q.shot = shotAt(q.t, q.head)
  q.pictures = []
  q.next = q.low = 0
  q.trial = undefined
  q.read = -1
  q.from = 0
  q.free = Array.from({ length: q.tune.slots }, (_, i) => q.tune.slots - 1 - i)
  q.shown = undefined
  q.seen = q.head - 1
}

/** A switch of the setting (flags1 A4): each shot of the timeline that is a record's shot (a gap is not) and each entry
 * kept for the next seek made again from `of(its shot)`, in place (shot i stays shot i), then a seek to `ms` (the play
 * head): every picture after it is of the new shots. The play's counts start again here (`since`); a seek the viewer
 * makes after it does not restart them. */
export const switchTo = (q: Queue, of: (s: Shot) => Shot, ms: number) => {
  q.t.shots.forEach((s, i) => { if (s.entry) q.t.shots[i] = planned(s.original ?? s.entry, of) })
  q.pending = q.pending.map((e) => planned(e.original ?? e.entry!, of))
  seek(q, ms)
  q.switched = { epoch: q.epoch, totals: { ...q.totals }, latest: 0 }
}

/** The play's counts since the last switch: the totals less those then (`latest` the latest since), and the decisions
 * of its epoch on (the shot under the play head at the switch counted once). */
export const since = (q: Queue) => {
  const then = q.switched.totals
  const totals = Object.fromEntries(Object.entries(q.totals).map(([k, v]) => [k, k === 'latest' ? q.switched.latest : v - then[k as keyof typeof then]])) as Queue['totals']
  return { totals, decisions: q.switched.epoch ? q.decisions.filter((d) => d.epoch >= q.switched.epoch) : q.decisions }
}

/** The producer's projection: from now, the pictures of `list` made in order (each after the frames it reads, from
 * the read cursor on) at the measured costs (a picture made costs nothing; a kind not measured costs COSTS, or nothing
 * when it is `unknown`); each finished, times MARGIN plus GUARD, by its first counted output's due time. With the
 * clock held for a start or a seek, the clock is taken to start once the preroll is made. Returns the least margin in
 * ms (negative: a picture would be late) and the time the whole list takes. */
export const project = (q: Queue, list: Picture[], c: Now, unknown?: Kind) => {
  const { margin, guard, preroll } = q.tune
  const read = q.costs.read ?? COSTS.read
  const cost = (p: Picture) => (p.state === 'made' ? 0 : q.costs[p.kind] ?? (p.kind === unknown ? 0 : COSTS[p.kind]))
  let cursor = q.read < 0 ? (list[0]?.lo ?? 0) : q.read
  let t = 0, worst = Infinity
  // with the clock held for the queue, it starts when the preroll is made: no picture inside it is due before
  let start = 0
  if (c.buffering) {
    let s = 0, cur = cursor
    for (const p of list) {
      if (p.k0 >= q.head + preroll) break
      if (p.hi >= cur) { s += (p.hi - cur + 1) * read; cur = p.hi + 1 }
      s += cost(p)
    }
    start = s * margin + guard
  }
  for (const p of list) {
    if (p.hi >= cursor) {
      t += (p.hi - cursor + 1) * read
      cursor = p.hi + 1
    }
    t += cost(p)
    const k = Math.max(p.k0, q.count)
    if (c.buffering && k < q.head + preroll) continue
    const deadline = start + dueOf(q.t, k) - c.now
    worst = Math.min(worst, deadline - (t * margin + guard))
  }
  return { worst, need: t }
}

/** The outputs of a picture that count (from the start or the seek on). */
const counted = (q: Queue, p: Picture) => Math.max(0, p.k1 - Math.max(p.k0, q.count))

/** Pictures behind the play head kept before the list is cut. */
const KEEP = 256

const resolve = (q: Queue, p: Picture, state: 'made' | 'missing' | 'dropped', c: Now) => {
  p.state = state
  const n = countOf(q, p.shot)
  if (state === 'missing') {
    n.unreadable += counted(q, p)
    q.totals.unreadable += counted(q, p)
    return
  }
  if (state === 'dropped') {
    n.dropped += counted(q, p)
    q.totals.dropped += counted(q, p)
    n.late += counted(q, p)
    q.totals.late += counted(q, p)
    return
  }
  q.totals.made++
  if (p.held) {
    n.held += counted(q, p)
    q.totals.held += counted(q, p)
  }
  p.at = c.now
  p.when = { ...c }
  if (!c.playing) return
  // an output is late when its picture was finished after its due time
  for (let k = Math.max(p.k0, q.count); k < p.k1; k++) {
    const by = c.now - dueOf(q.t, k)
    if (by > 0) {
      n.late++
      q.totals.late++
      q.totals.latest = Math.max(q.totals.latest, by)
      q.switched.latest = Math.max(q.switched.latest, by)
    }
  }
}

/** A picture behind the play head, its outputs told (ahead2: what the screen had): of those its picture was made in time
 * for (made late or not made, they are counted late), `between` the ones with no refresh of their own when it was drawn,
 * all of them `passed` when it never was. */
const passing = (q: Queue, p: Picture) => {
  let inTime = 0
  for (let k = Math.max(p.k0, q.count); k < p.k1; k++) if (p.state === 'made' && p.at !== undefined && p.at <= dueOf(q.t, k)) inTime++
  if (p.drawn) q.totals.between += Math.max(0, inTime - (p.seen ?? 0))
  else q.totals.passed += inTime
}

/** Pictures whose every output is past: a made one gives its slot back, one not made is dropped (never made). */
const behind = (q: Queue, c: Now) => {
  if (!c.playing) return
  const head = outputAt(q.t, c.now)
  q.head = Math.max(q.head, head)
  while (q.low < q.pictures.length && q.pictures[q.low]!.k1 <= q.head) {
    const p = q.pictures[q.low]!
    passing(q, p)
    if (p.state === 'made' && p.slot !== undefined) {
      q.free.push(p.slot)
      p.slot = undefined
    }
    if (p.state === 'todo') resolve(q, p, 'dropped', c)
    // a picture being made is left to `made`, which gives its slot back
    q.low++
  }
  if (q.next < q.low) q.next = q.low
  // what is behind is let go of: the list holds what is ahead, not the episode
  if (q.low >= KEEP) {
    q.pictures.splice(0, q.low)
    q.next -= q.low
    q.low = 0
  }
}

const decide = (q: Queue, shot: number, mode: Mode, c: Now, why?: Why, slack = Infinity, need?: number, list?: Picture[]) => {
  const s = q.t.shots[shot]!
  q.decisions.push({ shot, a: s.a, wants: s.wants, outputs: s.outputs, mode, why, at: c.now, slack, need, epoch: q.epoch, cost: q.costs[s.kind] })
  q.pictures.push(...(list ?? picturesOf(q.t, shot, mode, q.count)))
  q.trial = undefined
  q.shot = shot + 1
}

/** Held outputs before a converted shot's first converted one that its trial makes too (each holds a slot until the
 * shot is decided). */
export const TRIAL_HELD = 4

/** A trial given up: the slots of the pictures it made, back. */
const trialFree = (q: Queue) => {
  for (const p of q.trial!.pictures) {
    if (p.trial && p.slot !== undefined && p.state === 'made') { q.free.push(p.slot); p.slot = undefined }
  }
}

const missingIn = (q: Queue, p: Picture) => {
  for (let f = p.lo; f <= p.hi; f++) if (q.unreadable.has(f)) return true
  return false
}

/** Frames from the stream's end within which a read runs to the end: the decoder gives the last frames only when it is
 * flushed, and a flushed decoder decodes nothing more, so each read there alone would decode its group again from the
 * key frame (1.2 s a frame on the reference episode's last shot, the AMD part; play1). The reorder reaches 12. */
export const TAIL = 16

const readJob = (q: Queue, to: number, lo: number): Job => {
  const seek = q.read < 0
  // (a held output's picture reads its frame alone: the converted one after it reads frames before it)
  if (seek) { q.read = q.from = Math.min(lo, lowest(q)) }
  // near the end, the rest of the stream in one read when the store holds it with what is still to be made
  const end = q.t.shots.at(-1)!.b
  if (to >= end - TAIL && end <= lowestOr(q, lo) + q.tune.layers - 1) to = end
  return { do: 'read', from: q.read, to, epoch: q.epoch, seek }
}

const lowestOr = (q: Queue, lo: number) => Math.min(lo, lowest(q))

/** The lowest frame a picture not made yet may read: the next to make, the shot on trial, or the next shot's first. A
 * held output's picture reads its frame alone, later than the converted output after it reads: the pictures are read
 * on to the first that is not held. */
const lowest = (q: Queue) => {
  let lo = Infinity
  for (let i = q.next; i < q.pictures.length; i++) {
    const p = q.pictures[i]!
    if (p.state !== 'todo') continue
    lo = Math.min(lo, p.lo)
    if (!p.held) return lo
  }
  if (q.trial) {
    for (const p of q.trial.pictures) {
      if (p.state === 'made') continue
      lo = Math.min(lo, p.lo)
      if (!p.held) return lo
    }
  }
  if (lo < Infinity) return lo
  const s = q.t.shots[q.shot]
  if (s?.gap && q.gapAt !== undefined) return s.a + Math.min(s.b - s.a, Math.floor(timeOf(q.gapAt, q.t.step) - s.a + 0.5))
  return s ? s.a : Infinity
}

/** While the producer would wait (its lead or its slots full), it reads the next frame ahead, as far as the store holds
 * without losing a frame a picture not made yet reads: a read that takes long is then taken before it is needed. A
 * picture already issued reads its frames before a later frame is written over them (the device's queue is in order). */
const idle = (q: Queue): Job => {
  if (q.read < 0) return { do: 'wait' }
  const end = q.t.shots.at(-1)!.b
  const last = Math.min(end, lowest(q) + q.tune.layers - 1)
  // ahead near the end only all of it at once
  if (q.read >= end - TAIL && last < end) return { do: 'wait' }
  return q.read <= last ? readJob(q, q.read, q.read) : { do: 'wait' }
}

/** What the producer does next: read frames (in order, as far as the next picture reads), make a picture (into a free
 * slot, at most LEAD outputs ahead of the one due), wait (for the clock or a slot), or nothing more (the end). A moved
 * shot is decided when the producer reaches it: converted when the projection holds every output to its due time, then
 * its first output's frames are read and it is projected again before it is committed; else source. */
export const next = (q: Queue, c: Now): Job => {
  behind(q, c)
  const { lead } = q.tune
  for (;;) {
    if (q.trial) {
      const { shot, pictures, at } = q.trial
      // its pictures up to its first converted output, in order (the held ones before it are source pictures)
      const first = pictures.slice(0, at + 1).find((p) => p.state !== 'made')
      if (first?.state === 'todo') {
        if (q.read < 0 || q.read <= first.hi) return readJob(q, first.hi, first.lo)
        if (missingIn(q, first)) { trialFree(q); decide(q, shot, 'source', c, 'unreadable'); continue }
        const slot = q.free.pop()
        if (slot === undefined) return idle(q)
        first.state = 'making'
        first.slot = slot
        return { do: 'make', picture: first, slot, epoch: q.epoch }
      }
      if (first?.state === 'making') return idle(q)
      if (first?.state === 'missing') { trialFree(q); decide(q, shot, 'source', c, 'unreadable'); continue }
      // its first converted output made: the rest projected at the cost this device just took
      const { worst, need } = project(q, pictures, c)
      if (worst < 0) {
        trialFree(q)
        decide(q, shot, 'source', c, 'behind', worst, need)
      } else {
        const tried = pictures.slice(0, at + 1)
        for (const p of tried) p.trial = false
        decide(q, shot, 'convert', c, undefined, worst, need, pictures)
        for (const p of tried) resolve(q, p, 'made', p.when!)
      }
      continue
    }
    if (q.next < q.pictures.length) {
      const p = q.pictures[q.next]!
      // a picture being made (its passes on the GPU) is passed: the next is issued behind it
      if (p.state === 'making') { q.next++; continue }
      if (p.state !== 'todo') { q.next++; continue }
      if (p.k0 - q.head >= lead) return idle(q)
      if (q.read < 0 || p.hi >= q.read) return readJob(q, p.hi, p.lo)
      // its frames were read and are still in the store
      if (missingIn(q, p)) { resolve(q, p, 'missing', c); q.next++; continue }
      if (p.lo < q.from) throw new Error(`queue: picture ${p.k0} reads frame ${p.lo}, gone from the store (${q.from} is the lowest)`)
      const slot = q.free.pop()
      if (slot === undefined) return idle(q)
      p.state = 'making'
      p.slot = slot
      return { do: 'make', picture: p, slot, epoch: q.epoch }
    }
    if (q.shot >= q.t.shots.length) return { do: 'end' }
    const s = q.t.shots[q.shot]!
    if (s.gap) {
      // frames not analysed: their pictures given, a frame at a time, only as far as the lead goes, so that an entry
      // for the frames after them still finds its place
      const from = Math.max(s.first, q.count, q.gapAt ?? 0)
      if (from >= s.first + s.outputs) { q.shot++; q.gapAt = undefined; continue }
      if (from - q.head >= lead) return idle(q)
      const list = picturesOf(q.t, q.shot, 'source', from, q.head + lead)
      q.pictures.push(...list)
      q.gapAt = list.at(-1)!.k1
      continue
    }
    if (Math.max(s.first, q.count) - q.head >= lead) return idle(q)
    if (s.wants === 'source') { decide(q, q.shot, 'source', c, s.why); continue }
    const pictures = picturesOf(q.t, q.shot, 'convert', q.count)
    // a shot with no output of its own (shorter than an output's step) has nothing to show either way
    if (!pictures.length) { decide(q, q.shot, 'convert', c); continue }
    const { worst, need } = project(q, pictures, c, s.kind)
    if (worst < 0) { decide(q, q.shot, 'source', c, 'behind', worst, need); continue }
    // the trial measures the shot's own kind: its first converted output, after the held outputs before it (at most
    // TRIAL_HELD of them; else its first picture, as a shot with none)
    const own = pictures.findIndex((p) => !p.held)
    const at = own >= 0 && own <= TRIAL_HELD ? own : 0
    for (const p of pictures.slice(0, at + 1)) p.trial = true
    q.trial = { shot: q.shot, pictures, at }
  }
}

/** A read job came back: its frames are in the store (each frame read evicts the one LAYERS before it), but those
 * the source could not give right (`missing`: failed every try, or given only by a flush), which are unreadable: no
 * picture that reads one is made. Each frame the source gives has passed its own check, so a range it refuses loses
 * those frames only. `ms` the job's time, to learn from (not a read that started at a seek: it carries the decoder's
 * start). */
export const readDone = (q: Queue, job: Extract<Job, { do: 'read' }>, missing: number[], ms?: number) => {
  if (job.epoch !== q.epoch) return
  for (const f of missing) q.unreadable.add(f)
  q.read = job.to + 1
  q.from = Math.max(q.from, q.read - q.tune.layers)
  q.totals.reads += job.to - job.from + 1
  if (ms !== undefined && !job.seek) learn(q.costs, q.measures, 'read', ms / (job.to - job.from + 1))
}

/** A make job came back at media time c.now: the picture is ready to show (or it failed: missing). */
export const made = (q: Queue, job: Extract<Job, { do: 'make' }>, c: Now, ok = true, ms?: number) => {
  if (job.epoch !== q.epoch) return
  const p = job.picture
  if (ms !== undefined) learn(q.costs, q.measures, p.kind, ms)
  if (p.trial) {
    // counted once the shot is committed
    p.state = ok ? 'made' : 'missing'
    p.at = c.now
    p.when = { ...c }
    if (!ok) { q.free.push(p.slot!); p.slot = undefined }
    return
  }
  resolve(q, p, ok ? 'made' : 'missing', c)
  // its outputs already past: its slot back at once
  if (!ok || (c.playing && p.k1 <= outputAt(q.t, c.now))) {
    q.free.push(p.slot!)
    p.slot = undefined
  }
}

/** A refresh: the picture to show now is the one whose outputs hold the output due, once made. Nothing else is ever
 * shown: a picture not ready keeps the one before on the screen (its outputs are counted late when it is finished, or
 * dropped), a picture whose outputs are past is never shown, and none ahead of the play head. */
export const refresh = (q: Queue, c: Now): Picture | undefined => {
  behind(q, c)
  const head = c.playing ? q.head : outputAt(q.t, c.now)
  let p: Picture | undefined
  for (let i = q.low; i < q.pictures.length; i++) {
    const x = q.pictures[i]!
    if (x.k0 > head) break
    if (x.k1 > head) { p = x; break }
  }
  const showing = p && p.state === 'made' ? p : undefined
  if (c.playing && head > q.seen) {
    if (showing || q.shown) {
      const on = showing ?? q.shown!
      if (head >= on.k0 && head < on.k1 && head >= q.count) {
        on.seen = (on.seen ?? 0) + 1
        q.totals.shown++
        countOf(q, on.shot).shown++
      }
    }
    q.seen = head
  }
  if (!showing || showing === q.shown) return undefined
  showing.drawn = true
  q.shown = showing
  return showing
}

/** The player's slack (ahead2): ms of media time from the clock's now to the due time of the first output, from the
 * one due on, whose picture is not made yet; a picture not listed yet is not made. Under 0 an output is late. */
export const slackOf = (q: Queue, c: Now) => {
  let k = Math.max(q.head, q.count)
  for (let i = q.low; i < q.pictures.length; i++) {
    const p = q.pictures[i]!
    if (p.k1 <= k) continue
    if (p.k0 > k || p.state !== 'made') break
    k = p.k1
  }
  return dueOf(q.t, k) - c.now
}

/** Whether a clock held for the queue can be let go: the pictures of the preroll's outputs are made (or will never
 * be), or nothing is left to make. */
export const ready = (q: Queue) => {
  const until = Math.min(outputs(q.t), q.head + q.tune.preroll)
  let covered = q.head
  for (let i = q.low; i < q.pictures.length; i++) {
    const p = q.pictures[i]!
    if (p.k0 >= until) break
    if (p.state === 'todo' || p.state === 'making') return false
    covered = Math.max(covered, p.k1)
  }
  return covered >= until || (q.shot >= q.t.shots.length && q.next >= q.pictures.length)
}

/** How many of the last measures of a cost make its estimate. */
export const WINDOW = 16

/** A measured cost: the mean of its last WINDOW measures (`measures` keeps them), the first as it is: one slow measure
 * moves it by a WINDOW-th of its step, a slower device by all of it within WINDOW measures. */
export const learn = (costs: Costs, measures: Partial<Record<keyof Costs, number[]>>, kind: keyof Costs, ms: number) => {
  const list = (measures[kind] ??= [])
  list.push(ms)
  if (list.length > WINDOW) list.shift()
  costs[kind] = list.reduce((a, b) => a + b, 0) / list.length
}

/** The bytes the pictures ahead hold on the card at most: every slot of W x H x 4. */
export const bytesAhead = (tune: Tune, w: number, h: number) => tune.slots * w * h * 4
