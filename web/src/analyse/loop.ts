/** What the analyst reads next (analysis1 spec 4.3, 5 and 6.3, with the owner's decision of 2026-11-30: the analysis
 * starts when the file is opened and goes on while the page is paused). Pure: plain data and functions; the analyst
 * (src/analyse/analyst.ts) does what this says and tells it what came of it.
 *
 * The analyst reads the file's frames in order and finds its shots itself (the cut scan, wire1): it knows where a shot
 * ends only when the next cut is found, so what it decides is a FRAME to read from. A frame due within BOUND of the
 * play head while the film plays is LOST for now: the player decides a shot when its producer reaches it, up to a
 * second ahead of the play head, and an entry after that changes nothing. So the analyst wants the first frame not
 * analysed (nor in its hands) at BOUND past the play head; it reads on in order to it when that is within NEAR frames
 * or inside the key frame's group it reads already (reading on costs less than a seek), else it seeks: the scan starts
 * again at the key frame before it, or at a cut known already between that key frame and it. An analyst slower than
 * play over its last window JUMPS instead: to the first frame due JUMP after the play head (the specification's jump
 * rule), since reading on behind a play head it cannot catch would convert nothing. With every frame ahead of the
 * play head analysed, the analyst goes back to the first frame not analysed (a seek back, or a second viewing, then
 * converts it). */

import { FAR_AHEAD } from './weak.ts'

export type Tune = {
  /** ms before it is due within which a frame's shot can no longer be taken (the player's lead: 60 outputs, a second;
   * and its reads ahead) */
  bound: number
  /** frames a stretch may span and still be read through rather than seeked over */
  near: number
  /** the jump rule, for an analyst slower than play: when the frame it wants is due within `soon` ms, to the first
   * frame due `jump` ms after the play head (0: never) */
  soon: number
  jump: number
  /** the speed (frames analysed over frames played, last window) under which the analyst jumps */
  slow: number
}

export const TUNE: Tune = { bound: 1500, near: 48, soon: 3000, jump: 20_000, slow: 1 }

/** Where the play head is: media ms, and whether the film plays. */
export type Head = { ms: number, playing: boolean }

/** Frames, as ranges [a, b] (both in), in order, apart and not touching. */
export type Spans = [number, number][]

/** The spans with frames [a, b] added. */
export const withSpan = (s: Spans, [a, b]: [number, number]): Spans => {
  const out: Spans = []
  let x = a, y = b
  for (const [p, q] of s) {
    if (q < x - 1 || p > y + 1) out.push([p, q])
    else {
      x = Math.min(x, p)
      y = Math.max(y, q)
    }
  }
  out.push([x, y])
  return out.sort((u, v) => u[0] - v[0])
}

/** The first frame at or after `f`, up to `last`, that the spans do not hold. */
export const firstFree = (s: Spans, f: number, last: number): number | undefined => {
  let x = f
  for (const [p, q] of s) if (p <= x && x <= q) x = q + 1
  return x <= last ? x : undefined
}

/** What to read next: frames on in order from `from` (`seek` false: where the decoder stands), or after a seek, the
 * scan started at `from` (`jump`: by the jump rule). */
export type Step = { from: number, seek: boolean, jump?: boolean }

/** Whether a shot whose frames run from `a` to `b` (its last frame read so far, while it is open) is lost for now: the
 * film plays and its first frame is due within the bound, but it is not wholly behind the play head (wire1: a shot
 * already played is what going back to the first frame not analysed reads, for a later viewing; counted lost, the first
 * shot of the episode was read 23 times over a viewing and never kept). */
export const lostAt = (a: number, b: number, head: Head, frameMs: number, t: Tune = TUNE) =>
  head.playing && a * frameMs - head.ms < t.bound && (b + 1) * frameMs > head.ms

/** (wire3, the review of 5c6c457, 8) Whether the tab's own linking of a shot of `count` frames from `a`, at `perFrame` ms
 * a frame, ends before the shot is due (within the bound) while the film plays: else the shadow gives that shot up and
 * the linking's wait stands in for it, so its time never makes the oracle's next shots due too soon (they were lost,
 * and the speed rule ended the analysis). A paused film waits for it. `speed`: the last window's; `lead`: the analysis's
 * lead now, media ms (as rule 2 takes it, src/analyse/weak.ts `played`). Under NEAR_SLOWEST a shot is linked only if
 * the lead is still FAR_AHEAD or more when its linking ends (the review of rule1, 1): no frame is finished while it
 * runs, so a linking of 54 s let through at 61 s ahead made both windows of a pair slow under the bound by itself, and
 * rule 2 ended an analysis at 0.6 of play. A paused film is counted the same: it may play again before the end. */
export const linkIn = (a: number, count: number, head: Head, frameMs: number, perFrame: number, t: Tune = TUNE, speed?: number, lead = 0) =>
  (speed === undefined || speed >= NEAR_SLOWEST || lead - count * perFrame >= FAR_AHEAD) && (!head.playing || count * perFrame <= a * frameMs - head.ms - t.bound)
/** (wire3, the review of 7af19b1, B4) The last window's speed under which the shadow links nothing (the speed rule,
 * src/analyse/weak.ts, ends the analysis at two windows under 0.5: after a long pause the linking admitted by the
 * slack could still take it there and cost the viewer the oracle's conversion). (rule1) Only while the lead after the
 * linking would be under FAR_AHEAD: no window that ends while it runs counts toward rule 2, so it costs the viewer
 * nothing of the oracle's. */
export const NEAR_SLOWEST = 0.75

/** (slice 6, step 8b; tabgate1 design 2.2 (3)) Whether the tab's own gate of a shot from `a`, estimated at `ms` in all,
 * ends before the shot is due (within the bound) while the film plays, and, under NEAR_SLOWEST, leaves the lead at
 * FAR_AHEAD or more: as `linkIn`, for the time of the gate alone (the shot is linked by then). Else the shot is not
 * judged by the gate: it plays as the original. */
export const gateIn = (a: number, ms: number, head: Head, frameMs: number, t: Tune = TUNE, speed?: number, lead = 0) =>
  (speed === undefined || speed >= NEAR_SLOWEST || lead - ms >= FAR_AHEAD) && (!head.playing || ms <= a * frameMs - head.ms - t.bound)

/** ms a source frame the gate is taken to cost (its fourth read, its card and its waits) before it has judged a shot of
 * that kind here: the design's estimate of 23 to 45 ms a frame (tabgate1 3.5), rounded up; not measured. */
export const GATE_PRIOR = 60
/** The gate's kind of a shot, its time measured by it: its moving tracks, and whether some output reads a proof. */
export type GateKind = { moving: number, proofs: number }
export const gateKey = (k: GateKind) => `${k.moving} moving${k.proofs ? ', proofs' : ''}`
/** The gate's estimated ms for a shot of `count` frames of kind `k`: the WHOLE shot (every output is scored) at the ms
 * a frame measured on that kind (`seen`: ms and frames of the gates of each kind judged to their end), else at the
 * slowest of GATE_PRIOR and every kind measured. */
export const gateMs = (count: number, k: GateKind, seen: ReadonlyMap<string, { ms: number, frames: number }>) => {
  const own = seen.get(gateKey(k))
  if (own && own.frames) return count * (own.ms / own.frames)
  return count * Math.max(GATE_PRIOR, ...[...seen.values()].filter((x) => x.frames).map((x) => x.ms / x.frames))
}

/** (the review of 8b, 5) What a gate's end teaches the time guard of its kind (`seen`, as gateMs reads it): judged, its
 * wall ms over the shot's `count` frames, added; cut at the deadline, its wall ms over the `read` frames it read,
 * which REPLACES the kind's ms a frame where that is the slower; any other end nothing. Without it a card slower than
 * GATE_PRIOR, playing, would run every gate of a kind to its deadline. (The verification of that repair: this is AN
 * ESTIMATE, NOT A FLOOR: the wall holds the attempt's setup and the player's waits too, so a cut after few frames
 * overstates the kind, one cut replaces any judged history, and since gateMs takes the slowest kind for a kind not
 * seen, every unseen kind rises with it. The true floor would be the wall over `count`. A later judged gate of the
 * kind brings it back down. Step 8c measures how often a gate is cut and whether this guess serves.) */
export const gateLearn = (seen: Map<string, { ms: number, frames: number }>, end: string, k: GateKind, wallMs: number, count: number, read: number) => {
  const key = gateKey(k), x = seen.get(key) ?? { ms: 0, frames: 0 }
  if (end === 'judged') seen.set(key, { ms: x.ms + wallMs, frames: x.frames + count })
  else if (end === 'deadline' && read && wallMs / read > gateMs(1, k, seen)) seen.set(key, { ms: wallMs, frames: read })
}

/** (wire3, the review of 7af19b1, B1) A shadow stage that ran to its end (its time counts in the mean `linkIn` takes). */
export const linkedWhole = (stage: string) => ['none', 'slow', 'under', 'layers', 'moved', 'band', 'still'].includes(stage)

/** The frame due at media ms `ms` or the first after it (a frame is shown at its own time). */
export const frameAt = (ms: number, frameMs: number) => Math.max(0, Math.ceil(ms / frameMs - 1e-9))

/** What to read next. `taken`: frames analysed, or in the analyst's hands (the shot it reads, the shots it judges);
 * `passed`: frames of shots passed as lost while the film plays, taken too for what lies ahead (wire1: else the frame
 * wanted next fell inside the shot just lost, and the analyst read it again and lost it again, four times running),
 * not for the first frame not analysed in the file;
 * `at`: the frame the decoder reads next in order (-1: none yet); `last`: the file's last frame; `speed`: frames
 * analysed over frames played in the last window, when one ended; `keyBefore(f)`: the key frame at or before f;
 * `known(f)`: whether f is a cut known already (a bound of a shot in the record, or a cut the scan found). */
export type Where = { taken: Spans, passed?: Spans, at: number, last: number, frameMs: number, head: Head, speed?: number, keyBefore: (f: number) => number, known: (f: number) => boolean }

export const nextRead = (w: Where, t: Tune = TUNE): Step | undefined => {
  const { taken, at, last, frameMs, head, speed } = w
  let ahead = taken
  for (const x of w.passed ?? []) ahead = withSpan(ahead, x)
  // the first frame whose shot can still be taken
  let from = frameAt(head.playing ? head.ms + t.bound : head.ms, frameMs)
  let want = firstFree(ahead, from, last)
  let jump = false
  if (want !== undefined && t.jump > 0 && head.playing && speed !== undefined && speed < t.slow && want * frameMs - head.ms < t.soon) {
    from = frameAt(head.ms + t.jump, frameMs)
    want = firstFree(ahead, from, last)
    jump = true
  }
  // nothing ahead is left: the first frame not analysed in the file
  want ??= firstFree(taken, 0, last)
  if (want === undefined) return undefined
  const key = w.keyBefore(want)
  if (at >= 0 && at <= want && (want - at <= t.near || at >= key)) return { from: at, seek: false }
  // the scan starts at the key frame, or at the last cut known between it and the frame wanted
  let start = key
  for (let f = want; f > key; f--) {
    if (w.known(f)) {
      start = f
      break
    }
  }
  return { from: start, seek: true, ...(jump && { jump }) }
}
