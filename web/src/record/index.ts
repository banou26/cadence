/** What the analysis and the gate decided about a shot, enough to show it as the reference would: its frames and
 * outputs, its tracks, the outputs held, and the readings it was decided on. */

import type { Counts } from '../gate/moved.ts'
import type { Input } from '../gate/policy.ts'
import type { Fraction } from './timeline.ts'
import type { Track } from './track.ts'

import { callsOf } from '../gate/drag.ts'
import { nearest, STEP } from './timeline.ts'

export type { Track } from './track.ts'

export type Verdict = 'moved' | 'layers' | 'repeat'

/** Direct checks can flag a source pair for several independent reasons. */
export type PairFlag = 'jump' | 'secondary' | 'carried' | 'dragged' | 'blob'

/** An output of a moved shot that the reference's policy held (`cli.held_of`): shown as its nearest source frame,
 * unmoved, the picture a shot not converted shows there. `k`: the output's index in the shot (0 is its first, the
 * timeline's `first`); `t`: its instant in the shot's frames, the double the reference wrote (`held`), which must be
 * output k's (`instantsOf`); `why`: the reference's words (`held why`). A required hold has no verified
 * motion to offer even if the viewer relaxes the quality checks. */
export type Held = { k: number, t: number, why: string, required?: true, flags?: readonly PairFlag[] }

/** One output's readings, measured under the reference's DEFAULT whatever the policy: its counts [made up, moved, blob,
 * stuck blob, torn blob, carried blob, border blob], 0 at a whole instant (it has no row); then, when the edge can flag,
 * its bare block [most, count, depth] (0 for none) and its fill pieces [side, depth, reading (px, null where it cannot
 * be read), mismatch (codes)]. The counts no verdict reads are not carried. */
export type Reading = readonly [counts: readonly number[] | 0, bare?: readonly [number, number, number] | 0, pieces?: readonly (readonly [number, number, number | null, number])[]]

/** Whole drawings can have graphic holds. Tag a pair fault there so Keep can distinguish the two. */
export type Fault = readonly [k: number, why: string, kind?: 'pair']

/** An attempt's readings: the seam's noise in codes (null where the file has none), one reading an output of the shot
 * in order, and each change of source frame [m, judged, taken back] (decide reads it at the output its call closes on). */
export type Readings = {
  tau: number | null, outputs: readonly Reading[], changes: readonly (readonly [number, number, number])[]
  /** The fast tracker checked source pairs directly. Their holds apply on every output grid. */
  directPairs?: true
  /** The reference checks 60 fps changes on even movie poses when checking 120.
   * Absence means no reference fallback was measured. A verified list can be empty. */
  changes60?: readonly (readonly [number, number, number])[]
  /** Only the tab can have a faulty pair or have measured just the mismatch. */
  faults?: readonly Fault[]
  seam?: 'unsearched'
}
/** A shot whose moved attempt the policy refused: that attempt's tracks and readings, so another policy can convert
 * it. */
export type Tried = { tau: number, tracks: Track[], lead: number, readings: Readings, zone?: Uint32Array }

export type Shot = {
  /** the shot's first and last frame, as indices of the film (inclusive) */
  frames: [number, number]
  /** the global index of the shot's first output and how many it has (`outputsIn`) */
  first: number
  outputs: number
  /** the drawings from one output to the next: two fifths, for 60 pictures a second, where it is absent */
  step?: Fraction
  /** what the gate decided: only 'moved' is converted, anything else is shown at source timing */
  verdict: Verdict
  /** the stage or the reason that ended the shot, in the reference's words */
  why?: string
  /** present when the verdict is 'moved' */
  moved?: {
    /** the shot's noise threshold in [0, 1] units, the double evaluate.noise returned */
    tau: number
    /** every track of the shot in the tracker's order (the readings are made in this order) */
    tracks: Track[]
    /** the index in `tracks` of the track the picture moves with */
    lead: number
    /** the outputs the policy held, in order (none: every output moved) */
    held?: Held[]
    /** the attempt's readings */
    readings?: Readings
    /** live only: a bit for each block of 16 x 16 of the analysis raster near a graphic that keeps its place */
    zone?: Uint32Array
  }
  /** on a shot not moved: its moved attempt, which the policy refused */
  tried?: Tried
}

const fail = (why: string): never => {
  throw new Error(`record: ${why}`)
}

/** decide's inputs from an attempt's readings, at the shot's instants in its `count` frames: each instant; between
 * source frames its counts, those no verdict reads (repetition, ghost, ghost blob, stuck, held back, held back twice)
 * filled with 0; its edge where a reading is; each change's (taken back, judged) at the output its call closes on (the
 * first of frame m + 1 after two of frame m). Throws with plain words: counts at a whole instant or none between, a
 * change no output closes, two closing at one. */
export const inputsOf = (r: Readings, instants: readonly number[], count: number): Input[] => {
  const ns = instants.map((t) => nearest(t, count))
  const at = new Map<number, number>()
  for (const k of callsOf(ns)) at.set(ns[k - 1]!, k)
  const drag = new Map<number, [number, number]>()
  const faults = new Map<number, Fault>()
  for (const f of r.faults ?? []) faults.set(f[0], f)
  for (const [m, judged, taken] of r.changes) {
    const k = at.get(m)
    if (k === undefined) fail(`no output closes the change from frame ${m}`)
    if (drag.has(k!)) fail(`two changes close at output ${k}`)
    if (faults.has(k!)) fail(`a change and a fault at output ${k}`)
    drag.set(k!, [taken, judged])
  }
  return instants.map((t, k): Input => {
    const [c, bare, pieces] = r.outputs[k]!
    const whole = t === Math.floor(t)
    if (whole && c !== 0) fail(`output ${k} at ${t} shows a source frame and has counts`)
    if (!whole && c === 0) fail(`output ${k} at ${t} lies between source frames and has no counts`)
    const counts: Counts | undefined = c === 0 ? undefined : {
      'made up': c[0]!, 'moved': c[1]!, 'repetition': 0, 'blob': c[2]!, 'ghost': 0, 'ghost blob': 0, 'stuck': 0,
      'stuck blob': c[3]!, 'torn blob': c[4]!, 'carried blob': c[5]!, 'border blob': c[6]!, 'held back': 0, 'held back twice': 0,
    }
    const edge = bare || pieces?.length
      ? { bare: bare || [0, 0, 0] as const, pieces: (pieces ?? []).map(([side, depth, reading, mismatch]) => ({ side: side as 0 | 1 | 2 | 3, depth, reading, mismatch, ...(r.seam === 'unsearched' && { searched: false }) })) }
      : undefined
    const input: Input = { t }
    const fault = faults.get(k)
    if (fault) {
      input.fault = fault[1]
      if (fault[2] === 'pair') input.pairFault = true
    }
    if (drag.has(k)) input.drag = drag.get(k)!
    if (counts) input.counts = counts
    if (edge) input.edge = edge
    return input
  })
}

/** A shot's first output and count in a range of `frames` frames, as the timeline gives them whatever the other shots
 * are: the outputs whose nearest frame is in it (render.nearest), and in the shot that ends the range every one before
 * its end (episode._instants). */
export const outputsIn = (a: number, b: number, frames: number, step: Fraction = STEP) => {
  const [p, q] = step
  // The midpoint belongs to the next drawing. At the end of the movie
  // the last one also owns every output before the next whole instant.
  const first = Math.max(0, Math.ceil((2 * a - 1) * q / (2 * p)))
  const end = Math.ceil((2 * b + (b === frames - 1 ? 2 : 1)) * q / (2 * p))
  return { first, outputs: end - first }
}
