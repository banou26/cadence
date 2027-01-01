/** A long shot is measured in overlapping windows. Each core owns a disjoint set of outputs. */
import { PERSIST } from '../gate/moved.ts'
import { OFF, stepsBack } from '../gate/policy.ts'
import { outputsIn, type Shot } from '../record/index.ts'
import { nearest, onDrawing, STEP, timeOf, type Fraction } from '../record/timeline.ts'
import { curveOf, inv3, matrixOf, mul, readingOf, sample, type Matrix, type Track } from '../record/track.ts'
import { fastScan } from './engine.ts'

export const PIECE = fastScan ? 36 : 120
export const MARGIN = fastScan ? 12 : PERSIST

/** Frame indices in the current run, inclusive. Only the last core at the true media end gets the extra output. */
export type Piece = {
  shot: number, index: number, frames: [number, number], core: [number, number], final: boolean, end: boolean,
}

/** Return the next piece as soon as its right margin is complete. A cut or the true end
 * releases the remainder, including a short final core. Never move a boundary already released. */
export const pieceAt = (shot: number, index: number, through: number, close?: 'cut' | 'end',
  size = PIECE, margin = MARGIN): Piece | undefined => {
  const a = shot + index * size
  if (through < a) return
  const final = a + size + margin > through + 1
  if (final && !close) return
  const b = final ? through : a + size - 1
  return { shot, index, frames: [Math.max(shot, a - margin), final ? b : b + margin],
    core: [a, b], final, end: final && close === 'end' }
}

/** Global output indices keep the movie's two-three cadence even when the run began on an odd frame. */
export const outputSpan = ([a, b]: [number, number], offset: number, end: boolean, step?: Fraction) =>
  outputsIn(a + offset, b + offset, end ? b + offset + 1 : Infinity, step)

/** Retain the full frame range and the actual track objects the painter samples. Only the output
 * indices change. Refuse a mismatched track or a hold that would be drawn at the wrong instant. */
export const coreOf = (shot: Shot, piece: Piece, offset: number): Shot | undefined => {
  const [a, b] = piece.frames, { step } = shot
  const full = outputSpan(piece.frames, offset, piece.end, step)
  const m = shot.moved
  if (shot.verdict !== 'moved' || !m?.tracks[m.lead] || shot.frames[0] !== a || shot.frames[1] !== b ||
    full.first !== shot.first || full.outputs !== shot.outputs || m.tracks.some((t) => t.frames !== b - a + 1)) return
  const { first, outputs } = outputSpan(piece.core, offset, piece.end, step)
  const held = []
  let previous = -1
  for (const h of m.held ?? []) {
    if (!Number.isInteger(h.k) || h.k <= previous || h.k >= full.outputs || h.t !== timeOf(shot.first + h.k, step) - (a + offset)) return
    previous = h.k
    const k = shot.first + h.k - first
    if (k >= 0 && k < outputs) held.push({ ...h, k })
  }
  return { frames: shot.frames, first, outputs, step, verdict: 'moved', moved: { tracks: m.tracks, lead: m.lead, tau: m.tau, held, zone: m.zone } }
}

/** The outputs of the last frame of the core need the next piece's decision. */
export const tailOf = (piece: Piece, offset: number, step?: Fraction) =>
  piece.final ? 0 : outputSpan([piece.core[1], piece.core[1]], offset, false, step).outputs

/** Reserve the last drawing and any earlier pictures that a hold there could force to step back.
 * Once a bitmap reaches the player, the decision of the next section cannot recall it. */
export const pendingAt = (shot: Shot, piece: Piece, offset: number) => {
  const { first, outputs, step, moved } = shot
  let k = first + outputs - tailOf(piece, offset, step)
  const track = moved?.tracks[moved.lead]
  if (!track || k === first + outputs) return k
  const at = (i: number) => timeOf(i, step) - (shot.frames[0] + offset)
  const curve = curveOf(track)
  while (k > first && stepsBack(track, curve, at(k - 1), at(k), at(k))) k--
  return k
}

const distance = (a: Matrix, b: Matrix, [height, width]: Track['size']) => {
  let gap = 0
  for (const y of [0, height - 1]) for (const x of [0, width - 1]) {
    const at = (m: Matrix, k: number) => (m[k]! * x + m[k + 1]! * y + m[k + 2]!) / (m[6]! * x + m[7]! * y + m[8]!)
    const dx = at(a, 0) - at(b, 0), dy = at(a, 3) - at(b, 3)
    const d = Math.sqrt(dx * dx + dy * dy)
    if (!Number.isFinite(d)) throw new Error('Invalid position at a long shot boundary.')
    gap = Math.max(gap, d)
  }
  return gap
}

const placement = (shot: Shot, offset: number, step?: Fraction) => {
  const m = shot.moved!, track = m.tracks[m.lead]!, a = shot.frames[0]
  const curve = curveOf(track)
  const at = (k: number) => {
    const t = timeOf(k, step) - (a + offset)
    return readingOf(track, nearest(t, track.frames), sample(track, t, curve))
  }
  const move = (n: number) => mul(matrixOf(track, n + 1 - a), inv3(matrixOf(track, n - a)))
  return { at, move, size: track.size }
}

/** Holds are global output indices at the step of the right shot. A disagreement at any corner holds every in-between output
 * of both boundary frames. Whole source instants never count as in-between. */
export type Joint = { frame: number, held: number[], apart?: number, steps?: number }
export const jointOf = (left: Shot | undefined, right: Shot | undefined, frame: number, offset: number, details = false): Joint => {
  if (!left?.moved || !right?.moved) return { frame, held: [] }
  // The check can drop from 120 to 60 between sections. Compare the
  // finer poses on both sides, then number the holds on the incoming grid.
  const [p, q] = left.step ?? STEP, [r, s] = right.step ?? STEP
  const stride = q === s && r % p === 0 ? r / p : 1
  const step = stride > 1 ? left.step : right.step
  const a = placement(left, offset, step), b = placement(right, offset, step)
  const { first, outputs } = outputSpan([frame - 1, frame], offset, false, step)
  let apart = 0
  const between: number[] = []
  for (let k = first; k < first + outputs; k++) {
    if (onDrawing(k, step)) continue
    if (k % stride === 0) between.push(k / stride)
    apart = Math.max(apart, distance(a.at(k), b.at(k), a.size))
  }
  const joint: Joint = { frame, apart, held: apart > OFF ? between : [] }
  if (details) {
    let steps = 0
    for (let n = right.frames[0]; n < left.frames[1]; n++) steps = Math.max(steps, distance(a.move(n), b.move(n), a.size))
    joint.steps = steps
  }
  return joint
}

/** Add this core's boundary holds without changing the original selection or duplicating its own holds. */
export const heldAtJoint = (shot: Shot, joint: Joint, offset: number): Shot => {
  if (!joint.held.length || !shot.moved) return shot
  const m = shot.moved
  const held = new Map(m.held?.map((h) => [h.k, h]))
  for (const output of joint.held) {
    const k = output - shot.first
    if (k < 0 || k >= shot.outputs || held.has(k)) continue
    held.set(k, { k, t: timeOf(output, shot.step) - (shot.frames[0] + offset), why: 'motions disagree at the join' })
  }
  return { ...shot, moved: { ...m, held: [...held.values()].sort((a, b) => a.k - b.k) } }
}
