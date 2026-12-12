import type { Plan } from '../render/host.ts'
import type { Piece } from './policy.ts'

import { H, W } from '../host.ts'
import { FAR } from '../render/host.ts'

/** seam.Seam._band measures pieces 64 pixels long in the outer 16 pixels of frame n. */
export const LENGTH = 64, BAND = 16
export const PIECES_PER_SIDE = Math.ceil(Math.max(W, H) / LENGTH)
export const REACH_WORDS = (2 * FAR + 1) * 4 * PIECES_PER_SIDE
const SIDES = [0, 1, 2, 3] as const
type Side = Piece['side']
const starts = SIDES.map((s) => {
  const long = s < 2 ? H : W
  return Array.from({ length: Math.ceil(long / LENGTH) }, (_, i) => Math.min(i * LENGTH, long - LENGTH))
})

/** The starts of the pieces in frame n's coordinates. The last ends exactly at the corner. */
export const startsOf = (side: Side): readonly number[] => starts[side]!

/** Word of the first piece of (m, side) in one output's reach table, shared with borderA. */
export const pairAt = (n: number, m: number, side: Side) => ((m - n + FAR) * 4 + side) * PIECES_PER_SIDE

export type Fill = { m: number, side: Side, start: number, depth: number }
export type Pair = { n: number, m: number, side: Side }

/** Each piece frame m supplied and its greatest depth from the output's nearest edge. The order matters
 * for ties in cli.edge and follows render._single, then seam.Seam.pieces. */
export const filledPieces = (plan: Plan, reach: Uint32Array, expected: number): Fill[] => {
  if (reach.length !== REACH_WORDS) throw new Error(`gate: reach has ${reach.length} words of ${REACH_WORDS}`)
  const pieces: Fill[] = []
  for (const side of SIDES) {
    const along = startsOf(side)
    for (const { m } of plan.candidates) {
      const at = pairAt(plan.n, m, side)
      for (let i = 0; i < along.length; i++) {
        const depth = reach[at + i]!
        if (depth) pieces.push({ m, side, start: along[i]!, depth })
      }
    }
  }
  if (pieces.length !== expected) throw new Error(`gate: the reach of frame ${plan.n} gave ${pieces.length} pieces of ${expected}`)
  return pieces
}

/** A side of frame m placed against n has the same reading at every instant. Request it only once,
 * even when another output of the same frame was in the previous batch. */
export const bandsOf = (plans: readonly Plan[], fills: readonly Fill[][], kept: readonly Pair[] = []): Pair[] => {
  const key = (p: Pair) => p.n * REACH_WORDS + pairAt(p.n, p.m, p.side)
  const seen = new Set(kept.map(key))
  const pairs: Pair[] = []
  fills.forEach((pieces, i) => {
    for (const { m, side } of pieces) {
      const p = { n: plans[i]!.n, m, side }
      if (seen.has(key(p))) continue
      seen.add(key(p))
      pairs.push(p)
    }
  })
  return pairs
}
