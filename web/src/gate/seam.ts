import type { Move, Plan } from '../render/host.ts'
import type { Matrix } from '../record/track.ts'
import type { Piece } from './policy.ts'

import { BLURS } from '../baked.ts'
import { f32, H, W } from '../host.ts'
import { FAR } from '../render/host.ts'
import { pyFixed } from './moved.ts'
import { SEEN } from './policy.ts'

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
    for (const { m } of plan.borderHistory ?? plan.candidates) {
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

/** What the card will most likely fill an output's border from: at each corner and the middle of each side, from the
 * picture outwards, the first frame in order that shows more than those before it, unless that side keeps its own edge.
 * The card can still refuse a frame, and the last pixels of a side can need another one. Only the reach it counts says. */
export const foreseen = ({ lead, own, candidates }: Plan): Pick<Fill, 'm' | 'side'>[] => {
  if (!candidates.length) return []
  const pastOf = ({ r }: Move, x: number, y: number) => {
    const z = r[6]! * x + r[7]! * y + r[8]!, sx = (r[0]! * x + r[1]! * y + r[2]!) / z, sy = (r[3]! * x + r[4]! * y + r[5]!) / z
    return [-sx, sx - (W - 1), -sy, sy - (H - 1)].map((v) => v - 1e-6)
  }
  const out: Pick<Fill, 'm' | 'side'>[] = []
  for (const x of [0, W >> 1, W - 1]) for (const y of [0, H >> 1, H - 1]) {
    const past = pastOf(lead, x, y), side = SIDES.reduce((best, s) => past[s]! > past[best]! ? s : best)
    // whole pixels still bare from the edge on
    let bare = own >> side & 1 ? 0 : Math.ceil(past[side]!)
    for (const { m, move } of candidates) {
      if (bare <= 0) break
      const other = pastOf(move, x, y)
      if (Math.ceil(other[side]!) >= bare || other.some((v, s) => v > 0 && s >> 1 !== side >> 1)) continue
      bare = Math.ceil(other[side]!)
      out.push({ m, side })
    }
  }
  return out
}

const keyOf = (p: Pair) => p.n * REACH_WORDS + pairAt(p.n, p.m, p.side)

/** A side of frame m placed against n has the same reading at every instant. Request it only once,
 * even when another output of the same frame was in the previous batch. */
export const bandsOf = (plans: readonly Plan[], fills: readonly Pick<Fill, 'm' | 'side'>[][], kept: readonly Pair[] = []): Pair[] => {
  const seen = new Set(kept.map(keyOf))
  const pairs: Pair[] = []
  fills.forEach((pieces, i) => {
    for (const { m, side } of pieces) {
      const p = { n: plans[i]!.n, m, side }
      if (seen.has(keyOf(p))) continue
      seen.add(keyOf(p))
      pairs.push(p)
    }
  })
  return pairs
}

/** Centre and positive half of the normalized, symmetric kernel in seam._gauss. */
export const gaussian = (sigma: number) => {
  // (pin1) exp(f32(-i i / (2 sigma^2))) baked (src/baked.ts BLURS, tools/bake.ts): Math.exp is approximated
  const baked = BLURS[String(sigma)]
  if (!baked) throw new RangeError(`no blur of sigma ${sigma} is baked (tools/bake.ts SIGMAS)`)
  const g = new Float32Array(baked)
  const sum = f32(g[0]! + 2 * g.subarray(1).reduce((s, v) => s + v, 0))
  return g.map((v) => v / sum)
}

/** Origin, width and height of a blur in the coordinates of its own frame. */
export type Area = [number, number, number, number]

/** Frame n's band and what can be sampled in m. The search starts within 6 pixels and each of the
 * six steps before the last sample adds at most 2 per axis. A perspective transform without a pole
 * takes the corners to the extremes. Leave room for the bilinear taps and coordinate rounding. */
export const areasOf = (side: Side, a: Matrix, search: boolean): { own: Area, other: Area } => {
  const width = BAND + Number(search)
  const band = (d: number): Area => [side === 1 ? W - d : 0, side === 3 ? H - d : 0, side < 2 ? d : W, side < 2 ? H : d]
  const own = band(width), [l, t, w, h] = band(BAND)
  const pad = search ? 18 : 0
  let x0 = W - 1, y0 = H - 1, x1 = 0, y1 = 0
  for (const x of [l - pad, l + w - 1 + pad]) for (const y of [t - pad, t + h - 1 + pad]) {
    const z = a[6]! * x + a[7]! * y + a[8]!
    if (!(z > 0)) return { own, other: [0, 0, W, H] }
    const sx = (a[0]! * x + a[1]! * y + a[2]!) / z, sy = (a[3]! * x + a[4]! * y + a[5]!) / z
    x0 = Math.min(x0, Math.floor(sx) - 1)
    x1 = Math.max(x1, Math.ceil(sx) + 1)
    y0 = Math.min(y0, Math.floor(sy) - 1)
    y1 = Math.max(y1, Math.ceil(sy) + 1)
  }
  x0 = Math.max(0, x0)
  y0 = Math.max(0, y0)
  return { own, other: [x0, y0, Math.min(W, x1 + 1) - x0, Math.min(H, y1 + 1) - y0] }
}

/** Live fits can ignore differences below this limit in codes. Leave one full unit
 * of the three-decimal rounding for the mismatch and the float32 uniform. */
export const seamCutoff = (tau: number) => f32(SEEN * tau - 0.001)

/** Four floats per piece, mismatch, displacement (-1 unreadable, -2 below noise), cover and a completion stamp. */
export const BAND_WORDS = 4 * PIECES_PER_SIDE
export type Reading = Pair & { pieces: Pick<Piece, 'mismatch' | 'reading' | 'searched'>[] }

/** The readings of those of `pairs` that are `wanted`. A live search can omit a fit only when its rounded mismatch
 * cannot affect any setting. Diagnostics omit the noise limit in codes and require a full result for each piece. */
export const readBands = (pairs: readonly Pair[], words: Float32Array, searched: boolean, tau = 0, wanted = pairs): Reading[] => {
  const keys = new Set(wanted.map(keyOf))
  return pairs.flatMap((pair, i) => {
    if (!keys.has(keyOf(pair))) return []
    const pieces = startsOf(pair.side).map((_, j) => {
      const index = i * PIECES_PER_SIDE + j, at = 4 * index
      if (words[at + 3] !== index + 1) throw new Error(`gate: seam piece ${index} unwritten`)
      const miss = words[at]!, shift = words[at + 1]!, cover = words[at + 2]!
      if (!Number.isFinite(miss) || miss < 0) throw new Error(`gate: invalid seam mismatch ${miss}`)
      if (!Number.isInteger(cover) || cover < 0 || cover > LENGTH * BAND) throw new Error(`gate: invalid seam cover ${cover}`)
      const mismatch = Number(pyFixed(miss, 3))
      const omitted = shift === -2 && searched && miss < seamCutoff(tau) && mismatch <= SEEN * tau
      if (!omitted && shift !== -1 && !(searched && Number.isFinite(shift) && shift >= 0 && cover >= LENGTH * BAND / 2)) {
        throw new Error(`gate: invalid seam reading ${shift}`)
      }
      return { mismatch, reading: shift < 0 ? null : Number(pyFixed(shift, 4)), searched }
    })
    return [{ ...pair, pieces }]
  })
}

/** Join the depth of one output's fill with the reading shared by every output of frame n. */
export const matchOf = (readings: readonly Reading[], n: number, p: Fill): Fill & Piece => {
  const band = readings.find((q) => q.n === n && q.m === p.m && q.side === p.side)
  const piece = band?.pieces[startsOf(p.side).indexOf(p.start)]
  if (!piece) throw new Error(`gate: missing seam of frames ${n} and ${p.m}, side ${p.side}, start ${p.start}`)
  return { ...p, ...piece }
}
