/** The chains (analysis1 spec 2.3, slice 3): tracks._chains of the reference at 2d1ec49 (its _follow, _fit, _speeds,
 * _agree, _join, _merge, _owned, _rigid), every decision on the host in doubles, over what the card measures (`Ops`:
 * src/link/card.ts on the card, a replay of the reference's own answers in the node tests). The contract, function by
 * function, with every tie and number width: out/agents/link1/browser.md. Functions and plain data. */

import type { Matrix } from '../seeds/host.ts'

import { f32, power } from '../host.ts'
import { IDENTITY_MATRIX, shift } from '../seeds/host.ts'
import { tapOn } from '../stages.ts'

/** The reference's constants of the chains, by name (tracks.py and the defaults of its functions). */
export const REF = {
  CELL: 4,
  SEED: 0.004,
  CHAIN: 3,
  SUPPORT: 0.001,
  WEAK: 0.0005, // under it a chain is never solved, not even beside a track (src/analyse/shadow.ts `secondaryOf`)
  GAP: 4, // _follow's gap: redraws in a row
  STILL: 8, // _follow's still: pairs without a move
  AGREE_GAP: 10, // _agree's gap
  RATIO: 0.8, // _rigid's ratio
  KEEP: 0.9, // the region of a picked pair: max(region * 0.9, decisive)
  SLIVER: 0.1, // the region's least: max(1, 0.1 * the seed's decisive sum)
  POINTS: 518400,
}

export type State = 'hold' | 'move' | 'redraw'
export const HOLD: State = 'hold', MOVE: State = 'move', REDRAW: State = 'redraw'
const STATES: State[] = [HOLD, REDRAW, MOVE]

/** A track followed from one seed: per pair its state, the candidate of each move, the region of the pair's first
 * frame (an `R` of the ops: a card buffer, or the host's array). Maps keep the reference's insertion order. */
export type Chain<R> = { states: Map<number, State>, picks: Map<number, number>, regions: Map<number, R> }

/** One linked pair as the chains read it: its candidates' matrices (0 the identity) and supports (float32 shares). */
export type LinkPair = { matrices: Matrix[], supports: number[] }

/** A reading asked of the card on pair q: the region of frame q (`seen`), the motion `base` (the identity when null)
 * against each of `ms`. Its answer per motion: _vote's four numbers. */
export type Ask<R> = { seen: R, base: Matrix | null, ms: Matrix[] }
export type Question<R> = { q: number, region: R, asks: Ask<R>[] }
export type Answer = { sum: number, answers: number[][][] }

type OwnedJob = { q: number, own: Matrix, others: Matrix[], hold: boolean }
type Counts = [number, number]

/** What the card does for the chains. Regions are handles the card keeps; `ask` is the one read-back of a pair: the
 * f32 sum of `region` and every ask's numbers. */
export type Ops<R> = {
  /** Only accepted chains are needed. Omit further steps of a provably rejected seed. */
  skipRejected?: boolean
  /** pair q's candidate k's decisive cells as a region, and their sum */
  decisive: (q: number, k: number) => R
  decisiveSum: (q: number, k: number) => number
  /** tracks._carry(region, m, enter): `enter` (0 by default) where the place is not inside */
  carry: (region: R, m: Matrix, enter?: number) => R
  /** max(region * f32(0.9), decisive(q, k)) */
  keep: (region: R, q: number, k: number) => R
  ask: (q: number, region: R, asks: Ask<R>[]) => Promise<Answer>
  /** On a fast card, answer the current question and possible next ones in the same read.
   * With retain, the follow can adopt predicted regions until it discards the rest,
   * asks again or settles. Otherwise only the numerical answers survive the read. */
  ahead?: {
    room: () => number,
    ask: (now: Question<R>, predict: () => Question<R>[], retain?: boolean) => Promise<Answer[]>,
    adopt?: (region: R) => void,
    discard?: () => void,
  }
  /** Ops for one more follow beside those that run, `most` of them at once. Their questions share reads. What a follow
   * makes on its own ops goes with their `settle`, which ends the follow too if it still runs. */
  beside?: { most: () => number, open: () => Ops<R> }
  /** Ownership counts in the order measured. After a batch skip may omit
   * the next few questions, given their starting index and all answers so far. */
  owned: (asks: OwnedJob[], skip?: (at: number, counts: readonly Counts[]) => number) => Promise<Counts[]>
  /** Keep only these regions after a follow. The implementation owns their storage until transfer or disposal. */
  settle: (kept: R[]) => Promise<void>
}

/** A step of a follow as the reference took it: what the tests compare (the tool's `steps`). */
export type Step = {
  q: number, step: 1 | -1, expected: number[], ones: boolean, tol: number, wide: number, off: Map<number, number>,
  cands: number[], m: Matrix, vote: number[], speeds?: number[], back?: number[], explains?: number[], state: State | 'snap back',
}
export type Followed<R> = { chain: Chain<R>, steps: Step[], ends: { forward: string, backward: string } }

const H = 1080, W = 1920
const SIZE: [number, number] = [H, W]
const CORNERS = [[0, 0], [W - 1, 0], [0, H - 1], [W - 1, H - 1]] as const
const maxAbs = (v: number[]) => v.reduce((a, x) => Math.max(a, Math.abs(x)), 0)
const dot = (a: number[], b: number[]) => a.reduce((s, x, i) => s + x * b[i]!, 0)
const sub = (a: number[], b: number[]) => a.map((x, i) => x - b[i]!)

/** A singular or non-finite motion cannot locate a drawing in this shot. */
export const INVALID_MATRIX = new Error('Invalid matrix entry.')

/** Gaussian elimination with partial pivoting in doubles. Reject a singular system before division. */
export const solve = (a: number[][], b: number[]): number[] => {
  const m = a.map((row, i) => [...row, b[i]!]), n = b.length
  for (let c = 0; c < n; c++) {
    let p = c
    for (let r = c + 1; r < n; r++) if (Math.abs(m[r]![c]!) > Math.abs(m[p]![c]!)) p = r
    if (m[p]![c] === 0 || !Number.isFinite(m[p]![c])) throw INVALID_MATRIX
    ;[m[c], m[p]] = [m[p]!, m[c]!]
    for (let r = c + 1; r < n; r++) {
      const f = m[r]![c]! / m[c]![c]!
      for (let k = c; k <= n; k++) m[r]![k] = m[r]![k]! - f * m[c]![k]!
    }
  }
  const x: number[] = []
  for (let r = n - 1; r >= 0; r--) {
    let s = m[r]![n]!
    for (let k = r + 1; k < n; k++) s -= m[r]![k]! * x[k]!
    x[r] = s / m[r]![r]!
  }
  return x
}

/** Fit the four fixed screen corners to their new positions. Fall back to the
 * caller's general solve on a degenerate pivot or nonfinite result. */
export const screenFit = (
  x0: number, y0: number, x1: number, y1: number, x2: number, y2: number, x3: number, y3: number,
): Matrix | undefined => {
  const w = W - 1, h = H - 1
  // The fixed pivots at right, bottom and origin reduce the far corner
  // to these two equations. Round each product before subtraction.
  const xw = -x1 * w, xh = -x2 * h, yw = -y1 * w, yh = -y2 * h
  let a = -x3 * w - xw, b = -x3 * h - xh, c = x3 - x1 - x2 + x0
  let d = -y3 * w - yw, e = -y3 * h - yh, f = y3 - y1 - y2 + y0
  if (Math.abs(d) > Math.abs(a)) {
    ;[a, d] = [d, a]
    ;[b, e] = [e, b]
    ;[c, f] = [f, c]
  }
  if (a === 0 || !Number.isFinite(a)) return
  const ratio = d / a
  const pivot = e - ratio * b
  if (pivot === 0 || !Number.isFinite(pivot)) return
  const v = (f - ratio * c) / pivot, u = (c - b * v) / a
  const xx = (x1 - x0 - xw * u) / w, xy = (x2 - x0 - xh * v) / h
  const yx = (y1 - y0 - yw * u) / w, yy = (y2 - y0 - yh * v) / h
  if (Number.isFinite(xx) && Number.isFinite(xy) && Number.isFinite(yx) && Number.isFinite(yy)) {
    return [xx, xy, x0, yx, yy, y0, u, v, 1]
  }
}

/** tracks._motion: the homography taking the screen corners to corners + `s` (`_from_corners`, its m22 1). */
export const motionOf = (s: number[]): Matrix => {
  const w = W - 1, h = H - 1
  const x0 = 0 + s[0]!, y0 = 0 + s[1]!, x1 = w + s[2]!, y1 = 0 + s[3]!
  const x2 = 0 + s[4]!, y2 = h + s[5]!, x3 = w + s[6]!, y3 = h + s[7]!
  const direct = screenFit(x0, y0, x1, y1, x2, y2, x3, y3)
  if (direct) return direct
  // Nonfinite coordinates also affect the products by zero in the full system.
  const rows: number[][] = [], rhs: number[] = []
  CORNERS.forEach(([i, j], k) => {
    const x = i + s[2 * k]!, y = j + s[2 * k + 1]!
    rows.push([i, j, 1, 0, 0, 0, -x * i, -x * j], [0, 0, 0, i, j, 1, -y * i, -y * j])
    rhs.push(x, y)
  })
  return [...solve(rows, rhs), 1]
}

/** A 3 x 3 inverse by Gauss-Jordan with partial pivoting in doubles. Reject a zero or non-finite pivot. */
export const inverse = (m: Matrix): Matrix => {
  if (m[0] === 1 && m[4] === 1 && m[8] === 1 && m[1] === 0 && m[3] === 0 &&
    m[6] === 0 && m[7] === 0 && Number.isFinite(m[2]) && Number.isFinite(m[5])) {
    return [1, 0, 0 - m[2]!, 0, 1, 0 - m[5]!, 0, 0, 1]
  }
  const a = [
    [m[0]!, m[1]!, m[2]!, 1, 0, 0],
    [m[3]!, m[4]!, m[5]!, 0, 1, 0],
    [m[6]!, m[7]!, m[8]!, 0, 0, 1],
  ]
  for (let c = 0; c < 3; c++) {
    let p = c
    for (let r = c + 1; r < 3; r++) if (Math.abs(a[r]![c]!) > Math.abs(a[p]![c]!)) p = r
    ;[a[c], a[p]] = [a[p]!, a[c]!]
    const d = a[c]![c]!
    if (d === 0 || !Number.isFinite(d)) throw INVALID_MATRIX
    for (let k = 0; k < 6; k++) a[c]![k] = a[c]![k]! / d
    for (let r = 0; r < 3; r++) {
      if (r === c) continue
      const f = a[r]![c]!
      for (let k = 0; k < 6; k++) a[r]![k] = a[r]![k]! - f * a[c]![k]!
    }
  }
  return [a[0]![3]!, a[0]![4]!, a[0]![5]!, a[1]![3]!, a[1]![4]!, a[1]![5]!, a[2]![3]!, a[2]![4]!, a[2]![5]!]
}

export const mul = (a: Matrix, b: Matrix): Matrix => {
  const out: number[] = []
  for (let r = 0; r < 9; r += 3) {
    for (let c = 0; c < 3; c++) out.push(a[r]! * b[c]! + a[r + 1]! * b[3 + c]! + a[r + 2]! * b[6 + c]!)
  }
  return out
}

/** tracks._finer(m, f): S m S^-1 with S = [[f, 0, (f - 1) / 2], [0, f, (f - 1) / 2], [0, 0, 1]]. */
export const finer = (m: Matrix, f: number): Matrix => {
  const t = (f - 1) / 2
  const s: Matrix = [f, 0, t, 0, f, t, 0, 0, 1]
  // The three working grids have diagonal scales and exact offsets.
  const back = f === 0.125 || f === 0.5 || f === 2
    ? [1 / f, 0, (0 - t) / f, 0, 1 / f, (0 - t) / f, 0, 0, 1]
    : inverse(s)
  return mul(mul(s, m), back)
}

/** numpy.polyfit(x, y, deg) for columns y (each a vector of 8): the Vandermonde columns scaled to unit norm, least
 * squares by Householder QR in doubles (numpy: LAPACK gelsd), then unscaled; coefficients from the highest power down. */
export const polyfit = (x: number[], ys: number[][], deg: number): number[][] => {
  const order = deg + 1
  // (pin1) the powers by ordered products: deg is 1 or 2 where fit calls it, so each is xi, or xi xi correctly rounded
  const r = x.map((xi) => {
    if (deg === 1) return [xi, 1]
    if (deg === 2) return [xi * xi, xi, 1]
    return Array.from({ length: order }, (_, j) => power(xi, deg - j))
  })
  const scale: number[] = []
  for (let j = 0; j < order; j++) {
    let sum = 0
    for (const row of r) sum += row[j]! * row[j]!
    scale.push(Math.sqrt(sum))
  }
  for (const row of r) for (let j = 0; j < order; j++) row[j] = row[j]! / scale[j]!
  const n = x.length, cols = ys[0]!.length
  const qt = ys.map((y) => [...y])
  const v: number[] = []
  for (let k = 0; k < order; k++) {
    let norm = 0
    for (let i = k; i < n; i++) norm += r[i]![k]! * r[i]![k]!
    norm = Math.sqrt(norm)
    if (norm === 0) continue
    const alpha = r[k]![k]! > 0 ? -norm : norm
    let vv = 0
    for (let i = k; i < n; i++) {
      v[i] = i === k ? r[i]![k]! - alpha : r[i]![k]!
      vv += v[i]! * v[i]!
    }
    if (vv === 0) continue
    for (let j = k; j < order; j++) {
      let s = 0
      for (let i = k; i < n; i++) s += v[i]! * r[i]![j]!
      for (let i = k; i < n; i++) r[i]![j] = r[i]![j]! - (2 * s / vv) * v[i]!
    }
    for (let c = 0; c < cols; c++) {
      let s = 0
      for (let i = k; i < n; i++) s += v[i]! * qt[i]![c]!
      for (let i = k; i < n; i++) qt[i]![c] = qt[i]![c]! - (2 * s / vv) * v[i]!
    }
  }
  qt.length = order
  for (let j = order - 1; j >= 0; j--) {
    const row = qt[j]!
    for (let k = j + 1; k < order; k++) {
      const x = r[j]![k]!, later = qt[k]!
      for (let c = 0; c < cols; c++) row[c]! -= x * later[c]!
    }
    for (let c = 0; c < cols; c++) row[c]! /= r[j]![j]!
  }
  for (let j = 0; j < order; j++) {
    const row = qt[j]!
    for (let c = 0; c < cols; c++) row[c]! /= scale[j]!
  }
  return qt
}

const valueAt = (coef: number[][], q: number) => {
  // sum(c * q ** k for k, c in enumerate(coef[::-1])): from 0, the constant first
  const out = [0, 0, 0, 0, 0, 0, 0, 0]
  for (let k = 0; k < coef.length; k++) {
    const c = coef[coef.length - 1 - k]!, w = power(q, k)
    for (let i = 0; i < 8; i++) out[i] = out[i]! + c[i]! * w
  }
  return out
}

// The two-move fit uses the same scaled Householder reflections as
// polyfit. Keep the second reflection and the leading zeros in the sums.
const constantNorm = Math.sqrt(2)
const lineAt = (x: number, y: number, a: number[], b: number[], q: number) => {
  const scale = Math.sqrt(x * x + y * y)
  const u = x / scale, v = y / scale, one = 1 / constantNorm
  const norm = Math.sqrt(u * u + v * v)
  const h = u - (u > 0 ? -norm : norm)
  const vv = h * h + v * v
  const r00 = u - (2 * (0 + h * u + v * v) / vv) * h
  const change = 2 * (0 + h * one + v * one) / vv
  const r01 = one - change * h, last = one - change * v
  const length = Math.sqrt(last * last)
  const z = last - (last > 0 ? -length : length)
  const zz = z * z
  if (vv === 0 || zz === 0) return valueAt(polyfit([x, y], [a, b], 1), q)
  const r11 = last - (2 * (0 + z * last) / zz) * z
  const out: number[] = []
  for (let i = 0; i < 8; i++) {
    const projection = 2 * (0 + h * a[i]! + v * b[i]!) / vv
    const first = a[i]! - projection * h, second = b[i]! - projection * v
    const intercept = (second - (2 * (0 + z * second) / zz) * z) / r11
    const slope = (first - r01 * intercept) / r00
    out.push(0 + intercept / constantNorm + slope / scale * q)
  }
  return out
}

type States = Pick<Map<number, State>, 'get'>

/** tracks._fit: the motion expected at pair q from the moves, and whether it moves on ones there. */
export const fit = (moves: Map<number, number[]>, q: number, states?: States, most = 2): { expected: number[], ones: boolean } => {
  if (moves.size === 1 && !moves.has(q)) return { expected: moves.values().next().value!, ones: false }
  // Keep only the closest two or four on each side. The QR fit still reads them in time order.
  const before: number[] = [], after: number[] = []
  for (const p of moves.keys()) {
    if (p === q) continue
    const side = p < q ? before : after
    const d = Math.abs(p - q)
    let i = side.length
    if (i === most) {
      if (d >= Math.abs(side[i - 1]! - q)) continue
      i--
    }
    while (i > 0 && d < Math.abs(side[i - 1]! - q)) {
      side[i] = side[i - 1]!
      i--
    }
    side[i] = p
  }
  before.reverse()
  const near = [...before, ...after]
  let ones = before.length > 0 && after.length > 0
  if (!ones && near.length > 1) {
    ones = true
    for (let p = near[0]!; p < near.at(-1)!; p++) if (!near.includes(p) && states?.get(p) !== REDRAW) { ones = false; break }
  }
  if (!ones) return { expected: moves.get(before.length ? before.at(-1)! : after[0]!)!, ones: false }
  if (near.length === 2) {
    const x = near[0]!, y = near[1]!
    return { expected: lineAt(x, y, moves.get(x)!, moves.get(y)!, q), ones }
  }
  const coef = polyfit(near, near.map((p) => moves.get(p)!), Math.min(before.length && after.length ? 2 : 1, near.length - 1))
  return { expected: valueAt(coef, q), ones }
}

/** Sample a fixed set of moves. Within one open interval, the nearest
 * two moves on either side and their polynomial remain unchanged. */
export const samplerOf = (moves: Map<number, number[]>) => {
  const keys = [...moves.keys()].sort((a, b) => a - b)
  let i = 0, coef: number[][] | undefined
  return (q: number) => {
    if (!coef || !(keys[i - 1]! < q && q < keys[i]!)) {
      if (!(keys[0]! < q && q < keys.at(-1)!) || moves.has(q)) return fit(moves, q).expected
      while (i > 0 && keys[i - 1]! > q) i--
      while (i < keys.length && keys[i]! < q) i++
      const near = keys.slice(Math.max(0, i - 2), i + 2)
      coef = polyfit(near, near.map((p) => moves.get(p)!), Math.min(2, near.length - 1))
    }
    return valueAt(coef, q)
  }
}

const endOf = (q: number, n: number, misses: number, last: number) => {
  if (q < 0 || q >= n) return 'edge'
  if (misses >= REF.GAP) return 'redraws'
  if (Math.abs(q - last) > REF.STILL) return 'still'
  return ''
}

/** A speed change keeps at least a quarter of the travel along the prior step.
 * Test the remaining displacement at every corner against the sideways tolerance. */
export const followsDirection = (step: number[], prior: number[], tolerance: number) => {
  const along = dot(step, prior) / Math.max(dot(prior, prior), 1e-9)
  return along >= 0.25 && maxAbs(step.map((x, i) => x - along * prior[i]!)) < tolerance
}

/** The candidates that belong to a chain. */
type Used = { has: (q: number, c: number) => boolean, nearest?: (q: number, c: number) => void }

// Only the membership of a candidate changes during a chain search. The
// matrices and their eight corner shifts are fixed for this call.
type Candidates = { cs: Matrix[], shifts: number[][], finite: boolean }
const candidatesOf = (pairs: LinkPair[]) => {
  const seen: Candidates[] = []
  return (q: number) => {
    const cached = seen[q]
    if (cached) return cached
    const cs = pairs[q]!.matrices, shifts = cs.map(shift)
    const finite = shifts.every(s => s.every(Number.isFinite))
    const pair = { cs, shifts, finite }
    seen[q] = pair
    return pair
  }
}

type Move = { q: number, shift: number[] }
type Trend = { last: Move, prior?: Move }

// The two nearest moves lie on the same side of every outward question.
// A hold between them leaves only the nearer one in the prediction.
const moved = (from: Trend, q: number, shift: number[], misses: number): Trend => ({
  last: { q, shift }, prior: Math.abs(q - from.last.q) === misses + 1 ? from.last : undefined,
})

const trendAt = ({ last, prior }: Trend, q: number) => {
  if (!prior) return { expected: last.shift, ones: false }
  const a = last.q < prior.q ? last : prior, b = last.q < prior.q ? prior : last
  return { expected: lineAt(a.q, b.q, a.shift, b.shift, q), ones: true }
}

/** The motion expected at pair q and the free candidate nearest it: what a step can move with, before any reading. */
const nearestOf = (pair: Candidates, q: number, used: Used, strict: boolean, trend: Trend, details: boolean) => {
  const { expected, ones } = trendAt(trend, q)
  const big = maxAbs(expected)
  const tol = 1 + 0.05 * big, wide = 2 + big
  const { cs, shifts } = pair
  const off = details ? new Map<number, number>() : undefined
  let first = -1, best = Infinity
  for (let c = 1; c < cs.length; c++) {
    if (used.has(q, c)) continue
    const s = shifts[c]!
    let distance = 0
    for (let i = 0; i < s.length; i++) {
      distance = Math.max(distance, Math.abs(s[i]! - expected[i]!))
      if (!off && first >= 0 && distance >= best) break
    }
    off?.set(c, distance)
    if (first < 0 || distance < best) { first = c; best = distance }
  }
  const close = first >= 0 && best < (ones || strict ? tol : wide)
  // Removing a more distant candidate cannot change the nearest one.
  // A strict miss can hide a speed change. A non-strict miss rules out all others.
  if (used.nearest) {
    // Dropping a loser can expose a NaN as the first distance. No later
    // candidate can beat it. Check all corners even after an early cutoff.
    if (!pair.finite || !Number.isFinite(big)) {
      for (let c = 1; c < cs.length; c++) used.nearest(q, c)
    } else if (first >= 0 && (close || strict)) used.nearest(q, first)
  }
  let speedsAsk = false
  if (first >= 0 && !close && strict) {
    speedsAsk = followsDirection(shifts[first]!, trend.last.shift, tol)
  }
  return { expected, ones, tol, wide, off, cs, first, close, speedsAsk }
}

const planOf = (pair: Candidates, q: number, near: ReturnType<typeof nearestOf>, expectedMotion: Matrix) => {
  const { expected, ones, tol, wide, off, cs, first, close, speedsAsk } = near
  const back: number[] = []
  const threshold = -0.5 * dot(expected, expected)
  const ms = [close || speedsAsk ? cs[first]! : expectedMotion]
  if (speedsAsk) ms.push(expectedMotion)
  for (let c = 1; c < cs.length; c++) if (dot(pair.shifts[c]!, expected) < threshold) {
    back.push(c)
    ms.push(cs[c]!)
  }
  return { expected, ones, tol, wide, off, cs, first, close, speedsAsk, q, expectedMotion, back, ms, slots: 1 + ms.length + Number(speedsAsk) }
}
type Plan = ReturnType<typeof planOf>
type Regions<R> = { here: R, next: R }
type Reading<R> = { plan: Plan, answer: Answer, seen?: R, prior?: Regions<R>, next?: Map<State, Reading<R>> }

/** A step that may have to be read: where the pass stands then, and how it came there. */
type Row<R> = {
  plan: Plan, trend: Trend, previous: State, older?: State, misses: number, chance: number,
  from?: Row<R>, region?: R, seen?: R, prior?: Regions<R>, reading?: Reading<R>,
}

const stateIndex = (state?: State) => state === HOLD ? 1 : state === REDRAW ? 2 : state === MOVE ? 3 : 0

/** How often each state has followed the same two states in this shot, with and without a candidate near by. */
export type Odds = Map<number, Record<State, number>>
const oddsOf = (odds: Odds, plan: Plan, previous: State, older?: State) => {
  const kind = plan.close ? 2 : plan.speedsAsk ? 1 : 0
  const key = (kind * 4 + stateIndex(previous)) * 4 + stateIndex(older)
  let found = odds.get(key)
  if (!found) odds.set(key, found = { hold: 1, move: 1, redraw: 1 })
  return found
}
/** A read takes the steps this likely along: 0.2 asks the card for no more than single paths of four did, and 0.1 for a
 * quarter more to save a tenth of the reads (41 shots of five episodes, web/NOTES.md). */
const LIKELY = 0.2

// An optional branch can collapse even when the move actually measured is sound.
// Leave the next pair to the ordinary read if this branch is ever selected.
const predicted = <T>(compute: () => T) => {
  try {
    return compute()
  } catch (error) {
    if (error !== INVALID_MATRIX) throw error
    return undefined
  }
}

const questionOf = <R>(ops: Ops<R>, step: 1 | -1, region: R, plan: Plan): Question<R> => {
  const seen = step === 1 ? region : ops.carry(region, inverse(plan.expectedMotion))
  const asks: Ask<R>[] = [{ seen, base: null, ms: plan.ms }]
  if (plan.speedsAsk) asks.push({ seen, base: plan.expectedMotion, ms: [plan.cs[plan.first]!] })
  return { q: plan.q, region, asks }
}

const advance = <R>(ops: Ops<R>, step: 1 | -1, region: R, q: number, motion: Matrix, pick?: number, seen?: R) => {
  if (step === -1) region = seen ?? ops.carry(region, inverse(motion))
  if (pick !== undefined) region = ops.keep(region, q, pick)
  return { here: region, next: step === 1 ? ops.carry(region, motion) : region }
}

const motionFor = (plan: Plan, state: State) => state === HOLD ? IDENTITY_MATRIX : state === MOVE ? plan.cs[plan.first]! : plan.expectedMotion

/** tracks._follow: the chain from candidate k0 of pair p0, forwards then backwards.
 * A retry at an existing end follows only its outward direction. A chain is worth following only if it comes to
 * `needed` moves: once no pair in reach has a candidate to move with and it has fewer, the follow ends where it is.
 * Without details keep the decisions and regions but no per-step log. */
export const follow = <R>(
  ops: Ops<R>, pairs: LinkPair[], p0: number, k0: number,
  keys: { has: (key: string) => boolean, nearest?: (key: string) => void }, strict: boolean,
  outward?: 1 | -1, needed = 0, odds: Odds = new Map(), candidates = candidatesOf(pairs), details = true,
): Promise<Followed<R>> => followFrom(ops, pairs, p0, k0, {
  has: (q, c) => keys.has(`${q} ${c}`),
  nearest: (q, c) => keys.nearest?.(`${q} ${c}`),
}, strict, outward, needed, odds, candidates, details)

const followFrom = async <R>(
  ops: Ops<R>, pairs: LinkPair[], p0: number, k0: number, used: Used, strict: boolean,
  outward: 1 | -1 | undefined, needed: number, odds: Odds, candidates: ReturnType<typeof candidatesOf>, details: boolean,
): Promise<Followed<R>> => {
  const seed = { q: p0, shift: candidates(p0).shifts[k0]! }
  let trend: Trend = { last: seed }, reverse: Trend = trend
  const states = new Map<number, State>([[p0, MOVE]]), picks = new Map<number, number>([[p0, k0]])
  const regions = new Map<number, R>([[p0, ops.decisive(p0, k0)]])
  const least = Math.max(1.0, REF.SLIVER * ops.decisiveSum(p0, k0))
  const steps: Step[] = []
  const adopt = ops.ahead?.adopt
  const ends = { forward: '', backward: '' }
  let left = p0, right = p0
  let prior: { expected: number[], m: Matrix } | undefined
  const planAt = (q: number, trend: Trend, known?: ReturnType<typeof nearestOf>) => {
    const pair = candidates(q)
    const near = known ?? nearestOf(pair, q, used, strict, trend, details)
    const { expected } = near
    if (expected !== prior?.expected) prior = { expected, m: motionOf(expected) }
    return planOf(pair, q, near, prior.m)
  }
  // Holds and redraws leave the fit unchanged. A competing pick already asked about invalidates the whole follow.
  const reachable = new Map<number, ReturnType<typeof nearestOf>>()
  let onward: Map<number, boolean> | undefined
  const mayMove = (q: number, step: 1 | -1, trend: Trend, known?: typeof reachable, needTwo = false): boolean => {
    for (; !endOf(q, pairs.length, 0, trend.last.q); q += step) {
      if (pairs[q]!.matrices.length === 1) continue
      let near = known?.get(q)
      if (!near) {
        near = nearestOf(candidates(q), q, used, strict, trend, details && !!known)
        known?.set(q, near)
      }
      if (!near.close && !near.speedsAsk) continue
      if (!needTwo) return true
      // Before the first move the trend is the seed alone. A hold drops
      // the seed from the new fit. Only consecutive redraws keep it.
      let enough = onward?.get(q)
      if (enough === undefined) {
        const next = { q, shift: candidates(q).shifts[near.first]! }
        const another = (line: boolean) =>
          mayMove(q + step, step, { last: next, prior: line ? seed : undefined }) ||
          (step === 1 && mayMove(p0 - 1, -1, { last: seed, prior: line ? next : undefined }))
        const gap = Math.abs(q - p0)
        enough = (gap > 1 && another(false)) || (gap <= REF.GAP && another(true))
        ;(onward ??= new Map()).set(q, enough)
      }
      if (enough) return true
    }
    return false
  }
  // A refused path could still have encountered an invalid vote or
  // carry before its only possible move. In doubt measure it as usual.
  const safe = () => predicted(() => {
    const finite = (m: Matrix) => {
      if (m.length !== 9) return false
      for (const x of m) if (!Number.isFinite(f32(x))) return false
      return true
    }
    const valid = (m: Matrix) => {
      const inv = inverse(m)
      return finite(m) && finite(finer(inv, 0.125)) && finite(finer(inverse(inv), 0.125))
    }
    if (!valid(motionOf(seed.shift))) return false
    for (const near of reachable.values()) {
      if (!near.cs.every(finite)) return false
      if ((near.close || near.speedsAsk) && !valid(near.cs[near.first]!)) return false
    }
    return true
  })
  for (const step of [1, -1] as const) {
    if (outward && outward !== step) continue
    let region = step === 1 ? ops.carry(ops.decisive(p0, k0), pairs[p0]!.matrices[k0]!) : ops.decisive(p0, k0)
    if (step === -1) trend = reverse
    let q = p0 + step, misses = 0
    let why = ''
    let pending: Reading<R> | undefined
    /** The step after `from` if it comes to `state`. */
    const after = (from: Row<R>, state: State, chance: number, rows: Row<R>[]): Row<R> | undefined => {
      const at = from.plan.q, q = at + step
      const misses = state === REDRAW ? from.misses + 1 : 0
      if (endOf(q, pairs.length, misses, state === MOVE ? at : from.trend.last.q)) return undefined
      const trend = state === MOVE ? moved(from.trend, at, candidates(at).shifts[from.plan.first]!, from.misses) : from.trend
      // Holds and redraws can reach the same pair with the same trend.
      // Share only the plan. Each branch retains its own history and region.
      let plan: Plan | undefined
      if (state !== MOVE) for (const row of rows) {
        if (row.trend === trend && row.plan.q === q) { plan = row.plan; break }
      }
      if (!plan) {
        plan = predicted(() => planAt(q, trend, trend === rows[0]!.trend ? reachable.get(q) : undefined))
        if (!plan) return undefined
        for (const m of plan.ms) for (let i = 0; i < m.length; i++) if (!Number.isFinite(f32(m[i]!))) return undefined
      }
      return { plan, trend, previous: state, older: from.previous, misses, chance, from }
    }
    const read = async (): Promise<Reading<R>> => {
      const plan = planAt(q, trend, reachable.get(q))
      const now = questionOf(ops, step, region, plan)
      const seen = adopt && step === -1 ? now.asks[0]!.seen : undefined
      const room = ops.ahead?.room() ?? 0
      if (plan.slots >= room) return { plan, seen, answer: await ops.ask(q, region, now.asks) }
      // The likeliest steps from here share the read, whatever path they lie on.
      const rows: Row<R>[] = [{
        plan, trend, previous: states.get(q - step)!, older: states.get(q - 2 * step), misses, chance: 1, region, seen,
      }]
      const open: { from: Row<R>, state: State, chance: number }[] = []
      let slots = plan.slots
      for (let from = rows[0]; from && slots < room;) {
        const seen = oddsOf(odds, from.plan, from.previous, from.older), canMove = from.plan.close || from.plan.speedsAsk
        const all = seen.hold + seen.redraw + (canMove ? seen.move : 0)
        for (const state of STATES) {
          const chance = from.chance * seen[state] / all
          if (chance >= LIKELY && (state !== MOVE || canMove)) {
            // Remove from the end. Insert before ties so the oldest wins.
            let i = open.length
            while (i > 0 && chance <= open[i - 1]!.chance) {
              open[i] = open[i - 1]!
              i--
            }
            open[i] = { from, state, chance }
          }
        }
        from = undefined
        while (!from && open.length) {
          const next = open.pop()!
          const row = after(next.from, next.state, next.chance, rows)
          if (!row || slots + row.plan.slots > room) continue
          slots += row.plan.slots
          rows.push(row)
          from = row
        }
      }
      if (rows.length === 1) return { plan, seen, answer: await ops.ask(q, region, now.asks) }
      const answers = await ops.ahead!.ask(now, () => predicted(() => rows.slice(1).map((row) => {
        const { plan, region, seen } = row.from!
        const advanced = advance(ops, step, region!, plan.q, motionFor(plan, row.previous),
          row.previous === MOVE ? plan.first : undefined, row.previous === REDRAW ? seen : undefined)
        row.region = advanced.next
        const question = questionOf(ops, step, row.region, row.plan)
        if (adopt && step === -1) row.seen = question.asks[0]!.seen
        if (adopt) row.prior = advanced
        return question
      })) ?? [], !!adopt)
      answers.forEach((answer, i) => {
        const row = rows[i]!
        row.reading = { plan: row.plan, answer, prior: row.prior, seen: row.seen }
        if (row.from) (row.from.reading!.next ??= new Map()).set(row.previous, row.reading)
      })
      return rows[0]!.reading!
    }
    for (;;) {
      why = endOf(q, pairs.length, misses, trend.last.q)
      if (!why && picks.size < needed) {
        const two = !!ops.skipRejected && needed === 3 && picks.size === 1 && !outward && !pending
        const possible = (second: boolean) => mayMove(q, step, trend, reachable, second) ||
          (step === 1 && !outward && mayMove(p0 - 1, -1, reverse, reachable, second))
        if (!possible(two) && (!two || !onward || safe() || !possible(false))) why = 'short'
      }
      if (why) break
      const current: Reading<R> = pending ?? await read()
      const { expected, ones, tol, wide, off, cs, first, close, speedsAsk, expectedMotion, back } = current.plan
      const { sum, answers } = current.answer
      if (!(sum > least)) { why = 'sliver'; break }
      const speeds = speedsAsk ? answers[1]![0]! : undefined
      const matched = close || (!!speeds && speeds[2]! < 1 / 3 && speeds[3]! >= 0.1)
      const vote = matched || !speedsAsk ? answers[0]![0]! : answers[0]![1]!
      const m = matched ? cs[first]! : expectedMotion
      const rec: Step | undefined = off && { q, step, expected, ones, tol, wide, off, cands: matched ? [first] : [], m, vote, state: REDRAW }
      if (rec) {
        if (speeds) rec.speeds = speeds
        steps.push(rec)
      }
      let motion: Matrix
      if (vote[2]! >= 0.5 && vote[0]! >= 0.75) {
        states.set(q, HOLD)
        motion = IDENTITY_MATRIX
        misses = 0
      } else if (matched && vote[1]! >= 0.5) {
        states.set(q, MOVE)
        picks.set(q, first)
        motion = m
        trend = moved(trend, q, candidates(q).shifts[first]!, misses)
        // The first forward move can also set the slope when returning past the seed.
        if (step === 1 && trend.prior === seed) reverse = { last: seed, prior: trend.last }
        misses = 0
        reachable.clear()
      } else {
        if (rec) rec.back = back
        if (back.length) {
          const explains = answers[0]!.slice(speedsAsk ? 2 : 1).map((v) => v[1]!)
          if (rec) rec.explains = explains
          if (Math.max(...explains) >= Math.max(0.5, vote[1]!)) {
            if (rec) rec.state = 'snap back'
            why = 'snap back'
            break
          }
        }
        states.set(q, REDRAW)
        motion = expectedMotion
        misses++
      }
      const state = states.get(q)!
      if (rec) rec.state = state
      oddsOf(odds, current.plan, states.get(q - step)!, states.get(q - 2 * step))[state]++
      pending = current.next?.get(state)
      // The selected child was advanced from this exact state. On a backward
      // redraw even a missed prediction already carried the expected motion for the vote.
      const r = pending?.prior ?? advance(ops, step, region, q, motion, picks.get(q), state === REDRAW ? current.seen : undefined)
      if (adopt && (pending?.prior || (state === REDRAW && current.seen !== undefined))) {
        adopt(r.here)
        if (r.next !== r.here) adopt(r.next)
      }
      regions.set(q, r.here)
      region = r.next
      q += step
    }
    ops.ahead?.discard?.()
    ends[step === 1 ? 'forward' : 'backward'] = why
    const last = trend.last.q
    // Keep a tail only when it consists entirely of redraws reaching the shot edge.
    if (step === 1) right = q === pairs.length && q - last - 1 === misses ? q - 1 : last
    else left = q === -1 && last === misses ? 0 : last
  }
  const sorted = new Map<number, State>()
  for (let q = left; q <= right; q++) sorted.set(q, states.get(q)!)
  return { chain: { states: sorted, picks, regions }, steps, ends }
}

/** tracks._agree: whether two chains follow one track. */
export const agree = <R>(a: Chain<R>, b: Chain<R>, pairs: LinkPair[], gap = REF.AGREE_GAP) => {
  let shared = 0, close = 0
  // Iterate the smaller set while retaining the first chain as the tolerance reference.
  const forward = a.picks.size <= b.picks.size
  const scan = forward ? a.picks : b.picks, index = forward ? b.picks : a.picks
  let left = scan.size
  for (const [q, k] of scan) {
    left--
    const other = index.get(q)
    if (other === undefined) continue
    shared++
    const pair = pairs[q]!.matrices
    const x = shift(pair[forward ? k : other]!), y = shift(pair[forward ? other : k]!)
    let diff = 0, size = 0
    for (let i = 0; i < 8; i++) {
      diff = Math.max(diff, Math.abs(x[i]! - y[i]!))
      size = Math.max(size, Math.abs(x[i]!))
    }
    if (diff < 1 + 0.05 * size) close++
    // Treat every unvisited pick as shared, first all far, then all close.
    if (close / (shared + left) >= 0.8) return true
    if ((close + left) / (shared + left) < 0.8) return false
  }
  if (shared) return close / shared >= 0.8
  const a0 = Math.min(...a.picks.keys()), b0 = Math.min(...b.picks.keys())
  const [first, later] = a0 < b0 ? [a.picks, b.picks] : [b.picks, a.picks]
  const q = Math.max(a0, b0)
  if (q - Math.max(...first.keys()) > gap) return false
  const prior = new Map([...first].map(([i, k]) => [i, shift(pairs[i]!.matrices[k]!)]))
  const { expected, ones } = fit(prior, q)
  const next = shift(pairs[q]!.matrices[later.get(q)!]!)
  return maxAbs(sub(next, expected)) < 2 + (ones || later.has(q + 1) ? 0.1 : 1.0) * maxAbs(expected)
}

/** tracks._join: two chains as one, a's states first; the pairs between them redraws. */
export const join = <R>(a: Chain<R>, b: Chain<R>): Chain<R> => {
  const all = [...a.states.keys(), ...b.states.keys()]
  const states = new Map<number, State>()
  const last = Math.max(...all)
  for (let q = Math.min(...all); q <= last; q++) states.set(q, REDRAW)
  for (const [q, s] of b.states) states.set(q, s)
  for (const [q, s] of a.states) states.set(q, s)
  const picks = new Map<number, number>()
  for (const [q, s] of states) if (s === MOVE) picks.set(q, (a.picks.has(q) ? a.picks : b.picks).get(q)!)
  const regions = new Map(b.regions)
  for (const [q, r] of a.regions) regions.set(q, r)
  return { states, picks, regions }
}

/** tracks._merge: chains that follow one track joined, the stronger first. */
export const merge = <R>(chains: Chain<R>[], pairs: LinkPair[], log?: { i: number, j: number, agree: boolean }[]) => {
  const out = [...chains]
  for (let i = out.length - 1; i >= 0; i--) {
    for (let j = out.length - 1; j > i; j--) {
      const ok = agree(out[i]!, out[j]!, pairs)
      log?.push({ i, j, agree: ok })
      if (ok) out[i] = join(out[i]!, out.splice(j, 1)[0]!)
    }
  }
  return out
}

/** The seeds of the chains: every candidate but the identity with support at least SEED, as (support, p, k) sorted
 * descending (Python's reverse sort of the tuples: of equal supports the later pair first, then the later candidate). */
export const seedsOf = (pairs: LinkPair[]) => {
  const out: [number, number, number][] = []
  pairs.forEach((p, q) => p.supports.forEach((s, k) => { if (k && s >= REF.SEED) out.push([s, q, k]) }))
  return out.sort((x, y) => y[0] - x[0] || y[1] - x[1] || y[2] - x[2])
}

export type Chained<R> = { kept: Chain<R>[], merged: Chain<R>[], follows: (Followed<R> & { p0: number, k0: number, kept: boolean })[], agrees: { i: number, j: number, agree: boolean }[] }

const TAKEN = 1, ASKED = 2

/** A speculative search restarts only when an earlier chain takes a
 * candidate that can change one of its decisions. Record every dependency
 * when tracing submissions for diagnostics. */
const viewOf = (used: Uint8Array, offsets: number[], earlier: number[]) => {
  const keys = used.slice()
  for (const key of earlier) keys[key] = TAKEN
  const all = tapOn()
  let changed = false
  return {
    has: (q: number, c: number) => {
      const key = offsets[q]! + c
      if (all) keys[key]! |= ASKED
      return !!(keys[key]! & TAKEN)
    },
    nearest: (q: number, c: number) => { keys[offsets[q]! + c]! |= ASKED },
    take: (more: number[]) => {
      if (more.some((key) => keys[key] === ASKED)) return false
      for (const key of more) keys[key] = TAKEN
      changed = true
      return true
    },
    finish: (steps: Step[]) => {
      if (!changed) return
      for (const { q, off } of steps) {
        for (const k of off.keys()) if (keys[offsets[q]! + k]! & TAKEN) off.delete(k)
      }
    },
  }
}

/** tracks._chains: strongest seeds first. A chain needs CHAIN moves and more moves than redraws.
 * With a support margin a nearly tied seed at a broken end can extend its own chain once.
 * Four of five seeds lead to no chain and leave only themselves behind, so where the card allows it the next ones run
 * beside a follow as if it were one of those. Without details return the kept and merged chains alone. */
export const chains = async <R>(ops: Ops<R>, pairs: LinkPair[], strict: boolean, moves = REF.CHAIN, margin = 0, details = true): Promise<Chained<R>> => {
  // Give each candidate one byte. A snapshot contains only the
  // earlier claims, including seeds that are still being followed.
  let count = 0
  const offsets = pairs.map(({ matrices }) => { const start = count; count += matrices.length; return start })
  const keyOf = (q: number, c: number) => offsets[q]! + c
  const used = new Uint8Array(count)
  const owner = { has: (q: number, c: number) => !!used[keyOf(q, c)] }
  const kept: Chain<R>[] = []
  const ends = new Map<number, { index: number, step: 1 | -1 }>()
  const follows: Chained<R>['follows'] = []
  const odds: Odds = new Map()
  const seeds = seedsOf(pairs)
  const candidates = candidatesOf(pairs)
  const start = (p: number, k: number, view: Used, outward?: 1 | -1) => {
    const own = ops.beside?.open() ?? ops
    const done = followFrom(own, pairs, p, k, view, strict, outward, moves, odds, candidates, details)
    // Nobody waits for one that is given up.
    done.catch(() => {})
    return { own, done }
  }
  const early = new Map<number, ReturnType<typeof start> & { view: ReturnType<typeof viewOf> }>()
  const drop = async (key: number) => {
    await early.get(key)?.own.settle([])
    early.delete(key)
  }
  /** Start the seeds from the `i`th on that are not running yet, each as if all before it were followed in vain. */
  const startFrom = (i: number) => {
    const most = ops.beside?.most() ?? 1
    if (early.size + 1 >= most) return
    const earlier: number[] = []
    for (let j = i; j < seeds.length && early.size + 1 < most; j++) {
      const [, p, k] = seeds[j]!, key = keyOf(p, k)
      if (used[key]) continue
      if (!early.has(key)) {
        const view = viewOf(used, offsets, earlier)
        early.set(key, { ...start(p, k, view), view })
      }
      earlier.push(key)
    }
  }
  try {
    for (const [i, [support, p, k]] of seeds.entries()) {
      const key = keyOf(p, k)
      const end = ends.get(key)
      if (used[key] && !end) continue
      // Only speculative follows can lose a candidate to a preceding seed.
      const pending = early.get(key)
      const run = pending ?? start(p, k, owner, end?.step)
      early.delete(key)
      used[key] = TAKEN
      startFrom(i + 1)
      const f = await run.done
      pending?.view.finish(f.steps)
      let ok = f.chain.picks.size >= moves
      if (ok) {
        let redraws = 0
        for (const state of f.chain.states.values()) {
          if (state === REDRAW && ++redraws >= f.chain.picks.size) { ok = false; break }
        }
      }
      if (ok) {
        const taken = [...f.chain.picks].map(([q, c]) => keyOf(q, c))
        for (const x of taken) used[x] = TAKEN
        for (const [x, other] of early) if (used[x] || !other.view.take(taken)) await drop(x)
        if (end) kept[end.index] = join(kept[end.index]!, f.chain)
        else {
          // Small changes in support can give the first pick to a seed whose trend loses the
          // track. Only retry a run of redraws. A sliver, stop or reversal still ends the chain.
          if (margin > 0) {
            const steps = [...f.chain.states.keys()]
            for (const step of [-1, 1] as const) {
              if ((step < 0 ? f.ends.backward : f.ends.forward) !== 'redraws') continue
              const q = step < 0 ? Math.min(...steps) : Math.max(...steps)
              const c = f.chain.picks.get(q)
              if (q === p || !pairs[q + step] || c === undefined) continue
              if (support - pairs[q]!.supports[c]! <= margin) ends.set(keyOf(q, c), { index: kept.length, step })
            }
          }
          kept.push(f.chain)
        }
      }
      await run.own.settle(ok ? [...f.chain.regions.values()] : [])
      if (details) follows.push({ ...f, p0: p, k0: k, kept: ok })
    }
  } finally {
    // All at once: one that cannot settle leaves no other running.
    await Promise.all([...early.keys()].map(drop))
  }
  const agrees: Chained<R>['agrees'] = []
  return { kept, merged: merge(kept, pairs, details ? agrees : undefined), follows, agrees }
}

/** Exact sum of doubles (Python's math.fsum, Shewchuk's partials). */
export const fsum = (xs: number[]) => {
  const partials: number[] = []
  for (let x of xs) {
    let i = 0
    for (let y of partials) {
      if (Math.abs(x) < Math.abs(y)) [x, y] = [y, x]
      const hi = x + y
      const lo = y - (hi - x)
      if (lo) partials[i++] = lo
      x = hi
    }
    partials.length = i
    partials.push(x)
  }
  let n = partials.length, hi = 0
  if (n) {
    hi = partials[--n]!
    while (n > 0) {
      const x = hi, y = partials[--n]!
      hi = x + y
      const lo = y - (hi - x)
      if (lo) {
        if (n > 0 && ((lo < 0 && partials[n - 1]! < 0) || (lo > 0 && partials[n - 1]! > 0))) {
          const y2 = lo * 2, x2 = hi + y2
          if (y2 === x2 - hi) hi = x2
        }
        break
      }
    }
  }
  return hi
}

/** tracks._support: the supports of a chain's picks summed exactly, over the number of pairs. */
export const supportOf = (pairs: LinkPair[], picks: Map<number, number>) => fsum([...picks].map(([q, k]) => pairs[q]!.supports[k]!)) / pairs.length

/** A support as torch's mean of a bool mask over the 518,400 points makes it: the count times f32(1 / 518400). */
export const shareOf = (count: number) => f32(count * f32(1 / REF.POINTS))

/** numpy's median (the mean of the two middle values of an even count; NaN of none). */
const medianOf = (xs: number[]) => {
  if (!xs.length) return NaN
  const s = [...xs].sort((a, b) => a - b), h = s.length >> 1
  return s.length % 2 ? s[h]! : (s[h - 1]! + s[h]!) / 2
}

const ownedShare = ([mine, total]: Counts) => f32(mine / Math.max(total, 1))

/** Test the median ownership of the moves and redraws against RATIO times that of the holds.
 * Ignore chains below WEAK. With validate, omit continuous chains and check steps before
 * holds on mixed chains, stopping once a strict majority guarantees rigidity. The returned
 * counts are those measured. Leave validate out for all counts in the original state order. */
export const rigidOf = async <R>(ops: Ops<R>, pairs: LinkPair[], merged: Chain<R>[], validate?: (m: Matrix) => void) => {
  const supports = merged.map((chain) => supportOf(pairs, chain.picks))
  const check = (job: OwnedJob) => {
    validate!(job.own)
    for (const m of job.others) validate!(m)
  }
  const asks: OwnedJob[] = []
  const picking: Chain<R>[][] = []
  for (const chain of merged) for (const q of chain.picks.keys()) (picking[q] ??= []).push(chain)
  const groups = merged.map((chain, i) => {
    const start = asks.length
    if (supports[i]! < REF.WEAK) return { start, steps: 0, count: 0 }
    let sample: ReturnType<typeof samplerOf> | undefined
    const at = (q: number) => {
      sample ??= samplerOf(new Map([...chain.picks].map(([p, k]) => [p, shift(pairs[p]!.matrices[k]!)])))
      return motionOf(sample(q))
    }
    const jobs = [...chain.states].map(([q, state]) => {
      const own = state === MOVE ? pairs[q]!.matrices[chain.picks.get(q)!]! : at(q)
      const others: Matrix[] = []
      for (const c of picking[q] ?? []) if (c !== chain) others.push(pairs[q]!.matrices[c.picks.get(q)!]!)
      return { q, own, others, hold: state === HOLD }
    })
    const steps = jobs.filter((job) => !job.hold)
    if (!validate) asks.push(...jobs)
    else if (steps.length === jobs.length) jobs.forEach(check)
    else asks.push(...steps, ...jobs.filter((job) => job.hold))
    return { start, steps: steps.length, count: asks.length - start }
  })
  // A batch can cross several chains. Only its final chain can still have work to skip.
  let group = 0, read = 0, good = 0
  const skip = (at: number, counts: readonly Counts[]) => {
    while (group < groups.length && groups[group]!.start + groups[group]!.count <= at) {
      group++
      read = good = 0
    }
    const current = groups[group]
    if (!current) return 0
    const { start, steps, count } = current
    const have = at - start
    // The denominator includes every owned point. The threshold is at most
    // RATIO, so both middle steps clear it once a strict majority does.
    for (; read < steps && read < have; read++) {
      if (ownedShare(counts[counts.length - have + read]!) >= REF.RATIO) good++
    }
    if (good * 2 <= steps) return 0
    for (let i = at; i < start + count; i++) check(asks[i]!)
    current.count = have
    return count - have
  }
  const counts = asks.length ? await ops.owned(asks, validate && skip) : []
  let next = 0
  return groups.map(({ start, count }, i) => {
    const support = supports[i]!
    if (support < REF.WEAK) return { support, rigid: false, owned: [] }
    const owned = asks.slice(start, start + count).map(({ q }) => {
      const pair = counts[next++]!
      return { q, value: ownedShare(pair), counts: pair }
    })
    const held = owned.filter((o) => merged[i]!.states.get(o.q) === HOLD).map((o) => o.value)
    const steps = owned.filter((o) => merged[i]!.states.get(o.q) !== HOLD).map((o) => o.value)
    return { support, rigid: !held.length || medianOf(steps) >= REF.RATIO * medianOf(held), owned }
  })
}

export { SIZE }
