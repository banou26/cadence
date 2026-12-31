/** The tracks (analysis1 spec 2.3, slice 4): what tracks.estimate does after the chains (link1's src/link/chains.ts),
 * on the host in doubles. This file: the host's numbers of `_solve` (its least squares, banded, by Givens rotations),
 * `_project`, `_misses`, `_alike`, the identity's support (numpy's pairwise mean) and the order of the tracks. The
 * contract, function by function: out/agents/link2/browser.md. Functions and plain data. */

import type { Track } from '../record/track.ts'
import type { Size } from '../source/size.ts'
import type { Matrix } from '../seeds/host.ts'
import type { Chain, State } from './chains.ts'

import { IDENTITY } from '../host.ts'
import { fromCorners, knotError, knotPoints, maxDifference, pchip, trackPoints } from '../record/track.ts'
import { tapNote, tapOn } from '../stages.ts'
import { IDENTITY_MATRIX, shift, translation } from '../seeds/host.ts'
import { fit, followsDirection, inverse, join, motionOf, mul, REF, samplerOf, screenFit, supportOf } from './chains.ts'

/** The reference's constants of the tracks, by name (tracks.py and its functions' defaults at 2d1ec49). */
export const TRACKS = { REST: 4, EQUAL: 1e-3, MISSES: 5.0, PRIOR: 0.1, REDRAWN: 0.24, ZOOMED: 0.01, BASELINES: [1, 2, 4], CHAIN: REF.CHAIN }

const H = 1080, W = 1920
const TEXTURE_RATIO = 0.85
/** The screen's corners (tracks._corners): (0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1). */
export const CORNERS: [number, number][] = [[0, 0], [W - 1, 0], [0, H - 1], [W - 1, H - 1]]
const maxAbs = (v: number[]) => v.reduce((a, x) => Math.max(a, Math.abs(x)), 0)

/** tracks._project: the matrix of the model closest to m on where they put the corners: a translation, the mean of
 * the corners' shifts; a similarity [[a, -b, tx], [b, a, ty]], the least squares of eight equations (by QR in doubles:
 * numpy's gelsd within 1e-12). */
export const project = (m: Matrix, model: string): Matrix => {
  let tx = 0, ty = 0
  const rhs: number[] = []
  for (const [u, v] of CORNERS) {
    const d = u * m[6]! + v * m[7]! + m[8]!
    const x = (u * m[0]! + v * m[1]! + m[2]!) / d, y = (u * m[3]! + v * m[4]! + m[5]!) / d
    if (model === 'translation') {
      tx += x - u
      ty += y - v
    } else rhs.push(x, y)
  }
  if (model === 'translation') return [1, 0, tx / 4, 0, 1, ty / 4, 0, 0, 1]
  const [a, b, dx, dy] = similarity(rhs)
  return [a!, -b!, dx!, b!, a!, dy!, 0, 0, 1]
}

const factorLeastSquares = (a: number[][]) => {
  const reflectors: { k: number, v: number[], vv: number }[] = []
  const n = a.length, m = a[0]!.length
  const r = a.map((row) => [...row])
  for (let k = 0; k < m; k++) {
    let norm = 0
    for (let i = k; i < n; i++) norm += r[i]![k]! * r[i]![k]!
    norm = Math.sqrt(norm)
    if (norm === 0) continue
    const alpha = r[k]![k]! > 0 ? -norm : norm
    const v = Array.from({ length: n }, (_, i) => (i < k ? 0 : r[i]![k]!))
    v[k] = v[k]! - alpha
    const vv = v.reduce((s, t) => s + t * t, 0)
    if (vv === 0) continue
    for (let j = k; j < m; j++) {
      let s = 0
      for (let i = k; i < n; i++) s += v[i]! * r[i]![j]!
      for (let i = k; i < n; i++) r[i]![j] = r[i]![j]! - (2 * s / vv) * v[i]!
    }
    reflectors.push({ k, v, vv })
  }
  return (y: number[]) => {
    for (const { k, v, vv } of reflectors) {
      let s = 0
      for (let i = k; i < n; i++) s += v[i]! * y[i]!
      const t = 2 * s / vv
      for (let i = k; i < n; i++) y[i] = y[i]! - t * v[i]!
    }
    const x = Array.from({ length: m }, () => 0)
    for (let j = m - 1; j >= 0; j--) {
      let s = y[j]!
      for (let k = j + 1; k < m; k++) s -= r[j]![k]! * x[k]!
      x[j] = s / r[j]![j]!
    }
    return x
  }
}

// Only the right side changes between fits to the four fixed screen corners.
const similarity = factorLeastSquares(CORNERS.flatMap(([u, v]) => [[u, -v, 1, 0], [v, u, 0, 1]]))

/** A dense least squares by Householder QR in doubles. */
export const leastSquares = (a: number[][], b: number[]): number[] => factorLeastSquares(a)([...b])

/** A measure of _solve: frames n to e, the measured motion m, its weight. */
export type Measure = { n: number, e: number, m: Matrix, w: number }

// In an axis-aligned rectangle the left, top, right and bottom each occur twice.
const sides = [0, 1, 2, 1, 0, 3, 2, 3]

const translates = (m: Matrix) => m[0] === 1 && m[4] === 1 && m[1] === 0 && m[3] === 0 &&
  m[6] === 0 && m[7] === 0 && m[8] === 1

// A pure translation gives every corner coordinate the same two
// coefficients. Factor them once in run order with eight right sides.
const translated = (measures: Measure[], run: number[], guess: number[][]) => {
  const runs = guess.length
  const buckets: Measure[][] = []
  let band = 1
  for (const term of measures) {
    const { n, e, m, w } = term
    const a = run[n]!, b = run[e]!
    if (!translates(m) || !(w > 0 && Number.isFinite(w)) ||
      !Number.isInteger(a) || !Number.isInteger(b) || a < 0 || b >= runs || !(a < b)) return
    ;(buckets[a || b] ??= []).push(term)
    if (a) band = Math.max(band, b - a + 1)
  }
  const paired = guess.every((g) => g[0] === g[4] && g[1] === g[3] && g[2] === g[6] && g[5] === g[7] &&
    Number.isFinite(g[0]) && Number.isFinite(g[1]) && Number.isFinite(g[2]) && Number.isFinite(g[5]))
  const width = paired ? 4 : 8
  const stride = band + width
  const rows = new Float64Array(runs * stride)
  const v = new Float64Array(runs + band)
  const rhs = new Float64Array(width)
  let rotations = 0
  for (const group of buckets) if (group) for (const { n, e, m, w } of group) {
    const a = run[n]!, b = run[e]!
    const prior = guess[a]!, next = guess[b]!
    // The other axis has a zero coefficient. Starting at +0 prevents
    // its sign from changing a right side when we pair opposite corners.
    for (let k = 0; k < width; k += 2) {
      const l = paired && k === 2 ? 5 : k + 1
      const x = prior[k]!, y = prior[l]!
      rhs[k] = w * m[2]! - (0 + -w * x + -w * m[1]! * y + w * next[k]!)
      rhs[k + 1] = w * m[5]! - (0 + -w * m[3]! * x + -w * y + w * next[l]!)
    }
    if (a) v[a] = -w
    v[b] = w
    const first = a || b
    let end = first + band
    for (let j = first; j < end && j < runs; j++) {
      // Consume the incoming row once. The first empty pivot
      // takes its remaining band, so nothing survives into the next row.
      const q = v[j]!
      v[j] = 0
      if (q === 0) continue
      const at = j * stride, p = rows[at]!
      if (p === 0) {
        rows[at] = q
        for (let k = 1; k < band; k++) {
          rows[at + k] = v[j + k]!
          v[j + k] = 0
        }
        rows.set(rhs, at + band)
        break
      }
      end = j + band
      const h = Math.sqrt(p * p + q * q), c = p / h, s = q / h
      // Otherwise a structural zero could change sign or become NaN.
      if (!(c > 0 && Number.isFinite(c) && Number.isFinite(s))) return
      rows[at] = c * p + s * q
      for (let k = 1; k < band; k++) {
        const x = rows[at + k]!, y = v[j + k]!
        rows[at + k] = c * x + s * y
        v[j + k] = -s * x + c * y
      }
      for (let k = 0; k < width; k++) {
        const x = rows[at + band + k]!, y = rhs[k]!
        rows[at + band + k] = c * x + s * y
        rhs[k] = -s * x + c * y
      }
      rotations += 8
    }
  }
  const x = Array<number>((runs - 1) * 8).fill(0)
  for (let j = runs - 1; j > 0; j--) {
    const at = j * stride, divisor = rows[at]!
    if (!divisor) continue
    for (let i = 7; i >= 0; i--) {
      const col = (j - 1) * 8 + i
      let s = rows[at + band + (paired ? sides[i]! : i)]!
      // Only a negative zero can change when subtracting a zero
      // product. A finite subtraction cannot create it from any other value.
      if (Object.is(s, -0)) {
        for (let k = 1; k <= 8 * (band - 1) && col + k < x.length; k++) {
          s -= (k % 8 ? 0 : rows[at + k / 8]!) * x[col + k]!
        }
      } else for (let k = 1; k < band && j + k < runs; k++) s -= rows[at + k]! * x[col + 8 * k]!
      x[col] = s / divisor
      if (!Number.isFinite(x[col])) return
    }
  }
  return { x, rotations, rows: 8 * measures.length }
}

/** _solve's least squares: unknowns the 8 corner coordinates of each run but the first (fixed), one equation a corner
 * coordinate a measure: w (x_e - A x_n) = w (t - (guess_e - A guess_n)), A the measure's 2 x 2, t its translation.
 * Rows ordered by their first column and rotated by Givens into a banded upper triangle (each row has three entries in
 * at most two blocks), then back substitution: the least squares solution, as numpy's lstsq gives it (gelsd) where
 * every run is tied. `guess` 8 numbers a run (corner x, y in order), `run` each frame's run. Returns the corrections of
 * runs 1.. (8 each) and the rotations' count. */
export const banded = (measures: Measure[], run: number[], guess: number[][]) => {
  const simple = translated(measures, run, guess)
  if (simple) return simple
  const runs = guess.length, cols = 8 * (runs - 1)
  // Each equation couples one corner only to itself. All four corners
  // have the same coefficients and pivots, in the same stable row order.
  // Per equation: count, three column indices, three coefficients, four right sides.
  const buckets: number[][] = []
  const rows = new Float64Array(measures.length * 2 * 11)
  let next = 0
  let band = 1, coupled = false
  for (const { n, e, m, w } of measures) {
    const rn = run[n]!, re = run[e]!
    if (!Number.isInteger(rn) || !Number.isInteger(re) || rn < 0 || re < 0 || rn >= runs || re >= runs) {
      throw new RangeError('Motion measurement refers to an unknown run.')
    }
    for (let c = 0; c < 2; c++) {
      const from = 8 * rn, to = 8 * re + c
      let entries = 0
      const row = next, rhsAt = next + 7
      next += 11
      const add = (col: number, val: number) => {
        const g = guess[Math.floor(col / 8)]!
        for (let k = 0; k < 4; k++) rows[rhsAt + k]! += val * g[2 * k + col % 8]!
        if (col >= 8 && val !== 0) {
          if ((col & 1) !== c) coupled = true
          rows[row + 1 + entries] = col - 8
          rows[row + 4 + entries] = val
          entries++
        }
      }
      // The source columns are consecutive. Put the destination first on a tie.
      if (to <= from) add(to, w)
      add(from, -w * m[3 * c]!)
      if (to === from + 1) add(to, w)
      add(from + 1, -w * m[3 * c + 1]!)
      if (to > from + 1) add(to, w)
      if (!entries) continue
      rows[row] = entries
      for (let k = 0; k < 4; k++) rows[rhsAt + k] = w * m[3 * c + 2]! - rows[rhsAt + k]!
      const first = rows[row + 1]!
      ;(buckets[first] ??= []).push(row)
      band = Math.max(band, rows[row + entries]! - first + 1)
    }
  }
  // Place the four right sides after the band. Offset zero marks a missing pivot.
  const stride = band + 4
  const R = new Float64Array(1 + Math.min(cols, 2 * measures.length) * stride)
  const starts = new Uint32Array(cols)
  let used = 1
  const v = new Float64Array(cols + band)
  let rotations = 0
  // In each eight-column run only x and y of the first corner enter elimination.
  // An uncoupled row visits only its own axis. Both strides become one for a dense sweep.
  let even = coupled ? 1 : 8, odd = coupled ? 7 : 8
  // Rows with the same first column rotate in insertion order.
  for (const bucket of buckets) if (bucket) for (const r of bucket) {
    const first = rows[r + 1]!
    for (let i = 0; i < rows[r]!; i++) {
      const column = rows[r + 1 + i]!
      v[column]! += rows[r + 4 + i]!
    }
    const rhsAt = r + 7
    // No rotation writes beyond its band. Stop at the last possible contribution.
    let end = first + band
    for (let j = first; j < end && j < cols; j += (j & 1) ? odd : even) {
      if (v[j] === 0) continue
      const row = starts[j]!
      if (!row) {
        starts[j] = used
        for (let k = 0; k < band; k++) R[used + k] = v[j + k]!
        for (let k = 0; k < 4; k++) R[used + band + k] = rows[rhsAt + k]!
        used += stride
        break
      }
      end = j + band
      const p = R[row]!, q = v[j]!
      // (pin1) the root of a sum of products, each operation correctly rounded (ECMA-262 leaves Math.hypot
      // implementation-approximated). Unlike Math.hypot, it gives 0 (and c, s NaN) where |p| and |q| are both under
      // about 1e-154, and overflows above about 1e154; the operands seen are about 1e-21 to 2e3
      const h = Math.sqrt(p * p + q * q), c = p / h, s = q / h
      // For a positive finite cosine and finite sine, rotating two +0 values leaves both +0.
      // Otherwise a skipped column could change sign or become NaN. Visit all columns from here on.
      if (!(c > 0 && Number.isFinite(c) && Number.isFinite(s))) even = odd = 1
      for (let k = 0; k < band; k += ((j + k) & 1) ? odd : even) {
        const x = R[row + k]!, y = v[j + k]!
        R[row + k] = c * x + s * y
        v[j + k] = -s * x + c * y
      }
      v[j] = 0
      for (let k = 0; k < 4; k++) {
        const rb = R[row + band + k]!
        R[row + band + k] = c * rb + s * rows[rhsAt + k]!
        rows[rhsAt + k] = -s * rb + c * rows[rhsAt + k]!
      }
      rotations += 4
    }
    v.fill(0, first, end)
  }
  const x = new Float64Array(cols)
  for (let j = cols - 1; j >= 0; j--) {
    // Each corner uses the first corner's row. Keep all intervening
    // zero columns in the solve because subtracting a signed zero can change a zero result.
    const row = starts[j & ~6]!
    if (!row || R[row] === 0) { x[j] = 0; continue }
    let s = R[row + band + ((j & 6) >> 1)]!
    for (let k = 1; k < band && j + k < cols; k++) s -= R[row + k]! * x[j + k]!
    x[j] = s / R[row]!
  }
  return { x: Array.from(x), rotations, rows: 8 * measures.length }
}

/** tracks._misses: the median over the inner knots of the largest corner distance (track coordinates) from the knot
 * to the PCHIP through the other knots at its time; 0 with none. */
export const misses = (track: Track) => {
  const { times, values } = knotPoints(track, CORNERS)
  const out: number[] = []
  for (let k = 1; k < times.length - 1; k++) out.push(knotError(times, values, k))
  return out.length ? median(out) : 0
}

/** scipy's PchipInterpolator at a time inside its knots (record/track.ts's coefficients, PPoly's evaluation order). */
export const pchipAt = (x: number[], y: number[], at: number) => {
  const c = pchip(x, y)
  let i = x.length - 2
  while (i > 0 && at < x[i]!) i--
  const s = at - x[i]!
  let res = 0.0 + c[3]![i]! * 1.0, z = s
  res = res + c[2]![i]! * z
  z = z * s
  res = res + c[1]![i]! * z
  z = z * s
  return res + c[0]![i]! * z
}

/** numpy's median: the mean of the two middle values of an even count. */
export const median = (xs: number[]) => {
  const s = [...xs].sort((a, b) => a - b), h = s.length >> 1
  return s.length % 2 ? s[h]! : (s[h - 1]! + s[h]!) / 2
}

/** numpy's sum of doubles as np.mean makes it: the first value, plus the pairwise sum of the rest (blocks of eight
 * accumulators up to 128 values, halves above). */
export const pairwise = (a: number[], from = 0, n = a.length - from): number => {
  if (n < 8) {
    let r = 0.0
    for (let i = 0; i < n; i++) r += a[from + i]!
    return r
  }
  if (n <= 128) {
    const r = a.slice(from, from + 8)
    let i = 8
    for (; i < n - (n % 8); i += 8) for (let j = 0; j < 8; j++) r[j] = r[j]! + a[from + i + j]!
    let res = ((r[0]! + r[1]!) + (r[2]! + r[3]!)) + ((r[4]! + r[5]!) + (r[6]! + r[7]!))
    for (; i < n; i++) res += a[from + i]!
    return res
  }
  let n2 = Math.floor(n / 2)
  n2 -= n2 % 8
  return pairwise(a, from, n2) + pairwise(a, from + n2, n - n2)
}
export const npMean = (a: number[]) => (a.length ? (a[0]! + pairwise(a, 1)) / a.length : NaN)

// Measure both displacements before their difference. A combined displacement has its own tolerance.
const travel = (a: number[], endA: number[], b: number[], endB: number[]) => {
  let left = 0, right = 0, apart = 0
  for (let k = 0; k < 8; k++) {
    const x = endA[k]! - a[k]!, y = endB[k]! - b[k]!
    left = Math.max(left, Math.abs(x))
    right = Math.max(right, Math.abs(y))
    apart = Math.max(apart, Math.abs(x - y))
  }
  return { left, right, apart, limit: 1 + 0.05 * left }
}

/** tracks._alike: whether two solved tracks (a matrix a frame) are one motion: on 80% of the steps where both move (at
 * least CHAIN) within 1 px plus 5% of a's step, and over each run of steps where both move, their whole motions too. */
export const alike = (a: Matrix[], b: Matrix[]) => {
  if (a.length <= TRACKS.CHAIN) return false
  let pa = shift(a[0]!), pb = shift(b[0]!)
  let both = 0, near = 0
  let start: { a: number[], b: number[] } | undefined
  const far = () => {
    const run = travel(start!.a, pa, start!.b, pb)
    return run.apart >= run.limit
  }
  for (let i = 1; i < a.length; i++) {
    const nextA = shift(a[i]!), nextB = shift(b[i]!)
    const step = travel(pa, nextA, pb, nextB)
    if (step.left > TRACKS.EQUAL && step.right > TRACKS.EQUAL) {
      start ??= { a: pa, b: pb }
      both++
      if (step.apart < step.limit) near++
      else {
        // Even if every remaining step moves and agrees, the required share is out of reach.
        const left = a.length - 1 - i
        if ((near + left) / (both + left) < 0.8) return false
      }
    } else if (start) {
      if (far()) return false
      start = undefined
    }
    pa = nextA
    pb = nextB
  }
  return both >= TRACKS.CHAIN && near / both >= 0.8 && (!start || !far())
}

// ---- _motions, _solve, _kept, estimate: the decisions on the host over what the card measures (`TrackOps`) ----

/** A linked pair as the tracks read it: its candidates' matrices, models and supports (0 the identity). */
export type TrackPair = { matrices: Matrix[], models: string[], supports: number[] }

export type StrictJob<R> = { q: number, region: R, m: Matrix }
export type VoteJob<R> = StrictJob<R> & { base: Matrix | null }
/** A step about to be judged: the motion expected of it, as a matrix (`init`) and as the shifts of the corners, whether
 * that is refined first, and the region and the other tracks of a search. */
export type Judged<R> = { q: number, region: R, init: Matrix, expected: number[], refine: boolean, model: string, wide: R, others: Matrix[][] }

/** What the card measures for the tracks on every frame of the shot. Each region is a card buffer or the
 * reference's own in a replay. */
export type TrackOps<R> = {
  /** Validate each omitted texture or redraw reading. Only a complete sample has a numerical median. */
  canSkipSample?: (jobs: StrictJob<R>[]) => boolean
  /** Measure a whole step in one read where the card is quick. The questions that follow are asked as without it, and each
   * finds its answer there if what was measured is exactly what it asks for. */
  judge?: (step: Judged<R>) => Promise<void>
  /** tracks._vote of frames q, q + 1 on `region`: m against base (the identity when null) */
  vote: (q: number, region: R, m: Matrix, base: Matrix | null) => Promise<number[]>
  /** The first required votes in order. Optional trailing votes may ride with the last of them. */
  votes?: (jobs: VoteJob<R>[], required: number) => Promise<number[][]>
  /** tracks._holds */
  holds: (q: number, region: R, m: Matrix) => Promise<number>
  /** The first required hold counts or redraw shares in order, with any trailing candidates that fit. */
  strict?: (jobs: StrictJob<R>[], required: number, kind: 'held' | 'share') => Promise<number[]>
  /** tracks._refined of every job in order, each alone */
  refined: (jobs: StrictJob<R>[], model: string) => Promise<Matrix[]>
  /** tracks._measure of every job in order (the reference's chunks of 4: the chosen points a chunk's union) */
  measure: (jobs: { q: number, span: number, init: Matrix, region: R }[], model: string) => Promise<Matrix[]>
  /** tracks._search's measurements: null under its least of free points; else the window, the least's shift, the
   * four refined motions (all free points, then the three parts) and the free points' share of each cell.
   * With interiorOnly, a winning shift on the boundary may return null before the two fits. */
  search: (q: number, start: Matrix, region: R, others: Matrix[][], model: string, interiorOnly?: boolean) => Promise<{ reach: number, best: [number, number], found: Matrix[], cells: R } | null>
  /** tracks._carry(region, m, enter) */
  carry: (region: R, m: Matrix, enter: number) => R
  /** 1 less the identity's decisive share of each cell of pair q against `trend` (avgpool4 of _decisive's first) */
  heldOf: (q: number, trend: Matrix) => Promise<R>
  /** the cells' f32 product */
  times: (a: R, b: R) => R
  /** _redrawn's share at frame q of the step m on `region` */
  redrawnShare: (q: number, m: Matrix, region: R) => Promise<number>
}

const HOLD: State = 'hold', MOVE: State = 'move', REDRAW: State = 'redraw'

/** The nearest other key, the first in insertion order on equal distances. */
const nearestOf = (keys: Iterable<number>, q: number) => {
  let best: number | undefined
  for (const p of keys) if (p !== q && (best === undefined || Math.abs(p - q) < Math.abs(best - q))) best = p
  return best!
}

export type Motions<R> = { motions: Matrix[], states: Map<number, State>, model: string, regions: Map<number, R> }

/** tracks._motions: per pair of consecutive frames the track's motion and state, and the region of its first frame. */
export const motionsOf = async <R>(ops: TrackOps<R>, pairs: TrackPair[], chain: Chain<R>, stride: number, n: number, others: Matrix[][]): Promise<Motions<R>> => {
  const picks = [...chain.picks]
  const models = picks.map(([q, k]) => pairs[q]!.models[k]!)
  const model = 2 * models.filter((m) => m === 'similarity').length > models.length ? 'similarity' : 'translation'
  const coarse = new Map(picks.map(([q, k]) => [q, shift(pairs[q]!.matrices[k]!)]))
  const marks = new Map(chain.states)
  const kept = new Map<number, number[]>()
  const pickOf = (q: number) => pairs[q]!.matrices[chain.picks.get(q)!]!
  if (stride === 1) {
    const qs = [...chain.picks.keys()].sort((a, b) => a - b).filter((q) => (marks.get(q - 1) ?? HOLD) !== HOLD && (marks.get(q + 1) ?? HOLD) !== HOLD)
    for (const q of qs) {
      const curve = fit(coarse, q).expected
      const tol = 1 + 0.05 * maxAbs(curve)
      if (maxDifference(coarse.get(q)!, curve) <= tol) continue
      const near = nearestOf(coarse.keys(), q)
      const region = chain.regions.get(q)!
      const candidates = pairs[q]!.matrices.slice(1).filter((m) => !(maxDifference(shift(m), curve) > tol))
      const group = ops.strict ? await ops.strict([
        { q, region, m: pickOf(q) }, { q: near, region: chain.regions.get(near)!, m: pickOf(near) },
        ...candidates.map((m) => ({ q, region, m })),
      ], 2, 'held') : []
      const held = group[0] ?? await ops.holds(q, region, pickOf(q))
      const other = group[1] ?? await ops.holds(near, chain.regions.get(near)!, pickOf(near))
      if (2 * held >= other) continue
      coarse.delete(q)
      marks.set(q, REDRAW)
      let best: [number, number[] | undefined] = [0, undefined]
      for (const [i, m] of candidates.entries()) {
        const h = group[2 + i] ?? await ops.holds(q, region, m)
        if (best[1] === undefined || h > best[0]) best = [h, shift(m)]
      }
      if (best[0] > 0) kept.set(q, best[1]!)
    }
  }
  const lo = Math.min(...chain.states.keys()), hi = Math.max(...chain.states.keys())
  const ck = [...coarse.keys()]
  const first = Math.min(...ck), last = Math.max(...ck)
  const sample = samplerOf(coarse)
  const steps: number[][] = []
  for (let c = lo; c <= hi; c++) {
    steps.push(marks.get(c) === HOLD ? Array.from({ length: 8 }, () => 0) : coarse.has(c) ? coarse.get(c)!
      : first < c && c < last ? (kept.get(c) ?? sample(c)) : coarse.get(c < first ? first : last)!)
  }
  const spread = new Map<number, number[]>(), states = new Map<number, State>(), regions = new Map<number, R>()
  let carried = false
  for (let q = 0; q < n - 1; q++) {
    const c = Math.min(Math.floor(q / stride), pairs.length - 1)
    if (!marks.has(c)) continue
    const x = (q + 0.5) / stride - 0.5
    states.set(q, marks.get(c)!)
    spread.set(q, (coarse.has(c) && stride > 1 ? sample(x) : steps[c - lo]!).map((v) => v / stride))
    if (q % stride === 0 && q < stride * pairs.length && chain.regions.has(c)) regions.set(q, chain.regions.get(c)!)
    else if (regions.has(q - 1)) {
      regions.set(q, ops.carry(regions.get(q - 1)!, motionOf(spread.get(q - 1)!), 0))
      carried = true
    }
  }
  const moves = new Map<number, number[]>()
  let firstMove = Infinity, lastMove = -Infinity
  const addMove = (q: number, move: number[]) => {
    moves.set(q, move)
    firstMove = Math.min(firstMove, q)
    lastMove = Math.max(lastMove, q)
  }
  for (const [q, s] of states) if (s === MOVE) addMove(q, spread.get(q)!)
  const shares = new Map<number, number>()
  const seen = async (near: number[]) => {
    const missing = near.filter((p) => !shares.has(p))
    if (ops.votes && missing.length > 1) {
      const jobs = missing.map((q) => ({ q, region: regions.get(q)!, m: motionOf(moves.get(q)!), base: null }))
      const votes = await ops.votes(jobs, jobs.length)
      missing.forEach((p, i) => shares.set(p, votes[i]![3]!))
    } else for (const p of missing) shares.set(p, (await ops.vote(p, regions.get(p)!, motionOf(moves.get(p)!), null))[3]!)
    return median(near.map((p) => shares.get(p)!))
  }
  const mk = [...moves.keys()]
  const sampled = mk.filter((_, i) => i % Math.max(1, Math.floor(mk.length / 8)) === 0)
  // When the whole path consists of moves, there is no redraw or extension to judge.
  // At least two adjacent alignments will consume the queued carries together.
  const complete = carried && mk.length === n - 1 && mk.length >= 2 && regions.size === mk.length
  const skip = complete && ops.canSkipSample?.(sampled.map(q => ({ q, region: regions.get(q)!, m: motionOf(moves.get(q)!) })))
  let every = carried && !skip ? await seen(sampled) : undefined
  const wide = new Map<number, R>()
  const prediction = (q: number, near = moves) => {
    const expected = fit(near, q, undefined, 4).expected
    return { expected, init: motionOf(expected) }
  }
  const judge = async (
    q: number, region: R, predicted?: ReturnType<typeof prediction>, belowNearby?: (share: number) => Promise<boolean>,
  ): Promise<{ state: State | null, move: number[], expected: number[], region: R }> => {
    every ??= await seen(sampled)
    const { expected, init } = predicted ?? prediction(q)
    const moving = others.filter((o) => o[q]!.some((v, i) => v !== o[q + 1]![i]))
    const refine = !(firstMove < q && q < lastMove)
    await ops.judge?.({ q, region, init, expected, refine, model, wide: wide.get(q) ?? region, others: moving })
    const near = refine ? (await ops.refined([{ q, region, m: init }], model))[0]! : init
    const m = (await ops.measure([{ q, span: 1, init: maxDifference(shift(near), expected) <= 2 ? near : init, region }], model))[0]!
    const state = await judgeOf(ops, q, region, m, expected, every, belowNearby)
    const move = shift(m)
    if (state === MOVE && maxDifference(move, expected) <= 1) return { state, move, expected, region }
    const found = await searchOf(ops, q, init, wide.get(q) ?? region, moving, model)
    return found ? { state: MOVE, move: found.shift, expected, region: found.cells } : { state, move, expected, region }
  }
  const left = [...states].filter(([q, s]) => s === REDRAW && maxAbs(spread.get(q)!) >= 1 && (stride > 1 || !(firstMove < q && q < lastMove))).map(([q]) => q)
  while (left.length) {
    let at = 0, d = Infinity
    left.forEach((q, i) => {
      let e = Infinity
      for (const p of moves.keys()) e = Math.min(e, Math.abs(q - p))
      if (e < d) { d = e; at = i }
    })
    const q = left.splice(at, 1)[0]!
    const j = await judge(q, regions.get(q)!)
    if (j.state === MOVE) { states.set(q, MOVE); addMove(q, j.move) }
  }
  for (const step of [-1, 1] as const) {
    let q = (step === -1 ? Math.min(...states.keys()) : Math.max(...states.keys())) + step
    if (q < 0 || q >= n - 1 || !moves.has(q - step) || !fit(moves, q, states).ones) continue
    // Every step here advances beyond the measured moves. Retain
    // eight for texture and the nearest four of those for the fit.
    const keys: number[] = []
    for (let p = q - step; p >= 0 && p < n - 1 && keys.length < 8; p -= step) if (moves.has(p)) keys.push(p)
    const near = new Map(keys.reverse().map((p) => [p, moves.get(p)!]))
    while (q >= 0 && q < n - 1) {
      const predicted = prediction(q, near)
      const held = await ops.heldOf(q, predicted.init)
      const trend = step === -1 ? inverse(predicted.init) : predicted.init
      wide.set(q, ops.times(ops.carry(wide.get(q - step) ?? regions.get(q - step)!, trend, 1.0), held))
      const belowNearby = async (share: number) => {
        const nearest = [...near.keys()].reverse()
        // A partially measured median lies between the two extremes of its missing readings.
        const bound = (v: number) => TEXTURE_RATIO * median(nearest.map((p) => shares.get(p) ?? v))
        if (share >= bound(Infinity)) return false
        if (share < bound(-Infinity)) return true
        return share < TEXTURE_RATIO * (await seen(nearest))
      }
      const j = await judge(q, ops.times(ops.carry(regions.get(q - step)!, trend, 0), held), predicted, belowNearby)
      spread.set(q, j.expected)
      if (j.state === null) break
      states.set(q, j.state)
      regions.set(q, j.region)
      if (j.state === MOVE) {
        addMove(q, j.move)
        near.set(q, j.move)
        if (near.size > 8) near.delete(near.keys().next().value!)
      }
      q += step
    }
  }
  const inferred = new Map<number, number[]>()
  for (const [q, s] of states) if (s === REDRAW) inferred.set(q, kept.get(q) ?? (firstMove < q && q < lastMove ? fit(moves, q).expected : spread.get(q)!))
  const motions: Matrix[] = []
  for (let q = 0; q < Math.trunc(n - 1); q++) {
    const v = moves.get(q) ?? inferred.get(q)
    motions.push(v ? project(motionOf(v), model) : [1, 0, 0, 0, 1, 0, 0, 0, 1])
  }
  return { motions, states, model, regions }
}

/** Judge a step on its cells. The nearby texture median can only lower
 * the threshold, so request it only if the track-wide comparison fails. */
export const judgeOf = async <R>(
  ops: TrackOps<R>, q: number, region: R, m: Matrix, expected: number[], seen: number, belowNearby?: (share: number) => Promise<boolean>,
): Promise<State | null> => {
  const off = maxDifference(shift(m), expected)
  const both = off > 1 && ops.votes ? await ops.votes([{ q, region, m, base: null }, { q, region, m, base: motionOf(expected) }], 1) : undefined
  const vote = both?.[0] ?? await ops.vote(q, region, m, null)
  if ((vote[2]! >= 0.5 && vote[0]! >= 0.75) || vote[1]! < 0.5) return null
  if (vote[3]! < TEXTURE_RATIO * seen && (!belowNearby || await belowNearby(vote[3]!))) return REDRAW
  return off <= 1 || (both?.[1] ?? await ops.vote(q, region, m, motionOf(expected)))[2]! < 1 / 3 ? MOVE : REDRAW
}

/** A least-cost shift on either edge cannot supply a motion, even after refinement. */
export const searchEdge = (best: [number, number], reach: number) => Math.max(Math.abs(best[0]), Math.abs(best[1])) === reach

/** tracks._search's decisions over the card's measurements. */
export const searchOf = async <R>(ops: TrackOps<R>, q: number, start: Matrix, region: R, others: Matrix[][], model: string) => {
  const got = await ops.search(q, start, region, others, model, !tapOn())
  if (!got || searchEdge(got.best, got.reach)) return null
  const found = got.found.map(shift), s = shift(start)
  let spread = 0
  for (const x of found.slice(1)) for (const y of found.slice(1)) spread = Math.max(spread, maxDifference(x, y))
  const agree = spread <= 0.5 + 0.02 * maxAbs(found[0]!)
  if (!agree) return null
  if (maxDifference(found[0]!, s) > 1 && (await ops.vote(q, got.cells, got.found[0]!, start))[2]! >= 1 / 3) return null
  return { shift: found[0]!, cells: got.cells }
}

/** _solve's rule for a motion measured between frames: kept where it lies within 1 px plus 5% of the chained one
 * (`m0`) at every corner, strictly. */
export const agrees = (m: Matrix, m0: Matrix) => {
  // The four corners repeat two coordinates per axis. Far edges
  // still need the addition and subtraction in screen coordinates.
  if (translates(m) && translates(m0)) {
    const w = W - 1, h = H - 1
    const x = m0[2]!, y = m0[5]!, right = w + x - w, bottom = h + y - h
    const limit = 1 + 0.05 * Math.max(Math.abs(x), Math.abs(y), Math.abs(right), Math.abs(bottom))
    return Math.abs(m[2]! - x) < limit && Math.abs(m[5]! - y) < limit &&
      Math.abs(w + m[2]! - w - right) < limit && Math.abs(h + m[5]! - h - bottom) < limit
  }
  const s0 = shift(m0)
  return maxDifference(shift(m), s0) < 1 + 0.05 * maxAbs(s0)
}

/** What _solve made: the matrices a frame (one a run), and the system it solved (what the tests compare). */
export type Solved<R> = Motions<R> & {
  matrices: Matrix[], run: number[], measures: Measure[], todo: [number, number][], guess: number[][], x: number[][],
  /** Steps confirmed by measuring the two adjacent pictures, independent of the motion prior. */
  aligned: ReadonlySet<number>,
}

/** tracks._solve: the track's matrix at every frame, one a run of held frames: the least correction to its pair
 * motions that fits the motions measured between frames 1, 2 and 4 apart on its region. */
export const solveOf = async <R>(ops: TrackOps<R>, pairs: TrackPair[], chain: Chain<R>, stride: number, n: number, others: Matrix[][]): Promise<Solved<R>> => {
  const mo = await motionsOf(ops, pairs, chain, stride, n, others)
  return solveMotions(ops, mo)
}

// Starting at positive zero, a product of translations accumulates
// each offset in order. A nonfinite sum can affect products by zero.
const offsetsOf = (motions: Matrix[]) => {
  let x = 0, y = 0
  const path = [x, y]
  for (const m of motions) {
    if (!translates(m)) return
    x += m[2]!
    y += m[5]!
    if (!Number.isFinite(x) || !Number.isFinite(y)) return
    path.push(x, y)
  }
  return path
}

const solveMotions = async <R>(ops: TrackOps<R>, mo: Motions<R>): Promise<Solved<R>> => {
  const { motions, states, model, regions } = mo
  const count = motions.length + 1
  const run = [0]
  for (let q = 0; q < count - 1; q++) run.push(run[q]! + ((states.get(q) ?? HOLD) !== HOLD ? 1 : 0))
  const path = model === 'translation' ? offsetsOf(motions) : undefined
  const chained: Matrix[] = [[1, 0, 0, 0, 1, 0, 0, 0, 1]]
  if (!path) for (const m of motions) chained.push(mul(m, chained.at(-1)!))
  const measures: Measure[] = []
  motions.forEach((m, q) => { const s = states.get(q) ?? HOLD; if (s !== HOLD) measures.push({ n: q, e: q + 1, m, w: s === REDRAW ? 1.0 : TRACKS.PRIOR }) })
  const todo: [number, number][] = []
  for (const b of TRACKS.BASELINES) {
    for (let k = 0; k < count - b; k++) {
      if (run[k] === run[k + b] || !regions.has(k)) continue
      let ok = true
      for (let q = k; q < k + b; q++) { const s = states.get(q); if (s !== HOLD && s !== MOVE) { ok = false; break } }
      if (ok) todo.push([k, k + b])
    }
  }
  const aligned = new Set<number>()
  const inverses: Matrix[] = []
  const back = (k: number) => (inverses[k] ??= inverse(chained[k]!))
  if (todo.length) {
    // Subtract the rounded endpoints. Summing only the intervening
    // steps can give a different starting point for the alignment.
    const init = todo.map(([k, e]) => path
      ? translation(path[2 * e]! - path[2 * k]!, path[2 * e + 1]! - path[2 * k + 1]!)
      : mul(chained[e]!, back(k)))
    const found = await ops.measure(todo.map(([k, e], i) => ({ q: k, span: e - k, init: init[i]!, region: regions.get(k)! })), model)
    todo.forEach(([k, e], i) => {
      if (!agrees(found[i]!, init[i]!)) return
      if (e === k + 1) aligned.add(k)
      measures.push({ n: k, e, m: found[i]!, w: 1.0 })
    })
  }
  const guess: number[][] = []
  run.forEach((r, q) => {
    if (r !== guess.length) return
    if (path) {
      const x = path[2 * q]!, y = path[2 * q + 1]!
      const right = W - 1 + x, bottom = H - 1 + y
      guess.push([x, y, right, y, x, bottom, right, bottom])
    } else guess.push(trackPoints(back(q), CORNERS))
  })
  const { x: corr } = banded(measures, run, guess)
  const x = guess.map((g, r) => (r ? g.map((v, j) => v + corr[8 * (r - 1) + j]!) : [...g]))
  const byRun = x.map((c) => {
    // The direct fit leaves out products by zero. Unlike offsets, absolute
    // knot coordinates can start at negative zero.
    const fit = c.some((v) => Object.is(v, -0)) ? undefined :
      screenFit(c[0]!, c[1]!, c[2]!, c[3]!, c[4]!, c[5]!, c[6]!, c[7]!)
    return project(fit ?? fromCorners(CORNERS, [[c[0]!, c[1]!], [c[2]!, c[3]!], [c[4]!, c[5]!], [c[6]!, c[7]!]]), model)
  })
  const matrices = run.map((i) => [...byRun[i]!])
  if (tapOn()) {
    tapNote('tracks.solve.in', { model, run, measures, todo, guess })
    tapNote('tracks.solve.out', { x, matrices })
  }
  return { ...mo, matrices, run, measures, todo, guess, x, aligned }
}

/** Every floor(n / most)-th of the moves that have a region, in the states' order, with the step the track takes there. */
const sampledOf = <R>(matrices: Matrix[], states: Map<number, State>, regions: Map<number, R>, most: number): StrictJob<R>[] => {
  const qs = [...states].filter(([q, s]) => s === MOVE && regions.has(q)).map(([q]) => q)
  const k = Math.max(1, Math.floor(qs.length / most))
  return qs.filter((_, i) => i % k === 0).map((q) => ({ q, m: mul(matrices[q + 1]!, inverse(matrices[q]!)), region: regions.get(q)! }))
}

const redrawShares = async <R>(ops: TrackOps<R>, jobs: StrictJob<R>[], required = jobs.length) => {
  if (ops.strict) {
    const values = await ops.strict(jobs, required, 'share')
    if (values.length < required || values.length > jobs.length) throw new Error('Unexpected redraw sample count.')
    return values
  }
  const shares: number[] = []
  for (const { q, m, region } of jobs) shares.push(await ops.redrawnShare(q, m, region))
  return shares
}

/** tracks._redrawn: the median over sampled moves of the share of the region's textured points that pass the interval
 * test and lie off what the next frame shows. */
export const redrawnOf = async <R>(ops: TrackOps<R>, matrices: Matrix[], states: Map<number, State>, regions: Map<number, R>, most = 16) => {
  const jobs = sampledOf(matrices, states, regions, most)
  return jobs.length ? median(await redrawShares(ops, jobs)) : 0
}

/** tracks._zoomed: the median over up to 8 measured moves of how far from 1 a similarity refined on the region from
 * the step scales. */
export const zoomedOf = async <R>(ops: TrackOps<R>, matrices: Matrix[], states: Map<number, State>, regions: Map<number, R>, most = 8) => {
  const jobs = sampledOf(matrices, states, regions, most)
  return jobs.length ? median((await ops.refined(jobs, 'similarity')).map((m) => Math.abs(Math.sqrt(m[0]! * m[4]! - m[1]! * m[3]!) - 1))) : 0
}

export type Kept<R> = { chain: Chain<R>, matrices: Matrix[], track: Track, solved: Solved<R>, tests: { misses: number, redrawn?: number, zoomed?: number } }

/** tracks._kept: the chain solved after the tracks `done`, kept unless its knots do not predict each other, it does
 * not reproduce its content or it is a translation of a piece of a zoom (in that order). */
export const keptOf = async <R>(ops: TrackOps<R>, pairs: TrackPair[], chain: Chain<R>, stride: number, n: number, done: Matrix[][], support: number) => {
  const solved = await solveOf(ops, pairs, chain, stride, n, done)
  return checkedTrack(ops, chain, solved, support)
}

const checkedTrack = async <R>(ops: TrackOps<R>, chain: Chain<R>, solved: Solved<R>, support: number) => {
  const n = solved.run.length
  const track: Track = { model: solved.model as Track['model'], support, size: [H, W], frames: n, matrices: Float64Array.from(solved.matrices.flat()) }
  const tests: Kept<R>['tests'] = { misses: misses(track) }
  let ok = tests.misses <= TRACKS.MISSES
  if (ok) {
    const jobs = sampledOf(solved.matrices, solved.states, solved.regions, 16)
    const majority = (jobs.length >> 1) + 1
    const required = ops.canSkipSample ? majority : jobs.length
    const shares = jobs.length ? await redrawShares(ops, jobs, required) : []
    if (shares.length < jobs.length) {
      // A strict majority fixes both middle values of an even sample on one side of the limit.
      const rest = jobs.slice(shares.length)
      const yes = shares.filter((v) => v <= TRACKS.REDRAWN).length
      const settled = yes >= majority || shares.length - yes >= majority
      if (settled && shares.every(Number.isFinite) && ops.canSkipSample?.(rest)) ok = yes >= majority
      else shares.push(...await redrawShares(ops, rest))
    }
    if (shares.length === jobs.length) {
      tests.redrawn = shares.length ? median(shares) : 0
      ok = tests.redrawn <= TRACKS.REDRAWN
    }
  }
  if (ok && solved.model === 'translation') { tests.zoomed = await zoomedOf(ops, solved.matrices, solved.states, solved.regions); ok = tests.zoomed <= TRACKS.ZOOMED }
  return { kept: ok ? { chain, matrices: solved.matrices, track, solved, tests } as Kept<R> : null, solved, tests }
}

// One false hold between fractional steps gives the adjacent drawings opposite
// corrections. Require the same direct alignment from rest and from the pan.
const recheckHold = async <R>(ops: TrackOps<R>, lead: Kept<R>, source: Size) => {
  const { states, motions, regions, model } = lead.solved
  if (lead.solved.aligned.size < TRACKS.CHAIN) return
  const held = [...states].filter(([, s]) => s === HOLD)
  if (held.length !== 1) return
  const q = held[0]![0]
  if (states.get(q - 1) !== MOVE || states.get(q + 1) !== MOVE || !regions.has(q)) return
  const before = motions[q - 1]!, after = motions[q + 1]!
  if (!agrees(before, after)) return
  const fractional = (s: number[]) => maxAbs(s) >= 1 &&
    s.every((v, i) => Math.abs(v) * (i % 2 ? source.height / H : source.width / W) < 1)
  const next = shift(after)
  const expected = shift(before).map((v, i) => (v + next[i]!) / 2)
  if (!fractional(expected)) return
  const region = regions.get(q)!
  const [moving, still] = await ops.measure([motionOf(expected), IDENTITY_MATRIX].map((init) => ({ q, span: 1, region, init })), model)
  const step = shift(moving!)
  if (!fractional(step) || maxDifference(step, shift(still!)) >= 0.25) return
  if (!followsDirection(step, expected, 1 + 0.05 * maxAbs(expected))) return
  const [fixed, follows, closer] = await ops.vote(q, region, moving!, null)
  if (!(follows! >= 0.75 && follows! > fixed! && closer! < 1 / 3)) return
  const changed = motions.slice()
  changed[q] = moving!
  const solved = await solveMotions(ops, { motions: changed, states: new Map(states).set(q, MOVE), regions, model })
  if (!solved.aligned.has(q)) return
  return (await checkedTrack(ops, lead.chain, solved, lead.track.support)).kept
}

const dominant = (pair: TrackPair) => {
  const best = Math.max(...pair.supports)
  const k = pair.supports.indexOf(best)
  if (k < 0 || best < IDENTITY || pair.supports.some((v, j) => j !== k && v * 2 >= best)) return
  return k
}

type Timing = 'continuous' | 'stepped'

const favoured = ([prior, follows, closer]: number[], minimum: number, limit: number) =>
  follows! >= minimum && follows! > prior! && closer! < limit

const confirmedRests = async <R>(ops: TrackOps<R>, rests: VoteJob<R>[]) => {
  const held = new Set<number>()
  if (!rests.length || !ops.votes) return held
  const found = await ops.measure(rests.map(({ q, region }) => ({ q, region, init: IDENTITY_MATRIX, span: 1 })), 'translation')
  const answers = await ops.votes(rests, rests.length)
  rests.forEach(({ q }, i) => {
    if (favoured(answers[i]!, 0.5, 1 / 3) && maxAbs(shift(found[i]!)) < 0.25) held.add(q)
  })
  return held
}

// A coarse pair can agree with the last real step even when the
// joined fit divides it into a larger step and a return during the rest.
const losesStop = async <R>(ops: TrackOps<R>, before: Solved<R>, next: Kept<R>, pairs: TrackPair[], stride: number) => {
  const joined = next.solved
  if (before.model !== 'translation' || joined.model !== 'translation' || before.aligned.size < TRACKS.CHAIN) return false
  const first = before.run.indexOf(1) - 1, last = before.run.indexOf(before.run.at(-1)!) - 1
  const step = (s: Solved<R>, q: number) => mul(s.matrices[q + 1]!, inverse(s.matrices[q]!))
  for (const q of [first, last]) {
    if (!before.aligned.has(q) || joined.aligned.has(q)) continue
    const c = Math.floor(q / stride), n = c * stride, e = n + stride
    if (!pairs[c] || before.run[e] !== before.run[n]! + 1 || joined.run[e]! <= joined.run[n]! + 1) continue
    const pick = dominant(pairs[c]!)
    if (!pick || next.chain.picks.get(c) !== pick) continue
    const measured = step(before, q)
    if (!agrees(pairs[c]!.matrices[pick]!, measured) || agrees(step(joined, q), measured)) continue
    const extra = Array.from({ length: stride }, (_, i) => n + i).filter((k) => k !== q && !agrees(step(joined, k), IDENTITY_MATRIX))
    if (!extra.length || extra.some((k) => joined.aligned.has(k) || !joined.regions.has(k))) continue
    const rests = extra.map((k) => ({ q: k, region: joined.regions.get(k)!, m: IDENTITY_MATRIX, base: step(joined, k) }))
    if ((await confirmedRests(ops, rests)).size === extra.length) return true
  }
  return false
}

// During a fade many pixels fail both readings. Require consecutive
// confirmations all the way to the cut before accepting a smaller majority.
const confirmedEnds = (supported: Set<number>, count: number) => {
  const ends = new Set<number>()
  for (const direction of [1, -1]) {
    const run: number[] = []
    for (let q = direction === 1 ? 0 : count - 1; supported.has(q); q += direction) run.push(q)
    if (run.length >= TRACKS.CHAIN) for (const q of run) ends.add(q)
  }
  return ends
}

// The longer alignments can hide a wrong pick on one step and move the
// error to its neighbour when fitted again. Test the pick itself.
const recheckSteps = async <R>(ops: TrackOps<R>, lead: Kept<R>, pairs: TrackPair[], timing: Timing, single: boolean) => {
  const { model, states, regions, aligned, motions, run } = lead.solved
  const { votes } = ops
  if (model !== 'translation' || aligned.size < TRACKS.CHAIN || !votes) return
  const jobs: VoteJob<R>[] = [], rests: VoteJob<R>[] = []
  for (const [q, state] of states) {
    if (state === HOLD || aligned.has(q) || !regions.has(q)) continue
    const pick = lead.chain.picks.get(q)
    if (state === MOVE) {
      if (timing !== 'stepped' || !single || pick === undefined) continue
      if (states.get(q - 1) !== HOLD && states.get(q + 1) !== HOLD) continue
    }
    const pair = pairs[q]!, k = dominant(pair)
    if (k === undefined || k === pick) continue
    const base = motions[q]!
    if (k === 0) {
      if (state === REDRAW && (run[q] === 0 || run[q + 1] === run.at(-1)) && !agrees(base, IDENTITY_MATRIX)) {
        rests.push({ q, region: regions.get(q)!, m: IDENTITY_MATRIX, base })
      }
      continue
    }
    const candidate = pair.matrices[k]!, m = project(candidate, model)
    if (!agrees(m, candidate) || agrees(base, m)) continue
    const step = shift(m)
    if (state === MOVE && maxDifference(shift(base), step) >= maxAbs(step)) continue
    jobs.push({ q, region: regions.get(q)!, m, base })
  }
  if (!jobs.length && !rests.length) return

  // Extending the curve past its measured moves can start a pan backwards
  // or keep it moving after it stops. Confirm rest on the lead itself.
  const held = await confirmedRests(ops, rests)

  // A guess can point the wrong way entirely. A turn must beat both the
  // guess and standing still on the lead's region, even if another track saw it.
  const choose = async (steps: VoteJob<R>[], minimumTexture: number) => {
    const guesses = steps.filter(({ q }) => states.get(q) === REDRAW)
    const asks = [...steps, ...guesses.map((job) => ({ ...job, base: null }))]
    const answers = await votes(asks, asks.length)
    const moving = new Set(guesses.filter((_, i) => {
      const vote = answers[steps.length + i]!
      return favoured(vote, 0.5, 0.5) && vote[3]! >= minimumTexture
    }))
    const ends = timing === 'continuous' && minimumTexture === 0 && moving.size >= TRACKS.CHAIN
      ? confirmedEnds(new Set(steps.flatMap((job, i) => moving.has(job) && favoured(answers[i]!, 0.5, 0.5) ? [job.q] : [])), pairs.length)
      : undefined
    return steps.filter((job, i) => {
      if (states.get(job.q) === MOVE) return favoured(answers[i]!, 0.75, 0.5)
      return ends?.has(job.q) || (moving.has(job) && favoured(answers[i]!, 0.75, 1 / 3))
    })
  }
  const chosen = jobs.length ? await choose(jobs, 0) : []
  if (!chosen.length && !held.size) return

  // The same extrapolation can also miss a small step on either side of a turn.
  const beside = new Set<number>()
  for (const { q } of chosen) if (states.get(q) === REDRAW) {
    for (const i of [q - 1, q + 1]) {
      if (states.get(i) === REDRAW && !held.has(i) && regions.has(i) && !dominant(pairs[i]!)) beside.add(i)
    }
  }
  if (beside.size) {
    const checks = [...beside].map((q) => ({ q, span: 1, region: regions.get(q)!, init: IDENTITY_MATRIX }))
    const found = await ops.measure(checks, model)
    const next = checks.flatMap(({ q, region }, i) => {
      const base = motions[q]!, m = found[i]!
      return agrees(base, m) ? [] : [{ q, region, m, base }]
    })
    // These steps lack a dominant candidate. Require the same texture as a change of speed.
    if (next.length) chosen.push(...await choose(next, 0.1))
  }
  const changed = motions.slice(), checked = new Map(states)
  for (const q of held) {
    changed[q] = IDENTITY_MATRIX
    checked.set(q, HOLD)
  }
  for (const { q, m } of chosen) {
    changed[q] = m
    checked.set(q, MOVE)
  }
  const solved = await solveMotions(ops, { motions: changed, states: checked, regions, model })
  for (const { q, m } of chosen) {
    if (!solved.aligned.has(q) || !agrees(mul(solved.matrices[q + 1]!, inverse(solved.matrices[q]!)), m)) return
  }
  return (await checkedTrack(ops, lead.chain, solved, lead.track.support)).kept
}

// A weak region can leave a zoom following its last step through many redraws.
// Use a wider region only where the same zoom wins the entire shot and a full
// interval of predictions disagrees with the motion measured across it.
const recheckZoom = async <R>(ops: TrackOps<R>, lead: Kept<R>, pairs: TrackPair[], stride: number, fullFrame: () => R) => {
  const { model, aligned, states, regions, motions } = lead.solved
  if (model !== 'similarity' || aligned.size < TRACKS.CHAIN || !ops.votes) return
  if ([...states.values()].includes(HOLD)) return
  const moves = [...states].flatMap(([q, state]) => state === MOVE ? [q] : [])
  const first = Math.min(...moves), end = Math.max(...moves) + 1
  if (first < stride && motions.length - end < stride) return
  const seeds: Matrix[] = []
  let left = false, right = false
  for (const [c, pair] of pairs.entries()) {
    const k = dominant(pair)
    if (!k || pair.models[k] !== model) return
    if (lead.chain.picks.has(c) && lead.chain.picks.get(c) !== k) return
    const m = pair.matrices[k]!
    seeds.push(m.map((x, i) => IDENTITY_MATRIX[i]! + (x - IDENTITY_MATRIX[i]!) / stride))
    const a = c * stride, b = a + stride
    if (states.get(a) !== REDRAW || states.get(b - 1) !== REDRAW) continue
    if (agrees(mul(lead.matrices[b]!, inverse(lead.matrices[a]!)), m)) continue
    if (b <= first) left = true
    if (a >= end) right = true
  }
  if (!left && !right) return

  const region = fullFrame()
  const before = left ? Array.from({ length: first }, (_, i) => first - 1 - i) : []
  const after = right ? Array.from({ length: motions.length - end }, (_, i) => end + i) : []
  const inside = [...states].flatMap(([q, state]) => state === REDRAW && first < q && q < end ? [q] : [])
  const jobs = [...before, ...after, ...inside].map((q) => ({
    q, span: 1, region, init: seeds[Math.min(Math.floor(q / stride), seeds.length - 1)]!,
  }))
  const found = await ops.measure(jobs, model)
  const votes = await ops.votes(jobs.map(({ q }, i) => ({ q, region, m: found[i]!, base: null })), jobs.length)
  const confirmed = new Map<number, Matrix>()
  jobs.forEach(({ q, init }, i) => {
    const m = found[i]!, expected = shift(init)
    const [fixed, follows, closer] = votes[i]!
    if (follows! >= 0.75 && follows! > fixed! && closer! < 0.5 &&
      maxDifference(shift(m), expected) < maxAbs(expected)) confirmed.set(q, m)
  })

  // Walk outwards from the measured middle. A second fit can disqualify
  // an alignment. Stop that end there and fit once more without it.
  for (let pass = 0; pass < 2; pass++) {
    const changed = { motions: motions.slice(), states: new Map(states), regions: new Map(regions), model }
    for (const side of [before, after]) {
      let stopped = false
      for (const q of side) {
        stopped ||= !confirmed.has(q)
        if (!stopped) continue
        confirmed.delete(q)
        changed.motions[q] = IDENTITY_MATRIX
        changed.states.delete(q)
        changed.regions.delete(q)
      }
    }
    for (const [q, m] of confirmed) {
      changed.motions[q] = m
      changed.states.set(q, MOVE)
      changed.regions.set(q, region)
    }
    const solved = await solveMotions(ops, changed)
    const missed = [...confirmed.keys()].filter((q) => !solved.aligned.has(q))
    if (!missed.length) return (await checkedTrack(ops, lead.chain, solved, lead.track.support)).kept
    for (const q of missed) confirmed.delete(q)
  }
}

/** The stationary track gets no credit on a pair held by a kept moving track. */
export const identityTrack = (pairs: TrackPair[], n: number, held?: boolean[]): Track => ({
  model: 'identity', support: npMean(pairs.map((p, q) => held?.[q] ? 0.0 : p.supports[0]!)), size: [H, W], frames: n,
})

/** tracks.estimate after the chains: each merged chain whose support reaches SUPPORT and that is rigid solved through
 * _kept after the tracks kept before it; then the join of two kept tracks that move alike (solved again after every
 * other); the identity's support less the pairs a moving track holds on its own region; the tracks by falling support
 * (a stable sort, the identity first among equals). A live judge can keep both tracks for a separate evidence
 * check even when the motion fit would allow them to join. On an enlarged live picture the source
 * dimensions allow one disputed hold on the leading track to be measured again before the colour checks.
 * For a live zoom the whole frame can confirm the motion where the track ran out of measurements.
 * With live timing, keep coarse tracks separate if joining loses a measured stop.
 * On consecutive pairs a dominant alternative can replace a guess on the same region. Reconsider a
 * picked step only beside a hold on a single surviving track.
 * Once more than `most` tracks move apart it ends and gives them unjoined, more than `most`, so that the caller refuses
 * the shot by their number: the chains after the end were never solved. (A join solves a track again and can make it like
 * a third, so joins could have brought a few of these shots back under the limit. They are refused all the same.) */
export const estimateOf = async <R>(
  ops: TrackOps<R>, pairs: TrackPair[], merged: Chain<R>[], rigid: { support: number, rigid: boolean }[], stride: number, n: number,
  { log, mayJoin, source, fullFrame, timing, most = Infinity }: {
    log?: { kept: { chain: number | [number, number], ok: boolean, tests: Kept<R>['tests'] }[], alike: { i: number, j: number, alike: boolean }[] },
    mayJoin?: (a: Track, b: Track) => boolean,
    source?: Size,
    fullFrame?: () => R,
    timing?: Timing,
    most?: number,
  } = {},
) => {
  if (log && ops.canSkipSample) ops = { ...ops, canSkipSample: undefined }
  const same = (a: Kept<R>, b: Kept<R>) => alike(a.matrices, b.matrices) && (!mayJoin || mayJoin(a.track, b.track))
  const kept: Kept<R>[] = []
  const over = () => kept.length > most && kept.filter((b, j) => !kept.slice(0, j).some((a) => same(a, b))).length > most
  for (const [i, chain] of merged.entries()) {
    if (!(rigid[i]!.support >= REF.SUPPORT && rigid[i]!.rigid)) continue
    const r = await keptOf(ops, pairs, chain, stride, n, kept.map((k) => k.matrices), rigid[i]!.support)
    log?.kept.push({ chain: i, ok: !!r.kept, tests: r.tests })
    if (r.kept) kept.push(r.kept)
    if (over()) break
  }
  if (!over()) await joinAll(kept, same, async (i, j, rest) => {
    const chain = join(kept[i]!.chain, kept[j]!.chain)
    // a joined track is not checked again for SUPPORT (its picks hold all of kept[i]'s, so its support is no less) or
    // _rigid: the reference's
    const r = await keptOf(ops, pairs, chain, stride, n, rest.map((k) => k.matrices), supportOf(pairs, chain.picks))
    const prior = kept[i]!.track.support >= kept[j]!.track.support ? kept[i]! : kept[j]!
    const joined = timing && stride > 1 && r.kept && await losesStop(ops, prior.solved, r.kept, pairs, stride) ? null : r.kept
    log?.kept.push({ chain: [i, j], ok: !!joined, tests: r.tests })
    return joined
  }, log?.alike)
  if (kept.length && kept.length <= most && (source || fullFrame || timing)) {
    const lead = kept.reduce((a, b) => b.track.support > a.track.support ? b : a)
    let fixed
    if (stride > 1 && fullFrame) fixed = await recheckZoom(ops, lead, pairs, stride, fullFrame)
    if (stride === 1 && timing) fixed = await recheckSteps(ops, lead, pairs, timing, kept.length === 1)
    if (stride === 1 && source) fixed = await recheckHold(ops, fixed ?? lead, source) ?? fixed
    if (fixed) kept[kept.indexOf(lead)] = fixed
  }
  const held = heldPairs(kept, pairs.length, stride)
  const still = identityTrack(pairs, n, held)
  const tracks = ordered([still, ...kept.map((k) => k.track)])
  return { tracks, kept, held, identity: still.support }
}

/** estimate's join: for i from the last kept track down, for j from the last down to i + 1 (the bound read once, as
 * Python's range), two that move alike are solved again as one (`again(i, j, the others in order)`); a joined one takes
 * i's place and j is dropped, and the loop goes on with the joined one at i. */
export const joinAll = async <K>(kept: K[], same: (a: K, b: K) => boolean, again: (i: number, j: number, rest: K[]) => Promise<K | null>, log?: { i: number, j: number, alike: boolean }[]) => {
  for (let i = kept.length - 1; i >= 0; i--) {
    for (let j = kept.length - 1; j > i; j--) {
      const alikeNow = same(kept[i]!, kept[j]!)
      log?.push({ i, j, alike: alikeNow })
      if (!alikeNow) continue
      const r = await again(i, j, kept.filter((_, k) => k !== i && k !== j))
      if (r) { kept[i] = r; kept.splice(j, 1) }
    }
  }
  return kept
}

/** The pairs a moving track holds on its own region (left out of the identity's support): pair q is in the chain's
 * regions and the track's matrices at frames stride q and stride (q + 1) are exactly equal. */
export const heldPairs = (kept: { chain: { regions: Map<number, unknown> }, matrices: Matrix[] }[], count: number, stride: number) =>
  Array.from({ length: count }, (_, q) => kept.some((k) => k.chain.regions.has(q) && k.matrices[stride * q]!.every((v, i) => v === k.matrices[stride * q + stride]![i])))

/** The tracks by falling support, a stable sort (the identity, first, stays first among equals). */
export const ordered = <T extends { support: number }>(tracks: T[]) => tracks.map((t, i) => [t, i] as const).sort((a, b) => b[0].support - a[0].support || a[1] - b[1]).map(([t]) => t)
