/** What the host gives the gate's follows and stuck passes (slice 6, step 5; tabgate1 design 2.2 (9), (10)): which
 * tracks move, each moving track's step from a source frame to its neighbours (evaluate._follows), each one's reading
 * of an output and the pixels it moves REACH px or more (evaluate.stuck's `far`), laid out in the gate's word buffer
 * (src/wgsl/gate.wgsl `follow`). Everything here is decided from the matrices in doubles, as the reference decides it;
 * the card reads it. Pure: no card. */

import type { Matrix, Track } from '../record/track.ts'
import type { Plan, Rect } from '../render/host.ts'

import { H, W } from '../host.ts'
import { IDENTITY, matrixOf, moves, readingOf } from '../record/track.ts'
import { moveOf, positionsOf, rectOf, separable, sxOf, syOf } from '../render/host.ts'
import { MOVE_WORDS, writeMove } from '../render/index.ts'

/** evaluate.REACH, ALONE */
export const REACH = 2
export const ALONE = 6
/** Outputs and source frames a batch holds at most, each with its own records (card.ts MOST_OUTPUTS). */
export const SLOTS = 64

/** The shot as these passes need it: every track's matrices, its length in frames, and how far in px the lead must carry a held
 * drawing for the gate to count it (evaluate.CARRY unless given). */
export type Shot = { tracks: Track[], count: number, carry?: number }

/** render.moves of every track: the indices of those whose matrices change over the shot (ev:336). */
export const movingOf = (tracks: Track[]) => tracks.flatMap((t, i) => (moves(t) ? [i] : []))

/** evaluate._follows's step of a track from frame n to frame m (ev:338): M(m) M(n)^-1. */
export const stepOf = (track: Track, n: number, m: number): Matrix => readingOf(track, m, matrixOf(track, n))

/** evaluate.stuck's `far` at pixel (x, y) under `a`, as the reference writes it (ev:375, 381-382): geometry.grid's
 * position less the pixel's, squared and summed in doubles, against REACH ** 2. torch squares by a product (pow by 2). */
export const farAt = (a: Matrix, x: number, y: number, bound = REACH * REACH) => {
  const d = a[6]! * x + a[7]! * y + a[8]!
  const dx = (a[0]! * x + a[1]! * y + a[2]!) / d - x, dy = (a[3]! * x + a[4]! * y + a[5]!) / d - y
  return dx * dx + dy * dy >= bound
}

// For a translation, positions between consecutive powers of two
// have the same double spacing. Adding one moves an even number of
// steps, preserving halfway rounding and the difference from the index.
// Recheck at either boundary, including when approaching zero.
const spanOf = (s: number) => {
  const n = Math.floor(Math.abs(s))
  if (!(n >= 1 && n < 2 ** 30)) return 1
  const lower = 1 << (31 - Math.clz32(n))
  return s > 0 ? 2 * lower - n : Math.max(1, n - lower)
}

const leastSquare = (shift: number, size: number) => {
  let least = Infinity
  for (let i = 0; i < size;) {
    const s = i + shift, d = s - i
    least = Math.min(least, d * d)
    i += spanOf(s)
  }
  return least
}

/** Minimum squared displacement of a unit translation on the entire raster.
 * A non-translation keeps the per-pixel test at any nonnegative bound. */
export const translationMinimum = (a: Matrix) =>
  separable(a) && a[0] === 1 && a[4] === 1 && a[8] === 1 && Number.isFinite(a[2]) && Number.isFinite(a[5])
    ? leastSquare(a[2]!, W) + leastSquare(a[5]!, H) : -1

/** Whether any centre in this rectangle reaches a squared displacement. For separable
 * readings the greatest column and row can occur together. Even a translation can
 * cross the threshold only at an interior pixel because of double rounding. */
export const reaches = (a: Matrix, [x0, x1, y0, y1]: Rect, bound: number) => {
  if (!separable(a)) throw new Error('reaches needs a separable reading')
  if (x0 === x1 || y0 === y1) return false
  if (farAt(a, x0, y0, bound)) return true
  const linear = a[0] === 1 && a[4] === 1 && a[8] === 1
  let mostX = 0
  for (let x = x0; x < x1;) {
    const s = sxOf(a, x), dx = s - x
    mostX = Math.max(mostX, dx * dx)
    x += linear ? spanOf(s) : 1
  }
  for (let y = y0; y < y1;) {
    const s = syOf(a, y), dy = s - y
    if (!(mostX + dy * dy < bound)) return true
    y += linear ? spanOf(s) : 1
  }
  return false
}

/** A sufficient proof that gateStuck cannot see a move of REACH pixels. Include pixels
 * outside the visible rectangle. The stuck check can still read them. */
export const belowReach = (a: Matrix) => {
  if (separable(a)) return !reaches(a, [0, W, 0, H], REACH * REACH)
  // Use displaced()'s actual float32 coefficients. The norm of the affine part
  // is convex. If all corners pass, each linear term is under 4 px. At 1080p
  // the denominator and projective correction cost under 0.003 px at |q| <=
  // 1e-6. Reserve 0.01 px in total to include float32 arithmetic and division.
  const e = a.map((v, i) => Math.fround(v / a[8]! - (i === 0 || i === 4 ? 1 : 0)))
  const q = Math.abs(e[6]!) * (W - 1) + Math.abs(e[7]!) * (H - 1)
  if (!(q <= 1e-6)) return false
  for (const x of [0, W - 1]) for (const y of [0, H - 1]) {
    const dx = e[0]! * x + e[1]! * y + e[2]!
    const dy = e[3]! * x + e[4]! * y + e[5]!
    if (!(dx * dx + dy * dy < (REACH - 0.01) * (REACH - 0.01))) return false
  }
  return true
}

export type MotionChecks = 'none' | 'strict' | 'all'

/** A strict match also sets that track's may bit. Stuck needs at least one
 * track reaching REACH, torn needs every one. Only torn can count at a cut. */
export const motionChecks = (shot: Shot, moving: number[], plan: Plan): MotionChecks => {
  let near = false, far = false
  for (const k of moving) {
    if (belowReach(readingOf(shot.tracks[k]!, plan.n, plan.samples[k]!))) near = true
    else far = true
    if (near && far) return plan.n > 0 && plan.n + 1 < shot.count ? 'strict' : 'none'
  }
  return far ? 'all' : 'none'
}

/** Whether every moving track other than the lead is strictly below REACH.
 * In a strict-only check, any stuck pixel must then follow the lead. */
export const onlyLead = (shot: Shot, moving: number[], plan: Plan) =>
  moving.includes(plan.leadTrack) && moving.every(k => k === plan.leadTrack ||
    belowReach(readingOf(shot.tracks[k]!, plan.n, plan.samples[k]!)))

/** Add the row's square before comparing. Subtracting it from the bound would round differently. */
const firstOf = (sorted: Float64Array, bound: number, extra = 0) => {
  let lo = 0, hi = sorted.length
  while (lo < hi) {
    const mid = (lo + hi) >> 1
    if (sorted[mid]! + extra >= bound) hi = mid
    else lo = mid + 1
  }
  return lo
}

// A translation often has long runs of exactly equal squares. Count each
// run with its full length, including when a square recurs later.
// Limit the pairwise comparisons before switching to sorted ranks.
const rankRuns = (a: Matrix, cols: Uint32Array) => {
  if (a[0] !== 1 || a[4] !== 1 || a[8] !== 1 || !Number.isFinite(a[2])) return
  const starts: number[] = [], squares: number[] = []
  let previous = Number.NaN
  for (let x = 0; x < cols.length;) {
    const s = x + a[2]!, d = s - x
    const square = d * d
    if (square !== previous) {
      if (squares.length === 32) return
      starts.push(x)
      squares.push(square)
      previous = square
    }
    x += spanOf(s)
  }
  starts.push(cols.length)
  const below = (bound: number, extra: number) => {
    let count = 0
    for (let i = 0; i < squares.length; i++) {
      if (!(squares[i]! + extra >= bound)) count += starts[i + 1]! - starts[i]!
    }
    return count
  }
  for (let i = 0; i < squares.length; i++) cols.fill(below(squares[i]!, 0), starts[i], starts[i + 1])
  return below
}

// A zoom's squared displacements usually increase to both sides
// of their minimum. Merge those sides and verify the order, since
// rounding can introduce an extra turn.
const mergeSides = (dx: Float64Array, centre: number, cols: Uint32Array) => {
  const sorted = new Float64Array(dx.length)
  let left = centre - 1, right = centre, rank = 0, previous = -1
  for (let i = 0; i < dx.length; i++) {
    const x = left < 0 || (right < dx.length && dx[right]! <= dx[left]!) ? right++ : left--
    const value = dx[x]!
    if (!(value >= previous)) return
    if (value !== previous) rank = i
    sorted[i] = value
    previous = value
    cols[x] = rank
  }
  return sorted
}

const rankSorted = (a: Matrix, cols: Uint32Array) => {
  const w = cols.length
  const dx = new Float64Array(w)
  let centre = 0
  for (let x = 0; x < w; x++) {
    const d = sxOf(a, x) - x
    dx[x] = d * d
    if (dx[x]! < dx[centre]!) centre = x
  }
  let sorted = mergeSides(dx, centre, cols)
  if (!sorted) {
    sorted = dx.slice().sort()
    for (let x = 0; x < w; x++) cols[x] = x > 0 && dx[x] === dx[x - 1] ? cols[x - 1]! : firstOf(sorted, dx[x]!)
  }
  return (bound: number, extra: number) => firstOf(sorted, bound, extra)
}

/** `farOf` of every pixel under a separable `a`, as integers the card compares: a column's square depends on the column
 * alone and a row's on the row, so `far` is the double sum of the two reaching `bound` (REACH ** 2; evaluate.carried's
 * CARRY ** 2). The card cannot add doubles, so `cols[x]` counts the columns whose square is under column x's and
 * `rows[y]` the columns whose square, with row y's, stays under the bound: those are the smallest (the sum grows with
 * either square), and (x, y) is far exactly when cols[x] >= rows[y]. Exact where rounding makes some columns far and
 * others not (`farAt` of each pixel, by the tests). With a destination, both axes borrow its prefix. */
export const farOf = (a: Matrix, [h, w]: [number, number] = [H, W], bound = REACH * REACH, out?: Uint32Array) => {
  if (!separable(a)) throw new Error('far: the integers are for a separable move')
  if (out && out.length < w + h) throw new Error('insufficient rank storage')
  const cols = out ? out.subarray(0, w) : new Uint32Array(w)
  const rows = out ? out.subarray(w, w + h) : new Uint32Array(h)
  const below = rankRuns(a, cols) ?? rankSorted(a, cols)
  if (a[4] === 1 && a[8] === 1) {
    for (let y = 0; y < h;) {
      const s = y + a[5]!, d = s - y
      const end = y + spanOf(s)
      rows.fill(below(bound, d * d), y, end)
      y = end
    }
  } else {
    for (let y = 0; y < h; y++) {
      const d = syOf(a, y) - y
      rows[y] = below(bound, d * d)
    }
  }
  return { cols, rows }
}

// ---- the gate's word buffer (gate.wgsl `follow`), in u32 words

/** A record: [0] a flag (stuck: the lead, read from the moved picture), [1] separable (positions or far's integers
 * follow the record), [2] and [3] their offsets in the buffer, then the move as render.wgsl's Move. */
export const RECORD = 4 + MOVE_WORDS
/** A separable move's bilinear sample per column and row, or -1 outside. */
export const POSITIONS = W + H
/** A follows record (a moving track to one neighbour) with room for its positions, and a stuck record (a moving track
 * at an output) with room for far's integers. */
export const FRAME_RECORD = RECORD + POSITIONS
export const OUTPUT_RECORD = RECORD + W + H
/** The follows word of every pixel first (W x H); then (step 6) the holds plane, one bit a pixel of the one source frame
 * whose `_holds` the card made last (src/wgsl/holds.wgsl: pixel i at bit i % 32 of word i / 32), and its tag (which
 * making of it the plane holds; a word, then room to 64); then the identity's positions, then SLOTS source frames'
 * records (two neighbours by the moving tracks), then SLOTS outputs' records, then SLOTS outputs' CARRY integers of the
 * lead (`carryWords`). */
export const HOLDS = W * H
export const TAG = HOLDS + (W * H) / 32
export const IDENT = TAG + 64
/** The joined mask uses only a record's separable flag and the two rank addresses.
 * Equal zero ranks make column >= row true everywhere for either distance test. */
export const ALL_RECORD = IDENT + POSITIONS
export const ALL_RANKS = ALL_RECORD + 4
const FRAMES = ALL_RANKS + POSITIONS
const outputsAt = (moving: number) => FRAMES + SLOTS * 2 * moving * FRAME_RECORD
export const frameAt = (slot: number, moving: number) => FRAMES + slot * 2 * moving * FRAME_RECORD
export const outputAt = (slot: number, moving: number) => outputsAt(moving) + slot * moving * OUTPUT_RECORD
export const carryAt = (slot: number, moving: number) => outputsAt(moving) + SLOTS * moving * OUTPUT_RECORD + slot * (W + H)
/** The buffer's words for `moving` moving tracks. */
export const wordsOf = (moving: number) => carryAt(SLOTS, moving)

const views = (words: number, spare?: Uint32Array) => {
  if (spare && spare.length < words) throw new Error('insufficient record storage')
  const u = spare ? spare.subarray(0, words).fill(0) : new Uint32Array(words)
  return { u, f: new Float32Array(u.buffer, u.byteOffset, words), i: new Int32Array(u.buffer, u.byteOffset, words) }
}

/** The identity positions and one constant rank table shared by every eligible output. */
export const identityWords = () => {
  const { u, f } = views(FRAMES - IDENT)
  positionsOf(IDENTITY, [H, W], f)
  u.set([1, 1, ALL_RANKS, ALL_RANKS + W], POSITIONS)
  return f
}

/** Frame n's follows records, to be written at `at` (frameAt): for its neighbours n - 1 then n + 1, each moving track's
 * step as a move, with its positions where it is separable (else the card reads per pixel in float32, class 2). A
 * neighbour past the shot's ends is left out by the card (gate.wgsl `before`, `after`), its records unread.
 * Share filter tiles for two-axis translations. In a set of tracks a zero step contributes no flags.
 * With spare storage the result borrows its prefix until the next write. */
export const frameWords = (shot: Shot, moving: number[], n: number, at: number, spare?: Uint32Array) => {
  const T = moving.length
  const { u, f, i } = views(2 * T * FRAME_RECORD, spare)
  let shareColumns = T > 0 && n > 0 && n + 1 < shot.count
  ;[n - 1, n + 1].forEach((m, j) => {
    if (m < 0 || m >= shot.count) return
    moving.forEach((k, s) => {
      const o = (j * T + s) * FRAME_RECORD
      const step = stepOf(shot.tracks[k]!, n, m)
      const sep = separable(step)
      u[o + 1] = sep ? 1 : 0
      u[o + 2] = at + o + RECORD
      const move = moveOf(step)
      const still = T > 1 && move.x.d === 0 && move.y.d === 0
      // A near-translation can still have a cross term and no position table.
      shareColumns &&= sep && move.translation && (still || (!move.x.whole && !move.y.whole))
      writeMove(u, f, i, o + 4, move)
      if (sep) positionsOf(step, [H, W], f.subarray(o + RECORD, o + FRAME_RECORD))
    })
  })
  return { words: u, shareColumns }
}

/** An output's stuck records, to be written at `at` (outputAt): each moving track's reading of frame n at the output's
 * instant (ev:378, the matrix `_readings` keeps, the same as the plan's), flagged when it is the lead (its moved frame
 * is the engine's moved picture); where separable its rectangle (render.shows) and far's integers, else the card
 * decides both per pixel in float32 (class 2). With spare storage the result borrows its prefix until the next write. */
export const outputWords = (shot: Shot, moving: number[], plan: Plan, at: number, spare?: Uint32Array) => {
  const T = moving.length
  const { u, f, i } = views(T * OUTPUT_RECORD, spare)
  moving.forEach((k, s) => {
    const o = s * OUTPUT_RECORD
    const a = readingOf(shot.tracks[k]!, plan.n, plan.samples[k]!)
    const sep = separable(a)
    u[o] = k === plan.leadTrack ? 1 : 0
    u[o + 1] = sep ? 1 : 0
    u[o + 2] = at + o + RECORD
    u[o + 3] = at + o + RECORD + W
    writeMove(u, f, i, o + 4, moveOf(a), sep ? rectOf(a, [H, W]) : undefined)
    if (sep) farOf(a, [H, W], REACH * REACH, u.subarray(o + RECORD, o + OUTPUT_RECORD))
  })
  return u
}
