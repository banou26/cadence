/** What the host makes for one output of a moved shot (spec 6.2): in doubles as the reference's host and card make them,
 * then rounded to float32 once. The lead's move and what frame n shows, the border fill's candidates, and every reading
 * of the last guard (evaluate._readings: each frame around t, each track in the record's order). */

import type { Shot } from '../record/index.ts'
import type { Curve, Matrix, Track } from '../record/track.ts'

import { f32, unnormalized, WHITE } from '../host.ts'
import { UNIT } from '../source/host.ts'
import { REFERENCE, type Size } from '../source/size.ts'
import { bracketsOf, nearest } from '../record/timeline.ts'
import { axisOf, curveOf, farthest, IDENTITY, inv3, isTranslation, matrixOf, mul, normalized, sample, stands, taps } from '../record/track.ts'

/** render.FAR: frames over 12 from t never fill a border pixel. */
export const FAR = 12
/** render.RING, OTHER, OFF, LEVEL (72d69fd, out/agents/review-border1/browser.md): a frame fills a side of the border
 * only where it shows frame n's picture along that side's RING outer pixels: refused when over OTHER of them lie over
 * OFF outside its 3 x 3, or when their mean lift is over LEVEL. */
export const RING = 8
export const OTHER = 0.2
export const LEVEL = 4 / 255
/** evaluate.NEAR as the card compares it. */
export const NEAR32 = f32(24 / 255)
/** The working values' gain (the reference's scale: white at WHITE of 65535) and its inverse, which the last step
 * divides out so that a viewer sees the source's levels. */
export const GAIN = f32(WHITE / 65535)
export const DISPLAY = f32(65535 / WHITE)

/** The RGB bytes of captured RGBA words, in the order the reference hashes them. */
export const rgbOf = (words: Uint32Array) => {
  const out = new Uint8Array(words.length * 3)
  for (let i = 0; i < words.length; i++) {
    const w = words[i]!
    out[3 * i] = w & 255
    out[3 * i + 1] = (w >>> 8) & 255
    out[3 * i + 2] = (w >>> 16) & 255
  }
  return out
}

/** One axis of a translation: whole pixels, and the 8 weights unless it is a copy. */
export type Axis = { d: number, base: number, frac: number, whole: boolean, w: Float32Array }

/** How a frame is moved to the instant: a translation (rows by `y`, then columns by `x`, geometry._shift_axis) or any
 * other matrix, read per pixel from its displacement, made of `e` = f32 of (r0 - 1, r1, r2, r3, r4 - 1, r5, r6, r7)
 * (class 2: a zoom's matrix at an instant is a homography, its corners interpolated one by one). */
export type Move = { r: Matrix, translation: boolean, x: Axis, y: Axis, e: Float32Array }

/** The output pixels a reading under `a` shows, where `a` is separable (a1, a3, a6, a7 exactly 0): every column whose
 * position lies within the outer pixel centres widened by 1e-6, and every row; [x0, x1) x [y0, y1). Else undefined:
 * the card decides per pixel. */
export type Rect = [number, number, number, number]

/** A frame that may fill the border: how it is moved to the instant (and the output pixels it shows, where that is a
 * rectangle), and how frame n's pixels are read in it to judge it (`judge`: M(m) M(n)^-1, its bilinear positions where
 * separable, as a reading's). Only when measuring the edge, `reach` widens what it shows by half a source pixel. */
export type Candidate = { m: number, move: Move, rect?: Rect, reach?: Rect, judge: Move } & Sampling
/** A live plan can carry the original double matrix of a single-use grid until the renderer writes it. */
export type Sampling = { positions?: Positions, positionMatrix?: Matrix }
export type Positions = { xs: Float32Array, ys: Float32Array }
/** The side of a bare output pixel under a separable lead (render._single: the argmax of -sx, sx - (w - 1), -sy,
 * sy - (h - 1), the first on a tie): per column its larger past and which (0 left, 1 right), per row (2 top, 3
 * bottom); each past as two float32 (hi, lo) so that the card compares the doubles. */
export type Sides = { x: Float32Array, y: Float32Array }

export type Kind = 'own' | 'stands' | 'carried'

/** One reading of the last guard: frame `frame` under track `track` moved to t. `own` when frame is n, else `stands`
 * (the reading is the identity within allclose) or `carried`. `positions`: where it is separable, the bilinear read's
 * position of every column then every row (grid_sample's, float32), and whether each lies inside the frame. */
export type Reading = {
  frame: number, track: number, a: Matrix, kind: Kind, stands: boolean, move: Move
} & Sampling

/** A graphic that keeps its place over the moving picture (render.wgsl `keep`): the blocks near it, and the frames that
 * tell it from the picture: how frame n's pixels are read in each, and in an output's plan how it is moved to the instant. */
export type Kept = { zone: Uint32Array, beside: { m: number, judge: Move, move?: Move }[] }

export type Plan = {
  /** the lead's move, its index among the tracks, and what frame n shows under it where that is a rectangle */
  t: number, n: number, other: number | undefined, lead: Move, leadTrack: number, rect?: Rect
  /** Bits for the sides that keep the lead's own edge, left to bottom in the order of render._single. */
  own: number
  /** Measure any gap beyond the half pixel reach of the frames that agree on that side. */
  measureEdge?: boolean
  /** For a separable lead with an exposed edge, the side of every bare pixel by column and row. */
  sides?: Sides, sideMatrix?: Matrix
  /** where it is not (a zoom): output pixels it surely shows (`innerOf`), which the border's passes need not visit */
  inner?: Rect
  /** Sides a live projection can expose, before excluding those that keep their own edge. */
  projectedSides?: number
  /** Layers still required by the gate when no side can request a fill. */
  borderHistory?: { m: number }[]
  candidates: Candidate[], readings: Reading[]
  kept?: Kept
  /** sample(track, t) of every track */
  samples: Matrix[]
}

const axis = (d: number): Axis => {
  const a = axisOf(d)
  return { ...a, w: a.whole ? new Float32Array(8) : taps(a.frac) }
}

export const moveOf = (a: Matrix): Move => {
  const r = normalized(a)
  return {
    r, translation: isTranslation(r), x: axis(r[2]!), y: axis(r[5]!),
    e: Float32Array.from([r[0]! - 1, r[1]!, r[2]!, r[3]!, r[4]! - 1, r[5]!, r[6]!, r[7]!]),
  }
}

/** Display the prepared source frame unchanged. Sampling the camera curve at n
 * can still move a drawing when the track steps on twos or threes. */
export const sourcePlan = (n: number, size: Size = REFERENCE): Plan => ({
  n, t: n, other: undefined, leadTrack: 0, lead: moveOf(IDENTITY), rect: [0, size.width, 0, size.height],
  own: 0, candidates: [], readings: [], samples: [IDENTITY],
})

export const separable = (a: Matrix) => a[1] === 0 && a[3] === 0 && a[6] === 0 && a[7] === 0

/** geometry.grid's position of column x (and of row y) under a separable `a`: (a0 x + a1 y + a2) / (a6 x + a7 y + a8)
 * in doubles, where a1 y, a6 x and a7 y are 0 and add nothing. */
export const sxOf = (a: Matrix, x: number) => (a[0]! * x + a[2]!) / a[8]!
export const syOf = (a: Matrix, y: number) => (a[4]! * y + a[5]!) / a[8]!

/** render.shows over a separable `a`: the columns and rows within `reach` plus 1e-6 of the outer centres.
 * An empty rectangle when none qualifies. */
export const rectOf = (a: Matrix, [h, w]: [number, number], reach = 0): Rect => {
  const e = 1e-6 + reach
  // Each axis is monotone, so every centre between the first and last visible ones is visible.
  const span = (n: number, at: (i: number) => number) => {
    const inside = (s: number) => s >= -e && s <= n - 1 + e
    let lo = 0, hi = n
    while (lo < hi && !inside(at(lo))) lo++
    while (hi > lo && !inside(at(hi - 1))) hi--
    return [lo, hi] as const
  }
  const [x0, x1] = span(w, (x) => sxOf(a, x)), [y0, y1] = span(h, (y) => syOf(a, y))
  return x0 === x1 || y0 === y1 ? [0, 0, 0, 0] : [x0, x1, y0, y1]
}

/** Whether rectangle `inner` lies inside `outer`. */
const within = (inner: Rect, outer: Rect) =>
  inner[0] === inner[1] || (inner[0] >= outer[0] && inner[1] <= outer[1] && inner[2] >= outer[2] && inner[3] <= outer[3])

const axisPositions = (n: number, scale: number, shift: number, z: number, values: Float32Array = new Float32Array(n)) => {
  if (scale === 1 && z === 1 && n > 1 && Number.isFinite(shift)) {
    let lo = 0, hi = n
    while (lo < n && lo + shift < -0.5) values[lo++] = -1
    while (hi > lo && hi - 1 + shift > n - 0.5) values[--hi] = -1
    // At most one in-range sample per side needs clamping. The rest round within [-1, 1].
    const end = n - 1
    if (lo < hi && lo + shift < 0) values[lo++] = 0
    if (hi > lo && hi - 1 + shift > end) values[--hi] = end
    for (let k = lo; k < hi; k++) values[k] = (k + shift) * 2 / end - 1
    // Halving is exact here. The typed stores perform the first and last float32 roundings.
    for (let k = lo; k < hi; k++) values[k] = f32(values[k]! + 1) / 2 * end
  } else for (let k = 0; k < n; k++) {
    const s = (scale * k + shift) / z
    values[k] = s >= -0.5 && s <= n - 0.5 ? unnormalized(s, n) : -1
  }
  return values
}

/** Store the outside marker before rounding. With a destination, the returned axes borrow its prefix. */
export const positionsOf = (a: Matrix, [h, w]: [number, number], out?: Float32Array): Positions => {
  if (out && out.length < w + h) throw new Error('insufficient position storage')
  return {
    xs: axisPositions(w, a[0]!, a[2]!, a[8]!, out?.subarray(0, w)),
    ys: axisPositions(h, a[4]!, a[5]!, a[8]!, out?.subarray(w, w + h)),
  }
}

/** Where the lead is not separable (a zoom): a rectangle of output pixels it surely shows, the quad its frame's outer
 * pixel centres are carried back to, MARGIN pixels in (the card decides a pixel's `shows` in float32, within a
 * thousandth of a pixel): the border's passes visit the frame less it, every value the same. Undefined when the quad is
 * not one or the rectangle is empty. */
export const innerOf = (a: Matrix, [h, w]: [number, number]): Rect | undefined => {
  const MARGIN = 2
  const b = inv3(a)
  const back = (sx: number, sy: number) => {
    const z = b[6]! * sx + b[7]! * sy + b[8]!
    return [(b[0]! * sx + b[1]! * sy + b[2]!) / z, (b[3]! * sx + b[4]! * sy + b[5]!) / z, z] as const
  }
  const tl = back(0, 0), tr = back(w - 1, 0), bl = back(0, h - 1), br = back(w - 1, h - 1)
  if ([tl, tr, bl, br].some((p) => !(p[2] > 0)) || !(tl[0] < tr[0] && bl[0] < br[0] && tl[1] < bl[1] && tr[1] < br[1])) return undefined
  const x0 = Math.max(0, Math.ceil(Math.max(tl[0], bl[0]) + MARGIN)), x1 = Math.min(w, Math.floor(Math.min(tr[0], br[0]) - MARGIN) + 1)
  const y0 = Math.max(0, Math.ceil(Math.max(tl[1], tr[1]) + MARGIN)), y1 = Math.min(h, Math.floor(Math.min(bl[1], br[1]) - MARGIN) + 1)
  return x0 < x1 && y0 < y1 ? [x0, x1, y0, y1] : undefined
}

/** The sides of a separable lead's bare pixels. With a destination, the returned axes borrow its prefix. */
export const sidesOf = (a: Matrix, [h, w]: [number, number], out?: Float32Array): Sides => {
  if (out && out.length < 3 * (w + h)) throw new Error('insufficient side storage')
  const x = out ? out.subarray(0, 3 * w) : new Float32Array(3 * w)
  const y = out ? out.subarray(3 * w, 3 * (w + h)) : new Float32Array(3 * h)
  for (let i = 0; i < w; i++) {
    const s = sxOf(a, i), left = -s, right = s - (w - 1)
    const v = Math.max(left, right), hi = f32(v), o = 3 * i
    x[o] = hi
    x[o + 1] = f32(v - hi)
    x[o + 2] = left >= right ? 0 : 1
  }
  for (let i = 0; i < h; i++) {
    const s = syOf(a, i), top = -s, bottom = s - (h - 1)
    const v = Math.max(top, bottom), hi = f32(v), o = 3 * i
    y[o] = hi
    y[o + 1] = f32(v - hi)
    y[o + 2] = top >= bottom ? 2 : 3
  }
  return { x, y }
}

/** Sides where every assigned pixel is less than render.STRIP past its edge. Empty sides have no bit.
 * The column wins a tie with the row, as in torch.argmax. */
export const ownMask = (a: Matrix, [h, w]: [number, number]): number => {
  const strip = 1.5, eps = 1e-6
  const right = w - 1, bottom = h - 1
  const far = [0, 0, 0, 0]
  const mask = () => far.reduce((bits, depth, i) => depth > eps && depth < strip ? bits | (1 << i) : bits, 0)
  const z = (x: number, y: number) => a[6]! * x + a[7]! * y + a[8]!
  const visit = (x: number, y: number, want: number, witness = false) => {
    const d = z(x, y)
    const sx = (a[0]! * x + a[1]! * y + a[2]!) / d, sy = (a[3]! * x + a[4]! * y + a[5]!) / d
    const dx = Math.max(-sx, sx - right), dy = Math.max(-sy, sy - bottom)
    const side = dx >= dy ? (sx < 0 ? 0 : 1) : (sy < 0 ? 2 : 3)
    if (witness && side !== want) return false
    const depth = Math.max(dx, dy)
    if (depth > far[side]!) far[side] = depth
    if (side === want) return false
    return (want === 0 ? -sx : want === 1 ? sx - right : want === 2 ? -sy : sy - bottom) > eps
  }
  // Along a row sx is a ratio of linear functions. With no pole its derivative has one sign, and the
  // numerator of the derivative is linear in y. Checking both outer rows suffices. Likewise for sy.
  const across = (i: number, y: number) => a[i]! * z(0, y) - a[6]! * (a[i + 1]! * y + a[i + 2]!)
  const down = (i: number, x: number) => a[i + 1]! * z(x, 0) - a[7]! * (a[i]! * x + a[i + 2]!)
  const least = Math.min(z(0, 0), z(right, 0), z(0, bottom), z(right, bottom))
  const forward = least > 0 &&
    across(0, 0) >= 0 && across(0, bottom) >= 0 && down(3, 0) >= 0 && down(3, right) >= 0
  if (forward && separable(a)) {
    const x = right >> 1, y = bottom >> 1
    const sx = sxOf(a, x), sy = syOf(a, y)
    if (sx >= 0 && sx <= right && sy >= 0 && sy <= bottom) {
      // Each exposed side reaches its full depth on the other axis's visible centre line.
      visit(0, y, 0)
      visit(right, y, 1)
      visit(x, 0, 2)
      visit(x, bottom, 3)
      return mask()
    }
  }
  if (forward && h >= 1 && w >= 1 && Number.isInteger(h) && Number.isInteger(w) && Number.isFinite(least)) {
    // Rounded products and sums are monotone in each coordinate.
    // Bound positive depth with the most outward numerator and the
    // least denominator, which can occur at different corners.
    const known = (side: number, upper: number) => {
      if (upper <= eps) return true
      const last = side < 2 ? bottom : right
      for (const j of [Math.floor(last / 2), 0, last]) {
        if (side < 2) visit(side ? right : 0, j, side, true)
        else visit(j, side === 2 ? 0 : bottom, side, true)
        if (far[side]! >= strip || (far[side]! > eps && upper < strip)) return true
      }
      return false
    }
    const axis = (i: number, side: number, end: number) => {
      const x = a[i]! * right, y = a[i + 1]! * bottom, shift = a[i + 2]!
      return known(side, -(Math.min(0, x) + Math.min(0, y) + shift) / least) &&
        known(side + 1, (Math.max(0, x) + Math.max(0, y) + shift) / least - end)
    }
    if (axis(0, 0, right) && axis(3, 2, bottom)) return mask()
    far.fill(0)
  }
  if (!forward) {
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) visit(x, y, -1)
  } else {
    // Walk inward only while the other axis hides this side. Its first win is its deepest on the line.
    // If the distance to this edge falls faster than the other axis moves, a loss at the perimeter
    // is a loss on the whole line. The derivatives share a denominator, so the same endpoint test applies.
    const rows = [0, bottom].every((y) => across(0, y) > Math.abs(across(3, y)))
    const cols = [0, right].every((x) => down(3, x) > Math.abs(down(0, x)))
    for (let side = 0; side < 4; side++) {
      const column = side < 2, lines = column ? h : w, extent = column ? w : h
      for (let j = 0; j < lines && far[side]! < strip; j++) {
        for (let i = 0; i < extent; i++) {
          const k = side % 2 ? extent - 1 - i : i
          if (!visit(column ? k : j, column ? j : k, side) || (column ? rows : cols)) break
        }
      }
    }
  }
  return mask()
}

// The motion checks work in the reference raster. Evaluate the curve there first,
// then conjugate by the map from one set of pixel centres to the other.
const displayGrid = ([h, w]: Track['size'], display?: Size) => {
  if (!display || (display.width === w && display.height === h)) return
  const x = display.width / w, y = display.height / h
  const forward = [x, 0, (x - 1) / 2, 0, y, (y - 1) / 2, 0, 0, 1]
  const back = inv3(forward)
  const project = (m: Matrix) => m[8] === 1 && isTranslation(m, 0)
    ? [1, 0, x * m[2]!, 0, 1, y * m[5]!, 0, 0, 1]
    : mul(mul(forward, m), back)
  return { size: [display.height, display.width] as Track['size'], project }
}

/** The shot's tracks, curves, treatment of thin strips and optional presentation raster, made once. */
export const shotOf = (shot: Shot, fill?: 'own' | 'neighbour', display?: Size) => {
  const { tracks, lead, tau, zone } = shot.moved!
  const grid = display && displayGrid(tracks[lead]!.size, display)
  return { tracks, lead, tau, curves: tracks.map((t) => curveOf(t)), count: shot.frames[1] - shot.frames[0] + 1,
    ...(fill && { fill }), ...(grid && { grid }), ...(zone && { zone }) }
}
export type Moved = ReturnType<typeof shotOf> & { measureEdge?: boolean, readingsOnly?: boolean }

/** What frame n's pixels near a still graphic are judged by: on each side the nearest frame, of six, whose picture lies a
 * pixel or more further along, that on the side of instant `t` first. Without one the camera is too slow for the graphic
 * to be seen moving. Measured on the track's own raster, so that a display of any size takes the frames that the checks took. */
export const keptOf = ({ tracks, lead, count, grid, zone }: Moved, n: number, t = n): Kept | undefined => {
  if (!zone) return
  const track = tracks[lead]!, back = inv3(matrixOf(track, n))
  const beside: Kept['beside'] = []
  for (const side of t > n ? [1, -1] : [-1, 1]) {
    for (let m = n + side; m >= 0 && m < count && Math.abs(m - n) <= 6; m += side) {
      const a = mul(matrixOf(track, m), back)
      if (farthest(a, track.size) < 1) continue
      beside.push({ m, judge: moveOf(grid ? grid.project(a) : a) })
      break
    }
  }
  return beside.length ? { zone, beside } : undefined
}

const matrixAt = (tracks: Track[], curves: Curve[], t: number) => tracks.map((track, i) => sample(track, t, curves[i]))

// Border checks map drawing n to another drawing. Only the sampling move depends on the instant between them.
type Judged = Pick<Candidate, 'judge'> & Sampling
const judgedOf = new WeakMap<Moved, { n: number, entries: Map<number, Judged>, identity?: Positions }>()

// A matrix multiplied by its own inverse can retain tiny cross terms.
// Bound both displaced() numerators using the shader's float32 coefficients.
// This also bounds |q| by 1e-8, leaving a factor of 100 inside shows().
const fullyVisible = ({ e }: Move, [h, w]: [number, number]) => {
  const span = (i: number) => Math.abs(e[i]!) * w + Math.abs(e[i + 1]!) * h
  const q = span(6)
  return span(0) + Math.abs(e[2]!) + w * q < 1e-8 && span(3) + Math.abs(e[5]!) + h * q < 1e-8
}

// The projected coordinates are ratios of affine forms with a positive
// denominator. Each side's least clearance occurs at a corner. Limit the
// absolute terms in displaced() so rounding, including sideOf's final
// coordinate addition, stays well inside the 0.01 pixel margin.
const projectedSides = ({ e }: Move, [h, w]: [number, number]) => {
  const right = w - 1, bottom = h - 1
  const span = (i: number) => Math.abs(e[i]!) * right + Math.abs(e[i + 1]!) * bottom
  const q = span(6)
  if (!(w >= 1 && h >= 1 && w <= 4096 && h <= 4096 && q <= 0.01 && span(0) + Math.abs(e[2]!) + right * q <= 64 &&
    span(3) + Math.abs(e[5]!) + bottom * q <= 64)) return
  let sides = 0
  for (const x of [0, right]) for (const y of [0, bottom]) {
    const z = 1 + e[6]! * x + e[7]! * y
    const sx = (x + e[0]! * x + e[1]! * y + e[2]!) / z
    const sy = (y + e[3]! * x + e[4]! * y + e[5]!) / z
    if (sx <= 0.01) sides |= 1
    if (sx >= right - 0.01) sides |= 2
    if (sy <= 0.01) sides |= 4
    if (sy >= bottom - 0.01) sides |= 8
  }
  return sides
}

/** Everything the card needs at shot-local time `t`. In live checks, giving the next output's drawing
 * (count at the end) lets the renderer write single-use grids straight into its upload table. */
export const planOf = (s: Moved, t: number, keepAll = false, next?: number): Plan => {
  const direct = s.readingsOnly && !keepAll && next !== undefined
  const { tracks, lead, curves, count, grid } = s
  const size = grid?.size ?? tracks[0]!.size
  const n = nearest(t, count)
  const now = bracketsOf(t, count)
  const at = matrixAt(tracks, curves, t)
  const samples = grid ? at.map(grid.project) : at
  const frameOf = grid ? (track: Track, index: number) => grid.project(matrixOf(track, index)) : matrixOf
  const leadTrack = tracks[lead]!
  const inverses = samples.map(inv3)
  const source = frameOf(leadTrack, n)
  const a = mul(source, inverses[lead]!)
  const move = moveOf(a)
  const rect = separable(a) ? rectOf(a, size) : undefined
  const check = direct && s.measureEdge && !rect
  const still = check && move.translation && fullyVisible(move, size)
  const inner = rect || still ? undefined : innerOf(a, size)
  const projected = check && inner && !move.translation ? projectedSides(move, size) : undefined
  const full = still || projected === 0
  const border = !full && (!rect || rect[0] !== 0 || rect[1] !== size[1] || rect[2] !== 0 || rect[3] !== size[0])
  const own = border && s.fill === 'own' ? ownMask(a, size) : 0
  // An exact translation can expose only the side in the direction of each nonzero offset.
  const ownOnly = s.readingsOnly && !keepAll && own && rect && a[0] === 1 && a[4] === 1 && a[8] === 1 &&
    (a[2] === 0 || (own & (a[2]! < 0 ? 1 : 2))) && (a[5] === 0 || (own & (a[5]! < 0 ? 4 : 8)))
  // render._fill: every frame but n within FAR of t, nearest first, the earlier of two equally near
  const order: number[] = []
  for (let m = Math.max(0, n - FAR); m <= n + FAR && m < count; m++) {
    if (m !== n && Math.abs(m - t) <= FAR) order.push(m)
  }
  order.sort((p, q) => Math.abs(p - t) - Math.abs(q - t) || p - q)
  let back: Matrix | undefined
  let cache = judgedOf.get(s)
  if (!cache || cache.n !== n) {
    cache = { n, entries: new Map(), identity: cache?.identity }
    judgedOf.set(s, cache)
  }
  const candidates: Candidate[] = []
  const noFill = projected !== undefined && (projected & ~own) === 0
  const borderHistory: Plan['borderHistory'] = ownOnly || still || noFill ? [] : undefined
  for (const m of order) {
    const frame = frameOf(leadTrack, m)
    const am = mul(frame, inverses[lead]!)
    const rectM = separable(am) ? rectOf(am, size) : undefined
    const reach = s.measureEdge && rectM ? rectOf(am, size, 0.5) : undefined
    // A candidate that cannot paint a pixel can still cover a gap within half a pixel of its edge.
    const shown = reach ?? rectM
    const covered = shown && rect && within(shown, rect)
    if (keepAll || !covered) {
      if (borderHistory) {
        // Preserve the singular matrix check even without a sampling table.
        back ??= inv3(source)
        borderHistory.push({ m })
        continue
      }
      let judged = cache.entries.get(m)
      if (!judged) {
        back ??= inv3(source)
        const j = mul(frame, back)
        judged = { judge: moveOf(j) }
        if (separable(j)) {
          if (direct && next !== n) judged.positionMatrix = j
          else judged.positions = positionsOf(j, size)
        }
        if (!judged.positionMatrix) cache.entries.set(m, judged)
      }
      candidates.push({
        m, move: moveOf(am), rect: rectM, ...(reach && { reach }),
        ...judged,
      })
    }
  }
  const readings: Reading[] = []
  for (const f of now) {
    tracks.forEach((track, i) => {
      const primary = f === n && i === lead
      const am = primary ? a : mul(frameOf(track, f), inverses[i]!)
      const still = stands(am)
      let positions, positionMatrix
      if (separable(am)) {
        const exact = still && am.every((v, j) => v === IDENTITY[j])
        if (exact) positions = cache.identity ??= positionsOf(IDENTITY, size)
        else if (direct) positionMatrix = am
        else positions = positionsOf(am, size)
      }
      readings.push({
        frame: f, track: i, a: am, stands: still, kind: f === n ? 'own' : still ? 'stands' : 'carried',
        move: primary ? move : moveOf(am), positions, ...(positionMatrix && { positionMatrix }),
      })
    })
  }
  // In every plan of frame n or in none, since what is prepared once a source frame depends on it.
  const kept = keptOf(s, n, t)
  for (const b of kept?.beside ?? []) b.move = moveOf(mul(frameOf(leadTrack, b.m), inverses[lead]!))
  return {
    t, n, other: now.find((f) => f !== n), lead: move, leadTrack: lead, own, measureEdge: s.measureEdge,
    rect: full ? [0, size[1], 0, size[0]] : rect,
    ...(rect && border && (direct ? { sideMatrix: a } : { sides: sidesOf(a, size) })), ...(inner && !full && { inner }),
    ...(projected !== undefined && !full && { projectedSides: projected }),
    candidates, ...(borderHistory && { borderHistory }), readings, ...(kept && { kept }), samples,
  }
}

/** Two samples per pixel of travel up to 64 pixels, then a fixed bound on the full picture pass. */
export const MOST_STEPS = 128
/** The shortest way worth a pass, in pixels: it changes 999 pixels of 1,000 by up to 4 codes. */
const LEAST_WAY = 0.25
/** Where mpv's sphinx kernel reaches its first zero, in source frames. */
const SPHINX_RADIUS = 1.4302966531242027

/** Motion blur presets: open shutter duration in source frames, and whether weights follow mpv's sphinx bell. */
export const BLUR_MODES = Object.freeze({
  off: { open: 0, bell: false },
  light: { open: 0.25, bell: false },
  sphinx30: { open: 0.7275, bell: true },
} as const)
export type MotionBlur = keyof typeof BLUR_MODES

/** Sphinx weight at a relative position in the exposure. The series avoids cancellation near the centre. */
export const sphinxWeight = (u: number) => {
  const x = Math.PI * SPHINX_RADIUS * (2 * u - 1), x2 = x * x
  let sum = 1, term = 1
  for (let n = 1; n <= 18; n++) {
    term = -term * x2 / (2 * n * (2 * n + 3))
    sum += term
  }
  return sum
}

const weights = new Map<number, readonly number[]>()
const weightsFor = (count: number, bell: boolean) => {
  const key = bell ? count : -count
  let w = weights.get(key)
  if (!w) {
    w = Object.freeze(Array.from({ length: count }, (_, i) => bell ? sphinxWeight((i + 0.5) / count) : 1))
    weights.set(key, w)
  }
  return w
}

/** Motion blur. While a shutter is open about shot-local time `t` according to `blur`, the camera goes on, and it smears
 * the picture along its way. `steps`, for equal parts of that time: how a pixel is read in the picture of `t`, at the
 * place where the camera had it then, with precomputed `weights` (1 for flat light, sphinx bell for sphinx30).
 * `stands`: the mark by which a pixel of a still graphic keeps its place at `t` (render.wgsl `keep`), or 0. */
export const smearOf = (s: Moved, t: number, blur: MotionBlur) => {
  const { open, bell } = BLUR_MODES[blur]
  if (!open || t > s.count - 0.5) return
  const { tracks, lead, curves, count, grid } = s, track = tracks[lead]!, size = grid?.size ?? track.size
  const curve = curves[lead]!
  const at = (part: number) => sample(track, t + open * (part - 0.5), curve, 1)
  const translation = curve.plain && curve.times.length > 1
  const read = (now: Matrix, then: Matrix) => {
    // For a translation only the offsets survive. Match the matrix product's positive zero.
    const a = translation && Number.isFinite(now[2]) && Number.isFinite(now[5]) && Number.isFinite(then[2]) && Number.isFinite(then[5])
      ? [1, 0, 0 + (now[2]! - then[2]!), 0, 1, 0 + (now[5]! - then[5]!), 0, 0, 1]
      : mul(now, inv3(then))
    return grid ? grid.project(a) : a
  }
  const eighths = Array.from({ length: 9 }, (_, i) => at(i / 8))
  const way = 8 * Math.sqrt(Math.max(...eighths.slice(1).map((m, i) => farthest(read(m, eighths[i]!), size))))
  if (way < LEAST_WAY) return
  // Two samples per pixel of travel keep diagonal stripes and the frame edge smooth.
  const length = Math.min(MOST_STEPS, Math.max(4, Math.ceil(2 * way))), now = eighths[4]!
  const n = nearest(t, count), beside = keptOf(s, n, t)?.beside[0]
  let margin = 0
  const steps = Array.from({ length }, (_, k) => {
    const m = read(now, at((k + 0.5) / length))
    if (translation && !beside) margin = Math.max(margin, Math.abs(m[2]!), Math.abs(m[5]!))
    return m
  })
  // Only unmasked translations can read every tap without a projection or a boundary check.
  return { steps, weights: weightsFor(length, bell), margin: margin < Math.min(...size) ? Math.ceil(margin) : 0, stands: !beside ? 0 : beside.m > n ? 16 : 1 }
}
export type Way = NonNullable<ReturnType<typeof smearOf>>

/** The host's model of the card's texel() for the tab's own bytes (render.wgsl): each byte through UNIT, each product
 * rounded alone, the sums in order, the offset added, clipped, times GAIN. Pixel i of RGBA bytes. */
export const texelOf = (rgba: Uint8Array, i: number, m: number[][], o: number[]) => {
  const u = [UNIT[rgba[4 * i]!]!, UNIT[rgba[4 * i + 1]!]!, UNIT[rgba[4 * i + 2]!]!]
  return [0, 1, 2].map((c) => {
    const r = m[c]!
    const s = f32(f32(f32(f32(r[0]! * u[0]!) + f32(r[1]! * u[1]!)) + f32(r[2]! * u[2]!)) + o[c]!)
    return f32(Math.min(1, Math.max(0, s)) * GAIN)
  })
}
