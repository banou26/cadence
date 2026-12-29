/** The track at any instant, as the reference makes it on its host (tracks.runs, knots, _curve, sample; geometry._taps):
 * plain doubles in the reference's order of operations, scipy's PchipInterpolator and PPoly arithmetic included. The
 * model is out/agents/render1/track.mjs, measured equal to the reference on every translation and identity track of 29
 * moved shots and within 6.2e-13 px on its zooms (spec 6.1). A matrix is 9 doubles, row major. */

export const REST = 4
export const EQUAL = 1e-3
export const LOBES = 4

export type Model = 'identity' | 'translation' | 'similarity' | 'homography'

/** A track of a shot of `frames` frames: `matrices` holds 9 doubles a frame (none for the identity). */
export type Track = { model: Model, support: number, size: [number, number], frames: number, matrices?: Float64Array }

export type Matrix = number[]

export const IDENTITY: Matrix = [1, 0, 0, 0, 1, 0, 0, 0, 1]

export const matrixOf = (track: Track, n: number): Matrix => {
  if (!track.matrices) return [...IDENTITY]
  const row = track.matrices.subarray(9 * n, 9 * n + 9)
  const out: Matrix = []
  for (let i = 0; i < row.length; i++) out.push(row[i]!)
  return out
}

export const corners = ([h, w]: [number, number]): [number, number][] => [[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]]

/** geometry.apply of a matrix to a point. */
export const apply = (m: Matrix, [x, y]: [number, number]): [number, number] => {
  const d = m[6]! * x + m[7]! * y + m[8]!
  return [(m[0]! * x + m[1]! * y + m[2]!) / d, (m[3]! * x + m[4]! * y + m[5]!) / d]
}

/** Largest absolute coordinate difference between two equal-sized rows. */
export const maxDifference = (a: number[], b: number[]) => {
  let result = 0
  for (let i = 0; i < a.length; i++) result = Math.max(result, Math.abs(a[i]! - b[i]!))
  return result
}

/** The farthest a matrix moves a corner of a picture of this size, px, squared. */
export const farthest = (m: Matrix, size: [number, number]) => Math.max(...corners(size).map((c) => {
  const [x, y] = apply(m, c), dx = x - c[0], dy = y - c[1]
  return dx * dx + dy * dy
}))

/** Gaussian elimination with partial pivoting (the first largest pivot), then back substitution. */
export const solve = (a: number[][], b: number[]): number[] => eliminate(a.map((row, i) => [...row, b[i]!]), b.length)

// Corner fits build the augmented rows directly. Only these private rows may be overwritten.
const eliminate = (m: number[][], n = m.length): number[] => {
  for (let c = 0; c < n; c++) {
    let p = c
    for (let r = c + 1; r < n; r++) if (Math.abs(m[r]![c]!) > Math.abs(m[p]![c]!)) p = r
    if (m[p]![c] === 0) throw new Error('singular matrix')
    ;[m[c], m[p]] = [m[p]!, m[c]!]
    for (let r = c + 1; r < n; r++) {
      const f = m[r]![c]! / m[c]![c]!
      if (f !== 0) for (let k = c; k <= n; k++) m[r]![k] = m[r]![k]! - f * m[c]![k]!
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

// With zeros below the diagonal, solve keeps every pivot and skips all elimination.
const solve3 = (m: Matrix, x: number, y: number, z: number): number[] => {
  if (m[3] === 0 && m[6] === 0 && m[7] === 0 && m[0] && m[4] && m[8]) {
    const w = z / m[8]
    const v = (y - m[5]! * w) / m[4]
    return [(x - m[1]! * v - m[2]! * w) / m[0], v, w]
  }
  return eliminate([[m[0]!, m[1]!, m[2]!, x], [m[3]!, m[4]!, m[5]!, y], [m[6]!, m[7]!, m[8]!, z]])
}

/** tracks._to_track: where screen points sit in track coordinates. */
export const toTrack = (m: Matrix, points: [number, number][]): [number, number][] => points.map(([x, y]) => {
  const p = solve3(m, x, y, 1)
  return [p[0]! / p[2]!, p[1]! / p[2]!]
})

/** Track coordinates of screen points as interleaved x and y values, in the same order as toTrack. */
export const trackPoints = (m: Matrix, points: [number, number][]) => {
  // A normalized affine matrix with no row swap needs one elimination for all right sides.
  // The solver skips subtraction for a zero factor, including underflow to signed zero.
  if (m[6] === 0 && m[7] === 0 && m[8] === 1 && m[0] && Math.abs(m[3]!) <= Math.abs(m[0])) {
    const f = m[3]! / m[0]
    const d = f === 0 ? m[4]! : m[4]! - f * m[1]!
    const ty = f === 0 ? m[5]! : m[5]! - f * m[2]!
    if (d) {
      const out: number[] = []
      for (const [x, y] of points) {
        const v = ((f === 0 ? y : y - f * x) - ty) / d
        out.push((x - m[1]! * v - m[2]!) / m[0], v)
      }
      return out
    }
  }
  return toTrack(m, points).flat()
}

/** tracks._from_corners: the homography that takes four track points to the screen's corners. */
export const fromCorners = (trackPoints: [number, number][], screenPoints: [number, number][]): Matrix => {
  const rows: number[][] = []
  trackPoints.forEach(([u, v], i) => {
    const [x, y] = screenPoints[i]!
    rows.push([u, v, 1, 0, 0, 0, -x * u, -x * v, x], [0, 0, 0, u, v, 1, -y * u, -y * v, y])
  })
  const m = eliminate(rows)
  m.push(1)
  return m
}

const holds = new WeakMap<Track, { h: number, w: number, frames: number, data: Float64Array, held: [number, number][] }>()

const unchanged = (a: Float64Array, b: Float64Array) => {
  if (a.length !== b.length) return false
  for (let i = 0; i < a.length; i++) if (!Object.is(a[i], b[i])) return false
  return true
}

const repeats = (data: Float64Array, n: number) => {
  for (let i = 9 * n; i < 9 * n + 9; i++) if (!Object.is(data[i], data[i - 9])) return false
  return true
}

const heldOf = (track: Track, starts?: number[][]): [number, number][] => {
  if (!track.matrices) return [[0, track.frames - 1]]
  const [h, w] = track.size
  const old = holds.get(track)
  if (old && old.h === h && old.w === w && old.frames === track.frames && unchanged(old.data, track.matrices)) return old.held
  const c = corners(track.size)
  const out: [number, number][] = []
  let first = 0, start: number[] | undefined
  for (let n = 0; n < track.frames; n++) {
    if (n && repeats(track.matrices, n)) continue
    const current = trackPoints(matrixOf(track, n), c)
    if (!start || maxDifference(current, start) > EQUAL) {
      if (start) out.push([first, n - 1])
      first = n
      start = current
      starts?.push(current)
    }
  }
  if (start) out.push([first, track.frames - 1])
  holds.set(track, { h, w, frames: track.frames, data: track.matrices.slice(), held: out })
  return out
}

/** tracks.runs: the holds as [first, last] frames, consecutive frames whose corners lie within EQUAL in track space. */
export const runs = (track: Track): [number, number][] => heldOf(track).map(([first, last]) => [first, last])

/** render.moves: whether the track's matrices change over the shot. */
export const moves = (track: Track) => heldOf(track).length > 1

const knotValues = (held: [number, number][], read: (first: number, k: number) => number[]) => {
  const times: number[] = [], values: number[][] = []
  held.forEach(([first, last], k) => {
    if (last - first + 1 > REST) {
      const before = k ? Math.min(held[k - 1]![1] - held[k - 1]![0], REST - 1) : 0
      const after = k + 1 < held.length ? Math.min(held[k + 1]![1] - held[k + 1]![0], REST - 1) : 0
      times.push(first + before / 2, last - after / 2)
      values.push(read(first, k), read(first, k))
    } else {
      times.push((first + last) / 2)
      values.push(read(first, k))
    }
  })
  return { times, values }
}

/** tracks.knots: a hold of up to REST frames gives a knot at its centre; a longer one a knot at each end, moved in by
 * half the neighbouring hold's length less one frame, at most 1.5. A knot's matrix is its hold's first frame's. */
export const knots = (track: Track) => knotValues(heldOf(track), (first) => matrixOf(track, first))

/** Interleaved coordinates of the given points at each knot. Both ends of a rest use the same row. */
export const knotPoints = (track: Track, points: [number, number][]) => {
  const c = corners(track.size)
  const same = points.length === c.length && points.every(([x, y], i) => Object.is(x, c[i]![0]) && Object.is(y, c[i]![1]))
  const starts: number[][] = []
  const held = heldOf(track, same ? starts : undefined)
  // A cached boundary has no coordinates. Read its first frame once, including for a two-knot rest.
  return knotValues(held, (first, k) => starts[k] ??= trackPoints(matrixOf(track, first), points))
}

const sign = (x: number) => (x > 0 ? 1 : x < 0 ? -1 : 0)

// scipy's three point rule for the end slopes
const edge = (h0: number, h1: number, m0: number, m1: number) => {
  const d = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
  if (sign(d) !== sign(m0)) return 0
  if (sign(m0) !== sign(m1) && Math.abs(d) > 3 * Math.abs(m0)) return 3 * m0
  return d
}

const interior = (h0: number, h1: number, m0: number, m1: number) => {
  if (sign(m1) !== sign(m0) || m1 === 0 || m0 === 0) return 0
  const w1 = 2 * h1 + h0, w2 = h1 + 2 * h0
  return 1.0 / ((w1 / m0 + w2 / m1) / (w1 + w2))
}

// PPoly adds the terms in ascending order. Horner evaluation changes the last bits.
const cubic = (a: number, b: number, c: number, d: number, s: number) => {
  let res = 0.0 + d * 1.0, z = s
  res = res + c * z
  z = z * s
  res = res + b * z
  z = z * s
  return res + a * z
}

/** Largest coordinate error at an interior knot if that knot is omitted.
 * Only the cubic bridging the gap is evaluated, with PCHIP's one-sided end slopes. */
export const knotError = (x: number[], points: number[][], i: number) => {
  const before = points[i - 2], left = points[i - 1]!, right = points[i + 1]!, after = points[i + 2]
  const h = x[i + 1]! - x[i - 1]!, s = x[i]! - x[i - 1]!
  const hl = before ? x[i - 1]! - x[i - 2]! : 0
  const hr = after ? x[i + 2]! - x[i + 1]! : 0
  let error = 0
  for (let j = 0; j < left.length; j++) {
    const m = (right[j]! - left[j]!) / h
    const ml = before ? (left[j]! - before[j]!) / hl : m
    const mr = after ? (after[j]! - right[j]!) / hr : m
    const a = before ? interior(hl, h, ml, m) : after ? edge(h, hr, m, mr) : m
    const b = after ? interior(h, hr, m, mr) : before ? edge(h, hl, m, ml) : m
    const t = (a + b - 2 * m) / h
    const predicted = cubic(t / h, (m - a) / h - t, a, left[j]!, s)
    error = Math.max(error, Math.abs(predicted - points[i]![j]!))
  }
  return error
}

/** scipy's PchipInterpolator of one coordinate: PPoly's four coefficients of every interval, c[k][i]. */
export const pchip = (x: number[], y: number[]): number[][] => {
  const n = x.length
  const h: number[] = [], m: number[] = []
  for (let i = 0; i < n - 1; i++) {
    h.push(x[i + 1]! - x[i]!)
    m.push((y[i + 1]! - y[i]!) / h[i]!)
  }
  const d: number[] = []
  if (n === 2) d[0] = d[1] = m[0]!
  else {
    for (let i = 1; i < n - 1; i++) {
      d[i] = interior(h[i - 1]!, h[i]!, m[i - 1]!, m[i]!)
    }
    d[0] = edge(h[0]!, h[1]!, m[0]!, m[1]!)
    d[n - 1] = edge(h[n - 2]!, h[n - 3]!, m[n - 2]!, m[n - 3]!)
  }
  const c: number[][] = [[], [], [], []]
  for (let i = 0; i < n - 1; i++) {
    const t = (d[i]! + d[i + 1]! - 2 * m[i]!) / h[i]!
    c[0]!.push(t / h[i]!)
    c[1]!.push((m[i]! - d[i]!) / h[i]! - t)
    c[2]!.push(d[i]!)
    c[3]!.push(y[i]!)
  }
  return c
}

// the interval PPoly evaluates at: x[i] <= at < x[i + 1], the last one closed
const interval = (x: number[], at: number) => {
  let i = 0, end = x.length - 1
  while (i + 1 < end) {
    const mid = (i + end) >> 1
    if (at < x[mid]!) end = mid
    else i = mid
  }
  return i
}

// the derivative's PPoly: 3 c0, 2 c1, c2
const slope = (c: number[][], i: number, s: number) => {
  let res = 0.0 + c[2]![i]! * 1.0, z = s
  res = res + (2 * c[1]![i]!) * z
  z = z * s
  return res + (3 * c[0]![i]!) * z
}

export type Curve = { times: number[], values: Matrix[], plain: boolean, cs: number[][][] }

/** tracks._curve: the cubic through the knots, of (tx, ty) for a translation or the identity, else of the four
 * corners' track coordinates. Made once a track. */
export const curveOf = (track: Track): Curve => {
  const { times, values } = knots(track)
  const plain = track.model === 'identity' || track.model === 'translation'
  const points = values.map((v) => (plain ? [v[2]!, v[5]!] : trackPoints(v, corners(track.size))))
  const cs = times.length > 1 ? points[0]!.map((_, j) => pchip(times, points.map((p) => p[j]!))) : []
  return { times, values, plain, cs }
}

/** tracks.sample: the track's matrix at time `t` (source frames of the shot). Past its first and last knot it goes on
 * at the speed it has there, to `past` frames before the first frame and after the last, and holds beyond. */
export const sample = (track: Track, t: number, curve: Curve = curveOf(track), past = 0.5): Matrix => {
  const { times, values, plain, cs } = curve
  if (times.length === 1) return [...values[0]!]
  const inside = Math.min(Math.max(t, times[0]!), times[times.length - 1]!)
  const reach = Math.min(Math.max(t, -past), track.frames - 1 + past) - inside
  const i = interval(times, inside), s = inside - times[i]!
  const at = cs.map((c) => cubic(c[0]![i]!, c[1]![i]!, c[2]![i]!, c[3]![i]!, s) + reach * slope(c, i, s))
  if (plain) return [1, 0, at[0]!, 0, 1, at[1]!, 0, 0, 1]
  const c = corners(track.size)
  return fromCorners([[at[0]!, at[1]!], [at[2]!, at[3]!], [at[4]!, at[5]!], [at[6]!, at[7]!]], c)
}

/** A 3 x 3 product in the plain order. */
export const mul = (a: Matrix, b: Matrix): Matrix => {
  const out: Matrix = []
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      let s = 0
      for (let k = 0; k < 3; k++) s += a[3 * i + k]! * b[3 * k + j]!
      out.push(s)
    }
  }
  return out
}

/** The inverse by `solve` of the three unit vectors. */
export const inv3 = (m: Matrix): Matrix => {
  const a = solve3(m, 1, 0, 0), b = solve3(m, 0, 1, 0), c = solve3(m, 0, 0, 1)
  return [a[0]!, b[0]!, c[0]!, a[1]!, b[1]!, c[1]!, a[2]!, b[2]!, c[2]!]
}

/** The matrix an output pixel at time t reads frame `n` with, before normalizing: M(n) inv(M(t)) (`mt` = sample(t)). */
export const readingOf = (track: Track, n: number, mt: Matrix): Matrix => mul(matrixOf(track, n), inv3(mt))

/** `a / a[2][2]`. */
export const normalized = (a: Matrix): Matrix => a.map((v) => v / a[8]!)

/** geometry.is_translation of a normalized matrix. */
export const isTranslation = (r: Matrix, tol = 1e-9) =>
  Math.max(Math.abs(r[0]! - 1), Math.abs(r[1]!), Math.abs(r[3]!), Math.abs(r[4]! - 1), Math.abs(r[6]!), Math.abs(r[7]!)) <= tol

/** torch.allclose(a, identity, atol=1e-6): |a - I| <= 1e-6 + 1e-5 |I| on every entry. */
export const stands = (a: Matrix) => a.every((v, i) => Math.abs(v - IDENTITY[i]!) <= 1e-6 + 1e-5 * Math.abs(IDENTITY[i]!))

const series = (r: number) => {
  const a = Math.PI * r, square = a * a
  let v = 1
  for (let k = 20; k >= 2; k -= 2) v = 1 - square * v / (k * (k + 1))
  return v
}

const sincAt = (x: number, common = 0, value = 1) => {
  if (x === 0) return 1
  const n = Math.round(x), r = x - n
  return (n % 2 ? -r : r) / x * (r === common ? value : series(r))
}

/** sin(pi x) / (pi x) with fixed operations (pin1: Math.sin is implementation-approximated; this was render/weights.ts's
 * grid sinc): x reflected to r = x - round(x) in [-1/2, 1/2] (exact), sin(pi r) / (pi r) by its series through degree
 * 20 (the first term left out is at most (pi/2)^22 / 23! < 8.1e-19), and the sign of (-1)^round(x). Every operation is
 * correctly rounded, so every browser gives the same bits. 1 at 0, exactly 0 at the other integers. */
export const sinc = (x: number) => sincAt(x)

/** The normalized weights of offsets -3 .. 4, in doubles until the last rounding in geometry._taps. */
export const tapValues = (frac: number, kernel = sinc): number[] => {
  // Subtracting an integer can round a fraction. Share the series only for an exact remainder match.
  const common = frac - Math.round(frac), value = series(common)
  const w: number[] = []
  let sum = 0
  for (let o = 1 - LOBES; o <= LOBES; o++) {
    const x = frac - o
    const v = Math.abs(x) < LOBES ? (kernel === sinc ? sincAt(x, common, value) : kernel(x)) * kernel(x / LOBES) : 0
    w.push(v)
    sum += v
  }
  for (let j = 0; j < w.length; j++) w[j] = w[j]! / sum
  return w
}

/** geometry._taps of one fraction, rounded to float32. */
export const taps = (frac: number): Float32Array => new Float32Array(tapValues(frac))

/** How geometry._shift_axis reads a shift `d` along an axis: whole pixels, the fraction, and whether it is a copy. */
export const axisOf = (d: number) => {
  const base = Math.floor(d + 1e-7)
  const frac = Math.max(d - base, 0.0)
  return { d, base, frac, whole: frac < 1e-7 }
}
