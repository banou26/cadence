// Fast Track 2 + Track 3 WebGPU engine:
// 4-level pyramid, bucketed Shi-Tomasi corners, workgroup-per-corner FB PyrLK with whip-pan warm start,
// JS RANSAC + 4-DoF similarity + Huber IRLS, and direct 540p +/-0.5 px bidirectional 3-frame gate.

import type { Gpu } from '../device.ts'
import type { Shift } from '../analyse/cuts.ts'
import type { GateAsk } from '../analyse/shadow.ts'
import type { Held, PairFlag, Reading, Readings, Shot } from '../record/index.ts'
import type { Track } from '../record/track.ts'

import { mapForRead } from '../completion.ts'
import { bind, pipeline, storage, uniform } from '../device.ts'
import { around } from '../gate/evidence.ts'
import { limitText } from '../gate/moved.ts'
import { AUTO_SHARE, isGraphic, lastingOf, longOf, looksOf, medianOf, OFF, SLOW, speedOf, stepBetween } from '../gate/order.ts'
import { stepsBack } from '../gate/policy.ts'
import { H, IDENTITY, SUPPORT, W } from '../host.ts'
import { timeOf } from '../record/timeline.ts'
import { curveOf, matrixOf, mul, REST } from '../record/track.ts'
import fastWgsl from '../wgsl/fast.wgsl?raw'

const W540 = 960
const H540 = 540
const PYR_DIMS = [
  [960, 540],
  [480, 270],
  [240, 135],
  [120, 68],
] as const
const TILES_X = 30
const TILES_Y = 17
const MAX_CORNERS = TILES_X * TILES_Y * 2 // 1,020 corners (2 per 32x32 tile)
const WG_X = 60
const WG_Y = 34
const STAT_WORDS = WG_X * WG_Y * 8 // 16,320 u32s (65 KiB)
const OFFSETS_BYTES = TILES_X * TILES_Y * 16
const FLAT_BYTES = TILES_X * TILES_Y * 8
const BLOCKS_BYTES = WG_X * WG_Y * 8 // Five counts in two words per 16x16 block
const CORNER_BYTES = MAX_CORNERS * 16
const GATE_OFFSET = CORNER_BYTES
const PAIR_BYTES = GATE_OFFSET + BLOCKS_BYTES + FLAT_BYTES

const SIN_015 = 0.1494

export type Affine2x3 = [number, number, number, number, number, number]

export type FastDiag = {
  count: number
  nPairs: number
  fastest: number
  maxChangedShare: number
  p75ChangedShare: number
  medMovingEmShare: number
  p75MovingEmShare: number
  medMovingBothShare: number
  p75MovingBothShare: number
  secHits: number
  activePairs: number
  st3BadFrac: number
  medJumpInl: number
  steppedRatio: number
  restFrac: number
  heldFrac: number
  simFrac: number
  cuts: number
  rawLowCorners: number
  maxStill1080Share: number
  graphicPixels: number
  zoneBlocks: number
  refuse: string | null
}

export type FastResult = {
  verdict: 'moved' | 'repeat'
  why: string
  shot?: Shot
  independentShare?: number
  autoRefusal?: string
  pairs: number
  track?: Track
  diag?: FastDiag
  stats: {
    msTotal: number
    fadeFallbacks: number
    simPairs: number
    cuts: number
    secHits: number
    activePairs: number
    heldPairs: number
  }
}

export type PairMeta = {
  dx1080: number
  dy1080: number
  step1080: number
  cornerStep1080: number
  inl: number
  dragRatio: number
  dragJudged: number
  lowCorners: boolean
  isSim: boolean
  secRigid: boolean
  opposed?: boolean
  redraw?: true
}

export type GateRes = {
  st3Win: number
  emWin: number
  bothWin: number
  emShare: number
  bothUnsupShare: number
  changedShare: number
}

const STILL_1080_W = 958
const STILL_1080_H = 538
const STILL_1080_THR = 0.00020
const LITTLE_MOTION = 'the sampled colours show too little motion'

// A 540p pixel centre p is sampled at p + 0.5 in a texture and
// represents the centre 2p + 0.5 of its four source pixels.
const onGrid = ([a, b, x, c, d, y]: Affine2x3, scale: 1 | 2): Affine2x3 =>
  [a, b, scale * x + (1 - a - b) / 2, c, d, scale * y + (1 - d - c) / 2]

const inv2x3 = ([a, b, tx, c, d, ty]: Affine2x3): Affine2x3 => {
  const det = a * d - b * c
  if (Math.abs(det) < 1e-12) return [1, 0, 0, 0, 1, 0]
  const id = 1 / det
  return [d * id, -b * id, (b * ty - d * tx) * id, -c * id, a * id, (c * tx - a * ty) * id]
}

/** Compose two 2x3 affine transforms: apply `first` then `second`. */
export const compose2x3 = (second: Affine2x3, first: Affine2x3): Affine2x3 => [
  second[0] * first[0] + second[1] * first[3],
  second[0] * first[1] + second[1] * first[4],
  second[0] * first[2] + second[1] * first[5] + second[2],
  second[3] * first[0] + second[4] * first[3],
  second[3] * first[1] + second[4] * first[4],
  second[3] * first[2] + second[4] * first[5] + second[5],
]

/** Maximum corner displacement in 1080p pixels for a 540p 2x3 transform. */
export const cornerDisp = (m: Affine2x3): number => {
  let best = 0
  for (const [x, y] of [[0, 0], [W540, 0], [0, H540], [W540, H540]] as const) {
    const dx = m[0] * x + m[1] * y + m[2] - x
    const dy = m[3] * x + m[4] * y + m[5] - y
    const d2 = dx * dx + dy * dy
    if (d2 > best) best = d2
  }
  return Math.sqrt(best) * 2
}

// Write both ends but advance only the matching end. The gap holds
// the pivot ranks implicitly. Input has no NaN. Use distinct arrays.
const middle = (values: Float32Array, n: number, a: Float32Array, b: Float32Array) => {
  const even = (n & 1) === 0
  let k = n >> 1
  let from = values, to = a, start = 0
  let budget = 8 * n
  while (n > 1) {
    // Mirrored ramps can shed just two values per pass. After the first
    // partition the remaining ranks always live in disposable scratch.
    if (budget < n) {
      const sorted = from.subarray(start, start + n).sort()
      return even ? 0.5 * (sorted[k - 1]! + sorted[k]!) : sorted[k]!
    }
    budget -= n
    const first = from[start]!, mid = from[start + (n >> 1)]!, last = from[start + n - 1]!
    const pivot = first < mid ? (mid < last ? mid : first < last ? last : first) : (first < last ? first : mid < last ? last : mid)
    let lo = 0, hi = n - 1
    for (let i = start; i < start + n; i++) {
      const x = from[i]!
      to[lo] = x
      to[hi] = x
      lo += Number(x < pivot)
      hi -= Number(x > pivot)
    }
    if (k < lo) {
      start = 0
      n = lo
    } else if (k > hi && (!even || k > hi + 1)) {
      k -= hi + 1
      n -= hi + 1
      start = hi + 1
    } else if (even && k === lo) {
      let lower = to[0]!
      for (let i = 1; i < lo; i++) lower = Math.max(lower, to[i]!)
      return 0.5 * (lower + pivot)
    } else if (even && k === hi + 1) {
      let upper = to[k]!
      for (let i = k + 1; i < n; i++) upper = Math.min(upper, to[i]!)
      return 0.5 * (pivot + upper)
    } else return pivot
    from = to
    to = from === a ? b : a
  }
  return from[start]!
}

/** Deterministic single-point consensus translation fit + 3-iter Huber IRLS. */
export const fitTranslation = (
  p0x: Float32Array,
  p0y: Float32Array,
  p1x: Float32Array,
  p1y: Float32Array,
  n: number,
  thresh = 0.75,
) => {
  const dx = new Float32Array(n)
  const dy = new Float32Array(n)
  let left = Infinity, right = -Infinity, top = Infinity, bottom = -Infinity
  for (let i = 0; i < n; i++) {
    dx[i] = p1x[i]! - p0x[i]!
    dy[i] = p1y[i]! - p0y[i]!
    left = Math.min(left, dx[i]!)
    right = Math.max(right, dx[i]!)
    top = Math.min(top, dy[i]!)
    bottom = Math.max(bottom, dy[i]!)
  }
  const thresh2 = thresh * thresh
  const step = Math.max(1, Math.floor(n / 80))
  // The median and all hypotheses lie inside this box. If even its diagonal
  // has unit Huber weight and passes the cutoff, the first refit is identical.
  const width = right - left, height = bottom - top
  const diameter2 = width * width + height * height
  const tight = diameter2 <= 0.35 * 0.35 && diameter2 <= thresh2
  const errs = new Float32Array(n)
  const temp = new Float32Array(n)
  const usable = Number.isFinite(diameter2)
  // A zero median may be negative. Ask the typed sort to break the tie.
  const mx = tight ? dx[0]! : (usable && middle(dx, n, errs, temp)) || medianOf(dx, n)
  const my = tight ? dy[0]! : (usable && middle(dy, n, errs, temp)) || medianOf(dy, n)
  let tx = mx, ty = my
  let bestMisses = 0, bestClip = 0
  const bounded = n <= MAX_CORNERS && thresh >= 0.1 && thresh <= 1 && Number.isFinite(diameter2)
  const edge = new Uint32Array(Math.ceil(n / 4))
  let count = 0
  let norm = 0, zeros = 0, gx = 0, gy = 0
  const radius = 0.1 * thresh
  let xx = 0, xy = 0, yy = 0
  // Score the median first. Each point contributes to at most one
  // of the two estimates below, even if the probe list fills early.
  if (!tight) {
    for (let i = 0; i < n; i++) {
      const x = dx[i]! - mx, y = dy[i]! - my
      const d2 = x * x + y * y
      const inlier = d2 <= thresh2
      const r = inlier ? Math.sqrt(d2) : thresh
      if (!inlier) bestMisses++
      bestClip += r
      if (count === edge.length) continue
      if (d2 > 0.5 * thresh2) edge[count++] = i
      else if (d2 === 0) zeros++
      else {
        const ux = x / r, uy = y / r
        norm += r
        gx += ux
        gy += uy
        const w = 0.5 / (r + radius)
        xx += w * ux * ux
        xy += w * ux * uy
        yy += w * uy * uy
      }
    }
  }
  // With many misses and few exact repeats, the probes rarely settle
  // a vote. Count support four candidates at a time before scoring ties.
  let most = n - bestMisses
  const countFirst = bounded && bestMisses * 10 > n && zeros * 2 < n
  if (countFirst) {
    // A partial group repeats its first candidate. Never count an
    // unsampled last point as a possible winner.
    for (let i = 0; i < n; i += 4 * step) {
      const j = i + step < n ? i + step : i
      const k = i + 2 * step < n ? i + 2 * step : i
      const m = i + 3 * step < n ? i + 3 * step : i
      const x0 = dx[i]!, y0 = dy[i]!
      const x1 = dx[j]!, y1 = dy[j]!
      const x2 = dx[k]!, y2 = dy[k]!
      const x3 = dx[m]!, y3 = dy[m]!
      let v0 = 0, v1 = 0, v2 = 0, v3 = 0
      for (let p = 0; p < n; p++) {
        const x = dx[p]!, y = dy[p]!
        const a0 = x - x0, b0 = y - y0
        v0 += Number(a0 * a0 + b0 * b0 <= thresh2)
        const a1 = x - x1, b1 = y - y1
        v1 += Number(a1 * a1 + b1 * b1 <= thresh2)
        const a2 = x - x2, b2 = y - y2
        v2 += Number(a2 * a2 + b2 * b2 <= thresh2)
        const a3 = x - x3, b3 = y - y3
        v3 += Number(a3 * a3 + b3 * b3 <= thresh2)
      }
      errs[i] = v0
      errs[j] = v1
      errs[k] = v2
      errs[m] = v3
      most = Math.max(most, v0, v1, v2, v3)
    }
  }
  candidates: for (let c = tight ? n : 0; c < n; c += step) {
    if (countFirst && errs[c]! < most) continue
    const cx = dx[c]!, cy = dy[c]!
    if (cx === tx && cy === ty) continue
    if (bestMisses <= count) {
      let probeMisses = 0, cost = 0
      for (let z = 0; z < count; z++) {
        const i = edge[z]!
        const x = dx[i]! - cx, y = dy[i]! - cy
        const d2 = x * x + y * y
        if (d2 <= thresh2) cost += Math.sqrt(d2)
        else if (++probeMisses > bestMisses) continue candidates
      }
      // When the probes already tie, every other point must be an inlier
      // to win. Only skip clear losses. Close scores need the ordered sum.
      if (bounded && probeMisses === bestMisses) {
        const a = cx - mx, b = cy - my
        const dist = Math.sqrt(a * a + b * b)
        // For a residual r*u and offset p, the part of |r*u-p| beyond
        // r-u.p is at least cross(u,p)^2 / (2*(r+|p|)). Accumulate at
        // one radius, scaling down the bound for longer offsets.
        const bend = a * a * yy - 2 * a * b * xy + b * b * xx
        const inner = norm + zeros * dist - a * gx - b * gy + (dist <= radius ? bend : bend * (radius / dist))
        if (dist <= 2 * thresh && probeMisses * thresh + cost + inner > bestClip + n * thresh * 1e-9) continue
      }
    }
    let misses = 0
    let clip = 0
    for (let i = 0; i < n; i++) {
      const ex = dx[i]! - cx
      const ey = dy[i]! - cy
      const d2 = ex * ex + ey * ey
      if (d2 <= thresh2) {
        clip += Math.sqrt(d2)
      } else {
        if (++misses > bestMisses) continue candidates
        clip += thresh
      }
    }
    if (misses < bestMisses || (misses === bestMisses && clip < bestClip)) {
      bestMisses = misses
      bestClip = clip
      tx = cx
      ty = cy
    }
  }
  for (let it = 0; it < 3; it++) {
    let sx = 0
    let sy = 0
    let sw = 0
    for (let i = 0; i < n; i++) {
      const ex = dx[i]! - tx
      const ey = dy[i]! - ty
      const d2 = ex * ex + ey * ey
      if (d2 <= thresh2) {
        const w = d2 <= 0.35 * 0.35 ? 1 : 0.35 / Math.sqrt(d2)
        sx += dx[i]! * w
        sy += dy[i]! * w
        sw += w
      }
    }
    if (sw > 0) {
      tx = sx / sw
      ty = sy / sw
    }
  }
  const mask = new Uint8Array(n)
  let inlCnt = 0
  let sumSq = 0
  for (let i = 0; i < n; i++) {
    const ex = dx[i]! - tx
    const ey = dy[i]! - ty
    const d2 = ex * ex + ey * ey
    if (d2 <= thresh2) {
      mask[i] = 1
      errs[inlCnt++] = Math.sqrt(d2)
      sumSq += d2
    } else {
      mask[i] = 0
      sumSq += thresh2
    }
  }
  return {
    m: [1, 0, tx, 0, 1, ty] as Affine2x3,
    mask,
    inliers: inlCnt,
    medErr: inlCnt > 0 ? middle(errs, inlCnt, temp, dx) : 99,
    sumSq,
  }
}

// Solve the augmented 4x4 system in place with partial pivoting.
const solve4 = (M: number[][]): number[] | undefined => {
  for (let c = 0; c < 4; c++) {
    let p = c
    for (let r = c + 1; r < 4; r++) if (Math.abs(M[r]![c]!) > Math.abs(M[p]![c]!)) p = r
    if (Math.abs(M[p]![c]!) < 1e-12) return undefined
    const tmp = M[c]!
    M[c] = M[p]!
    M[p] = tmp
    const piv = M[c]![c]!
    for (let r = c + 1; r < 4; r++) {
      const f = M[r]![c]! / piv
      if (f !== 0) for (let k = c; k <= 4; k++) M[r]![k] = M[r]![k]! - f * M[c]![k]!
    }
  }
  const x = [0, 0, 0, 0]
  for (let r = 3; r >= 0; r--) {
    let s = M[r]![4]!
    for (let k = r + 1; k < 4; k++) s -= M[r]![k]! * x[k]!
    x[r] = s / M[r]![r]!
  }
  return x
}

/** Fit a similarity with two-point RANSAC and two Huber refits. If supplied, minDeviation
 * requires the scale change or absolute sine of the rotation to exceed it.
 * A known translation can save point checks without changing which candidate wins. */
export const fitSimilarity = (
  p0x: Float32Array,
  p0y: Float32Array,
  p1x: Float32Array,
  p1y: Float32Array,
  n: number,
  thresh = 0.75,
  minDeviation?: number,
  translation?: { m: Affine2x3, inliers: number },
) => {
  if (n < 12) return undefined
  const thresh2 = thresh * thresh
  // The first hypothesis wins ties. A fit needs at least 12 inliers to be refined.
  let bestMisses = n - 11
  let bestM: Affine2x3 | undefined
  // Test recent misses first. Keep hypothesis selection and both weighted
  // refits in source order, including ties and floating point summation.
  const order = new Uint32Array(n)
  const cx = W540 * 0.5
  const cy = H540 * 0.5
  const ox = translation?.m[2] ?? 0, oy = translation?.m[5] ?? 0
  let near = n
  if (translation && thresh === 0.75 && translation.inliers >= 0.75 * n && Math.abs(ox) <= W540 && Math.abs(oy) <= H540) {
    let outer = 0
    for (let k = 0; k < n; k++) {
      const x = p0x[k]!, y = p0y[k]!
      const ex = x + ox - p1x[k]!, ey = y + oy - p1y[k]!
      if (ex * ex + ey * ey <= 0.3 * 0.3 && x >= 0 && x <= W540 && y >= 0 && y <= H540) order[--near] = k
      else order[outer++] = k
    }
  } else for (let k = 0; k < n; k++) order[k] = k
  const trials = Math.min(160, Math.floor((n * (n - 1)) / 2))
  let pending = false, pa = 0, pb = 0, px = 0, py = 0
  const finish = (a: number, b: number, tx: number, ty: number, at: number, misses: number) => {
    while (at < n && misses < bestMisses) {
      const end = Math.min(n, at + bestMisses - misses)
      for (; at < end; at++) {
        const ex = a * p0x[at]! - b * p0y[at]! + tx - p1x[at]!
        const ey = b * p0x[at]! + a * p0y[at]! + ty - p1y[at]!
        misses += Number(!(ex * ex + ey * ey <= thresh2))
      }
    }
    if (misses < bestMisses) {
      bestMisses = misses
      bestM = [a, -b, tx, b, a, ty]
    }
  }
  const strideA = Math.max(1, Math.floor(n / 17))
  const strideB = Math.max(1, Math.floor(n / 2))
  candidates: for (let t = 0; t < trials && bestMisses > 0; t++) {
    const i = (t * strideA) % n
    const j = (i + strideB + (t * 7) % Math.max(1, n - 1)) % n
    if (i === j) continue
    const ux = p0x[j]! - p0x[i]!
    const uy = p0y[j]! - p0y[i]!
    const d2 = ux * ux + uy * uy
    if (d2 < 400) continue
    const vx = p1x[j]! - p1x[i]!
    const vy = p1y[j]! - p1y[i]!
    const a = (ux * vx + uy * vy) / d2
    const b = (ux * vy - uy * vx) / d2
    const scale = Math.sqrt(a * a + b * b)
    if (Math.abs(scale - 1) > 0.15 || a < 0 || Math.abs(b) > scale * SIN_015) continue
    const tx = p1x[i]! - (a * p0x[i]! - b * p0y[i]!)
    const ty = p1y[i]! - (b * p0x[i]! + a * p0y[i]!)
    let misses = 0
    // Share the first batch of point reads when many points miss.
    // Score the older candidate first so the first tie always wins.
    if (t >= 4 && bestMisses * 3 >= n) {
      if (!pending) {
        pending = true
        pa = a
        pb = b
        px = tx
        py = ty
        continue
      }
      let other = 0
      const end = bestMisses
      for (let k = 0; k < end; k++) {
        const x = p0x[k]!, y = p0y[k]!, u = p1x[k]!, v = p1y[k]!
        const ex = pa * x - pb * y + px - u
        const ey = pb * x + pa * y + py - v
        other += Number(!(ex * ex + ey * ey <= thresh2))
        const fx = a * x - b * y + tx - u
        const fy = b * x + a * y + ty - v
        misses += Number(!(fx * fx + fy * fy <= thresh2))
      }
      finish(pa, pb, px, py, end, other)
      finish(a, b, tx, ty, end, misses)
      pending = false
      continue
    } else {
      while (misses < bestMisses) {
        const k = order[misses]!
        const ex = a * p0x[k]! - b * p0y[k]! + tx - p1x[k]!
        const ey = b * p0x[k]! + a * p0y[k]! + ty - p1y[k]!
        if (ex * ex + ey * ey <= thresh2) break
        misses++
      }
      if (misses >= bestMisses) continue
      // The difference from translation grows by at most the distance
      // from the centre times the scale of the linear difference. Keep
      // 0.001 px of slack at the 0.75 cutoff for the full 540p grid.
      let end = n
      if (near < n) {
        const da = a - 1
        const x = tx - ox + cx * da - cy * b, y = ty - oy + cy * da + cx * b
        const far = Math.sqrt(x * x + y * y) + Math.sqrt((cx * cx + cy * cy) * (da * da + b * b))
        if (far <= 0.449) end = near
      }
      // Keep the near points together, even when checking a distant
      // candidate. The first match has already been scored.
      for (let at = misses + 1; at < end; at++) {
        const k = order[at]!
        const ex = a * p0x[k]! - b * p0y[k]! + tx - p1x[k]!
        const ey = b * p0x[k]! + a * p0y[k]! + ty - p1y[k]!
        if (ex * ex + ey * ey <= thresh2) continue
        if (++misses >= bestMisses) continue candidates
        if (at >= near) continue
        order[at] = order[misses - 1]!
        order[misses - 1] = k
      }
    }
    bestMisses = misses
    bestM = [a, -b, tx, b, a, ty]
  }
  if (pending) finish(pa, pb, px, py, 0, 0)
  if (!bestM) return undefined
  let m = bestM
  for (let it = 0; it < 2; it++) {
    let a00 = 0
    let a02 = 0
    let a03 = 0
    let a12 = 0
    let a22 = 0
    let b0 = 0
    let b1 = 0
    let b2 = 0
    let b3 = 0
    let inl = 0
    for (let k = 0; k < n; k++) {
      const x = p0x[k]!
      const y = p0y[k]!
      const ex = m[0] * x + m[1] * y + m[2] - p1x[k]!
      const ey = m[3] * x + m[4] * y + m[5] - p1y[k]!
      const d2 = ex * ex + ey * ey
      if (d2 <= thresh2) {
        inl++
        const w = d2 <= 0.35 * 0.35 ? 1 : 0.35 / Math.sqrt(d2)
        const xc = x - cx
        const yc = y - cy
        const xpc = p1x[k]! - cx
        const ypc = p1y[k]! - cy
        const r2 = xc * xc + yc * yc
        a00 += w * r2
        a02 += w * xc
        a03 += w * yc
        a12 += -w * yc
        a22 += w
        b0 += w * (xc * xpc + yc * ypc)
        b1 += w * (-yc * xpc + xc * ypc)
        b2 += w * xpc
        b3 += w * ypc
      }
    }
    if (inl < 12) return undefined
    const sol = solve4([
      [a00, 0, a02, a03, b0],
      [0, a00, a12, a02, b1],
      [a02, a12, a22, 0, b2],
      [a03, a02, 0, a22, b3],
    ])
    if (!sol) return undefined
    const a = sol[0]!
    const b = sol[1]!
    const tx = sol[2]! + cx - a * cx + b * cy
    const ty = sol[3]! + cy - b * cx - a * cy
    m = [a, -b, tx, b, a, ty]
  }
  const scale = Math.sqrt(m[0] * m[0] + m[3] * m[3])
  const scaleChange = Math.abs(scale - 1)
  if (scaleChange > 0.15 || m[0] < 0 || Math.abs(m[3]) > scale * SIN_015) return undefined
  const sinAngle = m[3] / scale
  if (minDeviation !== undefined && !(scaleChange > minDeviation || Math.abs(sinAngle) > minDeviation)) return undefined
  const mask = new Uint8Array(n)
  const errs = new Float32Array(n)
  let inlCnt = 0
  let sumSq = 0
  for (let k = 0; k < n; k++) {
    const ex = m[0] * p0x[k]! + m[1] * p0y[k]! + m[2] - p1x[k]!
    const ey = m[3] * p0x[k]! + m[4] * p0y[k]! + m[5] - p1y[k]!
    const d2 = ex * ex + ey * ey
    if (d2 <= thresh2) {
      mask[k] = 1
      errs[inlCnt++] = Math.sqrt(d2)
      sumSq += d2
    } else {
      mask[k] = 0
      sumSq += thresh2
    }
  }
  if (inlCnt < 12) return undefined
  return { m, mask, inliers: inlCnt, scale, sinAngle, medErr: medianOf(errs, inlCnt), sumSq }
}

/** Decide whether 3-frame periodic or SD stationary detail requires keeping the original video. */
export const periodicRefusal = (
  medPer3Share: number,
  medStat3Share: number,
  smallSource: boolean,
  hasZone = false,
): string | undefined =>
  medPer3Share >= (smallSource ? 0.008 : 0.012) || (smallSource && !hasZone && medPer3Share + medStat3Share >= 0.008)
    ? 'layers are switched off: stationary detail holds still over one moving track'
    : undefined

/** True for a broad set of slower features that would visibly travel backwards under this pan.
 * Camera motion uses full resolution. The point coordinates and displacements use the half-size grid. */
export const opposesPan = (p: PairMeta, count: number, x0: Float32Array, y0: Float32Array, x1: Float32Array, y1: Float32Array) => {
  if (p.lowCorners || p.isSim || p.inl < 0.75 || p.step1080 < 10 || count < 6) return false
  let slow = 0, opposed = 0
  let left = W540, right = 0, top = H540, bottom = 0
  let left2 = W540, right2 = 0, top2 = H540, bottom2 = 0
  for (let k = 0; k < count; k++) {
    const x = x0[k]!, y = y0[k]!
    const u = x1[k]! - x, v = y1[k]! - y
    const speed2 = u * u + v * v
    // Ignore subpixel noise and features moving faster than half the camera speed.
    if (!(speed2 >= 1 && 16 * speed2 <= p.step1080 * p.step1080)) continue
    slow++
    const against = -(u * p.dx1080 + v * p.dy1080)
    // At constant speed, 7.5 projects to 3 analysis pixels per unheld 2/5 step.
    if (!(against > 0 && against * against >= 7.5 * 7.5 * speed2)) continue
    opposed++
    // Each edge needs a second witness. One stray match cannot establish the extent.
    left2 = Math.min(left2, Math.max(left, x))
    right2 = Math.max(right2, Math.min(right, x))
    top2 = Math.min(top2, Math.max(top, y))
    bottom2 = Math.max(bottom2, Math.min(bottom, y))
    left = Math.min(left, x)
    right = Math.max(right, x)
    top = Math.min(top, y)
    bottom = Math.max(bottom, y)
  }
  return opposed >= 6 && opposed * 2 > slow && right2 - left2 >= 64 && bottom2 - top2 >= 64
}

const NO_TRACK = 'no moving track was found'
type Fit = PairMeta & { ok: number, normalized: boolean }

const votes = (p: Fit) => Math.round(p.ok * p.inl)

const sparseMatches = (init: number, ok: number) => init < 120 || ok < Math.max(40, Math.floor(0.45 * init))

// Match a nonzero phase peak within one cut cell on both axes.
const phaseSupport = (init: number, ok: number, dx: number, dy: number, fit?: ReturnType<typeof fitTranslation>) =>
  (dx !== 0 || dy !== 0) && !sparseMatches(init, ok) && fit && fit.inliers >= 40 &&
    Math.abs(fit.m[2] - dx) <= 4 && Math.abs(fit.m[5] - dy) <= 4 ? fit.inliers : 0

// Tracking noise can divide a long rest into short holds. The curve would
// put the last knot between drawings and start the next pan too early.
const settleRests = (matrices: Float64Array, pairs: Fit[], gates: GateRes[]) => {
  let first = 0
  let drift = 0
  for (let i = 0; i <= pairs.length; i++) {
    const p = pairs[i]
    if (p && p.cornerStep1080 <= 1 / 64 && p.inl >= 0.9 && p.ok >= 40 && !p.lowCorners &&
        gates[i]!.changedShare < STILL_1080_THR) {
      const dx = matrices[9 * (i + 1) + 2]! - matrices[9 * first + 2]!
      const dy = matrices[9 * (i + 1) + 5]! - matrices[9 * first + 5]!
      drift = Math.max(drift, dx * dx + dy * dy)
      continue
    }
    const entering = (pairs[first - 1]?.cornerStep1080 ?? 0) >= 2
    const leaving = (p?.cornerStep1080 ?? 0) >= 2
    // The length of a repeated neighbouring pose sets the duration of
    // that step. Preserve its existing knots on either side of the rest.
    if (i - first >= REST && drift <= 1 / (32 * 32) && (entering || leaving) &&
        (!entering || first < 2 || pairs[first - 2]!.cornerStep1080 > 1 / 64) &&
        (!leaving || i + 1 === pairs.length || pairs[i + 1]!.cornerStep1080 > 1 / 64)) {
      for (let j = first + 1; j <= i; j++) {
        matrices[9 * j + 2] = matrices[9 * first + 2]!
        matrices[9 * j + 5] = matrices[9 * first + 5]!
      }
    }
    first = i + 1
    drift = 0
  }
}

const redrawSize = (g: GateRes) => g.changedShare >= 0.02 && g.changedShare < 0.35
const steady = (p: Fit, g: GateRes) =>
  !p.lowCorners && p.inl >= 0.75 && votes(p) >= 20 && p.cornerStep1080 < 0.15 && g.changedShare < SUPPORT

/** An isolated redraw between steady steps. A weak zoom also needs independent evidence that the background stayed put. */
export const heldRedraw = (pairs: readonly Fit[], counts: readonly GateRes[], i: number, shift?: Shift) => {
  if (i < 2 || i + 2 >= pairs.length || pairs.length !== counts.length) return false
  const p = pairs[i]!, g = counts[i]!
  if (p.lowCorners || p.opposed || !(p.cornerStep1080 <= 150 && g.emShare >= 0.02 && redrawSize(g))) return false
  if (p.isSim) {
    if (shift?.[0] !== 0 || shift[1] !== 0 || !(p.inl < 0.25 && p.cornerStep1080 >= 12 && p.dragRatio > 0.5)) return false
    for (let j = i - 2; j <= i + 2; j++) {
      if (j === i) continue
      const q = pairs[j]!
      if (q.lowCorners || q.opposed || !(q.inl >= 0.75 && votes(q) >= 20 &&
          q.cornerStep1080 < 1.5 && counts[j]!.changedShare < 0.02)) return false
    }
    return true
  }
  if (p.secRigid || !(p.cornerStep1080 >= 1.5 && p.inl < 0.15 && votes(p) < 8)) return false
  for (let k = 1; k <= 2; k++) {
    if (!steady(pairs[i - k]!, counts[i - k]!) || !steady(pairs[i + k]!, counts[i + k]!)) return false
  }
  const another = (j: number) => j >= 0 && j < pairs.length && !pairs[j]!.lowCorners &&
    pairs[j]!.cornerStep1080 < 0.45 && redrawSize(counts[j]!)
  return another(i - 3) || another(i + 3)
}

const movingAt = (steps: Affine2x3[], i: number, step: number) => {
  if (step >= 1.2) return true
  let travel = steps[i]!
  for (let j = i - 1; j >= Math.max(0, i - 2); j--) travel = compose2x3(travel, steps[j]!)
  return cornerDisp(travel) >= 0.70
}

const independentRefusal = (share: number, limit: number) => Math.fround(share) > Math.fround(limit)
  ? `layers are switched off: independent motion over ${limitText(limit)}`
  : 'layers are switched off: motion outside the camera track'

// At high speed a thin edge can reverse even with strong support for
// the pan. Require two aligned steps and evidence across both pairs.
const slidingPatch = (pairs: readonly PairMeta[], gates: readonly GateRes[], i: number) => {
  const a = pairs[i], b = pairs[i + 1]
  return a && b && a.step1080 >= 75 && b.step1080 >= 75 && !a.isSim && !b.isSim &&
    gates[i]!.emWin * 3 > 1024 && gates[i + 1]!.emWin * 3 > 1024 && gates[i + 1]!.bothWin > 128 &&
    a.dx1080 * b.dx1080 + a.dy1080 * b.dy1080 >= 0.9 * a.step1080 * b.step1080
}

/** Decide shot-level verdict, holds, and diagnostics from per-pair motion and gate summaries. */
export const decideFastSummary = (
  count: number,
  pairMeta: readonly PairMeta[],
  gateRes: readonly GateRes[],
  fastest: number,
  simPairs: number,
  maxStill1080Share?: number,
  zoneBlocks = 0,
  core: readonly [number, number] = [0, pairMeta.length],
  smallSource = false,
) => {
  const nPairs = pairMeta.length
  let reversals = 0
  let realCuts = 0
  let failedPairs = 0
  let rawLowCorners = 0
  let secHits = 0
  let activePairs = 0
  let st3Bad = 0
  let movingPairs = 0
  let restPairs = 0
  let steppedTransitions = 0
  let maxStep = 0
  let maxChangedShare = 0
  let shareSum = 0
  const heldPairs = new Map<number, Omit<Held, 'k' | 't'>>()
  const jumpInls: number[] = []
  const movingEmShares: number[] = []
  const movingBothShares: number[] = []
  const changedShares: number[] = []

  for (let i = 0; i < nPairs; i++) {
    const pm = pairMeta[i]!
    const gr = gateRes[i]!
    if (pm.opposed && i > core[0] && i < core[1]) {
      const prev = pairMeta[i - 1]!
      if (prev.opposed && prev.dx1080 * pm.dx1080 + prev.dy1080 * pm.dy1080 > 0) reversals++
    }
    if (pm.lowCorners) rawLowCorners++
    const isRealCut = pm.lowCorners && gr.changedShare >= 0.35
    if (isRealCut) realCuts++

    maxStep = Math.max(maxStep, pm.cornerStep1080)
    maxChangedShare = Math.max(maxChangedShare, gr.changedShare)
    changedShares.push(gr.changedShare)
    shareSum += gr.bothUnsupShare
    if (pm.cornerStep1080 >= SLOW) movingPairs++
    if (pm.cornerStep1080 >= 0.5) {
      movingEmShares.push(gr.emShare)
      if (i > 0) movingBothShares.push(gr.bothUnsupShare)
    }
    if (pm.cornerStep1080 < 0.45) restPairs++
    if (pm.cornerStep1080 >= 1.5) jumpInls.push(pm.inl)
    if (i > 0) {
      const prevS = pairMeta[i - 1]!.cornerStep1080
      if ((prevS < 0.45 && pm.cornerStep1080 >= 1.2) || (prevS >= 1.2 && pm.cornerStep1080 < 0.45)) steppedTransitions++
    }
    if (gr.emWin > 100 || pm.cornerStep1080 >= 0.5) activePairs++
    const sec = pm.cornerStep1080 >= 0.8 && pm.secRigid && gr.emWin > 100 && gr.bothUnsupShare >= 0.015
    if (sec) secHits++
    const st3Flag = pm.cornerStep1080 >= 0.8 && gr.st3Win > 100
    if (st3Flag) st3Bad++
    // Motion on twos can interrupt the three-frame check at every
    // repeat. Look for conflicting fits on the moving pair itself.
    const wide = pm.cornerStep1080 >= 10 && gr.emWin > 512 && gr.emShare >= AUTO_SHARE
    const persistent = pm.cornerStep1080 >= 10 && gr.bothWin > 512 && (
      pm.secRigid || (pairMeta[i - 1]?.secRigid && gateRes[i - 1]!.bothWin > 512) ||
      (pairMeta[i + 1]?.secRigid && gateRes[i + 1]!.bothWin > 512)
    )
    const sliding = pm.step1080 >= 75 && (slidingPatch(pairMeta, gateRes, i - 1) || slidingPatch(pairMeta, gateRes, i))
    const weakFit = pm.inl < 0.60
    const blob = weakFit && gr.bothWin > 180
    const dragged = pm.dragRatio > 0.35 && pm.dragJudged >= 10 && gr.emWin > 120
    // Local conflicts depend on the viewer's checks and displayed core.
    // Only the underlying pair failures can discard the measured attempt.
    if (pm.redraw || isRealCut || pm.cornerStep1080 > 150 || sec || st3Flag || blob || dragged) failedPairs++
    const flags: PairFlag[] = []
    if (pm.cornerStep1080 > 150) flags.push('jump')
    if (sec || persistent || (wide && pm.secRigid && weakFit)) flags.push('secondary')
    if (st3Flag) flags.push('carried')
    if (blob || (wide && pm.inl < 0.15) || sliding) flags.push('blob')
    if (dragged) flags.push('dragged')
    if (pm.redraw || isRealCut) {
      const why = pm.redraw ? 'unverified camera step on a redraw' : 'unverified camera step at a cut'
      heldPairs.set(i, { why, required: true, flags })
    } else if (flags.length) heldPairs.set(i, { why: 'fast gate flagged pair', flags })
  }

  const movingFrac = nPairs > 0 ? movingPairs / nPairs : 0
  const restFrac = nPairs > 0 ? restPairs / nPairs : 0
  const steppedRatio = nPairs > 1 ? steppedTransitions / (nPairs - 1) : 0
  const medJumpInl = jumpInls.length ? jumpInls.slice().sort((a, b) => a - b)[jumpInls.length >> 1]! : 1
  const st3BadFrac = nPairs > 0 ? st3Bad / nPairs : 0
  const heldFrac = nPairs > 0 ? heldPairs.size / nPairs : 0
  let independentShare = nPairs > 0 ? shareSum / nPairs : 0

  const sortedEm = movingEmShares.slice().sort((x, y) => x - y)
  const medMovingEmShare = sortedEm.length ? sortedEm[sortedEm.length >> 1]! : 0
  const p75MovingEmShare = sortedEm.length ? sortedEm[Math.min(sortedEm.length - 1, Math.floor(0.75 * sortedEm.length))]! : 0

  const sortedBoth = movingBothShares.slice().sort((x, y) => x - y)
  const midB = sortedBoth.length >> 1
  const medMovingBothShare = !sortedBoth.length
    ? 0
    : (sortedBoth.length & 1)
      ? sortedBoth[midB]!
      : 0.5 * (sortedBoth[midB - 1]! + sortedBoth[midB]!)
  const p75MovingBothShare = sortedBoth.length ? sortedBoth[Math.min(sortedBoth.length - 1, Math.floor(0.75 * sortedBoth.length))]! : 0

  const sortedChg = changedShares.slice().sort((x, y) => x - y)
  const p75ChangedShare = sortedChg.length ? sortedChg[Math.min(sortedChg.length - 1, Math.floor(0.75 * sortedChg.length))]! : 0
  const secMinHits = Math.min(5, Math.max(2, Math.ceil(0.30 * Math.max(1, activePairs))))
  const simFrac = nPairs > 0 ? simPairs / nPairs : 0
  const tooLittleMotion = maxStill1080Share !== undefined
    ? maxStill1080Share < STILL_1080_THR
    : maxChangedShare < SUPPORT

  let refuse: string | undefined
  let isLayersRefusal = false
  const limit = smallSource ? IDENTITY : AUTO_SHARE
  if (count < 5) refuse = 'short'
  else if (realCuts >= Math.max(1, Math.floor(0.15 * nPairs))) refuse = 'cuts'
  else if (fastest < SLOW || (nPairs >= 10 && movingPairs < 2) || (movingFrac < 0.08 && maxStep < 2.0 && secHits === 0 && st3BadFrac < 0.25)) refuse = 'still camera'
  else if (tooLittleMotion) refuse = LITTLE_MOTION
  else if ((steppedRatio > 0.45 && restFrac > 0.35 && medJumpInl < 0.82) || (steppedRatio > 0.25 && restFrac > 0.30 && medJumpInl < 0.85)) refuse = 'stepped animation'
  else if (
    jumpInls.length >= 1 && (
      (medJumpInl < 0.55 && !(medMovingBothShare < 0.004 && medMovingEmShare < 0.005 && p75MovingEmShare < 0.02 && restFrac < 0.30 && st3BadFrac < 0.05 && (simFrac >= 0.50 || maxStep >= 5))) ||
      (medJumpInl < 0.65 && p75MovingEmShare >= 0.02)
    )
  ) {
    refuse = NO_TRACK
  } else if (
    (movingBothShares.length >= 1 && medMovingBothShare >= 0.016) ||
    (zoneBlocks === 0 && movingEmShares.length >= 3 && medMovingEmShare >= 0.022 && medJumpInl < 0.95)
  ) {
    const sustained = Math.max(medMovingBothShare, medMovingEmShare)
    if (Math.fround(sustained) >= Math.fround(independentShare)) independentShare = sustained
    refuse = independentRefusal(independentShare, limit)
    isLayersRefusal = true
  } else if (secHits >= secMinHits && (secHits / Math.max(1, activePairs) >= 0.25 || secHits >= 0.12 * nPairs)) {
    refuse = 'stationary detail contradicts the camera motion'
  } else if (2 * failedPairs > nPairs) {
    refuse = 'over half held'
  }

  // An explicit limit can still select these attempts, so measure periodic
  // motion too. A directional vote cannot supply an area estimate.
  const checkPeriodic = !refuse
  if (!refuse && reversals >= 6 && 2 * reversals > core[1] - core[0]) {
    refuse = 'foreground moves against the camera'
    isLayersRefusal = true
  } else if (!refuse && Math.fround(independentShare) >= Math.fround(limit)) {
    refuse = independentRefusal(independentShare, limit)
    isLayersRefusal = true
  }

  const diag: FastDiag = {
    count,
    nPairs,
    fastest: Number(fastest.toFixed(3)),
    maxChangedShare: Number(maxChangedShare.toFixed(5)),
    p75ChangedShare: Number(p75ChangedShare.toFixed(5)),
    medMovingEmShare: Number(medMovingEmShare.toFixed(5)),
    p75MovingEmShare: Number(p75MovingEmShare.toFixed(5)),
    medMovingBothShare: Number(medMovingBothShare.toFixed(5)),
    p75MovingBothShare: Number(p75MovingBothShare.toFixed(5)),
    secHits,
    activePairs,
    st3BadFrac: Number(st3BadFrac.toFixed(4)),
    medJumpInl: Number(medJumpInl.toFixed(4)),
    steppedRatio: Number(steppedRatio.toFixed(4)),
    restFrac: Number(restFrac.toFixed(4)),
    heldFrac: Number(heldFrac.toFixed(4)),
    simFrac: Number(simFrac.toFixed(4)),
    cuts: realCuts,
    rawLowCorners,
    maxStill1080Share: Number((maxStill1080Share ?? maxChangedShare).toFixed(6)),
    graphicPixels: 0,
    zoneBlocks: 0,
    refuse: refuse ?? null,
  }

  return {
    refuse,
    checkPeriodic,
    isLayersRefusal,
    independentShare,
    heldPairs,
    secHits,
    activePairs,
    diag,
  }
}

const makePyrTextures = (device: GPUDevice) =>
  PYR_DIMS.map(([w, h]) =>
    device.createTexture({
      size: [w, h],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
    }),
  )

const to3x3 = (m: Affine2x3) => [m[0], m[1], m[2], m[3], m[4], m[5], 0, 0, 1]

/** Compile with the normal device queue. Pipeline creation is shared with a later scan. */
export const fastPipes = ({ device, adapter }: Gpu) => {
  // On measured Radeon adapters, sharing the samples and reducing counts
  // four lanes per word saves work. The RTX prefers the parallel tree.
  const info = adapter?.info
  const tiled = info?.vendor === 'amd' && (info.architecture === 'rdna-2' || info.architecture === 'rdna-3')
  const quality = { tiledVotes: Number(tiled) }
  return Promise.all([
    pipeline(device, 'fast lumaTo540', fastWgsl, {}, 'lumaTo540'),
    pipeline(device, 'fast pyrDown', fastWgsl, {}, 'pyrDown'),
    pipeline(device, 'fast contrastNorm', fastWgsl, {}, 'contrastNorm'),
    pipeline(device, 'fast harrisBuckets', fastWgsl, {}, 'harrisBuckets'),
    pipeline(device, 'fast pyrlkFB', fastWgsl, {}, 'pyrlkFB'),
    pipeline(device, 'fast tileMean540', fastWgsl, quality, 'tileMean540'),
    pipeline(device, 'fast gate540', fastWgsl, quality, 'gate540'),
    pipeline(device, 'fast still1080', fastWgsl, {}, 'still1080'),
    pipeline(device, 'fast markGraphic1080', fastWgsl, {}, 'markGraphic1080'),
    pipeline(device, 'fast countGraphic1080', fastWgsl, {}, 'countGraphic1080'),
    pipeline(device, 'fast periodic1080', fastWgsl, {}, 'periodic1080'),
  ])
}

/** Keep the motion resources for one scanner until destroy. */
export const fastOn = async (g: Gpu, priority?: () => Promise<void> | undefined) => {
  const { device } = g
  const [pLuma, pPyr, pNorm, pHarris, pLk, pMean, pGate, pStill, pMarkGraphic, pCountGraphic, pPeriodic] = await fastPipes(g)

  const samp = device.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    addressModeU: 'clamp-to-edge',
    addressModeV: 'clamp-to-edge',
  })

  const pyrA = makePyrTextures(device)
  const pyrB = makePyrTextures(device)
  const normA = makePyrTextures(device)
  const normB = makePyrTextures(device)
  const viewsA = pyrA.map((t) => t.createView())
  const viewsB = pyrB.map((t) => t.createView())
  const nViewsA = normA.map((t) => t.createView())
  const nViewsB = normB.map((t) => t.createView())

  const pyrUniforms = [1, 2, 3].map((lv) =>
    uniform(device, new Uint32Array([PYR_DIMS[lv - 1]![0], PYR_DIMS[lv - 1]![1], PYR_DIMS[lv]![0], PYR_DIMS[lv]![1]])),
  )
  const normUniform = uniform(device, new Uint32Array([W540, H540, W540, H540]))
  const lkUniform = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
  const lkArr = new Float32Array(4)

  const cornersBuf = storage(device, CORNER_BYTES)
  const flowsBuf = storage(device, CORNER_BYTES)
  const pairRead = device.createBuffer({ size: PAIR_BYTES, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
  const tileMeansBuf = storage(device, OFFSETS_BYTES + FLAT_BYTES)
  const statA = storage(device, STAT_WORDS * 4)
  const statB = storage(device, STAT_WORDS * 4)
  const unsupA = storage(device, STAT_WORDS * 4)
  const unsupB = storage(device, STAT_WORDS * 4)
  const blocksBuf = storage(device, BLOCKS_BYTES)
  const gateUniform = device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
  const gateUArr = new ArrayBuffer(48)
  const gateUF32 = new Float32Array(gateUArr)
  const gateUU32 = new Uint32Array(gateUArr)

  const stillOut = device.createBuffer({ size: 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST })
  const stillUniforms = Array.from({ length: 8 }, (_, k) => uniform(device, new Uint32Array([k, 0, 0, 0])))

  const gListBuf = device.createBuffer({ size: W * H * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })
  const gCountsBuf = device.createBuffer({ size: 258 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST })
  const gCountsRead = device.createBuffer({ size: 258 * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
  const gmUniforms = Array.from({ length: 30 }, () => device.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }))
  const gcUniform = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
  const gmArr = new ArrayBuffer(80)
  const gmF32 = new Float32Array(gmArr)
  const gmU32 = new Uint32Array(gmArr)
  const gcArr = new Uint32Array(4)

  const perCountsBuf = device.createBuffer({ size: 64, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST })
  const perCountsRead = device.createBuffer({ size: 64, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
  const perUniforms = Array.from({ length: 4 }, () => device.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }))
  const perArr = new ArrayBuffer(80)
  const perF32 = new Float32Array(perArr)
  const perU32 = new Uint32Array(perArr)

  const readCounts = async (buffer: GPUBuffer) => {
    const { data } = await mapForRead(device, buffer, priority)
    try { return new Uint32Array(data.slice(0)) } finally { buffer.unmap() }
  }

  const encodePyrDown = (enc: GPUCommandEncoder, views: GPUTextureView[]) => {
    for (let lv = 1; lv <= 3; lv++) {
      const p = enc.beginComputePass()
      p.setPipeline(pPyr)
      p.setBindGroup(0, bind(device, pPyr, [views[lv - 1]!, views[lv]!, pyrUniforms[lv - 1]!]))
      p.dispatchWorkgroups(Math.ceil(PYR_DIMS[lv]![0] / 16), Math.ceil(PYR_DIMS[lv]![1] / 16))
      p.end()
    }
  }

  const encodeLuma = (enc: GPUCommandEncoder, lumaBuf: GPUBuffer, views: GPUTextureView[]) => {
    const p0 = enc.beginComputePass()
    p0.setPipeline(pLuma)
    p0.setBindGroup(0, bind(device, pLuma, [lumaBuf, views[0]!]))
    p0.dispatchWorkgroups(Math.ceil(W540 / 16), Math.ceil(H540 / 16))
    p0.end()
  }

  const encodeBuildFrame = (enc: GPUCommandEncoder, lumaBuf: GPUBuffer, views: GPUTextureView[]) => {
    encodeLuma(enc, lumaBuf, views)
    encodePyrDown(enc, views)
  }

  const encodeNormFrame = (enc: GPUCommandEncoder, srcView0: GPUTextureView, dstViews: GPUTextureView[]) => {
    const p0 = enc.beginComputePass()
    p0.setPipeline(pNorm)
    p0.setBindGroup(0, bind(device, pNorm, [srcView0, dstViews[0]!, normUniform]))
    p0.dispatchWorkgroups(Math.ceil(W540 / 32), Math.ceil(H540 / 16))
    p0.end()
    encodePyrDown(enc, dstViews)
  }

  const encodeCorners = (enc: GPUCommandEncoder, view: GPUTextureView) => {
    const ph = enc.beginComputePass()
    ph.setPipeline(pHarris)
    ph.setBindGroup(0, bind(device, pHarris, [view, cornersBuf]))
    ph.dispatchWorkgroups(TILES_X, TILES_Y)
    ph.end()
  }

  const encodeFlow = (enc: GPUCommandEncoder, pViews: GPUTextureView[], cViews: GPUTextureView[], initDx = 0, initDy = 0) => {
    lkArr[0] = initDx
    lkArr[1] = initDy
    lkArr[2] = 0
    lkArr[3] = 0
    device.queue.writeBuffer(lkUniform, 0, lkArr)

    const pl = enc.beginComputePass()
    pl.setPipeline(pLk)
    pl.setBindGroup(0, bind(device, pLk, [
      pViews[0]!, pViews[1]!, pViews[2]!, pViews[3]!,
      cViews[0]!, cViews[1]!, cViews[2]!, cViews[3]!,
      samp, cornersBuf, flowsBuf, lkUniform,
    ]))
    pl.dispatchWorkgroups(MAX_CORNERS)
    pl.end()
    enc.copyBufferToBuffer(flowsBuf, 0, pairRead, 0, CORNER_BYTES)
  }

  const encodeGate = (
    enc: GPUCommandEncoder,
    pView0: GPUTextureView,
    cView0: GPUTextureView,
    inverse: Affine2x3,
    movedFlag: boolean,
    tauNorm: number,
    prevStat: GPUBuffer,
    currStat: GPUBuffer,
    prevUnsup: GPUBuffer,
    currUnsup: GPUBuffer,
    hasPrevStat: boolean,
  ) => {
    const invM = onGrid(inverse, 1)
    gateUF32[0] = invM[0]
    gateUF32[1] = invM[1]
    gateUF32[2] = invM[2]
    gateUF32[3] = movedFlag ? 1 : 0
    gateUF32[4] = invM[3]
    gateUF32[5] = invM[4]
    gateUF32[6] = invM[5]
    gateUF32[7] = tauNorm
    gateUU32[8] = W540
    gateUU32[9] = H540
    gateUU32[10] = hasPrevStat ? 1 : 0
    gateUU32[11] = 0
    device.queue.writeBuffer(gateUniform, 0, gateUArr)

    const pm = enc.beginComputePass()
    pm.setPipeline(pMean)
    pm.setBindGroup(0, bind(device, pMean, [pView0, cView0, samp, gateUniform, tileMeansBuf]))
    pm.dispatchWorkgroups(TILES_X, TILES_Y)
    pm.end()

    const pg = enc.beginComputePass()
    pg.setPipeline(pGate)
    pg.setBindGroup(0, bind(device, pGate, [
      pView0, cView0, samp, gateUniform, tileMeansBuf,
      prevStat, currStat, blocksBuf, prevUnsup, currUnsup,
    ]))
    pg.dispatchWorkgroups(WG_X, WG_Y)
    pg.end()
    enc.copyBufferToBuffer(blocksBuf, 0, pairRead, GATE_OFFSET, BLOCKS_BYTES)
    enc.copyBufferToBuffer(tileMeansBuf, OFFSETS_BYTES, pairRead, GATE_OFFSET + BLOCKS_BYTES, FLAT_BYTES)
  }

  const gateStats = (data: ArrayBuffer) => {
    const blk = new Uint32Array(data, GATE_OFFSET, BLOCKS_BYTES / 4)
    const tm = new Float32Array(data, GATE_OFFSET + BLOCKS_BYTES, FLAT_BYTES / 4)

    const st3Blocks = new Uint16Array(WG_X * WG_Y)
    let st3Win = 0
    let emWin = 0
    let bothWin = 0
    let emSum = 0
    let bothSum = 0
    let changedSum = 0
    let validSum = 0
    // The first word uses 11 bits per count in a four-block sum. A full
    // window sets bit 32, so unpack its high field before any 32-bit truncation.
    for (let by = 0; by < WG_Y; by++) {
      let left = 0, pixels = 0
      for (let bx = 0; bx < WG_X; bx++) {
        const b = by * WG_X + bx
        const marks = blk[2 * b]!
        st3Blocks[b] = marks & 2047
        emSum += (marks >>> 11) & 2047
        bothSum += marks >>> 22
        pixels += blk[2 * b + 1]!
        if (by === 0) continue

        // The first column alone cannot exceed the first complete window.
        const column = marks + blk[2 * (b - WG_X)]!
        const window = column + left
        st3Win = Math.max(st3Win, window & 2047)
        emWin = Math.max(emWin, (window >>> 11) & 2047)
        bothWin = Math.max(bothWin, Math.floor(window / 4194304))
        left = column
      }
      // Each half holds at most 60 * 256 votes in a row.
      changedSum += pixels & 65535
      validSum += pixels >>> 16
    }
    let flatSum = 0
    let flatN = 0
    for (let t = 0; t < TILES_X * TILES_Y; t++) {
      flatSum += tm[t * 2]!
      flatN += tm[t * 2 + 1]!
    }
    const tauNext = flatN > 500 ? Math.min(7 / 255, Math.max(1.8 / 255, (flatSum / flatN) * 2.5)) : 2.0 / 255
    return {
      st3Win,
      emWin,
      bothWin,
      emShare: validSum > 0 ? emSum / validSum : 0,
      bothUnsupShare: validSum > 0 ? bothSum / validSum : 0,
      changedShare: validSum > 0 ? changedSum / validSum : 0,
      tauNext,
      st3Blocks,
    }
  }

  const collectInto = (
    flwArr: Float32Array,
    d0x: Float32Array,
    d0y: Float32Array,
    d1x: Float32Array,
    d1y: Float32Array,
  ) => {
    let init = 0
    let ok = 0
    for (let k = 0; k < MAX_CORNERS; k++) {
      const o = k * 4
      if (flwArr[o + 2]! > 0) {
        init++
        if (flwArr[o + 3]! > 0) {
          d0x[ok] = flwArr[o + 2]!
          d0y[ok] = flwArr[o + 3]!
          d1x[ok] = flwArr[o + 2]! + flwArr[o]!
          d1y[ok] = flwArr[o + 3]! + flwArr[o + 1]!
          ok++
        }
      }
    }
    return { init, ok }
  }

  type Counts = ReturnType<typeof gateStats>
  // Only an immediately adjacent section can see the same luma buffers. Keep the
  // numeric results before any shot-specific masking, without holding the textures.
  let overlap: {
    first: number, next: number, frames: WeakMap<GPUBuffer, number>,
    mats: Affine2x3[], fits: Fit[], counts: Counts[],
  } | undefined

  const analyze = async (
    luma: GPUBuffer[],
    span: GateAsk['span'],
    offset: number,
    wanted: () => boolean,
    smallSource = false,
    core: readonly [number, number] = span.frames,
    shifts?: ReadonlyMap<number, Shift>,
  ): Promise<FastResult> => {
    const t0 = performance.now()
    const count = luma.length
    const nPairs = count - 1
    const previous = overlap
    overlap = undefined
    const skipped = (why: string): FastResult => ({
      verdict: 'repeat', why, pairs: 0,
      stats: { msTotal: performance.now() - t0, fadeFallbacks: 0, simPairs: 0, cuts: 0, secHits: 0, activePairs: 0, heldPairs: 0 },
    })
    if (nPairs < 1) return skipped('too short')
    if (count < 5) return skipped(wanted() ? 'short' : 'already playing')

    const p0x = new Float32Array(MAX_CORNERS)
    const p0y = new Float32Array(MAX_CORNERS)
    const p1x = new Float32Array(MAX_CORNERS)
    const p1y = new Float32Array(MAX_CORNERS)
    const np0x = new Float32Array(MAX_CORNERS)
    const np0y = new Float32Array(MAX_CORNERS)
    const np1x = new Float32Array(MAX_CORNERS)
    const np1y = new Float32Array(MAX_CORNERS)
    const op0x = new Float32Array(MAX_CORNERS)
    const op0y = new Float32Array(MAX_CORNERS)
    const op1x = new Float32Array(MAX_CORNERS)
    const op1y = new Float32Array(MAX_CORNERS)

    const pairMats: Affine2x3[] = []
    const pairMeta: Fit[] = []
    const rawGates: Counts[] = []
    const margin = span.frames[1] - core[1]
    const keepFrom = count - 2 * margin
    const shared = previous && previous.first === span.frames[0] && previous.next === core[0]
      && previous.mats.length <= nPairs && previous.mats.length < keepFrom
      && luma.slice(0, previous.mats.length + 1).every((frame, i) => previous.frames.get(frame) === i)
      ? previous : undefined
    // Leave the last pair to the normal final submission, even on a short tail.
    const limit = shared ? Math.min(shared.mats.length, nPairs - 1) : 0

    let fadeFallbacks = 0
    let normalizedFrame = -1
    let simPairs = 0
    let tauNorm = 1.5 / 255
    let prevOk = 0
    let prevInl = 0
    let prevCenterStep1080 = 0
    let prevTx540 = 0
    let prevTy540 = 0
    const takeGate = (data: ArrayBuffer) => {
      const counts = gateStats(data)
      rawGates.push(counts)
      tauNorm = counts.tauNext
    }
    // The opening flow has no preceding gate. Read the same full-size
    // motion samples in that space while the remaining pairs can still be skipped.
    let maxStill1080Share = 0
    const stillPairs = Math.min(8, nPairs)
    const queueStill = (enc: GPUCommandEncoder) => {
      enc.clearBuffer(stillOut, 0, 32)
      for (let k = 0; k < stillPairs; k++) {
        const p = Math.round((k * (nPairs - 1)) / (stillPairs - 1))
        const ps = enc.beginComputePass()
        ps.setPipeline(pStill)
        ps.setBindGroup(0, bind(device, pStill, [luma[p]!, luma[p + 1]!, stillOut, stillUniforms[k]!]))
        ps.dispatchWorkgroups(Math.ceil(STILL_1080_W / 16), Math.ceil(STILL_1080_H / 16))
        ps.end()
      }
      enc.copyBufferToBuffer(stillOut, 0, pairRead, GATE_OFFSET, 32)
    }
    // The gate for pair i needs its fitted motion, but the next optical flow
    // does not need that gate. Submit them together before reusing the older pyramid.
    const readPair = async (encoder: GPUCommandEncoder, mode: 'opening' | 'gate' | 'flow' | 'retry') => {
      device.queue.submit([encoder.finish()])
      const size = mode === 'gate' ? PAIR_BYTES : mode === 'opening' ? GATE_OFFSET + 32 : GATE_OFFSET
      const { data } = await mapForRead(device, pairRead, priority, size)
      try {
        if (mode === 'opening') {
          const counts = new Uint32Array(data, GATE_OFFSET, stillPairs)
          let peak = 0
          for (const n of counts) peak = Math.max(peak, n)
          maxStill1080Share = peak / (STILL_1080_W * STILL_1080_H)
        }
        if (mode === 'gate') takeGate(data)
        const flw = new Float32Array(data, 0, CORNER_BYTES / 4)
        return mode === 'retry'
          ? collectInto(flw, np0x, np0y, np1x, np1y)
          : collectInto(flw, p0x, p0y, p1x, p1y)
      } finally {
        pairRead.unmap()
      }
    }

    const late = (pairs: number): FastResult => ({
      verdict: 'repeat', why: 'already playing', pairs,
      stats: { msTotal: performance.now() - t0, fadeFallbacks, simPairs, cuts: 0, secHits: 0, activePairs: 0, heldPairs: 0 },
    })
    let batch = device.createCommandEncoder()
    encodeBuildFrame(batch, luma[0]!, viewsA)

    for (let i = 0; i < nPairs; i++) {
      const wait = priority?.()
      if (wait) await wait
      if (!wanted()) return late(i)
      const pViews = (i & 1) === 0 ? viewsA : viewsB
      const cViews = (i & 1) === 0 ? viewsB : viewsA
      const pnViews = (i & 1) === 0 ? nViewsA : nViewsB
      const cnViews = (i & 1) === 0 ? nViewsB : nViewsA
      const prevStat = (i & 1) === 0 ? statA : statB
      const currStat = (i & 1) === 0 ? statB : statA
      const prevUnsup = (i & 1) === 0 ? unsupA : unsupB
      const currUnsup = (i & 1) === 0 ? unsupB : unsupA

      // Cut shifts are [row, column] on the 240 by 135 grid. Preserve a
      // close prior fit, but follow the new peak through a fast turn.
      const shift = shifts?.get(span.frames[0] + i + 1)
      const prior = prevOk >= 80 && prevInl >= 0.45 && prevCenterStep1080 >= 12
      const dx = shift ? shift[1] * 4 : 0, dy = shift ? shift[0] * 4 : 0
      const seed = (dx !== 0 || dy !== 0) && (!prior || Math.max(Math.abs(dx - prevTx540), Math.abs(dy - prevTy540)) >= 8)
      const initDx = seed ? dx : prior ? prevTx540 : 0
      const initDy = seed ? dy : prior ? prevTy540 : 0

      encodeBuildFrame(batch, luma[i + 1]!, cViews)
      encodeCorners(batch, pViews[0]!)
      encodeFlow(batch, pViews, cViews, initDx, initDy)
      if (i === 0) queueStill(batch)
      let { init, ok } = await readPair(batch, i === 0 ? 'opening' : rawGates.length < i ? 'gate' : 'flow')
      if (i === 0 && maxStill1080Share < STILL_1080_THR) {
        return skipped(wanted() ? LITTLE_MOTION : 'already playing')
      }
      let normalized = false
      let preTr = ok >= 6 ? fitTranslation(p0x, p0y, p1x, p1y, ok, 0.75) : undefined
      let support = phaseSupport(init, ok, dx, dy, preTr)

      // Each retry can find more corners but fewer votes for the pan.
      if ((seed || prior) && ok < 60) {
        const retry = priority?.()
        if (retry) await retry
        if (!wanted()) return late(i + 1)
        const enc = device.createCommandEncoder()
        encodeFlow(enc, pViews, cViews)
        const { init: zInit, ok: zOk } = await readPair(enc, 'retry')
        const zTr = zOk > ok && zOk >= 6 ? fitTranslation(np0x, np0y, np1x, np1y, zOk, 0.75) : undefined
        if (zOk > ok && (zTr?.inliers ?? 0) >= support) {
          p0x.set(np0x.subarray(0, zOk))
          p0y.set(np0y.subarray(0, zOk))
          p1x.set(np1x.subarray(0, zOk))
          p1y.set(np1y.subarray(0, zOk))
          init = zInit
          ok = zOk
          preTr = zTr
          support = phaseSupport(init, ok, dx, dy, preTr)
        }
      }

      if (sparseMatches(init, ok) || (preTr && preTr.medErr > 0.25 && support < 0.75 * ok)) {
        const retry = priority?.()
        if (retry) await retry
        if (!wanted()) return late(i + 1)
        const enc = device.createCommandEncoder()
        // The previous target is now the source, even if the first fit won.
        if (normalizedFrame !== i) encodeNormFrame(enc, pViews[0]!, pnViews)
        encodeNormFrame(enc, cViews[0]!, cnViews)
        normalizedFrame = i + 1
        encodeCorners(enc, pnViews[0]!)
        // A contrast retry from zero can lose the camera entirely and
        // replace a well-supported fast pan with a handful of still points.
        encodeFlow(enc, pnViews, cnViews, dx, dy)
        const { init: nInit, ok: nOk } = await readPair(enc, 'retry')
        const nTr = nOk >= 6 ? fitTranslation(np0x, np0y, np1x, np1y, nOk, 0.75) : undefined
        if (nTr && nTr.inliers >= support &&
            ((nOk > ok * 1.15 && nOk >= 20) || (nOk >= 30 && preTr && nTr.medErr < preTr.medErr * 0.75))) {
          p0x.set(np0x.subarray(0, nOk))
          p0y.set(np0y.subarray(0, nOk))
          p1x.set(np1x.subarray(0, nOk))
          p1y.set(np1y.subarray(0, nOk))
          init = nInit
          ok = nOk
          preTr = nTr
          normalized = true
          fadeFallbacks++
        }
      }

      const lowCorners = ok < Math.max(8, Math.floor(0.06 * Math.max(1, init)))
      let m: Affine2x3 = [1, 0, 0, 0, 1, 0]
      let inlRatio = 0
      let isSim = false
      let dragTaken = 0
      let dragJudged = 0

      if (!lowCorners && ok >= 6) {
        const tr = preTr ?? fitTranslation(p0x, p0y, p1x, p1y, ok, 0.75)
        m = tr.m
        inlRatio = tr.inliers / Math.max(1, ok)
        const sim = fitSimilarity(p0x, p0y, p1x, p1y, ok, 0.75, 0.00025, tr)
        if (
          sim &&
          sim.inliers >= Math.max(20, Math.floor(0.75 * tr.inliers)) &&
          (sim.inliers > tr.inliers + Math.max(8, Math.floor(0.05 * ok)) ||
            (sim.medErr < 0.70 * Math.max(tr.medErr, 0.02) && sim.inliers >= tr.inliers - 4) ||
            (tr.inliers >= 40 && sim.inliers >= tr.inliers - 2 && tr.sumSq > 0.04 * ok && sim.sumSq < 0.72 * tr.sumSq))
        ) {
          m = sim.m
          inlRatio = sim.inliers / Math.max(1, ok)
          isSim = true
          simPairs++
        }
      }

      const cx = W540 * 0.5
      const cy = H540 * 0.5
      const tx540 = m[0] * cx + m[1] * cy + m[2] - cx
      const ty540 = m[3] * cx + m[4] * cy + m[5] - cy
      const dx1080 = tx540 * 2
      const dy1080 = ty540 * 2
      const step1080 = Math.sqrt(dx1080 * dx1080 + dy1080 * dy1080)
      const cornerStep1080 = cornerDisp(m)

      prevOk = ok
      prevInl = inlRatio
      prevCenterStep1080 = step1080
      prevTx540 = tx540
      prevTy540 = ty540

      // Tighter 2-pass RANSAC secondary rigid layer detector on moving pairs (0.45 px @ 540p outlier cutoff).
      let secRigid = false
      let nOut = 0
      if (!lowCorners && ok >= 6 && cornerStep1080 >= 0.8) {
        for (let k = 0; k < ok; k++) {
          const ex = m[0] * p0x[k]! + m[1] * p0y[k]! + m[2] - p1x[k]!
          const ey = m[3] * p0x[k]! + m[4] * p0y[k]! + m[5] - p1y[k]!
          if (ex * ex + ey * ey > 0.45 * 0.45) {
            op0x[nOut] = p0x[k]!
            op0y[nOut] = p0y[k]!
            op1x[nOut] = p1x[k]!
            op1y[nOut] = p1y[k]!
            nOut++
          }
        }
        const required = Math.max(15, Math.floor(0.04 * ok))
        if (nOut >= 16 && nOut >= required) {
          const secTr = fitTranslation(op0x, op0y, op1x, op1y, nOut, 0.45)
          let ocx = 0
          let ocy = 0
          for (let k = 0; k < nOut; k++) { ocx += op0x[k]!; ocy += op0y[k]! }
          ocx /= nOut
          ocy /= nOut
          const mdx = m[0] * ocx + m[1] * ocy + m[2] - ocx
          const mdy = m[3] * ocx + m[4] * ocy + m[5] - ocy
          const sdx = (secTr.m[2] - mdx) * 2
          const sdy = (secTr.m[5] - mdy) * 2
          const sep1080 = Math.sqrt(sdx * sdx + sdy * sdy)
          secRigid = secTr.inliers >= required && sep1080 >= 1.2 && secTr.medErr <= 0.30
        }
      }

      // Zero-FFT reversal / carried check from tracked corners.
      if (!lowCorners && ok >= 6 && cornerStep1080 >= 1.5) {
        for (let k = 0; k < ok; k++) {
          const vx = p1x[k]! - p0x[k]!
          const vy = p1y[k]! - p0y[k]!
          const camX = m[0] * p0x[k]! + m[1] * p0y[k]! + m[2] - p0x[k]!
          const camY = m[3] * p0x[k]! + m[4] * p0y[k]! + m[5] - p0y[k]!
          const cm2 = camX * camX + camY * camY
          if (cm2 >= 0.5625) {
            dragJudged++
            if (vx * camX + vy * camY < 0.25 * cm2) dragTaken++
          }
        }
      }
      const dragRatio = dragJudged >= 10 ? dragTaken / dragJudged : 0

      pairMats.push(m)
      const movedFlag = movingAt(pairMats, i, cornerStep1080)
      const meta: Fit = { ok, normalized, dx1080, dy1080, step1080, cornerStep1080, inl: inlRatio, dragRatio, dragJudged, lowCorners, isSim, secRigid }
      meta.opposed = opposesPan(meta, nOut, op0x, op0y, op1x, op1y)
      pairMeta.push(meta)

      batch = device.createCommandEncoder()
      // The same drawings have the same cut estimates. Only the previous
      // fit and its support can change the next starting position. The gate reads
      // three motions and the previous mask. That mask uses the preceding pair's
      // threshold, which comes from the tile means one pair further back.
      if (shared && i >= 2 && i + 1 < limit && ok === shared.fits[i]!.ok && inlRatio === shared.fits[i]!.inl &&
          [i - 2, i - 1, i].every(k => pairMats[k]!.every((v, j) => Object.is(v, shared.mats[k]![j])))) {
        rawGates.push(shared.counts[i]!)
        while (i + 1 < limit) {
          i++
          const fit = shared.fits[i]!
          pairMats.push(shared.mats[i]!)
          pairMeta.push(fit)
          rawGates.push(shared.counts[i]!)
          if (fit.isSim) simPairs++
          if (fit.normalized) fadeFallbacks++
        }
        const last = pairMeta[i]!
        prevOk = last.ok
        prevInl = last.inl
        prevCenterStep1080 = last.step1080
        prevTx540 = last.dx1080 / 2
        prevTy540 = last.dy1080 / 2
        tauNorm = rawGates[i]!.tauNext

        // Rebuild only the two outgoing masks. They use neither the earlier
        // masks nor movedFlag. Ignore this dispatch's history-dependent counts.
        const even = (i & 1) === 0
        const left = even ? viewsA : viewsB, right = even ? viewsB : viewsA
        encodeLuma(batch, luma[i]!, left)
        encodeBuildFrame(batch, luma[i + 1]!, right)
        encodeGate(batch, left[0]!, right[0]!, inv2x3(pairMats[i]!), false, rawGates[i - 1]!.tauNext,
          even ? statA : statB, even ? statB : statA, even ? unsupA : unsupB, even ? unsupB : unsupA, false)
        continue
      }
      encodeGate(batch, pViews[0]!, cViews[0]!, inv2x3(m), movedFlag, tauNorm, prevStat, currStat, prevUnsup, currUnsup, i > 0)
    }

    // The final gate has no following flow.
    const flushWait = priority?.()
    if (flushWait) await flushWait
    if (!wanted()) return late(nPairs)
    device.queue.submit([batch.finish()])
    const { data: finalGate } = await mapForRead(device, pairRead, priority)
    try {
      takeGate(finalGate)
    } finally {
      pairRead.unmap()
    }

    if (margin > 0 && keepFrom >= 0 && wanted()) {
      const frames = new WeakMap<GPUBuffer, number>()
      for (let k = keepFrom; k < count; k++) frames.set(luma[k]!, k - keepFrom)
      overlap = {
        first: span.frames[0] + keepFrom, next: core[1] + 1, frames,
        mats: pairMats.slice(keepFrom), fits: pairMeta.slice(keepFrom), counts: rawGates.slice(keepFrom),
      }
    }

    const assess = async () => {
      const gateRes = rawGates.slice()
      // Accumulate 3x3 track matrices in 1920x1080 coordinates (matching Cadence record/track.ts convention).
      const matrices = new Float64Array(9 * count)
      let cur: number[] = [1, 0, 0, 0, 1, 0, 0, 0, 1]
      matrices.set(cur, 0)
      let anySim = false
      let maxCorner = 0
      for (let i = 0; i < nPairs; i++) {
        const m540 = pairMats[i]!
        if (pairMeta[i]!.isSim) anySim = true
        if (pairMeta[i]!.cornerStep1080 > maxCorner) maxCorner = pairMeta[i]!.cornerStep1080
        const m1080 = onGrid(m540, 2)
        cur = mul(to3x3(m1080), cur)
        matrices.set(cur, (i + 1) * 9)
      }
      const model: Track['model'] = anySim ? 'similarity' : maxCorner < 0.05 ? 'identity' : 'translation'
      if (model === 'translation' && maxCorner >= 2) settleRests(matrices, pairMeta, rawGates)
      const track: Track = {
        model,
        support: 1,
        size: [H, W],
        frames: count,
        ...(model !== 'identity' && { matrices }),
      }
      const fastest = speedOf(track)

      let graphicPixels = 0
      let zoneBlocks = 0
      let zone: Uint32Array | undefined
      if (fastest >= SLOW && track.matrices && nPairs >= 4 && maxStill1080Share >= STILL_1080_THR) {
        const looks = looksOf(track).slice(0, 30)
        if (looks.length > 0) {
          const wait = priority?.()
          if (wait) await wait
          if (!wanted()) return
          for (let k = 0; k < looks.length; k++) {
            const [n, m] = looks[k]!
            const fwd = stepBetween((q) => matrixOf(track, q), n, m)
            const inv = stepBetween((q) => matrixOf(track, q), m, n)
            gmF32[0] = fwd[0]!
            gmF32[1] = fwd[1]!
            gmF32[2] = fwd[2]!
            gmF32[3] = OFF
            gmF32[4] = fwd[3]!
            gmF32[5] = fwd[4]!
            gmF32[6] = fwd[5]!
            gmF32[7] = 0
            gmF32[8] = inv[0]!
            gmF32[9] = inv[1]!
            gmF32[10] = inv[2]!
            gmF32[11] = 0
            gmF32[12] = inv[3]!
            gmF32[13] = inv[4]!
            gmF32[14] = inv[5]!
            gmF32[15] = 0
            gmU32[16] = k
            gmU32[17] = 0
            gmU32[18] = 0
            gmU32[19] = 0
            device.queue.writeBuffer(gmUniforms[k]!, 0, gmArr)
          }
          const [long2, long3, long4] = longOf(looks)
          gcArr[0] = lastingOf(looks)
          gcArr[1] = long2
          gcArr[2] = long3
          gcArr[3] = long4
          device.queue.writeBuffer(gcUniform, 0, gcArr)

          const gEnc = device.createCommandEncoder()
          gEnc.clearBuffer(gListBuf)
          gEnc.clearBuffer(gCountsBuf)
          const gx = Math.ceil(W / 16)
          const gy = Math.ceil(H / 16)
          for (let k = 0; k < looks.length; k++) {
            const [n, m] = looks[k]!
            const pm = gEnc.beginComputePass()
            pm.setPipeline(pMarkGraphic)
            pm.setBindGroup(0, bind(device, pMarkGraphic, [luma[n]!, luma[m]!, gListBuf, gmUniforms[k]!]))
            pm.dispatchWorkgroups(gx, gy)
            pm.end()
          }
          const pc = gEnc.beginComputePass()
          pc.setPipeline(pCountGraphic)
          pc.setBindGroup(0, bind(device, pCountGraphic, [gListBuf, gCountsBuf, gcUniform]))
          pc.dispatchWorkgroups(gx, gy)
          pc.end()
          gEnc.copyBufferToBuffer(gCountsBuf, 0, gCountsRead, 0, 258 * 4)
          device.queue.submit([gEnc.finish()])
          const gCounts = await readCounts(gCountsRead)

          const pixels = gCounts[0]!
          const lasting = gCounts[1]!
          graphicPixels = pixels
          if (isGraphic({ pixels, lasting })) {
            const rawZone = gCounts.slice(2, 258)
            zone = around(rawZone)
            for (let w = 0; w < zone.length; w++) {
              let v = zone[w]!
              while (v) {
                v &= v - 1
                zoneBlocks++
              }
            }
            // Each 540p block covers two aligned pairs of 1080p bits.
            // The row width is even, so neither pair can cross a word.
            const wide = 2 * WG_X
            const hidden: number[] = []
            for (let by = 0; by < WG_Y; by++) {
              for (let bx = 0; bx < WG_X; bx++) {
                const top = 2 * (by * wide + bx)
                const bottom = top + wide
                const bits = (zone[top >> 5]! >>> (top & 31)) | (zone[bottom >> 5]! >>> (bottom & 31))
                if (bits & 3) hidden.push(by * WG_X + bx)
              }
            }
            const masked = new Uint16Array(WG_X * WG_Y)
            for (let i = 0; i < gateRes.length; i++) {
              const counts = gateRes[i]!
              if (counts.st3Win === 0) continue
              masked.set(counts.st3Blocks)
              for (const b of hidden) masked[b] = 0
              let st3Win = 0
              for (let by = 1; by < WG_Y; by++) {
                let left = 0
                for (let bx = 0; bx < WG_X; bx++) {
                  const b = by * WG_X + bx
                  const col = masked[b]! + masked[b - WG_X]!
                  st3Win = Math.max(st3Win, col + left)
                  left = col
                }
              }
              gateRes[i] = { ...counts, st3Win }
            }
          }
        }
      }

      const localCore: [number, number] = [core[0] - span.frames[0], core[1] - span.frames[0]]
      const decided = decideFastSummary(count, pairMeta, gateRes, fastest, simPairs, maxStill1080Share, zoneBlocks, localCore, smallSource)
      decided.diag.graphicPixels = graphicPixels
      decided.diag.zoneBlocks = zoneBlocks

      return { track, fastest, decided, gateRes, zone, zoneBlocks }
    }

    let result = await assess()
    if (!result) return late(nPairs)
    let retried = false
    if (result.decided.refuse === NO_TRACK) {
      const changes: number[] = []
      for (let i = 2; i + 2 < nPairs; i++) {
        if (heldRedraw(pairMeta, rawGates, i, shifts?.get(span.frames[0] + i + 1))) changes.push(i)
      }
      if (changes.length) {
        retried = true
        // A weak fit cannot seed the following optical flow. Keep
        // the raw overlap cache unchanged for the next section.
        for (const i of changes) {
          if (pairMeta[i]!.isSim) simPairs--
          pairMats[i] = [1, 0, 0, 0, 1, 0]
          pairMeta[i] = { ...pairMeta[i]!, redraw: true, lowCorners: true, isSim: false, dx1080: 0, dy1080: 0,
            step1080: 0, cornerStep1080: 0, dragRatio: 0, dragJudged: 0, secRigid: false, opposed: false }
        }

        // The next gate uses the changed pair's noise estimate and masks.
        // One more reads that gate's masks and the three-step displacement.
        let through = -1
        for (const start of changes) {
          const seed = through + 1 !== start
          const last = Math.min(nPairs - 1, start + 2)
          for (let i = seed ? start - 1 : start; i <= last; i++) {
            const wait = priority?.()
            if (wait) await wait
            if (!wanted()) return late(nPairs)
            const even = (i & 1) === 0
            const left = even ? viewsA : viewsB, right = even ? viewsB : viewsA
            const enc = device.createCommandEncoder()
            if (i < start) encodeLuma(enc, luma[i]!, left)
            encodeLuma(enc, luma[i + 1]!, right)
            encodeGate(enc, left[0]!, right[0]!, inv2x3(pairMats[i]!), movingAt(pairMats, i, pairMeta[i]!.cornerStep1080),
              rawGates[i - 1]!.tauNext, even ? statA : statB, even ? statB : statA,
              even ? unsupA : unsupB, even ? unsupB : unsupA, i >= start)
            device.queue.submit([enc.finish()])
            if (i < start) continue
            const { data } = await mapForRead(device, pairRead, priority)
            try { rawGates[i] = gateStats(data) } finally { pairRead.unmap() }
          }
          through = last
        }
        tauNorm = rawGates[nPairs - 1]!.tauNext
        if (!wanted()) return late(nPairs)
        result = await assess()
        if (!result) return late(nPairs)
      }
    }
    const { track, fastest, decided, gateRes, zone, zoneBlocks } = result

    if (decided.checkPeriodic && fastest >= SLOW && track.matrices && nPairs >= 4) {
      const cands: number[] = []
      for (let p = 1; p < count - 1; p++) {
        if (pairMeta[p - 1]!.cornerStep1080 >= 1.0 && pairMeta[p]!.cornerStep1080 >= 1.0) cands.push(p)
      }
      if (cands.length > 0) {
        const wait = priority?.()
        if (wait) await wait
        if (!wanted()) return late(nPairs)
        const nPick = Math.min(4, cands.length)
        const picked: number[] = []
        const seen = new Set<number>()
        for (let k = 0; k < nPick; k++) {
          const p = nPick === 1 ? cands[0]! : cands[Math.round((k * (cands.length - 1)) / (nPick - 1))]!
          if (!seen.has(p)) {
            seen.add(p)
            picked.push(p)
          }
        }
        const thr = Math.min(5 / 255, Math.max(2 / 255, tauNorm))
        const perThr = Math.max(2 * thr, 0.018)
        for (let k = 0; k < picked.length; k++) {
          const p = picked[k]!
          const toPrev = stepBetween((q) => matrixOf(track, q), p, p - 1)
          const toNext = stepBetween((q) => matrixOf(track, q), p, p + 1)
          perF32[0] = toPrev[0]!
          perF32[1] = toPrev[1]!
          perF32[2] = toPrev[2]!
          perF32[3] = thr
          perF32[4] = toPrev[3]!
          perF32[5] = toPrev[4]!
          perF32[6] = toPrev[5]!
          perF32[7] = perThr
          perF32[8] = toNext[0]!
          perF32[9] = toNext[1]!
          perF32[10] = toNext[2]!
          perF32[11] = 0
          perF32[12] = toNext[3]!
          perF32[13] = toNext[4]!
          perF32[14] = toNext[5]!
          perF32[15] = 0
          perU32[16] = k
          perU32[17] = 0
          perU32[18] = 0
          perU32[19] = 0
          device.queue.writeBuffer(perUniforms[k]!, 0, perArr)
        }
        const pEnc = device.createCommandEncoder()
        pEnc.clearBuffer(perCountsBuf, 0, 64)
        for (let k = 0; k < picked.length; k++) {
          const p = picked[k]!
          const pp = pEnc.beginComputePass()
          pp.setPipeline(pPeriodic)
          pp.setBindGroup(0, bind(device, pPeriodic, [luma[p - 1]!, luma[p]!, luma[p + 1]!, perCountsBuf, perUniforms[k]!]))
          pp.dispatchWorkgroups(Math.ceil(STILL_1080_W / 16), Math.ceil(STILL_1080_H / 16))
          pp.end()
        }
        pEnc.copyBufferToBuffer(perCountsBuf, 0, perCountsRead, 0, 64)
        device.queue.submit([pEnc.finish()])
        const pCounts = await readCounts(perCountsRead)
        const perShares = new Float32Array(picked.length)
        const statShares = new Float32Array(picked.length)
        let validSlots = 0
        for (let k = 0; k < picked.length; k++) {
          const base = k * 4
          const valid = pCounts[base + 2]!
          if (valid > 0) {
            perShares[validSlots] = pCounts[base]! / valid
            statShares[validSlots] = pCounts[base + 1]! / valid
            validSlots++
          }
        }
        const medPer3Share = medianOf(perShares, validSlots)
        const medStat3Share = medianOf(statShares, validSlots)
        const perRefuse = periodicRefusal(medPer3Share, medStat3Share, smallSource, zoneBlocks > 0)
        if (perRefuse) {
          decided.refuse = perRefuse
          decided.isLayersRefusal = true
          decided.diag.refuse = perRefuse
          decided.independentShare = Math.max(decided.independentShare, medPer3Share + (smallSource && zoneBlocks === 0 ? medStat3Share : 0))
        }
      }
    }

    const answer = (shot?: Shot): FastResult => ({
      verdict: decided.refuse ? 'repeat' : 'moved',
      why: decided.refuse ?? 'moved',
      ...(shot && { shot }),
      independentShare: decided.independentShare,
      ...(decided.refuse && { autoRefusal: decided.refuse }),
      pairs: nPairs,
      track,
      diag: decided.diag,
      stats: {
        msTotal: performance.now() - t0,
        fadeFallbacks,
        simPairs,
        cuts: decided.diag.cuts,
        secHits: decided.secHits,
        activePairs: decided.activePairs,
        heldPairs: decided.heldPairs.size,
      },
    })
    // Only a selectable attempt can need readings at another playback setting.
    const selectable = !retried && decided.isLayersRefusal && fastest >= SLOW + 0.1
    if (decided.refuse && !selectable) return answer()

    const start = span.frames[0] + offset
    const at = (k: number) => timeOf(span.first + k, span.step) - start
    const held: Held[] = []
    const readingsOut: Reading[] = []
    for (let k = 0; k < span.outputs; k++) {
      const t = at(k)
      const whole = t === Math.floor(t)
      if (whole) {
        readingsOut.push([0])
      } else {
        const pi = Math.min(nPairs - 1, Math.max(0, Math.floor(t)))
        const gr = gateRes[pi]!
        readingsOut.push([[
          gr.bothUnsupShare,
          gr.changedShare,
          Math.round(gr.bothWin * 4),
          0,
          0,
          Math.round(gr.st3Win * 4),
          0,
        ]])
        const hold = decided.heldPairs.get(pi)
        if (hold) held.push({ k, t, ...hold })
      }
    }
    if (held.length) {
      // Short repeats put knots between drawings. Follow each new hold
      // until the next pose can advance, even across a whole instant.
      const direct = held.length, occupied = new Set(held.map(h => h.k))
      const curve = curveOf(track)
      for (const h of held) {
        for (const k of [h.k - 1, h.k + 1]) {
          if (k < 0 || k >= span.outputs || occupied.has(k)) continue
          const t = at(k)
          if (!stepsBack(track, curve, Math.min(h.t, t), Math.max(h.t, t), h.t)) continue
          occupied.add(k)
          held.push({ k, t, why: 'the picture would step back beside a held drawing' })
        }
      }
      if (held.length > direct) held.sort((a, b) => a.k - b.k)
    }
    const tauCodes = tauNorm * 255
    const readings: Readings = { tau: tauCodes, outputs: readingsOut, changes: [], directPairs: true }
    return answer({
      frames: span.frames,
      first: span.first,
      outputs: span.outputs,
      step: span.step,
      verdict: 'moved',
      moved: {
        tracks: [track],
        lead: 0,
        tau: tauNorm,
        held,
        readings,
        ...(zone && { zone }),
      },
    })
  }

  const destroy = () => {
    overlap = undefined
    for (const t of [...pyrA, ...pyrB, ...normA, ...normB]) t.destroy()
    for (const u of pyrUniforms) u.destroy()
    normUniform.destroy()
    lkUniform.destroy()
    cornersBuf.destroy()
    flowsBuf.destroy()
    pairRead.destroy()
    tileMeansBuf.destroy()
    statA.destroy()
    statB.destroy()
    unsupA.destroy()
    unsupB.destroy()
    blocksBuf.destroy()
    gateUniform.destroy()
    stillOut.destroy()
    for (const u of stillUniforms) u.destroy()
    gListBuf.destroy()
    gCountsBuf.destroy()
    gCountsRead.destroy()
    for (const u of gmUniforms) u.destroy()
    gcUniform.destroy()
    perCountsBuf.destroy()
    perCountsRead.destroy()
    for (const u of perUniforms) u.destroy()
  }

  return { analyze, destroy }
}
