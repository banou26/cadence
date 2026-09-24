import {
  BORDER_REPLICATE, CV_32F, CV_32FC1, CV_32FC3, CV_64FC1, CV_8UC1, INTER_CUBIC, MORPH_RECT, WARP_INVERSE_MAP,
  Mat, Sobel, blur, dilate, getStructuringElement, matFromArray, warpAffine,
} from '@banou/opencv-wasm'
import { checkPixelFrame, pixelLuma, type PixelFrame, type Translation } from './pixel-frame.ts'

export const CHANGED = 1
/** This frame is darker than its counterpart: ink is present here. */
export const INK_HERE = 2
/** The counterpart is darker: ink is present in the other frame. */
export const INK_THERE = 4
export const OBSERVED = 8
/** Unchanged only under one of the other motions: the pixel belongs to another rigid layer. */
export const OTHER_LAYER = 16
/** Changed because another rigid layer covers the pixel in the other frame, not redrawn. */
export const OCCLUDED = 32
/** Changed, yet its structured 5x5 neighborhood reappears within 2 px: a line that boiled in place, not new content. */
export const NEAR = 64

export type PairChangeOptions = {
  /** Half-pixel search that absorbs the source's own resampling of every edge. */
  reach?: number
  noiseFactor?: number
  minimumThreshold?: number
  /** Extra tolerance per luma code of local gradient. */
  gradientSlope?: number
  inkDelta?: number
  /** Ink must also sit this far below its 7x7 mean in the frame that carries it: lines, not scenery. */
  lineDelta?: number
  /** Changed pixels need this many changed pixels in their 3x3 neighborhood, themselves included. */
  minimumNeighbors?: number
  /** Other rigid layers of the pair, such as a sliding background; a pixel any of them explains is unchanged. */
  otherMotions?: Translation[]
  /**
   * Pixels of A on the antialiased rim of another rigid layer in either frame, where both layers mix. A
   * change there is occlusion. Without it the rim is guessed as two pixels around every pixel only
   * another motion explains, which also swallows the outline of a drawing standing in front of that layer.
   */
  rim?: Uint8Array
}

/**
 * Flags for every pixel of A. OBSERVED marks pixels whose counterpart and search stay inside B; the
 * rest are unknown, never unchanged. CHANGED means no value within `reach` pixels of the displaced
 * position brackets A, per channel, beyond the noise threshold.
 */
export type PairChange = {
  width: number; height: number; flags: Uint8Array; noise: number; changed: number; observed: number
  /** Rounded luma of A, and of B at the camera-displaced position, for every pixel. */
  here: Uint8Array; there: Uint8Array
}

function median(values: Float32Array, count: number): number {
  const histogram = new Uint32Array(4097)
  for (let i = 0; i < count; i++) histogram[Math.min(4096, Math.round(values[i] * 32))]++
  let cumulative = 0
  for (let i = 0; i < histogram.length; i++) {
    cumulative += histogram[i]
    if (cumulative * 2 >= count) return i / 32
  }
  return 128
}

function gradientMagnitude(luma: Float32Array, width: number, height: number): Float32Array {
  using source = matFromArray(height, width, CV_32FC1, luma), gx = new Mat(), gy = new Mat(), grown = new Mat()
  Sobel(source, gx, CV_32F, 1, 0, 3, 1 / 8, 0, BORDER_REPLICATE)
  Sobel(source, gy, CV_32F, 0, 1, 3, 1 / 8, 0, BORDER_REPLICATE)
  const x = gx.data32F, y = gy.data32F, out = new Float32Array(width * height)
  for (let p = 0; p < out.length; p++) out[p] = Math.hypot(x[p], y[p])
  using kernel = getStructuringElement(MORPH_RECT, { width: 3, height: 3 }), magnitude = matFromArray(height, width, CV_32FC1, out)
  dilate(magnitude, grown, kernel)
  return grown.data32F.slice()
}

function boxMean(luma: Float32Array, width: number, height: number): Float32Array {
  using source = matFromArray(height, width, CV_32FC1, luma), out = new Mat()
  blur(source, out, { width: 7, height: 7 }, { x: -1, y: -1 }, BORDER_REPLICATE)
  return out.data32F.slice()
}

/** Per channel minimum and maximum of `source` displaced by `motion`, sampled at it and `reach` pixels around it. */
function intervalBounds(source: Mat, width: number, height: number, motion: Translation, reach: number, each?: (values: Float32Array) => void) {
  const size = width * height, lo = new Float32Array(size * 3).fill(Infinity), hi = new Float32Array(size * 3).fill(-Infinity)
  for (const [sx, sy] of [[0, 0], [reach, 0], [-reach, 0], [0, reach], [0, -reach]]) {
    if (reach === 0 && (sx || sy)) continue
    using transform = matFromArray(2, 3, CV_64FC1, [1, 0, motion.dx + sx, 0, 1, motion.dy + sy]), warped = new Mat()
    warpAffine(source, warped, transform, { width, height }, INTER_CUBIC | WARP_INVERSE_MAP, BORDER_REPLICATE)
    const values = warped.data32F
    each?.(values)
    for (let i = 0; i < values.length; i++) {
      const v = values[i]
      if (v < lo[i]) lo[i] = v
      if (v > hi[i]) hi[i] = v
    }
  }
  return { lo, hi }
}

/** Robust noise of A against its exact counterpart, over flat pixels of the region. */
function flatNoise(a: PixelFrame, exact: Float32Array, gradient: Float32Array, x0: number, x1: number, y0: number, y1: number): number {
  const { width } = a, flat = new Float32Array(a.width * a.height)
  let flatCount = 0
  for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
    const p = y * width + x
    if (gradient[p] >= 2) continue
    const q = p * 3
    flat[flatCount++] = Math.max(Math.abs(exact[q] - a.data[q]), Math.abs(exact[q + 1] - a.data[q + 1]), Math.abs(exact[q + 2] - a.data[q + 2]))
  }
  return flatCount ? 1.4826 * median(flat, flatCount) : NaN
}

/**
 * Which motions explain each pixel of A: bit k is set where B displaced by `motions[k]` brackets A under
 * the interval test of `measurePairChange`. The noise threshold comes from flat pixels under whichever
 * motion matches each best, unless `noise` is given: over a long baseline slowly changing scenery would
 * read as noise, so frames that far apart should take it from neighboring frames.
 * `inside` has bit k where that motion's search stays inside B; outside it the motion explains nothing.
 * At most eight motions.
 */
export function explainingMotions(a: PixelFrame, b: PixelFrame, motions: Translation[],
  options: Pick<PairChangeOptions, 'reach' | 'noiseFactor' | 'minimumThreshold' | 'gradientSlope'> & { noise?: number } = {}): { bits: Uint8Array; inside: Uint8Array; noise: number } {
  checkPixelFrame(a); checkPixelFrame(b)
  if (a.width !== b.width || a.height !== b.height || !motions.length || motions.length > 8) throw new RangeError('Invalid motion explanation input')
  const reach = options.reach ?? .5, noiseFactor = options.noiseFactor ?? 4, minimumThreshold = options.minimumThreshold ?? 2.5, slope = options.gradientSlope ?? .1
  const { width, height } = a, size = width * height, errors: Float32Array[] = [], inside = new Uint8Array(size)
  const exact = new Float32Array(size * 3), closest = new Float32Array(size).fill(Infinity)
  {
    using source = matFromArray(height, width, CV_32FC3, b.data)
    for (const [k, motion] of motions.entries()) {
      let first = true
      const { lo, hi } = intervalBounds(source, width, height, motion, reach, values => {
        if (!first) return
        first = false
        for (let p = 0, q = 0; p < size; p++, q += 3) {
          const e = Math.max(Math.abs(values[q] - a.data[q]), Math.abs(values[q + 1] - a.data[q + 1]), Math.abs(values[q + 2] - a.data[q + 2]))
          if (e < closest[p]) { closest[p] = e; exact[q] = values[q]; exact[q + 1] = values[q + 1]; exact[q + 2] = values[q + 2] }
        }
      })
      const error = new Float32Array(size).fill(Infinity)
      const mx0 = Math.max(0, Math.ceil(1 - motion.dx + reach)), mx1 = Math.min(width - 1, Math.floor(width - 3 - motion.dx - reach))
      const my0 = Math.max(0, Math.ceil(1 - motion.dy + reach)), my1 = Math.min(height - 1, Math.floor(height - 3 - motion.dy - reach))
      for (let y = my0; y <= my1; y++) for (let x = mx0; x <= mx1; x++) {
        const p = y * width + x, q = p * 3
        let e = 0
        for (let c = 0; c < 3; c++) {
          const v = a.data[q + c], d = v < lo[q + c] ? lo[q + c] - v : v > hi[q + c] ? v - hi[q + c] : 0
          if (d > e) e = d
        }
        error[p] = e
        inside[p] |= 1 << k
      }
      errors.push(error)
    }
  }
  const gradient = gradientMagnitude(pixelLuma(a), width, height)
  const m = motions[0], x0 = Math.max(0, Math.ceil(1 - m.dx + reach)), x1 = Math.min(width - 1, Math.floor(width - 3 - m.dx - reach))
  const y0 = Math.max(0, Math.ceil(1 - m.dy + reach)), y1 = Math.min(height - 1, Math.floor(height - 3 - m.dy - reach))
  const noise = options.noise ?? flatNoise(a, exact, gradient, x0, x1, y0, y1)
  const base = Math.max(minimumThreshold, noiseFactor * (Number.isFinite(noise) ? noise : 1)), bits = new Uint8Array(size)
  for (let p = 0; p < size; p++) {
    const limit = base + slope * gradient[p]
    for (let k = 0; k < errors.length; k++) if (errors[k][p] <= limit) bits[p] |= 1 << k
  }
  return { bits, inside, noise }
}

/**
 * Test every pixel of A against B displaced by `d`. Await initOpenCV first. The interval test accepts any
 * value between the minimum and maximum of B sampled within `reach` pixels, so a different resampling
 * phase of the same drawing is explained while a redrawn line, moved by a pixel or more, is not.
 */
export function measurePairChange(a: PixelFrame, b: PixelFrame, d: Translation, options: PairChangeOptions = {}): PairChange {
  checkPixelFrame(a); checkPixelFrame(b)
  if (a.width !== b.width || a.height !== b.height) throw new RangeError('Pair frames must have the same size')
  const reach = options.reach ?? .5, noiseFactor = options.noiseFactor ?? 4, minimumThreshold = options.minimumThreshold ?? 2.5
  const slope = options.gradientSlope ?? .1, inkDelta = options.inkDelta ?? 8, lineDelta = options.lineDelta ?? 2, minimumNeighbors = options.minimumNeighbors ?? 3
  if (!(reach >= 0 && reach <= 2) || !(noiseFactor > 0) || !(minimumThreshold >= 0) || !(slope >= 0) || !(inkDelta >= 0) || !(lineDelta >= 0)
    || !Number.isInteger(minimumNeighbors) || minimumNeighbors < 1 || minimumNeighbors > 9) throw new RangeError('Invalid pair change options')
  const { width, height } = a, size = width * height
  const x0 = Math.max(0, Math.ceil(1 - d.dx + reach)), x1 = Math.min(width - 1, Math.floor(width - 3 - d.dx - reach))
  const y0 = Math.max(0, Math.ceil(1 - d.dy + reach)), y1 = Math.min(height - 1, Math.floor(height - 3 - d.dy - reach))
  const best = new Float32Array(size).fill(Infinity), camera = new Float32Array(size).fill(Infinity)
  let exact: Float32Array | undefined
  {
    using source = matFromArray(height, width, CV_32FC3, b.data)
    for (const [k, motion] of [d, ...(options.otherMotions ?? [])].entries()) {
      const { lo, hi } = intervalBounds(source, width, height, motion, reach, values => { if (k === 0 && !exact) exact = values.slice() })
      const mx0 = Math.ceil(1 - motion.dx + reach), mx1 = Math.floor(width - 3 - motion.dx - reach)
      const my0 = Math.ceil(1 - motion.dy + reach), my1 = Math.floor(height - 3 - motion.dy - reach)
      for (let y = Math.max(y0, my0); y <= Math.min(y1, my1); y++) for (let x = Math.max(x0, mx0); x <= Math.min(x1, mx1); x++) {
        const p = y * width + x, q = p * 3
        let error = 0
        for (let c = 0; c < 3; c++) {
          const v = a.data[q + c], e = v < lo[q + c] ? lo[q + c] - v : v > hi[q + c] ? v - hi[q + c] : 0
          if (e > error) error = e
        }
        if (error < best[p]) best[p] = error
        if (k === 0) camera[p] = error
      }
    }
  }
  const lumaA = pixelLuma(a), gradient = gradientMagnitude(lumaA, width, height)
  const lumaB = pixelLuma({ width, height, data: exact! })
  const meanA = boxMean(lumaA, width, height), meanB = boxMean(lumaB, width, height)
  const noise = flatNoise(a, exact!, gradient, x0, x1, y0, y1)
  const base = Math.max(minimumThreshold, noiseFactor * (Number.isFinite(noise) ? noise : 1))
  const raw = new Uint8Array(size), flags = new Uint8Array(size)
  let observed = 0
  for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
    const p = y * width + x
    const limit = base + slope * gradient[p]
    flags[p] = OBSERVED | (camera[p] > limit && best[p] <= limit ? OTHER_LAYER : 0); observed++
    raw[p] = Number(best[p] > limit)
  }
  // Another rigid layer sliding over this one covers pixels: then B at x shows that layer's content,
  // which A holds at x minus the layer's step. Such a pixel has no counterpart but was not redrawn.
  let occluded: Uint8Array | undefined
  if (options.otherMotions?.length) {
    occluded = new Uint8Array(size)
    using sourceA = matFromArray(height, width, CV_32FC3, a.data)
    for (const motion of options.otherMotions) {
      const { lo, hi } = intervalBounds(sourceA, width, height, { dx: d.dx - motion.dx, dy: d.dy - motion.dy }, reach)
      // Compare B at the camera-displaced position of x with A at that position minus the other step.
      for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
        const p = y * width + x
        if (!raw[p]) continue
        const q = p * 3
        let error = 0
        for (let c = 0; c < 3; c++) {
          const v = exact![q + c], e = v < lo[q + c] ? lo[q + c] - v : v > hi[q + c] ? v - hi[q + c] : 0
          if (e > error) error = e
        }
        if (error <= base + slope * gradient[p]) occluded[p] = 255
      }
    }
    // The antialiased rim of a sliding layer mixes both layers, so neither explains it: two pixels around
    // covered pixels and, unless the rim is known, the other layer's own count as occlusion too.
    if (!options.rim) for (let p = 0; p < size; p++) if (flags[p] & OTHER_LAYER) occluded[p] = 255
    using source = matFromArray(height, width, CV_8UC1, occluded), grown = new Mat(), kernel = getStructuringElement(MORPH_RECT, { width: 5, height: 5 })
    dilate(source, grown, kernel)
    occluded = grown.data.slice()
    if (options.rim) for (let p = 0; p < size; p++) if (options.rim[p]) occluded[p] = 255
  }
  // A line that boiled is the same structure within two pixels: a 5x5 luma patch of A found in B at a
  // small offset. Flat patches match anything, so they never count as boiled.
  const boilTolerance = Math.max(3, 1.5 * (Number.isFinite(noise) ? noise : 1))
  const boiled = (x: number, y: number) => {
    if (x < 4 || y < 4 || x >= width - 4 || y >= height - 4) return false
    let mean = 0, square = 0
    for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) { const v = lumaA[(y + dy) * width + x + dx]; mean += v; square += v * v }
    mean /= 25
    if (square / 25 - mean * mean < 100) return false
    for (let oy = -2; oy <= 2; oy++) for (let ox = -2; ox <= 2; ox++) {
      if (!ox && !oy) continue
      let error = 0
      for (let dy = -2; dy <= 2 && error <= boilTolerance * 25; dy++) for (let dx = -2; dx <= 2; dx++) error += Math.abs(lumaA[(y + dy) * width + x + dx] - lumaB[(y + dy + oy) * width + x + dx + ox])
      if (error <= boilTolerance * 25) return true
    }
    return false
  }
  let changed = 0
  for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
    const p = y * width + x
    if (!raw[p]) continue
    if (occluded?.[p]) { flags[p] |= OCCLUDED; continue }
    let neighbors = 0
    for (let yy = Math.max(0, y - 1); yy <= Math.min(height - 1, y + 1); yy++) for (let xx = Math.max(0, x - 1); xx <= Math.min(width - 1, x + 1); xx++) neighbors += raw[yy * width + xx]
    if (neighbors < minimumNeighbors) continue
    const difference = lumaA[p] - lumaB[p]
    const here = difference < -inkDelta && lumaA[p] < meanA[p] - lineDelta, there = difference > inkDelta && lumaB[p] < meanB[p] - lineDelta
    // Only inked changes are ever asked whether they boiled.
    if ((here || there) && boiled(x, y)) flags[p] |= NEAR
    flags[p] |= CHANGED | (here ? INK_HERE : there ? INK_THERE : 0)
    changed++
  }
  const round = (plane: Float32Array) => Uint8Array.from(plane, v => Math.max(0, Math.min(255, Math.round(v))))
  return { width, height, flags, noise, changed, observed, here: round(lumaA), there: round(lumaB) }
}
