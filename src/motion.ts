import {
  COLOR_BGR2GRAY, CV_8UC1, CV_8UC3, CV_32FC2, GaussianBlur, Mat, MORPH_RECT, RANSAC,
  TERM_CRITERIA_COUNT, TERM_CRITERIA_EPS, calcOpticalFlowPyrLK, cvtColor,
  erode, estimateAffinePartial2D, getStructuringElement, goodFeaturesToTrack, matFromArray,
} from '@banou/opencv-wasm'
import type { AnalysisFrame, FrameMotion } from './types.ts'

type Track = { x: number; y: number; dx: number; dy: number; tile: number; error: number }
const columns = 8
const rows = 5

/** An unregistered frame must not enter the shared plate coordinate system. */
export class MotionEstimationError extends Error {
  constructor(readonly frameIndex: number, readonly estimate: FrameMotion) {
    super(`Cannot register frame ${frameIndex}: insufficient translation evidence, a scene cut, or unsupported rotation/scale`)
    this.name = 'MotionEstimationError'
  }
}

function validate(frame: AnalysisFrame): void {
  if (!Number.isInteger(frame.width) || !Number.isInteger(frame.height)
    || frame.width < 32 || frame.height < 32
    || frame.data.length !== frame.width * frame.height * 3) {
    throw new RangeError('Motion analysis requires BGR frames at least 32 by 32 pixels')
  }
}

function gray(frame: AnalysisFrame): Mat {
  const bgr = matFromArray(frame.height, frame.width, CV_8UC3, frame.data)
  const plain = new Mat()
  const result = new Mat()
  try {
    cvtColor(bgr, plain, COLOR_BGR2GRAY)
    GaussianBlur(plain, result, { width: 5, height: 5 }, 0.9)
    return result
  } catch (error) {
    result.delete()
    throw error
  } finally {
    plain.delete()
    bgr.delete()
  }
}

function median(values: number[]): number {
  values.sort((a, b) => a - b)
  const middle = Math.floor(values.length / 2)
  return values.length % 2 ? values[middle] : (values[middle - 1] + values[middle]) / 2
}

function spatialWeight(tracks: Track[]): number {
  const counts = new Uint16Array(columns * rows)
  for (const track of tracks) counts[track.tile]++
  return counts.reduce((sum, count) => sum + Math.min(count, 4), 0)
}

function consensus(tracks: Track[]): Track[] {
  let best: Track[] = []
  let bestWeight = 0
  const tried = new Set<string>()
  for (const seed of tracks) {
    const key = `${Math.round(seed.dx * 4)},${Math.round(seed.dy * 4)}`
    if (tried.has(key)) continue
    tried.add(key)
    const agree = tracks.filter(track => Math.hypot(track.dx - seed.dx, track.dy - seed.dy) <= 0.8)
    const weight = spatialWeight(agree)
    if (weight > bestWeight || (weight === bestWeight && agree.length > best.length)) {
      best = agree
      bestWeight = weight
    }
  }
  for (let iteration = 0; iteration < 3 && best.length; iteration++) {
    const x = median(best.map(track => track.dx))
    const y = median(best.map(track => track.dy))
    best = tracks.filter(track => Math.hypot(track.dx - x, track.dy - y) <= 0.8)
  }
  return best
}

function unsupportedSimilarity(tracks: Track[], width: number, height: number): boolean {
  const before = matFromArray(tracks.length, 1, CV_32FC2, tracks.flatMap(t => [t.x, t.y]))
  const after = matFromArray(tracks.length, 1, CV_32FC2, tracks.flatMap(t => [t.x + t.dx, t.y + t.dy]))
  const inliers = new Mat()
  let transform: Mat | undefined
  try {
    transform = estimateAffinePartial2D(before, after, inliers, RANSAC, 0.8, 2000, 0.99, 10)
    if (transform.empty()) return true
    const a = transform.data64F[0]
    const b = transform.data64F[3]
    // A translation cannot model a similarity transform that moves the outer image
    // by more than a pixel. This is a refusal diagnostic, not an affine output.
    return Math.hypot(a - 1, b) * Math.hypot(width, height) / 2 > 1
  } finally {
    transform?.delete()
    inliers.delete()
    after.delete()
    before.delete()
  }
}

function estimateGrayPair(previous: Mat, next: Mat, width: number, height: number, previousMask?: Uint8Array): FrameMotion {
  const corners = new Mat()
  const mask = new Mat()
  const forward = new Mat()
  const backward = new Mat()
  const status = new Mat()
  const reverseStatus = new Mat()
  const error = new Mat()
  const reverseError = new Mat()
  let points: Mat | undefined
  let detected = 0
  let minX = 0
  let minY = 0
  let spanWidth = width
  let spanHeight = height
  const refused = (inliers = 0, error = Number.POSITIVE_INFINITY): FrameMotion => ({
    x: Number.NaN, y: Number.NaN, inliers, tracked: detected, error, accepted: false,
  })
  try {
    if (previousMask) {
      minX = width
      minY = height
      let maxX = -1
      let maxY = -1
      for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
        if (!previousMask[y * width + x]) continue
        minX = Math.min(minX, x)
        minY = Math.min(minY, y)
        maxX = Math.max(maxX, x)
        maxY = Math.max(maxY, y)
      }
      if (maxX < minX) return refused()
      spanWidth = maxX - minX + 1
      spanHeight = maxY - minY + 1
      const inputMask = matFromArray(height, width, CV_8UC1, previousMask)
      const kernel = getStructuringElement(MORPH_RECT, { width: 25, height: 25 })
      try {
        // Keep the full-resolution LK patch and analysis-blur footprint inside
        // the supplied layer evidence. Thin or tiny regions must refuse.
        erode(inputMask, mask, kernel)
      } finally {
        kernel.delete()
        inputMask.delete()
      }
    }
    const tileFor = (x: number, y: number) => Math.floor((y - minY) * rows / spanHeight) * columns
      + Math.floor((x - minX) * columns / spanWidth)
    goodFeaturesToTrack(previous, corners, 1400, 0.01, 5, mask, 5)
    const counts = new Uint16Array(columns * rows)
    const selected: number[] = []
    const coordinates = corners.data32F
    for (let i = 0; i < coordinates.length; i += 2) {
      const x = coordinates[i]
      const y = coordinates[i + 1]
      if (x < 8 || x >= width - 8 || y < 8 || y >= height - 8) continue
      const tile = tileFor(x, y)
      if (counts[tile] >= 25) continue
      counts[tile]++
      selected.push(x, y)
    }
    detected = selected.length / 2
    if (detected < 16) return refused()
    points = matFromArray(detected, 1, CV_32FC2, selected)
    const criteria = { type: TERM_CRITERIA_COUNT | TERM_CRITERIA_EPS, maxCount: 40, epsilon: 0.001 }
    calcOpticalFlowPyrLK(previous, next, points, forward, status, error, { width: 21, height: 21 }, 3, criteria)
    calcOpticalFlowPyrLK(next, previous, forward, backward, reverseStatus, reverseError, { width: 21, height: 21 }, 3, criteria)
    const tracks: Track[] = []
    for (let i = 0; i < detected; i++) {
      if (!status.data[i] || !reverseStatus.data[i]) continue
      const x = selected[i * 2]
      const y = selected[i * 2 + 1]
      const nx = forward.data32F[i * 2]
      const ny = forward.data32F[i * 2 + 1]
      const backError = Math.hypot(backward.data32F[i * 2] - x, backward.data32F[i * 2 + 1] - y)
      if (![nx, ny, backError, error.data32F[i]].every(Number.isFinite)
        || backError > 0.6 || error.data32F[i] > 18
        || nx < 8 || nx >= width - 8 || ny < 8 || ny >= height - 8) continue
      tracks.push({ x, y, dx: nx - x, dy: ny - y,
        tile: tileFor(x, y),
        error: error.data32F[i] })
    }
    if (tracks.length < 16 || tracks.length < detected * 0.3) return refused()
    const inliers = consensus(tracks)
    if (inliers.length < 16 || inliers.length < tracks.length * 0.45
      || spatialWeight(inliers) < spatialWeight(tracks) * 0.55
      || new Set(inliers.map(track => track.tile)).size < 6) return refused(inliers.length)
    const spanX = Math.max(...inliers.map(t => t.x)) - Math.min(...inliers.map(t => t.x))
    const spanY = Math.max(...inliers.map(t => t.y)) - Math.min(...inliers.map(t => t.y))
    if (spanX < spanWidth * 0.35 || spanY < spanHeight * 0.25) return refused(inliers.length)
    const dx = median(inliers.map(track => track.dx))
    const dy = median(inliers.map(track => track.dy))
    const residual = median(inliers.map(track => Math.hypot(track.dx - dx, track.dy - dy)))
    if (residual > 0.35 || unsupportedSimilarity(tracks, spanWidth, spanHeight)) return refused(inliers.length, residual)
    return { x: -dx, y: -dy, inliers: inliers.length, tracked: detected, error: residual, accepted: true }
  } finally {
    points?.delete()
    for (const matrix of [corners, mask, forward, backward, status, reverseStatus, error, reverseError]) matrix.delete()
  }
}

/** Dominant translation in analysis pixels, mapping next into previous. Await initOpenCV first. */
export function estimatePairMotion(previous: AnalysisFrame, next: AnalysisFrame): FrameMotion {
  validate(previous)
  validate(next)
  if (previous.width !== next.width || previous.height !== next.height) throw new RangeError('Motion frame sizes differ')
  const a = gray(previous)
  let b: Mat | undefined
  try {
    b = gray(next)
    return estimateGrayPair(a, b, previous.width, previous.height)
  } finally {
    b?.delete()
    a.delete()
  }
}

/**
 * Track a sufficiently textured, thick layer core rather than its surrounding
 * background. The mask belongs to previous; next may have changed artwork.
 * Refusal is normal and must not be confused with verified zero relative motion.
 */
export function estimateMaskedPairMotion(previous: AnalysisFrame, next: AnalysisFrame, previousMask: Uint8Array): FrameMotion {
  validate(previous)
  validate(next)
  if (previous.width !== next.width || previous.height !== next.height) throw new RangeError('Motion frame sizes differ')
  if (previousMask.length !== previous.width * previous.height) throw new RangeError('Motion mask size differs')
  const a = gray(previous)
  let b: Mat | undefined
  try {
    b = gray(next)
    return estimateGrayPair(a, b, previous.width, previous.height, previousMask)
  } finally {
    b?.delete()
    a.delete()
  }
}

/** Register a single translation-only shot. Refuse broken links rather than invent placements. */
export function estimateMotion(frames: AnalysisFrame[], progress?: (index: number, motion: FrameMotion) => void): FrameMotion[] {
  if (!frames.length) throw new RangeError('Motion analysis requires at least one frame')
  for (const frame of frames) {
    validate(frame)
    if (frame.width !== frames[0].width || frame.height !== frames[0].height) throw new RangeError('Motion frame sizes differ')
  }
  const result: FrameMotion[] = [{ x: 0, y: 0, inliers: 0, tracked: 0, error: 0, accepted: true }]
  progress?.(0, result[0])
  let previous = gray(frames[0])
  try {
    for (let i = 1; i < frames.length; i++) {
      const next = gray(frames[i])
      let pair: FrameMotion
      try {
        pair = estimateGrayPair(previous, next, frames[i].width, frames[i].height)
      } catch (error) {
        next.delete()
        throw error
      }
      previous.delete()
      previous = next
      if (!pair.accepted) throw new MotionEstimationError(i, pair)
      const motion = { ...pair, x: result[i - 1].x + pair.x, y: result[i - 1].y + pair.y }
      result.push(motion)
      progress?.(i, motion)
    }
    return result
  } finally {
    previous.delete()
  }
}
