import {
  BORDER_CONSTANT, BORDER_REPLICATE, CV_32FC3, CV_64FC1, CV_8UC1, INTER_CUBIC, INTER_NEAREST, MORPH_ELLIPSE, WARP_INVERSE_MAP,
  Mat, dilate, getStructuringElement, matFromArray, warpAffine,
} from '@banou/opencv-wasm'
import { frameOffset, type CameraPath, type WorldAtlas } from './pixel-drawings.ts'
import type { PixelFrame } from './pixel-frame.ts'

/** Running sums over world-atlas pixels. */
export type PlateStatistics = { atlas: WorldAtlas; sum: Float32Array; square: Float32Array; count: Uint16Array }

/**
 * Background in world coordinates: the trimmed mean of every observation outside the drawings. Count 0
 * means never observed. Artwork that never changes is part of it by construction.
 */
export type LayerPlate = { atlas: WorldAtlas; data: Float32Array; count: Uint16Array }

export function plateStatistics(atlas: WorldAtlas): PlateStatistics {
  const size = atlas.width * atlas.height
  return { atlas, sum: new Float32Array(size * 3), square: new Float32Array(size * 3), count: new Uint16Array(size) }
}

/** Frame samples on the atlas grid of its window, plus a per-pixel usable flag. */
function frameSamples(camera: CameraPath, atlas: WorldAtlas, frame: number, pixels: PixelFrame, exclude: Uint8Array | undefined, margin: number) {
  const { width, height } = pixels, position = camera.positions[frame], offset = frameOffset(camera, atlas, frame)
  const fx = position.dx - Math.round(position.dx), fy = position.dy - Math.round(position.dy)
  using source = matFromArray(height, width, CV_32FC3, pixels.data), transform = matFromArray(2, 3, CV_64FC1, [1, 0, fx, 0, 1, fy]), warped = new Mat()
  warpAffine(source, warped, transform, { width, height }, INTER_CUBIC | WARP_INVERSE_MAP, BORDER_REPLICATE)
  const usable = new Uint8Array(width * height)
  let grown: Uint8Array | undefined
  if (exclude) {
    using mask = matFromArray(height, width, CV_8UC1, exclude), kernel = getStructuringElement(MORPH_ELLIPSE, { width: margin * 2 + 1, height: margin * 2 + 1 }), out = new Mat()
    dilate(mask, out, kernel)
    grown = out.data.slice()
  }
  for (let y = 3; y < height - 3; y++) for (let x = 3; x < width - 3; x++) usable[y * width + x] = Number(!grown || !grown[y * width + x])
  return { offset, data: warped.data32F.slice(), usable }
}

/** Add one frame outside `exclude` (grown by `margin` pixels). With `reference`, only samples near it count. */
export function addPlateSamples(statistics: PlateStatistics, camera: CameraPath, frame: number, pixels: PixelFrame,
  exclude?: Uint8Array, margin = 3, reference?: { mean: Float32Array; tolerance: Float32Array }): void {
  const { atlas, sum, square, count } = statistics, { width, height } = pixels
  const { offset, data, usable } = frameSamples(camera, atlas, frame, pixels, exclude, margin)
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const p = y * width + x
    if (!usable[p]) continue
    const a = (y + offset.y) * atlas.width + x + offset.x, q = p * 3
    if (reference) {
      const t = reference.tolerance[a]
      if (!(t >= 0) || Math.abs(data[q] - reference.mean[a * 3]) > t || Math.abs(data[q + 1] - reference.mean[a * 3 + 1]) > t || Math.abs(data[q + 2] - reference.mean[a * 3 + 2]) > t) continue
    }
    for (let c = 0; c < 3; c++) { sum[a * 3 + c] += data[q + c]; square[a * 3 + c] += data[q + c] ** 2 }
    if (count[a] < 65535) count[a]++
  }
}

/** Mean, plus a per-pixel tolerance for the trimmed pass: three spreads, never under `floor` codes. */
export function plateReference(statistics: PlateStatistics, floor = 4): { mean: Float32Array; tolerance: Float32Array } {
  const { sum, square, count } = statistics, mean = new Float32Array(sum.length), tolerance = new Float32Array(count.length).fill(-1)
  for (let a = 0; a < count.length; a++) {
    const n = count[a]
    if (!n) continue
    let spread = 0
    for (let c = 0; c < 3; c++) {
      const m = sum[a * 3 + c] / n
      mean[a * 3 + c] = m
      spread = Math.max(spread, Math.sqrt(Math.max(0, square[a * 3 + c] / n - m * m)))
    }
    tolerance[a] = Math.max(floor, 3 * spread)
  }
  return { mean, tolerance }
}

export function finishPlate(statistics: PlateStatistics): LayerPlate {
  const { atlas, sum, count } = statistics, data = new Float32Array(sum.length)
  for (let a = 0; a < count.length; a++) if (count[a]) for (let c = 0; c < 3; c++) data[a * 3 + c] = sum[a * 3 + c] / count[a]
  return { atlas, data, count: count.slice() }
}

/**
 * The plate seen by one frame, resampled at its sub-pixel camera position. `known` is 1 only where every
 * interpolation tap was observed.
 */
export function renderPlate(plate: LayerPlate, camera: CameraPath, frame: number): { data: Float32Array; known: Uint8Array } {
  const { width, height } = camera, { atlas } = plate, position = camera.positions[frame]
  using source = matFromArray(atlas.height, atlas.width, CV_32FC3, plate.data), warped = new Mat()
  using transform = matFromArray(2, 3, CV_64FC1, [1, 0, -(position.dx + atlas.x), 0, 1, -(position.dy + atlas.y)])
  warpAffine(source, warped, transform, { width, height }, INTER_CUBIC | WARP_INVERSE_MAP, BORDER_REPLICATE)
  // Cubic taps reach two atlas pixels, so a frame pixel is known only when that neighborhood was observed.
  const unseen = new Uint8Array(plate.count.length)
  for (let a = 0; a < unseen.length; a++) unseen[a] = plate.count[a] ? 0 : 255
  using holes = matFromArray(atlas.height, atlas.width, CV_8UC1, unseen), grown = new Mat(), sampled = new Mat()
  using kernel = getStructuringElement(MORPH_ELLIPSE, { width: 5, height: 5 })
  dilate(holes, grown, kernel)
  warpAffine(grown, sampled, transform, { width, height }, INTER_NEAREST | WARP_INVERSE_MAP, BORDER_CONSTANT, [255, 255, 255, 255])
  const known = new Uint8Array(width * height), gap = sampled.data
  for (let p = 0; p < known.length; p++) known[p] = Number(gap[p] === 0)
  return { data: warped.data32F.slice(), known }
}

/** Largest per-channel difference to the rendered plate; NaN where the plate is unknown. */
export function plateResidual(plate: LayerPlate, camera: CameraPath, frame: number, pixels: PixelFrame): Float32Array {
  const { data, known } = renderPlate(plate, camera, frame), out = new Float32Array(known.length)
  for (let p = 0, q = 0; p < out.length; p++, q += 3) {
    out[p] = known[p] ? Math.max(Math.abs(pixels.data[q] - data[q]), Math.abs(pixels.data[q + 1] - data[q + 1]), Math.abs(pixels.data[q + 2] - data[q + 2])) : NaN
  }
  return out
}
