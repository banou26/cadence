import { CC_STAT_AREA, CV_32F, CV_8UC1, DIST_L2, Mat, connectedComponentsWithStats, distanceTransform, matFromArray } from '@banou/opencv-wasm'
import type { CameraPath } from './pixel-drawings.ts'
import type { PixelFrame } from './pixel-frame.ts'
import { packMask, unpackMask, type PixelFrameSource, type SceneSilhouettes, type StageProgress } from './pixel-layers.ts'
import { renderPlate, type LayerPlate } from './pixel-plate.ts'

export type CarveOptions = {
  /** Only pixels this close to the silhouette edge can be carved. */
  band?: number
  /** Largest per-channel difference to the plate that still counts as background. */
  tolerance?: number
  /** Extra tolerance per code of plate luma gradient, for the two resamplings of the same edge. */
  gradientSlope?: number
  /** Plate pixels need this many observations to be trusted. */
  minimumCount?: number
}

/**
 * Remove silhouette pixels the plate explains, from the outside in. A pixel within `band` of the edge
 * whose value matches a well-observed plate is background only when it connects to the exterior through
 * such pixels, so an interior fill that happens to match the scenery is never carved and the outline,
 * which does not match it, stops the carve.
 */
export function carveSilhouette(mask: Uint8Array, pixels: PixelFrame, plate: { data: Float32Array; known: Uint8Array }, options: CarveOptions = {}): { mask: Uint8Array; carved: number } {
  const band = options.band ?? 8, tolerance = options.tolerance ?? 6, slope = options.gradientSlope ?? .1
  const { width, height } = pixels, size = width * height, v = pixels.data, p3 = plate.data
  using source = matFromArray(height, width, CV_8UC1, mask.map(m => m ? 255 : 0)), distance = new Mat()
  distanceTransform(source, distance, DIST_L2, 3, CV_32F)
  const depth = distance.data32F, candidate = new Uint8Array(size)
  for (let y = 1; y < height - 1; y++) for (let x = 1; x < width - 1; x++) {
    const p = y * width + x
    if (!mask[p] || depth[p] > band || !plate.known[p]) continue
    const q = p * 3, luma = (i: number) => .0722 * p3[i * 3] + .7152 * p3[i * 3 + 1] + .2126 * p3[i * 3 + 2]
    const gradient = Math.hypot(luma(p + 1) - luma(p - 1), luma(p + width) - luma(p - width)) / 2
    const limit = tolerance + slope * gradient
    candidate[p] = Number(Math.abs(v[q] - p3[q]) <= limit && Math.abs(v[q + 1] - p3[q + 1]) <= limit && Math.abs(v[q + 2] - p3[q + 2]) <= limit)
  }
  const out = mask.slice(), queue = new Int32Array(size)
  let head = 0, tail = 0
  for (let p = 0; p < size; p++) {
    if (!candidate[p]) continue
    const x = p % width
    if ((x > 0 && !mask[p - 1]) || (x < width - 1 && !mask[p + 1]) || (p >= width && !mask[p - width]) || (p + width < size && !mask[p + width])) { queue[tail++] = p; candidate[p] = 0; out[p] = 0 }
  }
  while (head < tail) {
    const p = queue[head++], x = p % width
    for (const n of [x > 0 ? p - 1 : -1, x < width - 1 ? p + 1 : -1, p - width, p + width]) {
      if (n < 0 || n >= size || !candidate[n]) continue
      candidate[n] = 0; out[n] = 0; queue[tail++] = n
    }
  }
  return { mask: out, carved: tail }
}

/** Carve every frame's silhouettes against a plate built from them; the plate should be rebuilt afterwards. */
export async function refineSilhouettes(source: PixelFrameSource, camera: CameraPath, silhouettes: SceneSilhouettes, plate: LayerPlate,
  options: CarveOptions & { minimumArea?: number; progress?: StageProgress } = {}): Promise<SceneSilhouettes & { carved: number[] }> {
  const { progress, minimumArea: area, ...carve } = options, minimumCount = carve.minimumCount ?? 3, size = source.width * source.height
  const minimumArea = area ?? silhouettes.options.minimumArea ?? 800
  const trusted: LayerPlate = { ...plate, count: plate.count.map(n => n >= minimumCount ? n : 0) }
  const frames: SceneSilhouettes['frames'] = [], carved: number[] = []
  for (let frame = 0; frame < silhouettes.frames.length; frame++) {
    await progress?.(frame, silhouettes.frames.length)
    const before = silhouettes.frames[frame], rendered = renderPlate(trusted, camera, frame)
    const result = carveSilhouette(unpackMask(before.packed, size), await source.frame(frame), rendered, carve)
    // Carving can cut splinters off a silhouette; they go the way of any small component.
    using solid = matFromArray(source.height, source.width, CV_8UC1, result.mask), labels = new Mat(), stats = new Mat(), centroids = new Mat()
    const count = connectedComponentsWithStats(solid, labels, stats, centroids, 8), l = labels.data32S, keep = new Uint8Array(count)
    for (let label = 1; label < count; label++) keep[label] = Number(stats.data32S[label * stats.cols + CC_STAT_AREA] >= minimumArea)
    for (let p = 0; p < size; p++) if (result.mask[p] && !keep[l[p]]) result.mask[p] = 0
    const area = result.mask.reduce((sum, m) => sum + m, 0)
    frames.push({ packed: packMask(result.mask), area, components: before.components })
    carved.push(result.carved)
  }
  return { ...silhouettes, frames, carved }
}
