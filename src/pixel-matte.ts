import { CV_8UC1, DIST_L2, DIST_LABEL_PIXEL, Mat, distanceTransformWithLabels, matFromArray } from '@banou/opencv-wasm'
import type { PixelFrame } from './pixel-frame.ts'

export type MatteOptions = {
  /** Silhouette pixels this close to the edge are unmixed; deeper ones keep alpha 1. */
  inner?: number
  /** Pixels this far outside the silhouette may carry a fringe of the drawing. */
  outer?: number
  /** The foreground color comes from the nearest silhouette pixel at least this deep. */
  depth?: number
  /** Below this distance between foreground and plate colors (codes) alpha is not identifiable. */
  minimumContrast?: number
  /**
   * Where the foreground color comes from: the nearest pixel `depth` inside ('nearest'), or, among the
   * silhouette's pixels at least `depth` inside and within `reach`, the one whose color line through the
   * plate passes closest to the pixel ('fitting'). On a drawing's outline the nearest deep pixel is its
   * fill, so 'nearest' unmixes the line's edge against the wrong color. 'fitting' takes `depth` 2 by
   * default: a 2 px line's pure ink lies 1.5 to 2 px in, and at 1 px the edge pixels pick themselves.
   */
  foreground?: 'nearest' | 'fitting'
  reach?: number
}

/**
 * Straight-alpha layer pixels. Near the edge, `frame = alpha * color + (1 - alpha) * plate` is solved
 * for alpha along the foreground-to-plate color line, with the foreground color taken from a pixel
 * `depth` inside the silhouette (the nearest, or the best fitting nearby: `foreground`), then the color
 * is unmixed. Where the plate is unknown or the two
 * colors are too close to tell apart, silhouette pixels keep alpha 1 and their source color. Compositing
 * the result over the plate reproduces the frame wherever the plate is known.
 */
export type LayerMatte = { width: number; height: number; alpha: Float32Array; color: Float32Array; unmixed: number }

export function matteLayer(pixels: PixelFrame, mask: Uint8Array, plate: { data: Float32Array; known: Uint8Array }, options: MatteOptions = {}): LayerMatte {
  const inner = options.inner ?? 2, outer = options.outer ?? 1, depth = options.depth ?? (options.foreground === 'fitting' ? 2 : 2.5), minimumContrast = options.minimumContrast ?? 12
  const { width, height } = pixels, size = width * height, v = pixels.data, b = plate.data
  // Distance inside the silhouette, and the nearest deep interior pixel for every pixel.
  using inside = matFromArray(height, width, CV_8UC1, mask.map(m => m ? 255 : 0)), depthMap = new Mat(), none = new Mat()
  distanceTransformWithLabels(inside, depthMap, none, DIST_L2, 3, DIST_LABEL_PIXEL)
  const interior = depthMap.data32F.slice()
  const core = new Uint8Array(size)
  for (let p = 0; p < size; p++) core[p] = interior[p] >= depth ? 0 : 255
  using notCore = matFromArray(height, width, CV_8UC1, core), toCore = new Mat(), labels = new Mat()
  distanceTransformWithLabels(notCore, toCore, labels, DIST_L2, 3, DIST_LABEL_PIXEL)
  using outside = matFromArray(height, width, CV_8UC1, mask.map(m => m ? 0 : 255)), exterior = new Mat(), unused = new Mat()
  distanceTransformWithLabels(outside, exterior, unused, DIST_L2, 3, DIST_LABEL_PIXEL)
  const outsideDistance = exterior.data32F, label = labels.data32S, coreDistance = toCore.data32F
  let labelCount = 0
  for (let p = 0; p < size; p++) if (label[p] > labelCount) labelCount = label[p]
  const source = new Int32Array(labelCount + 1).fill(-1)
  for (let p = 0; p < size; p++) if (!core[p]) source[label[p]] = p
  const alpha = new Float32Array(size), color = new Float32Array(size * 3), fitting = options.foreground === 'fitting', reach = options.reach ?? 3.5, span = Math.ceil(reach)
  // The candidate whose color line through the plate passes closest to the pixel; nearer wins a tie.
  const fittingForeground = (p: number, fallback: number) => {
    const x = p % width, y = (p - x) / width, q = p * 3
    let best = fallback, score = Infinity
    for (let dy = -span; dy <= span; dy++) for (let dx = -span; dx <= span; dx++) {
      const cx = x + dx, cy = y + dy, distance = Math.hypot(dx, dy)
      if (distance > reach || cx < 0 || cy < 0 || cx >= width || cy >= height) continue
      const f = cy * width + cx
      if (!mask[f] || interior[f] < depth) continue
      let dot = 0, norm = 0
      for (let c = 0; c < 3; c++) { const d = v[f * 3 + c] - b[q + c]; dot += (v[q + c] - b[q + c]) * d; norm += d * d }
      if (norm < minimumContrast ** 2) continue
      const a = Math.min(1, Math.max(0, dot / norm))
      let miss = 0
      for (let c = 0; c < 3; c++) miss += (v[q + c] - b[q + c] - a * (v[f * 3 + c] - b[q + c])) ** 2
      if (miss + distance < score) { score = miss + distance; best = f }
    }
    return best
  }
  let unmixed = 0
  for (let p = 0; p < size; p++) {
    const q = p * 3, inMask = mask[p] === 1
    if (inMask) { alpha[p] = 1; color[q] = v[q]; color[q + 1] = v[q + 1]; color[q + 2] = v[q + 2] }
    const band = inMask ? interior[p] <= inner : outsideDistance[p] <= outer
    if (!band || !plate.known[p]) continue
    let f = source[label[p]]
    if (f < 0 || coreDistance[p] > inner + outer + depth + 2) continue
    if (fitting) f = fittingForeground(p, f)
    const fq = f * 3
    let dot = 0, norm = 0
    for (let c = 0; c < 3; c++) { const d = v[fq + c] - b[q + c]; dot += (v[q + c] - b[q + c]) * d; norm += d * d }
    if (norm < minimumContrast ** 2) continue
    const a = Math.min(1, Math.max(0, dot / norm))
    alpha[p] = a
    for (let c = 0; c < 3; c++) color[q + c] = a > .02 ? Math.min(255, Math.max(0, (v[q + c] - (1 - a) * b[q + c]) / a)) : v[fq + c]
    unmixed++
  }
  return { width, height, alpha, color, unmixed }
}
