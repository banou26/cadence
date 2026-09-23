import {
  CV_8UC1, CV_8UC3, GC_BGD, GC_FGD, GC_INIT_WITH_MASK,
  GC_PR_FGD, Mat, exceptionFromPtr, grabCut, matFromArray,
} from '@banou/opencv-wasm'
import type { Box, FrameMotion, LayerRegion, SceneAnalysis, SourceFrame } from './types.ts'

/** A visible source crop. RGB stays exact; alpha is an inferred binary silhouette. */
export type Cutout = { box: Box; rgba: Uint16Array; pixels: number; method: string }

/** Tight half-open bounds of a nonempty mask, or null when no pixel is present. */
export const maskBounds = (mask: Uint8Array, width: number, height: number): Box | null => {
  if (mask.length !== width * height) throw new Error('Mask dimensions differ')
  let left = width, top = height, right = -1, bottom = -1
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    if (!mask[y * width + x]) continue
    left = Math.min(left, x); top = Math.min(top, y)
    right = Math.max(right, x); bottom = Math.max(bottom, y)
  }
  return right < left ? null : [left, top, right - left + 1, bottom - top + 1]
}

/** Source-only bounded GrabCut hypothesis using scene-level residual seeds.
 * Never fills RGB, modifies the background, or treats unknown background as black.
 * Co-moving scenery and unchanged character parts remain ambiguous.
 */
export const segmentLayer = (
  frame: SourceFrame, frameIndex: number, analysisWidth: number, analysisHeight: number,
  motion: FrameMotion, scene: SceneAnalysis, region: LayerRegion,
): Cutout | null => {
  const sx = frame.width / analysisWidth, sy = frame.height / analysisHeight
  const [rx, ry, rw, rh] = region.box
  const mx = Math.round(motion.x), my = Math.round(motion.y)
  const left = Math.max(0, Math.floor((rx + scene.origin[0] - mx) * sx) - 4)
  const top = Math.max(0, Math.floor((ry + scene.origin[1] - my) * sy) - 4)
  const right = Math.min(frame.width, Math.ceil((rx + rw + scene.origin[0] - mx) * sx) + 4)
  const bottom = Math.min(frame.height, Math.ceil((ry + rh + scene.origin[1] - my) * sy) + 4)
  const width = right - left, height = bottom - top
  if (width <= 0 || height <= 0) return null
  const labels = new Uint8Array(width * height)
  const rgb8 = new Uint8Array(width * height * 3)
  let foreground = 0, background = 0
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const p = y * width + x
    const ax = Math.max(0, Math.min(analysisWidth - 1, Math.floor((left + x) / sx)))
    const ay = Math.max(0, Math.min(analysisHeight - 1, Math.floor((top + y) / sy)))
    const wx = ax + mx - scene.origin[0]
    const wy = ay + my - scene.origin[1]
    const valid = wx >= 0 && wy >= 0 && wx < scene.width && wy < scene.height
    const world = wy * scene.width + wx
    const inside = valid && region.mask[world] !== 0
    const source = ((top + y) * frame.width + left + x) * 3
    for (let c = 0; c < 3; c++) rgb8[3 * p + c] = Math.round(frame.data[source + c] / 257)
    // A residual against the modal appearance can be newly exposed background.
    // Only compare against accepted clear-background evidence for hard seeds.
    let distance = 255
    if (inside && scene.support[world]) {
      for (let yy = Math.max(0, wy - 1); yy <= Math.min(scene.height - 1, wy + 1); yy++) {
        for (let xx = Math.max(0, wx - 1); xx <= Math.min(scene.width - 1, wx + 1); xx++) {
          const q = yy * scene.width + xx
          if (!scene.support[q]) continue
          let d = 0
          for (let c = 0; c < 3; c++) d = Math.max(d, Math.abs(rgb8[p * 3 + c] - scene.background[q * 3 + c]))
          distance = Math.min(distance, d)
        }
      }
    }
    labels[p] = !inside ? GC_BGD : !scene.support[world] ? GC_PR_FGD
      : distance <= scene.threshold ? GC_BGD : GC_FGD
    if (labels[p] === GC_FGD || labels[p] === GC_PR_FGD) foreground++
    if (labels[p] === GC_BGD) background++
  }
  if (foreground < 5 || background < 5) return null
  const method = 'source-grabcut-clear-background-seeds'
  {
    using input = matFromArray(height, width, CV_8UC3, rgb8)
    using mask = matFromArray(height, width, CV_8UC1, labels)
    // Empty models let OpenCV initialize its GMMs. Sized Mats contain garbage.
    using bgModel = new Mat()
    using fgModel = new Mat()
    try {
      grabCut(input, mask, { x: 0, y: 0, width, height }, bgModel, fgModel, 3, GC_INIT_WITH_MASK)
    } catch (error) {
      const reason = typeof error === 'number' ? exceptionFromPtr(error).msg : String(error)
      throw new Error(`Segmentation failed at frame ${frameIndex}, group ${region.id}: ${reason}`, { cause: error })
    }
    labels.set(mask.data)
  }
  const mask = Uint8Array.from(labels, value => value === GC_FGD || value === GC_PR_FGD ? 255 : 0)
  const bounds = maskBounds(mask, width, height)
  if (!bounds) return null
  const [bx, by, bw, bh] = bounds
  const rgba = new Uint16Array(bw * bh * 4)
  let pixels = 0
  for (let y = 0; y < bh; y++) for (let x = 0; x < bw; x++) {
    const destination = (y * bw + x) * 4
    const source = ((top + by + y) * frame.width + left + bx + x) * 3
    for (let c = 0; c < 3; c++) rgba[destination + c] = frame.data[source + c]
    if (mask[(by + y) * width + bx + x]) { rgba[destination + 3] = 65535; pixels++ }
  }
  return { box: [left + bx, top + by, bw, bh], rgba, pixels, method }
}
