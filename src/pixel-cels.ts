import { BORDER_CONSTANT, BORDER_REPLICATE, CV_32FC4, CV_64FC1, INTER_CUBIC, Mat, WARP_INVERSE_MAP, matFromArray, warpAffine } from '@banou/opencv-wasm'
import type { CameraPath, WorldAtlas } from './pixel-drawings.ts'
import { frameLayerLabels, type LayerFrames } from './pixel-frames.ts'
import type { PixelFrameSource, SceneSilhouettes } from './pixel-layers.ts'
import { matteLayer } from './pixel-matte.ts'

/**
 * One held drawing as premultiplied color and straight alpha on a box of the world atlas: atlas pixel
 * (x + i, y + j) is entry j * width + i. Frames `first` to `last` show it; with the camera path, frame
 * pixel (fx, fy) shows atlas point (fx - dx - atlas.x, fy - dy - atlas.y).
 */
export type HeldCel = { layer: number; drawing: number; first: number; last: number; x: number; y: number; width: number; height: number; alpha: Float32Array; color: Float32Array }

/** What a frame shows behind the drawings: color and a known flag per pixel (a plate or scene render). */
export type Behind = (frame: number) => { data: Float32Array; known: Uint8Array }

/**
 * Assemble a held drawing from every frame of its hold: in each, the layer's pixels are matted against
 * what is behind them and resampled onto the world atlas at the frame's sub-pixel camera position; per
 * pixel the frames agreeing with the median alpha are averaged. A drawing entering the frame edge is
 * complete wherever most frames of its hold showed it whole, and its edge averages the sampling phases
 * of the hold. World-held drawings only: the camera carries it.
 */
export async function assembleCel(source: PixelFrameSource, camera: CameraPath, atlas: WorldAtlas, silhouettes: SceneSilhouettes, frames: LayerFrames,
  layer: number, drawing: number, behind: Behind, margin = 2): Promise<HeldCel> {
  const held = frames.layers[layer].drawings[drawing], [bx, by, bw, bh] = held.box, { width, height } = source, size = width * height
  const x = bx - margin, y = by - margin, w = bw + 2 * margin, h = bh + 2 * margin
  // Per frame of the hold, its premultiplied color and alpha on the box; NaN where the frame does not reach.
  const observed: Float32Array[] = []
  for (let f = held.first; f <= held.last; f++) {
    const pixels = await source.frame(f), own = Uint8Array.from(frameLayerLabels(silhouettes, frames, f), l => l === layer + 1 ? 1 : 0), matte = matteLayer(pixels, own, behind(f))
    const premultiplied = new Float32Array(size * 4)
    for (let p = 0; p < size; p++) { const a = matte.alpha[p]; premultiplied[p * 4 + 3] = a; for (let c = 0; c < 3; c++) premultiplied[p * 4 + c] = matte.color[p * 3 + c] * a }
    const position = camera.positions[f], ox = -Math.round(position.dx) - atlas.x, oy = -Math.round(position.dy) - atlas.y
    using image = matFromArray(height, width, CV_32FC4, premultiplied), warped = new Mat()
    using transform = matFromArray(2, 3, CV_64FC1, [1, 0, position.dx - Math.round(position.dx), 0, 1, position.dy - Math.round(position.dy)])
    warpAffine(image, warped, transform, { width, height }, INTER_CUBIC | WARP_INVERSE_MAP, BORDER_REPLICATE)
    const v = warped.data32F, box = new Float32Array(w * h * 4).fill(NaN)
    for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
      // Only pixels whose resampling stays clear of the frame edge.
      const sx = x + i - ox, sy = y + j - oy
      if (sx < 3 || sy < 3 || sx >= width - 3 || sy >= height - 3) continue
      const p = sy * width + sx, k = j * w + i
      box[k * 4 + 3] = Math.min(1, Math.max(0, v[p * 4 + 3]))
      for (let c = 0; c < 3; c++) box[k * 4 + c] = v[p * 4 + c]
    }
    observed.push(box)
  }
  // The frames agreeing with the median alpha, averaged: a frame whose silhouette touches the frame edge
  // is not filled there, and one frame's spill is outvoted.
  const alpha = new Float32Array(w * h), color = new Float32Array(w * h * 3), values: number[] = []
  for (let k = 0; k < w * h; k++) {
    values.length = 0
    for (const box of observed) if (box[k * 4 + 3] >= 0) values.push(box[k * 4 + 3])
    if (!values.length) continue
    values.sort((a, b) => a - b)
    const median = values[values.length >> 1]
    let n = 0
    for (const box of observed) {
      const a = box[k * 4 + 3]
      if (!(Math.abs(a - median) <= .25)) continue
      alpha[k] += a; for (let c = 0; c < 3; c++) color[k * 3 + c] += box[k * 4 + c]
      n++
    }
    alpha[k] /= n; for (let c = 0; c < 3; c++) color[k * 3 + c] /= n
  }
  return { layer, drawing, first: held.first, last: held.last, x, y, width: w, height: h, alpha, color }
}

/**
 * Composite held drawings over what is behind a frame, each resampled at the frame's camera position with
 * the same cubic kernel the plate renders with, in the order given. `layered` marks pixels a drawing reaches
 * with alpha over 1%.
 */
export function composeCels(behind: { data: Float32Array; known: Uint8Array }, camera: CameraPath, atlas: WorldAtlas, cels: HeldCel[], frame: number): { data: Float32Array; known: Uint8Array; layered: Uint8Array } {
  const { width, height } = camera, data = behind.data.slice(), known = behind.known.slice(), layered = new Uint8Array(width * height)
  const sx = camera.positions[frame].dx + atlas.x, sy = camera.positions[frame].dy + atlas.y
  for (const cel of cels) {
    const x0 = Math.max(0, Math.floor(cel.x + sx) - 2), x1 = Math.min(width, Math.ceil(cel.x + cel.width + sx) + 2)
    const y0 = Math.max(0, Math.floor(cel.y + sy) - 2), y1 = Math.min(height, Math.ceil(cel.y + cel.height + sy) + 2)
    if (x1 <= x0 || y1 <= y0) continue
    const rgba = new Float32Array(cel.width * cel.height * 4)
    for (let k = 0; k < cel.width * cel.height; k++) { rgba[k * 4 + 3] = cel.alpha[k]; for (let c = 0; c < 3; c++) rgba[k * 4 + c] = cel.color[k * 3 + c] }
    // Output pixel (x, y) of the window samples the cel at (x0 + x - sx - cel.x, y0 + y - sy - cel.y).
    using image = matFromArray(cel.height, cel.width, CV_32FC4, rgba), warped = new Mat()
    using transform = matFromArray(2, 3, CV_64FC1, [1, 0, x0 - sx - cel.x, 0, 1, y0 - sy - cel.y])
    warpAffine(image, warped, transform, { width: x1 - x0, height: y1 - y0 }, INTER_CUBIC | WARP_INVERSE_MAP, BORDER_CONSTANT, [0, 0, 0, 0])
    const w = warped.data32F, ww = x1 - x0
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
      const k = ((y - y0) * ww + x - x0) * 4, a = Math.min(1, Math.max(0, w[k + 3]))
      if (a < .01) continue
      const p = y * width + x
      layered[p] = 1
      for (let c = 0; c < 3; c++) data[p * 3 + c] = w[k + c] + (1 - a) * data[p * 3 + c]
      if (a > .99) known[p] = 1
    }
  }
  return { data, known, layered }
}

/** The drawings each frame shows, one per layer present, assembled once and reused. */
export async function assembleCels(source: PixelFrameSource, camera: CameraPath, atlas: WorldAtlas, silhouettes: SceneSilhouettes, frames: LayerFrames, behind: Behind): Promise<HeldCel[][]> {
  const out: HeldCel[][] = []
  for (const layer of frames.layers) {
    const cels: HeldCel[] = []
    for (let drawing = 0; drawing < layer.drawings.length; drawing++) cels.push(await assembleCel(source, camera, atlas, silhouettes, frames, layer.id, drawing, behind))
    out.push(cels)
  }
  return out
}
