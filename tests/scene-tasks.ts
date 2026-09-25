import { assembleCel, composeCels, solveCel, type HeldCel } from '../src/pixel-cels.ts'
import { ARRIVE, LEAVE, drawingInk, type CameraPath, type SilhouetteOptions } from '../src/pixel-drawings.ts'
import { pixelLuma } from '../src/pixel-frame.ts'
import { frameLayerLabels, type LayerFrames } from '../src/pixel-frames.ts'
import { unpackMask, type MeasuredEvidence, type PixelFrameSource, type SceneSilhouettes } from '../src/pixel-layers.ts'
import { matteLayer } from '../src/pixel-matte.ts'
import type { LayerPlate } from '../src/pixel-plate.ts'
import { renderCover, renderScene, type RigidLayer } from '../src/pixel-rigid.ts'
import type { PoolTask } from '../src/pixel-share.ts'

// The export work of tests/pixel-layers-scene.ts, one cel or one frame at a time, which the driver runs itself
// or hands to its pool's workers (they load this module, see `createPool`).

/** Everything the export reads, in one object a pool can share. */
export type SceneExport = {
  camera: CameraPath; evidence: MeasuredEvidence; silhouettes: SceneSilhouettes; layers: LayerFrames; plate: LayerPlate; rigid: RigidLayer[]
  silhouetteOptions: SilhouetteOptions; carved: number[]; grown: number[]; released: number[]; stilled?: number[]; solve: boolean; iterations?: number
}

let renders: { of?: SceneExport; frames: Map<number, ReturnType<typeof renderScene>> } = { frames: new Map() }

/** The final scene of `input` at a frame, rendered once per frame for as long as the same export is asked. */
export function sceneOf(input: SceneExport) {
  return (frame: number) => {
    if (renders.of !== input) renders = { of: input, frames: new Map() }
    let rendered = renders.frames.get(frame)
    if (!rendered) { rendered = renderScene(input.plate, input.camera, input.rigid, frame); renders.frames.set(frame, rendered) }
    return rendered
  }
}

/** A held drawing matted over its hold, then its color solved against every frame of the hold at the camera's sub-pixel phases, other layers' pixels kept out of the fit. */
export async function cutCel(source: PixelFrameSource, input: SceneExport, layer: number, index: number): Promise<HeldCel> {
  const { camera, evidence, silhouettes, layers } = input, scene = sceneOf(input)
  const assembled = await assembleCel(source, camera, evidence.atlas, silhouettes, layers, layer, index, scene)
  if (!input.solve) return assembled
  const others = (frame: number) => Uint8Array.from(frameLayerLabels(silhouettes, layers, frame), l => Number(l !== 0 && l !== layer + 1))
  return solveCel(source, camera, evidence.atlas, assembled, scene, { exclude: others, ...(input.iterations ? { iterations: input.iterations } : {}) })
}

const checker = (x: number, y: number) => ((x >> 4) + (y >> 4)) % 2 ? 90 : 60

function painter(canvas: Uint8Array, width: number) {
  return (px: number, py: number, x: number, y: number, bgr: [number, number, number]) => {
    const p = ((py + y) * width + px + x) * 3
    canvas[p] = bgr[0]; canvas[p + 1] = bgr[1]; canvas[p + 2] = bgr[2]
  }
}

export type ReviewFrame = { stats: Record<string, number | null>; canvas: Uint8Array }

/** One frame of the review video (the source, the ink, the matte over a checkerboard, the residual) and its statistics. */
export async function reviewFrame(source: PixelFrameSource, input: SceneExport, frame: number): Promise<ReviewFrame> {
  const { evidence, silhouettes, silhouetteOptions, rigid } = input, { width, height } = source, size = width * height, half = { width: width / 2, height: height / 2 }
  const pixels = await source.frame(frame), mask = unpackMask(silhouettes.frames[frame].packed, size)
  const luma = Uint8Array.from(pixelLuma(pixels), v => Math.max(0, Math.min(255, Math.round(v))))
  const ink = drawingInk(evidence, frame, 'either', 0, undefined, 1, silhouetteOptions.sceneryLeaves ?? 'never', silhouetteOptions.leaveHorizon ?? 0, { luma, tolerance: silhouetteOptions.holdTolerance ?? 12 })
  const rendered = sceneOf(input)(frame), cut = matteLayer(pixels, mask, rendered)
  const cover = new Uint8Array(size)
  for (const layer of rigid.filter(l => !l.backdrop)) { const own = renderCover(layer, frame); for (let p = 0; p < size; p++) cover[p] |= own[p] }
  const residual = new Float32Array(size)
  let outside = 0, over12 = 0, over20 = 0, unknown = 0
  const values: number[] = []
  for (let p = 0; p < size; p++) {
    const q = p * 3
    residual[p] = rendered.known[p] ? Math.max(Math.abs(pixels.data[q] - rendered.data[q]), Math.abs(pixels.data[q + 1] - rendered.data[q + 1]), Math.abs(pixels.data[q + 2] - rendered.data[q + 2])) : NaN
    if (mask[p]) continue
    const x = p % width, y = (p - x) / width
    if (x < 8 || y < 8 || x >= width - 8 || y >= height - 8) continue
    outside++
    if (!rendered.known[p]) { unknown++; continue }
    if (p % 7 === 0) values.push(residual[p])
    over12 += Number(residual[p] > 12); over20 += Number(residual[p] > 20)
  }
  values.sort((a, b) => a - b)
  const stats = { frame, carved: input.carved[frame], grown: input.grown[frame], released: input.released[frame] ?? 0, stilled: input.stilled?.[frame] ?? 0, unmixed: cut.unmixed, silhouette: silhouettes.frames[frame].area,
    components: silhouettes.frames[frame].components.length, outside, unknown, medianResidual: values.length ? values[values.length >> 1] : null, over12, over20 }
  const canvas = new Uint8Array(size * 3), put = painter(canvas, width)
  for (let y = 0; y < half.height; y++) for (let x = 0; x < half.width; x++) {
    const sx = x * 2, sy = y * 2, p = sy * width + sx, q = p * 3
    const v: [number, number, number] = [pixels.data[q], pixels.data[q + 1], pixels.data[q + 2]]
    put(0, 0, x, y, v)
    const edge = mask[p] && (!mask[p - 2] || !mask[p + 2] || !mask[p - width * 2] || !mask[p + width * 2])
    const inkColor: [number, number, number] | undefined = ink[p] & ARRIVE && ink[p] & LEAVE ? [255, 255, 255] : ink[p] & ARRIVE ? [80, 255, 80] : ink[p] & LEAVE ? [255, 80, 255] : undefined
    put(half.width, 0, x, y, edge ? [0, 220, 255] : inkColor ?? [v[0] * .4, v[1] * .4, v[2] * .4])
    const a = cut.alpha[p], c = checker(x, y)
    put(0, half.height, x, y, [a * cut.color[q] + (1 - a) * c, a * cut.color[q + 1] + (1 - a) * c, a * cut.color[q + 2] + (1 - a) * c])
    const r = residual[p], rim = cover[p] && (!cover[p - 2] || !cover[p + 2] || !cover[p - width * 2] || !cover[p + width * 2])
    put(half.width, half.height, x, y, rim ? [120, 230, 60] : !rendered.known[p] ? [checker(x, y) + 40, 40, checker(x, y) + 40]
      : mask[p] ? [rendered.data[q] * .5, rendered.data[q + 1] * .5, rendered.data[q + 2] * .5]
        : r > 20 ? [40, 40, 255] : r > 12 ? [40, 160, 255] : [rendered.data[q], rendered.data[q + 1], rendered.data[q + 2]])
  }
  return { stats, canvas }
}

export type RebuildFrame = { stats: { frame: number; layered: number; within6: number; within12: number; outside6: number }; canvas: Uint8Array }

/**
 * One frame rebuilt from the layers alone: the scene, then each shown drawing, one image per hold, carried by
 * the camera; `cels` by `layer:drawing`. Inside the drawings the residual is how well one held drawing
 * explains every frame of its hold.
 */
export async function rebuildFrame(source: PixelFrameSource, input: SceneExport, cels: Record<string, HeldCel>, frame: number): Promise<RebuildFrame> {
  const { width, height } = source, size = width * height, pixels = await source.frame(frame), background = sceneOf(input)(frame)
  const shown = input.layers.frames[frame].map(([layer, index]) => cels[`${layer}:${index}`])
  const composed = composeCels(background, input.camera, input.evidence.atlas, shown, frame), out = composed.data, layered = composed.layered
  let inside = 0, within6 = 0, within12 = 0, outside = 0, outside6 = 0
  const canvas = new Uint8Array(size * 3), put = painter(canvas, width), halfWidth = width / 2, halfHeight = height / 2
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const p = y * width + x, q = p * 3, r = Math.max(Math.abs(pixels.data[q] - out[q]), Math.abs(pixels.data[q + 1] - out[q + 1]), Math.abs(pixels.data[q + 2] - out[q + 2]))
    const known = layered[p] || background.known[p]
    if (x >= 8 && y >= 8 && x < width - 8 && y < height - 8 && known) {
      if (layered[p]) { inside++; within6 += Number(r <= 6); within12 += Number(r <= 12) } else { outside++; outside6 += Number(r <= 6) }
    }
    if (x % 2 || y % 2) continue
    const hx = x / 2, hy = y / 2
    put(0, 0, hx, hy, [pixels.data[q], pixels.data[q + 1], pixels.data[q + 2]])
    put(halfWidth, 0, hx, hy, known ? [out[q], out[q + 1], out[q + 2]] : [checker(hx, hy) + 40, 40, checker(hx, hy) + 40])
    const shade = pixels.data[q + 1] * .35
    put(0, halfHeight, hx, hy, !known ? [checker(hx, hy) + 40, 40, checker(hx, hy) + 40] : r > 12 ? [40, 40, 255] : r > 6 ? [40, 160, 255] : layered[p] ? [shade, shade + 60, shade] : [shade, shade, shade])
  }
  return { stats: { frame, layered: inside, within6: inside ? within6 / inside : 1, within12: inside ? within12 / inside : 1, outside6: outside ? outside6 / outside : 1 }, canvas }
}

export const tasks: Record<string, PoolTask> = {
  cels: async ({ input, keys }: { input: SceneExport; keys: [number, number][] }, [first, end], source) => {
    const out: HeldCel[] = []
    for (let k = first; k < end; k++) out.push(await cutCel(source, input, keys[k][0], keys[k][1]))
    return out
  },
  review: async (input: SceneExport, [first, end], source) => {
    const out: ReviewFrame[] = []
    for (let frame = first; frame < end; frame++) out.push(await reviewFrame(source, input, frame))
    return out
  },
  rebuild: async ({ input, cels }: { input: SceneExport; cels: Record<string, HeldCel> }, [first, end], source) => {
    const out: RebuildFrame[] = []
    for (let frame = first; frame < end; frame++) out.push(await rebuildFrame(source, input, cels, frame))
    return out
  },
}
