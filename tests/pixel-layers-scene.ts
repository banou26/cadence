import { writeFile } from 'node:fs/promises'
import { initOpenCV } from '@banou/opencv-wasm'
import { discoverFrames, encodeVideo, readFrame, writeRgba } from '../src/io.ts'
import { drawingInk, ARRIVE, LEAVE } from '../src/pixel-drawings.ts'
import { pixelFrame, pixelLuma, type PixelFrame } from '../src/pixel-frame.ts'
import { annotateScenery, buildLayerPlate, measureCameraPath, measureDrawingEvidence, sceneSilhouettes, unpackMask, type PixelFrameSource } from '../src/pixel-layers.ts'
import { frameLayerLabels, layerFrames } from '../src/pixel-frames.ts'
import { refineRigidScene, refineSilhouettes } from '../src/pixel-refine.ts'
import { buildRigidPlate, matteRigidLayer, measureRigidCover, renderCover, renderScene, rigidPaths, type RigidLayer } from '../src/pixel-rigid.ts'
import { matteLayer } from '../src/pixel-matte.ts'
import { writePreview } from '../src/io.ts'

await initOpenCV()
// Usage: node --import tsx tests/pixel-layers-scene.ts <shot> ['<silhouette options json>']
const shot = process.argv[2] ?? 'market-pan', silhouetteOptions = JSON.parse(process.argv[3] ?? '{}')
const out = 'test/out/layers-market-pan/diagnostics'
const paths = await discoverFrames(`work/shots/${shot}`)
const cache = new Map<number, PixelFrame>()
const first = pixelFrame(await readFrame(paths[0]))
const source: PixelFrameSource = {
  count: paths.length, width: first.width, height: first.height,
  frame: async index => {
    let frame = cache.get(index)
    if (!frame) {
      frame = pixelFrame(await readFrame(paths[index]))
      cache.set(index, frame)
      if (cache.size > 3) cache.delete(cache.keys().next().value!)
    }
    return frame
  },
}
const clock = () => performance.now()
const log = (stage: string) => (done: number, total: number) => { if (done % 20 === 0) console.log(`${stage} ${done}/${total}`) }
let started = clock()
const camera = await measureCameraPath(source, { progress: log('camera') })
const timing: Record<string, number> = { camera: clock() - started }
started = clock()
// Layers that slide with their own motion over the camera's plate, such as a parallax forest.
let rigid: RigidLayer[] = []
for (const path of rigidPaths(camera)) rigid.push(await measureRigidCover(source, camera, path, { progress: log('sliding layer') }))
timing.rigid = clock() - started; started = clock()
const evidence = await annotateScenery(source, await measureDrawingEvidence(source, camera, { progress: log('changes'), rigid }), { progress: log('scenery') })
timing.changes = clock() - started; started = clock()
const raw = await sceneSilhouettes(evidence, { ...silhouetteOptions, progress: log('silhouettes'), source })
timing.silhouettes = clock() - started; started = clock()
const { width, height } = source, size = width * height
const drawn = (from: typeof raw) => (frame: number) => unpackMask(from.frames[frame].packed, size)
const covers = (frame: number) => rigid.map(layer => renderCover(layer, frame, true))
const draft = await buildLayerPlate(source, camera, raw, { progress: log('plate'), evidence, covers })
for (const layer of rigid) layer.plate = await buildRigidPlate(source, layer, drawn(raw))
timing.plate = clock() - started; started = clock()
let silhouettes = await refineSilhouettes(source, camera, raw, draft, { progress: log('carve'), layers: rigid })
if (rigid.length) {
  const second = await refineRigidScene(source, camera, silhouettes, rigid, { evidence, progress: log('sliding layers again') })
  rigid = second.layers; silhouettes = { ...second.silhouettes, carved: silhouettes.carved.map((n, i) => n + (second.silhouettes.carved?.[i] ?? 0)) }
}
const plate = await buildLayerPlate(source, camera, silhouettes, { progress: log('plate again'), evidence, covers })
for (const layer of rigid) {
  layer.plate = await buildRigidPlate(source, layer, drawn(silhouettes))
  layer.matte = await matteRigidLayer(source, camera, plate, layer, { exclude: drawn(silhouettes) })
}
const refined = silhouettes
const scene = (frame: number) => renderScene(plate, camera, rigid, frame)
timing.refine = clock() - started

started = clock()
const layers = layerFrames(evidence, silhouettes)
timing.layers = clock() - started
const half = { width: width / 2, height: height / 2 }
// One sheet per layer: every held drawing cut from its first frame, over a checkerboard.
for (const layer of layers.layers) {
  const cell = { width: 200, height: 260 }, columns = Math.min(8, layer.drawings.length), rows = Math.ceil(layer.drawings.length / columns)
  const sheet = new Uint8Array(columns * cell.width * rows * cell.height * 3).fill(24), sheetWidth = columns * cell.width
  for (const [i, drawing] of layer.drawings.entries()) {
    const pixels = await source.frame(drawing.first), map = frameLayerLabels(silhouettes, layers, drawing.first), offset = { x: -Math.round(camera.positions[drawing.first].dx) - evidence.atlas.x, y: -Math.round(camera.positions[drawing.first].dy) - evidence.atlas.y }
    const own = Uint8Array.from(map, l => l === layer.id + 1 ? 1 : 0), cut = matteLayer(pixels, own, scene(drawing.first))
    const [bx, by, bw, bh] = drawing.box, fx = bx - offset.x, fy = by - offset.y, scale = Math.min(1, (cell.width - 8) / bw, (cell.height - 20) / bh)
    const cx = (i % columns) * cell.width + 4, cy = Math.floor(i / columns) * cell.height + 16
    for (let y = 0; y < Math.floor(bh * scale); y++) for (let x = 0; x < Math.floor(bw * scale); x++) {
      const sx = fx + Math.floor(x / scale), sy = fy + Math.floor(y / scale), o = ((cy + y) * sheetWidth + cx + x) * 3
      const p = sy * width + sx, a = sx >= 0 && sy >= 0 && sx < width && sy < height ? cut.alpha[p] : 0
      const c = ((x >> 3) + (y >> 3)) % 2 ? 96 : 64
      for (let k = 0; k < 3; k++) sheet[o + k] = a * cut.color[p * 3 + k] + (1 - a) * c
    }
    // Frame-range bar: one tick per frame of the hold.
    for (let x = 0; x < Math.min(cell.width - 8, (drawing.last - drawing.first + 1) * 8); x++) for (let y = cy - 10; y < cy - 5; y++) sheet.set([80, 220, 250], (y * sheetWidth + cx + x) * 3)
  }
  await writePreview(`${out}/pixel-drawings-${shot}-layer-${layer.id}.png`, sheetWidth, rows * cell.height, sheet)
}
const frames: Record<string, number | null>[] = []
const video: Uint8Array[] = []
const put = (canvas: Uint8Array, px: number, py: number, x: number, y: number, bgr: [number, number, number]) => {
  const p = ((py + y) * width + px + x) * 3
  canvas[p] = bgr[0]; canvas[p + 1] = bgr[1]; canvas[p + 2] = bgr[2]
}
const checker = (x: number, y: number) => ((x >> 4) + (y >> 4)) % 2 ? 90 : 60
for (let frame = 0; frame < source.count; frame++) {
  const pixels = await source.frame(frame), mask = unpackMask(silhouettes.frames[frame].packed, size)
  const luma = Uint8Array.from(pixelLuma(pixels), v => Math.max(0, Math.min(255, Math.round(v))))
  const ink = drawingInk(evidence, frame, 'either', 0, undefined, 1, silhouetteOptions.sceneryLeaves ?? 'never', silhouetteOptions.leaveHorizon ?? 0, { luma, tolerance: silhouetteOptions.holdTolerance ?? 12 })
  const rendered = scene(frame), cut = matteLayer(pixels, mask, rendered)
  const cover = new Uint8Array(size)
  for (const layer of rigid) { const own = renderCover(layer, frame); for (let p = 0; p < size; p++) cover[p] |= own[p] }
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
  frames.push({ frame, carved: refined.carved[frame], unmixed: cut.unmixed, silhouette: silhouettes.frames[frame].area, components: silhouettes.frames[frame].components.length, outside, unknown, medianResidual: values.length ? values[values.length >> 1] : null, over12, over20 })
  const canvas = new Uint8Array(size * 3)
  for (let y = 0; y < half.height; y++) for (let x = 0; x < half.width; x++) {
    const sx = x * 2, sy = y * 2, p = sy * width + sx, q = p * 3
    const v: [number, number, number] = [pixels.data[q], pixels.data[q + 1], pixels.data[q + 2]]
    put(canvas, 0, 0, x, y, v)
    const edge = mask[p] && (!mask[p - 2] || !mask[p + 2] || !mask[p - width * 2] || !mask[p + width * 2])
    const inkColor: [number, number, number] | undefined = ink[p] & ARRIVE && ink[p] & LEAVE ? [255, 255, 255] : ink[p] & ARRIVE ? [80, 255, 80] : ink[p] & LEAVE ? [255, 80, 255] : undefined
    put(canvas, half.width, 0, x, y, edge ? [0, 220, 255] : inkColor ?? [v[0] * .4, v[1] * .4, v[2] * .4])
    const a = cut.alpha[p], c = checker(x, y)
    put(canvas, 0, half.height, x, y, [a * cut.color[q] + (1 - a) * c, a * cut.color[q + 1] + (1 - a) * c, a * cut.color[q + 2] + (1 - a) * c])
    const r = residual[p], rim = cover[p] && (!cover[p - 2] || !cover[p + 2] || !cover[p - width * 2] || !cover[p + width * 2])
    put(canvas, half.width, half.height, x, y, rim ? [120, 230, 60] : !rendered.known[p] ? [checker(x, y) + 40, 40, checker(x, y) + 40]
      : mask[p] ? [rendered.data[q] * .5, rendered.data[q + 1] * .5, rendered.data[q + 2] * .5]
        : r > 20 ? [40, 40, 255] : r > 12 ? [40, 160, 255] : [rendered.data[q], rendered.data[q + 1], rendered.data[q + 2]])
  }
  video.push(canvas)
}
const plateRgba = new Uint16Array(plate.count.length * 4)
for (let a = 0; a < plate.count.length; a++) {
  for (let c = 0; c < 3; c++) plateRgba[a * 4 + c] = Math.round(Math.min(255, Math.max(0, plate.data[a * 3 + c])) * 257)
  plateRgba[a * 4 + 3] = plate.count[a] ? 65535 : 0
}
await writeRgba(`${out}/pixel-plate-${shot}.png`, plate.atlas.width, plate.atlas.height, plateRgba)
// Each sliding layer as straight-alpha RGBA on its own atlas: its plate where it covers, its matte on the rim.
for (const [k, layer] of rigid.entries()) {
  const { atlas, cover, matte } = layer, rgba = new Uint16Array(cover.length * 4)
  for (let a = 0; a < cover.length; a++) {
    const slot = matte ? matte.slot[a] : -1, alpha = slot >= 0 && matte!.alpha[slot] >= 0 ? matte!.alpha[slot] : cover[a] && layer.plate!.count[a] ? 1 : 0
    if (alpha <= 0) continue
    for (let c = 0; c < 3; c++) {
      const straight = slot >= 0 && matte!.alpha[slot] >= 0 ? matte!.color[slot * 3 + c] / alpha : layer.plate!.data[a * 3 + c]
      rgba[a * 4 + c] = Math.round(Math.min(255, Math.max(0, straight)) * 257)
    }
    rgba[a * 4 + 3] = Math.round(alpha * 65535)
  }
  await writeRgba(`${out}/pixel-sliding-${shot}-layer-${k}.png`, atlas.width, atlas.height, rgba)
}
await encodeVideo(`${out}/pixel-layers-${shot}.mp4`, video, width, height, { numerator: 24000, denominator: 1001 }, video.length)
const known = plate.count.reduce((sum, n) => sum + Number(n > 0), 0)
await writeFile(`${out}/pixel-layers-${shot}.json`, JSON.stringify({
  shot, frames: source.count, timingMs: timing, silhouetteOptions,
  camera: camera.fits.map((fit, pair) => ({ pair, dx: fit.dx, dy: fit.dy, residual: fit.residual, coarse: camera.coarse[pair] })),
  pairs: evidence.summaries, plate: { atlas: plate.atlas, knownFraction: known / plate.count.length }, perFrame: frames,
  sliding: rigid.map(layer => ({ atlas: layer.atlas, measured: layer.measured, baselines: layer.baselines, total: layer.path.positions[layer.path.positions.length - 1],
    cover: layer.cover.reduce((s, v) => s + v, 0), undecided: layer.decided.reduce((s, v) => s + 1 - v, 0), matteSolved: layer.matte?.solved ?? 0, rim: layer.matte?.alpha.length ?? 0 })),
  layers: layers.layers.map(layer => ({ id: layer.id, drawings: layer.drawings })), shown: layers.frames,
}, null, 1))
console.log('timing', timing, 'plate known', (known / plate.count.length).toFixed(4))
for (const f of frames.filter((_, i) => i % 8 === 0)) console.log(JSON.stringify(f))
