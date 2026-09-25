import { writeFile } from 'node:fs/promises'
import { initOpenCV } from '@banou/opencv-wasm'
import { assembleCel, composeCels, solveCel, type HeldCel } from '../src/pixel-cels.ts'
import { discoverFrames, encodeVideo, readFrame, writeRgba } from '../src/io.ts'
import { drawingInk, ARRIVE, LEAVE } from '../src/pixel-drawings.ts'
import { pixelFrame, pixelLuma, type PixelFrame } from '../src/pixel-frame.ts'
import { annotateScenery, measureCameraPath, measureDrawingEvidence, sceneSilhouettes, unpackMask, type PixelFrameSource } from '../src/pixel-layers.ts'
import { frameLayerLabels, layerFrames } from '../src/pixel-frames.ts'
import { buildScenePlates, growSilhouettes, refineRigidScene, refineSilhouettes, releaseHeldScenery } from '../src/pixel-refine.ts'
import { measureScenePlanes, orderPlanes, promoteBackdrop, renderCover, renderScene, rigidPaths, type RigidLayer } from '../src/pixel-rigid.ts'
import { matteLayer } from '../src/pixel-matte.ts'
import { writePreview } from '../src/io.ts'
import { dumpScene } from './evidence-dump.ts'
import { nextRunFolder } from './run-folder.ts'
import { createPool, parallelCarve, parallelEvidence, parallelGrow, parallelSilhouettes } from '../src/pixel-pool.ts'

await initOpenCV()
// Usage: node --import tsx tests/pixel-layers-scene.ts <shot> ['<silhouette options json>']
const shot = process.argv[2] ?? 'market-pan', silhouetteOptions = JSON.parse(process.argv[3] ?? '{}')
// Outputs go to the next numbered run folder (test/out/runs, see tests/run-folder.ts), labelled by the shot
// and RUN_LABEL; OUT writes elsewhere. RIM_BAND and PEEL tune the planes' rim solve.
const out = process.env.OUT ?? await nextRunFolder(`${shot}-scene${process.env.RUN_LABEL ? `-${process.env.RUN_LABEL}` : ''}`, { shot, silhouetteOptions })
const paths = await discoverFrames(`work/shots/${shot}`)
const cache = new Map<number, PixelFrame>()
const first = pixelFrame(await readFrame(paths[0]))
// NORMALIZE=1 stretches the shot's luma from its 1st to 99th percentile onto 16 to 235 before any stage,
// so a night shot's contrast meets the thresholds a day shot does. The map is affine, so compositing
// (a blend of two colors) maps to the same blend; every export maps back through `original`.
const range = await (async () => {
  if (process.env.NORMALIZE !== '1') return { lo: 16, gain: 1 }
  const histogram = new Float64Array(256)
  for (let t = 0; t < paths.length; t += 8) for (const v of pixelLuma(pixelFrame(await readFrame(paths[t])))) histogram[Math.max(0, Math.min(255, Math.round(v)))]++
  const total = histogram.reduce((a, b) => a + b, 0), at = (q: number) => { let sum = 0; for (let v = 0; v < 256; v++) { sum += histogram[v]; if (sum >= q * total) return v } return 255 }
  const lo = at(.01), hi = Math.max(lo + 1, at(.99))
  return { lo, gain: 219 / (hi - lo) }
})()
const original = (v: number) => (v - 16) / range.gain + range.lo
// Every stage reads every frame several times, and decoding a 1080p PNG took 12% of a run, so decoded frames
// stay cached (2.9 GB for market-pan's 117); FRAME_CACHE=<n> keeps only the last n.
const frameCache = Number(process.env.FRAME_CACHE ?? Infinity)
let source: PixelFrameSource = {
  count: paths.length, width: first.width, height: first.height,
  frame: async index => {
    let frame = cache.get(index)
    if (!frame) {
      frame = pixelFrame(await readFrame(paths[index]))
      if (range.gain !== 1) frame = { ...frame, data: frame.data.map(v => (v - range.lo) * range.gain + 16) }
      cache.set(index, frame)
      if (cache.size > frameCache) cache.delete(cache.keys().next().value!)
    }
    return frame
  },
}
// Worker threads for the per-frame stages (src/pixel-pool.ts), the frames decoded once into shared memory;
// THREADS=<n> sets how many, THREADS=0 runs everything here.
const pool = process.env.THREADS === '0' ? undefined : await createPool(process.env.THREADS ? Number(process.env.THREADS) : undefined)
if (pool) {
  const decoded: PixelFrame[] = []
  for (let index = 0; index < source.count; index++) decoded.push(await source.frame(index))
  cache.clear()
  await pool.setFrames(decoded)
  source = pool.source
}
const clock = () => performance.now()
const log = (stage: string) => (done: number, total: number) => { if (done % 20 === 0) console.log(`${stage} ${done}/${total}`) }
let started = clock()
const camera = await measureCameraPath(source, { progress: log('camera') })
const timing: Record<string, number> = { camera: clock() - started }
started = clock()
// Layers that slide with their own motion, back to front: over the camera's plate, such as a parallax
// forest, or behind the camera's own plane, which then joins them with the farthest as the backdrop.
let rigid: RigidLayer[] = await measureScenePlanes(source, camera, orderPlanes(camera, rigidPaths(camera)), { progress: log('sliding layer') })
timing.rigid = clock() - started; started = clock()
const evidence = await annotateScenery(source, pool ? await parallelEvidence(pool, camera, { rigid }) : await measureDrawingEvidence(source, camera, { progress: log('changes'), rigid }), { progress: log('scenery') })
timing.changes = clock() - started; started = clock()
const raw = pool ? await parallelSilhouettes(pool, evidence, silhouetteOptions) : await sceneSilhouettes(evidence, { ...silhouetteOptions, progress: log('silhouettes'), source })
timing.silhouettes = clock() - started; started = clock()
const { width, height } = source, size = width * height
// A follow shot's sliding painting is the backdrop (PROMOTE=0 keeps it a plane over the camera plate).
if (process.env.PROMOTE !== '0') {
  const promoted = await promoteBackdrop(source, camera, rigid, t => unpackMask(raw.frames[t].packed, size))
  if (promoted.layers !== rigid) console.log(`backdrop promoted: share ${promoted.share.map(v => v.toFixed(3)).join(' ')}, won ${promoted.won.map(v => v.toFixed(3)).join(' ')}`)
  rigid = promoted.layers
}
const draft = await (async () => {
  const built = await buildScenePlates(source, camera, raw, rigid, { evidence, mattes: false, progress: log('plate') })
  rigid = built.layers
  return built.plate
})()
timing.plate = clock() - started; started = clock()
let silhouettes = pool ? await parallelCarve(pool, camera, raw, draft, { layers: rigid }) : await refineSilhouettes(source, camera, raw, draft, { progress: log('carve'), layers: rigid })
if (rigid.length) {
  const second = await refineRigidScene(source, camera, silhouettes, rigid, { evidence, progress: log('sliding layers again') })
  rigid = second.layers; silhouettes = { ...second.silhouettes, carved: silhouettes.carved.map((n, i) => n + (second.silhouettes.carved?.[i] ?? 0)) }
}
// The camera plate, then every plane's plate and rim matte back to front.
const scenePlates = async (label: string) => {
  const built = await buildScenePlates(source, camera, silhouettes, rigid, { evidence, progress: log(label),
    ...(process.env.RIM_BAND ? { band: Number(process.env.RIM_BAND) } : {}), ...(process.env.PEEL ? { peel: Number(process.env.PEEL) } : {}) })
  rigid = built.layers
  return built.plate
}
let plate = await scenePlates('plate again')
// Parts of a drawing that never changed carry no ink; the scene cannot explain them beside the silhouette.
const grown = pool ? await parallelGrow(pool, camera, silhouettes, plate, { layers: rigid }) : await growSilhouettes(source, camera, silhouettes, plate, { layers: rigid, progress: log('grow') })
silhouettes = { ...grown, carved: silhouettes.carved }
plate = await scenePlates('plate after growth')
// DUMP=<directory> keeps the evidence, the silhouettes the release starts from and the planes for the probes,
// with the camera in camera.json.
if (process.env.DUMP) {
  await dumpScene(process.env.DUMP, evidence, silhouettes, rigid, { frames: source.count })
  await writeFile(`${process.env.DUMP}/camera.json`, JSON.stringify(camera))
}
// Scenery a layer holds between its drawings (the wagon between market-pan's walkers) is released so the
// plate learns it; RELEASE=0 keeps it.
let released: number[] = []
if (process.env.RELEASE !== '0') {
  const held = await releaseHeldScenery(source, evidence, silhouettes, layerFrames(evidence, silhouettes), { progress: log('release') })
  silhouettes = { ...held, carved: silhouettes.carved }; released = held.released
  plate = await scenePlates('plate after release')
}
const refined = silhouettes
// The final scene, rendered once per frame: the cels' assembly and solve and both videos all read it.
const scenes = new Map<number, ReturnType<typeof renderScene>>()
const scene = (frame: number) => {
  let rendered = scenes.get(frame)
  if (!rendered) {
    rendered = renderScene(plate, camera, rigid, frame)
    scenes.set(frame, rendered)
    if (scenes.size > frameCache) scenes.delete(scenes.keys().next().value!)
  }
  return rendered
}
timing.refine = clock() - started

started = clock()
const layers = layerFrames(evidence, silhouettes)
timing.layers = clock() - started
const half = { width: width / 2, height: height / 2 }
const cuts = new Map<string, HeldCel>(), rebuilt: { frame: number; layered: number; within6: number; within12: number; outside6: number }[] = []
// Each held drawing matted over its hold, then its color solved against every frame of the hold at the
// camera's sub-pixel phases (CEL_SOLVE=0 keeps the matte), other layers' pixels kept out of the fit.
const cutOf = async (layer: number, index: number): Promise<HeldCel> => {
  const key = `${layer}:${index}`
  if (!cuts.has(key)) {
    const assembled = await assembleCel(source, camera, evidence.atlas, silhouettes, layers, layer, index, scene)
    const others = (frame: number) => Uint8Array.from(frameLayerLabels(silhouettes, layers, frame), l => Number(l !== 0 && l !== layer + 1))
    cuts.set(key, process.env.CEL_SOLVE === '0' ? assembled : await solveCel(source, camera, evidence.atlas, assembled, scene, { exclude: others }))
  }
  return cuts.get(key)!
}
// One sheet per layer: every held drawing, assembled over its hold, over a checkerboard.
for (const layer of layers.layers) {
  const cell = { width: 200, height: 260 }, columns = Math.min(8, layer.drawings.length), rows = Math.ceil(layer.drawings.length / columns)
  const sheet = new Uint8Array(columns * cell.width * rows * cell.height * 3).fill(24), sheetWidth = columns * cell.width
  for (const [i, drawing] of layer.drawings.entries()) {
    const cut = await cutOf(layer.id, i), scale = Math.min(1, (cell.width - 8) / cut.width, (cell.height - 20) / cut.height)
    const cx = (i % columns) * cell.width + 4, cy = Math.floor(i / columns) * cell.height + 16
    for (let y = 0; y < Math.floor(cut.height * scale); y++) for (let x = 0; x < Math.floor(cut.width * scale); x++) {
      const k = Math.floor(y / scale) * cut.width + Math.floor(x / scale), o = ((cy + y) * sheetWidth + cx + x) * 3, a = cut.alpha[k]
      const c = ((x >> 3) + (y >> 3)) % 2 ? 96 : 64
      for (let j = 0; j < 3; j++) sheet[o + j] = Math.max(0, Math.min(255, cut.color[k * 3 + j] + (1 - a) * c))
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
  frames.push({ frame, carved: refined.carved[frame], grown: grown.grown[frame], released: released[frame] ?? 0, unmixed: cut.unmixed, silhouette: silhouettes.frames[frame].area, components: silhouettes.frames[frame].components.length, outside, unknown, medianResidual: values.length ? values[values.length >> 1] : null, over12, over20 })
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
  for (let c = 0; c < 3; c++) plateRgba[a * 4 + c] = Math.round(Math.min(255, Math.max(0, original(plate.data[a * 3 + c]))) * 257)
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
      const straight = original(slot >= 0 && matte!.alpha[slot] >= 0 ? matte!.color[slot * 3 + c] / alpha : layer.plate!.data[a * 3 + c])
      rgba[a * 4 + c] = Math.round(Math.min(255, Math.max(0, straight)) * 257)
    }
    rgba[a * 4 + 3] = Math.round(alpha * 65535)
  }
  await writeRgba(`${out}/pixel-sliding-${shot}-layer-${k}.png`, atlas.width, atlas.height, rgba)
}
await encodeVideo(`${out}/pixel-layers-${shot}.mp4`, video, width, height, { numerator: 24000, denominator: 1001 }, video.length)
video.length = 0

// Every frame rebuilt from the layers alone: the scene, then each shown drawing, one image per hold,
// carried by the camera. Inside the drawings the residual is how well one held drawing explains every
// frame of its hold.
for (let frame = 0; frame < source.count; frame++) {
  const pixels = await source.frame(frame), background = scene(frame), shown: HeldCel[] = []
  for (const [layer, index] of layers.frames[frame]) shown.push(await cutOf(layer, index))
  const composed = composeCels(background, camera, evidence.atlas, shown, frame), out2 = composed.data, layered = composed.layered
  let inside = 0, within6 = 0, within12 = 0, outside = 0, outside6 = 0
  const canvas = new Uint8Array(size * 3)
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const p = y * width + x, q = p * 3, r = Math.max(Math.abs(pixels.data[q] - out2[q]), Math.abs(pixels.data[q + 1] - out2[q + 1]), Math.abs(pixels.data[q + 2] - out2[q + 2]))
    const known = layered[p] || background.known[p]
    if (x >= 8 && y >= 8 && x < width - 8 && y < height - 8 && known) {
      if (layered[p]) { inside++; within6 += Number(r <= 6); within12 += Number(r <= 12) } else { outside++; outside6 += Number(r <= 6) }
    }
    if (x % 2 || y % 2) continue
    const hx = x / 2, hy = y / 2
    put(canvas, 0, 0, hx, hy, [pixels.data[q], pixels.data[q + 1], pixels.data[q + 2]])
    put(canvas, half.width, 0, hx, hy, known ? [out2[q], out2[q + 1], out2[q + 2]] : [checker(hx, hy) + 40, 40, checker(hx, hy) + 40])
    const shade = pixels.data[q + 1] * .35
    put(canvas, 0, half.height, hx, hy, !known ? [checker(hx, hy) + 40, 40, checker(hx, hy) + 40] : r > 12 ? [40, 40, 255] : r > 6 ? [40, 160, 255] : layered[p] ? [shade, shade + 60, shade] : [shade, shade, shade])
  }
  rebuilt.push({ frame, layered: inside, within6: inside ? within6 / inside : 1, within12: inside ? within12 / inside : 1, outside6: outside ? outside6 / outside : 1 })
  video.push(canvas)
}
await encodeVideo(`${out}/pixel-rebuild-${shot}.mp4`, video, width, height, { numerator: 24000, denominator: 1001 }, video.length)
// Every held drawing as straight-alpha 16-bit RGBA with where it sits on the world atlas and when it shows:
// with the plate, the sliding layers and the camera path this recomposes the shot.
const cels: { layer: number; drawing: number; file: string; first: number; last: number; atlas: { x: number; y: number; width: number; height: number } }[] = []
for (const layer of layers.layers) for (const [i, drawing] of layer.drawings.entries()) {
  const cut = await cutOf(layer.id, i), rgba = new Uint16Array(cut.width * cut.height * 4), file = `pixel-cel-${shot}-L${layer.id}-D${String(i).padStart(2, '0')}.png`
  for (let k = 0; k < cut.width * cut.height; k++) {
    const a = cut.alpha[k]
    if (a < .004) continue
    for (let c = 0; c < 3; c++) rgba[k * 4 + c] = Math.round(Math.min(255, Math.max(0, original(cut.color[k * 3 + c] / a))) * 257)
    rgba[k * 4 + 3] = Math.round(Math.min(1, a) * 65535)
  }
  await writeRgba(`${out}/${file}`, cut.width, cut.height, rgba)
  cels.push({ layer: layer.id, drawing: i, file, first: drawing.first, last: drawing.last, atlas: { x: cut.x, y: cut.y, width: cut.width, height: cut.height } })
}
await writeFile(`${out}/pixel-cels-${shot}.json`, JSON.stringify({
  shot, note: 'Atlas pixel (u, v) shows at frame t at x = u + atlas.x + camera[t].dx, y = v + atlas.y + camera[t].dy; the plate and cels share the atlas. To recompose a frame, paint the plate, then the sliding planes of pixel-layers-<shot>.json in their order (back to front, each on its own atlas and path), then the cels.',
  atlas: evidence.atlas, plate: `pixel-plate-${shot}.png`, camera: camera.positions, cels,
}, null, 1))
const mean = (key: 'within6' | 'within12' | 'outside6') => rebuilt.reduce((s, r) => s + r[key] * (key === 'outside6' ? 1 : r.layered), 0) / (key === 'outside6' ? rebuilt.length : Math.max(1, rebuilt.reduce((s, r) => s + r.layered, 0)))
console.log(`rebuilt from layers: drawing pixels within 6 codes ${(mean('within6') * 100).toFixed(1)}%, within 12 ${(mean('within12') * 100).toFixed(1)}%; scene within 6 ${(mean('outside6') * 100).toFixed(1)}%`)
const known = plate.count.reduce((sum, n) => sum + Number(n > 0), 0)
await writeFile(`${out}/pixel-layers-${shot}.json`, JSON.stringify({
  shot, frames: source.count, width, height, timingMs: timing, silhouetteOptions,
  // The plate's lighting per frame, in frame pixels: cells of `cell` pixels, bilinear between their centers, added to the rendered plate.
  drift: plate.drift && { cell: plate.drift.cell, columns: plate.drift.columns, rows: plate.drift.rows, frames: plate.drift.frames.map(f => Array.from(f, v => v / range.gain)) },
  // The analysis ran on luma stretched by `gain` from `lo` onto 16 (NORMALIZE=1); the exports are back in the source's codes.
  range,
  camera: camera.fits.map((fit, pair) => ({ pair, dx: fit.dx, dy: fit.dy, residual: fit.residual, coarse: camera.coarse[pair] })),
  pairs: evidence.summaries, plate: { atlas: plate.atlas, knownFraction: known / plate.count.length }, perFrame: frames,
  // Back to front. With a backdrop the camera plate is empty and the camera's own plane is one of these.
  sliding: rigid.map((layer, k) => ({ image: `pixel-sliding-${shot}-layer-${k}.png`, depth: layer.depth, camera: !!layer.camera, backdrop: !!layer.backdrop, path: layer.path.positions,
    atlas: layer.atlas, measured: layer.measured, baselines: layer.baselines, total: layer.path.positions[layer.path.positions.length - 1],
    cover: layer.cover.reduce((s, v) => s + v, 0), undecided: layer.decided.reduce((s, v) => s + 1 - v, 0), matteSolved: layer.matte?.solved ?? 0, rim: layer.matte?.alpha.length ?? 0 })),
  layers: layers.layers.map(layer => ({ id: layer.id, drawings: layer.drawings })), shown: layers.frames, rebuilt,
}, null, 1))
console.log('timing', timing, 'plate known', (known / plate.count.length).toFixed(4))
for (const f of frames.filter((_, i) => i % 8 === 0)) console.log(JSON.stringify(f))
await pool?.close()
