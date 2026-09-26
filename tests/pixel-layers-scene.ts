import { mkdir, writeFile } from 'node:fs/promises'
import { initOpenCV } from '@banou/opencv-wasm'
import type { HeldCel } from '../src/pixel-cels.ts'
import { discoverFrames, encodeVideo, readFrame, writeRgba } from '../src/io.ts'
import { pixelFrame, pixelLuma, type PixelFrame } from '../src/pixel-frame.ts'
import { annotateScenery, measureCameraPath, measureDrawingEvidence, sceneSilhouettes, unpackMask, type PixelFrameSource, type SceneSilhouettes } from '../src/pixel-layers.ts'
import { layerFrames } from '../src/pixel-frames.ts'
import { buildScenePlates, growSilhouettes, refineRigidScene, refineSilhouettes, releaseHeldScenery } from '../src/pixel-refine.ts'
import { measureScenePlanes, orderPlanes, promoteBackdrop, rigidPaths, type RigidLayer } from '../src/pixel-rigid.ts'
import { writePreview } from '../src/io.ts'
import { dumpScene } from './evidence-dump.ts'
import { nextRunFolder } from './run-folder.ts'
import { createPool, shareDeep, splitRange } from '../src/pixel-pool.ts'
import { carveStill } from '../src/pixel-still.ts'
import type { LayerPlate } from '../src/pixel-plate.ts'
import { cutCel, rebuildFrame, reviewFrame, type RebuildFrame, type ReviewFrame, type SceneExport } from './scene-tasks.ts'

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
const pool = process.env.THREADS === '0' ? undefined : await createPool(process.env.THREADS ? Number(process.env.THREADS) : undefined, [new URL('./scene-tasks.ts', import.meta.url).href])
if (pool) {
  const decoded: PixelFrame[] = []
  for (let index = 0; index < source.count; index++) decoded.push(await source.frame(index))
  cache.clear()
  await pool.setFrames(decoded)
  source = pool.source
}
const threads = pool ? { pool } : {}
const clock = () => performance.now()
const log = (stage: string) => (done: number, total: number) => { if (done % 20 === 0) console.log(`${stage} ${done}/${total}`) }
let started = clock()
const camera = await measureCameraPath(source, { progress: log('camera') })
const timing: Record<string, number> = { camera: clock() - started }
started = clock()
// Layers that slide with their own motion, back to front: over the camera's plate, such as a parallax
// forest, or behind the camera's own plane, which then joins them with the farthest as the backdrop.
let rigid: RigidLayer[] = await measureScenePlanes(source, camera, orderPlanes(camera, rigidPaths(camera)), { progress: log('sliding layer'), ...threads })
timing.rigid = clock() - started; started = clock()
const evidence = await annotateScenery(source, await measureDrawingEvidence(source, camera, { progress: log('changes'), rigid, ...threads }), { progress: log('scenery') })
timing.changes = clock() - started; started = clock()
const raw = await sceneSilhouettes(evidence, { ...silhouetteOptions, progress: log('silhouettes'), source, ...threads })
timing.silhouettes = clock() - started; started = clock()
const { width, height } = source, size = width * height
// A follow shot's sliding painting is the backdrop (PROMOTE=0 keeps it a plane over the camera plate).
if (process.env.PROMOTE !== '0') {
  const promoted = await promoteBackdrop(source, camera, rigid, t => unpackMask(raw.frames[t].packed, size))
  if (promoted.layers !== rigid) console.log(`backdrop promoted: share ${promoted.share.map(v => v.toFixed(3)).join(' ')}, won ${promoted.won.map(v => v.toFixed(3)).join(' ')}`)
  rigid = promoted.layers
}
const draft = await (async () => {
  const built = await buildScenePlates(source, camera, raw, rigid, { evidence, mattes: false, progress: log('plate'), ...threads })
  rigid = built.layers
  return built.plate
})()
timing.plate = clock() - started; started = clock()
let silhouettes = await refineSilhouettes(source, camera, raw, draft, { progress: log('carve'), layers: rigid, ...threads })
if (rigid.length) {
  const second = await refineRigidScene(source, camera, silhouettes, rigid, { evidence, progress: log('sliding layers again'), ...threads })
  rigid = second.layers; silhouettes = { ...second.silhouettes, carved: silhouettes.carved.map((n, i) => n + (second.silhouettes.carved?.[i] ?? 0)) }
}
// The camera plate, then every plane's plate and rim matte back to front.
// After the still carve, the pixels it gave up as scenery (`clear`), which the plates sample even beside the silhouettes.
let clear: Uint8Array[] | undefined
const scenePlates = async (label: string) => {
  const built = await buildScenePlates(source, camera, silhouettes, rigid, { evidence, progress: log(label), ...threads, ...(clear ? { clear } : {}),
    ...(process.env.RIM_BAND ? { band: Number(process.env.RIM_BAND) } : {}), ...(process.env.PEEL ? { peel: Number(process.env.PEEL) } : {}) })
  rigid = built.layers
  return built.plate
}
let plate = await scenePlates('plate again')
// Parts of a drawing that never changed carry no ink; the scene cannot explain them beside the silhouette.
const grown = await growSilhouettes(source, camera, silhouettes, plate, { layers: rigid, progress: log('grow'), ...threads })
silhouettes = { ...grown, carved: silhouettes.carved }
plate = await scenePlates('plate after growth')
// DUMP=<directory> keeps the evidence, the silhouettes the still carve and the release start from and the planes for the probes,
// with the camera in camera.json.
if (process.env.DUMP) {
  await dumpScene(process.env.DUMP, evidence, silhouettes, rigid, { frames: source.count })
  await writeFile(`${process.env.DUMP}/camera.json`, JSON.stringify(camera))
}
// What holds still across the scene is background, at any depth (src/pixel-still.ts); STILL=0 keeps it. Not in
// a follow shot, whose camera holds the drawings rather than the scenery.
let stilled: number[] = []
const stages: Record<string, { silhouettes: SceneSilhouettes; plate: LayerPlate }> = {}
const still = process.env.STILL !== '0' && !rigid.some(layer => layer.backdrop)
if (still) {
  const carved = await carveStill(source, camera, evidence, silhouettes, { ...threads, progress: log('still') })
  const { stilled: cut, continued: _, taken, ...kept } = carved
  silhouettes = { ...kept, carved: silhouettes.carved }; stilled = cut; clear = taken
  plate = await scenePlates('plate after the still carve')
  stages.carve = { silhouettes, plate }
  // The plate holds one value a point: where a frame shows another beside the silhouettes, that is a layer.
  const regrown = await growSilhouettes(source, camera, silhouettes, plate, { layers: rigid, progress: log('grow after the still carve'), ...threads })
  silhouettes = { ...regrown, carved: silhouettes.carved }
  plate = await scenePlates('plate after the regrowth')
  grown.grown.forEach((n, t) => { grown.grown[t] = n + regrown.grown[t] })
}
// Scenery a layer holds between its drawings (the wagon between market-pan's walkers) is released so the
// plate learns it; RELEASE=0 keeps it. After the still carve it only cuts pieces off (market-pan: 7 layers to
// 53, more of the frames missed by the plate), so RELEASE=1 asks for it there.
let released: number[] = []
if (still ? process.env.RELEASE === '1' : process.env.RELEASE !== '0') {
  const held = await releaseHeldScenery(source, evidence, silhouettes, layerFrames(evidence, silhouettes), { progress: log('release') })
  silhouettes = { ...held, carved: silhouettes.carved }; released = held.released
  plate = await scenePlates('plate after release')
}
// DUMP_FINAL=<directory> keeps where each pixel ended: the silhouettes and the plate's per point sample count
// right after the still carve and as exported, with the carve's clear, packed masks and counts back to back.
if (process.env.DUMP_FINAL) {
  const dir = process.env.DUMP_FINAL, packed = (s: SceneSilhouettes) => Buffer.concat(s.frames.map(f => Buffer.from(f.packed)))
  await mkdir(dir, { recursive: true })
  await writeFile(`${dir}/camera.json`, JSON.stringify(camera))
  for (const [name, stage] of Object.entries({ ...stages, final: { silhouettes, plate } })) {
    await writeFile(`${dir}/${name}-silhouettes.bin`, packed(stage.silhouettes))
    await writeFile(`${dir}/${name}-count.bin`, Buffer.from(stage.plate.count.buffer, stage.plate.count.byteOffset, stage.plate.count.byteLength))
  }
  if (clear) await writeFile(`${dir}/clear.bin`, Buffer.concat(clear.map(f => Buffer.from(f))))
  await writeFile(`${dir}/atlas.json`, JSON.stringify(plate.atlas))
}
const refined = silhouettes
timing.refine = clock() - started

started = clock()
const layers = layerFrames(evidence, silhouettes)
timing.layers = clock() - started
// The export's inputs in one object: the driver renders and solves from it (tests/scene-tasks.ts), or its
// pool's workers do, a range of cels or frames each.
const exportInput: SceneExport = { camera, evidence, silhouettes, layers, plate, rigid, silhouetteOptions, carved: refined.carved, grown: grown.grown, released, stilled, solve: process.env.CEL_SOLVE !== '0',
  ...(process.env.CEL_ITERATIONS ? { iterations: Number(process.env.CEL_ITERATIONS) } : {}) }
const sharedExport = pool ? shareDeep(exportInput) : exportInput
const inRanges = async <T>(task: string, input: unknown, count: number, one: (index: number) => Promise<T>): Promise<T[]> => {
  if (pool) return (await pool.map<T[]>(task, input, splitRange(0, count, pool.size * 2))).flat()
  const out: T[] = []
  for (let index = 0; index < count; index++) out.push(await one(index))
  return out
}
// Each held drawing matted over its hold, then its color solved against every frame of the hold at the
// camera's sub-pixel phases (CEL_SOLVE=0 keeps the matte, CEL_ITERATIONS=<n> caps the solve), other layers' pixels kept out of the fit.
// On threads each cel is its own task, the largest first: a layer's big drawings would otherwise share a range
// and one worker (street-busy: 512 s of solves over a 30-frame cut).
const keys = layers.layers.flatMap(layer => layer.drawings.map((drawing, i) => [layer.id, i, drawing.area * (drawing.last - drawing.first + 1)] as [number, number, number]))
  .sort((a, b) => b[2] - a[2]).map(([layer, i]) => [layer, i] as [number, number])
const solved = pool ? (await pool.map<HeldCel[]>('cels', { input: sharedExport, keys }, keys.map((_, k) => [k, k + 1] as [number, number]))).flat()
  : await inRanges('cels', undefined, keys.length, k => cutCel(source, exportInput, keys[k][0], keys[k][1]))
const cuts: Record<string, HeldCel> = Object.fromEntries(keys.map(([layer, i], k) => [`${layer}:${i}`, solved[k]]))
const cutOf = (layer: number, index: number) => cuts[`${layer}:${index}`]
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
const reviewed = await inRanges<ReviewFrame>('review', sharedExport, source.count, frame => reviewFrame(source, exportInput, frame))
const frames = reviewed.map(r => r.stats), video = reviewed.map(r => r.canvas)
reviewed.length = 0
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

// Every frame rebuilt from the layers alone (tests/scene-tasks.ts `rebuildFrame`).
const rebuiltFrames = await inRanges<RebuildFrame>('rebuild', { input: sharedExport, cels: pool ? shareDeep(cuts) : cuts }, source.count, frame => rebuildFrame(source, exportInput, cuts, frame))
const rebuilt = rebuiltFrames.map(r => r.stats)
for (const r of rebuiltFrames) video.push(r.canvas)
rebuiltFrames.length = 0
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
