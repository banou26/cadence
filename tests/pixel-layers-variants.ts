import { existsSync } from 'node:fs'
import { readFile, writeFile } from 'node:fs/promises'
import { initOpenCV } from '@banou/opencv-wasm'
import { discoverFrames, readFrame } from '../src/io.ts'
import { pixelFrame, type PixelFrame } from '../src/pixel-frame.ts'
import { annotateScenery, measureCameraPath, measureDrawingEvidence, sceneSilhouettes, unpackMask, type MeasuredCamera, type PixelFrameSource, type SceneSilhouettes } from '../src/pixel-layers.ts'
import { buildScenePlates, growSilhouettes, refineRigidScene, refineSilhouettes } from '../src/pixel-refine.ts'
import { measureScenePlanes, orderPlanes, promoteBackdrop, renderScene, rigidPaths, type RigidLayer } from '../src/pixel-rigid.ts'
import { layerFrames } from '../src/pixel-frames.ts'
import { dumpScene, loadEvidence } from './evidence-dump.ts'
import { createPool } from '../src/pixel-pool.ts'

// GROW='<grow options json>' tunes the growth into what the scene cannot explain after the carve, GROW=0 skips it. RIGID=0 skips rigid layers, MATTE=0 their rim mattes, HOLD=0 the check of held ink against each frame, DRIFT=<cell> sets the plate drift cell (0 disables). Usage: node --import tsx tests/pixel-layers-variants.ts <shot> <camera-cache.json> '<evidence options json>' '<silhouette options json>' [report.json] [dump directory] ['<carve options json>']
await initOpenCV()
const [shot = 'market-pan', cameraFile, evidenceJson = '{}', silhouetteJson = '{}', reportFile, dump, carveJson] = process.argv.slice(2)
const paths = await discoverFrames(`work/shots/${shot}`)
const frames: PixelFrame[] = []
for (const path of paths) frames.push(pixelFrame(await readFrame(path)))
// Worker threads for the stages that take a pool (src/pixel-pool.ts); THREADS=<n> sets how many, THREADS=0 runs everything here.
const pool = process.env.THREADS === '0' ? undefined : await createPool(process.env.THREADS ? Number(process.env.THREADS) : undefined)
if (pool) {
  await pool.setFrames(frames)
  // The shared copies from here on, so the frames are held once.
  for (let index = 0; index < frames.length; index++) frames[index] = await pool.source.frame(index)
}
const threads = pool ? { pool } : {}
const source: PixelFrameSource = pool ? pool.source : { count: frames.length, width: frames[0].width, height: frames[0].height, frame: async index => frames[index] }
let camera: MeasuredCamera
if (cameraFile && existsSync(cameraFile)) camera = JSON.parse(await readFile(cameraFile, 'utf8'))
else {
  camera = await measureCameraPath(source)
  if (cameraFile) await writeFile(cameraFile, JSON.stringify(camera))
}
const started = performance.now(), rigidTracks = process.env.RIGID === '0' ? [] : rigidPaths(camera)
// The scene's planes back to front: with planes behind the camera's own, it joins them and the farthest is the backdrop.
const describe = (layer: RigidLayer) => `${layer.backdrop ? 'backdrop, ' : layer.camera ? 'camera plane, ' : ''}speed ${layer.depth.toFixed(2)}, baselines ${layer.baselines.join(' ')}, cover ${layer.cover.reduce((s, v) => s + v, 0)} of ${layer.cover.length}, undecided ${layer.decided.reduce((s, v) => s + 1 - v, 0)}`
let rigid: RigidLayer[] = await measureScenePlanes(source, camera, orderPlanes(camera, rigidTracks), threads)
for (const layer of rigid) console.log(`rigid layer, first pass: ${describe(layer)}`)
// REUSE_EVIDENCE=<dump directory> loads a dumped, already annotated evidence, others masks included, instead of measuring it.
const evidence = process.env.REUSE_EVIDENCE ? await loadEvidence(process.env.REUSE_EVIDENCE, camera) : await annotateScenery(source, await measureDrawingEvidence(source, camera, { ...JSON.parse(evidenceJson), rigid, ...threads }))
const first = await sceneSilhouettes(evidence, { ...JSON.parse(silhouetteJson), ...(process.env.HOLD === '0' ? {} : { source }), ...threads })
const { width, height } = source, size = width * height
const drift = process.env.DRIFT === undefined ? {} : { drift: Number(process.env.DRIFT) }
// The camera plate, then every plane's plate and rim matte back to front.
const scenePlates = async (from: typeof first) => {
  const built = await buildScenePlates(source, camera, from, rigid, { evidence, mattes: process.env.MATTE !== '0', ...drift, ...threads })
  rigid = built.layers
  return built.plate
}
// A follow shot's sliding painting is the backdrop (PROMOTE=0 keeps it a plane over the camera plate).
if (process.env.PROMOTE !== '0') {
  const promoted = await promoteBackdrop(source, camera, rigid, t => unpackMask(first.frames[t].packed, size))
  if (promoted.layers !== rigid) console.log(`backdrop promoted: share ${promoted.share.map(v => v.toFixed(3)).join(' ')}, won ${promoted.won.map(v => v.toFixed(3)).join(' ')}`)
  rigid = promoted.layers
}
let silhouettes = first, plate = await scenePlates(first)
if (carveJson) {
  let carved: SceneSilhouettes & { carved?: number[] } = await refineSilhouettes(source, camera, first, plate, { ...JSON.parse(carveJson), layers: rigid, ...threads })
  console.log('carved per frame', carved.carved!.filter((_, i) => i % 16 === 8).join(' '))
  if (rigid.length) {
    const second = await refineRigidScene(source, camera, carved, rigid, { evidence, carve: JSON.parse(carveJson), ...threads })
    rigid = second.layers; carved = second.silhouettes
    for (const [k, layer] of rigid.entries()) console.log(`rigid layer, second pass: ${describe(layer)}, ${second.dropped[k]} dropped by what lies behind`)
    console.log('carved per frame, second pass', carved.carved!.filter((_, i) => i % 16 === 8).join(' '))
  }
  silhouettes = carved; plate = await scenePlates(carved)
  if (process.env.GROW !== '0') {
    const grown = await growSilhouettes(source, camera, carved, plate, { ...JSON.parse(process.env.GROW ?? '{}'), layers: rigid, ...threads })
    console.log('grown per frame', grown.grown.filter((_, i) => i % 16 === 8).join(' '))
    silhouettes = grown; plate = await scenePlates(grown)
  }
}
const per: { frame: number; area: number; missed: number; matched: number; unknown: number }[] = []
for (let frame = 0; frame < frames.length; frame++) {
  const mask = unpackMask(silhouettes.frames[frame].packed, size), rendered = renderScene(plate, camera, rigid, frame), v = frames[frame].data
  let missed = 0, matched = 0, unknown = 0
  for (let y = 8; y < height - 8; y++) for (let x = 8; x < width - 8; x++) {
    const p = y * width + x, q = p * 3
    if (!rendered.known[p]) { unknown += Number(!mask[p]); continue }
    const r = Math.max(Math.abs(v[q] - rendered.data[q]), Math.abs(v[q + 1] - rendered.data[q + 1]), Math.abs(v[q + 2] - rendered.data[q + 2]))
    if (mask[p]) matched += Number(r < 6)
    else missed += Number(r > 20)
  }
  per.push({ frame, area: silhouettes.frames[frame].area, missed, matched, unknown })
}
const layered = layerFrames(evidence, silhouettes)
const layers = layered.layers.map(layer => ({ id: layer.id, drawings: layer.drawings.map(d => [d.first, d.last, d.area]) }))
for (const layer of layers.filter(l => l.drawings.length > 3)) console.log(`strength of layer ${layer.id}: ${layered.strength.map(s => (s[layer.id] * 100).toFixed(1)).join(' ')}`)
for (const layer of layers) console.log(`layer ${layer.id}: ${layer.drawings.length} drawings ${layer.drawings.map(([a, b]) => a === b ? `${a}` : `${a}-${b}`).join(' ')}`)
const total = (key: 'area' | 'missed' | 'matched' | 'unknown') => per.reduce((sum, f) => sum + f[key], 0)
const planes = rigid.map(layer => ({ depth: layer.depth, camera: !!layer.camera, backdrop: !!layer.backdrop, measured: layer.measured, baselines: layer.baselines }))
const report = { shot, evidence: JSON.parse(evidenceJson), silhouettes: JSON.parse(silhouetteJson), carve: carveJson ? JSON.parse(carveJson) : null, seconds: (performance.now() - started) / 1000,
  totals: { area: total('area'), missed: total('missed'), matched: total('matched'), unknown: total('unknown') }, per, layers, planes }
console.log(JSON.stringify({ evidence: report.evidence, silhouettes: report.silhouettes, carve: report.carve, totals: report.totals, seconds: report.seconds.toFixed(0) }))
for (const f of per.filter(f => f.frame % 16 === 8)) console.log(JSON.stringify(f))
if (reportFile) await writeFile(reportFile, JSON.stringify(report))
if (dump) {
  // The evidence (others masks included, for REUSE_EVIDENCE), silhouettes and planes, then the camera plate as BGR float.
  await dumpScene(dump, evidence, silhouettes, rigid, { frames: frames.length })
  await writeFile(`${dump}/plate.f32`, Buffer.from(plate.data.buffer))
  await writeFile(`${dump}/plate-count.u16`, Buffer.from(plate.count.buffer))
}
await pool?.close()
