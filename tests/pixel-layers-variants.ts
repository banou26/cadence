import { existsSync } from 'node:fs'
import { readFile, writeFile } from 'node:fs/promises'
import { initOpenCV } from '@banou/opencv-wasm'
import { discoverFrames, readFrame } from '../src/io.ts'
import { pixelFrame, type PixelFrame } from '../src/pixel-frame.ts'
import { annotateScenery, measureCameraPath, measureDrawingEvidence, sceneSilhouettes, unpackMask, type MeasuredCamera, type PixelFrameSource, type SceneSilhouettes } from '../src/pixel-layers.ts'
import { buildScenePlates, growSilhouettes, refineRigidScene, refineSilhouettes } from '../src/pixel-refine.ts'
import { measureScenePlanes, orderPlanes, renderScene, rigidPaths, type RigidLayer } from '../src/pixel-rigid.ts'
import { layerFrames } from '../src/pixel-frames.ts'

// GROW='<grow options json>' tunes the growth into what the scene cannot explain after the carve, GROW=0 skips it. RIGID=0 skips rigid layers, MATTE=0 their rim mattes, HOLD=0 the check of held ink against each frame, DRIFT=<cell> sets the plate drift cell (0 disables). Usage: node --import tsx tests/pixel-layers-variants.ts <shot> <camera-cache.json> '<evidence options json>' '<silhouette options json>' [report.json] [dump directory] ['<carve options json>']
await initOpenCV()
const [shot = 'market-pan', cameraFile, evidenceJson = '{}', silhouetteJson = '{}', reportFile, dump, carveJson] = process.argv.slice(2)
const paths = await discoverFrames(`work/shots/${shot}`)
const frames: PixelFrame[] = []
for (const path of paths) frames.push(pixelFrame(await readFrame(path)))
const source: PixelFrameSource = { count: frames.length, width: frames[0].width, height: frames[0].height, frame: async index => frames[index] }
let camera: MeasuredCamera
if (cameraFile && existsSync(cameraFile)) camera = JSON.parse(await readFile(cameraFile, 'utf8'))
else {
  camera = await measureCameraPath(source)
  if (cameraFile) await writeFile(cameraFile, JSON.stringify(camera))
}
const started = performance.now(), rigidTracks = process.env.RIGID === '0' ? [] : rigidPaths(camera)
// The scene's planes back to front: with planes behind the camera's own, it joins them and the farthest is the backdrop.
const describe = (layer: RigidLayer) => `${layer.backdrop ? 'backdrop, ' : layer.camera ? 'camera plane, ' : ''}speed ${layer.depth.toFixed(2)}, baselines ${layer.baselines.join(' ')}, cover ${layer.cover.reduce((s, v) => s + v, 0)} of ${layer.cover.length}, undecided ${layer.decided.reduce((s, v) => s + 1 - v, 0)}`
let rigid: RigidLayer[] = await measureScenePlanes(source, camera, orderPlanes(camera, rigidTracks))
for (const layer of rigid) console.log(`rigid layer, first pass: ${describe(layer)}`)
// REUSE_EVIDENCE=<dump directory> loads a dumped, already annotated evidence instead of measuring it.
const loadEvidence = async (directory: string) => {
  const scene = JSON.parse(await readFile(`${directory}/scene.json`, 'utf8')), bytes = await readFile(`${directory}/evidence.bin`), pairs = []
  let at = 0
  for (const n of scene.counts as number[]) {
    const indices = new Uint32Array(bytes.buffer.slice(bytes.byteOffset + at, bytes.byteOffset + at + n * 4)); at += n * 4
    const flags = bytes.subarray(at, at + n).slice(); at += n
    const before = bytes.subarray(at, at + n).slice(); at += n
    const after = bytes.subarray(at, at + n).slice(); at += n
    pairs.push({ indices, flags, before, after })
  }
  return { camera, atlas: scene.atlas, dilation: 1, inkDilation: 0, pairs, summaries: [], options: {}, others: [], othersBackward: [] }
}
const evidence = process.env.REUSE_EVIDENCE ? await loadEvidence(process.env.REUSE_EVIDENCE) : await annotateScenery(source, await measureDrawingEvidence(source, camera, { ...JSON.parse(evidenceJson), rigid }))
const first = await sceneSilhouettes(evidence, { ...JSON.parse(silhouetteJson), ...(process.env.HOLD === '0' ? {} : { source }) })
const { width, height } = source, size = width * height
const drift = process.env.DRIFT === undefined ? {} : { drift: Number(process.env.DRIFT) }
// The camera plate, then every plane's plate and rim matte back to front.
const scenePlates = async (from: typeof first) => {
  const built = await buildScenePlates(source, camera, from, rigid, { evidence, mattes: process.env.MATTE !== '0', ...drift })
  rigid = built.layers
  return built.plate
}
let silhouettes = first, plate = await scenePlates(first)
if (carveJson) {
  let carved: SceneSilhouettes & { carved?: number[] } = await refineSilhouettes(source, camera, first, plate, { ...JSON.parse(carveJson), layers: rigid })
  console.log('carved per frame', carved.carved!.filter((_, i) => i % 16 === 8).join(' '))
  if (rigid.length) {
    const second = await refineRigidScene(source, camera, carved, rigid, { evidence, carve: JSON.parse(carveJson) })
    rigid = second.layers; carved = second.silhouettes
    for (const [k, layer] of rigid.entries()) console.log(`rigid layer, second pass: ${describe(layer)}, ${second.dropped[k]} dropped by what lies behind`)
    console.log('carved per frame, second pass', carved.carved!.filter((_, i) => i % 16 === 8).join(' '))
  }
  silhouettes = carved; plate = await scenePlates(carved)
  if (process.env.GROW !== '0') {
    const grown = await growSilhouettes(source, camera, carved, plate, { ...JSON.parse(process.env.GROW ?? '{}'), layers: rigid })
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
  // Raw stage outputs for follow-up experiments: silhouettes one packed mask per frame, plate as BGR float.
  await writeFile(`${dump}/silhouettes.bin`, Buffer.concat(silhouettes.frames.map(f => Buffer.from(f.packed))))
  await writeFile(`${dump}/plate.f32`, Buffer.from(plate.data.buffer))
  await writeFile(`${dump}/plate-count.u16`, Buffer.from(plate.count.buffer))
  await writeFile(`${dump}/scene.json`, JSON.stringify({ atlas: plate.atlas, width, height, frames: frames.length, counts: evidence.pairs.map(p => p.indices.length) }))
  // Planes back to front: per plane its atlas, path and flags in rigid.json, its cover then decided bytes in rigid-<k>.bin.
  await writeFile(`${dump}/rigid.json`, JSON.stringify(rigid.map(layer => ({ atlas: layer.atlas, path: layer.path, baselines: layer.baselines, depth: layer.depth, camera: !!layer.camera, backdrop: !!layer.backdrop }))))
  for (const [k, layer] of rigid.entries()) await writeFile(`${dump}/rigid-${k}.bin`, Buffer.concat([Buffer.from(layer.cover), Buffer.from(layer.decided)]))
  // Evidence per pair: indices (u32), then flags, luma before and after (u8 each).
  await writeFile(`${dump}/evidence.bin`, Buffer.concat(evidence.pairs.flatMap(p => [Buffer.from(p.indices.buffer), Buffer.from(p.flags), Buffer.from(p.before ?? new Uint8Array(p.flags.length)), Buffer.from(p.after ?? new Uint8Array(p.flags.length))])))
}
