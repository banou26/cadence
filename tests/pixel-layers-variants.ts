import { existsSync } from 'node:fs'
import { readFile, writeFile } from 'node:fs/promises'
import { initOpenCV } from '@banou/opencv-wasm'
import { discoverFrames, readFrame } from '../src/io.ts'
import { pixelFrame, type PixelFrame } from '../src/pixel-frame.ts'
import { buildLayerPlate, measureCameraPath, measureDrawingEvidence, sceneSilhouettes, unpackMask, type MeasuredCamera, type PixelFrameSource } from '../src/pixel-layers.ts'
import { renderPlate } from '../src/pixel-plate.ts'
import { refineSilhouettes } from '../src/pixel-refine.ts'
import { layerFrames } from '../src/pixel-frames.ts'

// Usage: node --import tsx tests/pixel-layers-variants.ts <shot> <camera-cache.json> '<evidence options json>' '<silhouette options json>' [report.json] [dump directory] ['<carve options json>']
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
const started = performance.now()
const evidence = await measureDrawingEvidence(source, camera, JSON.parse(evidenceJson))
const first = await sceneSilhouettes(evidence, JSON.parse(silhouetteJson))
let silhouettes = first, plate = await buildLayerPlate(source, camera, first, { evidence })
if (carveJson) {
  const carved = await refineSilhouettes(source, camera, first, plate, JSON.parse(carveJson))
  console.log('carved per frame', carved.carved.filter((_, i) => i % 16 === 8).join(' '))
  silhouettes = carved; plate = await buildLayerPlate(source, camera, carved, { evidence })
}
const { width, height } = source, size = width * height
const per: { frame: number; area: number; missed: number; matched: number; unknown: number }[] = []
for (let frame = 0; frame < frames.length; frame++) {
  const mask = unpackMask(silhouettes.frames[frame].packed, size), rendered = renderPlate(plate, camera, frame), v = frames[frame].data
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
const report = { shot, evidence: JSON.parse(evidenceJson), silhouettes: JSON.parse(silhouetteJson), carve: carveJson ? JSON.parse(carveJson) : null, seconds: (performance.now() - started) / 1000,
  totals: { area: total('area'), missed: total('missed'), matched: total('matched'), unknown: total('unknown') }, per, layers }
console.log(JSON.stringify({ evidence: report.evidence, silhouettes: report.silhouettes, carve: report.carve, totals: report.totals, seconds: report.seconds.toFixed(0) }))
for (const f of per.filter(f => f.frame % 16 === 8)) console.log(JSON.stringify(f))
if (reportFile) await writeFile(reportFile, JSON.stringify(report))
if (dump) {
  // Raw stage outputs for follow-up experiments: silhouettes one packed mask per frame, plate as BGR float.
  await writeFile(`${dump}/silhouettes.bin`, Buffer.concat(silhouettes.frames.map(f => Buffer.from(f.packed))))
  await writeFile(`${dump}/plate.f32`, Buffer.from(plate.data.buffer))
  await writeFile(`${dump}/plate-count.u16`, Buffer.from(plate.count.buffer))
  await writeFile(`${dump}/scene.json`, JSON.stringify({ atlas: plate.atlas, width, height, frames: frames.length }))
}
