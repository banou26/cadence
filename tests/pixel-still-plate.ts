import { readFile } from 'node:fs/promises'
import { initOpenCV } from '@banou/opencv-wasm'
import { discoverFrames, readFrame, writePreview } from '../src/io.ts'
import { pixelFrame } from '../src/pixel-frame.ts'
import { buildLayerPlate, unpackMask, type MeasuredCamera, type SceneSilhouettes } from '../src/pixel-layers.ts'
import { layerFrames } from '../src/pixel-frames.ts'
import { renderPlate } from '../src/pixel-plate.ts'
import { createPool } from '../src/pixel-pool.ts'
import { growSilhouettes, releaseHeldScenery } from '../src/pixel-refine.ts'
import { carveStill, heldPlate } from '../src/pixel-still.ts'
import { loadEvidence } from './evidence-dump.ts'
// Usage: node --import tsx tests/pixel-still-plate.ts <shot> <dump directory> '<options json>'
// What the scene plate makes of the still carve, from a scene driver dump (DUMP=): the silhouettes before it,
// after it, and after a growth against the plate built from the carved ones, each with the plate the
// driver would build. Per stage, over every frame, the pixels
// outside the silhouettes the plate misses by more than 12 and 20 codes (the review's over12 and over20),
// how many of those the carve took, the pixels the plate does not know, and the layers and drawings the
// silhouettes make (`layerFrames`). With options.release, the driver's release step after the growth too. With options.views: [frames] and
// options.out, each stage writes those frames with the misses over 12 red where the carve took them and orange
// elsewhere, the silhouettes green; and prints, for the carved misses, how far the source and the plate lie
// from the held plate the carve matched them to.
await initOpenCV()
const [shot, dump, optionsJson = '{}'] = process.argv.slice(2), options = JSON.parse(optionsJson)
const camera: MeasuredCamera = JSON.parse(await readFile(`${dump}/camera.json`, 'utf8')), evidence = await loadEvidence(dump, camera)
const paths = await discoverFrames(`work/shots/${shot}`), { width, height } = camera, size = width * height, packedSize = Math.ceil(size / 8)
const frames = await Promise.all(paths.map(async path => pixelFrame(await readFrame(path))))
const pool = await createPool()
await pool.setFrames(frames)
const source = pool.source, bytes = await readFile(`${dump}/silhouettes.bin`)
const before: SceneSilhouettes = { width, height, options: { minimumArea: options.minimumArea ?? 800 }, frames: paths.map((_, t) => {
  const packed = new Uint8Array(bytes.buffer, bytes.byteOffset + t * packedSize, packedSize)
  return { packed, area: 0, components: [] }
}) }
const held = await heldPlate(source, camera, evidence.atlas, { pool, silhouettes: before })
const plateOf = (silhouettes: SceneSilhouettes) => buildLayerPlate(source, camera, silhouettes, { evidence, pool })
async function score(label: string, silhouettes: SceneSilhouettes, carvedFrom?: SceneSilhouettes) {
  const plate = await plateOf(silhouettes)
  let over12 = 0, over20 = 0, carved12 = 0, unknown = 0
  const perFrame: number[] = []
  for (let t = 0; t < frames.length; t++) {
    perFrame.push(over12)
    const mask = unpackMask(silhouettes.frames[t].packed, size), was = carvedFrom && unpackMask(carvedFrom.frames[t].packed, size), rendered = renderPlate(plate, camera, t), data = frames[t].data
    for (let p = 0; p < size; p++) {
      if (mask[p]) continue
      if (!rendered.known[p]) { unknown++; continue }
      const q = p * 3, e = Math.max(Math.abs(data[q] - rendered.data[q]), Math.abs(data[q + 1] - rendered.data[q + 1]), Math.abs(data[q + 2] - rendered.data[q + 2]))
      if (e > 12) { over12++; if (was?.[p]) carved12++ }
      if (e > 20) over20++
    }
    if (!options.views?.includes(t)) continue
    const image = new Uint8Array(size * 3), { x: ox, y: oy } = { x: -Math.round(camera.positions[t].dx) - held.atlas.x, y: -Math.round(camera.positions[t].dy) - held.atlas.y }
    const near = [0, 0, 0, 0], far = [0, 0, 0, 0]
    for (let p = 0; p < size; p++) {
      const q = p * 3, g = data[q + 1] * .35
      const e = rendered.known[p] ? Math.max(Math.abs(data[q] - rendered.data[q]), Math.abs(data[q + 1] - rendered.data[q + 1]), Math.abs(data[q + 2] - rendered.data[q + 2])) : 0
      image.set(mask[p] ? [g, g + 60, g] : e > 12 ? (was?.[p] ? [0, 0, 255] : [0, 150, 255]) : [g, g, g], q)
      if (mask[p] || e <= 12 || !was?.[p]) continue
      const x = p % width, y = (p - x) / width, a = (y + oy) * held.atlas.width + x + ox, h = held.luma[a]
      if (h < 0) continue
      const luma = (v: Float32Array, i: number) => .0722 * v[i] + .7152 * v[i + 1] + .2126 * v[i + 2]
      const source = Math.abs(luma(data, q) - h), rebuilt = Math.abs(luma(rendered.data, q) - h)
      const bin = (d: number) => d <= 6 ? 0 : d <= 12 ? 1 : d <= 24 ? 2 : 3
      near[bin(source)]++; far[bin(rebuilt)]++
    }
    console.log(`  frame ${t}: carved misses, source from the held plate by <=6/12/24/more ${near.join('/')}, the plate from it ${far.join('/')}`)
    await writePreview(`${options.out}-${label.replace(/\W+/g, '-')}-${t}.png`, width, height, image)
  }
  const layers = layerFrames(evidence, silhouettes).layers, spans = layers.map(l => l.drawings.reduce((n, d) => n + d.last - d.first + 1, 0))
  const lasting = (n: number) => spans.filter(s => s >= n).length
  console.log(`${label}: over12 ${over12}${carvedFrom ? ` (${carved12} carved)` : ''}, over20 ${over20}, unknown ${unknown}, ${layers.length} layers (${lasting(3)} over 3 frames or more, ${lasting(12)} over 12), ${layers.reduce((n, l) => n + l.drawings.length, 0)} drawings`)
  perFrame.push(over12)
  console.log(`  over12 by eight frames, in thousands: ${perFrame.slice(1).map((n, t) => n - perFrame[t]).reduce<number[]>((out, n, t) => { out[t >> 3] = (out[t >> 3] ?? 0) + n; return out }, []).map(n => (n / 1000).toFixed(0)).join(' ')}`)
  return plate
}
await score('before the still carve', before)
const carved = await carveStill(source, camera, evidence, before, { ...(options.still ?? {}), pool })
const plate = await score('after it', carved, before)
if (options.grow !== false) {
  const grown = await growSilhouettes(source, camera, carved, plate, { pool, ...(options.growOptions ?? {}) })
  console.log(`grown back ${grown.grown.reduce((n, g) => n + g, 0)} pixels`)
  await score('after a growth against its plate', grown, before)
  if (options.release) {
    const released = await releaseHeldScenery(source, evidence, grown, layerFrames(evidence, grown))
    await score('after the release', released, before)
  }
}
await pool.close()
