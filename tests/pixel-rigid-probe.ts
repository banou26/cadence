import { existsSync } from 'node:fs'
import { readFile, writeFile } from 'node:fs/promises'
import { initOpenCV } from '@banou/opencv-wasm'
import { discoverFrames, readFrame, writePreview } from '../src/io.ts'
import { pixelFrame, type PixelFrame } from '../src/pixel-frame.ts'
import { measureCameraPath, packMask, type MeasuredCamera, type PixelFrameSource, type SceneSilhouettes } from '../src/pixel-layers.ts'
import { buildScenePlates } from '../src/pixel-refine.ts'
import { measureScenePlanes, orderPlanes, renderCover, renderScene, rigidPaths } from '../src/pixel-rigid.ts'

// Usage: node --import tsx tests/pixel-rigid-probe.ts <shot> <camera-cache.json> <out prefix> [frame] ['<rigid options json>']
// Writes <prefix>-atlas-<k>.png (the layer's plate where it covers; elsewhere green only its motion explains,
// red only the camera's, black neither or both), <prefix>-frame-<k>.png (the frame, cover tinted green) and
// <prefix>-scene.png (frame, scene without drawings, residual: gray under 6 codes, orange 6 to 20, red over 20).
await initOpenCV()
const [shot, cameraFile, prefix, frameText = '40', optionsJson = '{}'] = process.argv.slice(2)
const paths = await discoverFrames(`work/shots/${shot}`), frames: PixelFrame[] = []
for (const path of paths) frames.push(pixelFrame(await readFrame(path)))
const source: PixelFrameSource = { count: frames.length, width: frames[0].width, height: frames[0].height, frame: async index => frames[index] }
let camera: MeasuredCamera
if (existsSync(cameraFile)) camera = JSON.parse(await readFile(cameraFile, 'utf8'))
else { camera = await measureCameraPath(source); await writeFile(cameraFile, JSON.stringify(camera)) }
const found = rigidPaths(camera), frame = Number(frameText), { width, height } = source
console.log('rigid tracks', found.map(f => ({ measured: f.measured, first: f.steps.slice(0, 3).map(s => [s.dx.toFixed(2), s.dy.toFixed(2)]) })))
// The planes back to front, their plates from where nothing nearer hides them.
let started = performance.now()
const measured = await measureScenePlanes(source, camera, orderPlanes(camera, found), JSON.parse(optionsJson))
console.log(`planes ${((performance.now() - started) / 1000).toFixed(1)} s`)
started = performance.now()
const none = packMask(new Uint8Array(width * height))
const empty: SceneSilhouettes = { width, height, options: {}, frames: frames.map(() => ({ packed: none, area: 0, components: [] })) }
const { plate, layers } = await buildScenePlates(source, camera, empty, measured, { mattes: false })
console.log(`plates ${((performance.now() - started) / 1000).toFixed(1)} s`)
for (const [k, layer] of layers.entries()) {
  const covered = layer.cover.reduce((s, v) => s + v, 0)
  console.log(`layer ${k}: ${layer.backdrop ? 'backdrop, ' : layer.camera ? 'camera plane, ' : ''}speed ${layer.depth.toFixed(2)}, baselines ${layer.baselines.join(' ')}, atlas ${layer.atlas.width}x${layer.atlas.height}, cover ${covered} (${(covered / layer.cover.length * 100).toFixed(1)}%)`)
  const { atlas, cover, own, back } = layer, image = new Uint8Array(atlas.width * atlas.height * 3), plate = layer.plate!
  for (let a = 0; a < cover.length; a++) {
    const color = cover[a] && plate.count[a] ? [0, 1, 2].map(c => plate.data[a * 3 + c]) : own[a] > back[a] ? [0, 180, 0] : back[a] > own[a] ? [0, 0, 150] : [0, 0, 0]
    for (let c = 0; c < 3; c++) image[a * 3 + c] = Math.max(0, Math.min(255, Math.round(color[c])))
  }
  await writePreview(`${prefix}-atlas-${k}.png`, atlas.width, atlas.height, image)
  const pixels = frames[frame], mask = renderCover(layer, frame), out = new Uint8Array(width * height * 3)
  for (let p = 0; p < mask.length; p++) for (let c = 0; c < 3; c++) out[p * 3 + c] = Math.round(mask[p] ? pixels.data[p * 3 + c] * .5 + (c === 1 ? 110 : 0) : pixels.data[p * 3 + c])
  await writePreview(`${prefix}-frame-${k}.png`, width, height, out)
}
const scene = renderScene(plate, camera, layers, frame), pixels = frames[frame], image = new Uint8Array(width * 3 * height * 3)
let over6 = 0, over20 = 0, unknown = 0
for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
  const p = y * width + x, q = p * 3, r = Math.max(...[0, 1, 2].map(c => Math.abs(pixels.data[q + c] - scene.data[q + c])))
  if (!scene.known[p]) unknown++; else if (r > 20) over20++; else if (r > 6) over6++
  const residual = !scene.known[p] ? [120, 40, 110] : r > 20 ? [0, 0, 230] : r > 6 ? [0, 140, 255] : [70, 70, 70]
  for (let c = 0; c < 3; c++) {
    image[(y * width * 3 + x) * 3 + c] = Math.round(pixels.data[q + c])
    image[(y * width * 3 + width + x) * 3 + c] = Math.max(0, Math.min(255, Math.round(scene.data[q + c])))
    image[(y * width * 3 + 2 * width + x) * 3 + c] = residual[c]
  }
}
console.log(`frame ${frame}: unknown ${unknown}, 6 to 20 codes ${over6}, over 20 codes ${over20}`)
await writePreview(`${prefix}-scene.png`, width * 3, height, image)
