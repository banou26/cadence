import { readFile } from 'node:fs/promises'
import { initOpenCV } from '@banou/opencv-wasm'
import { discoverFrames, readFrame } from '../src/io.ts'
import { assembleCel, composeCels } from '../src/pixel-cels.ts'
import { pixelFrame, type PixelFrame } from '../src/pixel-frame.ts'
import { layerFrames } from '../src/pixel-frames.ts'
import type { MeasuredCamera, PixelFrameSource, SceneSilhouettes } from '../src/pixel-layers.ts'
import { renderPlate, type LayerPlate } from '../src/pixel-plate.ts'

// Usage: node --import tsx tests/pixel-cel-timing.ts <shot> <dump directory> <camera.json> <frame>
// Times assembling and composing the drawings shown at one frame, from a dump of the variants harness.
await initOpenCV()
const [shot, dump, cameraFile, frameText] = process.argv.slice(2), frame = Number(frameText)
const camera = JSON.parse(await readFile(cameraFile, 'utf8')) as MeasuredCamera, scene = JSON.parse(await readFile(`${dump}/scene.json`, 'utf8'))
const paths = await discoverFrames(`work/shots/${shot}`), cache = new Map<number, PixelFrame>()
const source: PixelFrameSource = { count: paths.length, width: scene.width, height: scene.height, frame: async i => { if (!cache.has(i)) cache.set(i, pixelFrame(await readFrame(paths[i]))); return cache.get(i)! } }
const bytes = Math.ceil(scene.width * scene.height / 8), packed = new Uint8Array(await readFile(`${dump}/silhouettes.bin`))
const silhouettes: SceneSilhouettes = { width: scene.width, height: scene.height, options: {}, frames: Array.from({ length: scene.frames }, (_, t) => ({ packed: packed.subarray(t * bytes, (t + 1) * bytes), area: 0, components: [] })) }
const evidenceBytes = await readFile(`${dump}/evidence.bin`), pairs = []
let at = 0
for (const n of scene.counts as number[]) {
  const indices = new Uint32Array(evidenceBytes.buffer.slice(evidenceBytes.byteOffset + at, evidenceBytes.byteOffset + at + n * 4)); at += n * 4
  const flags = evidenceBytes.subarray(at, at + n).slice(); at += n * 3
  pairs.push({ indices, flags })
}
const evidence = { camera, atlas: scene.atlas, dilation: 1, inkDilation: 0, pairs }
const plate: LayerPlate = { atlas: scene.atlas, data: new Float32Array((await readFile(`${dump}/plate.f32`)).buffer.slice(0)), count: new Uint16Array((await readFile(`${dump}/plate-count.u16`)).buffer.slice(0)) }
let started = performance.now()
const frames = layerFrames(evidence, silhouettes)
console.log(`layer frames ${((performance.now() - started) / 1000).toFixed(1)} s, shown at ${frame}: ${JSON.stringify(frames.frames[frame])}`)
const behind = (f: number) => renderPlate(plate, camera, f), cels = []
for (const [layer, drawing] of frames.frames[frame]) {
  started = performance.now()
  cels.push(await assembleCel(source, camera, scene.atlas, silhouettes, frames, layer, drawing, behind))
  console.log(`cel ${layer}:${drawing} (${frames.layers[layer].drawings[drawing].last - frames.layers[layer].drawings[drawing].first + 1} frames) ${((performance.now() - started) / 1000).toFixed(1)} s`)
}
started = performance.now()
composeCels(behind(frame), camera, scene.atlas, cels, frame)
console.log(`compose ${((performance.now() - started) / 1000).toFixed(1)} s`)
