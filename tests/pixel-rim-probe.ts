import { readFile } from 'node:fs/promises'
import { initOpenCV } from '@banou/opencv-wasm'
import { discoverFrames, readFrame, writePreview } from '../src/io.ts'
import { pixelFrame, type PixelFrame } from '../src/pixel-frame.ts'
import { rigidRim, type MeasuredCamera, type PixelFrameSource } from '../src/pixel-layers.ts'
import { measureScenePlanes, orderPlanes, renderCover, rigidPaths } from '../src/pixel-rigid.ts'

// Usage: node --import tsx tests/pixel-rim-probe.ts <shot> <camera.json> <frame> <out.png>
// The frame dimmed, the first-pass sliding covers tinted green (not the backdrop's), and the rim the evidence treats as occlusion in red.
await initOpenCV()
const [shot, cameraFile, frameText, out] = process.argv.slice(2), frame = Number(frameText)
const paths = await discoverFrames(`work/shots/${shot}`), frames: PixelFrame[] = []
for (const path of paths) frames.push(pixelFrame(await readFrame(path)))
const source: PixelFrameSource = { count: frames.length, width: frames[0].width, height: frames[0].height, frame: async index => frames[index] }
const camera = JSON.parse(await readFile(cameraFile, 'utf8')) as MeasuredCamera
const layers = await measureScenePlanes(source, camera, orderPlanes(camera, rigidPaths(camera)))
const rim = rigidRim(layers, frame, 2), cover = new Uint8Array(rim.length), pixels = frames[frame], image = new Uint8Array(rim.length * 3)
for (const layer of layers.filter(l => !l.backdrop)) { const own = renderCover(layer, frame); for (let p = 0; p < cover.length; p++) cover[p] |= own[p] }
for (let p = 0; p < rim.length; p++) {
  const color = rim[p] ? [40, 40, 255] : [0, 1, 2].map(c => pixels.data[p * 3 + c] * .6 + (cover[p] && c === 1 ? 60 : 0))
  for (let c = 0; c < 3; c++) image[p * 3 + c] = Math.min(255, color[c])
}
await writePreview(out, source.width, source.height, image)
