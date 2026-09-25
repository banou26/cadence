import { readFile } from 'node:fs/promises'
import { initOpenCV } from '@banou/opencv-wasm'
import { discoverFrames, readFrame, writePreview } from '../src/io.ts'
import { pixelFrame, pixelLuma } from '../src/pixel-frame.ts'
import { ARRIVE, LEAVE, drawingInk, frameOffset } from '../src/pixel-drawings.ts'
import type { MeasuredCamera } from '../src/pixel-layers.ts'
import { loadEvidence } from './evidence-dump.ts'
// Usage: node --import tsx tests/pixel-ink-view.ts <shot> <camera-cache.json> <dump directory> <frame> <x> <y> <width> <height> <out.png>
// One frame's ink over a box, beside the source: red ink that arrived at the pixel's last change, blue ink that leaves at
// its next change, magenta both; yellow a change on either side that is not ink; dark where the pixel never changed.
// Prints how many pixels of the box fall in each class, and the pairs the box's last and next changes sit at.
await initOpenCV()
const [shot, cameraFile, dump, frameText, bx, by, bw, bh, out] = process.argv.slice(2), frame = Number(frameText)
const camera: MeasuredCamera = JSON.parse(await readFile(cameraFile, 'utf8')), evidence = await loadEvidence(dump, camera)
const paths = await discoverFrames(`work/shots/${shot}`), pixels = pixelFrame(await readFrame(paths[frame]))
const luma = Uint8Array.from(pixelLuma(pixels), v => Math.max(0, Math.min(255, Math.round(v))))
const { width, height } = pixels, size = width * height, { atlas, pairs } = evidence, offset = frameOffset(evidence.camera, atlas, frame)
const ink = drawingInk(evidence, frame, 'either', 0, { radius: 0, fraction: .3 }, 1, 'never', 0, { luma, tolerance: 12 })
const lastPair = new Int16Array(size).fill(-1), nextPair = new Int16Array(size).fill(-1)
for (let pair = 0; pair < pairs.length; pair++) {
  const { indices } = pairs[pair]
  for (let i = 0; i < indices.length; i++) {
    const ay = Math.floor(indices[i] / atlas.width), x = indices[i] - ay * atlas.width - offset.x, y = ay - offset.y
    if (x < 0 || y < 0 || x >= width || y >= height) continue
    const p = y * width + x
    if (pair < frame) lastPair[p] = pair
    else if (nextPair[p] < 0) nextPair[p] = pair
  }
}
const x0 = Number(bx), y0 = Number(by), w = Number(bw), h = Number(bh), image = new Uint8Array(w * 2 * h * 3)
const counts = { arrive: 0, leave: 0, both: 0, change: 0, still: 0 }, lasts = new Map<number, number>(), nexts = new Map<number, number>()
for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
  const p = (y0 + j) * width + x0 + i, o = (j * w * 2 + i) * 3, e = o + w * 3, f = ink[p]
  for (let c = 0; c < 3; c++) image[o + c] = pixels.data[p * 3 + c]
  const gray = luma[p] * .3, changed = lastPair[p] >= 0 || nextPair[p] >= 0
  const kind = f & ARRIVE && f & LEAVE ? 'both' : f & ARRIVE ? 'arrive' : f & LEAVE ? 'leave' : changed ? 'change' : 'still'
  counts[kind]++
  if (lastPair[p] >= 0) lasts.set(lastPair[p], (lasts.get(lastPair[p]) ?? 0) + 1)
  if (nextPair[p] >= 0) nexts.set(nextPair[p], (nexts.get(nextPair[p]) ?? 0) + 1)
  image.set({ both: [255, 0, 255], arrive: [0, 0, 255], leave: [255, 80, 0], change: [0, 170, 200], still: [gray, gray, gray] }[kind], e)
}
await writePreview(out, w * 2, h, image)
const top = (m: Map<number, number>) => [...m].sort((a, b) => b[1] - a[1]).slice(0, 6).map(([k, v]) => `${k}:${v}`).join(' ')
console.log(JSON.stringify(counts), `last change at pairs ${top(lasts)}; next at ${top(nexts)}`)
