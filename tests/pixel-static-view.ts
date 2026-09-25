import { readFile } from 'node:fs/promises'
import { initOpenCV } from '@banou/opencv-wasm'
import { discoverFrames, readFrame, writePreview } from '../src/io.ts'
import { frameOffset } from '../src/pixel-drawings.ts'
import { pixelFrame } from '../src/pixel-frame.ts'
import { unpackMask, type MeasuredCamera } from '../src/pixel-layers.ts'
import { loadEvidence } from './evidence-dump.ts'
// Usage: node --import tsx tests/pixel-static-view.ts <shot> <dump directory> <window> <out prefix> <frame>...
// Per frame, the silhouettes of a scene driver dump (DUMP=) by how still each pixel stayed: green where no
// change event hit its world point in the `window` frames either side, red where one did, the frame dimmed
// outside the silhouettes. Prints the share of silhouette pixels that stayed still. With SPANS=1 each
// silhouette pixel is colored by the frames between the last change at its world point before the frame
// and the next after it: red under 7, orange under 16, yellow under 32, green under 64, blue beyond.
await initOpenCV()
const [shot, dump, windowText, out, ...frameTexts] = process.argv.slice(2), window = Number(windowText)
const camera: MeasuredCamera = JSON.parse(await readFile(`${dump}/camera.json`, 'utf8')), evidence = await loadEvidence(dump, camera), { atlas, pairs } = evidence
const paths = await discoverFrames(`work/shots/${shot}`), { width, height } = camera, size = width * height, packedSize = Math.ceil(size / 8)
const bytes = await readFile(`${dump}/silhouettes.bin`)
for (const t of frameTexts.map(Number)) {
  const mask = unpackMask(new Uint8Array(bytes.buffer, bytes.byteOffset + t * packedSize, packedSize), size), offset = frameOffset(camera, atlas, t)
  const stirred = new Uint8Array(size)
  for (let pair = Math.max(0, t - window); pair < Math.min(pairs.length, t + window); pair++) for (const a of pairs[pair].indices) {
    const ay = Math.floor(a / atlas.width), x = a - ay * atlas.width - offset.x, y = ay - offset.y
    if (x >= 0 && y >= 0 && x < width && y < height) stirred[y * width + x] = 1
  }
  // With SPANS=1: the last change before the frame and the next after it, per silhouette pixel.
  const last = new Int16Array(size).fill(-1), next = new Int16Array(size).fill(pairs.length)
  if (process.env.SPANS === '1') for (let pair = 0; pair < pairs.length; pair++) for (const a of pairs[pair].indices) {
    const ay = Math.floor(a / atlas.width), x = a - ay * atlas.width - offset.x, y = ay - offset.y
    if (x < 0 || y < 0 || x >= width || y >= height) continue
    const p = y * width + x
    if (pair < t) last[p] = pair; else if (next[p] === pairs.length) next[p] = pair
  }
  const pixels = pixelFrame(await readFrame(paths[t])), image = new Uint8Array(size * 3)
  let inside = 0, still = 0
  for (let p = 0; p < size; p++) {
    const v = pixels.data
    if (!mask[p]) { for (let c = 0; c < 3; c++) image[p * 3 + c] = v[p * 3 + c] * .4; continue }
    inside++; still += Number(!stirred[p])
    const g = v[p * 3 + 1] * .5
    if (process.env.SPANS === '1') {
      const span = next[p] - last[p]
      image.set(span < 7 ? [0, 0, 220] : span < 16 ? [0, 140, 255] : span < 32 ? [0, 230, 230] : span < 64 ? [0, 200, 0] : [230, 120, 0], p * 3)
    } else image.set(stirred[p] ? [g * .3, g * .3, 90 + g] : [g * .3, 90 + g, g * .3], p * 3)
  }
  await writePreview(`${out}-${t}.png`, width, height, image)
  console.log(`frame ${t}: ${(100 * still / Math.max(1, inside)).toFixed(1)}% of ${inside} silhouette pixels still within ${window} frames`)
}
