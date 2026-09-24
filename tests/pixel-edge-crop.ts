import { initOpenCV } from '@banou/opencv-wasm'
import { readFile } from 'node:fs/promises'
import { discoverFrames, readFrame, writePreview } from '../src/io.ts'
import { pixelFrame } from '../src/pixel-frame.ts'
import { unpackMask } from '../src/pixel-layers.ts'

// Usage: node --import tsx tests/pixel-edge-crop.ts <shot> <frame> <x> <y> <w> <h> <zoom> <dump directory> <out.png>
// Side by side at integer zoom: source, silhouette over checkerboard, silhouette edge over source.
await initOpenCV()
const [shot, frameText, xs, ys, ws, hs, zs, dump, out] = process.argv.slice(2)
const [frame, x0, y0, w, h, zoom] = [frameText, xs, ys, ws, hs, zs].map(Number)
const paths = await discoverFrames(`work/shots/${shot}`), pixels = pixelFrame(await readFrame(paths[frame]))
const { width, height } = pixels, bytes = Math.ceil(width * height / 8)
const mask = unpackMask(new Uint8Array(await readFile(`${dump}/silhouettes.bin`)).subarray(frame * bytes, (frame + 1) * bytes), width * height)
const image = new Uint8Array(w * zoom * 3 * h * zoom * 3), rowWidth = w * zoom * 3
for (let y = 0; y < h * zoom; y++) for (let x = 0; x < w * zoom; x++) {
  const sx = x0 + Math.floor(x / zoom), sy = y0 + Math.floor(y / zoom), p = sy * width + sx, q = p * 3
  const inside = mask[p], checker = ((x >> 3) + (y >> 3)) % 2 ? 96 : 64
  const edge = inside && (!mask[p - 1] || !mask[p + 1] || !mask[p - width] || !mask[p + width])
  for (let k = 0; k < 3; k++) {
    image[(y * rowWidth + x) * 3 + k] = pixels.data[q + k]
    image[(y * rowWidth + w * zoom + x) * 3 + k] = inside ? pixels.data[q + k] : checker
    image[(y * rowWidth + 2 * w * zoom + x) * 3 + k] = edge ? [255, 255, 0][k] : pixels.data[q + k] * (inside ? 1 : .55)
  }
}
await writePreview(out, rowWidth, h * zoom, image)
