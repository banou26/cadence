import { readFile } from 'node:fs/promises'
import { IMREAD_UNCHANGED, decodeImage, initOpenCV } from '@banou/opencv-wasm'
import { discoverFrames, readFrame, writePreview } from '../src/io.ts'
import { unpackMask } from '../src/pixel-layers.ts'
// Usage: node --import tsx tests/pixel-gap-view.ts <shot> <frame> <dump directory> <atlas x> <atlas y> <width> <height> <out.png>
// Source, source with the silhouette tinted, and the exported plate, side by side over one atlas box.
await initOpenCV()
const [shot, frameText, dump, bx, by, bw, bh, out] = process.argv.slice(2), frame = Number(frameText), dir = 'test/out/layers-market-pan/diagnostics'
const cels = JSON.parse(await readFile(`${dir}/pixel-cels-${shot}.json`, 'utf8')), atlas = cels.atlas, position = cels.camera[frame]
const scene = JSON.parse(await readFile(`${dump}/scene.json`, 'utf8')), { width, height } = scene, size = width * height
const paths = await discoverFrames(`work/shots/${shot}`), source = await readFrame(paths[frame])
const bytes = await readFile(`${dump}/silhouettes.bin`)
// Packed masks are one bit per pixel, frames back to back.
const packedSize = Math.ceil(size / 8), mask = unpackMask(new Uint8Array(bytes.buffer, bytes.byteOffset + frame * packedSize, packedSize), size)
using plateMat = decodeImage(new Uint8Array(await readFile(`${dir}/${cels.plate}`)), IMREAD_UNCHANGED)
const plate = plateMat.data16U, w = Number(bw), h = Number(bh), image = new Uint8Array(w * 3 * h * 3)
for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
  const u = Number(bx) + i, v = Number(by) + j, x = Math.round(u + atlas.x + position.dx), y = Math.round(v + atlas.y + position.dy)
  const inFrame = x >= 0 && y >= 0 && x < width && y < height, p = y * width + x, a = v * atlas.width + u
  for (let c = 0; c < 3; c++) {
    const s = inFrame ? source.data[p * 3 + c] / 257 : 0
    image[(j * w * 3 + i) * 3 + c] = s
    image[(j * w * 3 + w + i) * 3 + c] = inFrame && mask[p] ? (c === 1 ? Math.min(255, s * .5 + 110) : s * .5) : s
    image[(j * w * 3 + 2 * w + i) * 3 + c] = plate[a * 4 + 3] ? plate[a * 4 + c] / 257 : (c === 1 ? 0 : 120)
  }
}
await writePreview(out, w * 3, h, image)
