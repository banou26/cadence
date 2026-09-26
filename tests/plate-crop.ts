import { readFile, readdir } from 'node:fs/promises'
import { IMREAD_UNCHANGED, decodeImage, initOpenCV } from '@banou/opencv-wasm'
import { writePreview } from '../src/io.ts'
import { frameOffset } from '../src/pixel-drawings.ts'
await initOpenCV()
// Usage: node --import tsx tests/plate-crop.ts <out.png> <frame> <x0> <y0> <w> <h> <scale> <run folder>...
// Each run's exported plate over one frame's box, scaled, side by side, magenta where the plate is unknown: how
// runs differ on scenery behind the layers, which the rebuild never shows.
const [out, ...rest] = process.argv.slice(2), [t, x0, y0, w, h, k] = rest.slice(0, 6).map(Number), dirs = rest.slice(6)
const gap = 6, W = dirs.length * (w * k + gap), image = new Uint8Array(W * h * k * 3).fill(255)
for (const [n, dir] of dirs.entries()) {
  const cels = JSON.parse(await readFile(`${dir}/${(await readdir(dir)).find(f => /^pixel-cels-.+\.json$/.test(f))}`, 'utf8'))
  using plate = decodeImage(new Uint8Array(await readFile(`${dir}/${cels.plate}`)), IMREAD_UNCHANGED)
  const d = plate.data16U.slice(), o = frameOffset({ width: 0, height: 0, positions: cels.camera }, cels.atlas, t)
  for (let y = 0; y < h * k; y++) for (let x = 0; x < w * k; x++) {
    const a = (Math.floor(y / k) + y0 + o.y) * cels.atlas.width + Math.floor(x / k) + x0 + o.x, q = a * 4, p = (y * W + n * (w * k + gap) + x) * 3
    image.set(d[q + 3] ? [d[q] / 257, d[q + 1] / 257, d[q + 2] / 257] : [200, 0, 200], p)
  }
}
await writePreview(out, W, h * k, image)
