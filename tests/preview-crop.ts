import { readFile } from 'node:fs/promises'
import { initOpenCV } from '@banou/opencv-wasm'
import { writePreview } from '../src/io.ts'
import { CV_8UC3, decodeImage, IMREAD_COLOR } from '@banou/opencv-wasm'
// Usage: node --import tsx tests/preview-crop.ts <in.png> <out.png> <x> <y> <w> <h> [scale]
// Crops a preview PNG (nearest neighbour upscale by an integer scale) so a detail can be looked at.
await initOpenCV()
const [input, output, ...rest] = process.argv.slice(2), [x0, y0, w, h, scale = 1] = rest.map(Number)
using image = decodeImage(await readFile(input), IMREAD_COLOR)
const src = image.data, W = image.cols, out = new Uint8Array(w * scale * h * scale * 3)
for (let y = 0; y < h * scale; y++) for (let x = 0; x < w * scale; x++) {
  const sx = x0 + Math.floor(x / scale), sy = y0 + Math.floor(y / scale)
  for (let c = 0; c < 3; c++) out[(y * w * scale + x) * 3 + c] = src[(sy * W + sx) * 3 + c]
}
void CV_8UC3
await writePreview(output, w * scale, h * scale, out)
