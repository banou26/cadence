// Usage: node --import tsx tests/reference/street-layerview.ts <run folder> <frame...>
// Pictures of a street-busy run's animated layer (layer/f<t>.png, 16-bit straight RGBA) over flat magenta at half size,
// so any sky, forest or snow the layer carries shows against a colour the shot never has.
import { readFileSync } from 'node:fs'
import { IMREAD_UNCHANGED, decodeImage, initOpenCV } from '@banou/opencv-wasm'
import { pictures, writeRgb } from './street-common.ts'

await initOpenCV()
const [dir, ...frames] = process.argv.slice(2), label = dir.split('/').filter(Boolean).at(-1)!.slice(0, 3)
for (const t of frames.map(Number)) {
  using decoded = decodeImage(new Uint8Array(readFileSync(`${dir}/layer/f${t}.png`)), IMREAD_UNCHANGED)
  const s = decoded.data16U, w = decoded.cols >> 1, h = decoded.rows >> 1, rgb = new Uint8Array(w * h * 3), magenta = [255, 0, 255]
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const k = ((2 * y) * decoded.cols + 2 * x) * 4, a = s[k + 3] / 65535, o = (y * w + x) * 3
    // stored BGRA
    for (let c = 0; c < 3; c++) rgb[o + c] = Math.round(a * s[k + 2 - c] / 257 + (1 - a) * magenta[c])
  }
  await writeRgb(`${pictures}/layer-${label}-f${t}.png`, w, h, rgb)
  console.log(`${pictures}/layer-${label}-f${t}.png`)
}
