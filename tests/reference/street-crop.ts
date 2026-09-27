// Usage: node --import tsx tests/reference/street-crop.ts <label> <t> <x> <y> <size> <masks dir>...
// Full resolution crops of frame t at (x, y), size x size px, one panel per masks dir side by side: the frame, animated
// pixels tinted red with their outline in yellow, so what a layer carries (or leaves on the plate) shows pixel for pixel.
import { readFileSync } from 'node:fs'
import { initOpenCV } from '@banou/opencv-wasm'
import { W, pictures, readRgba, writeRgb } from './street-common.ts'

await initOpenCV()
const [label, tText, xText, yText, sizeText, ...dirs] = process.argv.slice(2)
const t = Number(tText), x0 = Number(xText), y0 = Number(yText), size = Number(sizeText), rgba = readRgba(t)
const out = new Uint8Array(size * dirs.length * size * 3), stride = size * dirs.length
dirs.forEach((dir, d) => {
  const mask = readFileSync(`${dir}/f${t}.mask.bin`)
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const p = (y0 + y) * W + x0 + x, o = (y * stride + d * size + x) * 3, on = mask[p] > 0
    const edge = on && (!mask[p - 1] || !mask[p + 1] || !mask[p - W] || !mask[p + W])
    for (let c = 0; c < 3; c++) out[o + c] = edge ? [255, 230, 0][c] : on ? Math.min(255, rgba[p * 4 + c] * .6 + (c === 0 ? 100 : 0)) : rgba[p * 4 + c]
  }
})
await writeRgb(`${pictures}/crop-${label}-f${t}-${x0}-${y0}.png`, stride, size, out)
console.log(`${pictures}/crop-${label}-f${t}-${x0}-${y0}.png`)
