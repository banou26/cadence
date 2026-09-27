// Usage: node --import tsx tests/reference/street-view.ts seg <seg dir name> <frame...> | mask <masks dir> <frame...>
// Pictures for the street- track, into the track's picture folder: a frame dimmed with a soft segmenter map (seg) or a
// candidate's animated mask (mask, f<t>.mask.bin, nonzero animated) shown in red, at half size.
import { readFileSync } from 'node:fs'
import { initOpenCV } from '@banou/opencv-wasm'
import { H, W, pictures, readRgba, streetDir, writeRgb } from './street-common.ts'

await initOpenCV()
const [kind, dir, ...frames] = process.argv.slice(2)
for (const t of frames.map(Number)) {
  const rgba = readRgba(t), map = kind === 'seg' ? readFileSync(`${streetDir}/seg/${dir}/f${t}.mean.bin`) : readFileSync(`${dir}/f${t}.mask.bin`)
  const w = W / 2, h = H / 2, rgb = new Uint8Array(w * h * 3)
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const p = (2 * y) * W + 2 * x, q = (y * w + x) * 3, v = kind === 'seg' ? map[p] / 255 : Number(map[p] > 0)
    for (let c = 0; c < 3; c++) rgb[q + c] = rgba[p * 4 + c] * (1 - .6 * v)
    rgb[q] = Math.min(255, rgb[q] + 180 * v)
  }
  const name = kind === 'seg' ? `seg-${dir}-f${t}` : `mask-${dir.split('/').filter(Boolean).at(-1)}-f${t}`
  await writeRgb(`${pictures}/${name}.png`, w, h, rgb)
  console.log(`${pictures}/${name}.png`)
}
