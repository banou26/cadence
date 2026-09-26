import { readFile, readdir } from 'node:fs/promises'
import { IMREAD_UNCHANGED, decodeImage, initOpenCV } from '@banou/opencv-wasm'
import { frameOffset } from '../../src/pixel-drawings.ts'
// Usage: node --import tsx tests/reference/score.ts <reference directory> <run folder> <frame>...
// A pipeline run's layers against the hand made reference (tests/reference/sheet.ts's frame label maps). Per key
// frame, each pixel the run gives to the topmost of its cels shown there whose alpha is over one half (the cels
// in their export order, the last on top; nearest atlas pixel), else to its plate. Printed per frame and summed:
// how the reference's labels spread over the run's layers, and two scores. Drawing or scenery: the share of the
// frame's pixels on the right side of that line (a reference character in some cel, reference scenery in the plate).
// Per character: the share of its pixels in the run layer that holds most of them, and of that layer's pixels how
// many are that character, so one layer holding two characters shows as each character whole but the layer mixed.
await initOpenCV()
const [reference, run, ...frameTexts] = process.argv.slice(2)
const names = ['', 'scenery', 'woman', 'girl', 'green', 'red', 'armored', 'hood']
const file = (await readdir(run)).find(f => /^pixel-cels-.+\.json$/.test(f))!
const cels = JSON.parse(await readFile(`${run}/${file}`, 'utf8')), atlas = cels.atlas
const camera = { width: 1920, height: 1080, positions: cels.camera as { dx: number; dy: number }[] }
const shown: { layer: number; first: number; last: number; x: number; y: number; width: number; height: number; alpha: Uint16Array }[] = []
for (const cel of cels.cels) {
  using image = decodeImage(new Uint8Array(await readFile(`${run}/${cel.file}`)), IMREAD_UNCHANGED)
  shown.push({ layer: cel.layer, first: cel.first, last: cel.last, x: cel.atlas.x, y: cel.atlas.y, width: image.cols, height: image.rows, alpha: image.data16U.filter((_, k) => k % 4 === 3) })
}
const layers = [...new Set(shown.map(c => c.layer))].sort((a, b) => a - b), columns = ['plate', ...layers.map(l => `L${l}`)]
const total = names.map(() => new Array(columns.length).fill(0))
const report = (title: string, table: number[][]) => {
  console.log(title)
  console.log(`  ${'reference'.padEnd(10)}${columns.map(c => c.padStart(9)).join('')}`)
  for (let l = 1; l < names.length; l++) {
    const row = table[l], n = row.reduce((a, b) => a + b, 0)
    if (!n) continue
    console.log(`  ${names[l].padEnd(10)}${row.map(v => `${(100 * v / n).toFixed(1)}%`.padStart(9)).join('')}  (${n})`)
  }
  let right = 0, all = 0
  for (let l = 1; l < names.length; l++) for (let c = 0; c < columns.length; c++) { all += table[l][c]; if ((l === 1) === (c === 0)) right += table[l][c] }
  console.log(`  drawing or scenery right: ${(100 * right / all).toFixed(2)}% of ${all}`)
  for (let l = 2; l < names.length; l++) {
    const row = table[l], n = row.reduce((a, b) => a + b, 0)
    if (!n) continue
    let best = 1
    for (let c = 2; c < columns.length; c++) if (row[c] > row[best]) best = c
    const held = table.reduce((s, r) => s + r[best], 0)
    console.log(`  ${names[l]}: ${(100 * row[best] / n).toFixed(1)}% in ${columns[best]}, which is ${(100 * row[best] / held).toFixed(1)}% ${names[l]}`)
  }
}
for (const t of frameTexts.map(Number)) {
  const labels = new Uint8Array((await readFile(`${reference}/frames/f${t}.labels.bin`)).buffer), offset = frameOffset(camera, atlas, t)
  const table = names.map(() => new Array(columns.length).fill(0)), owner = new Int16Array(camera.width * camera.height).fill(-1)
  for (const cel of shown) {
    if (cel.first > t || cel.last < t) continue
    for (let v = 0; v < cel.height; v++) for (let u = 0; u < cel.width; u++) {
      if (cel.alpha[v * cel.width + u] <= 32767) continue
      const x = cel.x + u - offset.x, y = cel.y + v - offset.y
      if (x >= 0 && y >= 0 && x < camera.width && y < camera.height) owner[y * camera.width + x] = cel.layer
    }
  }
  for (let p = 0; p < labels.length; p++) {
    const l = labels[p]
    if (!l) continue
    const c = owner[p] < 0 ? 0 : 1 + layers.indexOf(owner[p])
    table[l][c]++; total[l][c]++
  }
  report(`frame ${t}`, table)
}
if (frameTexts.length > 1) report('all frames', total)
