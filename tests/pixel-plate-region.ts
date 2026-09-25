import { readFile, readdir } from 'node:fs/promises'
import { IMREAD_UNCHANGED, decodeImage, initOpenCV } from '@banou/opencv-wasm'
import { discoverFrames, readFrame } from '../src/io.ts'
import { frameOffset } from '../src/pixel-drawings.ts'
// Usage: node --import tsx tests/pixel-plate-region.ts <mask json> <run folder>...
// How a run's exported plate holds a region of one frame: the mask json lists that frame's pixels ({ frame,
// pixels: [[x, y], ...] }), and per run it counts the pixels whose world point the plate knows, and of those the
// ones within 12 codes on every channel of the source frame there (the plate's nearest atlas pixel, so a
// sub-pixel edge can miss by a little), and the pixels a cel shown at the frame still covers (alpha over .5), for
// comparing runs on scenery the plate should hold and the layers should not.
await initOpenCV()
const [maskFile, ...runs] = process.argv.slice(2), mask = JSON.parse(await readFile(maskFile, 'utf8')) as { frame: number; pixels: [number, number][] }
for (const dir of runs) {
  const name = (await readdir(dir)).find(f => /^pixel-cels-.+\.json$/.test(f))!
  const cels = JSON.parse(await readFile(`${dir}/${name}`, 'utf8')), { atlas } = cels, camera = { width: 0, height: 0, positions: cels.camera }
  using plate = decodeImage(new Uint8Array(await readFile(`${dir}/${cels.plate}`)), IMREAD_UNCHANGED)
  const data = plate.data16U.slice(), frame = await readFrame((await discoverFrames(`work/shots/${cels.shot}`))[mask.frame]), scale = frame.data instanceof Uint16Array ? 1 / 257 : 1
  const offset = frameOffset(camera, atlas, mask.frame)
  const shown: { x: number; y: number; width: number; height: number; alpha: Uint16Array }[] = []
  for (const cel of cels.cels) {
    if (cel.first > mask.frame || cel.last < mask.frame) continue
    using image = decodeImage(new Uint8Array(await readFile(`${dir}/${cel.file}`)), IMREAD_UNCHANGED)
    shown.push({ x: cel.atlas.x, y: cel.atlas.y, width: image.cols, height: image.rows, alpha: image.data16U.filter((_, k) => k % 4 === 3) })
  }
  let known = 0, right = 0, layered = 0
  for (const [x, y] of mask.pixels) {
    const u = x + offset.x, v = y + offset.y, a = v * atlas.width + u, q = a * 4, p = (y * frame.width + x) * 3
    if (shown.some(c => u >= c.x && v >= c.y && u < c.x + c.width && v < c.y + c.height && c.alpha[(v - c.y) * c.width + u - c.x] > 32767)) layered++
    if (!data[q + 3]) continue
    known++
    if ([0, 1, 2].every(c => Math.abs(data[q + c] / 257 - frame.data[p + c] * scale) <= 12)) right++
  }
  const pct = (n: number) => `${(100 * n / mask.pixels.length).toFixed(1)}%`
  console.log(`${dir.split('/').pop()}: of ${mask.pixels.length} pixels, ${known} known (${pct(known)}), ${right} within 12 codes of the source (${pct(right)}), ${layered} in a cel (${pct(layered)})`)
}
