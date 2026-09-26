import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { initOpenCV } from '@banou/opencv-wasm'
import { discoverFrames, readFrame, writePreview } from '../../src/io.ts'
import { pixelFrame, type PixelFrame } from '../../src/pixel-frame.ts'
// Usage: node --import tsx tests/reference/motion.ts <shot> <camera dump directory> <out directory> [threshold]
// Where the shot changes in the world, for building its reference by hand: every frame read at its world points at
// the camera's exact position (bilinear, as the still carve reads it), and each world point seen by two consecutive
// frames marked changed when its luma or either chroma moved more than `threshold` codes (10). Scenery held in the
// world reads the same frame to frame, so what changes is a layer getting a new drawing or moving. Writes the
// changed points per pair (packed, pair by pair, `changes.bin`), how many pairs changed each point over the world's
// first frame read (`heat.png`, dim scenery, then yellow to red), and per 32 pixel cell and pair the changed count
// (`cells.json`). The camera comes from a DUMP_FINAL directory (camera.json, atlas.json).
await initOpenCV()
const [shot, cameraDir, out, thresholdText = '10'] = process.argv.slice(2), threshold = Number(thresholdText)
const camera = JSON.parse(await readFile(`${cameraDir}/camera.json`, 'utf8')), atlas = JSON.parse(await readFile(`${cameraDir}/atlas.json`, 'utf8'))
const paths = await discoverFrames(`work/shots/${shot}`), count = paths.length, W = atlas.width, H = atlas.height, points = W * H
await mkdir(out, { recursive: true })
/** Luma and the two chroma differences of frame t at every world point it sees, NaN elsewhere. */
function worldRead(frame: PixelFrame, t: number) {
  const { width, height, data } = frame, { dx, dy } = camera.positions[t], y = new Float32Array(points).fill(NaN), b = new Float32Array(points), r = new Float32Array(points)
  for (let v = 0; v < H; v++) {
    const gy = v + atlas.y + dy, iy = Math.floor(gy), ay = gy - iy
    if (iy < 0 || iy + 1 >= height) continue
    for (let u = 0; u < W; u++) {
      const gx = u + atlas.x + dx, ix = Math.floor(gx), ax = gx - ix
      if (ix < 0 || ix + 1 >= width) continue
      const q = (iy * width + ix) * 3, q10 = q + 3, q01 = q + width * 3, q11 = q01 + 3
      const w00 = (1 - ax) * (1 - ay), w10 = ax * (1 - ay), w01 = (1 - ax) * ay, w11 = ax * ay, a = v * W + u
      const cb = w00 * data[q] + w10 * data[q10] + w01 * data[q01] + w11 * data[q11]
      const cg = w00 * data[q + 1] + w10 * data[q10 + 1] + w01 * data[q01 + 1] + w11 * data[q11 + 1]
      const cr = w00 * data[q + 2] + w10 * data[q10 + 2] + w01 * data[q01 + 2] + w11 * data[q11 + 2]
      const l = .0722 * cb + .7152 * cg + .2126 * cr
      y[a] = l; b[a] = cb - l; r[a] = cr - l
    }
  }
  return { y, b, r }
}
const packedSize = Math.ceil(points / 8), changes = new Uint8Array(packedSize * (count - 1)), heat = new Uint16Array(points), base = new Float32Array(points * 3).fill(NaN)
const cellsX = Math.ceil(W / 32), cellsY = Math.ceil(H / 32), cells: number[][] = []
let previous = worldRead(pixelFrame(await readFrame(paths[0])), 0)
const keepBase = (frame: PixelFrame, t: number) => {
  const { width, height, data } = frame, { dx, dy } = camera.positions[t]
  for (let v = 0; v < H; v++) for (let u = 0; u < W; u++) {
    const a = v * W + u
    if (!Number.isNaN(base[a * 3])) continue
    const x = Math.round(u + atlas.x + dx), y = Math.round(v + atlas.y + dy)
    if (x < 0 || y < 0 || x >= width || y >= height) continue
    for (let c = 0; c < 3; c++) base[a * 3 + c] = data[(y * width + x) * 3 + c]
  }
}
keepBase(pixelFrame(await readFrame(paths[0])), 0)
for (let t = 1; t < count; t++) {
  const frame = pixelFrame(await readFrame(paths[t])), next = worldRead(frame, t), pair = t - 1, grid = new Array(cellsX * cellsY).fill(0)
  keepBase(frame, t)
  for (let a = 0; a < points; a++) {
    const y0 = previous.y[a], y1 = next.y[a]
    if (Number.isNaN(y0) || Number.isNaN(y1)) continue
    if (Math.abs(y1 - y0) <= threshold && Math.abs(next.b[a] - previous.b[a]) <= threshold && Math.abs(next.r[a] - previous.r[a]) <= threshold) continue
    changes[pair * packedSize + (a >> 3)] |= 128 >> (a & 7)
    heat[a]++
    const u = a % W, v = (a - u) / W
    grid[(v >> 5) * cellsX + (u >> 5)]++
  }
  cells.push(grid)
  previous = next
  if (t % 20 === 0) console.log(`pair ${pair}`)
}
await writeFile(`${out}/changes.bin`, changes)
await writeFile(`${out}/cells.json`, JSON.stringify({ atlas, cell: 32, columns: cellsX, rows: cellsY, threshold, pairs: cells }))
const image = new Uint8Array(points * 3)
for (let a = 0; a < points; a++) {
  const n = heat[a], g = Number.isNaN(base[a * 3]) ? 0 : (base[a * 3] + base[a * 3 + 1] + base[a * 3 + 2]) / 3 * .45
  // BGR: dim grey scenery, one change yellow, many red.
  image.set(!n ? [g, g, g] : [0, Math.max(0, 255 - n * 12), 255], a * 3)
}
await writePreview(`${out}/heat.png`, W, H, image)
console.log(`${count - 1} pairs, threshold ${threshold}, changed point-pairs ${heat.reduce((s, n) => s + n, 0)}`)
