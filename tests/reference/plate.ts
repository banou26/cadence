import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { initOpenCV } from '@banou/opencv-wasm'
import { discoverFrames, readFrame, writePreview, writeRgba } from '../../src/io.ts'
import { pixelFrame } from '../../src/pixel-frame.ts'
// Usage: node --import tsx tests/reference/plate.ts <shot> <camera directory> <motion directory> <zones.json> <out directory>
// The reference plate, built by hand's rules rather than the pipeline's: each world point's median over the frames
// where nothing can stand over it. A point is covered at frame t when it lies in a zone active at t (zones.json:
// { zones: [{ name, box: [u0, v0, u1, v1], from, to }] }, world boxes held by hand, e.g. the figures that never
// leave), or in the walkers' sweep: per world row, the span between the first and last point that changed over the
// pairs within `window` of t (tests/reference/motion.ts), grown by `grow` pixels, so a flat inside that does not
// change from one drawing to the next is covered with its edges. `sweep: [{ from, to, box, frozenAfter }]` names
// where and when that sweep applies; after `frozenAfter` the sweep of that frame stays (drawings that stopped).
// Writes plate.png (16-bit BGRA, alpha 0 where no frame is left), plate-known.png (known points, unknown magenta, black out
// of every frame's view) and plate.json (atlas, how many frames each point took).
await initOpenCV()
const [shot, cameraDir, motionDir, zonesFile, out] = process.argv.slice(2)
const camera = JSON.parse(await readFile(`${cameraDir}/camera.json`, 'utf8')), atlas = JSON.parse(await readFile(`${cameraDir}/atlas.json`, 'utf8'))
type Zone = { name: string; box: number[]; from: number; to: number }
type Sweep = { name: string; box: number[]; from: number; to: number; frozenAfter?: number; window?: number; grow?: number }
const spec = JSON.parse(await readFile(zonesFile, 'utf8')) as { zones: Zone[]; sweeps: Sweep[] }
const paths = await discoverFrames(`work/shots/${shot}`), count = paths.length, W = atlas.width, H = atlas.height, points = W * H, packed = Math.ceil(points / 8)
const changes = new Uint8Array((await readFile(`${motionDir}/changes.bin`)).buffer), pairs = changes.length / packed
const changed = (pair: number, a: number) => pair >= 0 && pair < pairs && ((changes[pair * packed + (a >> 3)] >> (7 - (a & 7))) & 1) === 1
await mkdir(out, { recursive: true })
/** The world points covered at frame t. */
function covered(t: number) {
  const mask = new Uint8Array(points)
  for (const z of spec.zones) {
    if (t < z.from || t > z.to) continue
    const [u0, v0, u1, v1] = z.box
    for (let v = v0; v < v1; v++) mask.fill(1, v * W + u0, v * W + u1)
  }
  for (const s of spec.sweeps) {
    if (t < s.from || t > s.to) continue
    const at = s.frozenAfter !== undefined ? Math.min(t, s.frozenAfter) : t, window = s.window ?? 4, grow = s.grow ?? 12, [u0, v0, u1, v1] = s.box
    const spans: [number, number][] = []
    for (let v = v0; v < v1; v++) {
      let lo = Infinity, hi = -Infinity
      for (let pair = at - window; pair <= at + window - 1; pair++) for (let u = u0; u < u1; u++) if (changed(pair, v * W + u)) { if (u < lo) lo = u; if (u > hi) hi = u }
      spans.push([lo, hi])
    }
    // Grown in both directions: each row takes the widest span of the rows within `grow`.
    for (let v = v0; v < v1; v++) {
      let lo = Infinity, hi = -Infinity
      for (let k = Math.max(v0, v - grow); k <= Math.min(v1 - 1, v + grow); k++) { const [a, b] = spans[k - v0]; if (a < lo) lo = a; if (b > hi) hi = b }
      if (lo > hi) continue
      mask.fill(1, v * W + Math.max(0, lo - grow), v * W + Math.min(W, hi + grow + 1))
    }
  }
  return mask
}
// Two passes: the median luma over the uncovered frames (samples kept as bytes), then the mean color of the samples within 3 of it.
const capacity = count, lumaSamples = new Uint8Array(points * capacity), n = new Uint8Array(points), coveredFrames: Uint8Array[] = []
function read(t: number, data: Float32Array, width: number, height: number) {
  const { dx, dy } = camera.positions[t], out = new Float32Array(points * 3).fill(NaN)
  for (let v = 0; v < H; v++) {
    const gy = v + atlas.y + dy, iy = Math.floor(gy), ay = gy - iy
    if (iy < 0 || iy + 1 >= height) continue
    for (let u = 0; u < W; u++) {
      const gx = u + atlas.x + dx, ix = Math.floor(gx), ax = gx - ix
      if (ix < 0 || ix + 1 >= width) continue
      const q = (iy * width + ix) * 3, w00 = (1 - ax) * (1 - ay), w10 = ax * (1 - ay), w01 = (1 - ax) * ay, w11 = ax * ay, a = v * W + u
      for (let c = 0; c < 3; c++) out[a * 3 + c] = w00 * data[q + c] + w10 * data[q + 3 + c] + w01 * data[q + width * 3 + c] + w11 * data[q + width * 3 + 3 + c]
    }
  }
  return out
}
const allN = new Uint16Array(points)
for (let t = 0; t < count; t++) {
  const frame = pixelFrame(await readFrame(paths[t])), values = read(t, frame.data, frame.width, frame.height), mask = covered(t)
  coveredFrames.push(mask)
  for (let a = 0; a < points; a++) {
    const b = values[a * 3]
    if (Number.isNaN(b)) continue
    allN[a]++
    if (mask[a]) continue
    lumaSamples[a * capacity + n[a]++] = Math.max(0, Math.min(255, Math.round(.0722 * b + .7152 * values[a * 3 + 1] + .2126 * values[a * 3 + 2])))
  }
  if (t % 20 === 0) console.log(`frame ${t}`)
}
const median = new Float32Array(points).fill(-1)
for (let a = 0; a < points; a++) {
  if (!n[a]) continue
  const s = Array.from(lumaSamples.subarray(a * capacity, a * capacity + n[a])).sort((x, y) => x - y)
  median[a] = s[s.length >> 1]
}
const sum = new Float64Array(points * 3), taken = new Uint8Array(points)
for (let t = 0; t < count; t++) {
  const frame = pixelFrame(await readFrame(paths[t])), values = read(t, frame.data, frame.width, frame.height), mask = coveredFrames[t]
  for (let a = 0; a < points; a++) {
    if (mask[a] || median[a] < 0) continue
    const b = values[a * 3]
    if (Number.isNaN(b)) continue
    if (Math.abs(.0722 * b + .7152 * values[a * 3 + 1] + .2126 * values[a * 3 + 2] - median[a]) > 3) continue
    sum[a * 3] += b; sum[a * 3 + 1] += values[a * 3 + 1]; sum[a * 3 + 2] += values[a * 3 + 2]; taken[a]++
  }
}
const rgba = new Uint16Array(points * 4), view = new Uint8Array(points * 3)
let known = 0
for (let a = 0; a < points; a++) {
  if (taken[a]) {
    known++
    for (let c = 0; c < 3; c++) rgba[a * 4 + c] = Math.round(Math.max(0, Math.min(255, sum[a * 3 + c] / taken[a])) * 257)
    rgba[a * 4 + 3] = 65535
    for (let c = 0; c < 3; c++) view[a * 3 + c] = Math.round(sum[a * 3 + c] / taken[a])
  } else if (allN[a]) view.set([200, 0, 200], a * 3)
}
await writeRgba(`${out}/plate.png`, W, H, rgba)
await writePreview(`${out}/plate-known.png`, W, H, view)
await writeFile(`${out}/plate.json`, JSON.stringify({ atlas, known, points, taken: Array.from(taken) }))
console.log(`known ${known} of ${points} (${(100 * known / points).toFixed(1)}%)`)
