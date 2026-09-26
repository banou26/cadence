import { readFile } from 'node:fs/promises'
import { CV_8UC1, MORPH_ELLIPSE, MORPH_OPEN, MORPH_RECT, Mat, erode, getStructuringElement, initOpenCV, matFromArray, morphologyEx } from '@banou/opencv-wasm'
import { frameOffset } from '../../src/pixel-drawings.ts'
// Usage: node --import tsx tests/reference/timing.ts <reference directory> <key frame,...> [names]
// When each labelled drawing gets a new frame: per label and frame pair, the world points that changed
// (tests/reference/motion.ts) inside the label's pixels on the nearest key frame, eroded by 2 so a neighbour's
// edge does not count, after a 3x3 opening that drops the one pixel lines the camera's sub-pixel phase leaves on
// still edges. A pair counts as a new drawing when that is over 40 points and 2% of the region. Prints a line per
// label: '|' a new drawing, ':' some change under that, '.' none, ' ' out of view or no region, with the frames the
// new drawings start at.
await initOpenCV()
const [reference, keyText, namesText = 'scenery,woman,girl,green,red,armored,hood'] = process.argv.slice(2)
const keys = keyText.split(',').map(Number), names = ['', ...namesText.split(',')]
const camera = JSON.parse(await readFile(`${reference}/camera/camera.json`, 'utf8')), atlas = JSON.parse(await readFile(`${reference}/camera/atlas.json`, 'utf8'))
const cells = JSON.parse(await readFile(`${reference}/motion/cells.json`, 'utf8')), W = atlas.width, H = atlas.height, points = W * H, packed = Math.ceil(points / 8)
const changes = new Uint8Array((await readFile(`${reference}/motion/changes.bin`)).buffer), pairs = changes.length / packed
void cells
// Per key frame and label, its world region, eroded.
const regions = new Map<number, Map<number, Int32Array>>()
using core = getStructuringElement(MORPH_ELLIPSE, { width: 5, height: 5 })
for (const k of keys) {
  const labels = new Uint8Array((await readFile(`${reference}/frames/f${k}.labels.bin`)).buffer), offset = frameOffset(camera, atlas, k), byLabel = new Map<number, Int32Array>()
  for (const l of new Set(labels)) {
    if (l < 2) continue
    using one = matFromArray(camera.height, camera.width, CV_8UC1, labels.map(v => Number(v === l))), inner = new Mat()
    erode(one, inner, core)
    const d = inner.data, list: number[] = []
    for (let y = 0; y < camera.height; y++) for (let x = 0; x < camera.width; x++) if (d[y * camera.width + x]) { const u = x + offset.x, v = y + offset.y; if (u >= 0 && v >= 0 && u < W && v < H) list.push(v * W + u) }
    byLabel.set(l, Int32Array.from(list))
  }
  regions.set(k, byLabel)
}
using box = getStructuringElement(MORPH_RECT, { width: 3, height: 3 })
const lines = new Map<number, string[]>(), starts = new Map<number, number[]>()
for (let pair = 0; pair < pairs; pair++) {
  const bits = new Uint8Array(points)
  for (let a = 0; a < points; a++) bits[a] = (changes[pair * packed + (a >> 3)] >> (7 - (a & 7))) & 1
  using mask = matFromArray(H, W, CV_8UC1, bits), opened = new Mat()
  morphologyEx(mask, opened, MORPH_OPEN, box)
  const kept = opened.data
  // The key frame nearest the pair's second frame.
  const t = pair + 1, k = keys.reduce((best, key) => Math.abs(key - t) < Math.abs(best - t) ? key : best, keys[0])
  for (let l = 2; l < names.length; l++) {
    const region = regions.get(k)?.get(l)
    if (!lines.has(l)) { lines.set(l, []); starts.set(l, []) }
    if (!region || !region.length) { lines.get(l)!.push(' '); continue }
    let n = 0
    for (const a of region) n += kept[a] ? 1 : 0
    const fresh = n > 40 && n > .02 * region.length
    lines.get(l)!.push(fresh ? '|' : n > 10 ? ':' : '.')
    if (fresh) starts.get(l)!.push(t)
  }
}
console.log(`pairs 0-${pairs - 1}, ten to a group; a mark at position p is the change from frame p to p + 1`)
for (const [l, marks] of lines) {
  const text = marks.map((m, i) => (i % 10 === 0 ? ' ' : '') + m).join('')
  console.log(`${names[l].padEnd(8)}${text}`)
  console.log(`${''.padEnd(8)} new drawings at ${starts.get(l)!.join(' ')}`)
}
