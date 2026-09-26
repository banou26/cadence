import { readFile, readdir } from 'node:fs/promises'
import { CV_8UC1, IMREAD_UNCHANGED, MORPH_ELLIPSE, Mat, decodeImage, dilate, getStructuringElement, initOpenCV, matFromArray } from '@banou/opencv-wasm'
import { frameOffset } from '../src/pixel-drawings.ts'
import { unpackMask, type MeasuredCamera } from '../src/pixel-layers.ts'
import { loadEvidence } from './evidence-dump.ts'
// Usage: node --import tsx tests/pixel-hole-why.ts <DUMP_FINAL directory> <DUMP directory> <run folder>
// Where the pixels no export covers come from: a frame pixel is a hole when the exported plate holds nothing at its
// world point and no cel shown at the frame is opaque over it (the recompose's "unknown"). Over the whole shot each
// hole is counted by its fate: still in a silhouette (with a cel edge over it, or none), or out of the silhouettes
// and given up by the still carve (`clear`) or not. Then per world point behind a hole, why no frame in view gave
// the plate a sample: each such frame counted by the first reason it was not usable, in the order the plate
// applies them (in a silhouette, claimed by another motion, in the margin and not clear), and whether the point
// was known to the plate right after the still carve and lost later.
await initOpenCV()
const [finalDir, dumpDir, runDir] = process.argv.slice(2)
const camera: MeasuredCamera = JSON.parse(await readFile(`${finalDir}/camera.json`, 'utf8')), atlas = JSON.parse(await readFile(`${finalDir}/atlas.json`, 'utf8'))
const { width, height } = camera, size = width * height, packedSize = Math.ceil(size / 8), count = camera.positions.length
const evidence = await loadEvidence(dumpDir, camera)
const masks = async (file: string) => { const bytes = await readFile(file); return (t: number) => unpackMask(new Uint8Array(bytes.buffer, bytes.byteOffset + t * packedSize, packedSize), size) }
const finalMask = await masks(`${finalDir}/final-silhouettes.bin`), clearMask = await masks(`${finalDir}/clear.bin`)
const counts = async (file: string) => { const bytes = await readFile(file); return new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 2) }
const finalCount = await counts(`${finalDir}/final-count.bin`), carveCount = await counts(`${finalDir}/carve-count.bin`)
const name = (await readdir(runDir)).find(f => /^pixel-cels-.+\.json$/.test(f))!, cels = JSON.parse(await readFile(`${runDir}/${name}`, 'utf8'))
using plateImage = decodeImage(new Uint8Array(await readFile(`${runDir}/${cels.plate}`)), IMREAD_UNCHANGED)
const plateAlpha = plateImage.data16U.filter((_, k) => k % 4 === 3)
const shown: { first: number; last: number; x: number; y: number; width: number; height: number; alpha: Uint16Array }[] = []
for (const cel of cels.cels) {
  using image = decodeImage(new Uint8Array(await readFile(`${runDir}/${cel.file}`)), IMREAD_UNCHANGED)
  shown.push({ first: cel.first, last: cel.last, x: cel.atlas.x, y: cel.atlas.y, width: image.cols, height: image.rows, alpha: image.data16U.filter((_, k) => k % 4 === 3) })
}
using kernel = getStructuringElement(MORPH_ELLIPSE, { width: 7, height: 7 })
const fates: Record<string, number> = {}, reasons = new Map<number, Record<string, number>>()
const add = (tally: Record<string, number>, key: string) => { tally[key] = (tally[key] ?? 0) + 1 }
let holes = 0, exportMismatch = 0
for (let t = 0; t < count; t++) {
  const offset = frameOffset(camera, atlas, t), silhouette = finalMask(t), clear = clearMask(t)
  const opaque = new Uint8Array(size), edge = new Uint8Array(size)
  for (const cel of shown) {
    if (cel.first > t || cel.last < t) continue
    for (let v = 0; v < cel.height; v++) for (let u = 0; u < cel.width; u++) {
      const x = cel.x + u - offset.x, y = cel.y + v - offset.y
      if (x < 0 || y < 0 || x >= width || y >= height) continue
      const a = cel.alpha[v * cel.width + u]
      if (a >= 65470) opaque[y * width + x] = 1; else if (a > 655) edge[y * width + x] = 1
    }
  }
  for (let y = 8; y < height - 8; y++) for (let x = 8; x < width - 8; x++) {
    const p = y * width + x, a = (y + offset.y) * atlas.width + x + offset.x
    if (plateAlpha[a] || opaque[p]) continue
    holes++
    if (finalCount[a]) exportMismatch++
    add(fates, silhouette[p] ? (edge[p] ? 'in a silhouette, a cel edge over it' : 'in a silhouette, no cel over it') : clear[p] ? 'out of the silhouettes, given up by the carve' : edge[p] ? 'out of the silhouettes, a cel edge over it' : 'out of the silhouettes, not given up')
    if (!reasons.has(a)) reasons.set(a, {})
  }
}
// Every frame that shows a hole's world point, by why the plate took no sample from it there.
for (let t = 0; t < count; t++) {
  const offset = frameOffset(camera, atlas, t), silhouette = finalMask(t), clear = clearMask(t)
  const forward = t < evidence.others.length ? unpackMask(evidence.others[t], size) : undefined, backward = t > 0 ? unpackMask(evidence.othersBackward[t - 1], size) : undefined
  const exclude = silhouette.slice()
  for (let p = 0; p < size; p++) if ((forward?.[p] ?? 1) && (backward?.[p] ?? 1) && (forward || backward)) exclude[p] |= 2
  using mask = matFromArray(height, width, CV_8UC1, exclude.map(v => Number(v > 0))), grown = new Mat()
  dilate(mask, grown, kernel)
  const margin = grown.data.slice()
  for (let y = 3; y < height - 3; y++) for (let x = 3; x < width - 3; x++) {
    const p = y * width + x, a = (y + offset.y) * atlas.width + x + offset.x, tally = reasons.get(a)
    if (!tally) continue
    add(tally, exclude[p] & 1 ? (clear[p] ? 'silhouette, though clear' : 'silhouette') : exclude[p] & 2 ? (clear[p] ? 'another motion, though clear' : 'another motion') : margin[p] ? (clear[p] ? 'usable?' : 'margin') : 'usable?')
  }
}
const pct = (n: number, of: number) => `${(100 * n / of).toFixed(1)}%`
console.log(`${holes} hole pixels over ${count} frames (${exportMismatch} where the driver's plate count says known, the export says not)`)
for (const [key, n] of Object.entries(fates).sort((a, b) => b[1] - a[1])) console.log(`  ${key}: ${n} (${pct(n, holes)})`)
const points: Record<string, number> = {}, frames: Record<string, number> = {}
for (const [a, tally] of reasons) {
  add(points, carveCount[a] ? 'known after the still carve, lost after' : 'never known')
  const keys = Object.keys(tally).sort()
  add(points, `blocked by ${keys.join(' + ')}`)
  for (const [key, n] of Object.entries(tally)) frames[key] = (frames[key] ?? 0) + n
}
console.log(`${reasons.size} world points behind the holes`)
for (const [key, n] of Object.entries(points).sort((a, b) => b[1] - a[1]).slice(0, 16)) console.log(`  ${key}: ${n} (${pct(n, reasons.size)})`)
const all = Object.values(frames).reduce((s, n) => s + n, 0)
console.log(`${all} frame views of those points, by why each gave no sample`)
for (const [key, n] of Object.entries(frames).sort((a, b) => b[1] - a[1])) console.log(`  ${key}: ${n} (${pct(n, all)})`)
