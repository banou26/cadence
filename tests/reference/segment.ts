import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { CV_32SC1, CV_8UC1, CV_8UC3, GC_BGD, GC_FGD, GC_INIT_WITH_MASK, GC_PR_BGD, GC_PR_FGD, IMREAD_UNCHANGED, Mat, decodeImage, grabCut, initOpenCV, matFromArray, watershed } from '@banou/opencv-wasm'
import { discoverFrames, readFrame } from '../../src/io.ts'
import { pixelFrame } from '../../src/pixel-frame.ts'
import { frameOffset } from '../../src/pixel-drawings.ts'
// Usage: node --import tsx tests/reference/segment.ts <shot> <camera directory> <plate.png> <spec.json> <entry> <out directory>
// One frame's world box split into labels by hand: a watershed on the frame (read at the camera's integer offset)
// from seed boxes given per label in the spec's entry ({ frame, box: [u0, v0, width, height], labels: [names],
// seeds: { name: [[u0, v0, u1, v1], ...] } }, world coordinates, label 1 the first name, the scenery), plus scenery
// seeds wherever the reference plate is known and the frame shows it (every channel within `plateMatch` codes, 6).
// The watershed splits an outline down its middle, so ink (luma under `ink`, 90) the scenery label took within 2
// pixels of another label goes to that label, the line being the drawing's. Writes <entry>.labels.bin (a byte per
// box pixel, 0 where the frame does not reach) and prints each label's pixel count.
await initOpenCV()
const [shot, cameraDir, plateFile, specFile, entryName, out] = process.argv.slice(2)
type Entry = { frame: number; box: number[]; labels: string[]; seeds: Record<string, number[][]>; plateMatch?: number; plateDiffer?: number; ink?: number; method?: 'watershed' | 'grabcut'; probable?: number[][]; iterations?: number; prior?: string; core?: number }
const entry = (JSON.parse(await readFile(specFile, 'utf8')) as Record<string, Entry>)[entryName]
const camera = JSON.parse(await readFile(`${cameraDir}/camera.json`, 'utf8')), atlas = JSON.parse(await readFile(`${cameraDir}/atlas.json`, 'utf8'))
const t = entry.frame, [u0, v0, w, h] = entry.box, plateMatch = entry.plateMatch ?? 6, inkLevel = entry.ink ?? 90
const frame = pixelFrame(await readFrame((await discoverFrames(`work/shots/${shot}`))[t])), offset = frameOffset(camera, atlas, t)
using plate = decodeImage(new Uint8Array(await readFile(plateFile)), IMREAD_UNCHANGED)
const plateData = plate.data16U.slice(), W = atlas.width
// Pixels the frame does not reach are their own marker, and no label's.
const OUTSIDE = 255, image = new Uint8Array(w * h * 3), markers = new Int32Array(w * h), luma = new Float32Array(w * h)
for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
  const fx = u0 + x - offset.x, fy = v0 + y - offset.y, k = y * w + x
  if (fx < 0 || fy < 0 || fx >= frame.width || fy >= frame.height) { markers[k] = OUTSIDE; continue }
  const q = (fy * frame.width + fx) * 3
  for (let c = 0; c < 3; c++) image[k * 3 + c] = Math.max(0, Math.min(255, Math.round(frame.data[q + c])))
  luma[k] = .0722 * frame.data[q] + .7152 * frame.data[q + 1] + .2126 * frame.data[q + 2]
  const a = ((v0 + y) * W + u0 + x) * 4
  if (plateData[a + 3] && [0, 1, 2].every(c => Math.abs(plateData[a + c] / 257 - frame.data[q + c]) <= plateMatch)) markers[k] = 1
}
entry.labels.forEach((name, i) => {
  for (const [a0, b0, a1, b1] of entry.seeds[name] ?? []) for (let v = Math.max(v0, b0); v < Math.min(v0 + h, b1); v++) for (let u = Math.max(u0, a0); u < Math.min(u0 + w, a1); u++) if (markers[(v - v0) * w + u - u0] !== OUTSIDE) markers[(v - v0) * w + u - u0] = i + 1
})
// With `method: 'grabcut'`, the scenery first: a graph cut from the scenery seeds (definite), the drawings' seeds
// (definite), probable drawing inside the `probable` boxes and probable scenery elsewhere; the watershed then only
// splits what the cut calls drawing between the drawings' labels.
// `prior` (a packed silhouettes file, one frame after another in frame coordinates, such as a scene dump's) makes its
// frame's silhouette probable drawing where the plate is unknown, and definite drawing `core` pixels (3) inside it;
// where the plate is known, a pixel off it by more than `plateDiffer` codes (10) on some channel is probable drawing.
if (entry.method === 'grabcut') {
  const cut = new Uint8Array(w * h).fill(GC_PR_BGD)
  for (const [a0, b0, a1, b1] of entry.probable ?? []) for (let v = Math.max(v0, b0); v < Math.min(v0 + h, b1); v++) for (let u = Math.max(u0, a0); u < Math.min(u0 + w, a1); u++) cut[(v - v0) * w + u - u0] = GC_PR_FGD
  if (entry.prior) {
    const bytes = await readFile(entry.prior), size = frame.width * frame.height, packed = Math.ceil(size / 8)
    const silhouette = new Uint8Array(w * h), differ = entry.plateDiffer ?? 10, core = entry.core ?? 3
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const fx = u0 + x - offset.x, fy = v0 + y - offset.y
      if (fx < 0 || fy < 0 || fx >= frame.width || fy >= frame.height) continue
      const p = fy * frame.width + fx
      silhouette[y * w + x] = (bytes[t * packed + (p >> 3)] >> (7 - (p & 7))) & 1
    }
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const k = y * w + x, a = ((v0 + y) * W + u0 + x) * 4, fx = u0 + x - offset.x, fy = v0 + y - offset.y
      if (fx < 0 || fy < 0 || fx >= frame.width || fy >= frame.height) continue
      const q = (fy * frame.width + fx) * 3
      if (plateData[a + 3]) { if ([0, 1, 2].some(c => Math.abs(plateData[a + c] / 257 - frame.data[q + c]) > differ)) cut[k] = GC_PR_FGD; continue }
      if (!silhouette[k]) continue
      let inside = true
      for (let dy = -core; dy <= core && inside; dy++) for (let dx = -core; dx <= core; dx++) { const xx = x + dx, yy = y + dy; if (xx < 0 || yy < 0 || xx >= w || yy >= h || !silhouette[yy * w + xx]) { inside = false; break } }
      cut[k] = inside ? GC_FGD : GC_PR_FGD
    }
  }
  for (let k = 0; k < w * h; k++) if (markers[k] === 1 || markers[k] === OUTSIDE) cut[k] = GC_BGD; else if (markers[k] > 1) cut[k] = GC_FGD
  using img = matFromArray(h, w, CV_8UC3, image), mask = matFromArray(h, w, CV_8UC1, cut), bgd = new Mat(), fgd = new Mat()
  grabCut(img, mask, { x: 0, y: 0, width: w, height: h }, bgd, fgd, entry.iterations ?? 5, GC_INIT_WITH_MASK)
  const decided = mask.data
  for (let k = 0; k < w * h; k++) if (markers[k] !== OUTSIDE && decided[k] !== GC_FGD && decided[k] !== GC_PR_FGD) markers[k] = 1
}
using source = matFromArray(h, w, CV_8UC3, image), marks = matFromArray(h, w, CV_32SC1, markers)
watershed(source, marks)
const labels = new Uint8Array(w * h), result = marks.data32S
for (let k = 0; k < w * h; k++) labels[k] = result[k] === OUTSIDE ? 0 : Math.max(0, result[k])
// Watershed lines (-1) take the label most of their neighbors carry.
for (let k = 0; k < w * h; k++) {
  if (labels[k] || result[k] === OUTSIDE) continue
  const x = k % w, y = (k - x) / w, votes = new Map<number, number>()
  for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
    const xx = x + dx, yy = y + dy
    if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue
    const l = Math.max(0, result[yy * w + xx])
    if (l && l !== OUTSIDE) votes.set(l, (votes.get(l) ?? 0) + 1)
  }
  labels[k] = [...votes.entries()].sort((a, b) => b[1] - a[1])[0]?.[0] ?? 1
}
// Ink next to a drawing is the drawing's.
for (let pass = 0; pass < 2; pass++) {
  const next = labels.slice()
  for (let k = 0; k < w * h; k++) {
    if (labels[k] !== 1 || luma[k] >= inkLevel) continue
    const x = k % w, y = (k - x) / w
    let best = 0
    for (let dy = -2; dy <= 2 && !best; dy++) for (let dx = -2; dx <= 2; dx++) {
      const xx = x + dx, yy = y + dy
      if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue
      if (labels[yy * w + xx] > 1) { best = labels[yy * w + xx]; break }
    }
    if (best) next[k] = best
  }
  labels.set(next)
}
await mkdir(out, { recursive: true })
await writeFile(`${out}/${entryName}.labels.bin`, labels)
const counts = entry.labels.map((_, i) => labels.reduce((n, l) => n + Number(l === i + 1), 0))
console.log(`${entryName} (frame ${t}): ${entry.labels.map((name, i) => `${name} ${counts[i]}`).join(', ')}`)
