import { readFile } from 'node:fs/promises'
import { CV_8UC3, FONT_HERSHEY_SIMPLEX, LINE_8, initOpenCV, line, matFromArray, putText } from '@banou/opencv-wasm'
import { discoverFrames, readFrame, writePreview } from '../../src/io.ts'
import { pixelFrame } from '../../src/pixel-frame.ts'
import { frameOffset } from '../../src/pixel-drawings.ts'
// Usage: node --import tsx tests/reference/grid.ts <shot> <camera directory> <frame> <u0,v0,width,height> <zoom> <step> <out.png> [labels.bin]
// One frame's world box, zoomed `zoom` times (nearest), under a grid every `step` world pixels labelled with world
// coordinates, for reading seed positions off by eye. With a label map (tests/reference/segment.ts's labels.bin
// for that box), each label's pixels are tinted: 1 background dimmed, then red, green, blue, yellow, cyan, magenta;
// EDGES=1 draws only each label's border over the frame; LABELS_BOX names the box the map covers when this one is
// part of it.
await initOpenCV()
const [shot, cameraDir, frameText, box, zoomText, stepText, out, labelsFile] = process.argv.slice(2)
const t = Number(frameText), [u0, v0, w, h] = box.split(',').map(Number), zoom = Number(zoomText), step = Number(stepText)
const camera = JSON.parse(await readFile(`${cameraDir}/camera.json`, 'utf8')), atlas = JSON.parse(await readFile(`${cameraDir}/atlas.json`, 'utf8'))
const frame = pixelFrame(await readFrame((await discoverFrames(`work/shots/${shot}`))[t])), offset = frameOffset(camera, atlas, t)
const stored = labelsFile ? new Uint8Array((await readFile(labelsFile)).buffer) : undefined, edges = process.env.EDGES === '1'
// LABELS_BOX=u0,v0,width,height: the box the label map covers when it is not the one drawn (a zoom into part of it).
const [lu0, lv0, lw, lh] = (process.env.LABELS_BOX ?? box).split(',').map(Number)
const labels = stored && Uint8Array.from({ length: w * h }, (_, k) => { const x = k % w, y = (k - x) / w, lx = u0 + x - lu0, ly = v0 + y - lv0; return lx >= 0 && ly >= 0 && lx < lw && ly < lh ? stored[ly * lw + lx] : 0 })
const tints = [[0, 0, 0], [0, 0, 0], [60, 60, 255], [60, 220, 60], [255, 120, 40], [40, 230, 255], [255, 230, 40], [230, 60, 230]]
const W = w * zoom, H = h * zoom, image = new Uint8Array(W * H * 3)
for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
  const fx = u0 + x - offset.x, fy = v0 + y - offset.y
  let color = [0, 0, 0]
  if (fx >= 0 && fy >= 0 && fx < frame.width && fy < frame.height) {
    const q = (fy * frame.width + fx) * 3
    color = [frame.data[q], frame.data[q + 1], frame.data[q + 2]].map(v => Math.max(0, Math.min(255, v)))
  }
  const label = labels?.[y * w + x] ?? 0
  if (!edges) {
    if (label === 1) color = color.map(v => v * .45)
    else if (label > 1) color = color.map((v, c) => v * .55 + tints[label][c] * .45)
  }
  for (let zy = 0; zy < zoom; zy++) for (let zx = 0; zx < zoom; zx++) image.set(color, ((y * zoom + zy) * W + x * zoom + zx) * 3)
}
// EDGES=1: the frame at full color, each label's border drawn inside its own pixels in its tint (scenery's in grey).
if (edges && labels) for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
  const label = labels[y * w + x]
  if (!label) continue
  const tint = label === 1 ? [150, 150, 150] : tints[label]
  const differs = (xx: number, yy: number) => xx >= 0 && yy >= 0 && xx < w && yy < h && labels[yy * w + xx] !== label
  const left = differs(x - 1, y), right = differs(x + 1, y), up = differs(x, y - 1), down = differs(x, y + 1)
  for (let zy = 0; zy < zoom; zy++) for (let zx = 0; zx < zoom; zx++) {
    if ((left && zx === 0) || (right && zx === zoom - 1) || (up && zy === 0) || (down && zy === zoom - 1)) image.set(tint, ((y * zoom + zy) * W + x * zoom + zx) * 3)
  }
}
using mat = matFromArray(H, W, CV_8UC3, image)
const first = (a: number) => Math.ceil(a / step) * step
for (let u = first(u0); u < u0 + w; u += step) {
  const x = (u - u0) * zoom, major = u % (step * 2) === 0
  line(mat, { x, y: 0 }, { x, y: H - 1 }, major ? [0, 255, 255, 0] : [0, 140, 140, 0], 1, LINE_8)
  if (major) putText(mat, String(u), { x: x + 2, y: 12 }, FONT_HERSHEY_SIMPLEX, .38, [0, 255, 255, 0], 1, LINE_8)
}
for (let v = first(v0); v < v0 + h; v += step) {
  const y = (v - v0) * zoom, major = v % (step * 2) === 0
  line(mat, { x: 0, y }, { x: W - 1, y }, major ? [0, 255, 255, 0] : [0, 140, 140, 0], 1, LINE_8)
  if (major) putText(mat, String(v), { x: 2, y: y - 2 }, FONT_HERSHEY_SIMPLEX, .38, [0, 255, 255, 0], 1, LINE_8)
}
await writePreview(out, W, H, mat.data.slice())
