import { readFile } from 'node:fs/promises'
import { initOpenCV } from '@banou/opencv-wasm'
import { discoverFrames, readFrame, writePreview } from '../src/io.ts'
import { ARRIVE, LEAVE, drawingInk, drawingSilhouette, type CameraPath, type DrawingEvidence, type WorldAtlas } from '../src/pixel-drawings.ts'
import { pixelFrame, pixelLuma } from '../src/pixel-frame.ts'

// Usage: node --import tsx tests/pixel-ink-crop.ts <shot> <dump directory> <camera.json> <frame> <x> <y> <w> <h> <zoom> <out.png>
// Held ink from a dumped evidence, over the dimmed source: green arrived, magenta leaves, white both;
// cyan is the silhouette edge before any carve.
await initOpenCV()
const [shot, dump, cameraFile, ...rest] = process.argv.slice(2), out = rest.pop()!, [frame, x0, y0, w, h, zoom] = rest.map(Number)
const scene = JSON.parse(await readFile(`${dump}/scene.json`, 'utf8')) as { atlas: WorldAtlas; counts: number[] }
const camera = JSON.parse(await readFile(cameraFile, 'utf8')) as CameraPath
const bytes = await readFile(`${dump}/evidence.bin`), pairs: DrawingEvidence['pairs'] = []
let at = 0
for (const n of scene.counts) {
  const indices = new Uint32Array(bytes.buffer.slice(bytes.byteOffset + at, bytes.byteOffset + at + n * 4)); at += n * 4
  const flags = bytes.subarray(at, at + n); at += n
  const before = bytes.subarray(at, at + n); at += n
  const after = bytes.subarray(at, at + n); at += n
  pairs.push({ indices, flags, before, after })
}
const evidence: DrawingEvidence = { camera, atlas: scene.atlas, dilation: 1, inkDilation: 1, pairs }
// INK_OPTIONS='<silhouette options json>' applies the same ink rules as the silhouettes; HOLD=1 checks held ink against the frame.
const options = JSON.parse(process.env.INK_OPTIONS ?? '{}')
const pixels = pixelFrame(await readFrame((await discoverFrames(`work/shots/${shot}`))[frame])), width = camera.width
const luma = process.env.HOLD === '1' ? Uint8Array.from(pixelLuma(pixels), v => Math.max(0, Math.min(255, Math.round(v)))) : undefined
const ink = drawingInk(evidence, frame, 'either', 0, undefined, 1, options.sceneryLeaves ?? 'never', options.leaveHorizon ?? 0, luma && { luma, tolerance: options.holdTolerance ?? 12 })
const silhouette = drawingSilhouette(evidence, frame, options, luma)
const image = new Uint8Array(w * zoom * h * zoom * 3)
for (let y = 0; y < h * zoom; y++) for (let x = 0; x < w * zoom; x++) {
  const p = (y0 + Math.floor(y / zoom)) * width + x0 + Math.floor(x / zoom), m = silhouette.mask
  const edge = m[p] && (!m[p - 1] || !m[p + 1] || !m[p - width] || !m[p + width])
  const color = edge ? [255, 255, 0] : ink[p] & ARRIVE && ink[p] & LEAVE ? [255, 255, 255] : ink[p] & ARRIVE ? [60, 245, 60] : ink[p] & LEAVE ? [245, 60, 245] : [0, 1, 2].map(k => pixels.data[p * 3 + k] * .45)
  image.set(color, (y * w * zoom + x) * 3)
}
await writePreview(out, w * zoom, h * zoom, image)
if (process.env.LIST_INK) {
  // Ink pixels of the crop, with the change events of the world pixel under each.
  const offset = { x: -Math.round(camera.positions[frame].dx) - scene.atlas.x, y: -Math.round(camera.positions[frame].dy) - scene.atlas.y }
  let shown = 0
  for (let y = y0; y < y0 + h && shown < Number(process.env.LIST_INK); y += 3) for (let x = x0; x < x0 + w && shown < Number(process.env.LIST_INK); x += 3) {
    const p = y * width + x
    if (!ink[p]) continue
    const target = (y + offset.y) * scene.atlas.width + x + offset.x
    const events = pairs.flatMap((pair, i) => { const k = pair.indices.indexOf(target); return k < 0 ? [] : [`${i}:${pair.flags[k]}(${pair.before![k]}>${pair.after![k]})`] })
    console.log(`${x},${y} ink ${ink[p]}`, events.join(' ')); shown++
  }
}
