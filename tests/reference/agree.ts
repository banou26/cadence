import { readFile } from 'node:fs/promises'
import { initOpenCV } from '@banou/opencv-wasm'
import { discoverFrames, readFrame, writePreview } from '../../src/io.ts'
import { pixelFrame } from '../../src/pixel-frame.ts'
import { frameOffset } from '../../src/pixel-drawings.ts'
// Usage: node --import tsx tests/reference/agree.ts <reference directory> <layer> <frame,frame,...> <u0,v0,width,height> <out.png>
// Where two or more key frames show the same held drawing (the woman and the girl hold their idle pose from one
// swap to the next), their labels of it must agree point for point in the world. Prints, per pair of frames, the
// layer's points in each, in both, and in one only, and writes the box of the first frame zoomed twice with the
// points only the first frame gives the layer in red, only the others in blue, both in the frame's own colors.
await initOpenCV()
const [reference, layer, frameText, box, out] = process.argv.slice(2)
const names = ['', 'scenery', 'woman', 'girl', 'green', 'red', 'armored', 'hood'], id = names.indexOf(layer)
const frames = frameText.split(',').map(Number), [u0, v0, w, h] = box.split(',').map(Number)
const camera = JSON.parse(await readFile(`${reference}/camera/camera.json`, 'utf8')), atlas = JSON.parse(await readFile(`${reference}/camera/atlas.json`, 'utf8'))
/** The layer's points over the box on frame t, and whether the frame sees each. */
async function world(t: number) {
  const labels = new Uint8Array((await readFile(`${reference}/frames/f${t}.labels.bin`)).buffer), offset = frameOffset(camera, atlas, t)
  const mine = new Uint8Array(w * h), seen = new Uint8Array(w * h)
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const fx = u0 + x - offset.x, fy = v0 + y - offset.y
    if (fx < 0 || fy < 0 || fx >= camera.width || fy >= camera.height) continue
    seen[y * w + x] = 1; mine[y * w + x] = Number(labels[fy * camera.width + fx] === id)
  }
  return { mine, seen }
}
const maps = await Promise.all(frames.map(world))
for (let i = 0; i < frames.length; i++) for (let j = i + 1; j < frames.length; j++) {
  let a = 0, b = 0, both = 0, onlyA = 0, onlyB = 0
  for (let k = 0; k < w * h; k++) {
    if (!maps[i].seen[k] || !maps[j].seen[k]) continue
    const x = maps[i].mine[k], y = maps[j].mine[k]
    a += x; b += y; both += x & y; onlyA += x & (1 - y); onlyB += y & (1 - x)
  }
  console.log(`${layer} f${frames[i]} ${a}, f${frames[j]} ${b}: both ${both}, only f${frames[i]} ${onlyA}, only f${frames[j]} ${onlyB}, agreement ${(100 * both / Math.max(1, both + onlyA + onlyB)).toFixed(1)}%`)
}
const source = pixelFrame(await readFrame((await discoverFrames('work/shots/market-pan'))[frames[0]])), offset = frameOffset(camera, atlas, frames[0])
const image = new Uint8Array(w * 2 * h * 2 * 3)
for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
  const k = y * w + x, fx = u0 + x - offset.x, fy = v0 + y - offset.y
  const inOthers = maps.slice(1).some(m => m.seen[k] && m.mine[k]), inFirst = maps[0].mine[k] === 1
  let color = [0, 0, 0]
  if (fx >= 0 && fy >= 0 && fx < source.width && fy < source.height) color = [0, 1, 2].map(c => Math.max(0, Math.min(255, source.data[(fy * source.width + fx) * 3 + c])) * .6)
  if (inFirst && !inOthers) color = [40, 40, 255]
  else if (!inFirst && inOthers) color = [255, 120, 40]
  for (let d = 0; d < 4; d++) image.set(color, ((y * 2 + (d >> 1)) * w * 2 + x * 2 + (d & 1)) * 3)
}
await writePreview(out, w * 2, h * 2, image)
