import { readFile } from 'node:fs/promises'
import { initOpenCV } from '@banou/opencv-wasm'
import { discoverFrames, readFrame, writePreview } from '../src/io.ts'
import { pixelFrame } from '../src/pixel-frame.ts'
import { frameOffset } from '../src/pixel-drawings.ts'
// Usage: node --import tsx tests/world-strip.ts <dump directory> <shot> <u,v,width,height> <frame,frame,...> <out.png>
// One box of the world (atlas coordinates) cut from each listed frame at the camera's integer offset, side by side,
// so whatever holds still in the world lines up across the strip and whatever moves does not. The dump directory is
// a DUMP_FINAL one (camera.json, atlas.json); black where a frame does not reach.
await initOpenCV()
const [dir, shot, box, list, out] = process.argv.slice(2), [u0, v0, w, h] = box.split(',').map(Number), frames = list.split(',').map(Number)
const camera = JSON.parse(await readFile(`${dir}/camera.json`, 'utf8')), atlas = JSON.parse(await readFile(`${dir}/atlas.json`, 'utf8'))
const paths = await discoverFrames(`work/shots/${shot}`), W = w * frames.length, image = new Uint8Array(W * h * 3)
for (const [k, t] of frames.entries()) {
  const source = pixelFrame(await readFrame(paths[t])), offset = frameOffset(camera, atlas, t)
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const fx = u0 + x - offset.x, fy = v0 + y - offset.y
    if (fx < 0 || fy < 0 || fx >= camera.width || fy >= camera.height) continue
    const p = (fy * camera.width + fx) * 3
    for (let c = 0; c < 3; c++) image[(y * W + k * w + x) * 3 + c] = Math.max(0, Math.min(255, source.data[p + c]))
  }
}
await writePreview(out, W, h, image)
