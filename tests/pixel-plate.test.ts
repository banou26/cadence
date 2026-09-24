import assert from 'node:assert/strict'
import { before, test } from 'node:test'
import { initOpenCV } from '@banou/opencv-wasm'
import { cameraPath } from '../src/pixel-drawings.ts'
import type { PixelFrame } from '../src/pixel-frame.ts'
import { buildLayerPlate, packMask, type PixelFrameSource, type SceneSilhouettes } from '../src/pixel-layers.ts'
import { renderPlate } from '../src/pixel-plate.ts'

before(async () => { await initOpenCV() })

// A still shot whose lighting ramps over time, more on the right than on the left, around a drawing held
// in the middle.
const W = 256, H = 160, FRAMES = 21
const random = (seed: number) => () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 2 ** 32 }
const texture = (x: number, y: number) => 120 + 40 * Math.sin(x / 6.1) * Math.cos(y / 4.7) + 25 * Math.sin((x + 2 * y) / 9.3)
const light = (x: number, t: number) => (t - 10) * .5 * (.5 + x / W)
const inCel = (x: number, y: number) => Math.hypot((x - 128) / 30, (y - 80) / 26) <= 1
const frames: PixelFrame[] = Array.from({ length: FRAMES }, (_, t) => {
  const data = new Float32Array(W * H * 3), next = random(90 + t)
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const v = inCel(x + .5, y + .5) ? 220 : texture(x + .5, y + .5) + light(x + .5, t)
    for (let c = 0; c < 3; c++) data[(y * W + x) * 3 + c] = v + c * 7 + (next() - .5) * 1.2
  }
  return { width: W, height: H, data }
})
const source: PixelFrameSource = { count: FRAMES, width: W, height: H, frame: async index => frames[index] }
const camera = cameraPath(W, H, frames.slice(1).map(() => ({ dx: 0, dy: 0 })))
const cel = new Uint8Array(W * H)
for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) cel[y * W + x] = Number(inCel(x + .5, y + .5))
const silhouettes: SceneSilhouettes = { width: W, height: H, options: {}, frames: frames.map(() => ({ packed: packMask(cel), area: 0, components: [] })) }

const wrong = (plate: Awaited<ReturnType<typeof buildLayerPlate>>) => {
  let checked = 0, off = 0
  for (const t of [0, 5, 15, 20]) {
    const rendered = renderPlate(plate, camera, t), v = frames[t].data
    for (let y = 4; y < H - 4; y++) for (let x = 4; x < W - 4; x++) {
      const p = y * W + x
      if (!rendered.known[p] || Math.hypot((x + .5 - 128) / 30, (y + .5 - 80) / 26) < 1.2) continue
      checked++
      off += Number(Math.max(...[0, 1, 2].map(c => Math.abs(v[p * 3 + c] - rendered.data[p * 3 + c]))) > 2)
    }
  }
  return off / checked
}

test('the plate follows lighting that changes over the shot through a smooth per-frame drift', async () => {
  const held = await buildLayerPlate(source, camera, silhouettes, { drift: 0 }), drifting = await buildLayerPlate(source, camera, silhouettes)
  assert.equal(held.drift, undefined)
  assert.ok(wrong(held) > .5, `without drift ${wrong(held).toFixed(4)}`)
  assert.ok(wrong(drifting) < .02, `with drift ${wrong(drifting).toFixed(4)}`)
})
