import assert from 'node:assert/strict'
import { before, test } from 'node:test'
import { initOpenCV } from '@banou/opencv-wasm'
import { assembleCel, composeCels } from '../src/pixel-cels.ts'
import { cameraPath, worldAtlas } from '../src/pixel-drawings.ts'
import type { PixelFrame } from '../src/pixel-frame.ts'
import { layerFrames } from '../src/pixel-frames.ts'
import { annotateScenery, buildLayerPlate, measureDrawingEvidence, sceneSilhouettes, type PixelFrameSource } from '../src/pixel-layers.ts'
import { renderPlate } from '../src/pixel-plate.ts'
import { refineSilhouettes } from '../src/pixel-refine.ts'

before(async () => { await initOpenCV() })

// The camera pans 5.3 px per frame; a character standing in the world enters from the right edge and is
// redrawn on threes, every line re-traced a pixel or so away each time.
const W = 240, H = 150, FRAMES = 18, PAN = 5.3
const random = (seed: number) => () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 2 ** 32 }
const blobs = (() => {
  const next = random(5)
  return Array.from({ length: 200 }, () => ({ x: next() * 360 - 10, y: next() * 170 - 10, r: 6 + next() * 16, v: [next() * 120 + 60, next() * 120 + 60, next() * 120 + 60] }))
})()
function background(u: number, v: number): number[] {
  const c = [110, 120, 130]
  for (const b of blobs) {
    const d = Math.hypot(u - b.x, v - b.y) / b.r
    if (d < 1) { const w = (1 - d * d) ** 2; for (let k = 0; k < 3; k++) c[k] += (b.v[k] - 110) * w * .6 }
  }
  return c
}
const character = (t: number) => { const k = Math.floor(t / 3) % 2; return { cx: 262 + Math.floor(t / 3), cy: 80 + k, rx: 24 + 1.5 * k, ry: 38 - k } }
function world(u: number, v: number, t: number): number[] {
  const d = character(t), r = Math.hypot((u - d.cx) / d.rx, (v - d.cy) / d.ry), edge = (r - 1) * Math.min(d.rx, d.ry)
  if (edge <= 0) return edge > -2 ? [25, 22, 30] : v < d.cy ? [200, 150, 90] : [90, 140, 210]
  return background(u, v)
}
const frames: PixelFrame[] = Array.from({ length: FRAMES }, (_, t) => {
  const data = new Float32Array(W * H * 3), next = random(300 + t)
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const c = [0, 0, 0]
    for (const [sx, sy] of [[.25, .25], [.75, .25], [.25, .75], [.75, .75]]) {
      const s = world(x + sx + PAN * t, y + sy, t)
      for (let k = 0; k < 3; k++) c[k] += s[k] / 4
    }
    for (let k = 0; k < 3; k++) data[(y * W + x) * 3 + k] = c[k] + (next() - .5) * 1.2
  }
  return { width: W, height: H, data }
})
const source: PixelFrameSource = { count: FRAMES, width: W, height: H, frame: async index => frames[index] }
const camera = cameraPath(W, H, frames.slice(1).map(() => ({ dx: -PAN, dy: 0 })))

test('a drawing entering the frame edge is assembled whole from its hold, and the cels recompose every frame', async () => {
  const atlas = worldAtlas(camera), evidence = await annotateScenery(source, await measureDrawingEvidence(source, camera))
  const raw = await sceneSilhouettes(evidence, { minimumArea: 200, source })
  const silhouettes = await refineSilhouettes(source, camera, raw, await buildLayerPlate(source, camera, raw))
  const plate = await buildLayerPlate(source, camera, silhouettes), behind = (f: number) => renderPlate(plate, camera, f)
  const layered = layerFrames(evidence, silhouettes)
  assert.equal(layered.layers.length, 1, JSON.stringify(layered.layers.map(l => l.drawings.map(d => [d.first, d.last, d.area]))))
  // The hold from frame 9 starts with the character's right side past the frame edge; frames 10 and 11 show it whole.
  const index = layered.layers[0].drawings.findIndex(d => d.first === 9)
  assert.ok(index >= 0, `holds ${JSON.stringify(layered.layers[0].drawings.map(d => [d.first, d.last]))}`)
  const held = layered.layers[0].drawings[index], d = character(held.first)
  const firstOnly = { ...layered, layers: layered.layers.map(l => ({ ...l, drawings: l.drawings.map((x, i) => i === index ? { ...x, last: x.first } : x) })) }
  const coverage = (cel: Awaited<ReturnType<typeof assembleCel>>) => {
    let inside = 0, opaque = 0
    for (let j = 0; j < cel.height; j++) for (let i = 0; i < cel.width; i++) {
      const u = cel.x + i + atlas.x + .5, v = cel.y + j + atlas.y + .5
      if (Math.hypot((u - d.cx) / d.rx, (v - d.cy) / d.ry) > .85) continue
      inside++; opaque += Number(cel.alpha[j * cel.width + i] > .9)
    }
    return { inside, fraction: opaque / inside }
  }
  const whole = coverage(await assembleCel(source, camera, atlas, silhouettes, layered, 0, index, behind))
  const partial = coverage(await assembleCel(source, camera, atlas, silhouettes, firstOnly, 0, index, behind))
  assert.ok(whole.inside > 2000, `character pixels on the atlas ${whole.inside}`)
  assert.ok(whole.fraction > .97, `assembled over the hold, the cel covers ${whole.fraction.toFixed(4)} of the character`)
  assert.ok(partial.fraction < .9, `cut from the first frame alone it covers ${partial.fraction.toFixed(4)}`)
  // Frames 10 and 11 recomposed from the plate and the hold's cel: assembled over the hold it explains the
  // character's right side, which the first frame's cut never saw.
  const recompose = (cel: Awaited<ReturnType<typeof assembleCel>>) => {
    let checked = 0, right = 0
    for (const t of [10, 11]) {
      const rebuilt = composeCels(behind(t), camera, atlas, [cel], t), v = frames[t].data
      for (let y = 4; y < H - 4; y++) for (let x = 4; x < W - 4; x++) {
        const p = y * W + x, u = x + .5 - camera.positions[t].dx
        if (Math.hypot((u - d.cx) / d.rx, (y + .5 - d.cy) / d.ry) > 1) continue
        checked++
        right += Number(rebuilt.known[p] && Math.max(...[0, 1, 2].map(c => Math.abs(v[p * 3 + c] - rebuilt.data[p * 3 + c]))) <= 12)
      }
    }
    return right / checked
  }
  const wholeCel = await assembleCel(source, camera, atlas, silhouettes, layered, 0, index, behind), partialCel = await assembleCel(source, camera, atlas, silhouettes, firstOnly, 0, index, behind)
  const whole12 = recompose(wholeCel), partial12 = recompose(partialCel)
  assert.ok(whole12 > .9, `the hold's cel recomposes ${whole12.toFixed(4)} of the character within 12 codes`)
  assert.ok(partial12 < whole12 - .1, `the first frame's cut recomposes ${partial12.toFixed(4)}`)
})
