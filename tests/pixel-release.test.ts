import assert from 'node:assert/strict'
import { before, test } from 'node:test'
import { initOpenCV } from '@banou/opencv-wasm'
import { cameraPath } from '../src/pixel-drawings.ts'
import type { PixelFrame } from '../src/pixel-frame.ts'
import { layerFrames } from '../src/pixel-frames.ts'
import { annotateScenery, buildLayerPlate, measureDrawingEvidence, sceneSilhouettes, unpackMask, type PixelFrameSource, type SceneSilhouettes } from '../src/pixel-layers.ts'
import { growSilhouettes, refineSilhouettes, releaseHeldScenery } from '../src/pixel-refine.ts'

before(async () => { await initOpenCV() })

// A pan over planked, textured scenery. A ring-shaped character with a flat fill walks 3 px per drawing,
// redrawn on threes; the scenery shows through its middle, enclosed by its inner outline, like the wagon
// between market-pan's walkers.
const W = 260, H = 160, FRAMES = 18, PAN = 2.7
const random = (seed: number) => () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 2 ** 32 }
const noise = (() => { const next = random(9), values = Float32Array.from({ length: 64 * 64 }, () => next() - .5); return (u: number, v: number) => values[((Math.floor(v / 3) % 64 + 64) % 64) * 64 + ((Math.floor(u / 3) % 64 + 64) % 64)] })()
function background(u: number, v: number): number[] {
  const plank = (Math.floor(u / 6) + Math.floor(v / 9)) % 2 ? 36 : 0, grain = 30 * noise(u, v)
  return [96 + plank + grain, 88 + plank * .9 + grain, 80 + plank * .8 + grain]
}
const hold = (t: number) => Math.floor(t / 3)
export const ring = (t: number) => { const k = hold(t) % 2; return { cx: 130 + 3 * hold(t), cy: 80, outer: 44 + k, inner: 20 - k } }
function world(u: number, v: number, t: number): number[] {
  const d = ring(t), r = Math.hypot(u - d.cx, v - d.cy)
  if (r > d.outer || r < d.inner) return background(u, v)
  return r > d.outer - 2 || r < d.inner + 2 ? [25, 22, 30] : [200, 150, 90]
}
const frames: PixelFrame[] = Array.from({ length: FRAMES }, (_, t) => {
  const data = new Float32Array(W * H * 3), next = random(70 + t)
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

test('the scenery a layer encloses between its drawings is released, its flat fill kept', async () => {
  const evidence = await annotateScenery(source, await measureDrawingEvidence(source, camera))
  const raw = await sceneSilhouettes(evidence, { minimumArea: 200, source })
  const carved = await refineSilhouettes(source, camera, raw, await buildLayerPlate(source, camera, raw))
  const grown = await growSilhouettes(source, camera, carved, await buildLayerPlate(source, camera, carved))
  const drawings = layerFrames(evidence, grown), released = await releaseHeldScenery(source, evidence, grown, drawings)
  const score = (silhouettes: SceneSilhouettes) => {
    let hole = 0, holeIn = 0, fill = 0, fillIn = 0
    for (const t of [4, 7, 10, 13]) {
      const mask = unpackMask(silhouettes.frames[t].packed, W * H), d = ring(t)
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        const r = Math.hypot(x + .5 + PAN * t - d.cx, y + .5 - d.cy), p = y * W + x
        if (r < d.inner - 4) { hole++; holeIn += mask[p] } else if (r > d.inner + 4 && r < d.outer - 4) { fill++; fillIn += mask[p] }
      }
    }
    return { hole: holeIn / hole, fill: fillIn / fill }
  }
  const before = score(grown), after = score(released)
  // Control: the silhouettes do enclose the middle before the release.
  assert.ok(before.hole > .9, `middle inside the silhouettes before ${before.hole.toFixed(4)}`)
  assert.ok(after.hole < .1, `middle inside the silhouettes after ${after.hole.toFixed(4)}`)
  assert.ok(after.fill > .98, `flat fill kept ${after.fill.toFixed(4)}`)
})
