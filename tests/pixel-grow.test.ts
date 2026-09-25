import assert from 'node:assert/strict'
import { before, test } from 'node:test'
import { initOpenCV } from '@banou/opencv-wasm'
import { cameraPath } from '../src/pixel-drawings.ts'
import type { PixelFrame } from '../src/pixel-frame.ts'
import { annotateScenery, buildLayerPlate, measureDrawingEvidence, sceneSilhouettes, unpackMask, type PixelFrameSource } from '../src/pixel-layers.ts'
import { growSilhouettes, refineSilhouettes } from '../src/pixel-refine.ts'

before(async () => { await initOpenCV() })

// A pan over textured scenery. A character stands for the first three holds with only its upper half
// re-traced (the coat below never changes and is lighter than the scenery, so it carries no ink), then
// walks off 14 px per drawing, leaving a plate that remembers the coat as much as the scenery.
const W = 260, H = 160, FRAMES = 21, PAN = 2.7
const random = (seed: number) => () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 2 ** 32 }
const blobs = (() => {
  const next = random(8)
  return Array.from({ length: 220 }, () => ({ x: next() * 340 - 10, y: next() * 180 - 10, r: 6 + next() * 16, v: [next() * 120 + 60, next() * 120 + 60, next() * 120 + 60] }))
})()
function background(u: number, v: number): number[] {
  const c = [110, 120, 130]
  for (const b of blobs) {
    const d = Math.hypot(u - b.x, v - b.y) / b.r
    if (d < 1) { const w = (1 - d * d) ** 2; for (let k = 0; k < 3; k++) c[k] += (b.v[k] - 110) * w * .6 }
  }
  return c
}
const hold = (t: number) => Math.floor(t / 3)
/** Upper body: an ellipse re-traced each drawing. Coat: a trapezoid below it, still until the walk. */
const walk = (t: number) => hold(t) < 3 ? 0 : (hold(t) - 2) * 14
function world(u: number, v: number, t: number): number[] {
  const k = hold(t) % 2, cx = 140 + walk(t) + (hold(t) < 3 ? k : 0), top = { cx, cy: 55 + k, rx: 20 + 1.5 * k, ry: 26 - k }
  const r = Math.hypot((u - top.cx) / top.rx, (v - top.cy) / top.ry), edge = (r - 1) * Math.min(top.rx, top.ry)
  if (edge <= 0) return edge > -2 ? [25, 22, 30] : [200, 150, 90]
  // The coat hangs from y 78 past the frame's bottom edge and widens downwards; its sides are outlined 2 px.
  // Lighter than the scenery, its leaving is no ink, and the frame edge keeps it from being enclosed.
  const coatX = 140 + walk(t), half = 14 + (v - 78) * .12, inset = Math.min(half - Math.abs(u - coatX), v - 78)
  if (v >= 78 && inset >= 0) return inset < 2 ? [25, 22, 30] : [225, 235, 240]
  return background(u, v)
}
const frames: PixelFrame[] = Array.from({ length: FRAMES }, (_, t) => {
  const data = new Float32Array(W * H * 3), next = random(40 + t)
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

test('growth adds the part of a drawing that never changed, bounded by its outline, and no revealed scenery', async () => {
  const evidence = await annotateScenery(source, await measureDrawingEvidence(source, camera))
  const raw = await sceneSilhouettes(evidence, { minimumArea: 200, source })
  const carved = await refineSilhouettes(source, camera, raw, await buildLayerPlate(source, camera, raw))
  const plate = await buildLayerPlate(source, camera, carved), grown = await growSilhouettes(source, camera, carved, plate)
  const coat = (t: number, x: number, y: number) => {
    const u = x + .5 + PAN * t, v = y + .5, coatX = 140 + walk(t), half = 14 + (v - 78) * .12
    return v >= 80 && v <= H - 4 && Math.abs(u - coatX) < half - 2
  }
  // Frame 4: the coat has stood still since the first frame and is not in the raw silhouette.
  const t = 4, before = unpackMask(carved.frames[t].packed, W * H), after = unpackMask(grown.frames[t].packed, W * H)
  let area = 0, had = 0, has = 0
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (coat(t, x, y)) { area++; had += before[y * W + x]; has += after[y * W + x] }
  // The component list describes the refined and grown masks, not the raw ones.
  for (const s of [carved, grown]) assert.equal(s.frames[t].components.reduce((sum, c) => sum + c.area, 0), s.frames[t].area)
  assert.ok(had / area < .5, `the carved silhouette already holds ${(had / area).toFixed(3)} of the still coat`)
  assert.ok(has / area > .95, `grown, the silhouette holds ${(has / area).toFixed(3)} of the coat`)
  // Nothing grows beyond the character: the revealed scenery the plate half-remembers stays out.
  for (const frame of [4, 13, 19]) {
    const mask = unpackMask(grown.frames[frame].packed, W * H), cx = 140 + walk(frame)
    let stray = 0
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const u = x + .5 + PAN * frame
      if (mask[y * W + x] && Math.abs(u - cx) > Math.max(22, 14 + (y - 78) * .12) + 4) stray++
    }
    assert.ok(stray < 150, `frame ${frame}: ${stray} pixels grown outside the character`)
  }
})
