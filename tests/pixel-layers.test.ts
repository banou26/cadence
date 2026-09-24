import assert from 'node:assert/strict'
import { before, test } from 'node:test'
import { initOpenCV } from '@banou/opencv-wasm'
import { refineTranslation, coarseTranslation } from '../src/pixel-camera.ts'
import { CHANGED, measurePairChange } from '../src/pixel-change.ts'
import { drawingSilhouette } from '../src/pixel-drawings.ts'
import { pixelLuma, type PixelFrame } from '../src/pixel-frame.ts'
import { buildLayerPlate, measureCameraPath, measureDrawingEvidence, sceneSilhouettes, type PixelFrameSource } from '../src/pixel-layers.ts'
import { renderPlate } from '../src/pixel-plate.ts'
import { layerFrames } from '../src/pixel-frames.ts'

before(async () => { await initOpenCV() })

const W = 320, H = 200, FRAMES = 13, PAN = 3.3
const hold = (t: number) => Math.floor(t / 3)
const random = (seed: number) => () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 2 ** 32 }

/** Smooth world texture: a few hundred soft blobs. */
const blobs = (() => {
  const next = random(11)
  return Array.from({ length: 260 }, () => ({ x: next() * 520 - 20, y: next() * 220 - 10, r: 6 + next() * 18, v: [next() * 120 + 60, next() * 120 + 60, next() * 120 + 60] }))
})()
function background(u: number, v: number): number[] {
  const c = [110, 120, 130]
  for (const b of blobs) {
    const d = Math.hypot(u - b.x, v - b.y) / b.r
    if (d < 1) { const w = (1 - d * d) ** 2; for (let k = 0; k < 3; k++) c[k] += (b.v[k] - 110) * w * .6 }
  }
  return c
}
type Drawing = { cx: number; cy: number; rx: number; ry: number }
const character = (index: number): Drawing => ({ cx: 150 + index * 5, cy: 110, rx: 26 + (index % 2 ? 1.5 : 0), ry: 40 - (index % 2 ? 1 : 0) })
const prop: Drawing = { cx: 330, cy: 120, rx: 22, ry: 18 }
/** Outlined cel: 2-pixel dark line around a flat fill. */
function cel(d: Drawing, u: number, v: number, fill: number[]): number[] | undefined {
  const r = Math.hypot((u - d.cx) / d.rx, (v - d.cy) / d.ry), edge = (r - 1) * Math.min(d.rx, d.ry)
  if (edge > 0) return undefined
  return edge > -2 ? [25, 22, 30] : fill
}
function world(u: number, v: number, t: number): number[] {
  return cel(character(hold(t)), u, v, [200, 150, 90]) ?? cel(prop, u, v, [70, 160, 200]) ?? background(u, v)
}
function frameAt(t: number): PixelFrame {
  const data = new Float32Array(W * H * 3), next = random(1000 + t), position = -PAN * t
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const c = [0, 0, 0]
    for (const [sx, sy] of [[.25, .25], [.75, .25], [.25, .75], [.75, .75]]) {
      const s = world(x + sx - position, y + sy, t)
      for (let k = 0; k < 3; k++) c[k] += s[k] / 4
    }
    for (let k = 0; k < 3; k++) data[(y * W + x) * 3 + k] = c[k] + (next() - .5) * 1.2
  }
  return { width: W, height: H, data }
}
const frames = Array.from({ length: FRAMES }, (_, t) => frameAt(t))
const source: PixelFrameSource = { count: FRAMES, width: W, height: H, frame: async index => frames[index] }
const truth = (t: number, grow = 0) => {
  const mask = new Uint8Array(W * H), d = character(hold(t)), position = -PAN * t
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const u = x + .5 - position, v = y + .5
    mask[y * W + x] = Number(Math.hypot((u - d.cx) / (d.rx + grow), (v - d.cy) / (d.ry + grow)) <= 1)
  }
  return mask
}

test('refines a sub-pixel camera step while an independent layer stays put', () => {
  const a = pixelLuma(frames[4]), b = pixelLuma(frames[5])
  const fit = refineTranslation(a, b, W, H, coarseTranslation(a, b, W, H))
  assert(Math.abs(fit.dx + PAN) < .05, `dx ${fit.dx}`)
  assert(Math.abs(fit.dy) < .05, `dy ${fit.dy}`)
})

test('explains a held drawing at a new resampling phase and flags a redraw', () => {
  const step = { dx: -PAN, dy: 0 }
  const heldPair = measurePairChange(frames[4], frames[5], step)
  const redrawPair = measurePairChange(frames[5], frames[6], step)
  assert(heldPair.changed < 20, `held pair changed ${heldPair.changed}`)
  assert(redrawPair.changed > 300, `redraw pair changed ${redrawPair.changed}`)
  const before = truth(5, 3), after = truth(6, 3)
  let outside = 0
  for (let p = 0; p < before.length; p++) if (redrawPair.flags[p] & CHANGED && !before[p] && !after[p]) outside++
  assert(outside < 20, `${outside} changed pixels away from the redrawn character`)
})

test('recovers held drawing silhouettes, keeps a never-redrawn cel in the scenery, and uncovers the plate', async () => {
  const camera = await measureCameraPath(source)
  for (const fit of camera.fits) assert(Math.abs(fit.dx + PAN) < .05 && Math.abs(fit.dy) < .05, `camera step ${fit.dx}, ${fit.dy}`)
  const evidence = await measureDrawingEvidence(source, camera)
  for (const [pair, summary] of evidence.summaries.entries()) {
    if (pair % 3 === 2) assert(summary.forward > 300, `redraw pair ${pair}: ${summary.forward}`)
    else assert(summary.forward < 20, `held pair ${pair}: ${summary.forward}`)
  }
  for (const t of [4, 7]) {
    // Every pixel the cel covers must be in the silhouette. Beyond its edge the budget is 2.5 px: half a
    // pixel of world-placement quantization, one of lent ink, one of antialiasing. The carve trims it.
    const silhouette = drawingSilhouette(evidence, t), core = truth(t, -1), reach = truth(t, 2.5)
    let inside = 0, covered = 0, spill = 0, area = 0, propPixels = 0
    const propCenter = prop.cx - PAN * t
    for (let p = 0; p < core.length; p++) {
      inside += core[p]; covered += core[p] & silhouette.mask[p]; spill += Number(silhouette.mask[p] && !reach[p]); area += silhouette.mask[p]
      const x = p % W, y = (p - x) / W
      if (Math.hypot((x - propCenter) / prop.rx, (y - prop.cy) / prop.ry) < 1) propPixels += silhouette.mask[p]
    }
    assert(covered / inside > .995, `frame ${t}: ${inside - covered} cel pixels missing`)
    assert(spill <= area * .01, `frame ${t}: ${spill} pixels beyond the cel edge`)
    assert.equal(propPixels, 0, `frame ${t}: the static prop entered a drawing`)
  }
  const silhouettes = await sceneSilhouettes(evidence)
  const frames = layerFrames(evidence, silhouettes)
  assert.equal(frames.layers.length, 1, 'the redrawn character is one layer')
  assert.deepEqual(frames.layers[0].drawings.map(d => [d.first, d.last]), [[0, 2], [3, 5], [6, 8], [9, 11], [12, 12]])
  const plate = await buildLayerPlate(source, camera, silhouettes)
  // The first drawing's area is uncovered once the character walks on; the plate must hold background there.
  const rendered = renderPlate(plate, camera, 0), covered = truth(0)
  let checked = 0, worst = 0
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const p = y * W + x
    if (!covered[p] || !rendered.known[p] || x < 4 || x > W - 5) continue
    const u = x + .5, v = y + .5, expected = background(u, v)
    worst = Math.max(worst, ...[0, 1, 2].map(k => Math.abs(rendered.data[p * 3 + k] - expected[k])))
    checked++
  }
  assert(checked > 200, `only ${checked} uncovered plate pixels`)
  assert(worst < 12, `plate differs from the background by ${worst.toFixed(1)} codes`)
})

test('carves overshoot the plate explains from the outside in, keeping interior coincidences and the outline', async () => {
  const { carveSilhouette } = await import('../src/pixel-refine.ts')
  const w = 64, h = 48, data = new Float32Array(w * h * 3), plate = new Float32Array(w * h * 3), mask = new Uint8Array(w * h)
  const scenery = (x: number, y: number) => 100 + 40 * Math.sin(x / 3) * Math.cos(y / 4)
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const p = y * w + x, r = Math.hypot((x - 32) / 14, (y - 24) / 12), bg = scenery(x, y)
    // Outlined cel with an interior patch painted exactly like the scenery behind it.
    const value = r > 1 ? bg : r > .85 ? 20 : Math.abs(x - 32) < 3 && Math.abs(y - 24) < 3 ? bg : 190
    for (let k = 0; k < 3; k++) { data[p * 3 + k] = value; plate[p * 3 + k] = bg }
    mask[p] = Number(Math.hypot((x - 32) / 19, (y - 24) / 17) <= 1)
  }
  const result = carveSilhouette(mask, { width: w, height: h, data }, { data: plate, known: new Uint8Array(w * h).fill(1) }, { band: 20 })
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const r = Math.hypot((x - 32) / 14, (y - 24) / 12)
    if (r <= .95) assert.equal(result.mask[y * w + x], 1, `character pixel ${x},${y} carved`)
    if (r > 1.15) assert.equal(result.mask[y * w + x], 0, `overshoot ${x},${y} kept`)
  }
})

test('the camera is the motion track with the most support over the shot, not the first pair', async () => {
  const { cameraTrack } = await import('../src/pixel-layers.ts')
  const motion = (dx: number, blocks: number) => ({ dx, dy: 0, residual: 1, samples: 1000, iterations: 3, blocks })
  // Trees slide at -11.5 and win the first pair; the static scene has more support everywhere after.
  const found = [[motion(-11.5, 18), motion(0, 16)], ...Array.from({ length: 8 }, () => [motion(0, 19), motion(-11.4, 16)])]
  assert.deepEqual(cameraTrack(found).map(c => c?.dx), Array(9).fill(0))
  // A static layer missing on redraw pairs is still one track.
  const gaps = Array.from({ length: 12 }, (_, i) => i % 3 === 2 ? [motion(-11.5, 16)] : [motion(-11.5, 16), motion(0, 12)])
  const { motionTracks } = await import('../src/pixel-layers.ts')
  assert.deepEqual(motionTracks(gaps).map(t => t.members.filter(Boolean).length), [12, 8])
  // A single motion easing from 25 to 19 px/frame stays one track.
  const pan = Array.from({ length: 7 }, (_, i) => [motion(-25 + i, 30)])
  assert.deepEqual(cameraTrack(pan).map(c => c?.dx), pan.map(p => p[0].dx))
})
