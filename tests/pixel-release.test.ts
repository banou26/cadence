import assert from 'node:assert/strict'
import { before, test } from 'node:test'
import { initOpenCV } from '@banou/opencv-wasm'
import { cameraPath, worldAtlas, type DrawingEvidence } from '../src/pixel-drawings.ts'
import type { PixelFrame } from '../src/pixel-frame.ts'
import { layerFrames, type LayerFrames } from '../src/pixel-frames.ts'
import { annotateScenery, buildLayerPlate, measureDrawingEvidence, packMask, sceneSilhouettes, unpackMask, type PixelFrameSource, type SceneSilhouettes } from '../src/pixel-layers.ts'
import { growSilhouettes, refineSilhouettes, releaseHeldScenery } from '../src/pixel-refine.ts'

before(async () => { await initOpenCV() })

// A pan over planked, textured scenery. A ring-shaped character with a flat fill walks 3 px per drawing,
// redrawn on threes; the scenery shows through its middle, enclosed by its inner outline, like the wagon
// between market-pan's walkers. Beside it a striped figure holds still after two steps.
const W = 260, H = 160, FRAMES = 18, PAN = 2.7
const random = (seed: number) => () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 2 ** 32 }
const noise = (() => { const next = random(9), values = Float32Array.from({ length: 64 * 64 }, () => next() - .5); return (u: number, v: number) => values[((Math.floor(v / 3) % 64 + 64) % 64) * 64 + ((Math.floor(u / 3) % 64 + 64) % 64)] })()
function background(u: number, v: number): number[] {
  const plank = (Math.floor(u / 6) + Math.floor(v / 9)) % 2 ? 36 : 0, grain = 30 * noise(u, v)
  return [96 + plank + grain, 88 + plank * .9 + grain, 80 + plank * .8 + grain]
}
const hold = (t: number) => Math.floor(t / 3)
export const ring = (t: number) => { const k = hold(t) % 2; return { cx: 130 + 3 * hold(t), cy: 80, outer: 44 + k, inner: 20 - k } }
/**
 * A second figure, detailed with stripes: it steps 4 px at each of the first two redraws, then holds still
 * while only its arm moves, so its body is held through those redraws without being scenery.
 */
export const figure = (t: number) => ({ x: 20 + 4 * Math.min(hold(t), 2), y: 30, w: 50, h: 100, arm: hold(t) % 2 ? 60 : 90 })
function world(u: number, v: number, t: number): number[] {
  const f = figure(t), fx = u - f.x, fy = v - f.y
  const arm = fx >= f.w && fx < f.w + 16 && fy >= f.arm - f.y && fy < f.arm - f.y + 16
  if ((fx >= 0 && fx < f.w && fy >= 0 && fy < f.h) || arm) {
    const edge = arm ? Math.min(fx - f.w, f.w + 16 - fx, fy - f.arm + f.y, f.arm - f.y + 16 - fy) : Math.min(fx, f.w - fx, fy, f.h - fy)
    return edge < 2 ? [25, 22, 30] : Math.floor((fx + fy) / 5) % 2 ? [60, 80, 150] : [180, 190, 220]
  }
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
  // The bounding redraws alone: with `window` the ring, walking 3 px a drawing, keeps what its neighbors cover (a
  // lens of the middle: 29% of it stays inside at one hold either side, see the window's own test).
  const drawings = layerFrames(evidence, grown), released = await releaseHeldScenery(source, evidence, grown, drawings, { window: 0 })
  const score = (silhouettes: SceneSilhouettes) => {
    let hole = 0, holeIn = 0, fill = 0, fillIn = 0, body = 0, bodyIn = 0
    for (const t of [7, 10, 13]) {
      const mask = unpackMask(silhouettes.frames[t].packed, W * H), d = ring(t), f = figure(t)
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        const u = x + .5 + PAN * t, v = y + .5, r = Math.hypot(u - d.cx, v - d.cy), p = y * W + x
        if (r < d.inner - 6) { hole++; holeIn += mask[p] } else if (r > d.inner + 4 && r < d.outer - 4) { fill++; fillIn += mask[p] }
        else if (u > f.x + 4 && u < f.x + f.w - 4 && v > f.y + 4 && v < f.y + f.h - 4) { body++; bodyIn += mask[p] }
      }
    }
    return { hole: holeIn / hole, fill: fillIn / fill, body: bodyIn / body }
  }
  const before = score(grown), after = score(released)
  // Controls: the silhouettes do enclose the ring's middle, and do hold the still figure's body, before the release.
  assert.ok(before.hole > .9, `middle inside the silhouettes before ${before.hole.toFixed(4)}`)
  assert.ok(before.body > .9, `still body inside the silhouettes before ${before.body.toFixed(4)}`)
  assert.ok(after.hole < .15, `middle inside the silhouettes after ${after.hole.toFixed(4)}`)
  assert.ok(after.fill > .98, `flat fill kept ${after.fill.toFixed(4)}`)
  // Striped and held through its redraws, but bounded by its own still outline: a drawing, not scenery.
  assert.ok(after.body > .95, `still body kept ${after.body.toFixed(4)}`)
})

// By hand: one layer holding frames 2 and 3 of six, a square silhouette with a held, textured middle, and in
// that middle a small island of the drawing that moved at the redraws, as its ringing lines did. `gone`
// frames have no silhouette and show `uncovered` instead.
function handBuilt(gone: number[] = [], uncovered?: PixelFrame) {
  const w = 120, h = 80, count = 6, still = cameraPath(w, h, Array.from({ length: count - 1 }, () => ({ dx: 0, dy: 0 }))), atlas = worldAtlas(still)
  const inBox = (x: number, y: number, x0: number, y0: number, x1: number, y1: number) => x >= x0 && x < x1 && y >= y0 && y < y1
  const mask = new Uint8Array(w * h), moved: number[] = []
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const square = inBox(x, y, 10, 10, 70, 70), middle = inBox(x, y, 20, 20, 60, 60), island = inBox(x, y, 36, 36, 42, 42)
    mask[y * w + x] = Number(square)
    if (square && (!middle || island)) moved.push((y - atlas.y) * atlas.width + x - atlas.x)
  }
  const textured = texture(w, h, .9, .7)
  const source: PixelFrameSource = { count, width: w, height: h, frame: async t => gone.includes(t) && uncovered ? uncovered : textured }
  const silhouettes: SceneSilhouettes = { width: w, height: h, options: { minimumArea: 200 }, frames: Array.from({ length: count }, (_, t) => gone.includes(t) ? { packed: packMask(new Uint8Array(w * h)), area: 0, components: [] } : { packed: packMask(mask), area: 3600, components: [] }) }
  const indices = Uint32Array.from(moved.sort((a, b) => a - b)), redraw = { indices, flags: new Uint8Array(indices.length).fill(1) }, quiet = { indices: new Uint32Array(0), flags: new Uint8Array(0) }
  const evidence: DrawingEvidence = { camera: still, atlas, dilation: 0, inkDilation: 0, pairs: Array.from({ length: count - 1 }, (_, p) => p === 1 || p === 3 ? redraw : quiet) }
  const drawings: LayerFrames = { layers: [{ id: 0, drawings: [{ id: 0, first: 2, last: 3, box: [10, 10, 60, 60], area: 3600 }] }], frames: Array.from({ length: count }, () => [[0, 0]]),
    componentLayers: Array.from({ length: count }, () => Int32Array.from([0])), strength: [], options: { minimumChanges: 0, minimumFraction: 0, minimumContrast: 0 } }
  return { w, h, source, evidence, silhouettes, drawings }
}
const texture = (w: number, h: number, fx: number, fy: number): PixelFrame => ({ width: w, height: h, data: Float32Array.from({ length: w * h * 3 }, (_, i) => { const p = Math.floor(i / 3), x = p % w, y = (p - x) / w; return 128 + 80 * Math.sin(x * fx) * Math.cos(y * fy) }) })

test('a piece a release cuts off a silhouette goes the way of any small component', async () => {
  const { w, h, source: held, evidence, silhouettes, drawings } = handBuilt()
  const released = await releaseHeldScenery(held, evidence, silhouettes, drawings)
  const kept = unpackMask(released.frames[2].packed, w * h)
  assert.ok(released.released[2] > 1000, `released ${released.released[2]}`)
  assert.equal(kept[38 * w + 38], 0, 'the island left alone in the released middle is dropped')
  assert.equal(kept[12 * w + 12], 1, 'the ring around it stays')
  // The middle keeps 2 px beside the ringing lines, their antialiased edge, and loses the rest.
  assert.equal(kept[30 * w + 21], 1, 'the middle beside the lines stays')
  assert.equal(kept[30 * w + 26], 0, 'the middle away from the lines goes')
})

test('held scenery that the frames show otherwise when they uncover it stays with the drawing', async () => {
  // Frames 0, 4 and 5 have no drawing: showing the middle's own texture there, the middle is scenery; showing
  // another, it was the drawing's (a still patch of a coat, a wagon moving behind the walkers).
  const same = handBuilt([0, 4, 5], texture(120, 80, .9, .7)), other = handBuilt([0, 4, 5], texture(120, 80, .4, 1.3))
  const scenery = await releaseHeldScenery(same.source, same.evidence, same.silhouettes, same.drawings, { revealed: .25 })
  const drawing = await releaseHeldScenery(other.source, other.evidence, other.silhouettes, other.drawings, { revealed: .25 })
  assert.ok(scenery.released[2] > 1000, `the middle the frames show again when uncovered is released: ${scenery.released[2]}`)
  assert.ok(drawing.released[2] === 0, `the middle the frames show otherwise is kept: ${drawing.released[2]} released`)
})

test('a held middle that changes at a neighboring redraw is the drawing, one that holds through them is scenery', async () => {
  // By hand, five holds of two frames: the square's ring moves at every redraw (pairs 1, 3, 5, 7) and its
  // textured middle is held through hold 2 to 3; `stirs` says whether the middle also changes at pair 5,
  // the next hold's redraw, as a still patch of a coat does when its drawing moves.
  // `strip`: the middle's outer 3 px change only at pair 5, lines that moved at a neighboring redraw, which
  // ring the rest of the middle as the square's own lines do.
  const run = async (stirs: boolean, window: number, strip = false) => {
    const w = 120, h = 80, count = 10, still = cameraPath(w, h, Array.from({ length: count - 1 }, () => ({ dx: 0, dy: 0 }))), atlas = worldAtlas(still)
    const mask = new Uint8Array(w * h), ring: number[] = [], middle: number[] = [], band: number[] = []
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const square = x >= 10 && x < 70 && y >= 10 && y < 70, inner = x >= 20 && x < 60 && y >= 20 && y < 60, core = x >= 23 && x < 57 && y >= 23 && y < 57
      const a = (y - atlas.y) * atlas.width + x - atlas.x
      mask[y * w + x] = Number(square)
      if (square && !inner) ring.push(a); else if (inner) { middle.push(a); if (!core) band.push(a) }
    }
    const event = (indices: number[]) => { const sorted = Uint32Array.from([...indices].sort((a, b) => a - b)); return { indices: sorted, flags: new Uint8Array(sorted.length).fill(1) } }
    const quiet = { indices: new Uint32Array(0), flags: new Uint8Array(0) }
    const pairs = Array.from({ length: count - 1 }, (_, p) => p === 5 && stirs ? event([...ring, ...middle]) : p === 5 && strip ? event([...ring, ...band]) : p % 2 ? event(ring) : quiet)
    const evidence: DrawingEvidence = { camera: still, atlas, dilation: 0, inkDilation: 0, pairs }
    const silhouettes: SceneSilhouettes = { width: w, height: h, options: { minimumArea: 200 }, frames: Array.from({ length: count }, () => ({ packed: packMask(mask), area: 3600, components: [] })) }
    const holds = Array.from({ length: 5 }, (_, k) => ({ id: k, first: 2 * k, last: 2 * k + 1, box: [10, 10, 60, 60] as [number, number, number, number], area: 3600 }))
    const drawings: LayerFrames = { layers: [{ id: 0, drawings: holds }], frames: Array.from({ length: count }, (_, t) => [[0, Math.floor(t / 2)]]),
      componentLayers: Array.from({ length: count }, () => Int32Array.from([0])), strength: [], options: { minimumChanges: 0, minimumFraction: 0, minimumContrast: 0 } }
    const source: PixelFrameSource = { count, width: w, height: h, frame: async () => texture(w, h, .9, .7) }
    return (await releaseHeldScenery(source, evidence, silhouettes, drawings, { window, revealed: 1 })).released[2]
  }
  assert.ok(await run(false, 2) > 1000, 'the middle that holds through every redraw around it is released')
  assert.ok(await run(true, 2) === 0, 'the middle that changes at the redraw of the next hold is kept')
  assert.ok(await run(true, 0) > 1000, 'control: with no window the bounding redraws alone release it')
  assert.ok(await run(false, 2, true) > 500, 'lines that moved at a neighboring redraw ring the rest as the bounding ones do')
})
