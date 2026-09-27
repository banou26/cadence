import assert from 'node:assert/strict'
import { test } from 'node:test'
import { initOpenCV } from '@banou/opencv-wasm'
import { carveBackground, redrawShare } from '../src/pixel-track.ts'

await initOpenCV()

const W = 64, H = 52
type Colour = [number, number, number]
const snow: Colour = [214, 220, 228], tan: Colour = [172, 140, 108], ink: Colour = [38, 34, 34], dark: Colour = [58, 52, 50]

/** A frame painted by `paint(x, y)` at 4x4 samples a pixel, then softened by a tent over 2 px, as the shot's frames are. */
const render = (paint: (x: number, y: number) => Colour) => {
  const hard = new Float32Array(W * H * 3)
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) for (let j = 0; j < 4; j++) for (let i = 0; i < 4; i++) {
    const c = paint(x + (i + 0.5) / 4, y + (j + 0.5) / 4)
    for (let ch = 0; ch < 3; ch++) hard[(y * W + x) * 3 + ch] += c[ch] / 16
  }
  const tent = [1, 2, 3, 2, 1], rows = new Float32Array(hard.length), out = new Uint8Array(W * H * 3)
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) for (let ch = 0; ch < 3; ch++) {
    let sum = 0, weight = 0
    tent.forEach((k, d) => { const xx = x + d - 2; if (xx >= 0 && xx < W) { sum += k * hard[(y * W + xx) * 3 + ch]; weight += k } })
    rows[(y * W + x) * 3 + ch] = sum / weight
  }
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) for (let ch = 0; ch < 3; ch++) {
    let sum = 0, weight = 0
    tent.forEach((k, d) => { const yy = y + d - 2; if (yy >= 0 && yy < H) { sum += k * rows[(yy * W + x) * 3 + ch]; weight += k } })
    out[(y * W + x) * 3 + ch] = Math.round(sum / weight)
  }
  return out
}
const inBox = (x: number, y: number, x0: number, y0: number, x1: number, y1: number) => x >= x0 && x < x1 && y >= y0 && y < y1
/** A tracker's score: 8 inside the box, falling 3 a pixel outside it to -10, `hole` inside the inner box. */
const scoreOf = (x0: number, y0: number, x1: number, y1: number, inner?: [number, number, number, number], hole = -1) => {
  const score = new Float32Array(W * H)
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const d = Math.max(x0 - x - 0.5, x + 0.5 - x1, y0 - y - 0.5, y + 0.5 - y1, 0)
    score[y * W + x] = d > 0 ? Math.max(-10, 2 - 3 * d) : 8
    if (inner && inBox(x + 0.5, y + 0.5, ...inner)) score[y * W + x] = hole
  }
  return score
}
// A figure 30 by 30 with a 2 px outline round it and round a 10 by 12 hole that shows `hole` behind.
const figure = (fill: Colour, hole: Colour) => render((x, y) => {
  if (!inBox(x, y, 16, 10, 46, 40)) return snow
  if (inBox(x, y, 27, 20, 37, 32)) return hole
  if (!inBox(x, y, 18, 12, 44, 38) || inBox(x, y, 25, 18, 39, 34)) return ink
  return fill
})
// The tracker covers the hole but is a little unsure of its middle (-1.5), as over the gap between an arm and a body.
const holeScore = () => scoreOf(16, 10, 46, 40, [28, 21, 36, 31], -1.5)
const at = (mask: Uint8Array, x: number, y: number) => mask[y * W + x]

test('background a figure frames is carved out, its outline and fill stay', () => {
  const frame = figure(tan, snow), mask = carveBackground(frame, 3, holeScore(), W, H)
  // The hole's middle, 2 px and more inside its outline.
  for (let y = 22; y < 30; y++) for (let x = 29; x < 35; x++) assert.equal(at(mask, x, y), 0, `hole ${x},${y}`)
  // The outline round the hole, the fill and the outer outline.
  for (const [x, y] of [[26, 26], [37, 26], [32, 19], [21, 15], [16, 25], [45, 25], [30, 10]]) assert.equal(at(mask, x, y), 1, `figure ${x},${y}`)
  // Scenery well outside.
  assert.equal(at(mask, 5, 5), 0)
  assert.equal(at(mask, 50, 45), 0)
})

test('the outline stops the scenery flooding a fill of its own colour', () => {
  // A snow coloured fill: only the outline tells it from the snow round it.
  const frame = figure(snow, snow), mask = carveBackground(frame, 3, scoreOf(16, 10, 46, 40), W, H)
  for (const [x, y] of [[20, 15], [30, 25], [41, 36]]) assert.equal(at(mask, x, y), 1, `fill ${x},${y}`)
})

test('a hole whose colour the figure also wears near it stays with the figure', () => {
  // The fill is snow coloured and the hole shows snow: nothing says it is background, so the figure keeps it.
  const frame = figure(snow, snow), mask = carveBackground(frame, 3, holeScore(), W, H)
  assert.equal(at(mask, 32, 26), 1)
})

test('the scenery floods the rim only so deep', () => {
  // A snow coloured fill with no outline on its right, where the tracker's grown edge leaves a 6 px snow band; no
  // pixel scores above `sure`, so no figure colour defends it: only the depth limit does.
  const frame = render((x, y) => inBox(x, y, 16, 10, 40, 40) && !inBox(x, y, 18, 12, 40, 38) ? ink : snow)
  const mask = carveBackground(frame, 3, scoreOf(16, 10, 46, 40), W, H, { sure: 100, rim: 3 })
  // The start ends at x 48, the scenery begins at 49: 48, 47 and 46 go, deeper stays.
  for (const x of [46, 47, 48]) assert.equal(at(mask, x, 25), 0, `rim ${x}`)
  for (const x of [41, 43, 45]) assert.equal(at(mask, x, 25), 1, `deeper ${x}`)
})

test('in the rim, a colour both the scenery and the figure show stays with the figure', () => {
  // The same open edge, now with the figure's snow coloured fill scored sure: the scenery matches the band no better.
  const frame = render((x, y) => inBox(x, y, 16, 10, 40, 40) && !inBox(x, y, 18, 12, 40, 38) ? ink : snow)
  const mask = carveBackground(frame, 3, scoreOf(16, 10, 46, 40), W, H)
  for (const x of [46, 47]) assert.equal(at(mask, x, 25), 1, `band ${x}`)
})

test('kept pixels stay whatever their colour', () => {
  const frame = figure(tan, snow), keep = new Uint8Array(W * H)
  keep[26 * W + 32] = 1
  keep[5 * W + 5] = 1
  const mask = carveBackground(frame, 3, holeScore(), W, H, { keep })
  assert.equal(at(mask, 32, 26), 1)
  assert.equal(at(mask, 31, 26), 0)
  assert.equal(at(mask, 5, 5), 1)
})

test('a hole goes only when enough of it matches the scenery', () => {
  // 48 of the 80 pixels the tracker is unsure of show clean snow, the rest the outline's ramp: 60%.
  const frame = figure(tan, snow)
  assert.equal(at(carveBackground(frame, 3, holeScore(), W, H, { share: 0.5 }), 32, 26), 0)
  assert.equal(at(carveBackground(frame, 3, holeScore(), W, H, { share: 0.7 }), 32, 26), 1)
})

test('a hole showing a colour the scenery never has stays', () => {
  const frame = figure(tan, dark)
  assert.equal(at(carveBackground(frame, 3, holeScore(), W, H), 32, 26), 1)
})

test('an object redrawn over its middle has a large redraw share, scenery changed only at its edge has none', () => {
  const size = 40, box = (x0: number, y0: number, x1: number, y1: number) => { const m = new Uint8Array(size * size); for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) m[y * size + x] = 1; return m }
  const object = box(5, 5, 35, 35)
  // The drawing: redrawn over its whole middle on frame 2.
  const drawn = (q: number) => q === 2 ? box(8, 8, 32, 32) : new Uint8Array(size * size)
  assert.ok(redrawShare(4, size, size, () => object, drawn) > 0.9)
  // Scenery: what changes is a 2 px band along its edge, where a figure in front moved.
  const band = (q: number) => { const m = new Uint8Array(size * size); if (q === 2) for (let y = 5; y < 35; y++) for (let x = 5; x < 7; x++) m[y * size + x] = 1; return m }
  assert.equal(redrawShare(4, size, size, () => object, band), 0)
  // Without the erosion the band would count.
  assert.ok(redrawShare(4, size, size, () => object, band, 0) > 0.05)
  // An object never tracked on any frame counts nothing.
  assert.equal(redrawShare(4, size, size, () => undefined, drawn), 0)
})
