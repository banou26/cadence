import test from 'node:test'
import assert from 'node:assert/strict'
import { channelDifference, redrawnPixels, residualMask, rimMatte, selectMedian } from '../src/pixel-street.ts'

const W = 96, H = 64

/** A soft synthetic frame: every pixel is a tent weighted mean (half width 1 px, so 2 px across) of `scene` around its centre. */
const render = (scene: (x: number, y: number) => number[]) => {
  const out = new Float32Array(W * H * 3)
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    let total = 0
    const sum = [0, 0, 0]
    for (let j = -3; j <= 3; j++) for (let i = -3; i <= 3; i++) {
      const u = i / 3, v = j / 3, w = (1 - Math.abs(u)) * (1 - Math.abs(v))
      if (w <= 0) continue
      const c = scene(x + .5 + u, y + .5 + v)
      for (let k = 0; k < 3; k++) sum[k] += w * c[k]
      total += w
    }
    for (let k = 0; k < 3; k++) out[(y * W + x) * 3 + k] = sum[k] / total
  }
  return out
}
/** A textured backdrop sliding left by `slide` px: soft vertical bands. */
const backdrop = (slide: number) => (x: number, y: number) => {
  const v = 90 + 50 * Math.sin((x + slide) / 3.1) + 10 * Math.sin(y / 5)
  return [v, v * .8, v * .6]
}
const disc = (cx: number, cy: number, r: number, color: number[], behind: (x: number, y: number) => number[]) =>
  (x: number, y: number) => (x - cx) ** 2 + (y - cy) ** 2 <= r * r ? color : behind(x, y)
/** Coverage of the disc at each pixel, measured with the same tent as `render`. */
const coverage = (cx: number, cy: number, r: number) => {
  const white = render(disc(cx, cy, r, [1, 1, 1], () => [0, 0, 0])), out = new Float32Array(W * H)
  for (let p = 0; p < out.length; p++) out[p] = white[p * 3]
  return out
}

test('selectMedian takes the middle value, or the mean of the two middle values', () => {
  assert.equal(selectMedian(Float32Array.from([5, 1, 9, 3, 7]), 5), 5)
  assert.equal(selectMedian(Float32Array.from([4, 1, 3, 2]), 4), 2.5)
  assert.equal(selectMedian(Float32Array.from([8, 2, 100, 6, 4, 0]), 5), 6)
  assert.ok(Number.isNaN(selectMedian(new Float32Array(3), 0)))
})

test('redrawnPixels: a drawing held on screen over a sliding backdrop is no redraw, a moved one is', () => {
  const dark = [240, 230, 220]
  const a = render(disc(40, 30, 12, dark, backdrop(0))), held = render(disc(40, 30, 12, dark, backdrop(3.5)))
  const moved = render(disc(47, 30, 12, dark, backdrop(3.5))), behind = render(backdrop(3.5))
  // the screen changes a lot on a hold (the backdrop slid), so the backdrop test is what keeps it quiet
  assert.ok([...channelDifference(a, held)].filter(v => v > 8).length > 500)
  assert.equal(redrawnPixels(a, held, behind, W, H).count, 0)
  assert.ok(redrawnPixels(a, moved, behind, W, H).count > 50)
})

test('residualMask keeps a soft rim with its drawing, and drops grain and specks', () => {
  const flat = () => [100, 100, 100], frame = render(disc(40, 30, 12, [20, 20, 20], flat)), behind = render(flat)
  const residual = channelDifference(frame, behind), cover = coverage(40, 30, 12)
  // grain: an isolated 40 px line of 6 codes (between low and high, over minArea), and a bright 3x3 speck (over high, under minArea)
  for (let x = 50; x < 90; x++) residual[56 * W + x] = 6
  for (let y = 5; y < 8; y++) for (let x = 80; x < 83; x++) residual[y * W + x] = 30
  const { mask } = residualMask(residual, new Uint8Array(W * H).fill(1), new Uint8Array(W * H), W, H)
  for (let p = 0; p < W * H; p++) {
    if (cover[p] >= .06) assert.equal(mask[p], 1, `rim pixel ${p % W},${p / W | 0} at coverage ${cover[p].toFixed(2)} left out`)
    if (cover[p] === 0) assert.equal(mask[p], 0, `background pixel ${p % W},${p / W | 0} taken`)
  }
})

test('residualMask lets the prior decide where the background is unknown', () => {
  const residual = new Float32Array(W * H), known = new Uint8Array(W * H).fill(1), prior = new Uint8Array(W * H)
  for (let y = 10; y < 20; y++) for (let x = 10; x < 20; x++) { known[y * W + x] = 0; prior[y * W + x] = 1 }
  const { mask } = residualMask(residual, known, prior, W, H)
  assert.equal(mask.reduce((s, v) => s + v, 0), 100)
})

test('rimMatte unmixes a soft rim over a textured backdrop so the drawing moves without its background', () => {
  const color = [200, 60, 40], frame = render(disc(40, 30, 12, color, backdrop(0))), behind = render(backdrop(0)), cover = coverage(40, 30, 12)
  const inside = new Float32Array(W * H)
  // distance to the mask's edge, the mask being every pixel the disc touches
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    if (cover[y * W + x] <= 0) continue
    let d = Infinity
    for (let j = -4; j <= 4; j++) for (let i = -4; i <= 4; i++) {
      const u = x + i, v = y + j
      if (u < 0 || v < 0 || u >= W || v >= H || cover[v * W + u] <= 0) d = Math.min(d, Math.hypot(i, j))
    }
    inside[y * W + x] = Math.min(d, 5)
  }
  const { color: c, alpha } = rimMatte(frame, behind, inside, W, H)
  // the drawing over a different backdrop: what a held drawing must look like once the backdrop slid
  const moved = render(backdrop(4)), truth = render(disc(40, 30, 12, color, backdrop(4)))
  let worst = 0
  for (let p = 0; p < W * H; p++) {
    for (let k = 0; k < 3; k++) worst = Math.max(worst, Math.abs(alpha[p] * c[p * 3 + k] + (1 - alpha[p]) * moved[p * 3 + k] - truth[p * 3 + k]))
  }
  assert.ok(worst < 12, `recomposed over the slid backdrop, worst ${worst.toFixed(1)} codes`)
})
