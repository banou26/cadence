import assert from 'node:assert/strict'
import { before, test } from 'node:test'
import { initOpenCV } from '@banou/opencv-wasm'
import { cameraPath } from '../src/pixel-drawings.ts'
import type { PixelFrame } from '../src/pixel-frame.ts'
import { buildLayerPlate, measureDrawingEvidence, packMask, unpackMask, type PixelFrameSource, type SceneSilhouettes } from '../src/pixel-layers.ts'
import { renderPlate } from '../src/pixel-plate.ts'
import { carveStill } from '../src/pixel-still.ts'

before(async () => { await initOpenCV() })

// A slow pan over planked scenery with a group whose silhouettes the closing merged, as market-pan's: A walks
// 6 px a drawing and is redrawn on threes, bobbing and its outline boiling; B never changes; C walks in beside A
// and stops at frame 15 while A goes on. The silhouettes bridge A to B across a strip of scenery, and A to C.
const W = 260, H = 150, FRAMES = 27, PAN = -1.5
const hold = (t: number) => Math.floor(t / 3), bob = (drawing: number) => [0, 2, 1][drawing % 3]
const a = (t: number) => ({ x: 40 + 6 * hold(t), y: 40 + bob(hold(t)), w: 40, h: 80, boil: hold(t) % 2 })
const b = { x: 130, y: 45, w: 30, h: 70 }
const c = (t: number) => ({ x: 10 + 4 * Math.min(hold(t), 5), y: 50 + bob(Math.min(hold(t), 5)), w: 22, h: 60, boil: Math.min(hold(t), 5) % 2 })
const inBox = (u: number, v: number, r: { x: number; y: number; w: number; h: number }) => u >= r.x && u < r.x + r.w && v >= r.y && v < r.y + r.h
const edge = (u: number, v: number, r: { x: number; y: number; w: number; h: number }) => Math.min(u - r.x, r.x + r.w - 1 - u, v - r.y, r.y + r.h - 1 - v)
function world(u: number, v: number, t: number): number[] {
  const ra = a(t), rc = c(t)
  if (inBox(u, v, ra)) return edge(u, v, ra) < 2 + ra.boil ? [25, 22, 30] : [90, 120, 190]
  if (inBox(u, v, rc)) return edge(u, v, rc) < 2 + rc.boil ? [25, 22, 30] : [60, 170, 90]
  if (inBox(u, v, b)) return edge(u, v, b) < 2 ? [25, 22, 30] : [200, 150, 110]
  // Planks with dark seams, like the wagon's bed.
  const shade = 30 * ((((Math.floor(u / 9) * 37 + Math.floor(v / 13) * 91) % 17) / 17) - .5)
  return Math.floor(u) % 9 === 0 ? [45, 50, 60] : [120 + shade, 110 + shade, 100 + shade]
}
// Rendered soft, as a compositor and an encoder leave a painting, each pixel a tent-weighted mean of the world
// across two pixels: the half-pixel frames are then not point-sampled, and a 1 px seam does not read as a change.
const render = (at: (u: number, v: number, t: number) => number[], width: number, height: number, count: number): PixelFrame[] => Array.from({ length: count }, (_, t) => {
  const data = new Float32Array(width * height * 3)
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const sum = [0, 0, 0]
    for (const [d, weight] of [[-1, 1], [-.5, 2], [0, 3], [.5, 2], [1, 1]]) at(x + d + PAN * t, y, t).forEach((v, c) => { sum[c] += v * weight / 9 })
    data.set(sum, (y * width + x) * 3)
  }
  return { width, height, data }
})
const frames = render(world, W, H, FRAMES)
const source: PixelFrameSource = { count: FRAMES, width: W, height: H, frame: async t => frames[t] }
const camera = cameraPath(W, H, frames.slice(1).map(() => ({ dx: -PAN, dy: 0 })))
// The merged silhouettes: the three drawings, a bridge of scenery from A to B from frame 6 (before it the plate
// sees that scenery, as market-pan's plate sees the wagon wherever the walkers do not always stand), and one
// from C to A.
const gap = (u: number, v: number, t: number) => t >= 6 && u >= a(t).x + a(t).w && u < b.x && v >= 60 && v < 90
const link = (u: number, v: number, t: number) => u >= c(t).x + c(t).w && u < a(t).x && v >= 70 && v < 80
const silhouettes: SceneSilhouettes = { width: W, height: H, options: { minimumArea: 100 }, frames: frames.map((_, t) => {
  const mask = new Uint8Array(W * H)
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const u = x + PAN * t
    mask[y * W + x] = Number(inBox(u, y, a(t)) || inBox(u, y, b) || inBox(u, y, c(t)) || gap(u, y, t) || link(u, y, t))
  }
  return { packed: packMask(mask), area: 0, components: [] }
}) }

/**
 * Of each region at frame t, the fraction still inside the silhouette after the carve. The gap leaves out its
 * columns beside A's and B's lines, whose 3x3 patches hold the line and stay with the drawing.
 */
function kept(carved: SceneSilhouettes, t: number) {
  const mask = unpackMask(carved.frames[t].packed, W * H), count = { a: [0, 0], b: [0, 0], c: [0, 0], gap: [0, 0] }
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const u = x + PAN * t, p = y * W + x
    const key = inBox(u, y, a(t)) ? 'a' : inBox(u, y, b) ? 'b' : inBox(u, y, c(t)) ? 'c' : gap(u, y, t) && u >= a(t).x + a(t).w + 1 && u < b.x - 1 ? 'gap' : undefined
    if (!key) continue
    count[key][0]++; count[key][1] += mask[p]
  }
  // An empty region reads NaN, which fails every check.
  return Object.fromEntries(Object.entries(count).map(([k, [n, m]]) => [k, n ? m / n : NaN])) as Record<keyof typeof count, number>
}

test('what holds still across the scene leaves the merged silhouettes, what moves or arrived and stopped stays', async () => {
  const evidence = await measureDrawingEvidence(source, camera, { rigid: [] })
  const carved = await carveStill(source, camera, evidence, silhouettes)
  const middle = kept(carved, 13), late = kept(carved, 23)
  assert.ok(middle.gap < .05, `the scenery between A and B is carved: ${(middle.gap * 100).toFixed(1)}% kept`)
  assert.ok(middle.b < .1, `B, which never changes, is background: ${(middle.b * 100).toFixed(1)}% kept`)
  assert.ok(middle.a > .95, `A, walking, is kept: ${(middle.a * 100).toFixed(1)}%`)
  assert.ok(late.a > .95, `A late: ${(late.a * 100).toFixed(1)}%`)
  assert.ok(late.c > .95, `C, which walked in and stopped, is kept after it stops: ${(late.c * 100).toFixed(1)}%`)
})

// The rules past the plate flood, on a second pan over planks. D walks in, stands from frame 15 to 41 over
// planks the plate saw first, and walks off. F stands from the start to frame 14, so the plate there is F; the
// planks it leaves show until G arrives over them at 42, larger, inside a bridge the silhouettes put over them. K
// never changes, inside a ring of boiling line that no flood crosses. H comes down into view by frame 3 and
// stands to frame 35, so the plate there is H too, then walks off, leaving planks no silhouette covers. S never
// changes either, and waves a small arm the carve of S leaves on its own; a speck on S flickers for two frames.
const W2 = 260, H2 = 120, FRAMES2 = 60
const d = (t: number) => { const h = hold(t); return { x: h < 5 ? 20 - 16 * (5 - h) : h <= 13 ? 20 : 20 + 16 * (h - 13), y: 30 + (h < 5 || h > 13 ? bob(h) : 0), w: 24, h: 50, boil: h < 5 || h > 13 ? h % 2 : 0 } }
const f = { x: 90, y: 30, w: 30, h: 50 }, g = { x: 86, y: 26, w: 38, h: 58 }, k = { x: 180, y: 40, w: 20, h: 20 }, ring = { x: 174, y: 34, w: 32, h: 32 }
const hh = (t: number) => ({ x: 135, y: hold(t) < 1 ? -40 : hold(t) < 12 ? 35 : 35 - 12 * (hold(t) - 11), w: 24, h: 50 }), still = { x: 55, y: 45, w: 20, h: 30 }
const arm = (t: number) => ({ x: 75, y: hold(t) % 2 ? 59 : 55, w: 6, h: 4 }), reach = { x: 75, y: 55, w: 6, h: 8 }, speck = { x: 60, y: 60, w: 5, h: 5 }
function world2(u: number, v: number, t: number): number[] {
  const rd = d(t)
  if (inBox(u, v, rd)) return edge(u, v, rd) < 2 + rd.boil ? [25, 22, 30] : [60, 90, 170]
  if (t < 15 && inBox(u, v, f)) return edge(u, v, f) < 2 ? [25, 22, 30] : [150, 90, 60]
  if (t >= 42 && inBox(u, v, g)) return edge(u, v, g) < 2 ? [25, 22, 30] : [70, 160, 200]
  if (inBox(u, v, k)) return edge(u, v, k) < 2 ? [25, 22, 30] : [200, 150, 110]
  if (inBox(u, v, hh(t))) return edge(u, v, hh(t)) < 2 ? [25, 22, 30] : [170, 110, 150]
  if ((t === 30 || t === 31) && inBox(u, v, speck)) return [30, 200, 230]
  if (inBox(u, v, still)) return edge(u, v, still) < 2 ? [25, 22, 30] : [140, 140, 90]
  if (inBox(u, v, arm(t))) return [60, 60, 200]
  if (inBox(u, v, ring)) return (Math.floor(u / 2) + Math.floor(v / 2) + hold(t)) % 2 ? [25, 22, 30] : [90, 120, 190]
  const shade = 30 * ((((Math.floor(u / 9) * 37 + Math.floor(v / 13) * 91) % 17) / 17) - .5)
  return Math.floor(u) % 9 === 0 ? [45, 50, 60] : [120 + shade, 110 + shade, 100 + shade]
}
const frames2 = render(world2, W2, H2, FRAMES2)
const source2: PixelFrameSource = { count: FRAMES2, width: W2, height: H2, frame: async t => frames2[t] }
const camera2 = cameraPath(W2, H2, frames2.slice(1).map(() => ({ dx: -PAN, dy: 0 })))
const region2 = (u: number, v: number, t: number) => inBox(u, v, d(t)) ? 'd' : t < 42 && inBox(u, v, f) ? 'f' : t >= 42 && inBox(u, v, g) ? 'g' : inBox(u, v, k) ? 'k'
  : inBox(u, v, ring) ? 'ring' : inBox(u, v, hh(t)) ? 'h' : inBox(u, v, speck) ? 'speck' : inBox(u, v, still) ? 's' : inBox(u, v, reach) ? 'arm' : undefined
const silhouettes2: SceneSilhouettes = { width: W2, height: H2, options: { minimumArea: 100 }, frames: frames2.map((_, t) => {
  const mask = new Uint8Array(W2 * H2)
  for (let y = 0; y < H2; y++) for (let x = 0; x < W2; x++) mask[y * W2 + x] = Number(!!region2(x + PAN * t, y, t))
  return { packed: packMask(mask), area: 0, components: [] }
}) }

test('drawings that stood still for part of the shot stay, the scenery one uncovered goes, and so does what holds still inside a boiling ring', async () => {
  const evidence = await measureDrawingEvidence(source2, camera2, { rigid: [] })
  const carved = await carveStill(source2, camera2, evidence, silhouettes2), t = 30
  const mask = unpackMask(carved.frames[t].packed, W2 * H2), count: Record<string, [number, number]> = { d: [0, 0], f: [0, 0], k: [0, 0], h: [0, 0], s: [0, 0], arm: [0, 0], speck: [0, 0] }
  // K without its rim, where the soft rendering mixes the ring's boil in.
  for (let y = 0; y < H2; y++) for (let x = 0; x < W2; x++) {
    const u = x + PAN * t, key = region2(u, y, t)
    if (!key || !count[key] || (key === 'k' && edge(u, y, k) < 2)) continue
    count[key][0]++; count[key][1] += mask[y * W2 + x]
  }
  const kept = Object.fromEntries(Object.entries(count).map(([key, [n, m]]) => [key, n ? m / n : NaN]))
  assert.ok(kept.d > .95, `D, standing between two walks, is kept: ${(kept.d * 100).toFixed(1)}%`)
  assert.ok(kept.f < .1, `the planks F uncovered are carved: ${(kept.f * 100).toFixed(1)}% kept`)
  assert.ok(kept.k < .1, `K, still inside the ring, is carved: ${(kept.k * 100).toFixed(1)}% kept`)
  assert.ok(kept.h > .95, `H, standing from when it came into view until it walks off, is kept: ${(kept.h * 100).toFixed(1)}%`)
  assert.ok(kept.s < .1, `S is carved: ${(kept.s * 100).toFixed(1)}% kept`)
  assert.ok(kept.arm > .9, `the arm it waves is kept, however small: ${(kept.arm * 100).toFixed(1)}%`)
  assert.ok(kept.speck === 0, `the speck that flickers is not a layer: ${(kept.speck * 100).toFixed(1)}% kept`)
})

// A flat layer that stops, as market-pan's red coat does: over planks on a slow pan, A walks on threes and its
// silhouettes trail its last drawing, so planks it leaves are covered three frames and then shown for good; C,
// flat red with an outline, walks in over planks and stops at frame 18, and from frame 30 its silhouettes lose
// the lower half of its inside, open at the bottom, as ink evidence does once a flat drawing stops.
const W3 = 260, H3 = 150, FRAMES3 = 42, PAN3 = -1.25, RED = [40, 40, 150], OUTLINE = [25, 22, 30]
const a3 = (t: number) => ({ x: 20 + 6 * hold(t), y: 40 + bob(hold(t)), w: 40, h: 80, boil: hold(t) % 2 })
const c3 = (t: number) => { const d = Math.min(hold(t), 6); return { x: 210 - 10 * d, y: 35 + bob(d), w: 50, h: 80, boil: d % 2 } }
const planks = (u: number, v: number) => {
  const shade = 30 * ((((Math.floor(u / 9) * 37 + Math.floor(v / 13) * 91) % 17) / 17) - .5)
  return Math.floor(u) % 9 === 0 ? [45, 50, 60] : [120 + shade, 110 + shade, 100 + shade]
}
function world3(u: number, v: number, t: number): number[] {
  const ra = a3(t), rc = c3(t)
  if (inBox(u, v, rc)) return edge(u, v, rc) < 2 + rc.boil ? OUTLINE : RED
  if (inBox(u, v, ra)) return edge(u, v, ra) < 2 + ra.boil ? OUTLINE : [90, 120, 190]
  return planks(u, v)
}
const render3 = (at: (u: number, v: number, t: number) => number[]): PixelFrame[] => Array.from({ length: FRAMES3 }, (_, t) => {
  const data = new Float32Array(W3 * H3 * 3)
  for (let y = 0; y < H3; y++) for (let x = 0; x < W3; x++) {
    const sum = [0, 0, 0]
    for (const [d, weight] of [[-1, 1], [-.5, 2], [0, 3], [.5, 2], [1, 1]]) at(x + d + PAN3 * t, y, t).forEach((v, k) => { sum[k] += v * weight / 9 })
    data.set(sum, (y * W3 + x) * 3)
  }
  return { width: W3, height: H3, data }
})
const frames3 = render3(world3), scenery3 = render3(planks)
const source3: PixelFrameSource = { count: FRAMES3, width: W3, height: H3, frame: async t => frames3[t] }
const camera3 = cameraPath(W3, H3, frames3.slice(1).map(() => ({ dx: -PAN3, dy: 0 })))
// C's lost inside from frame 30: the lower half of its box within 5 px of its sides, down through its bottom edge.
const hole3 = (u: number, v: number, t: number) => { const r = c3(t); return t >= 30 && u >= r.x + 5 && u < r.x + r.w - 5 && v >= r.y + 40 && v < r.y + r.h }
const silhouettes3: SceneSilhouettes = { width: W3, height: H3, options: { minimumArea: 400 }, frames: frames3.map((_, t) => {
  const mask = new Uint8Array(W3 * H3)
  for (let y = 0; y < H3; y++) for (let x = 0; x < W3; x++) {
    const u = x + PAN3 * t
    mask[y * W3 + x] = Number(inBox(u, y, a3(t)) || (t >= 3 && inBox(u, y, a3(t - 3))) || (inBox(u, y, c3(t)) && !hole3(u, y, t)))
  }
  return { packed: packMask(mask), area: 0, components: [] }
}) }

test('a flat layer that stops keeps the inside its silhouettes lost, and the plate does not learn it', async () => {
  const evidence = await measureDrawingEvidence(source3, camera3, { rigid: [] })
  const result = await carveStill(source3, camera3, evidence, silhouettes3), without = await carveStill(source3, camera3, evidence, silhouettes3, { covering: 0 })
  // Every measure first, then the checks, so a failure reports them all.
  const report: string[] = [], checks: boolean[] = []
  // The hole, 2 px in from its sides, inside the silhouettes at frames after the stop.
  for (const t of [30, 35, 41]) {
    const mask = unpackMask(result.frames[t].packed, W3 * H3)
    let n = 0, inside = 0
    for (let y = 0; y < H3; y++) for (let x = 0; x < W3; x++) { const u = x + PAN3 * t; if (!hole3(u - 2, y, t) || !hole3(u + 2, y, t)) continue; n++; inside += mask[y * W3 + x] }
    checks.push(n > 1000 && inside / n > .95); report.push(`frame ${t}: ${inside} of C's ${n} hole pixels are in the silhouettes`)
  }
  // Nothing added outside C's box: the planks A leaves stay out.
  let elsewhere = 0
  for (let t = 0; t < FRAMES3; t++) {
    const before = unpackMask(without.frames[t].packed, W3 * H3), after = unpackMask(result.frames[t].packed, W3 * H3)
    for (let y = 0; y < H3; y++) for (let x = 0; x < W3; x++) { const p = y * W3 + x; if (after[p] && !before[p] && !inBox(x + PAN3 * t, y, c3(t))) elsewhere++ }
  }
  checks.push(elsewhere === 0); report.push(`${elsewhere} pixels were added outside C`)
  // The plate at frame 35 inside the hole is the planks C stands on, never C's red.
  const rendered = renderPlate(await buildLayerPlate(source3, camera3, result), camera3, 35)
  let n = 0, planked = 0, red = 0
  for (let y = 0; y < H3; y++) for (let x = 0; x < W3; x++) {
    const u = x + PAN3 * 35, p = y * W3 + x, q = p * 3
    if (!hole3(u - 3, y, 35) || !hole3(u + 3, y, 35) || !hole3(u, y - 3, 35) || !rendered.known[p]) continue
    const off = (ref: ArrayLike<number>, at: number) => Math.max(...[0, 1, 2].map(k => Math.abs(rendered.data[q + k] - ref[at + k])))
    n++
    if (off(scenery3[35].data, q) <= 12) planked++
    if (off(RED, 0) <= 30) red++
  }
  checks.push(n > 1000 && planked / n > .95 && red === 0); report.push(`of ${n} known plate pixels in the hole, ${planked} are the planks and ${red} C's red`)
  assert.ok(checks.every(Boolean), report.map((line, k) => `${checks[k] ? 'ok' : 'FAILED'}: ${line}`).join('; '))
})

test('the plate samples what the still carve gave up right beside the silhouettes, and nothing inside them', async () => {
  // A still camera over a gradient with a box always inside the silhouettes: the plate never samples within its
  // 3 px margin, so the strip beside the box is unknown unless the carve says it shows the scenery.
  const w = 120, h = 80, count = 12, box = { x: 40, y: 20, w: 20, h: 40 }, strip = (x: number, y: number) => x >= 60 && x < 63 && y >= 20 && y < 60
  const at = (x: number, y: number) => inBox(x, y, box) ? [200, 40, 40] : [60 + x, 90 + y, 120]
  const still = Array.from({ length: count }, () => ({ width: w, height: h, data: Float32Array.from({ length: w * h * 3 }, (_, i) => at(Math.floor(i / 3) % w, Math.floor(i / 3 / w))[i % 3]) }))
  const frames: PixelFrameSource = { count, width: w, height: h, frame: async t => still[t] }, fixed = cameraPath(w, h, still.slice(1).map(() => ({ dx: 0, dy: 0 })))
  const mask = Uint8Array.from({ length: w * h }, (_, p) => Number(inBox(p % w, Math.floor(p / w), box)))
  const silhouettes: SceneSilhouettes = { width: w, height: h, options: {}, frames: still.map(() => ({ packed: packMask(mask), area: 0, components: [] })) }
  // Clear: the strip, and a column inside the box that must stay out anyway.
  const clear = still.map(() => packMask(Uint8Array.from({ length: w * h }, (_, p) => { const x = p % w, y = Math.floor(p / w); return Number(strip(x, y) || (x === 50 && y >= 20 && y < 60)) })))
  const measure = async (options: { clear?: Uint8Array[] }) => {
    // A still camera puts the frame's pixel p on atlas point p shifted by the atlas margin.
    const plate = await buildLayerPlate(frames, fixed, silhouettes, { ...options, drift: 0 }), { atlas } = plate
    let known = 0, right = 0, inside = 0
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const a = (y - atlas.y) * atlas.width + x - atlas.x
      if (x === 50 && y >= 22 && y < 58) inside += plate.count[a] ? 1 : 0
      if (!strip(x, y) || y < 22 || y >= 58 || !plate.count[a]) continue
      known++
      if ([0, 1, 2].every(c => Math.abs(plate.data[a * 3 + c] - at(x, y)[c]) <= 2)) right++
    }
    return { known, right, inside }
  }
  const without = await measure({}), withClear = await measure({ clear })
  assert.equal(without.known, 0, `without clear the strip is unknown: ${without.known} known`)
  assert.ok(withClear.right >= 90, `with clear the strip is the scenery: ${withClear.right} of ${withClear.known} known right`)
  assert.equal(withClear.inside, 0, `a clear pixel inside the silhouettes is never sampled: ${withClear.inside}`)
})

test('the plate is the longest stretch a point holds, not the first: scenery a drawing stood on first and another covers again goes', async () => {
  // P stands over planks from the first frame to 12, the planks show from 13 to 28, and Q covers them from 29 to
  // the end, all inside one bridge of the silhouettes. The planks hold 16 frames, under the span flood's 18, and
  // P held first for only 13, so only the longer stretch makes the planks the plate.
  const w = 200, h = 120, count = 40, spot = { x: 70, y: 30, w: 40, h: 50 }, bridge = { x: 60, y: 22, w: 60, h: 66 }
  const at = (u: number, v: number, t: number): number[] => {
    if (inBox(u, v, spot) && t <= 12) return edge(u, v, spot) < 2 ? [25, 22, 30] : [200, 190, 60]
    if (inBox(u, v, spot) && t >= 29) return edge(u, v, spot) < 2 ? [25, 22, 30] : [60, 170, 90]
    const shade = 30 * ((((Math.floor(u / 9) * 37 + Math.floor(v / 13) * 91) % 17) / 17) - .5)
    return Math.floor(u) % 9 === 0 ? [45, 50, 60] : [120 + shade, 110 + shade, 100 + shade]
  }
  const shots = render(at, w, h, count), frames: PixelFrameSource = { count, width: w, height: h, frame: async t => shots[t] }
  const panned = cameraPath(w, h, shots.slice(1).map(() => ({ dx: -PAN, dy: 0 })))
  const silhouettes: SceneSilhouettes = { width: w, height: h, options: { minimumArea: 100 }, frames: shots.map((_, t) => {
    const mask = new Uint8Array(w * h)
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) mask[y * w + x] = Number(inBox(x + PAN * t, y, bridge))
    return { packed: packMask(mask), area: 0, components: [] }
  }) }
  const evidence = await measureDrawingEvidence(frames, panned, { rigid: [] }), carved = await carveStill(frames, panned, evidence, silhouettes)
  const share = (t: number) => {
    const mask = unpackMask(carved.frames[t].packed, w * h)
    let n = 0, m = 0
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const u = x + PAN * t; if (!inBox(u, y, spot) || edge(u, y, spot) < 3) continue; n++; m += mask[y * w + x] }
    return m / n
  }
  assert.ok(share(20) < .1, `the planks shown from 13 to 28 are carved at 20: ${(share(20) * 100).toFixed(1)}% kept`)
  assert.ok(share(6) > .9, `P, which stood there first, is kept at 6: ${(share(6) * 100).toFixed(1)}%`)
})
