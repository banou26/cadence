import assert from 'node:assert/strict'
import { before, test } from 'node:test'
import { initOpenCV } from '@banou/opencv-wasm'
import { cameraPath, frameOffset, worldAtlas } from '../src/pixel-drawings.ts'
import type { PixelFrame } from '../src/pixel-frame.ts'
import { buildLayerPlate, measureDrawingEvidence, packMask, unpackMask, type PixelFrameSource, type SceneSilhouettes } from '../src/pixel-layers.ts'
import { renderPlate } from '../src/pixel-plate.ts'
import { createPool } from '../src/pixel-pool.ts'
import { carveStill, heldPlate } from '../src/pixel-still.ts'
import { voteRegions, voteStretches, type VoteStretches } from '../src/pixel-vote.ts'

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
const render = (at: (u: number, v: number, t: number) => number[], width: number, height: number, count: number, pan = PAN): PixelFrame[] => Array.from({ length: count }, (_, t) => {
  const data = new Float32Array(width * height * 3)
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const sum = [0, 0, 0]
    for (const [d, weight] of [[-1, 1], [-.5, 2], [0, 3], [.5, 2], [1, 1]]) at(x + d + pan * t, y, t).forEach((v, c) => { sum[c] += v * weight / 9 })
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
  // P held first for only 13, so without the vote only the longer stretch makes the planks the plate; with it, the
  // planks are the scenery P revealed.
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
  const evidence = await measureDrawingEvidence(frames, panned, { rigid: [] })
  for (const vote of [undefined, false as const]) {
    const carved = await carveStill(frames, panned, evidence, silhouettes, vote === false ? { vote } : {}), label = vote === false ? 'without the vote' : 'with the vote'
    const share = (t: number) => {
      const mask = unpackMask(carved.frames[t].packed, w * h)
      let n = 0, m = 0
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const u = x + PAN * t; if (!inBox(u, y, spot) || edge(u, y, spot) < 3) continue; n++; m += mask[y * w + x] }
      return m / n
    }
    assert.ok(share(20) < .1, `${label}, the planks shown from 13 to 28 are carved at 20: ${(share(20) * 100).toFixed(1)}% kept`)
    assert.ok(share(6) > .9, `${label}, P, which stood there first, is kept at 6: ${(share(6) * 100).toFixed(1)}%`)
  }
})

// The case the vote exists for, from the wheel critic: R stands over planks from the first frame, so it is the first
// held stretch there, then walks off; the planks it leaves show for 21 frames and are then covered by Q, walking in
// behind it. The group's silhouettes bridge Q to R, so those points are inside a silhouette in every frame
// (market-pan's wheel under the man in white's robe). Open, R's silhouette loses its lowest 6 rows while it stands,
// as ink evidence loses a flat drawing that holds still, and the bridge spans R's rows.
const W4 = 260, H4 = 130, FRAMES4 = 60, WHITE = [205, 210, 215]
type Box = { x: number; y: number; w: number; h: number; boil?: number }
const r4 = (t: number): Box => { const h = hold(t); return h <= 6 ? { x: 120, y: 25, w: 50, h: 70, boil: 0 } : { x: 120 + 4 * (h - 6), y: 25 + bob(h), w: 50, h: 70, boil: h % 2 } }
const q4 = (t: number): Box => { const h = hold(t); return { x: 28 + 4 * h, y: 27 + bob(h + 1), w: 40, h: 70, boil: h % 2 } }
const world4 = (u: number, v: number, t: number): number[] => {
  const rr = r4(t), rq = q4(t)
  if (inBox(u, v, rr)) return edge(u, v, rr) < 2 + (rr.boil ?? 0) ? OUTLINE : WHITE
  if (inBox(u, v, rq)) return edge(u, v, rq) < 2 + (rq.boil ?? 0) ? OUTLINE : [60, 60, 170]
  return planks(u, v)
}
const frames4 = render(world4, W4, H4, FRAMES4), bare4 = render(planks, W4, H4, FRAMES4)
const source4: PixelFrameSource = { count: FRAMES4, width: W4, height: H4, frame: async t => frames4[t] }
const camera4 = cameraPath(W4, H4, frames4.slice(1).map(() => ({ dx: -PAN, dy: 0 })))
const silhouettes4 = (open: boolean): SceneSilhouettes => ({ width: W4, height: H4, options: { minimumArea: 100 }, frames: frames4.map((_, t) => {
  const bridge = (u: number, v: number) => u >= q4(t).x + q4(t).w && u < r4(t).x && v >= (open ? 25 : 35) && v < (open ? 97 : 85)
  const lost = (u: number, v: number) => open && t <= 20 && inBox(u, v, r4(t)) && v >= r4(t).y + r4(t).h - 6
  const mask = new Uint8Array(W4 * H4)
  for (let y = 0; y < H4; y++) for (let x = 0; x < W4; x++) { const u = x + PAN * t; mask[y * W4 + x] = Number((inBox(u, y, r4(t)) && !lost(u, y)) || inBox(u, y, q4(t)) || bridge(u, y)) }
  return { packed: packMask(mask), area: 0, components: [] }
}) })

test('scenery a drawing stood on from the first frame goes once it walks off, and the plate learns it, though another covers it again', async () => {
  const evidence = await measureDrawingEvidence(source4, camera4, { rigid: [] }), report: string[] = [], checks: boolean[] = []
  for (const open of [false, true]) {
    const result = await carveStill(source4, camera4, evidence, silhouettes4(open)), label = open ? 'open' : 'closed'
    const kept = (t: number, where: (u: number, v: number, t: number) => boolean) => {
      const mask = unpackMask(result.frames[t].packed, W4 * H4)
      let n = 0, m = 0
      for (let y = 0; y < H4; y++) for (let x = 0; x < W4; x++) { const u = x + PAN * t; if (!where(u, y, t)) continue; n++; m += mask[y * W4 + x] }
      return { n, m }
    }
    // R's inside over world columns 124 to 140, and the planks there at rows 40 to 80 wherever neither drawing is within 3 px.
    const inR = (u: number, v: number, t: number) => inBox(u, v, r4(t)) && edge(u, v, r4(t)) >= 4 && u >= 124 && u < 141
    const planked = (u: number, v: number, t: number) => u >= 124 && u < 141 && v >= 40 && v < 80 && ![r4(t), q4(t)].some(box => inBox(u - 3, v, box) || inBox(u + 3, v, box))
    for (const t of [6, 12, 18, 24, 27]) {
      const { n, m } = kept(t, inR)
      checks.push(t > 20 ? n === 0 || m > .95 * n : m > .95 * n); report.push(`${label}: R ${t > 20 ? 'walking' : 'standing'} at ${t}, ${m} of ${n} kept`)
    }
    let n = 0, m = 0
    for (let t = 0; t < FRAMES4; t++) { const k = kept(t, planked); n += k.n; m += k.m }
    checks.push(n > 1000 && m < .1 * n); report.push(`${label}: of the planks between them, ${m} of ${n} kept over the frames they show`)
    const rendered = renderPlate(await buildLayerPlate(source4, camera4, result, { clear: result.taken }), camera4, 40)
    let all = 0, known = 0, right = 0, white = 0
    for (let y = 40; y < 80; y++) for (let x = 0; x < W4; x++) {
      const u = x + PAN * 40, q = (y * W4 + x) * 3
      if (u < 124 || u >= 141) continue
      all++
      if (!rendered.known[y * W4 + x]) continue
      known++
      if ([0, 1, 2].every(k => Math.abs(rendered.data[q + k] - bare4[40].data[q + k]) <= 12)) right++
      if ([0, 1, 2].every(k => Math.abs(rendered.data[q + k] - WHITE[k]) <= 30)) white++
    }
    checks.push(known > .8 * all && right > .9 * known && white === 0); report.push(`${label}: the scene plate at 40 over those columns, ${known} of ${all} known, ${right} the planks, ${white} R's white`)
  }
  assert.ok(checks.every(Boolean), report.map((line, k) => `${checks[k] ? 'ok' : 'FAILED'}: ${line}`).join('; '))
})

// A drawing that stands over scenery no frame has shown yet, then walks off: R, light with folds, stands over a
// spoked wheel from the first frame to 17 and walks right 8 px a drawing; the wheel shows from then on to the end,
// arrival-shaped, inside a silhouette bridge in every frame, as market-pan's wheel behind the man in white.
test('scenery uncovered for good by a drawing that stood from the first frame goes, and the drawing stays while it stands', async () => {
  const w = 260, h = 150, count = 48, wheel = { x: 108, y: 52, w: 48, h: 56 }, bridge = { x: 96, y: 36, w: 200, h: 88 }
  const robe = (t: number) => ({ x: 100 + 8 * Math.max(0, hold(t) - 5), y: 40, w: 64, h: 80 })
  const at = (u: number, v: number, t: number): number[] => {
    const r = robe(t)
    if (inBox(u, v, r)) return edge(u, v, r) < 2 ? OUTLINE : (Math.floor(u - r.x) * 7919 + Math.floor((v - r.y) / 9) * 104729) % 23 < 3 ? [150, 155, 165] : [205, 208, 212]
    if (inBox(u, v, wheel)) {
      const a = Math.atan2(v - 80, u - 132), d = Math.hypot(v - 80, u - 132)
      return d > 26 ? [40, 34, 30] : Math.floor((a + Math.PI) * 8 / Math.PI) % 2 ? [45, 38, 32] : [150, 140, 125]
    }
    return planks(u, v)
  }
  const shots = render(at, w, h, count), frames: PixelFrameSource = { count, width: w, height: h, frame: async t => shots[t] }
  const panned = cameraPath(w, h, shots.slice(1).map(() => ({ dx: -PAN, dy: 0 })))
  const silhouettes: SceneSilhouettes = { width: w, height: h, options: { minimumArea: 100 }, frames: shots.map((_, t) => {
    const mask = new Uint8Array(w * h)
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const u = x + PAN * t; mask[y * w + x] = Number(inBox(u, y, robe(t)) || inBox(u, y, bridge)) }
    return { packed: packMask(mask), area: 0, components: [] }
  }) }
  const evidence = await measureDrawingEvidence(frames, panned, { rigid: [] }), carved = await carveStill(frames, panned, evidence, silhouettes)
  const kept = (t: number, inside: (u: number, v: number) => boolean) => {
    const mask = unpackMask(carved.frames[t].packed, w * h)
    let n = 0, m = 0
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const u = x + PAN * t; if (!inside(u, y)) continue; n++; m += mask[y * w + x] }
    return m / n
  }
  const robeAt10 = kept(10, (u, v) => inBox(u, v, robe(10)) && edge(u, v, robe(10)) >= 3), wheelAt44 = kept(44, (u, v) => inBox(u, v, wheel) && edge(u, v, wheel) >= 2 && !inBox(u, v, robe(44)))
  assert.ok(robeAt10 > .9 && wheelAt44 < .1, `R standing at 10 kept ${(robeAt10 * 100).toFixed(1)}%, the wheel at 44 kept ${(wheelAt44 * 100).toFixed(1)}%`)
})

// A light drawing's folds, fixed to it: dark columns of 9-row blocks.
const folds = (u: number, v: number, r: Box) => (Math.floor(u - r.x) * 7919 + Math.floor((v - r.y) / 9) * 104729) % 23 < 3 ? [150, 155, 165] : [205, 208, 212]

// A drawing that stands while another's arm passes in front, as the man in white stands while the girl and the staff
// pass: S walks in from the right and stops at frame 21 for good; an arm sweeps right across its lowest rows twice,
// 8 px a frame, over each point for two frames. S's value there splits into three held stretches, and the middle
// one's own edges are the arm's, which read covered and revealed as scenery's do; followed across the arm, the value
// first shows at S's stop, an arrival. While S stands its silhouette loses its lowest rows, as a drawing that holds
// still loses its ink, which lets a carve in. Judged on its own edges instead, market-pan's white robe is carved 38.2%
// at frame 52 and 34.1% at 67, against 0.0% and 0.2%.
test('a drawing stays whole while another\'s arm passes over it: its value is followed across the arm to its arrival', async () => {
  const w = 260, h = 130, count = 72, pan = -.75, bridge = { x: 20, y: 18, w: 190, h: 79 }
  const s = (t: number): Box => ({ x: hold(t) < 7 ? 140 + 8 * (7 - hold(t)) : 140, y: 25, w: 40, h: 80 })
  const arm = (t: number): Box | undefined => { for (const f of [16, 31]) if (t >= f && t <= f + 30) return { x: 8 * (t - f), y: 85, w: 14, h: 16 } }
  const at = (u: number, v: number, t: number): number[] => {
    const a = arm(t), r = s(t)
    if (a && inBox(u, v, a)) return Math.floor(u - a.x) % 4 < 2 ? [200, 60, 60] : [120, 30, 30]
    if (inBox(u, v, r)) return edge(u, v, r) < 2 ? OUTLINE : folds(u, v, r)
    return planks(u, v)
  }
  const shots = render(at, w, h, count, pan), frames: PixelFrameSource = { count, width: w, height: h, frame: async t => shots[t] }
  const panned = cameraPath(w, h, shots.slice(1).map(() => ({ dx: -pan, dy: 0 })))
  const silhouettes: SceneSilhouettes = { width: w, height: h, options: { minimumArea: 100 }, frames: shots.map((_, t) => {
    const mask = new Uint8Array(w * h), a = arm(t)
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const u = x + pan * t; mask[y * w + x] = Number(inBox(u, y, bridge) || (inBox(u, y, s(t)) && !(hold(t) >= 7 && y >= 97)) || (!!a && inBox(u, y, a))) }
    return { packed: packMask(mask), area: 0, components: [] }
  }) }
  const evidence = await measureDrawingEvidence(frames, panned, { rigid: [] }), carved = await carveStill(frames, panned, evidence, silhouettes)
  // S's inside over the arm's rows, wherever the arm is not within 3 px.
  const kept = [30, 45, 60, 70].map(t => {
    const mask = unpackMask(carved.frames[t].packed, w * h), r = s(t), a = arm(t)
    let n = 0, m = 0
    for (let y = 85; y < 97; y++) for (let x = 0; x < w; x++) { const u = x + pan * t; if (!inBox(u, y, r) || edge(u, y, r) < 3 || (a && u >= a.x - 3 && u < a.x + a.w + 3)) continue; n++; m += mask[y * w + x] }
    return m / n
  })
  assert.ok(kept.every(share => share > .9), `S under the arm's rows kept at 30, 45, 60 and 70: ${kept.map(share => (share * 100).toFixed(1)).join(', ')}%`)
})

// Scenery a flat drawing stops over, which the group's silhouettes bridged until then, as market-pan's wagon left of
// the red coat, seen only in frames 15 to 37: test 3's C walks in and stops at 18, and from 30 its silhouettes lose
// the lower half of its inside. The frames showing C there, no longer covered, would count against the planks'
// plate, but the vote calls C's stretch a layer's, which shelters them. Unsheltered, the scene plate at frame 70 knows
// 16.3% of market-pan's wagon there, against 65.0%.
test('scenery a flat drawing stops over goes while it shows, though the drawing\'s silhouettes lose its inside', async () => {
  const spot = { x: 150, y: 35, w: 50, h: 82 }
  const silhouettes: SceneSilhouettes = { ...silhouettes3, frames: silhouettes3.frames.map((frame, t) => {
    if (t >= 18) return frame
    const mask = unpackMask(frame.packed, W3 * H3)
    for (let y = 0; y < H3; y++) for (let x = 0; x < W3; x++) if (inBox(x + PAN3 * t, y, spot)) mask[y * W3 + x] = 1
    return { packed: packMask(mask), area: 0, components: [] }
  }) }
  const evidence = await measureDrawingEvidence(source3, camera3, { rigid: [] }), carved = await carveStill(source3, camera3, evidence, silhouettes)
  // The planks C comes to stand on, where they show 12 frames or more before it arrives and C is not within 3 px.
  const kept = [2, 6, 10, 13].map(t => {
    const mask = unpackMask(carved.frames[t].packed, W3 * H3)
    let n = 0, m = 0
    for (let y = 75; y < 115; y++) for (let x = 0; x < W3; x++) { const u = x + PAN3 * t; if (u < 152 || u >= 168 || inBox(u + 3, y, c3(t)) || inBox(u - 3, y, c3(t))) continue; n++; m += mask[y * W3 + x] }
    return m / n
  })
  assert.ok(kept.every(share => share < .1), `the planks C stops over, kept at 2, 6, 10 and 13: ${kept.map(share => (share * 100).toFixed(1)).join(', ')}%`)
})

// The region rules, on the vote's own input: a row of voting points in view from frame 0 to 59, each point's held
// stretches as [from, to, luma, split start, split end, sides start, sides end], each vote 0 at the edge of the
// view, 1 scenery, 2 layer or 3 undecided. The scenes that need these rules on market-pan turn on how the judge
// reads a texture, so here the votes are given.
const SCENERY = 1, LAYER = 2, UNDECIDED = 3
function regions(points: number[][][]) {
  const n = points.length, all = points.flat(), column = (k: number) => all.map(stretch => stretch[k] ?? 0)
  const band: VoteStretches = {
    first: new Int16Array(n), last: new Int16Array(n).fill(59), luma: new Float32Array(n).fill(-1), blue: new Float32Array(n), red: new Float32Array(n), held: Uint8Array.from(points.map(p => p.length)),
    stretches: {
      from: Int16Array.from(column(0)), to: Int16Array.from(column(1)), luma: Float32Array.from(column(2)), blue: new Float32Array(all.length), red: new Float32Array(all.length),
      startSplit: Uint8Array.from(column(3)), endSplit: Uint8Array.from(column(4)), startSides: Uint8Array.from(column(5)), endSides: Uint8Array.from(column(6)),
    },
  }
  return voteRegions({ x: 0, y: 0, width: n, height: 1 }, [band])
}
const repeat = <T>(count: number, make: (k: number) => T) => Array.from({ length: count }, (_, k) => make(k))

test('a region decides on five votes or more: a detail too small to carry them follows the drawing it is part of', () => {
  // A coat that walked in and stopped at frame 20 for good, its arrival read at ten points, and a badge on it of
  // another value whose stop reads as a reveal at its two. With one vote enough, the carve takes 1.6% of market-pan's
  // stopped men at frame 100, against 1.2%.
  const voted = regions([...repeat(10, () => [[20, 59, 100, LAYER]]), ...repeat(2, () => [[20, 59, 160, SCENERY]])])
  assert.deepEqual([...voted.runs.layer], repeat(12, () => 1), 'every stretch of the coat is a layer\'s, the badge\'s too')
  assert.ok(voted.luma.every(luma => luma < 0), `nothing of the coat is the plate: ${[...voted.luma].join(', ')}`)
})

test('a region the split reading calls a layer is scenery when the sides reading says so, and a layer when it cannot tell', () => {
  // Flat scenery from 10 to 40 between walking feet, whose motion the split reading takes for its own at 4 of its 10
  // starts and the sides reading at none; and a drawing standing from 45 to 58 whose arrival and leaving only the
  // split reading judges. With the split reading alone, the carve takes 15.9% of the canopy strip beside market-pan's
  // robe at frame 67, against 64.1%.
  const voted = regions([...repeat(10, k => [[10, 40, 120, k < 4 ? LAYER : SCENERY, SCENERY, SCENERY, SCENERY]]), ...repeat(10, () => [[45, 58, 200, LAYER, LAYER, UNDECIDED, UNDECIDED]])])
  assert.deepEqual([...voted.runs.layer], [...repeat(10, () => 0), ...repeat(10, () => 1)], 'the scenery is no layer, the drawing is one')
  assert.deepEqual([...voted.luma], [...repeat(10, () => 120), ...repeat(10, () => -1)], 'the scenery is the plate and the drawing is not')
})

test('a stretch no region decides is a layer when its own votes say it arrived or left at least as often as not', () => {
  // A drawing standing from 10 to 40 whose four points carry four decided votes between them, too few for a region.
  // Read as scenery instead, market-pan's plate misses 1,221 more pixels after the regrowth.
  const voted = regions([[[10, 40, 90, LAYER, UNDECIDED]], [[10, 40, 90, UNDECIDED, LAYER]], [[10, 40, 90, UNDECIDED, UNDECIDED]], [[10, 40, 90, LAYER, SCENERY]]])
  assert.deepEqual([...voted.runs.layer], [1, 1, 0, 1], 'the points whose own edges say layer are a layer\'s')
  assert.deepEqual([...voted.luma], [-1, -1, 90, -1], 'and not the plate')
})

test('the plate is the first stretch of revealed scenery, before a longer one no motion judged', () => {
  // A drawing walked off at frame 5, so the planks' starts read revealed, and the planks show to 20; a flat drawing
  // then pops in and stands to 57, with nothing at its edges to judge. The longest would be the drawing: on
  // market-pan the wagon left of the red coat is known at 56.8% of its box that way, 65.0% this way.
  const voted = regions(repeat(6, () => [[5, 20, 110, SCENERY, SCENERY], [22, 57, 60, UNDECIDED, UNDECIDED]]))
  assert.deepEqual([...voted.luma], repeat(6, () => 110), 'the planks are the plate')
})

test('a stretch that arrived and stayed is the plate on its region only when the region carries almost no arrival', () => {
  // Ten points uncovered for good at frame 20, one of whose starts both readings take for an arrival, as a drawing
  // that walked in and stopped leaves; and ten uncovered at 30 whose one arrival only the split reading sees. Only
  // the points whose own start reads revealed are let in on the first; every point of the second is.
  const votes = (k: number) => k === 0 ? LAYER : k < 6 ? SCENERY : UNDECIDED
  const voted = regions([...repeat(10, k => [[20, 59, 100, votes(k), 0, votes(k)]]), ...repeat(10, k => [[30, 59, 150, votes(k), 0, k === 0 ? UNDECIDED : votes(k)]])])
  assert.deepEqual([...voted.luma], [...repeat(10, k => votes(k) === SCENERY ? 100 : -1), ...repeat(10, () => 150)], 'the plate where each region lets its arrivals in')
})

// The value chain's two halves, on the transitions they judge: S, light with folds, stands from the first frame; a
// flat dark patch pops over its right side for frames 26 to 28, with no motion to judge; S walks left 8 px at 46,
// which the probe point at its right side reads as S leaving. The point holds S from 0 to 25 and from 29 to 45, then
// the planks. Followed across the patch, the first stretch ends where S leaves, and the second starts at the view's
// edge; on its own edges, each is the patch's, undecided.
test('a held value is followed across a few frames of another, forward to where it last shows and back to where it first did', async () => {
  const w = 120, h = 90, count = 60, patch = { x: 68, y: 35, w: 10, h: 12 }
  const s = (t: number): Box => ({ x: t < 46 ? 40 : 40 - 8 * (t - 45), y: 20, w: 40, h: 50 })
  const at = (u: number, v: number, t: number): number[] => {
    if (t >= 26 && t <= 28 && inBox(u, v, patch)) return [40, 40, 40]
    if (inBox(u, v, s(t))) return edge(u, v, s(t)) < 2 ? OUTLINE : folds(u, v, s(t))
    return planks(u, v)
  }
  const shots = render(at, w, h, count, 0), frames: PixelFrameSource = { count, width: w, height: h, frame: async t => shots[t] }
  const still = cameraPath(w, h, shots.slice(1).map(() => ({ dx: 0, dy: 0 }))), atlas = worldAtlas(still), o = frameOffset(still, atlas, 0), point = (41 + o.y) * atlas.width + 74 + o.x
  // Only the points around the probe vote.
  const mask = Uint8Array.from({ length: w * h }, (_, p) => Number(Math.abs(p % w - 74) <= 2 && Math.abs(Math.floor(p / w) - 41) <= 2))
  const silhouettes: SceneSilhouettes = { width: w, height: h, options: {}, frames: shots.map(() => ({ packed: packMask(mask), area: 0, components: [] })) }
  const edges = async (chain?: number) => {
    const band = await voteStretches(frames, still, atlas, [0, atlas.height], chain === undefined ? {} : { vote: { chain } }, silhouettes), { held, stretches } = band
    let e = 0
    for (let a = 0; a < point; a++) e += held[a]
    return Array.from({ length: held[point] }, (_, j) => [stretches.from[e + j], stretches.to[e + j], stretches.startSplit[e + j], stretches.endSplit[e + j]])
  }
  const followed = await edges(), own = await edges(0)
  assert.deepEqual(followed.map(([from, to]) => [from, to]), [[0, 25], [29, 45], [46, 59]], 'the point holds S, S again after the patch, then the planks')
  assert.deepEqual(own.map(([, , start, end]) => [start, end]), [[0, UNDECIDED], [UNDECIDED, LAYER], [SCENERY, 0]], 'on their own edges, the patch leaves S\'s stretches undecided')
  assert.deepEqual(followed.map(([, , start, end]) => [start, end]), [[0, LAYER], [0, LAYER], [SCENERY, 0]], 'followed, both of S\'s stretches run from the first frame to S leaving')
})

// With a pool, the vote's first pass and the plate's share and consistency are worked in bands of rows, each
// reading a few silhouette rows and a judgment's reach beyond its own, the regions are joined on this thread, and
// the frames are carved on the workers against the vote's runs: the critic's scene, R's silhouette open.
test('the voted plate and the carve worked by a pool, a band of rows each, are the sequential ones', async () => {
  const pool = await createPool(3)
  try {
    await pool.setFrames(frames4)
    const evidence = await measureDrawingEvidence(source4, camera4, { rigid: [] }), input = silhouettes4(true)
    const alone = await heldPlate(source4, camera4, evidence.atlas, { silhouettes: input }), shared = await heldPlate(pool.source, camera4, evidence.atlas, { silhouettes: input, pool })
    const same = (a: ArrayLike<number>, b: ArrayLike<number>) => { if (a.length !== b.length) return false; for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false; return true }
    assert.ok(alone.runs && alone.runs.layer.includes(1) && alone.runs.layer.includes(0), 'the vote calls some stretches a layer\'s and some not')
    for (const key of ['luma', 'blue', 'red', 'first', 'last', 'share', 'consistency', 'firstShown', 'lastShown'] as const) assert.ok(same(alone[key], shared[key]), `the plate's ${key} differs`)
    for (const key of ['start', 'from', 'to', 'layer'] as const) assert.ok(same(alone.runs[key], shared.runs![key]), `the runs' ${key} differ`)
    const carved = await carveStill(source4, camera4, evidence, input), carvedShared = await carveStill(pool.source, camera4, evidence, input, { pool })
    assert.ok(carved.frames.some((frame, t) => !same(frame.packed, input.frames[t].packed)), 'the carve takes something')
    for (const [t, frame] of carved.frames.entries()) assert.ok(same(frame.packed, carvedShared.frames[t].packed), `frame ${t} of the carve differs`)
  } finally { await pool.close() }
})

// The points that vote: a silhouette box in every frame over still planks, grown by `near` (4) 4-adjacent steps,
// however the atlas rows are split into bands, as the pool splits them.
test('the points that vote are those a silhouette covers, grown by four pixels, whatever band of rows reads them', async () => {
  const w = 60, h = 40, count = 14, box = { x: 20, y: 12, w: 10, h: 8 }
  const shots = render((u, v) => planks(u, v), w, h, count, 0), frames: PixelFrameSource = { count, width: w, height: h, frame: async t => shots[t] }
  const still = cameraPath(w, h, shots.slice(1).map(() => ({ dx: 0, dy: 0 }))), atlas = worldAtlas(still), o = frameOffset(still, atlas, 0)
  const mask = Uint8Array.from({ length: w * h }, (_, p) => Number(inBox(p % w, Math.floor(p / w), box)))
  const silhouettes: SceneSilhouettes = { width: w, height: h, options: {}, frames: shots.map(() => ({ packed: packMask(mask), area: 0, components: [] })) }
  const whole = await voteStretches(frames, still, atlas, [0, atlas.height], {}, silhouettes)
  const expected = Array.from({ length: atlas.width * atlas.height }, (_, a) => {
    const x = a % atlas.width - o.x, y = Math.floor(a / atlas.width) - o.y
    return Number(x >= 0 && y >= 0 && x < w && y < h && Math.max(0, box.x - x, x - box.x - box.w + 1) + Math.max(0, box.y - y, y - box.y - box.h + 1) <= 4)
  })
  assert.deepEqual([...whole.held], expected, 'the box grown by four votes, each point with its one stretch of planks')
  const cut = o.y + box.y - 2, bands = [await voteStretches(frames, still, atlas, [0, cut], {}, silhouettes), await voteStretches(frames, still, atlas, [cut, atlas.height], {}, silhouettes)]
  assert.deepEqual([...bands[0].held, ...bands[1].held], expected, 'two bands cut two rows above the box vote as the whole does')
})
