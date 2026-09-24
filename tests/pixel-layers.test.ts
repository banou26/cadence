import assert from 'node:assert/strict'
import { before, test } from 'node:test'
import { initOpenCV } from '@banou/opencv-wasm'
import { refineTranslation, coarseTranslation } from '../src/pixel-camera.ts'
import { CHANGED, measurePairChange } from '../src/pixel-change.ts'
import { cameraPath, drawingSilhouette } from '../src/pixel-drawings.ts'
import { pixelLuma, type PixelFrame } from '../src/pixel-frame.ts'
import { buildLayerPlate, measureCameraPath, measureDrawingEvidence, sceneSilhouettes, unpackMask, type PixelFrameSource } from '../src/pixel-layers.ts'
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
  // Checked against each frame's own luma too: under the pan a held line shifts its sampling phase.
  for (const [t, held] of [[4, false], [7, false], [4, true], [7, true]] as const) {
    // Every pixel the cel covers must be in the silhouette. Beyond its edge the budget is 2.5 px: half a
    // pixel of world-placement quantization, one of lent ink, one of antialiasing. The carve trims it.
    const luma = held ? Uint8Array.from(pixelLuma(await source.frame(t)), v => Math.max(0, Math.min(255, Math.round(v)))) : undefined
    const silhouette = drawingSilhouette(evidence, t, {}, luma), core = truth(t, -1), reach = truth(t, 2.5)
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

test('unmixes the antialiased edge against the plate: alpha follows true coverage and recomposes the frame', async () => {
  const { matteLayer } = await import('../src/pixel-matte.ts')
  const w = 72, h = 56, data = new Float32Array(w * h * 3), plate = new Float32Array(w * h * 3), mask = new Uint8Array(w * h), coverage = new Float32Array(w * h)
  const scenery = (x: number, y: number) => [60 + 30 * Math.sin(x / 5), 150 + 20 * Math.cos(y / 6), 90 + 25 * Math.sin((x + y) / 7)]
  const cel = (x: number, y: number) => { const r = Math.hypot((x - 36) / 18, (y - 28) / 14); return r > 1 ? undefined : r > .86 ? [30, 25, 35] : [210, 180, 120] }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const p = y * w + x, bg = scenery(x + .5, y + .5), sum = [0, 0, 0]
    let inside = 0
    for (let sy = 0; sy < 4; sy++) for (let sx = 0; sx < 4; sx++) {
      const u = x + (sx + .5) / 4, v = y + (sy + .5) / 4, f = cel(u, v)
      if (f) inside++
      const c = f ?? scenery(u, v)
      for (let k = 0; k < 3; k++) sum[k] += c[k] / 16
    }
    coverage[p] = inside / 16
    for (let k = 0; k < 3; k++) { data[p * 3 + k] = sum[k]; plate[p * 3 + k] = bg[k] }
    mask[p] = Number(Math.hypot((x + .5 - 36) / 19, (y + .5 - 28) / 15) <= 1)
  }
  const matte = matteLayer({ width: w, height: h, data }, mask, { data: plate, known: new Uint8Array(w * h).fill(1) })
  let edge = 0, error = 0, worst = 0
  for (let p = 0; p < w * h; p++) {
    if (coverage[p] > 0 && coverage[p] < 1) { edge++; error += Math.abs(matte.alpha[p] - coverage[p]) }
    let recomposed = 0
    for (let k = 0; k < 3; k++) recomposed = Math.max(recomposed, Math.abs(matte.alpha[p] * matte.color[p * 3 + k] + (1 - matte.alpha[p]) * plate[p * 3 + k] - data[p * 3 + k]))
    worst = Math.max(worst, recomposed)
  }
  assert(edge > 50, 'the fixture needs antialiased edge pixels')
  assert(error / edge < .06, `mean alpha error ${(error / edge).toFixed(3)} on ${edge} edge pixels`)
  assert(worst < .5, `recomposition over the plate differs by ${worst.toFixed(2)} codes`)
})

test('a hold pair with resampling residue on the layer does not split its drawing; a redraw does', async () => {
  const { packMask } = await import('../src/pixel-layers.ts')
  const w = 100, h = 80, size = w * h, square = new Uint8Array(size)
  for (let y = 10; y < 70; y++) for (let x = 10; x < 90; x++) square[y * w + x] = 1
  const inside = [...square.keys()].filter(p => square[p])
  const pick = (fraction: number) => Uint32Array.from(inside.filter((_, i) => i % Math.round(1 / fraction) === 0))
  const pair = (indices: Uint32Array) => ({ indices, flags: new Uint8Array(indices.length).fill(4) })
  const evidence = { camera: { width: w, height: h, positions: Array.from({ length: 4 }, () => ({ dx: 0, dy: 0 })) }, atlas: { x: 0, y: 0, width: w, height: h },
    dilation: 1, inkDilation: 1, pairs: [pair(pick(.03)), pair(pick(.4)), pair(new Uint32Array())] }
  const silhouettes = { width: w, height: h, options: {}, frames: Array.from({ length: 4 }, () => ({ packed: packMask(square), area: inside.length, components: [] })) }
  const frames = layerFrames(evidence, silhouettes)
  assert.deepEqual(frames.layers[0].drawings.map(d => [d.first, d.last]), [[0, 1], [2, 3]])
})

test('with only the band median, the carve removes overshoot but stops at the outline of a drawing that stood still', async () => {
  const { carveSilhouette } = await import('../src/pixel-refine.ts')
  const w = 64, h = 48, data = new Float32Array(w * h * 3), mask = new Uint8Array(w * h)
  const scenery = (x: number, y: number) => 90 + 10 * Math.sin(x / 9) * Math.cos(y / 11)
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const p = y * w + x, r = Math.hypot((x - 32) / 14, (y - 24) / 12)
    const value = r > 1 ? scenery(x, y) : r > .85 ? 20 : 150
    for (let k = 0; k < 3; k++) data[p * 3 + k] = value
    mask[p] = Number(Math.hypot((x - 32) / 19, (y - 24) / 17) <= 1)
  }
  // The character never moved, so the median over the shot is the frame itself.
  const unknown = { data: new Float32Array(w * h * 3), known: new Uint8Array(w * h) }
  const result = carveSilhouette(mask, { width: w, height: h, data }, unknown, { band: 20 }, { data, known: new Uint8Array(w * h).fill(1) })
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const r = Math.hypot((x - 32) / 14, (y - 24) / 12)
    if (r <= .95) assert.equal(result.mask[y * w + x], 1, `drawing pixel ${x},${y} carved through its outline`)
    if (r > 1.25) assert.equal(result.mask[y * w + x], 0, `overshoot ${x},${y} kept`)
  }
})

test('scenery line art a light drawing walks over stays out of its silhouette before and after', async () => {
  const w = 260, h = 120, count = 25
  const bars = (u: number) => [150, 160, 170].some(b => Math.abs(u - b) < 1.2)
  const walker = (t: number) => ({ cx: 60 + Math.floor(t / 3) * 22, cy: 60, rx: 18, ry: 30 })
  const shot = Array.from({ length: count }, (_, t) => {
    const data = new Float32Array(w * h * 3), next = random(500 + t)
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let sum = 0
      for (const [sx, sy] of [[.25, .25], [.75, .25], [.25, .75], [.75, .75]]) {
        const u = x + sx, v = y + sy, d = walker(t), r = Math.hypot((u - d.cx) / d.rx, (v - d.cy) / d.ry), edge = (r - 1) * Math.min(d.rx, d.ry)
        sum += (edge <= 0 ? edge > -2 ? 25 : 225 : bars(u) ? 30 : 120 + 20 * Math.sin(u / 11) * Math.cos(v / 9)) / 4
      }
      for (let k = 0; k < 3; k++) data[(y * w + x) * 3 + k] = sum + (next() - .5) * 1.2
    }
    return { width: w, height: h, data }
  })
  const scene: PixelFrameSource = { count, width: w, height: h, frame: async i => shot[i] }
  const { annotateScenery } = await import('../src/pixel-layers.ts')
  const camera = await measureCameraPath(scene), evidence = await annotateScenery(scene, await measureDrawingEvidence(scene, camera))
  const onBars = (mask: Uint8Array) => { let n = 0; for (let y = 10; y < h - 10; y++) for (const b of [150, 160, 170]) n += mask[y * w + b]; return n }
  // Frame 4: the walker is far left of the bars. Frame 22: it has passed them all.
  for (const t of [4, 22]) {
    // Frame 4: scenery about to be covered needs the recurring rule. Frame 22: revealed scenery, the default.
    const silhouette = drawingSilhouette(evidence, t, { minimumArea: 200, sceneryLeaves: 'known' })
    assert.equal(onBars(silhouette.mask), 0, `frame ${t}: scenery bars inside a drawing`)
    // The walker itself must survive: its lines are never the scenery of the pixels it crosses.
    const d = walker(t)
    let inside = 0
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (Math.hypot((x + .5 - d.cx) / d.rx, (y + .5 - d.cy) / d.ry) < .9) inside += silhouette.mask[y * w + x]
    assert(inside > .97 * Math.PI * d.rx * d.ry * .81, `frame ${t}: walker lost ${Math.round(Math.PI * d.rx * d.ry * .81 - inside)} pixels`)
  }
})

test('scenery a bright effect sweeps over late in the shot is not ink before it, while a drawing on threes keeps its outline', async () => {
  const w = 240, h = 120, count = 30
  const lines = (u: number, v: number) => Math.abs(((u + v * .5) % 9) - 4.5) < 1
  const walker = (t: number) => ({ cx: 50 + Math.floor(t / 3) * 3, cy: 60, rx: 18, ry: 30 })
  const flare = (t: number) => t >= 24 ? { cx: 175 + (t - 24) * 2, cy: 60, r: 44 } : undefined
  const shot = Array.from({ length: count }, (_, t) => {
    const data = new Float32Array(w * h * 3), next = random(700 + t)
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let sum = 0
      for (const [sx, sy] of [[.25, .25], [.75, .25], [.25, .75], [.75, .75]]) {
        const u = x + sx, v = y + sy, d = walker(t), f = flare(t), r = Math.hypot((u - d.cx) / d.rx, (v - d.cy) / d.ry), edge = (r - 1) * Math.min(d.rx, d.ry)
        sum += (edge <= 0 ? edge > -2 ? 25 : 225 : f && Math.hypot(u - f.cx, v - f.cy) < f.r ? 245 : u > 140 && lines(u, v) ? 35 : 120 + 20 * Math.sin(u / 11) * Math.cos(v / 9)) / 4
      }
      for (let k = 0; k < 3; k++) data[(y * w + x) * 3 + k] = sum + (next() - .5) * 1.2
    }
    return { width: w, height: h, data }
  })
  const scene: PixelFrameSource = { count, width: w, height: h, frame: async i => shot[i] }
  const { annotateScenery } = await import('../src/pixel-layers.ts')
  // Periodic lines alias under phase correlation, so the still camera is given.
  const camera = cameraPath(w, h, shot.slice(1).map(() => ({ dx: 0, dy: 0 }))), evidence = await annotateScenery(scene, await measureDrawingEvidence(scene, camera))
  const t = 6, near = (mask: Uint8Array) => { let n = 0; for (let y = 0; y < h; y++) for (let x = 140; x < w; x++) n += mask[y * w + x]; return n }
  // Without a horizon the lines the flare will cover are leaving ink for all the frames before it.
  assert.ok(near(drawingSilhouette(evidence, t, { minimumArea: 200 }).mask) > 1000)
  const silhouette = drawingSilhouette(evidence, t, { minimumArea: 200, sceneryLeaves: 'known' })
  // What is left is a band at the flare's front: a covered line continues just outside it, so the change reads as a boil.
  assert.ok(near(silhouette.mask) < 400, `scenery the flare covers later is inside a drawing: ${near(silhouette.mask)} px`)
  const d = walker(t)
  let inside = 0
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (Math.hypot((x + .5 - d.cx) / d.rx, (y + .5 - d.cy) / d.ry) < .9) inside += silhouette.mask[y * w + x]
  assert(inside > .97 * Math.PI * d.rx * d.ry * .81, `walker lost ${Math.round(Math.PI * d.rx * d.ry * .81 - inside)} pixels`)
})

test('a mark that fades in below the change threshold and then vanishes is not ink in the frames before it faded in', async () => {
  const w = 220, h = 110, count = 30
  const band = (u: number, v: number) => u > 140 && u < 200 && Math.abs(v - (u - 140) * .5 - 30) < 3.5
  const walker = (t: number) => ({ cx: 50 + Math.floor(t / 3) * 3, cy: 55, rx: 18, ry: 30 })
  // The band darkens 2 codes a frame from frame 8, under the change threshold, and is gone at frame 25.
  const shade = (t: number) => t < 8 || t >= 25 ? 0 : Math.min(40, (t - 7) * 2)
  const shot = Array.from({ length: count }, (_, t) => {
    const data = new Float32Array(w * h * 3), next = random(900 + t)
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let sum = 0
      for (const [sx, sy] of [[.25, .25], [.75, .25], [.25, .75], [.75, .75]]) {
        const u = x + sx, v = y + sy, d = walker(t), r = Math.hypot((u - d.cx) / d.rx, (v - d.cy) / d.ry), edge = (r - 1) * Math.min(d.rx, d.ry)
        sum += (edge <= 0 ? edge > -2 ? 25 : 225 : 150 - (band(u, v) ? shade(t) : 0) + 6 * Math.sin(u / 13) * Math.cos(v / 11)) / 4
      }
      for (let k = 0; k < 3; k++) data[(y * w + x) * 3 + k] = sum + (next() - .5) * 1.2
    }
    return { width: w, height: h, data }
  })
  const scene: PixelFrameSource = { count, width: w, height: h, frame: async i => shot[i] }
  const { annotateScenery } = await import('../src/pixel-layers.ts')
  const camera = cameraPath(w, h, shot.slice(1).map(() => ({ dx: 0, dy: 0 }))), evidence = await annotateScenery(scene, await measureDrawingEvidence(scene, camera))
  const onBand = (mask: Uint8Array) => { let n = 0; for (let y = 0; y < h; y++) for (let x = 130; x < w; x++) n += mask[y * w + x]; return n }
  const unchecked = await sceneSilhouettes(evidence, { minimumArea: 200 }), checked = await sceneSilhouettes(evidence, { minimumArea: 200, source: scene })
  const t = 4, before = unpackMask(unchecked.frames[t].packed, w * h), after = unpackMask(checked.frames[t].packed, w * h)
  assert.ok(onBand(before) > 300, `without the check the band is ink at frame ${t}: ${onBand(before)}`)
  assert.equal(onBand(after), 0, `the band is ink at frame ${t} before it faded in`)
  // Just before it vanishes the band is dark and is the frame's ink.
  assert.ok(onBand(unpackMask(checked.frames[23].packed, w * h)) > 300, 'the band is lost while it shows')
  const d = walker(t)
  let inside = 0
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (Math.hypot((x + .5 - d.cx) / d.rx, (y + .5 - d.cy) / d.ry) < .9) inside += after[y * w + x]
  assert(inside > .97 * Math.PI * d.rx * d.ry * .81, `walker lost ${Math.round(Math.PI * d.rx * d.ry * .81 - inside)} pixels`)
})
