import assert from 'node:assert/strict'
import { before, test } from 'node:test'
import { initOpenCV } from '@banou/opencv-wasm'
import { assembleCel, composeCels, solveCel, type HeldCel } from '../src/pixel-cels.ts'
import { cameraPath, worldAtlas } from '../src/pixel-drawings.ts'
import type { PixelFrame } from '../src/pixel-frame.ts'
import { layerFrames, type LayerFrames } from '../src/pixel-frames.ts'
import { annotateScenery, buildLayerPlate, measureDrawingEvidence, packMask, sceneSilhouettes, type PixelFrameSource, type SceneSilhouettes } from '../src/pixel-layers.ts'
import { renderPlate, type LayerPlate } from '../src/pixel-plate.ts'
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

// A compositor's pan: the plate and one held drawing are images on the world atlas, and every frame
// resamples both at the camera's sub-pixel position with the cubic kernel, the drawing over the plate.
test('a held drawing solved over its hold recomposes its antialiased edge at every sub-pixel phase', async () => {
  const w = 160, h = 100, count = 6, pan = 3.37, shot = cameraPath(w, h, Array.from({ length: count - 1 }, () => ({ dx: -pan, dy: 0 }))), atlas = worldAtlas(shot)
  const size = atlas.width * atlas.height, plate: LayerPlate = { atlas, data: new Float32Array(size * 3), count: new Uint16Array(size).fill(1) }
  for (let v = 0; v < atlas.height; v++) for (let u = 0; u < atlas.width; u++) {
    const b = background(u + atlas.x + .5, v + atlas.y + .5), grain = 14 * Math.sin((u + atlas.x) / 2.1) * Math.cos((v + atlas.y) / 1.7)
    for (let c = 0; c < 3; c++) plate.data[(v * atlas.width + u) * 3 + c] = b[c] + grain
  }
  // The drawing: an ellipse with a thin 1.2 px dark outline, alpha its exact coverage of each atlas pixel.
  const box = { x: 40, y: 20, width: 70, height: 60 }, cx = box.x + 35.3, cy = box.y + 30.6, rx = 26.4, ry = 22.7
  const truth: HeldCel = { layer: 0, drawing: 0, first: 0, last: count - 1, ...box, alpha: new Float32Array(box.width * box.height), color: new Float32Array(box.width * box.height * 3) }
  for (let j = 0; j < box.height; j++) for (let i = 0; i < box.width; i++) {
    let inside = 0, line = 0
    for (let sy = 0; sy < 8; sy++) for (let sx = 0; sx < 8; sx++) {
      const r = Math.hypot((box.x + i + (sx + .5) / 8 - cx) / rx, (box.y + j + (sy + .5) / 8 - cy) / ry)
      if (r <= 1) { inside++; if ((1 - r) * Math.min(rx, ry) < 1.2) line++ }
    }
    const k = j * box.width + i, a = inside / 64, fill = [200, 150, 90], ink = [25, 22, 30]
    truth.alpha[k] = a
    for (let c = 0; c < 3; c++) truth.color[k * 3 + c] = (line * ink[c] + (inside - line) * fill[c]) / 64
  }
  const next = random(77), behind = (t: number) => renderPlate(plate, shot, t)
  const frames = Array.from({ length: count }, (_, t) => {
    const data = composeCels(behind(t), shot, atlas, [truth], t).data
    for (let i = 0; i < data.length; i++) data[i] += (next() - .5)
    return { width: w, height: h, data }
  })
  const held: PixelFrameSource = { count, width: w, height: h, frame: async t => frames[t] }
  // Where the pipeline starts: every frame of the hold matted against the plate, resampled onto the atlas and averaged.
  const white = new Float32Array(truth.alpha.length * 3)
  for (let k = 0; k < truth.alpha.length; k++) white.fill(truth.alpha[k] * 255, k * 3, k * 3 + 3)
  const coverage = (t: number) => composeCels({ data: new Float32Array(w * h * 3), known: new Uint8Array(w * h) }, shot, atlas, [{ ...truth, color: white }], t).data
  const silhouettes: SceneSilhouettes = { width: w, height: h, options: {}, frames: frames.map((_, t) => {
    const c = coverage(t), mask = Uint8Array.from({ length: w * h }, (_, p) => Number(c[p * 3] > 255 * .02))
    return { packed: packMask(mask), area: mask.reduce((a, b) => a + b, 0), components: [] }
  }) }
  const drawings: LayerFrames = { layers: [{ id: 0, drawings: [{ id: 0, first: 0, last: count - 1, box: [box.x, box.y, box.width, box.height], area: 0 }] }], frames: frames.map(() => [[0, 0]]),
    componentLayers: frames.map(() => Int32Array.from([0])), strength: [], options: { minimumChanges: 0, minimumFraction: 0, minimumContrast: 0 } }
  const assembled = await assembleCel(held, shot, atlas, silhouettes, drawings, 0, 0, behind, 0)
  const start: HeldCel = { ...truth, alpha: assembled.alpha, color: assembled.color }
  // Edge pixels: where the true drawing's resampled alpha is strictly between 2% and 98%.
  const edge = (cel: HeldCel) => {
    let pixels = 0, within2 = 0
    for (let t = 0; t < count; t++) {
      const rebuilt = composeCels(behind(t), shot, atlas, [cel], t).data, v = frames[t].data
      const alpha = coverage(t)
      for (let p = 0; p < w * h; p++) {
        const a = alpha[p * 3] / 255
        if (a < .02 || a > .98) continue
        pixels++
        within2 += Number(Math.max(...[0, 1, 2].map(c => Math.abs(v[p * 3 + c] - rebuilt[p * 3 + c]))) <= 2)
      }
    }
    return within2 / pixels
  }
  const solved = await solveCel(held, shot, atlas, start, behind), before = edge(start), after = edge(solved)
  const alphaError = (cel: HeldCel) => { let e = 0, n = 0; for (let k = 0; k < truth.alpha.length; k++) if (truth.alpha[k] > 0 && truth.alpha[k] < 1) { e += Math.abs(cel.alpha[k] - truth.alpha[k]); n++ } return e / n }
  assert.ok(before < .7, `the assembled cel recomposes ${before.toFixed(4)} of edge pixels within 2 codes`)
  assert.ok(after > .83, `solved over the hold, ${after.toFixed(4)} of edge pixels within 2 codes`)
  assert.ok(alphaError(solved) <= alphaError(start) + .01, `edge alpha error ${alphaError(solved).toFixed(4)}, ${alphaError(start).toFixed(4)} from the matte`)
  // The matte takes a thin line's edge against the line's own ink, not the fill beside it.
  assert.ok(alphaError(start) < .09, `edge alpha error of the matte ${alphaError(start).toFixed(4)}`)
})
