import assert from 'node:assert/strict'
import { test } from 'node:test'
import { initOpenCV } from '@banou/opencv-wasm'
import type { HeldCel } from '../src/pixel-cels.ts'
import { cameraPath, frameOffset, worldAtlas } from '../src/pixel-drawings.ts'
import { addPatch, composeDrawing, denseChanges, dilateMask, drawingDifference, drawingView, groupRepeats, registerFrame, fillUnknown, longestStretches, maskToAtlas, observePlate, plateNormal, scoreRebuild, solveDrawing, solvePlate, splitDrawings, type AtlasBox } from '../src/pixel-extract.ts'
import type { PixelFrame } from '../src/pixel-frame.ts'
import type { PixelFrameSource } from '../src/pixel-layers.ts'
import { renderPlate, type LayerPlate } from '../src/pixel-plate.ts'

// The synthetic scene below is rendered when the file loads.
await initOpenCV()

const pack = (bits: number[]) => { const out = new Uint8Array(Math.ceil(bits.length / 8)); bits.forEach((b, a) => { if (b) out[a >> 3] |= 1 << (7 - (a & 7)) }); return out }

test('a change is dense where 5 of its 3x3 changed, not along a one pixel line', () => {
  const width = 12, height = 8, bits = new Array(width * height).fill(0)
  for (let x = 0; x < width; x++) bits[2 * width + x] = 1
  for (let y = 4; y < 7; y++) for (let x = 5; x < 8; x++) bits[y * width + x] = 1
  const dense = denseChanges(pack(bits), width, height)
  assert.equal(dense.slice(2 * width, 3 * width).reduce((s, v) => s + v, 0), 0)
  assert.equal(dense[5 * width + 6], 1)
  assert.equal(dense[5 * width + 5], 1)
  assert.equal(dense[4 * width + 5], 0)
})

test('drawings split where the pair changed at the threshold or more', () => {
  const changed = [0, 0, 0, 900, 4, 0, 1200, 149, 150, 0]
  assert.deepEqual(splitDrawings(1, 9, changed, 150), [{ first: 1, last: 2 }, { first: 3, last: 5 }, { first: 6, last: 7 }, { first: 8, last: 9 }])
  assert.deepEqual(splitDrawings(4, 5, changed, 150), [{ first: 4, last: 5 }])
})

test('a point keeps its longest stretch of frames shown without a dense change', () => {
  // Point 0: shown 0 to 7, changed at pairs 2 and 3, so 3 to 7 is longest. Point 1: hidden at 2, shown 0 to 1 and 3 to 4, earlier wins the tie.
  // Point 2: never shown.
  const shown = [[1, 1, 0], [1, 1, 0], [1, 0, 0], [1, 1, 0], [1, 1, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0]].map(r => Uint8Array.from(r))
  const change = (t: number) => Uint8Array.from([Number(t === 2 || t === 3), 0, 0])
  const { first, last } = longestStretches(8, 3, t => shown[t], change)
  assert.deepEqual([first[0], last[0]], [3, 7])
  assert.deepEqual([first[1], last[1]], [0, 1])
  assert.equal(first[2], -1)
})

test('what no frame saw is filled from the nearest seen point, and relaxing follows a gradient', () => {
  const width = 9, height = 1, values = new Float32Array(width), known = new Uint8Array(width)
  for (const x of [0, 8]) { values[x] = x * 10; known[x] = 1 }
  const nearest = values.slice()
  assert.equal(fillUnknown(nearest, known, width, height, 1), 7)
  assert.deepEqual(Array.from(nearest), [0, 0, 0, 0, 0, 80, 80, 80, 80].map((v, x) => x === 4 ? nearest[4] : v))
  const relaxed = values.slice()
  fillUnknown(relaxed, known, width, height, 1, 400)
  for (let x = 0; x < width; x++) assert.ok(Math.abs(relaxed[x] - x * 10) < 1, `relaxed ${x}: ${relaxed[x]}`)
})

// A camera pan of two frames over a plate, and a disc held in the world with a 1.6 px soft edge of known alpha, both
// rendered with the export's own cubic warp. Only the frames and each frame's hand mask (coverage over one half) go in.
const W = 64, H = 48
const camera = cameraPath(W, H, [{ dx: -9.4, dy: -.35 }]), atlas = worldAtlas(camera)
const truePlate: LayerPlate = { atlas, data: new Float32Array(atlas.width * atlas.height * 3), count: new Uint16Array(atlas.width * atlas.height).fill(1) }
const centre = { u: 40, v: 25 }, radius = 9
for (let v = 0; v < atlas.height; v++) for (let u = 0; u < atlas.width; u++) {
  // Smooth next to the disc, textured away from it: the fill under the soft edge is a guess from 3 px away.
  const far = Math.min(1, Math.max(0, (Math.hypot(u - centre.u, v - centre.v) - 16) / 6)), a = v * atlas.width + u
  const texture = [Math.sin(u * 1.3) * Math.cos(v * .9), Math.cos(u * .7 + v), Math.sin(u * .4 - v * 1.1)]
  for (let c = 0; c < 3; c++) truePlate.data[a * 3 + c] = 150 + (c - 1) * 20 + .5 * u - .3 * v + 30 * far * texture[c]
}
const box: AtlasBox = { x: 28, y: 13, width: 25, height: 25 }, foreground = [40, 70, 190]
const trueAlpha = new Float32Array(box.width * box.height), trueColor = new Float32Array(box.width * box.height * 3)
for (let j = 0; j < box.height; j++) for (let i = 0; i < box.width; i++) {
  const k = j * box.width + i, r = Math.hypot(box.x + i - centre.u, box.y + j - centre.v), a = Math.min(1, Math.max(0, (radius - r) / 1.6 + .5))
  trueAlpha[k] = a
  for (let c = 0; c < 3; c++) trueColor[k * 3 + c] = a * foreground[c]
}
const trueCel: HeldCel = { layer: 0, drawing: 0, first: 0, last: 1, ...box, alpha: trueAlpha, color: trueColor }
const frames: PixelFrame[] = [0, 1].map(t => ({ width: W, height: H, data: composeDrawing(renderPlate(truePlate, camera, t), camera, atlas, trueCel, t).data }))
const source: PixelFrameSource = { count: 2, width: W, height: H, frame: async t => frames[t] }
const masks = [0, 1].map(t => Uint8Array.from(composeDrawing(renderPlate(truePlate, camera, t), camera, atlas, trueCel, t).coverage, a => Number(a >= .5)))

async function extract(relax: number) {
  const size = atlas.width * atlas.height, onAtlas = masks.map((m, t) => maskToAtlas(m, W, H, frameOffset(camera, atlas, t), atlas))
  const stretch = longestStretches(2, size, t => {
    const shown = new Uint8Array(size), o = frameOffset(camera, atlas, t), around = dilateMask(onAtlas[t], atlas.width, atlas.height, 3)
    for (let y = 3; y < H - 3; y++) for (let x = 3; x < W - 3; x++) { const a = (y + o.y) * atlas.width + x + o.x; shown[a] = Number(!around[a]) }
    return shown
  }, () => undefined)
  const observed = new Float32Array(size * 4)
  addPatch(observed, atlas.width, await observePlate(source, camera, atlas, stretch, [0, 2]))
  const { plate, seen } = await solvePlate(atlas, observed, async x => { const out = new Float32Array(size * 3); addPatch(out, atlas.width, plateNormal(x, camera, atlas, stretch, [0, 2])); return out }, { iterations: 30, relax })
  const mask = new Uint8Array(box.width * box.height), plateBox = new Float32Array(box.width * box.height * 3)
  for (let j = 0; j < box.height; j++) for (let i = 0; i < box.width; i++) {
    const a = (box.y + j) * atlas.width + box.x + i, k = j * box.width + i
    mask[k] = onAtlas[0][a] | onAtlas[1][a]
    for (let c = 0; c < 3; c++) plateBox[k * 3 + c] = plate.data[a * 3 + c]
  }
  const views = [0, 1].map(t => drawingView(frames[t].data, renderPlate(plate, camera, t), camera, atlas, box, t))
  return { plate, seen, stretch, mask, ...solveDrawing(views, box, mask, plateBox) }
}

test('the plate is solved from what the frames show of it, the cel\'s soft alpha within 0.05, and the frames rebuild', async () => {
  const { plate, stretch, alpha, color } = await extract(0)
  // Where both frames saw it, the solved plate reproduces the true one (one view at a sub-pixel phase cannot pin its texture).
  let worst = 0, counted = 0
  for (let a = 0; a < stretch.first.length; a++) {
    const u = a % atlas.width, v = (a - u) / atlas.width
    if (stretch.first[a] !== 0 || stretch.last[a] !== 1 || u < 6 || v < 6 || u >= atlas.width - 6 || v >= atlas.height - 6) continue
    counted++
    for (let c = 0; c < 3; c++) worst = Math.max(worst, Math.abs(plate.data[a * 3 + c] - truePlate.data[a * 3 + c]))
  }
  assert.ok(counted > 1200 && worst < 1, `plate off by ${worst.toFixed(3)} over ${counted} points`)
  let edge = 0, edgeWorst = 0, solid = 1, clear = 0
  for (let k = 0; k < alpha.length; k++) {
    const a = trueAlpha[k], e = Math.abs(alpha[k] - a)
    if (a > .02 && a < .98) { edge++; edgeWorst = Math.max(edgeWorst, e) }
    else if (a >= .98) solid = Math.min(solid, alpha[k])
    else clear = Math.max(clear, alpha[k])
  }
  assert.ok(edge > 40, `${edge} edge pixels`)
  assert.ok(edgeWorst < .05, `edge alpha off by up to ${edgeWorst.toFixed(3)}`)
  assert.ok(solid > .95 && clear < .05, `interior alpha down to ${solid.toFixed(3)}, outside up to ${clear.toFixed(3)}`)
  // The straight color on the edge is the disc's.
  let colorWorst = 0
  for (let k = 0; k < alpha.length; k++) if (trueAlpha[k] > .3) for (let c = 0; c < 3; c++) colorWorst = Math.max(colorWorst, Math.abs(color[k * 3 + c] / alpha[k] - foreground[c]))
  assert.ok(colorWorst < 12, `straight color off by up to ${colorWorst.toFixed(2)}`)
  for (const t of [0, 1]) {
    const cel: HeldCel = { ...trueCel, alpha, color }, score = scoreRebuild(frames[t].data, composeDrawing(renderPlate(plate, camera, t), camera, atlas, cel, t), W, H)
    assert.equal(score.edge.within3, score.edge.pixels, `frame ${t} edge`)
    assert.equal(score.interior.within3, score.interior.pixels, `frame ${t} interior`)
  }
})

test('drawings that show the same cel group together, each with every member it matches', () => {
  assert.deepEqual(groupRepeats(7, (i, j) => i % 3 === j % 3), [0, 1, 2, 0, 1, 2, 0])
  // 2 matches 0 but not 1, which matched 0: it starts its own group.
  assert.deepEqual(groupRepeats(3, (i, j) => !(i + j === 3)), [0, 0, 1])
})

test('the same drawing at another sub-pixel phase does not differ, a redrawn line does', () => {
  // The disc with an ink stripe, held (drawing A at both frames) or redrawn 3 px lower at the second (drawing B).
  const striped = (row: number): HeldCel => {
    const color = trueColor.slice()
    for (let j = 0; j < box.height; j++) for (let i = 0; i < box.width; i++) {
      const k = j * box.width + i, ink = Math.max(0, 1 - Math.abs(box.y + j - row) / 1.2) * trueAlpha[k]
      for (let c = 0; c < 3; c++) color[k * 3 + c] = color[k * 3 + c] * (1 - ink) + ink * 20 * trueAlpha[k]
    }
    return { ...trueCel, color }
  }
  const render = (cel: HeldCel, t: number): PixelFrame => ({ width: W, height: H, data: composeDrawing(renderPlate(truePlate, camera, t), camera, atlas, cel, t).data })
  const a = striped(22), b = striped(25), a0 = render(a, 0), a1 = render(a, 1), b1 = render(b, 1)
  assert.equal(drawingDifference(a0, a1, masks[0], masks[1], camera, atlas, 0, 1), 0)
  const redrawn = drawingDifference(a0, b1, masks[0], masks[1], camera, atlas, 0, 1)
  assert.ok(redrawn > 20, `a stripe moved 3 px: ${redrawn} points`)
})

test('a frame\'s camera is found again to the hundredth of a pixel against the plate', () => {
  // The textured plate alone, rendered at the second frame's position moved by (0.07, -0.04): the given path is off by that much.
  const moved = { ...camera, positions: [camera.positions[0], { dx: camera.positions[1].dx + .07, dy: camera.positions[1].dy - .04 }] }
  const frame: PixelFrame = { width: W, height: H, data: renderPlate(truePlate, moved, 1).data }
  const found = registerFrame(frame, truePlate, camera, 1, undefined, { texture: 4 })
  assert.ok(Math.abs(found.dx - moved.positions[1].dx) <= .011 && Math.abs(found.dy - moved.positions[1].dy) <= .011, `found (${found.dx}, ${found.dy})`)
  assert.ok(found.pixels > 300 && found.after < found.before / 4, `rms ${found.before} to ${found.after} over ${found.pixels} px`)
})
